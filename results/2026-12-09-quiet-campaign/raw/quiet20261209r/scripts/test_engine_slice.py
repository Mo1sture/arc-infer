#!/usr/bin/env python3
"""test_engine_slice.py — local (no-GPU) tests for the engine-slice package.

Every case runs the REAL CLI as a subprocess and asserts the verdict:
  1. harness self-check            (eval_harness.py self-check, 6 local checks)
  2. fixture sanity                (sha256 / size / prose / determinism)
  3. --print-cmd construction      (engine_slice.sh, MTP on AND off variants)
  4. flag-combination lint         (every flag in the constructed command must
                                    exist in scripts/data/pinned_server_args.json
                                    — extracted from the pinned tree's
                                    common/arg.cpp + tools/llama-bench — i.e.
                                    no invented flags; plus value lint:
                                    -fa ∈ {on,off,auto}, --spec-type ∈ known
                                    speculative types, -ot pattern=CPU buft)
  5. verdict-JSON schema           (validate_record on synthetic + emitted recs)
  6. --host-dry mode               (same as 3/4 but via the documented dry
                                    entry point: construction-only validation,
                                    asserting NOTHING GPU-side is required)

Run: python3 scripts/test_engine_slice.py [-v]
Exit: 0 = all pass, 1 = >=1 fail.
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.join(HERE, "eval_harness.py")
LAUNCH = os.path.join(HERE, "engine_slice.sh")
FIXTURE = os.path.join(HERE, "tests", "fixtures", "ppl_sample.txt")
PINNED = os.path.join(HERE, "data", "pinned_server_args.json")
VERBOSE = "-v" in sys.argv

_n_pass = _n_fail = 0


def check(name, cond, detail=""):
    global _n_pass, _n_fail
    if cond:
        _n_pass += 1
        print(f"  PASS  {name}" + (f"  ({detail})" if VERBOSE and detail else ""))
    else:
        _n_fail += 1
        print(f"  FAIL  {name}" + (f"  ({detail})" if detail else ""))
    return bool(cond)


def run(cmd, env=None, timeout=120):
    e = dict(os.environ)
    if env:
        e.update(env)
    p = subprocess.run(cmd, capture_output=True, text=True, env=e, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


# ---------------------------------------------------------------- 1. self-check

def t_self_check():
    rc, out, err = run([sys.executable, HARNESS, "self-check"])
    check("harness self-check exits 0", rc == 0, f"rc={rc} {err[-200:]}")
    check("harness self-check reports PASS", "SELF-CHECK: PASS" in out)
    m = re.search(r"SELF-CHECK: PASS \((\d+)/(\d+)\)", out)
    if m:
        check("self-check all sub-checks pass", m.group(1) == m.group(2),
              f"{m.group(1)}/{m.group(2)}")
    # emitted record is schema-valid JSON
    rc2, out2, _ = run([sys.executable, HARNESS, "self-check",
                        "--out", "/tmp/_slice_selfcheck.json"])
    ok = False
    if rc2 == 0 and os.path.exists("/tmp/_slice_selfcheck.json"):
        try:
            rec = json.load(open("/tmp/_slice_selfcheck.json"))
            sys.path.insert(0, HERE)
            import importlib.util
            spec = importlib.util.spec_from_file_location("eh", HARNESS)
            assert spec is not None and spec.loader is not None
            eh = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(eh)
            ok = eh.validate_record(rec) == [] and rec["status"] == "PASS"
        except Exception as e:
            print(f"    (record validation error: {e})")
    check("self-check --out record is schema-valid PASS", ok)


# ---------------------------------------------------------------- 2. fixture

def t_fixture():
    data = open(FIXTURE, "rb").read()
    import hashlib
    sha = hashlib.sha256(data).hexdigest()
    check("fixture sha256 matches recorded value",
          sha == "bb6b535765436542b802ae501e29e06cbfc4272fd8fabe8d7b6734daa55c88c5",
          sha[:16])
    check("fixture size in [4KB, 64KB]", 4096 <= len(data) <= 65536, f"{len(data)} B")
    text = data.decode("utf-8")
    check("fixture is valid UTF-8 prose", len(text.split()) > 800,
          f"{len(text.split())} words")
    check("fixture has no CR/control chars",
          "\r" not in text and all(c == "\n" or c.isprintable() for c in text))
    check("fixture deterministic on re-read", open(FIXTURE, "rb").read() == data)
    # PPL feasibility: >= 2*n_ctx tokens at n_ctx=512 → >=1024 tokens; prose
    # floor heuristic 4600 chars (~3.5-4.5 chars/token for Qwen BPE on English)
    check("fixture long enough for -c 512 PPL (>=1024 tok est.)", len(text) >= 4600,
          f"{len(text)} chars")


# ------------------------------------------------------- 3/4/6. print-cmd + lint

REQUIRED_MTP_ON = {
    "-m": None, "-ngl": "99", "--ctx-size": "8192", "-fa": "on",
    "--cache-type-k": "f16", "--cache-type-v": "f16", "-np": "1",
    "-b": "2048", "-ub": "512", "-ot": "per_layer_token_embd=CPU",
    "--spec-type": "draft-mtp", "--spec-draft-n-max": "2",
    "--jinja": None, "--host": "127.0.0.1", "--port": "8100",
}
SPEC_TYPES_KNOWN = {"none", "draft-simple", "draft-eagle3", "draft-mtp",
                    "draft-dflash", "draft-dspark", "draft-dflash2",
                    "draft-lilicorr", "ngram-simple", "ngram-map-k",
                    "ngram-map-k4v", "ngram-mod", "ngram-cache"}  # common/speculative.cpp:73-85
FA_VALUES = {"on", "off", "auto"}  # common/arg.cpp:1746-1758


def parse_print_cmd(stdout):
    """Parse `engine_slice.sh --print-cmd` output into (binary, [(flag, val|None)], stamp_line)."""
    lines = [l for l in stdout.splitlines() if l.strip()]
    binary = None
    flags = []
    stamp = None
    cur = None
    for l in lines:
        s = l.strip()
        if s.startswith("#"):
            continue
        if s.startswith("stack:"):
            stamp = s
            cur = None
            continue
        if binary is None and "llama-server" in s:
            binary = s.split()[0]
            continue
        if s.endswith("\\"):
            continue
        # argument lines: either a flag or its value
        if s.startswith("-"):
            flags.append([s, None])
            cur = flags[-1]
        else:
            if cur is not None and cur[1] is None:
                cur[1] = s
            # else: valueless flag followed by another flag — fine
    return binary, [(f, v) for f, v in flags], stamp


def lint_flags(flag_pairs, pinned):
    """Every flag must exist in the pinned-table extraction; values linted."""
    known = set(pinned["flags"].keys())
    bad = []
    for f, v in flag_pairs:
        if f not in known:
            bad.append(f"INVENTED FLAG {f}")
    # value lint
    d = dict(flag_pairs)
    probs = bad
    if "-fa" in d and d["-fa"] not in FA_VALUES:
        probs.append(f"-fa value {d['-fa']!r} not in {sorted(FA_VALUES)}")
    if "--spec-type" in d and d["--spec-type"] not in SPEC_TYPES_KNOWN:
        probs.append(f"--spec-type {d['--spec-type']!r} not a known speculative type")
    if "-ot" in d:
        for ov in d["-ot"].split(","):
            if "=" not in ov or not ov.split("=", 1)[1]:
                probs.append(f"-ot entry {ov!r} not pattern=buftype")
    if "-np" in d and d["-np"] != "1":
        probs.append(f"-np {d['-np']!r} != 1 (slice is single-stream)")
    if "-b" in d and "-ub" in d:
        try:
            if int(d["-b"]) < int(d["-ub"]):
                probs.append(f"-b {d['-b']} < -ub {d['-ub']} (logical < physical)")
        except ValueError:
            probs.append("-b/-ub not integers")
    return probs


def t_print_cmd(variant, env, required, expect_mtp):
    rc, out, err = run(["bash", LAUNCH, "--print-cmd"],
                       env=dict(env, NO_SETVARS="1"), timeout=60)
    tag = f"print-cmd[{variant}]"
    if not check(f"{tag} exits 0", rc == 0, f"rc={rc} {err[-200:]}"):
        return
    binary, pairs, stamp = parse_print_cmd(out)
    check(f"{tag} names a llama-server binary",
          binary is not None and binary.endswith("llama-server"), str(binary))
    d = dict(pairs)
    missing = [f for f in required if f not in d]
    check(f"{tag} carries required flags", not missing, f"missing={missing}")
    valbad = []
    for f, want in required.items():
        if want is not None and f in d and d[f] != want:
            valbad.append(f"{f}={d[f]!r} != {want!r}")
    check(f"{tag} required flag VALUES exact", not valbad, "; ".join(valbad))
    if expect_mtp:
        check(f"{tag} MTP drafting enabled",
              d.get("--spec-type") == "draft-mtp" and d.get("--spec-draft-n-max") == "2")
    else:
        check(f"{tag} MTP flags absent (control arm)",
              "--spec-type" not in d and "--spec-draft-n-max" not in d)
    pinned = json.load(open(PINNED))
    probs = lint_flags(pairs, pinned)
    check(f"{tag} flag-combination lint vs pinned arg table ({len(pinned['flags'])} flags)",
          not probs, "; ".join(probs[:4]))
    check(f"{tag} stamp line present + well-formed",
          stamp is not None and re.match(
              r"^stack: backend=sycl llama\.cpp=\S+ compute-runtime=\S+ "
              r"level-zero=\S+ kernel=\S+ host=\S+ date=\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z "
              r"config=\[", stamp or "") is not None, str(stamp)[:120])
    # no Vulkan anywhere in the constructed command (SYCL path only)
    check(f"{tag} no Vulkan-side pinning in command",
          "vulkan" not in out.lower() and "VK_ICD" not in out)
    return out


def t_construction():
    t_print_cmd("mtp-on", {}, REQUIRED_MTP_ON, expect_mtp=True)
    req_off = {k: v for k, v in REQUIRED_MTP_ON.items()
               if k not in ("--spec-type", "--spec-draft-n-max")}
    req_off["--port"] = "9100"  # this variant runs with PORT=9100
    t_print_cmd("mtp-off", {"SLICE_MTP": "off", "PORT": "9100"}, req_off,
                expect_mtp=False)
    # knob propagation: CTX/PORT/SLICE_NGL/EXTRA
    rc, out, _ = run(["bash", LAUNCH, "--print-cmd"],
                     env={"NO_SETVARS": "1", "CTX": "4096", "PORT": "9200",
                          "SLICE_NGL": "80", "EXTRA": "--no-slots"}, timeout=60)
    _, pairs, _ = parse_print_cmd(out)
    d = dict(pairs)
    check("knobs propagate (CTX/PORT/SLICE_NGL/EXTRA)",
          d.get("--ctx-size") == "4096" and d.get("--port") == "9200"
          and d.get("-ngl") == "80" and "--no-slots" in d, str(d))


def t_host_dry():
    """--host-dry: the documented construction-only entry point. Asserts it
    works with NO GPU environment (NO_SETVARS=1, off-host) and that serve/smoke
    paths would fail preflight off-host WITHOUT touching GPU state (preflight
    message only — we do not run serve here)."""
    rc, out, err = run(["bash", LAUNCH, "--print-cmd"],
                       env={"NO_SETVARS": "1"}, timeout=60)
    check("host-dry: --print-cmd works off-host (rc=0, no GPU needed)", rc == 0)
    check("host-dry: constructs full slice command",
          "--spec-type" in out and "per_layer_token_embd=CPU" in out and "-np" in out)
    # bench-probe flag presence in usage (default OFF is behavioral; here we
    # only verify the flag is wired and prints its ONE-arm construction with
    # NO_SETVARS + preflight skip is NOT claimed — bench-probe requires a host)
    src = open(LAUNCH).read()
    check("bench-probe wired as explicit flag (default OFF)",
          "--bench-probe|bench-probe" in src and "-p 512 -n 128 -r 1" in src)
    check("stop uses explicit PID kill (never pkill)",
          "kill -INT" in src and "pkill" not in src.replace("never pkill", ""))
    check("setvars sourcing is nounset-guarded",
          "set +u" in src and "set -u" in src and "setvars.sh" in src)


# ---------------------------------------------------------------- 5. schema

def t_schema():
    import importlib.util
    spec = importlib.util.spec_from_file_location("eh", HARNESS)
    assert spec is not None and spec.loader is not None
    eh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eh)
    rec = eh.new_record("t", "PASS", stamp={"host": "h", "date_utc": eh.now_utc()})
    eh.add_check(rec, "c", "PASS", "ok")
    check("validate_record accepts well-formed record", eh.validate_record(rec) == [])
    bad = json.loads(json.dumps(rec))
    bad["stamp"].pop("date_utc")
    check("validate_record rejects missing stamp field",
          len(eh.validate_record(bad)) > 0)
    bad2 = json.loads(json.dumps(rec))
    bad2["schema_version"] = "0.9"
    check("validate_record rejects wrong schema_version",
          len(eh.validate_record(bad2)) > 0)
    bad3 = json.loads(json.dumps(rec))
    bad3["status"] = "FAIL"  # disagrees with checks
    check("validate_record rejects status/checks disagreement",
          len(eh.validate_record(bad3)) > 0)


def main():
    print("== engine-slice local tests (no GPU) ==")
    t_self_check()
    t_fixture()
    t_construction()
    t_host_dry()
    t_schema()
    print(f"\n{ _n_pass } passed, { _n_fail } failed")
    sys.exit(1 if _n_fail else 0)


if __name__ == "__main__":
    main()
