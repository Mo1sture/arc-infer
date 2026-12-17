#!/usr/bin/env python3
"""test_serving_config.py — local (no-GPU) test suite for the serving-layer
config manager + profiles (Phase 2 item #3 development increment).

Every case runs the REAL CLI as a subprocess and asserts the verdict:
  1. self-check                (serving_config.py self-check, 15 internal checks)
  2. profile validation        (slice-parity + serving-dev validate clean;
                                negative cases: unknown key, batch order, bad
                                KV type, cache-reuse gate on qwen4exp, SSD
                                without slot path, env allowlist)
  3. build determinism         (two builds of each profile byte-identical)
  4. slice-parity cross-check  (built argv == engine_slice.sh --print-cmd argv,
                                modulo the binary path — the regression anchor
                                tying the config manager to the VERIFIED slice
                                command of record; runs off-host with NO_SETVARS=1)
  5. serving-dev content       (sampling pins, warmup lead, graph-env WARN,
                                slot-save path, metrics flag, request policy,
                                tail-risk note; MTP-off derivation drops the
                                spec flags + tail-risk)
  6. flag lint                 (every flag in every built command exists in
                                scripts/data/pinned_server_args.json — no
                                invented flags; the builder's own lint is
                                exercised via validate --json)
  7. serving_dev.sh wiring     (--print-cmd dry-run works off-host; handoff
                                protocol prints the bounded host commands;
                                stop uses explicit-PID kill, never pkill;
                                setvars sourcing is nounset-guarded)

Run: python3 scripts/test_serving_config.py [-v]
Exit: 0 = all pass, 1 = >=1 fail.
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, "serving_config.py")
LAUNCH = os.path.join(HERE, "serving_dev.sh")
SLICE_LAUNCH = os.path.join(HERE, "engine_slice.sh")
PROFILES = os.path.join(HERE, "data", "serving_profiles")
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


def cfg(*args, env=None):
    return run([sys.executable, CONFIG, *args],
               env=dict({"NO_SETVARS": "1"}, **(env or {})))


def load_profile(name):
    import yaml
    with open(os.path.join(PROFILES, name + ".yaml")) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------- 1. self-check

def t_self_check():
    rc, out, err = cfg("self-check")
    check("self-check exits 0", rc == 0, f"rc={rc} {err[-200:]}")
    check("self-check reports PASS", "SELF-CHECK: PASS" in out)
    m = re.search(r"SELF-CHECK: PASS \((\d+)/(\d+)\)", out)
    if m:
        check("self-check all sub-checks pass", m.group(1) == m.group(2),
              f"{m.group(1)}/{m.group(2)}")


# ---------------------------------------------------------------- 2. validation

def t_validate_profiles():
    for name in ("slice-parity", "serving-dev"):
        rc, out, err = cfg("validate", name)
        check(f"validate {name} exits 0", rc == 0, f"rc={rc} {err[-200:]} {out[-200:]}")
        rc2, out2, _ = cfg("validate", name, "--json")
        try:
            probs = json.loads(out2)["problems"]
        except Exception as e:
            probs = None
            check(f"validate {name} --json parses", False, str(e))
        if probs is not None:
            errs = [p for p in probs if p["severity"] == "ERROR"]
            check(f"validate {name}: 0 ERRORs", not errs,
                  "; ".join(p["rule"] + ": " + p["message"] for p in errs[:3]))
            # serving-dev must carry the pending graph-env WARN (honest surfacing)
            if name == "serving-dev":
                warns = {p["rule"] for p in probs if p["severity"] == "WARN"}
                check("serving-dev warns on pending graph-env enable",
                      "env/pending-enable" in warns, str(sorted(warns)))
            if name == "slice-parity":
                warns = {p["rule"] for p in probs if p["severity"] == "WARN"}
                check("slice-parity warns on missing warmup lead (policy deviation noted)",
                      "spec/warmup-lead" in warns, str(sorted(warns)))


def t_negative_cases():
    """Write mutated profiles to a temp dir; assert the right rule fires."""
    import tempfile
    import yaml
    base = load_profile("serving-dev")

    def mutated(**path_vals):
        p = json.loads(json.dumps(base))
        for path, val in path_vals.items():
            if "." in path:
                sec, key = path.split(".", 1)
                p[sec][key] = val
            else:
                p[path] = val
        return p

    cases = [
        # (name, mutation, expected rule)
        ("ubatch>batch", {"server.n_ubatch": 4096}, "server/batch-order"),
        ("bad KV type", {"server.kv_type_k": "q9_0"}, "server/kv-type"),
        ("bad -fa", {"server.fa": "yes"}, "server/fa"),
        ("bad spec type", {"speculative.type": "draft-mtp2"}, "spec/type"),
        ("cache-reuse gate on qwen4exp",
         {"context_tiers.prefix_reuse": {"exact": True, "kv_shift_chunks": 256}},
         "tiers/cache-reuse-gate"),
        ("ssd without slot path",
         {"context_tiers.ssd_state": {"enabled": True}, "server.slot_save_path": None},
         "tiers/ssd-needs-path"),
        ("unknown env knob",
         {"env": {"GGML_SYCL_NOPE": {"value": "1", "status": "pending"}}},
         "env/unknown-knob"),
        ("env bad value",
         {"env": {"GGML_SYCL_ENABLE_GRAPH": {"value": "7", "status": "pending"}}},
         "env/value"),
        ("multi-slot warns", {"server.n_parallel": 4}, "server/multi-slot"),
    ]
    # rules that are WARN-level (non-blocking): validate must still exit 0
    WARN_RULES = {"server/multi-slot"}
    with tempfile.TemporaryDirectory() as td:
        for i, (name, mutation, rule) in enumerate(cases):
            p = mutated(**mutation)
            path = os.path.join(td, f"mut_{i}.yaml")
            with open(path, "w") as f:
                yaml.safe_dump(p, f)
            rc, out, err = cfg("validate", path, "--json")
            fired = False
            try:
                probs = json.loads(out)["problems"]
                fired = any(pr["rule"] == rule for pr in probs)
            except Exception:
                fired = False
            want_rc = 0 if rule in WARN_RULES else 1
            check(f"negative: {name} -> {rule}", fired and rc == want_rc,
                  f"rc={rc} want={want_rc} fired={fired}")

    # unknown top-level key
    p = json.loads(json.dumps(base))
    p["servce"] = {}
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "mut_top.yaml")
        with open(path, "w") as f:
            yaml.safe_dump(p, f)
        rc, out, _ = cfg("validate", path, "--json")
        fired = False
        try:
            fired = any(pr["rule"] == "schema/unknown-key"
                        for pr in json.loads(out)["problems"])
        except Exception:
            pass
        check("negative: unknown top-level key", fired and rc == 1)


# ---------------------------------------------------------------- 3. determinism

def t_determinism():
    for name in ("slice-parity", "serving-dev"):
        rc1, out1, _ = cfg("build", name, "--json")
        rc2, out2, _ = cfg("build", name, "--json")
        check(f"build {name} deterministic (byte-identical)",
              rc1 == 0 and rc2 == 0 and out1 == out2, f"rc={rc1}/{rc2}")


# ------------------------------------------------- 4. slice-parity cross-check

def parse_slice_print_cmd(stdout):
    """Parse `engine_slice.sh --print-cmd` into the argv list (binary excluded).
    Same shape as test_engine_slice.py's parser, kept local to avoid coupling."""
    flags = []
    cur = None
    for l in stdout.splitlines():
        s = l.strip()
        if not s or s.startswith("#") or s.startswith("stack:"):
            continue
        if "llama-server" in s and s.endswith("\\"):
            continue
        if s.endswith("\\"):
            continue
        if s.startswith("-"):
            flags.append(s)
            cur = flags[-1]
        else:
            if cur is not None and cur not in flags[:-1]:
                pass
            # value token: append as separate argv entry (shell semantics)
            flags.append(s)
            cur = None
    return flags


def t_slice_parity():
    """The regression anchor: serving_config build(slice-parity) must equal
    engine_slice.sh's constructed command (argv after the binary)."""
    rc, out, err = cfg("build", "slice-parity", "--json")
    if not check("slice-parity build exits 0", rc == 0, f"rc={rc} {err[-200:]}"):
        return
    mine = json.loads(out)["argv"]

    rc2, out2, err2 = run(["bash", SLICE_LAUNCH, "--print-cmd"],
                          env={"NO_SETVARS": "1", "PORT": "8100"}, timeout=60)
    if not check("engine_slice.sh --print-cmd exits 0", rc2 == 0,
                 f"rc={rc2} {err2[-200:]}"):
        return
    theirs = parse_slice_print_cmd(out2)

    # Normalize: slice script uses $MODEL/$BIN defaults; compare flag-by-flag.
    # The model path differs only by ~ expansion (script: $HOME/models/...,
    # builder: expanduser -> same absolute path on this machine).
    def norm(argv):
        a = list(argv)
        for i, x in enumerate(a):
            if x.startswith("/") and "models" in x:
                a[i] = "<MODEL>"
        return a

    mn, tn = norm(mine), norm(theirs)
    if check("slice-parity argv == engine_slice.sh argv", mn == tn,
             f"mine={mn}\n        theirs={tn}" if VERBOSE else
             f"first diff at {next((i for i,(x,y) in enumerate(zip(mn,tn)) if x!=y), min(len(mn),len(tn)))} len {len(mn)}/{len(tn)}"):
        return
    # verbose diff on failure
    for i in range(max(len(mn), len(tn))):
        x = mn[i] if i < len(mn) else "<end>"
        y = tn[i] if i < len(tn) else "<end>"
        if x != y:
            print(f"        diff[{i}]: mine={x!r} theirs={y!r}")


# ---------------------------------------------------------------- 5. content

def t_serving_dev_content():
    rc, out, err = cfg("build", "serving-dev", "--json")
    if not check("serving-dev build exits 0", rc == 0, f"rc={rc} {err[-200:]}"):
        return
    plan = json.loads(out)
    a = plan["argv"]
    d = {}
    i = 0
    while i < len(a):
        if a[i].startswith("-"):
            d[a[i]] = a[i + 1] if i + 1 < len(a) and not a[i + 1].startswith("-") else None
            i += 2 if d[a[i]] is not None else 1
        else:
            i += 1
    check("serving-dev: sampling pins in argv",
          d.get("--temp") == "0" and d.get("--seed") == "1234", str(d))
    check("serving-dev: metrics enabled", "--metrics" in d)
    check("serving-dev: slot-save path wired",
          d.get("--slot-save-path", "").endswith("arc-infer-serving/slots"),
          str(d.get("--slot-save-path")))
    check("serving-dev: PLE override", d.get("-ot") == "per_layer_token_embd=CPU")
    check("serving-dev: MTP flags", d.get("--spec-type") == "draft-mtp"
          and d.get("--spec-draft-n-max") == "2")
    check("serving-dev: graph env exported with pending status",
          plan["env"] == {"GGML_SYCL_ENABLE_GRAPH": "1"}
          and plan["env_status"] == {"GGML_SYCL_ENABLE_GRAPH": "pending"},
          str(plan["env"]))
    rp = plan["request_policy"]
    check("serving-dev: request policy pins + stamp fields",
          rp["temperature"] == 0 and rp["seed"] == 1234
          and set(rp["stamp_fields"]) >= {"temperature", "seed", "cache_prompt", "n_predict"},
          str(rp))
    check("serving-dev: tail-risk note carried",
          isinstance(rp.get("tail_risk"), str) and "bimodal" in rp["tail_risk"])
    check("serving-dev: warmup lead enabled",
          plan["warmup"]["mtp_lead"]["enabled"] is True
          and plan["warmup"]["mtp_lead"]["n_predict"] == 32)
    check("serving-dev: no --cache-reuse (qwen4exp gate)", "--cache-reuse" not in d)
    check("serving-dev: no -nkvo (host_kv off)", "--no-kv-offload" not in d)

    # MTP-off derivation: drop the spec flags + tail-risk, keep the rest
    import yaml
    p = load_profile("serving-dev")
    p["speculative"]["enabled"] = False
    p["profile"] = "serving-dev-mtpoff"
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "mtpoff.yaml")
        with open(path, "w") as f:
            yaml.safe_dump(p, f)
        rc2, out2, err2 = cfg("build", path, "--json")
        if check("MTP-off derivation builds", rc2 == 0, f"rc={rc2} {err2[-200:]}"):
            plan2 = json.loads(out2)
            a2 = plan2["argv"]
            check("MTP-off: spec flags dropped",
                  "--spec-type" not in a2 and "--spec-draft-n-max" not in a2)
            check("MTP-off: tail-risk note absent",
                  plan2["request_policy"]["tail_risk"] is None)


# ---------------------------------------------------------------- 6. flag lint

def t_flag_lint():
    tab = json.load(open(PINNED))
    known = set(tab["flags"].keys())
    check("pinned table provenance is the serving-relevant pin",
          tab["provenance"]["pin"].startswith("b12992"), tab["provenance"]["pin"])
    for name in ("slice-parity", "serving-dev"):
        rc, out, _ = cfg("build", name, "--json")
        if rc != 0:
            check(f"flag lint {name}", False, "build failed")
            continue
        argv = json.loads(out)["argv"]
        unknown = [f for f in argv
                   if (f.startswith("--") or (f.startswith("-") and len(f) == 2))
                   and f not in known]
        check(f"flag lint {name}: no invented flags ({len(known)}-flag table)",
              not unknown, str(unknown[:5]))


# ---------------------------------------------------------------- 7. dev script

def t_serving_dev_sh():
    if not check("serving_dev.sh exists + executable",
                 os.path.exists(LAUNCH) and os.access(LAUNCH, os.X_OK)):
        return
    rc, out, err = run(["bash", LAUNCH, "--print-cmd"],
                       env={"NO_SETVARS": "1"}, timeout=60)
    check("serving_dev.sh --print-cmd works off-host (rc=0)", rc == 0,
          f"rc={rc} {err[-300:]}")
    check("serving_dev.sh --print-cmd constructs the serving-dev command",
          "--spec-type" in out and "per_layer_token_embd=CPU" in out
          and "--slot-save-path" in out and "--metrics" in out)
    check("serving_dev.sh --print-cmd prints the env policy",
          "GGML_SYCL_ENABLE_GRAPH" in out)

    rc2, out2, err2 = run(["bash", LAUNCH, "handoff"],
                          env={"NO_SETVARS": "1"}, timeout=60)
    check("serving_dev.sh handoff prints the protocol (rc=0)", rc2 == 0,
          f"rc={rc2} {err2[-300:]}")
    for marker in ("serve", "smoke", "determinism", "stream", "eval_harness.py"):
        check(f"handoff protocol mentions '{marker}'", marker in out2.lower())

    rc3, out3, _ = run(["bash", LAUNCH, "validate"],
                       env={"NO_SETVARS": "1"}, timeout=120)
    check("serving_dev.sh validate runs all profiles clean", rc3 == 0,
          f"rc={rc3}")

    src = open(LAUNCH).read()
    check("stop uses explicit PID kill (never pkill)",
          "kill -INT" in src and "pkill" not in src.replace("never pkill", ""))
    check("setvars sourcing is nounset-guarded",
          "set +u" in src and "set -u" in src and "setvars.sh" in src)
    check("serve waits for /health with bounded timeout",
          "/health" in src and "wait_health" in src)


def t_env_policy_shell():
    """export_env_policy: caller-set knob wins (A/B arms); unset -> exported
    from the plan. Sources serving_dev.sh (main is guarded on BASH_SOURCE)."""
    script = (
        'source "%s" >/dev/null 2>&1 || { echo SOURCE_FAIL; exit 9; }; '
        'export_env_policy "%s"; '
        'echo "AFTER:${GGML_SYCL_ENABLE_GRAPH:-<unset>}"'
        % (LAUNCH, os.path.join(PROFILES, "serving-dev.yaml"))
    )
    rc, out, err = run(["bash", "-c", script], timeout=60)
    check("export_env_policy: unset knob exported from plan",
          rc == 0 and "AFTER:1" in out and "exported GGML_SYCL_ENABLE_GRAPH=1" in out,
          f"rc={rc} out={out[-200:]}")
    rc2, out2, _ = run(["bash", "-c", script],
                       env={"GGML_SYCL_ENABLE_GRAPH": "0"}, timeout=60)
    check("export_env_policy: caller override wins (A/B control arm)",
          rc2 == 0 and "AFTER:0" in out2 and "overridden by caller" in out2,
          f"rc={rc2} out={out2[-200:]}")


# ---------------------------------------------------------------- 8. batch family

BATCH_PROFILES = ["serve-batch-echo", "serve-batch-long", "serve-batch-140k",
                  "serve-batch-deep", "serve-batch-wide"]


def t_batch_profiles():
    """The serve-batch family (design §1.4/§5.1): validate clean, build the
    right geometry/flags, ctx-split arithmetic explicit + correct."""
    import tempfile
    import yaml
    for name in BATCH_PROFILES:
        rc, out, err = cfg("validate", name)
        check(f"validate {name} exits 0", rc == 0, f"rc={rc} {err[-150:]} {out[-150:]}")
        rc2, out2, _ = cfg("validate", name, "--json")
        try:
            probs = json.loads(out2)["problems"]
        except Exception:
            probs = None
            check(f"validate {name} --json parses", False)
        if probs is not None:
            errs = [p for p in probs if p["severity"] == "ERROR"]
            check(f"{name}: 0 ERRORs", not errs,
                  "; ".join(p["rule"] for p in errs[:3]))
        # build twice -> deterministic
        rb1, o1, _ = cfg("build", name, "--json")
        rb2, o2, _ = cfg("build", name, "--json")
        check(f"build {name} deterministic", rb1 == 0 and rb2 == 0 and o1 == o2)
        if rb1 != 0:
            continue
        plan = json.loads(o1)
        a = plan["argv"]
        cs = plan["ctx_split"]
        # ctx-split arithmetic: per_slot_effective == ctx_size // n_parallel
        check(f"{name}: ctx_split per-slot arithmetic",
              cs["per_slot_effective"] == cs["ctx_size"] // cs["n_parallel"],
              str(cs))
        # declared ctx_per_slot (when present) == per-slot effective
        if cs["ctx_per_slot"] is not None:
            check(f"{name}: declared ctx_per_slot matches split",
                  cs["ctx_per_slot"] == cs["per_slot_effective"], str(cs))
        # flag lint: every flag in the pinned table
        tab = json.load(open(PINNED))
        known = set(tab["flags"].keys())
        unknown = [f for f in a
                   if (f.startswith("--") or (f.startswith("-") and len(f) == 2))
                   and f not in known]
        check(f"{name}: no invented flags", not unknown, str(unknown[:5]))
    # per-profile geometry assertions (the design §1.4 grid)
    geo = {  # name: (ctx_size, n_parallel, kv, expect_spec_default)
        "serve-batch-echo": (8192, 2, "f16", True),
        "serve-batch-long": (65536, 2, "f16", False),
        "serve-batch-140k": (143360, 1, "f16", False),
        "serve-batch-deep": (286720, 2, "q8_0", False),
        "serve-batch-wide": (32768, 4, "f16", False),
    }
    for name, (ctx, np_, kv, want_preset) in geo.items():
        rc, out, _ = cfg("build", name, "--json")
        if rc != 0:
            check(f"{name} geometry build", False, "build failed")
            continue
        plan = json.loads(out)
        a = plan["argv"]
        d = {}
        for i in range(len(a) - 1):
            if a[i].startswith("-"):
                d[a[i]] = a[i + 1]
        check(f"{name}: ctx/np/kv geometry",
              d.get("--ctx-size") == str(ctx) and d.get("-np") == str(np_)
              and d.get("--cache-type-k") == kv, str(d))
        if want_preset:
            check(f"{name}: emits --spec-default (single-source preset)",
                  "--spec-default" in a and "--spec-type" not in a)
        else:
            check(f"{name}: spec OFF (no spec flags)",
                  not any(x.startswith("--spec") for x in a))
    # echo carries the ngram guardrail WARNs (honest surfacing)
    rc, out, _ = cfg("validate", "serve-batch-echo", "--json")
    if rc == 0:
        warns = {p["rule"] for p in json.loads(out)["problems"]
                 if p["severity"] == "WARN"}
        for want in ("spec/warm-map-disclosure", "spec/json-collapse-note",
                     "spec/first-request-stamp"):
            check(f"echo warns {want}", want in warns, str(sorted(warns)))


def t_batch_negative():
    """Negative cases for the batch-family rules (ctx-split, preset-conflict,
    ngram-params, long-ctx-budget)."""
    import tempfile
    import yaml
    base = load_profile("serve-batch-echo")

    def run_mut(mut, rule, want_rc):
        p = json.loads(json.dumps(base))
        mut(p)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "mut.yaml")
            with open(path, "w") as f:
                yaml.safe_dump(p, f)
            rc, out, _ = cfg("validate", path, "--json")
            fired = False
            try:
                fired = any(pr["rule"] == rule
                            for pr in json.loads(out)["problems"])
            except Exception:
                fired = False
            check(f"negative: {rule}", fired and rc == want_rc,
                  f"rc={rc} want={want_rc} fired={fired}")

    # ctx-split mismatch: ctx_size 32768 but ctx_per_slot 4096 x np2 = 8192
    run_mut(lambda p: p["server"].update({"ctx_size": 32768}),
            "server/ctx-split", 1)
    # preset-conflict: def preset + explicit ngram param
    run_mut(lambda p: p["speculative"].update({"n_match": 24}),
            "spec/preset-conflict", 1)
    # ngram-params domain: n_min > n_max (preset removed)
    def _nmin(p):
        p["speculative"].pop("spec_preset", None)
        p["speculative"].update({"n_min": 64, "n_max": 48})
    run_mut(_nmin, "spec/ngram-params", 1)
    # long-ctx-budget: f16 ctx beyond the 262,144 frontier (on the 140k profile)
    base140 = load_profile("serve-batch-140k")

    def _over_f16(p):
        p["server"]["ctx_size"] = 286720
        p["server"]["ctx_per_slot"] = 286720  # consistent split, but f16 wall
    p = json.loads(json.dumps(base140))
    _over_f16(p)
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "mut140.yaml")
        with open(path, "w") as f:
            yaml.safe_dump(p, f)
        rc, out, _ = cfg("validate", path, "--json")
        fired = any(pr["rule"] == "spec/long-ctx-budget"
                    for pr in json.loads(out)["problems"])
        check("negative: spec/long-ctx-budget (f16 beyond frontier)",
              fired and rc == 1, f"rc={rc} fired={fired}")


# ------------------------------------------------- frozen product profile set
# The memo §1 frozen profile set (docs/PRODUCT-CONSOLIDATION-20261216.md §1,
# ratified §7.2 2026-12-16; operator-docs lane implements). Same pattern as
# t_batch_profiles: validate clean + build deterministic + no invented flags +
# the frozen geometry/spec-class assertions.
PRODUCT_PROFILES = ["serve-product", "serve-latency", "serve-code",
                    "serve-longctx"]


def t_product_profiles():
    """The frozen product set: validate clean (0 ERRORs), build deterministic,
    flag-lint clean, and the frozen per-profile geometry (port / ctx / np / KV
    tier / spec flags) per the memo §1 matrix + §7.2 ratifications."""
    for name in PRODUCT_PROFILES:
        rc, out, err = cfg("validate", name)
        check(f"validate {name} exits 0", rc == 0,
              f"rc={rc} {err[-150:]} {out[-150:]}")
        rc2, out2, _ = cfg("validate", name, "--json")
        try:
            probs = json.loads(out2)["problems"]
        except Exception:
            probs = None
            check(f"{name}: validate --json parses", False)
        if probs is not None:
            errs = [p for p in probs if p["severity"] == "ERROR"]
            check(f"{name}: 0 ERRORs", not errs,
                  "; ".join(p["rule"] for p in errs[:3]))
        rb1, o1, _ = cfg("build", name, "--json")
        rb2, o2, _ = cfg("build", name, "--json")
        check(f"build {name} deterministic", rb1 == 0 and rb2 == 0 and o1 == o2)
        if rb1 != 0:
            continue
        plan = json.loads(o1)
        a = plan["argv"]
        # ctx-split arithmetic: per_slot_effective == ctx_size // n_parallel
        cs = plan["ctx_split"]
        check(f"{name}: ctx_split per-slot arithmetic",
              cs["per_slot_effective"] == cs["ctx_size"] // cs["n_parallel"],
              str(cs))
        if cs["ctx_per_slot"] is not None:
            check(f"{name}: declared ctx_per_slot matches split",
                  cs["ctx_per_slot"] == cs["per_slot_effective"], str(cs))
        # flag lint: every flag in the pinned table
        tab = json.load(open(PINNED))
        known = set(tab["flags"].keys())
        unknown = [f for f in a
                   if (f.startswith("--") or (f.startswith("-") and len(f) == 2))
                   and f not in known]
        check(f"{name}: no invented flags", not unknown, str(unknown[:5]))
    # per-profile frozen-geometry assertions (the memo §1 matrix + §7.2 recs)
    geo = {  # name: (port, ctx_size, n_parallel, kv, expected spec flags)
        "serve-product": (8128, 8192, 1, "q8_0", []),
        "serve-latency": (8129, 8192, 1, "q8_0",
                          ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]),
        "serve-code": (8133, 4096, 1, "q8_0", ["--spec-default"]),
        "serve-longctx": (8134, 143360, 1, "q8_0", []),
    }
    for name, (port, ctx, np_, kv, want) in geo.items():
        rc, out, _ = cfg("build", name, "--json")
        if rc != 0:
            check(f"{name} geometry build", False, "build failed")
            continue
        a = json.loads(out)["argv"]
        d = {}
        for i in range(len(a) - 1):
            if a[i].startswith("-"):
                d[a[i]] = a[i + 1]
        check(f"{name}: port {port}", d.get("--port") == str(port),
              str(d.get("--port")))
        check(f"{name}: ctx-size {ctx}", d.get("--ctx-size") == str(ctx),
              str(d.get("--ctx-size")))
        check(f"{name}: -np {np_}", d.get("-np") == str(np_), str(d.get("-np")))
        check(f"{name}: kv tier {kv} (ratified §7.2 1c)",
              d.get("--cache-type-k") == kv and d.get("--cache-type-v") == kv,
              f"{d.get('--cache-type-k')}/{d.get('--cache-type-v')}")
        for w in want:
            check(f"{name}: emits {w}", w in a, " ".join(want))
        # the frozen product-set ports must not collide with the existing map
        # (8120 serving-dev / 8123-8127 batch family / 8130-8132 mtp_dv)
    ports = [8128, 8129, 8133, 8134]
    taken = [8100, 8120, 8123, 8124, 8125, 8126, 8127, 8130, 8131, 8132]
    check("frozen product ports do not collide with the existing map",
          not (set(ports) & set(taken)), str(set(ports) & set(taken)))


def main():
    print("== serving-config local tests (no GPU) ==")
    t_self_check()
    t_validate_profiles()
    t_negative_cases()
    t_determinism()
    t_slice_parity()
    t_serving_dev_content()
    t_flag_lint()
    t_serving_dev_sh()
    t_env_policy_shell()
    t_batch_profiles()
    t_batch_negative()
    t_product_profiles()
    print(f"\n{_n_pass} passed, {_n_fail} failed")
    sys.exit(1 if _n_fail else 0)


if __name__ == "__main__":
    main()
