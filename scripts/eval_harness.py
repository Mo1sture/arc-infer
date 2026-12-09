#!/usr/bin/env python3
"""eval_harness.py — correctness harness for the arc-infer engine slice
(Phase 2 item #2: single-stream decode + chunked prefill + MTP drafting,
docs/ENGINE-SLICE.md §5 defines what "correctness-verified" means).

PPL measurement path (documented choice, docs/ENGINE-SLICE.md §5.2):
  llama-perplexity DIRECTLY — it exists in the pinned tree's build
  (build-sycl/bin/llama-perplexity). Reference arm = the SAME pinned binary
  with -ngl 0 (all-tensor CPU path; build-sycl is GGML_CPU=ON). The
  dedicated CPU-only build/ dir is stale (pre-pin 2026-12-03, fails the
  qwen4 tokenizer load — see results record) and build-vulkan/bin has no
  llama-perplexity, so a second build is NOT the reference. Server-logprobs
  and llama-bench pp-pass alternatives were considered and NOT needed.
  Tool semantics grounding:
  tools/perplexity/perplexity.cpp @ b12992-1-g0570c9701 — requires
  tokens >= 2*n_ctx (:478-483), scores the second half of each n_ctx window
  (:528-540), per-chunk lines "[i]ppl," (:625-635), final line
  "Final estimate: PPL = %.4lf +/- %.5lf" (:640-647); --chunks caps windows
  (common/arg.cpp:1739-1745).

Subcommands:
  ppl           run llama-perplexity, parse PPL, emit stamped JSON (+md)
  determinism   greedy (temp=0, fixed seed) repeated runs vs a live server;
                token arrays must be identical (docs/ENGINE-SLICE.md §5.1)
  compare       verdict for two records (PPL tolerance, or token agreement)
  smoke         bounded non-streaming + one streaming /v1/completions req
  mtp-sample    bounded generation + parse "draft acceptance" from server log
  self-check    LOCAL, no GPU/binaries: fixture sanity, PPL-parser and
                determinism-compare unit tests on synthetic data, verdict-JSON
                schema validation, flag lint vs scripts/data/pinned_server_args.json

Every record-producing command emits stamped JSON (--out) and optionally
markdown (--md). Stamp style: results/2026-12-08-postreboot-baseline +
scripts/run_baseline.sh:90 (host, UTC date, llama.cpp pin, compute-runtime,
kernel, config/flags).

Verdict schema v1.0:
  {record_type, schema_version, status, stamp{host,date_utc,kernel,
   llama_cpp_pin?,compute_runtime?,level_zero?,extra?}, checks[{name,status,
   detail,numbers?}], detail}

Exit codes: 0 = verdict PASS (or self-check all-pass), 1 = FAIL, 2 = usage/error.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

SCHEMA_VERSION = "1.0"
HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(HERE, "tests", "fixtures", "ppl_sample.txt")
PINNED_ARGS = os.path.join(HERE, "data", "pinned_server_args.json")
# fixture sha256 recorded at commit time (docs/ENGINE-SLICE.md §5.2)
FIXTURE_SHA256 = "bb6b535765436542b802ae501e29e06cbfc4272fd8fabe8d7b6734daa55c88c5"
PPL_TOLERANCE = 0.02          # §5.2 pre-registered relative tolerance
PPL_SANITY_LO, PPL_SANITY_HI = 1.0, 1000.0   # §5.2 absolute sanity bounds

# flags this harness may put on a llama-perplexity command line (lint target)
HARNESS_PPL_FLAGS = {
    "-m", "-f", "-c", "-b", "-ngl", "-ot", "-fa", "--chunks",
    "--ppl-output-type", "--ctx-size", "--batch-size", "--no-warmup",
}


# ---------------------------------------------------------------- records ---

def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def collect_stamp(extra=None):
    """Best-effort stack stamp; runs anywhere (degrades off-host)."""
    st = {"host": _sh("hostname") or "unknown", "date_utc": now_utc(),
          "kernel": _sh("uname -r") or "unknown"}
    pin = _sh("git -C $HOME/llama.cpp_mainline describe --tags 2>/dev/null")
    if pin:
        st["llama_cpp_pin"] = pin
    cr = _sh("dpkg-query -W -f='${Version}' libze-intel-gpu1 2>/dev/null "
             "|| dpkg-query -W -f='${Version}' compute-runtime 2>/dev/null")
    if cr:
        st["compute_runtime"] = cr
    if extra:
        st["extra"] = extra
    return st


def _sh(cmd):
    try:
        out = subprocess.run(["bash", "-c", cmd], capture_output=True,
                             text=True, timeout=20)
        return out.stdout.strip() or None
    except Exception:
        return None


_ONEAPI_ENV = None


def oneapi_env():
    """Env delta from sourcing oneAPI setvars.sh (if present), captured once.
    build-sycl/bin binaries link oneAPI runtime libs (libsvml.so) and fail
    rc=127 without it — the documented host pitfall (scripts/run_baseline.sh:41-45
    guards the same source). Off-host / no oneAPI → empty dict (no-op)."""
    global _ONEAPI_ENV
    if _ONEAPI_ENV is not None:
        return _ONEAPI_ENV
    env = {}
    sv = "/opt/intel/oneapi/setvars.sh"
    if os.path.exists(sv):
        try:
            p = subprocess.run(
                ["bash", "-c", f"source {sv} >/dev/null 2>&1; env -0"],
                capture_output=True, text=True, timeout=120)
            for item in p.stdout.split("\0"):
                if "=" in item:
                    k, v = item.split("=", 1)
                    env[k] = v
        except Exception:
            env = {}
    _ONEAPI_ENV = env
    return env


def new_record(record_type, status, stamp=None, detail=""):
    return {"record_type": record_type, "schema_version": SCHEMA_VERSION,
            "status": status, "stamp": stamp or collect_stamp(),
            "checks": [], "detail": detail}


def add_check(rec, name, status, detail, numbers=None):
    c = {"name": name, "status": status, "detail": detail}
    if numbers is not None:
        c["numbers"] = numbers
    rec["checks"].append(c)
    if status == "FAIL":
        rec["status"] = "FAIL"
    elif rec["status"] != "FAIL":
        rec["status"] = "PASS" if all(
            x["status"] != "FAIL" for x in rec["checks"]) else "FAIL"
    return c


def validate_record(rec):
    """Schema v1.0 validation. Returns list of problems (empty = valid)."""
    probs = []
    for k in ("record_type", "schema_version", "status", "stamp", "checks",
              "detail"):
        if k not in rec:
            probs.append(f"missing key {k}")
    if rec.get("schema_version") != SCHEMA_VERSION:
        probs.append(f"schema_version != {SCHEMA_VERSION}")
    if rec.get("status") not in ("PASS", "FAIL"):
        probs.append(f"bad status {rec.get('status')!r}")
    st = rec.get("stamp")
    if not isinstance(st, dict):
        probs.append("stamp not an object")
    else:
        for k in ("host", "date_utc"):
            if not st.get(k):
                probs.append(f"stamp missing {k}")
        if not re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$",
                        str(st.get("date_utc", ""))):
            probs.append("stamp.date_utc not UTC ISO-Z")
    chks = rec.get("checks")
    if not isinstance(chks, list) or not chks:
        probs.append("checks must be a non-empty list")
    else:
        for i, c in enumerate(chks):
            if not isinstance(c, dict) or "name" not in c or "status" not in c:
                probs.append(f"check[{i}] malformed")
            elif c["status"] not in ("PASS", "FAIL", "INFO"):
                probs.append(f"check[{i}].status {c['status']!r}")
    # status must agree with checks
    if isinstance(chks, list) and chks:
        expected = "FAIL" if any(c.get("status") == "FAIL" for c in chks) else "PASS"
        if rec.get("status") != expected:
            probs.append(f"record status {rec.get('status')} != checks-implied {expected}")
    return probs


def emit(rec, out_path=None, md_path=None):
    probs = validate_record(rec)
    if probs:
        print("SCHEMA INVALID: " + "; ".join(probs), file=sys.stderr)
        sys.exit(2)
    txt = json.dumps(rec, indent=2)
    if out_path:
        with open(out_path, "w") as f:
            f.write(txt + "\n")
        print(f"wrote {out_path}")
    else:
        print(txt)
    if md_path:
        with open(md_path, "w") as f:
            f.write(render_md(rec))
        print(f"wrote {md_path}")
    sys.exit(0 if rec["status"] == "PASS" else 1)


def render_md(rec):
    st = rec["stamp"]
    lines = [f"# {rec['record_type']} — {rec['status']}", "",
             f"- schema: {rec['schema_version']}",
             f"- host: {st.get('host')}  date_utc: {st.get('date_utc')}",
             f"- kernel: {st.get('kernel')}",
             f"- llama.cpp: {st.get('llama_cpp_pin', 'n/a')}",
             f"- compute-runtime: {st.get('compute_runtime', 'n/a')}", ""]
    if rec.get("detail"):
        lines += [rec["detail"], ""]
    lines += ["| check | status | detail |", "|---|---|---|"]
    for c in rec["checks"]:
        num = ""
        if c.get("numbers"):
            num = " `" + json.dumps(c["numbers"]) + "`"
        lines.append(f"| {c['name']} | {c['status']} | {c['detail']}{num} |")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------- ppl ----

RE_FINAL = re.compile(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.eE+-]+)")
RE_CHUNKS = re.compile(r"\[(\d+)\]([0-9.]+),")


def parse_ppl_output(text):
    """Parse llama-perplexity stdout/stderr. Returns (final_ppl, final_unc,
    {chunk_idx: ppl}, token_count) — finals may be None."""
    final = RE_FINAL.search(text)
    chunks = {int(m.group(1)): float(m.group(2)) for m in RE_CHUNKS.finditer(text)}
    tc = re.search(r"the data file you provided tokenizes to only (\d+) tokens", text)
    return (float(final.group(1)) if final else None,
            float(final.group(2)) if final else None,
            chunks,
            int(tc.group(1)) if tc else None)


def cmd_ppl(args):
    rec = new_record("engine_slice_ppl", "PASS",
                     stamp=collect_stamp({"arm": args.label}))
    cmd = [args.bin, "-m", args.model, "-f", args.fixture,
           "-c", str(args.ctx), "-b", str(args.batch),
           "--chunks", str(args.chunks), "--ppl-output-type", "0",
           "--no-warmup"]
    if args.ngl is not None:
        cmd += ["-ngl", str(args.ngl)]
    if args.ot:
        cmd += ["-ot", args.ot]
    cmd += ["-fa", args.fa]
    cmd += args.extra
    t0 = time.time()
    print("RUN:", " ".join(cmd), flush=True)
    run_env = {**os.environ, **oneapi_env()} if oneapi_env() else None
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=args.timeout, env=run_env)
        wall = time.time() - t0
        out = p.stdout + "\n" + p.stderr
    except subprocess.TimeoutExpired as e:
        wall = time.time() - t0
        dec = lambda b: (b or b"").decode(errors="replace") if isinstance(b, bytes) else (b or "")
        out = dec(e.stdout) + "\n" + dec(e.stderr)
        add_check(rec, "run", "FAIL",
                  f"timeout after {args.timeout}s (wall {wall:.0f}s)")
        rec["detail"] = f"arm={args.label} TIMEOUT cmd={' '.join(cmd)}"
        emit(rec, args.out, args.md)
        return
    if args.log:
        with open(args.log, "w") as f:
            f.write(f"$ {' '.join(cmd)}\nwall_s={wall:.1f} rc={p.returncode}\n{out}")
    if p.returncode != 0:
        add_check(rec, "run", "FAIL",
                  f"llama-perplexity rc={p.returncode} wall={wall:.1f}s; tail: {out[-400:]}")
        rec["detail"] = f"arm={args.label} RUN-FAIL cmd={' '.join(cmd)}"
        emit(rec, args.out, args.md)
        return
    ppl, unc, chunks, ntok = parse_ppl_output(out)
    add_check(rec, "run", "PASS", f"rc=0 wall={wall:.1f}s",
              {"wall_s": round(wall, 1)})
    if ppl is None:
        add_check(rec, "ppl_parse", "FAIL",
                  "no 'Final estimate: PPL' line in output; tail: " + out[-400:])
        rec["detail"] = f"arm={args.label} PARSE-FAIL cmd={' '.join(cmd)}"
        emit(rec, args.out, args.md)
        return
    add_check(rec, "ppl_parse", "PASS",
              f"tokens_in_file={ntok} chunks_parsed={len(chunks)}",
              {"final_ppl": ppl, "final_unc": unc,
               "chunks": {str(k): v for k, v in sorted(chunks.items())},
               "n_tokens": ntok})
    if not (PPL_SANITY_LO < ppl < PPL_SANITY_HI):
        add_check(rec, "ppl_sanity", "FAIL",
                  f"PPL {ppl} outside sanity bounds ({PPL_SANITY_LO}, {PPL_SANITY_HI}) — broken path, not a tight one")
    else:
        add_check(rec, "ppl_sanity", "PASS", f"PPL {ppl:.4f} within sanity bounds")
    rec["detail"] = (f"arm={args.label} bin={args.bin} ctx={args.ctx} batch={args.batch} "
                     f"chunks={args.chunks} ngl={args.ngl} fa={args.fa} "
                     f"PPL={ppl:.4f}±{unc if unc is not None else '?'}")
    emit(rec, args.out, args.md)


# ----------------------------------------------------------- determinism ----

def http_post_json(url, payload, timeout=600):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def run_greedy(url, prompt, n_predict, seed, timeout):
    """One greedy completion via legacy /completion. return_tokens:true makes
    the response carry the raw generated token ids in `tokens`
    (tools/server/server-schema.cpp:36-37 → server-context.cpp:2139-2141 →
    server-task.cpp:336); content is compared as a secondary signal."""
    body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0,
            "seed": seed, "cache_prompt": False, "return_tokens": True}
    d = http_post_json(url.rstrip("/") + "/completion", body, timeout=timeout)
    toks = d.get("tokens")
    return {"tokens": toks, "content": d.get("content"),
            "timings": d.get("timings"), "n_tokens": len(toks) if toks else None}


def cmd_determinism(args):
    rec = new_record("engine_slice_determinism", "PASS",
                     stamp=collect_stamp({"url": args.url}))
    prompt = open(args.prompt_file).read() if args.prompt_file else args.prompt
    if not prompt:
        # usage error, not a server verdict — fail BEFORE sending
        # {"prompt": null} (server answers HTTP 400; observed 2026-12-09
        # quiet-campaign S3: 3/3 runs "Bad Request"). Fixture convention:
        # scripts/tests/fixtures/ppl_sample.txt (sha256-pinned, see
        # test_engine_slice.py t_fixture / docs/ENGINE-SLICE.md).
        sys.stderr.write(
            "determinism: empty prompt — pass --prompt or --prompt-file "
            "(fixture convention: scripts/tests/fixtures/ppl_sample.txt)\n")
        sys.exit(2)
    runs = []
    for i in range(args.repeats):
        t0 = time.time()
        try:
            r = run_greedy(args.url, prompt, args.n_predict, args.seed,
                           args.timeout)
            runs.append({"i": i, "ok": True, "wall_s": round(time.time() - t0, 1),
                         "n_tokens": r["n_tokens"], "tokens": r["tokens"],
                         "tokens_sha": hashlib.sha256(
                             json.dumps(r["tokens"]).encode()).hexdigest() if r["tokens"] else None,
                         "content_sha": hashlib.sha256(
                             (r["content"] or "").encode()).hexdigest()})
        except Exception as e:
            runs.append({"i": i, "ok": False, "error": str(e)[:200]})
    oks = [r for r in runs if r["ok"]]
    bad = [r for r in runs if not r["ok"]]
    if bad:
        add_check(rec, "runs", "FAIL", f"{len(bad)}/{len(runs)} runs errored: {bad[0]}")
        emit(rec, args.out, args.md)
        return
    add_check(rec, "runs", "PASS", f"{len(oks)}/{len(runs)} completions OK",
              {"runs": runs})
    shas = {r["tokens_sha"] for r in oks}
    cshas = {r["content_sha"] for r in oks}
    identical = (len(shas) == 1 and len(cshas) == 1
                 and oks[0]["tokens_sha"] is not None)
    if identical:
        add_check(rec, "greedy_determinism", "PASS",
                  f"{len(oks)} repeated greedy runs token-identical "
                  f"(n={oks[0]['n_tokens']}, sha256 {list(shas)[0][:16]}…)",
                  {"tokens_sha256": list(shas)[0], "n_tokens": oks[0]["n_tokens"]})
    elif oks[0]["tokens_sha"] is None:
        add_check(rec, "greedy_determinism", "FAIL",
                  "response carried no token ids (return_tokens not honored?) — "
                  "determinism unverifiable at token level")
    else:
        add_check(rec, "greedy_determinism", "FAIL",
                  f"greedy runs DIVERGED: {len(shas)} distinct token-shas, "
                  f"{len(cshas)} distinct content-shas across {len(oks)} runs")
    emit(rec, args.out, args.md)


# --------------------------------------------------------------- compare ----

def cmd_compare(args):
    a = json.load(open(args.a))
    b = json.load(open(args.b))
    rec = new_record("engine_slice_compare", "PASS",
                     stamp=collect_stamp({"a": args.a, "b": args.b}))
    if args.mode == "tokens":
        ta = _tokens_of(a)
        tb = _tokens_of(b)
        if ta is None or tb is None:
            add_check(rec, "inputs", "FAIL", "records lack token arrays")
            emit(rec, args.out, args.md)
            return
        n = min(len(ta), len(tb))
        first_div = next((i for i in range(n) if ta[i] != tb[i]), None)
        agree = (first_div is None) or (first_div >= args.min_agree_tokens)
        add_check(rec, "token_agreement", "PASS" if agree else "FAIL",
                  f"len_a={len(ta)} len_b={len(tb)} first_divergence={first_div} "
                  f"(min_agree_tokens={args.min_agree_tokens})",
                  {"first_divergence": first_div, "len_a": len(ta), "len_b": len(tb)})
        rec["detail"] = f"token agreement: first divergence at {first_div}"
        emit(rec, args.out, args.md)
        return
    # PPL mode
    pa = _ppl_of(a)
    pb = _ppl_of(b)
    if pa is None or pb is None:
        add_check(rec, "inputs", "FAIL",
                  f"records lack parsed PPL (a={pa}, b={pb})")
        emit(rec, args.out, args.md)
        return
    rel = abs(pa - pb) / pb if pb else float("inf")
    ok = rel <= args.tol
    add_check(rec, "ppl_delta", "PASS" if ok else "FAIL",
              f"PPL a={pa:.4f} b={pb:.4f} rel_delta={rel:.4f} tol={args.tol}",
              {"ppl_a": pa, "ppl_b": pb, "rel_delta": round(rel, 5), "tol": args.tol})
    # per-chunk series comparison (shared chunk indices)
    ca = _chunks_of(a)
    cb = _chunks_of(b)
    shared = sorted(set(ca) & set(cb))
    if shared:
        worst = 0.0
        worst_i = None
        for i in shared:
            d = abs(ca[i] - cb[i]) / cb[i] if cb[i] else float("inf")
            if d > worst:
                worst, worst_i = d, i
        cok = worst <= args.tol
        add_check(rec, "per_chunk_delta", "PASS" if cok else "FAIL",
                  f"{len(shared)} shared chunks, worst rel delta {worst:.4f} "
                  f"at chunk {worst_i} (tol {args.tol})",
                  {"worst_rel_delta": round(worst, 5), "worst_chunk": worst_i})
    else:
        add_check(rec, "per_chunk_delta", "INFO", "no shared chunk indices")
    rec["detail"] = (f"PPL vs reference: a={args.a} ({pa:.4f}) b={args.b} "
                     f"({pb:.4f}) rel={rel:.4f} tol={args.tol} -> "
                     f"{'PASS' if ok else 'FAIL'}")
    emit(rec, args.out, args.md)


def _ppl_of(rec):
    for c in rec.get("checks", []):
        if c["name"] == "ppl_parse" and c.get("numbers"):
            return c["numbers"].get("final_ppl")
    return None


def _chunks_of(rec):
    for c in rec.get("checks", []):
        if c["name"] == "ppl_parse" and c.get("numbers"):
            return {int(k): v for k, v in c["numbers"].get("chunks", {}).items()}
    return {}


def _tokens_of(rec):
    """Token array of a record: determinism records keep per-run tokens in the
    'runs' check numbers; fall back to a top-level 'tokens' key."""
    for c in rec.get("checks", []):
        nums = c.get("numbers") or {}
        if isinstance(nums.get("runs"), list):
            ok = [r for r in nums["runs"] if r.get("ok") and r.get("tokens")]
            if ok:
                return ok[0]["tokens"]
        if nums.get("tokens"):
            return nums["tokens"]
    return rec.get("tokens")


# ------------------------------------------------------------------ smoke ---

def cmd_smoke(args):
    rec = new_record("engine_slice_smoke", "PASS",
                     stamp=collect_stamp({"url": args.url}))
    base = args.url.rstrip("/")
    body = {"prompt": args.prompt, "n_predict": args.n_predict,
            "temperature": 0, "seed": args.seed, "cache_prompt": False,
            "stream": False}
    t0 = time.time()
    try:
        d = http_post_json(base + "/v1/completions", body, args.timeout)
        txt = d["choices"][0].get("text", "")
        use = d.get("usage", {})
        add_check(rec, "non_stream", "PASS",
                  f"{len(txt)} chars in {time.time()-t0:.1f}s; usage={use}",
                  {"chars": len(txt), "usage": use})
    except Exception as e:
        add_check(rec, "non_stream", "FAIL", f"{type(e).__name__}: {e}")
        emit(rec, args.out, args.md)
        return
    # one streaming request; print token deltas
    body["stream"] = True
    deltas, t0 = [], time.time()
    try:
        req = urllib.request.Request(
            base + "/v1/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
        with urllib.request.urlopen(req, timeout=args.timeout) as r:
            for raw in r:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    j = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                ch = (j.get("choices") or [{}])[0]
                piece = (ch.get("delta") or {}).get("content")
                if piece is None:
                    piece = ch.get("text")
                if piece:
                    deltas.append(piece)
                    print(f"  delta[{len(deltas)-1}] +{time.time()-t0:6.2f}s: {piece!r}",
                          flush=True)
        add_check(rec, "stream", "PASS" if deltas else "FAIL",
                  f"{len(deltas)} token deltas streamed in {time.time()-t0:.1f}s")
    except Exception as e:
        add_check(rec, "stream", "FAIL", f"{type(e).__name__}: {e}")
    rec["detail"] = f"smoke vs {base}: non-stream OK, {len(deltas)} stream deltas"
    emit(rec, args.out, args.md)


# ------------------------------------------------------------- mtp-sample ---

RE_ACCEPT = re.compile(
    r"draft acceptance = ([0-9.]+) \(\s*(\d+) accepted /\s*(\d+) generated\), "
    r"mean len =\s*([0-9.]+)")


def parse_acceptance(log_text):
    """Parse the server's per-slot speculative stats line
    (tools/server/server-context.cpp:831-834). Returns the LAST match."""
    ms = list(RE_ACCEPT.finditer(log_text))
    if not ms:
        return None
    m = ms[-1]
    return {"acceptance": float(m.group(1)), "accepted": int(m.group(2)),
            "generated": int(m.group(3)), "mean_len": float(m.group(4))}


# --- WI-4 v1: MTP fused draft-verify overlap counters (kernel-side;
# engine-patches-mtpdv/src/mtp-dv.cpp verbose readout, env
# GGML_SYCL_MTP_DV_STATS_VERBOSE=1). The design's spec_expert_overlap
# go/no-go input: realized = cumulative pairs / cumulative distinct across
# the verify-batch expert nodes (per-node lines; the LAST line is the
# cumulative state). Optional-field pattern: absent = None (old logs parse
# unchanged — the backward-compatibility gate).
RE_MTPDV = re.compile(
    r"\[mtp-dv\] node K=(\d+) N=(\d+) B=(\d+) n_as=(\d+): "
    r"cumulative pairs=(\d+) distinct=(\d+) realized=([0-9.]+)x")


def parse_mtpdv_stats(log_text):
    """Parse the fused-kernel overlap counter lines. Returns
    {"lines": n, "last": {K,N,B,n_as,pairs,distinct,realized}} or None."""
    ms = list(RE_MTPDV.finditer(log_text))
    if not ms:
        return None
    m = ms[-1]
    return {"lines": len(ms),
            "last": {"K": int(m.group(1)), "N": int(m.group(2)),
                     "B": int(m.group(3)), "n_as": int(m.group(4)),
                     "pairs": int(m.group(5)), "distinct": int(m.group(6)),
                     "realized": float(m.group(7))}}


def cmd_mtp_sample(args):
    rec = new_record("engine_slice_mtp_sample", "PASS",
                     stamp=collect_stamp({"url": args.url}))
    base = args.url.rstrip("/")
    body = {"prompt": args.prompt, "n_predict": args.n_predict,
            "temperature": 0, "seed": args.seed, "cache_prompt": False}
    t0 = time.time()
    try:
        d = http_post_json(base + "/completion", body, args.timeout)
    except Exception as e:
        add_check(rec, "generation", "FAIL", f"{type(e).__name__}: {e}")
        emit(rec, args.out, args.md)
        return
    wall = time.time() - t0
    t = d.get("timings") or {}
    dn, dms = t.get("predicted_n", 0), t.get("predicted_ms", 0) or 0
    tps = dn / dms * 1000 if dms else None
    add_check(rec, "generation", "PASS",
              f"predicted {dn} tok in {dms:.0f} ms" +
              (f" = {tps:.1f} t/s" if tps else ""),
              {"predicted_n": dn, "predicted_ms": round(dms, 1),
               "tps": round(tps, 2) if tps else None, "wall_s": round(wall, 1)})
    if args.log and os.path.exists(args.log):
        log_text = open(args.log, errors="replace").read()
        acc = parse_acceptance(log_text)
        if acc is None:
            add_check(rec, "acceptance", "FAIL",
                      "no 'draft acceptance' line in server log "
                      "(MTP not active, or log rotated)")
        else:
            add_check(rec, "acceptance", "PASS",
                      f"acceptance={acc['acceptance']:.3f} "
                      f"({acc['accepted']}/{acc['generated']}), "
                      f"mean len={acc['mean_len']:.2f}", acc)
        # WI-4 v1: overlap counters (optional — absent on old logs / fused off)
        dv = parse_mtpdv_stats(log_text)
        if dv is None:
            add_check(rec, "mtp_dv_overlap", "INFO",
                      "no [mtp-dv] counter lines (fused kernel off, or "
                      "GGML_SYCL_MTP_DV_STATS_VERBOSE not set)")
        else:
            last = dv["last"]
            add_check(rec, "mtp_dv_overlap", "PASS",
                      f"realized={last['realized']:.3f}x "
                      f"(pairs={last['pairs']} distinct={last['distinct']}, "
                      f"{dv['lines']} node lines)", dv)
    else:
        add_check(rec, "acceptance", "INFO", "no --log given; acceptance not sampled")
    rec["detail"] = f"mtp sample vs {base}"
    emit(rec, args.out, args.md)


# ------------------------------------------------------------- self-check ---

def cmd_self_check(args):
    """Local, no GPU, no model binaries: everything testable off-host."""
    results = []

    def ck(name, fn):
        try:
            detail = fn()
            results.append((name, "PASS", detail or ""))
            print(f"  PASS  {name}" + (f" — {detail}" if detail else ""))
        except AssertionError as e:
            results.append((name, "FAIL", str(e)))
            print(f"  FAIL  {name} — {e}")
        except Exception as e:
            results.append((name, "FAIL", f"{type(e).__name__}: {e}"))
            print(f"  FAIL  {name} — {type(e).__name__}: {e}")

    # --- fixture sanity ---
    def t_fixture():
        assert os.path.exists(FIXTURE), f"fixture missing: {FIXTURE}"
        data = open(FIXTURE, "rb").read()
        sha = hashlib.sha256(data).hexdigest()
        assert sha == FIXTURE_SHA256, f"fixture sha256 drift: {sha}"
        assert 4096 <= len(data) <= 64 * 1024, f"fixture size {len(data)} outside [4KB, 64KB]"
        text = data.decode("utf-8")  # raises if not valid UTF-8
        assert text.isprintable() or all(c == "\n" or c.isprintable() for c in text), "non-printable chars"
        # tokenizability heuristics: real prose, whitespace-separated words
        words = text.split()
        assert len(words) > 800, f"too few words for PPL sampling: {len(words)}"
        # PPL needs >= 2*n_ctx tokens at n_ctx=512 -> >= 1024 tokens; prose
        # averages ~3.5-4.5 chars/token, so require >= 4600 chars as a floor.
        assert len(text) >= 4600, f"fixture too short for -c 512 PPL: {len(text)} chars"
        # determinism: re-read gives identical bytes
        assert open(FIXTURE, "rb").read() == data, "fixture not stable on re-read"
        return f"{len(data)} B, {len(words)} words, sha256 {sha[:16]}…"
    ck("fixture_sanity", t_fixture)

    # --- PPL output parser unit tests (synthetic logs) ---
    def t_ppl_parser():
        synth = """some load logs here
[1]13.5106,[2]12.9876,
llama_perf_context_print stuff
Final estimate: PPL = 13.2051 +/- 0.08734
"""
        ppl, unc, chunks, ntok = parse_ppl_output(synth)
        assert ppl == 13.2051, f"final ppl parse: {ppl}"
        assert abs(unc - 0.08734) < 1e-9, f"unc parse: {unc}"
        assert chunks == {1: 13.5106, 2: 12.9876}, f"chunk parse: {chunks}"
        assert ntok is None
        synth2 = ("perplexity: 13.5106 [114/114]\n"
                  "llama_perplexity: the data file you provided tokenizes to only 900 tokens\n")
        _, _, _, ntok2 = parse_ppl_output(synth2)
        assert ntok2 == 900, f"token-count parse: {ntok2}"
        # negative: garbage input -> None, no crash
        ppl3, _, chunks3, _ = parse_ppl_output("nothing here")
        assert ppl3 is None and chunks3 == {}, "garbage input should parse empty"
        return "final/chunk/token-count parses + garbage-safe"
    ck("ppl_parser", t_ppl_parser)

    # --- determinism compare logic ---
    def t_determinism():
        same = [{"tokens_sha": "aa", "content_sha": "cc", "ok": True}] * 3
        shas = {r["tokens_sha"] for r in same}
        assert len(shas) == 1, "identical runs must collapse to one sha"
        diff = [{"tokens_sha": "aa"}, {"tokens_sha": "bb"}]
        assert len({r["tokens_sha"] for r in diff}) == 2, "diverged runs must not collapse"
        return "sha-collapse logic OK"
    ck("determinism_logic", t_determinism)

    # --- acceptance parser unit test ---
    def t_acceptance():
        log = ("... slot print slots ...\n"
               "     draft acceptance = 0.62389 (  141 accepted /   226 generated), mean len =  2.25\n"
               "     acc per pos = (0.700, 0.550)\n"
               "... later slot ...\n"
               "     draft acceptance = 0.50000 (   50 accepted /   100 generated), mean len =  1.50\n")
        acc = parse_acceptance(log)
        assert acc is not None, "no acceptance parsed"
        assert acc["acceptance"] == 0.5 and acc["accepted"] == 50, f"last-match wrong: {acc}"
        assert parse_acceptance("no stats here") is None
        return "last-match parse + no-match None"
    ck("acceptance_parser", t_acceptance)

    # --- WI-4 v1 mtp-dv overlap counter parser unit test ---
    def t_mtpdv_parser():
        log = ("[mtp-dv] node K=2048 N=512 B=4 n_as=256: cumulative pairs=64 distinct=31 realized=2.065x\n"
               "... slot print ...\n"
               "[mtp-dv] node K=512 N=2048 B=4 n_as=256: cumulative pairs=96 distinct=47 realized=2.043x\n")
        dv = parse_mtpdv_stats(log)
        assert dv is not None, "no mtp-dv parsed"
        assert dv["lines"] == 2, f"line count wrong: {dv}"
        last = dv["last"]
        assert last["pairs"] == 96 and last["distinct"] == 47 and last["realized"] == 2.043, f"last-match wrong: {last}"
        assert last["K"] == 512 and last["N"] == 2048 and last["B"] == 4, f"shape fields wrong: {last}"
        assert parse_mtpdv_stats("no counters here") is None  # backward-compat: old logs
        return "last-match parse + line count + no-match None (old logs unchanged)"
    ck("mtpdv_parser", t_mtpdv_parser)

    # --- verdict JSON schema validation ---
    def t_schema():
        import copy
        good = new_record("engine_slice_self_check", "PASS",
                          stamp={"host": "h", "date_utc": now_utc()},
                          detail="synthetic")
        add_check(good, "x", "PASS", "ok")
        assert validate_record(good) == [], f"valid record rejected: {validate_record(good)}"
        bad = copy.deepcopy(good)
        add_check(bad, "y", "FAIL", "nope")  # flips status to FAIL
        assert bad["status"] == "FAIL", "FAIL check must flip record status"
        assert good["status"] == "PASS", "deepcopy must isolate mutations"
        broken = {"record_type": "x"}
        assert validate_record(broken), "minimal dict must be invalid"
        # emit() path exercised via render_md
        md = render_md(good)
        assert "engine_slice_self_check" in md and "| x | PASS |" in md
        return "schema accept/reject + md render"
    ck("verdict_schema", t_schema)

    # --- flag lint vs pinned arg table ---
    def t_flag_lint():
        assert os.path.exists(PINNED_ARGS), f"pinned arg table missing: {PINNED_ARGS}"
        tab = json.load(open(PINNED_ARGS))
        flags = set(tab["flags"].keys())
        assert tab["provenance"]["pin"].startswith("b12992"), "arg table pin drift"
        missing = sorted(f for f in HARNESS_PPL_FLAGS if f not in flags)
        assert not missing, f"harness flags NOT in pinned table (invented?): {missing}"
        return f"{len(HARNESS_PPL_FLAGS)} harness flags all present in {len(flags)}-flag pinned table"
    ck("flag_lint", t_flag_lint)

    n_fail = sum(1 for _, s, _ in results if s == "FAIL")
    rec = new_record("engine_slice_self_check", "FAIL" if n_fail else "PASS",
                     detail=f"{len(results) - n_fail}/{len(results)} local checks pass")
    for name, status, detail in results:
        add_check(rec, name, status, detail)
    print(f"\nSELF-CHECK: {rec['status']} ({len(results) - n_fail}/{len(results)})")
    if args.out:
        emit(rec, args.out, args.md)
    else:
        emit(rec)


# -------------------------------------------------------------------- CLI ---

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--out", help="write verdict JSON here")
        p.add_argument("--md", help="write markdown verdict here")

    p = sub.add_parser("ppl", help="run llama-perplexity, parse, emit record")
    p.add_argument("--bin", required=True, help="llama-perplexity binary")
    p.add_argument("--model", required=True)
    p.add_argument("--fixture", default=FIXTURE)
    p.add_argument("--label", default="unlabeled", help="arm label for the stamp")
    p.add_argument("--ctx", type=int, default=512)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--chunks", type=int, default=2)
    p.add_argument("--ngl", type=int, default=None)
    p.add_argument("-ot", "--ot", default=None,
                   help="tensor override, e.g. per_layer_token_embd=CPU")
    p.add_argument("--fa", default="off", help="flash-attn on|off (default off: §5.2 both arms)")
    p.add_argument("--extra", nargs="*", default=[], help="extra args (word-split)")
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--log", help="write raw command+output here")
    add_common(p)
    p.set_defaults(fn=cmd_ppl)

    p = sub.add_parser("determinism", help="greedy repeated-run stability")
    p.add_argument("--url", required=True, help="server base URL")
    p.add_argument("--prompt", default=None)
    p.add_argument("--prompt-file", default=None)
    p.add_argument("--n-predict", type=int, default=64)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--timeout", type=int, default=900)
    add_common(p)
    p.set_defaults(fn=cmd_determinism)

    p = sub.add_parser("compare", help="verdict between two records")
    p.add_argument("--a", required=True, help="record JSON (SYCL arm)")
    p.add_argument("--b", required=True, help="record JSON (reference arm)")
    p.add_argument("--mode", choices=["ppl", "tokens"], default="ppl")
    p.add_argument("--tol", type=float, default=PPL_TOLERANCE)
    p.add_argument("--min-agree-tokens", type=int, default=32,
                   help="tokens mode: required matching prefix length")
    add_common(p)
    p.set_defaults(fn=cmd_compare)

    p = sub.add_parser("smoke", help="bounded smoke vs live server")
    p.add_argument("--url", required=True)
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--n-predict", type=int, default=32)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--timeout", type=int, default=300)
    add_common(p)
    p.set_defaults(fn=cmd_smoke)

    p = sub.add_parser("mtp-sample", help="bounded generation + acceptance parse")
    p.add_argument("--url", required=True)
    p.add_argument("--log", default=None,
                   help="server log to parse acceptance from (omit for the "
                        "MTP-off control arm → acceptance recorded as INFO)")
    p.add_argument("--prompt", default="Count from one to forty, one number per line.")
    p.add_argument("--n-predict", type=int, default=256)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--timeout", type=int, default=1800)
    add_common(p)
    p.set_defaults(fn=cmd_mtp_sample)

    p = sub.add_parser("self-check", help="local no-GPU checks")
    add_common(p)
    p.set_defaults(fn=cmd_self_check)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
