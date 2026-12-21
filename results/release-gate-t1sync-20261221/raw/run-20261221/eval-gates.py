#!/usr/bin/env python3
"""eval-gates.py — release-gate verdict evaluator (results/release-gate-t1sync-20261221).
Usage: eval-gates.py <window-dir> <gate-a|gate-b|gate-bctrl|gate-c>
Parses arm_index.csv (position-based: leading fields + TRAILING negative indices,
the unquoted-sibling caveat), per-arm server logs, det.json records, and bench
logs. Emits the gate verdict table + verdict-<mode>.json.
Fixes vs v1: (a) gate-a used master-flip column indices — this driver added
port+kv columns, so fa_total/fa_ns2/tokens_sha moved; now leading 10-13 + the
stable trailing 7 via negative indices (RELEASE-GATES §1.4 position-based rule).
(b) gate-b reads det.json per-run tokens_sha (the arm_index sha column was empty
because a DIVERGED greedy_determinism check carries no numbers block). (c) gate-c
parses the bench LOGS directly (robust UTF-8 ± handling — the recorded parse trap).
"""
import csv, json, re, sys, os, glob, statistics

WD, MODE = sys.argv[1], sys.argv[2]
IDX = os.path.join(WD, "arm_index.csv")

def rows():
    if not os.path.exists(IDX): return []
    with open(IDX) as f:
        return [r for r in csv.reader(f)][1:]

def val(r, i):
    return r[i] if r and i < len(r) else "?"

def probe_class(pv):
    m = re.match(r"([0-9.]+)", pv or "")
    if not m: return "DEGRADED"
    v = float(m.group(1))
    return "QUIET" if v <= 6.2 else ("MARGINAL" if v <= 12.0 else "DEGRADED")

def grep_log(arm, pat):
    p = os.path.join(WD, arm, "server.log")
    if not os.path.exists(p): return 0
    n = 0
    with open(p, errors="replace") as f:
        for line in f:
            if re.search(pat, line, re.I): n += 1
    return n

verdicts, fails = [], []
def gate(name, cond, detail):
    verdicts.append(("PASS" if cond else "FAIL", name, detail))
    if not cond: fails.append(name)

R = {r[0]: r for r in rows() if r}

# ---------------- GATE A ----------------
if MODE == "gate-a":
    # leading fields stable: rc_load=10 rc_client=11 probe_pre=12 probe_post=13
    # trailing 7 (negative, sibling-comma-safe): tokens_sha=-7 fa_total=-6 fa_ns1=-5 fa_ns2=-4
    a0 = R.get("A0_preflight")
    gate("A0-preflight", a0 and val(a0,10)=="0" and val(a0,11)=="0"
         and probe_class(val(a0,12))=="QUIET" and probe_class(val(a0,13))=="QUIET",
         f"rc_load={val(a0,10)} rc_client={val(a0,11)} probes={val(a0,12)}/{val(a0,13)}")
    a1 = R.get("A1_zerocfg_master")
    gate("A1-zerocfg-fires", a1 and int(val(a1,-6))>0 and int(val(a1,-4))>=100,
         f"fa_total={val(a1,-6)} fa_ns2={val(a1,-4)} (gate fa_total>0 AND fa_ns2>=100; sha={val(a1,-7)})")
    a2 = R.get("A2_explicit_on")
    gate("A2-explicit-on-identity", a2 and a1 and val(a2,-7)==val(a1,-7)
         and val(a2,10)=="0" and val(a2,11)=="0",
         f"sha_A2={val(a2,-7)} sha_A1={val(a1,-7)} (zero-config==explicit-default identity)")
    a3 = R.get("A3_explicit_off")
    gate("A3-explicit-off-silent", a3 and int(val(a3,-6))==0,
         f"fa_total={val(a3,-6)} (gate fa_total==0; sha={val(a3,-7)})")
    a4 = R.get("A4_zerocfg_off")
    opt = {k: grep_log("A4_zerocfg_off", p) for k,p in {
        "spec/draft": r"spec_type|draft-mtp|speculative", "ngram": r"ngram-mod|ngram_spec",
        "persistent": r"moe_persistent|persistent-op", "int2": r"GGML_SYCL_INT2",
        "fp16m": r"GGML_SYCL_FP16M", "fep2": r"GGML_SYCL_FEP2"}.items()}
    gate("A4-off-class", a4 and val(a4,10)=="0" and val(a4,11)=="0",
         f"rc 0/0; opt-in emission-signature counts={opt} (0 => OFF-class)")
    a5 = R.get("A5_optin_mtp")
    d5 = grep_log("A5_optin_mtp", r"draft|spec_type|accept")
    gate("A5-mtp-mechanism(REPORT-ONLY)", a5 and val(a5,10)=="0",
         f"rc 0/0; draft/spec log-signatures={d5} (REPORT-ONLY, not rate-gated)")
    a6 = R.get("A6_optin_ngram")
    d6 = grep_log("A6_optin_ngram", r"ngram")
    gate("A6-ngram-mechanism(REPORT-ONLY)", a6 and val(a6,10)=="0",
         f"rc 0/0; ngram log-signatures={d6} (REPORT-ONLY, not rate-gated)")

# ---------------- GATE B (+ control) ----------------
elif MODE in ("gate-b", "gate-bctrl"):
    # read det.json per session dir; extract per-run tokens_sha + divergence pattern
    for cell in ("B1", "B2"):
        pat = "B1ctrl-s*" if MODE == "gate-bctrl" else f"{cell}-s*"
        sdirs = sorted(glob.glob(os.path.join(WD, pat)))
        if MODE == "gate-bctrl" and cell != "B1":
            continue  # control runs the 4k cell only
        per_sess, all_shas = [], []
        for d in sdirs:
            dp = os.path.join(d, "det.json")
            if not os.path.exists(dp): continue
            r = json.load(open(dp))
            runs = []
            for c in r.get("checks", []):
                if c.get("name") == "runs":
                    runs = c.get("numbers", {}).get("runs", [])
            shas = [run.get("tokens_sha") for run in runs]
            toks = [run.get("tokens") for run in runs]
            per_sess.append(shas)
            all_shas += [s for s in shas if s]
            # divergence pattern: first differing index between run0 and run1
            if len(toks) >= 2 and toks[0] and toks[1]:
                fd = next((i for i in range(min(len(toks[0]),len(toks[1])))
                           if toks[0][i]!=toks[1][i]), None)
                pref = fd if fd is not None else min(len(toks[0]),len(toks[1]))
                print(f"  {cell} {os.path.basename(d)}: shas={[ (s or '')[:12] for s in shas]} "
                      f"first_diverge_idx={fd} identical_prefix={pref}/{len(toks[0])}")
        ok = len(per_sess) >= 3 and all(all_shas) and len(set(all_shas)) == 1
        gate(f"{cell}-determinism(n>=3)", ok,
             f"sessions={len(per_sess)} distinct_shas={len(set(all_shas))} "
             f"(PASS=*** sessions token-identical; {'IDENTICAL' if ok else 'DIVERGED — knife-edge/intermittent class'})")

# ---------------- GATE C ----------------
elif MODE == "gate-c":
    def parse_bench(name):
        p = os.path.join(WD, f"arm-{name}.log")
        pp = tg = pp_sd = tg_sd = None
        if not os.path.exists(p): return pp, pp_sd, tg, tg_sd
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.lstrip().startswith("|"): continue
                parts = [x.strip() for x in line.split("|")]
                if len(parts) < 9: continue
                test, ts = parts[7], parts[8]
                nums = re.findall(r"[0-9]+\.?[0-9]*", ts)
                if len(nums) < 2: continue
                if test == f"pp512": pp, pp_sd = float(nums[0]), float(nums[1])
                elif test == "tg128": tg, tg_sd = float(nums[0]), float(nums[1])
        return pp, pp_sd, tg, tg_sd
    def rc_probes(name):
        r = R.get(name)
        return (val(r,2) if r else "?", [val(r,i) if r else "?" for i in (4,5,6,7,8)])
    w0 = parse_bench("C0_w0")
    gate("C0-w0-floor", w0[2] is not None and w0[2] >= 40,
         f"tg128={w0[2]} (floor >=40; w0<40 => REPORT-ONLY cap)")
    c1 = [parse_bench(f"C1-reanchor-{i}") for i in (1,2,3)]
    pps = [c[0] for c in c1 if c[0] is not None]
    tgs = [c[2] for c in c1 if c[2] is not None]
    med_pp = statistics.median(pps) if pps else None
    med_tg = statistics.median(tgs) if tgs else None
    gate("C1-reanchor-n>=3", len(pps)>=3 and len(tgs)>=3,
         f"pp512 runs={pps} med={med_pp}; tg128 runs={tgs} med={med_tg}")
    if pps and len(pps) > 1:
        rel_pp = statistics.pstdev(pps)/(sum(pps)/len(pps))*100
        print(f"  pp512 min={min(pps)} max={max(pps)} cross-run rel-sd={rel_pp:.2f}%")
    if tgs and len(tgs) > 1:
        rel_tg = statistics.pstdev(tgs)/(sum(tgs)/len(tgs))*100
        print(f"  tg128 min={min(tgs)} max={max(tgs)} cross-run rel-sd={rel_tg:.2f}%")
    if tgs:
        max_sd = max((c[1+2]/c[2]*100 if c[2] else 0) for c in c1 if c[2])  # tg_sd/tg
        gate("C-control-gates", min(tgs) >= 15 and max_sd <= 10,
             f"min_tg128={min(tgs)} (>=15 GATE_TPS) max_within_run_rel_sd={max_sd:.2f}% (<=10%)")
    if med_pp is not None and med_tg is not None:
        print(f"REFERENCE (reported, not gated): pp512 med {med_pp:.2f} vs sync 1056.07 "
              f"({(med_pp/1056.07-1)*100:+.2f}%); tg128 med {med_tg:.2f} vs sync 46.83 "
              f"({(med_tg/46.83-1)*100:+.2f}%)")

print(f"=== {MODE} gate verdicts ({WD}) ===")
for st, name, detail in verdicts:
    print(f"{st} {name}: {detail}")
v = "ALL PASS" if not fails else "FAIL: " + ",".join(fails)
print("GATES:", v)
json.dump({"mode": MODE, "verdicts": verdicts, "result": v},
          open(os.path.join(WD, f"verdict-{MODE}.json"), "w"), indent=1)
sys.exit(0 if not fails else 3)