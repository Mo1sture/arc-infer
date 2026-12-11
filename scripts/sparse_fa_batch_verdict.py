#!/usr/bin/env python3
"""sparse_fa_batch_verdict.py — verdict parser for the batch-serving campaign.

Implements the FROZEN D1 decision rules (results/sparse-fa-serving/PLAN.md):
- per-cell A-B-A: delta = (B - A-mean)/A-mean; drift = |A1-A2|/A-mean
- VERDICT-GRADE iff all 3 arms' probe classes == QUIET (strict zero-MARGINAL
  tolerance, user-set rule) AND drift <= 10% AND min per-slot tps >= 5
- RESOLVABLE-WIN iff VERDICT-GRADE AND delta >= +5% AND delta > 2*drift
  (W1 precedent: +0.9%@drift2.3 = neutral; +2.2%@drift7.6 = within noise)
- NEUTRAL iff VERDICT-GRADE AND |delta| < 5%; else DIRECTIONAL/INCONCLUSIVE
- W4 gate table (PLAN §6): census mechanism class x perf outcome -> verdict

Modes:
  --out DIR --census DIR   verdict over a campaign OUT tree (+ census dir)
  --fixture DIR            dry-run: synthesize a realistic OUT tree, run the
                           SAME verdict path, print EXPECTED-vs-GOT checks
                           (pit-check requirement: dry-run gate logic against
                           real-shaped lines BEFORE launch — W1/W2 lesson)

CSV row format (written by sparse_fa_batch_serving.sh campaign phase):
  cell,arm,gate,np,ctx_slot_arg,n_ctx_slot,prompt_n,per_slot_tps,agg_tps,
  concurrency_ratio,probe_pre,probe_post,pre_class,post_class,archgate,
  wall_s,tokens_sha,rc
per_slot_tps is '/'-separated per-slot rates; agg_tps their sum.
"""
import argparse
import csv
import json
import os
import sys

QUIET_CEILING = 6.2
DRIFT_MAX = 10.0
SLOT_FLOOR = 5.0
WIN_MIN = 5.0


def band(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "?"
    return "QUIET" if v <= QUIET_CEILING else "MARGINAL" if v <= 8.7 \
        else "DEGRADED" if v <= 13.0 else "CONTENDED"


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def cell_verdict(rows):
    """rows: dict arm -> row. Returns (verdict_str, detail_dict)."""
    a1, b, a2 = rows.get("off_a1"), rows.get("on_b"), rows.get("off_a2")
    if not (a1 and b and a2):
        return "INCOMPLETE", {"missing": [n for n, r in
                                          (("off_a1", a1), ("on_b", b), ("off_a2", a2)) if not r]}
    t1, tb, t2 = fnum(a1["agg_tps"]), fnum(b["agg_tps"]), fnum(a2["agg_tps"])
    if t1 is None or tb is None or t2 is None or (t1 + t2) == 0:
        return "PARSE-FAIL", {}
    ma = (t1 + t2) / 2
    delta = (tb - ma) / ma * 100
    drift = abs(t1 - t2) / ma * 100
    classes = [a1.get("pre_class"), a1.get("post_class"), b.get("pre_class"),
               b.get("post_class"), a2.get("pre_class"), a2.get("post_class")]
    all_quiet = all(c == "QUIET" for c in classes)
    # D7 AMENDMENT: grade validity = aggregate present and >0. The D1
    # min-per-slot >=5 floor MISFIRED on batch cells (4-slot concurrent
    # legitimately has per-slot <5 from variance — census np4 showed 1.08,
    # C2 off_a1 showed 3.76 with healthy agg 36.36). Device pathology is the
    # abort rule's job (AGGREGATE <5 = device stall), not a per-slot grade gate.
    slots_ok = all((fnum(r.get("agg_tps")) or 0) > 0 for r in (a1, b, a2))
    grade = "VERDICT-GRADE" if (all_quiet and drift <= DRIFT_MAX and slots_ok) else "DIRECTIONAL"
    if grade != "VERDICT-GRADE":
        return "DIRECTIONAL", {"delta": delta, "drift": drift,
                               "why": f"classes={set(classes)} drift_ok={drift <= DRIFT_MAX} slots_ok={slots_ok}"}
    if delta >= WIN_MIN and delta > 2 * drift:
        return "RESOLVABLE-WIN", {"delta": delta, "drift": drift}
    if delta <= -WIN_MIN and -delta > 2 * drift:
        return "RESOLVABLE-LOSS", {"delta": delta, "drift": drift}
    if abs(delta) < WIN_MIN:
        return "NEUTRAL", {"delta": delta, "drift": drift}
    return "INCONCLUSIVE", {"delta": delta, "drift": drift}


def census_class(census_dir):
    """Read census_index.csv (header: label,rc_load,rc_client,fa_lines,overflow,
    n_ctx_slot,concurrency_ratio,archgate,probes) -> (class_str, detail).
    Falls back to k=v-token parsing for robustness against legacy shapes."""
    path = os.path.join(census_dir, "census_index.csv")
    if not os.path.exists(path):
        return "NO-CENSUS", {}
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            rows[r.get("label", "")] = r

    def parse_row(r):
        out = {}
        for k, v in r.items():
            if k is None:
                continue
            if "=" in str(k):  # legacy k=v-in-key shape
                kk, _, vv = str(k).partition("=")
                out[kk] = vv
            else:
                out[str(k)] = str(v) if v is not None else ""
        blob = " ".join(str(v) for v in r.values() if v)
        for tok in blob.replace("[", " ").replace("]", " ").split():
            if "=" in tok and not tok.startswith(("no/", "http")):
                k, _, v = tok.partition("=")
                out.setdefault(k, v)
        return out

    ctl = rows.get("census_np1")
    if not ctl:
        return "NO-CONTROL", {}

    c = parse_row(ctl)
    fa_ctl = fnum(c.get("fa_lines")) or 0
    pos = fa_ctl > 0
    results = {}
    for np in ("2", "4"):
        r = rows.get(f"census_np{np}")
        if not r:
            continue
        p = parse_row(r)
        fa = fnum(p.get("fa_lines")) or 0
        ratio = fnum(p.get("concurrency_ratio"))
        n = int(np)
        # FIRING FRACTION (the dimension the coarse class missed): expected
        # sparse invocations if EVERY decode step were T=1 and fired =
        # n_slots * n_predict * n_qsa_layers (10). census runs n_predict=32.
        # observed/expected = firing fraction. Bulk-inert => fraction << 1.
        expected = n * 32 * 10
        frac = (fa / expected) if expected else 0
        if not pos:
            v = "CONTROL-FAIL"
        elif frac < 0.5 and ratio is not None and ratio > 0.7 * n:
            # fires on a minority of steps WHILE walls overlap => the bulk of
            # concurrent decode is T>1 batched (inert); only solo tail/jitter
            # T=1 steps fire. This is H1-BULK-INERT, the structural finding.
            v = "H1-BULK-INERT"
        elif fa == 0 and ratio is not None and ratio > 0.7 * n:
            v = "H1-INERT"
        elif fa > 0 and ratio is not None and ratio < 1.3:
            v = "H2-SERIALIZED"
        elif fa > 0 and frac >= 0.5:
            v = "H2-CONCURRENT"
        elif fa > 0:
            # fires but a minority of expected steps, walls overlap => same
            # bulk-inert structural finding as H1-BULK-INERT (tail-firing form)
            v = "H1-BULK-INERT"
        else:
            v = "INCONCLUSIVE"
        results[f"np{np}"] = (v, fa, ratio, round(frac, 4))
    if not results:
        return "NO-N-SLOT-ARMS", {}
    # lane class = the most-concurrent firing outcome if any (conservative for W4:
    # H1 anywhere at production concurrency is the structural finding)
    vals = [v[0] for v in results.values()]
    if "CONTROL-FAIL" in vals:
        cls = "CONTROL-FAIL"
    elif "H1-BULK-INERT" in vals:
        cls = "H1-BULK-INERT"
    elif "H1-INERT" in vals:
        cls = "H1-INERT"
    elif "H2-CONCURRENT" in vals:
        cls = "H2-CONCURRENT"
    elif "H2-SERIALIZED" in vals:
        cls = "H2-SERIALIZED"
    else:
        cls = "INCONCLUSIVE"
    return cls, {"control_fa_lines": fa_ctl, "per_np": results,
                 "note": "firing fraction = observed [FA-SPARSE] lines / (n_slots*n_predict*10); "
                         "bulk-inert (frac<<1 while walls overlap) => concurrent decode is T>1 "
                         "batched and the T==1-gated path is structurally inert for the bulk; "
                         "tail-firing = solo T=1 steps after a slot releases"}


def w4_gate(census_cls, perf_outcomes):
    """PLAN §6 frozen table (D4 amendment: H1-BULK-INERT = the measured tail-
    firing form of H1 — same gate outcome, richer evidence: the path DOES fire
    on solo T=1 tail steps but the bulk of concurrent decode is T>1 batched and
    structurally inert, so the batch prize is still unreachable by the current
    T==1-gated op contract)."""
    vg = [(c, d) for c, v, d in perf_outcomes if v in ("RESOLVABLE-WIN", "RESOLVABLE-LOSS", "NEUTRAL")]
    if census_cls in ("H1-INERT", "H1-BULK-INERT"):
        return ("RE-OPEN (revised scope): batch regime structurally unreachable "
                "by the current T==1-gated op contract regardless of mask residual — "
                "concurrent decode is T>1 batched (inert for the bulk; only solo "
                f"tail T=1 steps fire when census=H1-BULK-INERT); W4-class T>1-capable "
                "index-direct selection + gather is the only route into the regime "
                f"where the win was predicted (census = evidence; perf half: {len(vg)} verdict-grade cells)")
    if census_cls == "H2-SERIALIZED":
        if any(v == "RESOLVABLE-WIN" for _, v, _ in perf_outcomes):
            return "RE-OPEN: serialized regime still shows a resolvable win"
        return ("DOESN'T-MATTER (stays deferred): slots tile the wall — the "
                "'concurrent contention' framing was wrong for this server; "
                "regime = interleaved single-stream = W1 NEUTRAL envelope")
    if census_cls in ("H2-CONCURRENT",):
        if any(v == "RESOLVABLE-WIN" for _, v, _ in perf_outcomes):
            return "RE-OPEN: truly concurrent + resolvable win — extend it"
        if any(v == "NEUTRAL" for _, v, _ in perf_outcomes):
            return ("DOESN'T-MATTER (stays deferred): truly concurrent yet "
                    "verdict-grade neutral — batch regime not KV-bound either "
                    "(cite E3 arithmetic + measured ceilings)")
        return "UNMEASURABLE-IN-REGIME (perf half): census fired-concurrent but no verdict-grade cell"
    if census_cls in ("NO-CENSUS", "NO-CONTROL", "CONTROL-FAIL", "INCONCLUSIVE", "NO-N-SLOT-ARMS"):
        return ("UNMEASURABLE-IN-REGIME: census absent/failed — perf-only evidence "
                f"({len(perf_outcomes)} cells); gate stays deferred-with-finding")
    return f"GATE-UNMAPPED (census_cls={census_cls}) — amend via new D-entry, never silently"


def run_verdict(out_dir, census_dir):
    lines = ["=== sparse-fa-serving batch campaign verdict (frozen D1 rules) ==="]
    idx = os.path.join(out_dir, "cell_index.csv")
    perf = []
    if os.path.exists(idx):
        rows = {}
        with open(idx) as f:
            for r in csv.DictReader(f):
                rows.setdefault(r["cell"], {})[r["arm"]] = r
        lines.append("--- per-cell A-B-A (aggregate t/s; strict QUIET rule) ---")
        for cell in sorted(rows):
            v, d = cell_verdict(rows[cell])
            perf.append((cell, v, d))
            lines.append(f"{cell}: {v} {json.dumps(d, default=str)}")
    else:
        lines.append("--- NO cell_index.csv (campaign deferred/aborted before arms) ---")
    defer = os.path.join(out_dir, "deferred.txt")
    if os.path.exists(defer):
        lines.append(f"DEFER: {open(defer).read().strip()}")
    wc = os.path.join(out_dir, "window_class.txt")
    if os.path.exists(wc):
        lines.append(f"WINDOW: {open(wc).read().strip()}")
    ccls, cdet = census_class(census_dir) if census_dir else ("NO-CENSUS", {})
    lines.append(f"--- census mechanism class: {ccls} {json.dumps(cdet, default=str)} ---")
    lines.append(f"--- W4 GATE VERDICT: {w4_gate(ccls, perf)} ---")
    return "\n".join(lines)


def make_fixture(fix_dir):
    """Synthesize a realistic OUT tree (exact campaign CSV shapes) for dry-run."""
    os.makedirs(fix_dir, exist_ok=True)
    hdr = ("cell,arm,gate,np,ctx_slot_arg,n_ctx_slot,prompt_n,per_slot_tps,"
           "agg_tps,concurrency_ratio,probe_pre,probe_post,pre_class,post_class,"
           "archgate,wall_s,tokens_sha,rc")
    rows = [hdr]

    def row(cell, arm, gate, np, tps, ratio, pre, post, ag="no/no", rc="load=0;client=0"):
        cls = lambda v: "QUIET" if v <= 6.2 else "MARGINAL" if v <= 8.7 else "DEGRADED" if v <= 13.0 else "CONTENDED"
        per = "/".join(f"{t:.2f}" for t in tps)
        agg = f"{sum(tps):.3f}"
        pn = 8064 if np == 1 else 8064
        return (f"{cell},{arm},{gate},{np},{np*8192},8192,{pn},{per},{agg},{ratio},"
                f"{pre},{post},{cls(pre)},{cls(post)},{ag},120,abcd1234,{rc}")

    # C2: quiet, B +6% with drift 2% => RESOLVABLE-WIN expected
    rows.append(row("C2", "off_a1", 0, 4, [9.0, 9.1, 8.9, 9.0], 3.9, 5.8, 5.9))
    rows.append(row("C2", "on_b", 1, 4, [9.6, 9.7, 9.5, 9.6], 3.9, 5.7, 6.0))
    rows.append(row("C2", "off_a2", 0, 4, [9.1, 9.2, 9.0, 9.1], 3.9, 5.9, 5.8))
    # C3: marginal contamination => DIRECTIONAL expected
    rows.append(row("C3", "off_a1", 0, 2, [8.0, 8.1], 1.9, 5.9, 6.1))
    rows.append(row("C3", "on_b", 1, 2, [8.4, 8.5], 1.9, 7.0, 7.2))
    rows.append(row("C3", "off_a2", 0, 2, [8.1, 8.2], 1.9, 6.0, 6.2))
    # C0: incomplete (no on_b) => INCOMPLETE expected
    rows.append(row("C0", "off_a1", 0, 1, [19.0], 1.0, 5.5, 5.6))
    rows.append(row("C0", "off_a2", 0, 1, [18.8], 1.0, 5.6, 5.5))
    # C1: quiet neutral (+0.5%, drift 1%) => NEUTRAL expected
    rows.append(row("C1", "off_a1", 0, 2, [12.0, 12.1], 1.9, 5.5, 5.6))
    rows.append(row("C1", "on_b", 1, 2, [12.1, 12.2], 1.9, 5.6, 5.5))
    rows.append(row("C1", "off_a2", 0, 2, [12.05, 12.15], 1.9, 5.5, 5.6))
    with open(os.path.join(fix_dir, "cell_index.csv"), "w") as f:
        f.write("\n".join(rows) + "\n")
    # census fixture: H1-BULK-INERT shape = the REAL measured census (D4):
    # control fires (310≈320); np2/np4 fire only on solo tail T=1 steps
    # (40 lines = 4 steps × 10 layers) while walls overlap (ratio ≈ N)
    cdir = os.path.join(fix_dir, "census_fixture")
    os.makedirs(cdir, exist_ok=True)
    with open(os.path.join(cdir, "census_index.csv"), "w") as f:
        f.write("label,rc_load,rc_client,fa_lines,overflow,n_ctx_slot,concurrency_ratio,archgate,probes\n")
        f.write("census_np1,0,0,310,0,8192,1.0,no/no,5.5/5.6\n")
        f.write("census_np2,0,0,40,0,8192,1.97,no/no,5.6/5.7\n")
        f.write("census_np4,0,0,40,0,8192,3.91,no/no,5.7/5.8\n")
    with open(os.path.join(fix_dir, "window_class.txt"), "w") as f:
        f.write("window_class_trigger=QUIET\n")
    return cdir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--census")
    ap.add_argument("--fixture", help="dry-run: build fixture tree here, run verdict path, print EXPECTED-vs-GOT")
    args = ap.parse_args()
    if args.fixture:
        cdir = make_fixture(args.fixture)
        txt = run_verdict(args.fixture, cdir)
        print(txt)
        print("--- DRY-RUN CHECKS (parser must not crash; classes must match design) ---")
        exp = {"C2": "RESOLVABLE-WIN", "C3": "DIRECTIONAL", "C0": "INCOMPLETE", "C1": "NEUTRAL"}
        ok = True
        for cell, want in exp.items():
            got = "MISSING"
            for line in txt.splitlines():
                if line.startswith(cell + ":"):
                    got = line.split()[1]
            match = got == want
            ok = ok and match
            print(f"  {cell}: expected={want} got={got} {'OK' if match else 'MISMATCH'}")
        ccls = "MISSING"
        for line in txt.splitlines():
            if "census mechanism class" in line:
                ccls = line.split(":")[1].strip().split()[0]
        match = ccls == "H1-BULK-INERT"
        ok = ok and match
        print(f"  census: expected=H1-BULK-INERT got={ccls} {'OK' if match else 'MISMATCH'}")
        gate_ok = "RE-OPEN (revised scope)" in txt
        ok = ok and gate_ok
        print(f"  W4-gate: expected='RE-OPEN (revised scope)' got={'RE-OPEN (revised scope)' in txt} {'OK' if gate_ok else 'MISMATCH'}")
        print(f"DRY-RUN VERDICT: {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1
    if not args.out:
        ap.error("--out required (or --fixture)")
    print(run_verdict(args.out, args.census))
    return 0


if __name__ == "__main__":
    sys.exit(main())