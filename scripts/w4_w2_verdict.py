#!/usr/bin/env python3
"""w4_w2_verdict.py — WI-2(c) verdict computation (frozen pre-registration).

Usage: w4_w2_verdict.py <campaign_out_dir> | --selftest

Frozen rules (results/sparse-fa-w4-impl/README.md, committed before data):
- Neutral band 5% (the serving-lane frozen band); drift <= 10% between A arms.
- VERDICT-GRADE iff EVERY arm of the cell ran QUIET-class (post-arm probes
  <= 6.2s — ZERO MARGINAL tolerance, the stricter user-set rule) AND drift
  <= 10% AND the control anchor is healthy-class (>= 34.9 t/s).
- Per-cell verdict classes (on-vs-A-mean delta d):
    VERDICT-GRADE-POSITIVE  d >  +5%
    VERDICT-GRADE-NEUTRAL   |d| <= 5%
    VERDICT-GRADE-NEGATIVE  d <  -5%   (a verdict-grade negative across all
                                        feasible cells CLOSES the workstream
                                        honestly — the F-EP2 D14 precedent)
  otherwise: NON-GRADE (class violator / parse fail / drift) — the pre-
  registered replacement-sample re-run protocol applies (once per violator,
  replacement used only if QUIET-class; standing violation => DEFER stamp).
- Determinism piggyback: tokens_sha(on_b2) == tokens_sha(on_b) (same-config
  repetition identity, the WI-3 contract); on-vs-off token match-rate is
  REPORTED with the W1 §3.5 near-tie caveat (noisy gate, not a verdict gate).
- Exit codes: 0 = campaign data complete (verdict computed), 2 = missing data.
"""
import csv
import os
import sys

NEUTRAL_BAND = 5.0
DRIFT_MAX = 10.0
CTRL_HEALTHY = 34.9
QUIET_CEIL = 6.2


def parse_rows(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def cell_verdict(rows, cell):
    cr = [r for r in rows if r.get("cell") == cell]
    by_arm = {r.get("arm"): r for r in cr}
    a1, b, a2 = by_arm.get("off_a1"), by_arm.get("on_b"), by_arm.get("off_a2")
    out = {"cell": cell, "arms": sorted(by_arm)}
    missing = [n for n, r in (("off_a1", a1), ("on_b", b), ("off_a2", a2)) if r is None]
    if missing:
        out["verdict"] = f"INCOMPLETE (missing {missing})"
        return out
    t1, tb, t2 = fnum(a1["agg_tps"]), fnum(b["agg_tps"]), fnum(a2["agg_tps"])
    if t1 is None or tb is None or t2 is None:
        out["verdict"] = "PARSE-FAIL (agg_tps)"
        return out
    ma = (t1 + t2) / 2
    d = (tb - ma) / ma * 100
    drift = abs(t1 - t2) / ma * 100
    out.update(a1=t1, b=tb, a2=t2, delta=round(d, 2), drift=round(drift, 2))
    # class audit: every arm's post-probe must be QUIET (zero marginal tolerance)
    viol = []
    for r in cr:
        pc = r.get("post_class", "?")
        pv = fnum(r.get("probe_post"))
        if pc != "QUIET":
            viol.append(f"{r.get('arm')}:{pc}({pv})")
    out["violators"] = viol
    # determinism piggyback
    b2 = by_arm.get("on_b2")
    if b2:
        sha_b, sha_b2 = b.get("tokens_sha", ""), b2.get("tokens_sha", "")
        out["sha_on_vs_on"] = ("IDENTICAL" if sha_b and sha_b == sha_b2
                               else f"DIVERGED({sha_b[:8]} vs {sha_b2[:8]})" if sha_b and sha_b2 else "MISSING")
    # on-vs-off match rate (reported, near-tie caveat — noisy gate)
    shas = {}
    for r in cr:
        s = r.get("tokens_sha", "")
        if s:
            shas.setdefault(r.get("arm"), []).append(s)
    if "on_b" in shas and ("off_a1" in shas or "off_a2" in shas):
        off_set = set(shas.get("off_a1", []) + shas.get("off_a2", []))
        on_set = set(shas.get("on_b", []))
        out["sha_on_off"] = "MATCH" if on_set & off_set else "DIVERGE-expected(near-tie caveat W1 §3.5)"
    if viol:
        out["verdict"] = f"NON-GRADE (class violators: {','.join(viol)} — replacement-sample re-run protocol)"
        return out
    if drift > DRIFT_MAX:
        out["verdict"] = f"NON-GRADE (drift {drift:.2f}% > {DRIFT_MAX}%)"
        return out
    if d > NEUTRAL_BAND:
        out["verdict"] = f"VERDICT-GRADE-POSITIVE ({d:+.2f}%)"
    elif d < -NEUTRAL_BAND:
        out["verdict"] = f"VERDICT-GRADE-NEGATIVE ({d:+.2f}%)"
    else:
        out["verdict"] = f"VERDICT-GRADE-NEUTRAL ({d:+.2f}%)"
    return out


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--selftest":
        # dry-run fixture (real-shaped rows; the serving-lane pitcheck precedent)
        rows = [
            # C3 complete, quiet, positive
            dict(cell="C3", arm="off_a1", agg_tps="20.0", probe_post="5.5", post_class="QUIET", tokens_sha="aaaa"),
            dict(cell="C3", arm="on_b", agg_tps="21.6", probe_post="5.6", post_class="QUIET", tokens_sha="bbbb"),
            dict(cell="C3", arm="off_a2", agg_tps="20.4", probe_post="5.4", post_class="QUIET", tokens_sha="aaaa"),
            dict(cell="C3", arm="on_b2", agg_tps="21.5", probe_post="5.5", post_class="QUIET", tokens_sha="bbbb"),
            # C1 complete, one MARGINAL violator
            dict(cell="C1", arm="off_a1", agg_tps="16.0", probe_post="5.5", post_class="QUIET", tokens_sha="cccc"),
            dict(cell="C1", arm="on_b", agg_tps="16.1", probe_post="7.0", post_class="MARGINAL", tokens_sha="dddd"),
            dict(cell="C1", arm="off_a2", agg_tps="16.2", probe_post="5.6", post_class="QUIET", tokens_sha="cccc"),
            # C2 incomplete (no on arm)
            dict(cell="C2", arm="off_a1", agg_tps="8.0", probe_post="5.5", post_class="QUIET", tokens_sha="eeee"),
        ]
        v3 = cell_verdict(rows, "C3")
        v1 = cell_verdict(rows, "C1")
        v2 = cell_verdict(rows, "C2")
        assert v3["verdict"].startswith("VERDICT-GRADE-POSITIVE"), v3
        assert v3["sha_on_vs_on"] == "IDENTICAL", v3
        assert v1["verdict"].startswith("NON-GRADE"), v1
        assert v2["verdict"].startswith("INCOMPLETE"), v2
        print("SELFTEST-PASS: C3 positive+identity, C1 violator NON-GRADE, C2 incomplete")
        return 0

    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    out = sys.argv[1]
    idx = os.path.join(out, "cell_index.csv")
    ctl_idx = os.path.join(out, "control_index.csv")
    if not os.path.exists(idx):
        print("VERDICT: NO-DATA (no cell_index.csv)")
        return 2
    rows = parse_rows(idx)
    cells = sorted({r.get("cell") for r in rows if r.get("cell")})
    # control anchor
    ctl_line = ""
    if os.path.exists(ctl_idx):
        with open(ctl_idx) as f:
            ctl_line = f.read().strip()
    print(f"=== W4 WI-2(c) verdict — {len(rows)} arm rows, cells {cells}")
    print(f"control: {ctl_line or 'MISSING'}")
    ctrl_ok = False
    if ctl_line:
        parts = ctl_line.split(",")
        if len(parts) >= 5:
            cv = fnum(parts[4])
            ctrl_ok = cv is not None and cv >= CTRL_HEALTHY
            print(f"control tg128={cv} => {'HEALTHY-class' if ctrl_ok else 'BELOW-healthy-band (verdicts demote)'}")
    results = []
    for c in cells:
        v = cell_verdict(rows, c)
        results.append(v)
        print(f"[{c}] {v}")
    # workstream rollup
    graded = [v for v in results if str(v.get("verdict", "")).startswith("VERDICT-GRADE")]
    positives = [v for v in graded if "POSITIVE" in v["verdict"]]
    negatives = [v for v in graded if "NEGATIVE" in v["verdict"]]
    print("=== ROLLUP")
    if graded and not ctrl_ok:
        print("rollup: control anchor not healthy-class — graded cells demote to DIRECTIONAL (stamped)")
    elif positives:
        print(f"rollup: VERDICT-GRADE POSITIVE at {len(positives)} cell(s) => WI-2(c) positive — proceed to WI-3/WI-4 (adoption hold: default stays OFF; flip only on a sustained positive)")
    elif negatives and len(negatives) == len([v for v in results if v.get('verdict', '').startswith('VERDICT-GRADE')]):
        print("rollup: VERDICT-GRADE NEGATIVE across ALL feasible cells => CLOSE the workstream honestly (the F-EP2 D14 precedent: a definitive negative IS the deliverable)")
    elif negatives:
        print(f"rollup: mixed — negative at {len(negatives)}, positive at {len(positives)} => ctx-conditional shipping answer candidate (design §7(c)); WI-3/WI-4 proceed on the positive cells only")
    elif graded:
        print("rollup: all graded cells NEUTRAL => no batch prize demonstrated at verdict-grade; structural win (firing census) stands on its own; workstream closes NEUTRAL with the record")
    else:
        print("rollup: NO verdict-grade cells (violators/incomplete) — replacement-sample protocol or DEFER; record stamped honestly")
    return 0


if __name__ == "__main__":
    sys.exit(main())