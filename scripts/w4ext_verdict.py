#!/usr/bin/env python3
"""w4ext_verdict.py — W4-EXT campaign verdict parser (position-based).

Reads <OUT>/control_index.csv + <OUT>/cell_index.csv and evaluates the
PRE-REGISTERED gates (results/sparse-fa-w4-ext/PREREG.md §5) per cell.
Position-based parsing with stable front fields (the #89/#90 CSV schema
quirk); leading-numeric tps extraction (the +/- dev tail breaks arithmetic).

Prints a fully recomputable verdict report (every intermediate arithmetic
step shown — the parent re-runs these from committed raw logs).
Usage: w4ext_verdict.py <OUT_DIR> [--partial]
"""
import csv
import os
import re
import sys

QUIET_MAX = 6.2
DRIFT_MAX = 10.0
NEUTRAL_BAND = 5.0
CTL_HEALTHY = 34.9
CENSUS_MIN = 50


def num(s):
    """leading-numeric extraction ('19.802' / '19.802±0.5' -> 19.802)."""
    if s is None:
        return None
    m = re.match(r"\s*(-?\d+(?:\.\d+)?)", str(s))
    return float(m.group(1)) if m else None


def main():
    out = sys.argv[1]
    partial = "--partial" in sys.argv[2:]
    lines = []

    def p(s=""):
        lines.append(s)
        print(s)

    # ---- control anchor ----
    ctl_path = os.path.join(out, "control_index.csv")
    ctl_tps, ctl_rc, ctl_probes = None, None, ""
    if os.path.exists(ctl_path):
        rows = list(csv.reader(open(ctl_path)))
        if rows:
            r = rows[0]
            ctl_tps, ctl_rc = num(r[4]), num(r[6])
            ctl_probes = f"probes {r[2]}/{r[3]}"
    p("=== W4-EXT campaign verdict (pre-registered gates, PREREG.md §5) ===")
    p(f"control anchor tg128={ctl_tps} rc={ctl_rc} {ctl_probes}")
    ctl_ok = ctl_tps is not None and ctl_tps >= CTL_HEALTHY and ctl_rc == 0
    p(f"gate(iii) control healthy (>={CTL_HEALTHY}): {'PASS' if ctl_ok else 'FAIL -> verdicts capped REPORT-ONLY'}")

    win_path = os.path.join(out, "window_class.txt")
    win_cap = ""
    if os.path.exists(win_path):
        txt = open(win_path).read()
        m = re.search(r"window_class_trigger=(\S+)", txt)
        c = re.search(r"window_cap=(.+)", txt)
        p(f"window_class_trigger={m.group(1) if m else '?'}" + (f" cap={c.group(1).strip()}" if c and c.group(1).strip() else ""))
        if m and m.group(1) != "QUIET":
            win_cap = "window-not-QUIET"
        if c and c.group(1).strip():
            win_cap = (win_cap + "+" if win_cap else "") + "control-suspect"

    cell_path = os.path.join(out, "cell_index.csv")
    if not os.path.exists(cell_path):
        p("FATAL: no cell_index.csv")
        sys.exit(2)
    rows = [r for r in csv.reader(open(cell_path)) if len(r) >= 2]
    header, rows = rows[0], rows[1:]

    # field positions (0-based): 1=arm 2=mode 3=np 4=ctx_slot 10=per 11=agg 12=ratio
    # 12=probe_pre... per the campaign script schema:
    # 0 cell,1 arm,2 mode,3 np,4 ctx_slot,5 ctxarg,6 n_ctx_slot,7 prompt_n,8 n_predict,
    # 9 per_slot_tps,10 agg_tps,11 concurrency_ratio,12 probe_pre,13 probe_post,
    # 14 pre_class,15 post_class,16 sibling,17 wall_s,18 tokens_sha,19 rc_load,20 rc_client,
    # 21 tok_per_J,22 census_nsnp,23 census_fatotal,24 census_state,25 envknobs
    cells = {}
    markers = []
    ARM_NAMES = ("cen_treat", "cen_ctrl", "off_a1", "on_b", "off_a2", "on_b2")

    def base_arm(armfield, cellname):
        """field-1 carries the full arm LABEL (e.g. off_a1_C_ext1, cen_treat,
        off_a1_C_ext1_r2) — resolve to the base arm name by prefix match."""
        a = re.sub(r"_r2$", "", armfield)
        for name in sorted(ARM_NAMES, key=len, reverse=True):
            if a == name or a.startswith(name + "_" + cellname):
                return name
        return None

    for r in rows:
        if len(r) < 20:
            markers.append(r)
            continue
        cells.setdefault(r[0], []).append(r)

    p(f"cells parsed: {sorted(cells)}; marker rows: {len(markers)}")
    for m in markers:
        p(f"  MARKER: {','.join(m[:6])}...")

    verdicts = {}
    for cell in sorted(cells):
        arms = {}
        for r in cells[cell]:
            arm = base_arm(r[1], cell)
            if arm is None:
                if r[1] in ("TIME-DROP", "DEFER"):
                    markers.append(r)
                else:
                    markers.append(r)  # unrecognized arm label — kept visible
                continue
            arms.setdefault(arm, []).append(r)
        p("")
        p(f"--- cell {cell} ---")
        cen_t = arms.get("cen_treat", [None])[0]
        cen_c = arms.get("cen_ctrl", [None])[0]
        cen_state = ""
        if cen_t is not None and len(cen_t) > 24:
            cen_state = f"treat={cen_t[24]}(ns{cen_t[22] if len(cen_t)>22 else '?'}>= {CENSUS_MIN}?)"
        if cen_c is not None and len(cen_c) > 24:
            cen_state += f" ctrl={cen_c[24]}(fa_total={cen_c[23] if len(cen_c)>23 else '?'})"
        p(f"census gates: {cen_state or 'MISSING'}")
        cen_ok = (cen_t is not None and len(cen_t) > 24 and cen_t[24] == "FIRED"
                  and cen_c is not None and len(cen_c) > 24 and cen_c[24] == "SILENT")

        # select rate rows: _r2 replacement used ONLY if present AND QUIET (pre-registered)
        rate = {}
        for base in ("off_a1", "on_b", "off_a2", "on_b2"):
            cands = arms.get(base, [])
            if not cands:
                continue
            chosen = cands[0]
            if len(cands) > 1:  # a re-run exists
                r2 = [c for c in cands if c[1].endswith("_r2")]
                if r2 and len(r2[0]) > 15 and r2[0][15] == "QUIET":
                    chosen = r2[0]
            rate[base] = chosen
        if "off_a1" not in rate or "on_b" not in rate or "off_a2" not in rate:
            p(f"  INCOMPLETE (rate arms present: {sorted(rate)}) — DEFER-stamped")
            verdicts[cell] = "DEFER-INCOMPLETE"
            continue

        def g(r, i):
            return r[i] if len(r) > i else ""

        a1, ob, a2 = rate["off_a1"], rate["on_b"], rate["off_a2"]
        v1, v2, vb = num(g(a1, 10)), num(g(a2, 10)), num(g(ob, 10))
        if v1 is None or v2 is None or vb is None:
            p("  PARSE-FAIL on agg_tps — DEFER-stamped")
            verdicts[cell] = "DEFER-PARSE"
            continue
        mean_a = (v1 + v2) / 2.0
        drift = abs(v1 - v2) / mean_a * 100.0 if mean_a else 999.0
        delta = (vb - mean_a) / mean_a * 100.0 if mean_a else 0.0
        p(f"  off_a1={v1} on_b={vb} off_a2={v2} -> mean_A={mean_a:.3f} drift={drift:.2f}% delta={delta:+.2f}%")
        p(f"  per-slot: a1={g(a1,9)} b={g(ob,9)} a2={g(a2,9)} | concurrency b={g(ob,11)}")
        quiet = all(g(r, 15) == "QUIET" for r in (a1, ob, a2))
        qdet = " ".join(f"{g(r,15)}({g(r,13)}/{g(r,14)})" for r in (a1, ob, a2))
        p(f"  gate(i) all rate arms QUIET post: {'PASS' if quiet else 'FAIL'} [{qdet}]")
        p(f"  gate(ii) drift <= {DRIFT_MAX}%: {'PASS' if drift <= DRIFT_MAX else 'FAIL'}")
        p(f"  gate(iv) census FIRED+SILENT: {'PASS' if cen_ok else 'FAIL'}")
        rc_ok = all(g(r, 19) == "0" and g(r, 20) == "0" for r in (a1, ob, a2))
        p(f"  gate(v) rc 0/0 all arms: {'PASS' if rc_ok else 'FAIL'}")
        # determinism (W3 identity)
        shas = {base: g(r, 18) for base, r in rate.items() if g(r, 18)}
        det_ident = len(set(shas.values())) == 1 and len(shas) >= 3
        p(f"  determinism shas: {shas} -> identity {'HOLDS' if det_ident else 'DIVERGED (recorded; noisy-gate caveat #82 WI-3)'}")
        # tok/J (report-only)
        tj = [g(r, 21) for r in (a1, ob, a2) if g(r, 21) not in ("", "NA")]
        if tj:
            p(f"  tok/J (report-only): {tj}")
        # verdict class
        grade = quiet and drift <= DRIFT_MAX and cen_ok and rc_ok and ctl_ok and not win_cap
        if not grade:
            cls = "REPORT-ONLY/DEFER"
            reasons = []
            if not quiet: reasons.append("arm-band")
            if drift > DRIFT_MAX: reasons.append("drift")
            if not cen_ok: reasons.append("census")
            if not rc_ok: reasons.append("rc")
            if not ctl_ok: reasons.append("control")
            if win_cap: reasons.append(f"cap({win_cap})")
            p(f"  VERDICT: {cls} ({','.join(reasons) or 'unknown'}) — delta {delta:+.2f}% reported, NOT verdict-grade")
        elif delta >= NEUTRAL_BAND:
            cls = "VERDICT-GRADE-POSITIVE"
            p(f"  VERDICT: {cls} delta {delta:+.2f}% (>= +{NEUTRAL_BAND}%)")
        elif delta <= -NEUTRAL_BAND:
            cls = "VERDICT-GRADE-NEGATIVE"
            p(f"  VERDICT: {cls} delta {delta:+.2f}% (<= -{NEUTRAL_BAND}%) — resolvable-loss class, recorded honestly")
        else:
            cls = "VERDICT-GRADE-NEUTRAL"
            p(f"  VERDICT: {cls} delta {delta:+.2f}% (inside +/-{NEUTRAL_BAND}% band)")
        verdicts[cell] = cls

    p("")
    p("=== SUMMARY ===")
    for c, v in sorted(verdicts.items()):
        p(f"{c}: {v}")
    p(f"partial={partial} rc_semantics: 0=ran 2=preflight-fail 3=DEFER 4=WEDGE")
    open(os.path.join(out, "ext_verdict.txt"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
