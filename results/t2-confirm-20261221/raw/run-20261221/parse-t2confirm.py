#!/usr/bin/env python3
"""parse-t2confirm.py — T2 CONFIRMATORY re-run lane verdict parser (2026-12-21).

Adapted from parse-t2stack.py (#126 lane) — the PARSING LAYER is verbatim
(the dry-run-validated U+00B1 / leading-numeric / position-based-csv /
raw-re-derivation machinery); the VERDICT LAYER implements the
results/t2-confirm-20261221/PRE-REGISTRATION.md §3 adjudication contract
(committed pre-data):

- Verdict set resolution: for each base in (m1,m2,m3), the -b2 replacement
  row (if a violator re-run fired) replaces the base; both rows are kept.
- MIXED test takes PRECEDENCE (fixed in the pre-reg: a high-spread window is
  underpowered in BOTH directions — the #126 class):
    MIXED := (>=1 run >= FAST_FLOOR AND >=1 run < FAST_FLOOR)
             OR (cross-run rel-sd > SPREAD_MAX)
  => PERSISTS (the #126 underpowered status persists; flag stays as landed).
- NOT mixed AND all runs >= FAST_FLOOR => REGIME-ARTIFACT (the #126 flag is
  re-adjudicated NEUTRAL/SUBSUMED via a bounded in-place dated addendum).
- NOT mixed AND all runs < FAST_FLOOR => REAL-STACK-PROPERTY (flag stands
  CONFIRMED); slow_class_consistent = all within SLOW_BAND, else the value
  class is NEW (flag still stands; recorded verbatim, never laundered).
- cd1 (cooldown-idle observation arm, pre-reg D3) is REPORT-ONLY — never a
  verdict input, never in the n=3 set. g-arms REPORT-ONLY as in #126.
- Gate overlay (unchanged from #126): w0 floor 40, QUIET grade, rc, the
  contamination rule, raw re-derivation — control the verdict-GRADE claim.

Band constants = the pre-reg §3.1 values (primary reference 1065.64/47.37;
±5% band [1012.36, 1118.92]; tg128 guard 45.0) — reused as-is from #126
(dry-run-validated digit-exact vs the gate-lane data at #126).

Input: a window OUT dir (arm_index.csv + arm-*.log + w0_value.txt +
window_class.txt). Output: verdict-t2confirm.json (stdout + file).
"""
import csv, json, re, statistics, sys, os

LEADING_NUM = re.compile(r"^[0-9]*\.?[0-9]+")
PM = "\u00b1"  # U+00B1 — llama-bench prints this, NOT ASCII "+/-"

# ---- adjudication constants (PRE-REG §3, fixed pre-data) ----
FAST_FLOOR = 1012.36          # 1065.64 x 0.95 — the ±5% band floor
SLOW_BAND = (850.00, 950.00)  # historical slow-class band (870.09-884.48 observed)
SPREAD_MAX = 10.0             # cross-run rel-sd % above which => high-spread => MIXED

def lead_num(s):
    m = LEADING_NUM.match(str(s).strip())
    return float(m.group(0)) if m else None

def parse_probe(field):
    # "3.53:QUIET" -> (3.53, "QUIET")
    if not field or str(field) == "NA":
        return None, "NA"
    if ":" in str(field):
        v, c = str(field).rsplit(":", 1)
        return lead_num(v), c
    return lead_num(field), "NA"

def rel_sd(mean, sd):
    if mean is None or sd is None or mean == 0:
        return None
    return 100.0 * sd / mean

def cross_rel_sd(values):
    vals = [v for v in values if v is not None]
    if len(vals) < 2:
        return None
    m = sum(vals) / len(vals)
    return 100.0 * (max(vals) - min(vals)) / m if m else None

def parse_arm_index(path):
    arms = {}
    with open(path) as f:
        rows = list(csv.reader(f))
    for r in rows[1:]:
        if len(r) < 13:
            continue
        name = r[1]
        arms[name] = {
            "ts": r[0], "rc": r[2], "wall_s": r[3],
            "pre": [parse_probe(x) for x in r[4:7]],
            "post": [parse_probe(x) for x in r[7:9]],
            # trailing fields via NEGATIVE indices (position-stable regardless of front edits)
            "pp512": lead_num(r[-4]), "pp512_sd": lead_num(r[-3]),
            "tg128": lead_num(r[-2]), "tg128_sd": lead_num(r[-1]),
        }
    return arms

def raw_rows(log_path):
    """Yield (test_label, mean, sd) for every result row, raw-line parse (U+00B1 aware)."""
    out = []
    with open(log_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if "|" not in line or PM not in line:
                continue
            parts = line.split("|")
            if len(parts) < 10:
                continue
            label = parts[7].strip() if len(parts) > 7 else ""
            field = parts[8].replace(" ", "") if len(parts) > 8 else ""
            if PM not in field:
                continue
            m, s = field.split(PM, 1)
            out.append((label, lead_num(m), lead_num(s)))
    return out

def raw_rederive(log_path, pval):
    """Independently re-derive pp512/tg128 MEAN/SD from the RAW arm log."""
    want = f"pp{pval}" if pval else "tg128"
    res = {"pp512": None, "pp512_sd": None, "tg128": None, "tg128_sd": None}
    for label, m, s in raw_rows(log_path):
        if label == want:
            res["pp512" if pval else "tg128"] = m
            res["pp512_sd" if pval else "tg128_sd"] = s
    return res

def arm_quiet(arm):
    """QUIET arm = all 5 stamps <= 6.2s (RELEASE-GATES 3.2)."""
    readings = [v for v, c in arm["pre"] + arm["post"]]
    classes = [c for v, c in arm["pre"] + arm["post"]]
    if any(c == "NA" for c in classes) or any(v is None for v in readings):
        return "NA", None
    exc = [v for v in readings if v > 6.2]
    if not exc:
        return "QUIET", 0
    if max(readings) <= 12.0:
        return "MARGINAL", len(exc)
    return "DEGRADED", len(exc)

def cell_stats(means, sds, names):
    vals = [m for m in means if m is not None]
    if not vals:
        return None
    return {
        "n": len(vals), "means": means, "sds": sds, "arms": names,
        "median": statistics.median(vals), "min": min(vals), "max": max(vals),
        "within_run_rel_sd_pct": [rel_sd(m, s) for m, s in zip(means, sds)],
        "cross_run_rel_sd_pct": cross_rel_sd(vals),
    }

def contamination_check(st):
    """Pre-reg §3 (verbatim #126 §3.2): within-run rel-sd > 10% OR > 25% below the other-runs median => violator."""
    viol = []
    means, sds = st["means"], st["sds"]
    for i, (m, s) in enumerate(zip(means, sds)):
        if m is None:
            continue
        r = rel_sd(m, s)
        if r is not None and r > 10.0:
            viol.append((st["arms"][i], f"within-run rel-sd {r:.2f}% > 10%"))
        others = [means[j] for j in range(len(means)) if j != i and means[j] is not None]
        if len(others) >= 2:
            om = statistics.median(others)
            if m < 0.75 * om:
                viol.append((st["arms"][i], f"{m:.2f} is >25% below the other-runs median {om:.2f}"))
    return viol

def resolve_verdict_set(arms):
    """-b2 replacement (pre-reg §4): base -> base-b2 when the replacement row exists."""
    out = []
    for base in ("m1", "m2", "m3"):
        b2 = base + "-b2"
        if b2 in arms:
            out.append((b2, True))
        elif base in arms:
            out.append((base, False))
    return out

def adjudicate(pp_means, spread):
    """PRE-REG §3 — machine-fixed; MIXED takes precedence (disclosed)."""
    vals = [v for v in pp_means if v is not None]
    if len(vals) != 3:
        return "INCOMPLETE", [f"missing/unparsable pp512 verdict values (n={len(vals)})"], None
    n_fast = sum(1 for v in vals if v >= FAST_FLOOR)
    n_slow = len(vals) - n_fast
    pmed = statistics.median(vals)
    mixed_reasons = []
    if n_fast >= 1 and n_slow >= 1:
        mixed_reasons.append(f"class split: {n_fast} fast (>= {FAST_FLOOR}) + {n_slow} slow (< {FAST_FLOOR})")
    if spread is not None and spread > SPREAD_MAX:
        mixed_reasons.append(f"cross-run rel-sd {spread:.2f}% > {SPREAD_MAX}% (high-spread)")
    if mixed_reasons:
        return "PERSISTS", mixed_reasons, None
    if n_fast == len(vals):
        return ("REGIME-ARTIFACT",
                [f"all three runs >= {FAST_FLOOR} (median {pmed:.2f}); spread {spread:.2f}% <= {SPREAD_MAX}% — the ~880 slow class did NOT reproduce; #126 flag re-adjudicated NEUTRAL/SUBSUMED via bounded in-place dated addendum"],
                None)
    slow_consistent = all(SLOW_BAND[0] <= v <= SLOW_BAND[1] for v in vals)
    reasons = [f"all three runs < {FAST_FLOOR} (median {pmed:.2f}); spread {spread:.2f}% <= {SPREAD_MAX}% — slow class REPRODUCES; #126 flag stands CONFIRMED"]
    if not slow_consistent:
        out_of_band = [v for v in vals if not (SLOW_BAND[0] <= v <= SLOW_BAND[1])]
        reasons.append(f"value class NEW: outside SLOW_BAND {list(SLOW_BAND)}: {out_of_band} — flag still stands (median below floor, tight window); recorded verbatim, never laundered")
    return "REAL-STACK-PROPERTY", reasons, slow_consistent

def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    idx = os.path.join(out_dir, "arm_index.csv")
    arms = parse_arm_index(idx)

    raw_mismatch = []
    for name, a in arms.items():
        log = os.path.join(out_dir, f"arm-{name}.log")
        if not os.path.exists(log):
            continue
        rd = raw_rederive(log, 512)
        for key in ("pp512", "pp512_sd", "tg128", "tg128_sd"):
            rv, cv = rd[key], a[key]
            if rv is not None and cv is not None and abs(rv - cv) > 1e-9:
                raw_mismatch.append(f"{name}.{key}: csv={cv} raw={rv}")

    vset = resolve_verdict_set(arms)
    vnames = [n for n, _ in vset]
    replaced = {n: r for n, r in vset}
    g_arms = [n for n in ("g1", "g2", "g3") if n in arms]

    pp = cell_stats([arms[n]["pp512"] for n in vnames],
                    [arms[n]["pp512_sd"] for n in vnames], vnames) if vnames else None
    tg = cell_stats([arms[n]["tg128"] for n in vnames],
                    [arms[n]["tg128_sd"] for n in vnames], vnames) if vnames else None
    gp = cell_stats([arms[n]["tg128"] for n in g_arms],
                    [arms[n]["tg128_sd"] for n in g_arms], g_arms) if g_arms else None
    # cd1 (cooldown-idle observation arm, pre-reg D3) — REPORT-ONLY, never a verdict input
    cd = None
    if "cd1" in arms:
        cd = {"pp512": arms["cd1"]["pp512"], "pp512_sd": arms["cd1"]["pp512_sd"],
              "tg128": arms["cd1"]["tg128"], "tg128_sd": arms["cd1"]["tg128_sd"],
              "rc": arms["cd1"]["rc"],
              "class": arm_quiet(arms["cd1"])[0],
              "note": "cooldown-idle observation arm (pre-reg D3): idle-recoverability = thermal-hysteresis signature; NEVER a gate input"}

    w0_val = None
    w0_path = os.path.join(out_dir, "w0_value.txt")
    if os.path.exists(w0_path):
        for line in open(w0_path):
            if line.startswith("w0_tg128="):
                w0_val = lead_num(line.split("=", 1)[1])
    if w0_val is None and "w0" in arms:
        w0_val = arms["w0"]["tg128"]

    arm_classes = {n: arm_quiet(a) for n, a in arms.items()}
    measured = [n for n in vnames + g_arms + (["w0"] if "w0" in arms else [])]
    quiet_all = all(arm_classes[n][0] == "QUIET" for n in measured if n in arm_classes) and len(measured) > 0
    any_na = any(arm_classes[n][0] == "NA" for n in measured if n in arm_classes)
    rc_all_zero = all(str(arms[n]["rc"]) == "0" for n in measured if n in arms) and len(measured) > 0

    violators = []
    if pp: violators += [("pp512",) + v for v in contamination_check(pp)]
    if tg: violators += [("tg128",) + v for v in contamination_check(tg)]

    # ---- band constants (PRE-REG §3.1 = #126 values, reused as-is) ----
    REF_P, REF_T = 1065.64, 47.37       # gate-C medians (anchor of record, ratified 2026-12-21)
    REF2_P, REF2_T = 1056.07, 46.83     # t1-sync medians (secondary, reported)
    LO, HI = 1012.36, 1118.92           # 1065.64 x [0.95, 1.05]
    GUARD = 45.00                       # 0.95 x 47.37

    # ---- adjudication (PRE-REG §3) ----
    adjudication, adj_reasons, slow_consistent = (None, [], None)
    if pp is None:
        adjudication, adj_reasons = "INCOMPLETE", ["missing measured pp512 cells"]
    else:
        adjudication, adj_reasons, slow_consistent = adjudicate(
            [m for m in pp["means"]], pp["cross_run_rel_sd_pct"])

    # tg128 gate state (reported; does NOT change the pp512 adjudication enum)
    tg_guard = None
    if tg is not None and tg["median"] is not None:
        tg_guard = {"median": tg["median"], "guard": GUARD, "pass": tg["median"] >= GUARD,
                    "delta_vs_primary_pct": round(100.0 * (tg["median"] / REF_T - 1), 2),
                    "delta_vs_secondary_pct": round(100.0 * (tg["median"] / REF2_T - 1), 2)}

    deltas = None
    if pp and pp["median"] is not None:
        P_med = pp["median"]
        deltas = {
            "vs_primary": {"pp512_pct": round(100.0 * (P_med / REF_P - 1), 2)},
            "vs_secondary": {"pp512_pct": round(100.0 * (P_med / REF2_P - 1), 2)},
        }
        if tg and tg["median"] is not None:
            T_med = tg["median"]
            deltas["vs_primary"]["tg128_pct"] = round(100.0 * (T_med / REF_T - 1), 2)
            deltas["vs_secondary"]["tg128_pct"] = round(100.0 * (T_med / REF2_T - 1), 2)

    result = {
        "window_dir": out_dir,
        "lane": "t2-confirm-20261221 (confirmatory re-run of the #126 pp512 REGRESSION flag)",
        "verdict_set": {"arms": vnames, "b2_replacements": {n: r for n, r in replaced.items() if r}},
        "arms": {n: {"rc": a["rc"], "pp512": a["pp512"], "pp512_sd": a["pp512_sd"],
                     "tg128": a["tg128"], "tg128_sd": a["tg128_sd"],
                     "class": arm_classes.get(n, ("NA", None))[0]} for n, a in arms.items()},
        "cells": {"pp512": pp, "tg128": tg, "tg_pure_report_only": gp, "cd1_report_only": cd},
        "w0": {"value": w0_val, "floor": 40, "pass": w0_val is not None and w0_val >= 40.0},
        "quiet_all_measured": quiet_all, "any_na": any_na, "rc_all_zero": rc_all_zero,
        "contamination_violators": violators,
        "raw_rederive_mismatch": raw_mismatch,
        "adjudication": {
            "verdict": adjudication, "reasons": adj_reasons,
            "slow_class_consistent": slow_consistent,
            "constants": {"FAST_FLOOR": FAST_FLOOR, "SLOW_BAND": list(SLOW_BAND),
                          "SPREAD_MAX": SPREAD_MAX,
                          "precedence": "MIXED test takes precedence (pre-reg §3, disclosed)"},
        },
        "tg128_guard": tg_guard,
        "references": {
            "primary": {"pp512": REF_P, "tg128": REF_T,
                        "source": "gate-C medians (release-gate-t1sync-20261221, ratified 2026-12-21)"},
            "secondary": {"pp512": REF2_P, "tg128": REF2_T,
                          "source": "t1-sync medians (t1-sync-20261220)"}},
        "bands": {"pp512_neutral": [LO, HI], "tg128_guard": GUARD},
        "deltas_pct": deltas,
    }
    print(json.dumps(result, indent=2))
    with open(os.path.join(out_dir, "verdict-t2confirm.json"), "w") as f:
        json.dump(result, f, indent=2)

if __name__ == "__main__":
    main()