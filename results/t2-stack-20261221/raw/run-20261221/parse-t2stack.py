#!/usr/bin/env python3
"""parse-t2stack.py — T2 stack-test lane verdict parser (2026-12-21).

Input: a window OUT dir (arm_index.csv + arm-*.log + w0_value.txt + window_class.txt).
Rules of record: results/t2-stack-20261221/PRE-REGISTRATION.md (§3 bands, §4 matrix, §7 parsing).

Parsing rules (pre-reg §7):
- arm_index.csv parsed by POSITION: front fields (ts,arm,rc,wall,pre1..post2) stable;
  trailing numeric fields via NEGATIVE indices (sibling-comma safe).
- Numbers extracted with a leading-numeric regex. The printed "MEAN \u00b1 SD" field is
  split on U+00B1 (UTF-8) — matched in BOTH the csv columns and re-derived independently
  from the RAW arm logs (pure-Python reimplementation of the dry-run-validated pipeline:
  split on '|', field 9, strip spaces, split on U+00B1; dry-run digit-exact vs the
  gate-lane C0_w0 record: pp512 866.64/18.89, tg128 45.93/0.54).
- Verdict quantity = MEDIAN of the n=3 printed means per cell.
"""
import csv, json, re, statistics, sys, os

LEADING_NUM = re.compile(r"^[0-9]*\.?[0-9]+")
PM = "\u00b1"  # U+00B1 — llama-bench prints this, NOT ASCII "+/-"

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
    """Pre-reg §3.2: within-run rel-sd > 10% OR > 25% below the other-runs median => violator."""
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

    m_arms = [n for n in ("m1", "m2", "m3") if n in arms]
    g_arms = [n for n in ("g1", "g2", "g3") if n in arms]

    pp = cell_stats([arms[n]["pp512"] for n in m_arms],
                    [arms[n]["pp512_sd"] for n in m_arms], m_arms) if m_arms else None
    tg = cell_stats([arms[n]["tg128"] for n in m_arms],
                    [arms[n]["tg128_sd"] for n in m_arms], m_arms) if m_arms else None
    gp = cell_stats([arms[n]["tg128"] for n in g_arms],
                    [arms[n]["tg128_sd"] for n in g_arms], g_arms) if g_arms else None

    w0_val = None
    w0_path = os.path.join(out_dir, "w0_value.txt")
    if os.path.exists(w0_path):
        for line in open(w0_path):
            if line.startswith("w0_tg128="):
                w0_val = lead_num(line.split("=", 1)[1])
    if w0_val is None and "w0" in arms:
        w0_val = arms["w0"]["tg128"]

    arm_classes = {n: arm_quiet(a) for n, a in arms.items()}
    measured = [n for n in m_arms + g_arms + (["w0"] if "w0" in arms else [])]
    quiet_all = all(arm_classes[n][0] == "QUIET" for n in measured if n in arm_classes) and len(measured) > 0
    any_na = any(arm_classes[n][0] == "NA" for n in measured if n in arm_classes)
    rc_all_zero = all(str(arms[n]["rc"]) == "0" for n in measured if n in arms) and len(measured) > 0

    violators = []
    if pp: violators += [("pp512",) + v for v in contamination_check(pp)]
    if tg: violators += [("tg128",) + v for v in contamination_check(tg)]

    # ---- verdict bands (PRE-REG §3.1; PRIMARY reference = gate-C medians) ----
    REF_P, REF_T = 1065.64, 47.37       # gate-C medians (anchor of record, ratified 2026-12-21)
    REF2_P, REF2_T = 1056.07, 46.83     # t1-sync medians (secondary, reported)
    LO, HI = 1012.36, 1118.92           # 1065.64 x [0.95, 1.05]
    GUARD = 45.00                       # 0.95 x 47.37

    verdict, reasons = None, []
    if pp is None or tg is None or pp["median"] is None or tg["median"] is None:
        verdict = "INCOMPLETE"
        reasons.append("missing measured cells")
    else:
        P, T = pp["median"], tg["median"]
        w0_pass = w0_val is not None and w0_val >= 40.0
        if not w0_pass:
            reasons.append(f"w0 {w0_val} < 40 => REPORT-ONLY cap")
        if T < GUARD:
            verdict = "REGRESSION"
            reasons.append(f"tg128 median {T:.2f} < guard {GUARD:.2f} (0.95x47.37)")
        elif P < LO:
            verdict = "REGRESSION"
            reasons.append(f"pp512 median {P:.2f} < band floor {LO} (>resolution downward)")
        elif P > HI:
            if quiet_all and rc_all_zero and not violators and w0_pass:
                verdict = "POSITIVE-RESIDUAL"
                reasons.append("pp512 beyond resolution upward + control gates green => ADOPTION RECOMMENDATION")
            else:
                verdict = "POSITIVE-RESIDUAL-UNCONFIRMED"
                reasons.append("pp512 beyond resolution upward but control gates NOT all green => REPORT-ONLY, no adoption rec")
        else:
            verdict = "NEUTRAL/SUBSUMED"
            reasons.append(f"pp512 median {P:.2f} within [{LO}, {HI}] AND tg128 {T:.2f} >= {GUARD:.2f} => T2 marginal indistinguishable from zero at ~±5% resolution; bisect §4 overlap inference CONFIRMED")

    deltas = None
    if pp and tg and pp["median"] is not None and tg["median"] is not None:
        P_med, T_med = pp["median"], tg["median"]
        deltas = {
            "vs_primary": {"pp512_pct": round(100.0 * (P_med / REF_P - 1), 2),
                           "tg128_pct": round(100.0 * (T_med / REF_T - 1), 2)},
            "vs_secondary": {"pp512_pct": round(100.0 * (P_med / REF2_P - 1), 2),
                             "tg128_pct": round(100.0 * (T_med / REF2_T - 1), 2)},
        }

    result = {
        "window_dir": out_dir,
        "arms": {n: {"rc": a["rc"], "pp512": a["pp512"], "pp512_sd": a["pp512_sd"],
                     "tg128": a["tg128"], "tg128_sd": a["tg128_sd"],
                     "class": arm_classes.get(n, ("NA", None))[0]} for n, a in arms.items()},
        "cells": {"pp512": pp, "tg128": tg, "tg_pure_report_only": gp},
        "w0": {"value": w0_val, "floor": 40, "pass": w0_val is not None and w0_val >= 40.0},
        "quiet_all_measured": quiet_all, "any_na": any_na, "rc_all_zero": rc_all_zero,
        "contamination_violators": violators,
        "raw_rederive_mismatch": raw_mismatch,
        "references": {
            "primary": {"pp512": REF_P, "tg128": REF_T,
                        "source": "gate-C medians (release-gate-t1sync-20261221, ratified 2026-12-21)"},
            "secondary": {"pp512": REF2_P, "tg128": REF2_T,
                          "source": "t1-sync medians (t1-sync-20261220)"}},
        "bands": {"pp512_neutral": [LO, HI], "tg128_guard": GUARD},
        "verdict": verdict, "reasons": reasons, "deltas_pct": deltas,
    }
    print(json.dumps(result, indent=2))
    with open(os.path.join(out_dir, "verdict-t2stack.json"), "w") as f:
        json.dump(result, f, indent=2)

if __name__ == "__main__":
    main()