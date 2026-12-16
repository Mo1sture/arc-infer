#!/usr/bin/env python3
"""batch_first_verdict.py — Lane C batch-first verdict parser.

Reads a campaign OUT dir (results/batch-first/raw/<campaign>/ convention:
arm_index.csv, per-arm gen JSONs, wall files, server logs, w0_value.txt,
w0_gate.txt, window_class.txt, census-*.txt, stack.txt) and emits the stamped
verdict JSON: per-cell same-window A/B ratios + the KPI prefill/decode
separation + per-slot rates + the stacking verdict vs the §2 anchor ledger +
honest closes for every unmeasured/partial arm.

Design of record: docs/BATCH-FIRST-DESIGN-20261216.md §3.2-3.7; decision
contract: results/batch-first/PRE-REGISTRATION.md. The parser is the verdict
instrument the parent re-runs OFFLINE on the committed campaign tree (the
measurement-lane verification protocol) — digit-exact reproduction is the
merge-grade bar.

CSV parsing discipline (the recorded trap): the arm_index sibling column may
carry comma-joined pids, so ARM ROWS ARE PARSED BY POSITION — the leading
fields (label..post2, 17 cols) are stable, the trailing 3 (t0,t1,note) are
stable, and everything between is the sibling field (rejoined). Never DictReader.

Usage: batch_first_verdict.py --out <campaign-dir> [--json <out.json>] [-v]
Exit: 0 = parsed; 1 = parse error.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

# ---------------------------------------------------------------- constants --
# The §2 stacking ledger (docs/BATCH-FIRST-DESIGN-20261216.md §2) — the
# reference band the batch regime's measured position is reported against.
# Same-window rule: the verdict is computed from THIS campaign's own ctrl arms;
# the ledger numbers are the REFERENCE, never mixed cross-era.
ANCHOR_LEDGER = {
    "single_stream_anchor_tg128": 45.16,          # ±0.08, results/2026-12-12-host-tuning-baseline addendum
    "w4_batch_np2": {"32k": 11.63, "64k": 34.84, "96k": 53.88},  # results/sparse-fa-w4-ext
    "w4_140k_x1": 149.84,                          # results/w4-remaining-cells R140_1B
    "ngram_np2_4k_stack_agg": 133.7,               # results/ngram-product campaign N
    "ngram_np1_code_echo": 251.57,                 # campaign S
    "batch_capacity_single_to_4": 8.6,             # plateau np4
}
FLIP_GATE_PCT = 3.0     # RECOMMEND-ON iff all-rep ratio >= +3% (PRE-REG §4)
W0_FLOOR = 40.0         # tg128 floor (w0 < 40 => REPORT-ONLY cap)
GATE_TPS = 15.0         # ctrl arm t/s floor
DRIFT_GATE = 0.10       # rep-to-rep drift (steady set) <= 10%
QUIET_PROBE = 6.2
MARGINAL_PROBE = 12.0

# geometry group -> (ctrl label, {treat label: role}) for A/B pairing.
# The A/B axis is spec {off,on} x np x ctx x KV; persistent-op is its own A/B.
CELLS = {
    "b1-4k":  {"ctrl": "b1-4k-ctrl",  "treats": {"b1-4k-def": "spec-def"}},
    "b2-4k":  {"ctrl": "b2-4k-ctrl",  "treats": {"b2-4k-def": "spec-def"}},
    "b2-32k": {"ctrl": "b2-32k-ctrl", "treats": {"b2-32k-def": "spec-def",
                                                   "b2-32k-w4off": "w4-isolate"}},
    "b2-64k": {"ctrl": "b2-64k-ctrl", "treats": {"b2-64k-def": "spec-def"}},
    "b2-96k": {"ctrl": "b2-96k-ctrl", "treats": {"b2-96k-def": "spec-def"}},
    "b4-32k": {"ctrl": "b4-32k-ctrl", "treats": {"b4-32k-def": "spec-def"}},
    "b2-pers": {"ctrl": "b2-pers-off", "treats": {"b2-pers-on": "persistent-op"}},
    # capacity/servability cells (ctrl-only; spec DEFER/per-class):
    "b1-140k":    {"ctrl": "b1-140k-ctrl",    "treats": {}},
    "b2-140kq8":  {"ctrl": "b2-140kq8-ctl",   "treats": {}},
    "b4-96kq4":   {"ctrl": "b4-96kq4-ctl",    "treats": {}},
    "b8-32kq8":   {"ctrl": "b8-32kq8-ctl",    "treats": {}},
    "b8-8k":      {"ctrl": "b8-8k-ctrl",      "treats": {}},
}


def classify_probe(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "DEGRADED"
    if x <= QUIET_PROBE:
        return "QUIET"
    if x <= MARGINAL_PROBE:
        return "MARGINAL"
    return "DEGRADED"


def arm_class(pre1, pre2, pre3, post1, post2):
    """Per-arm class = campaign truth (PRE-REG §1): QUIET = all 5 <=6.2;
    MARGINAL = all <=12; else DEGRADED."""
    vals = [pre1, pre2, pre3, post1, post2]
    cls = [classify_probe(v) for v in vals]
    if all(c == "QUIET" for c in cls):
        return "QUIET"
    if all(c in ("QUIET", "MARGINAL") for c in cls):
        return "MARGINAL"
    return "DEGRADED"


def parse_arm_index(path):
    """Parse arm_index.csv BY POSITION (sibling-comma robust). Returns
    {label: row-dict}. The w0 anchor row (workload==w0) is skipped (w0 is read
    from w0_value.txt). Malformed rows (wrong field count) are skipped with a
    warning — the parser never crashes on a stray row."""
    rows = {}
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip()]
    for ln in lines[1:]:                      # skip header
        parts = ln.split(",")
        if len(parts) < 21:
            continue                          # malformed / legacy w0 row
        head = parts[:17]                     # label..post2 (stable leading)
        tail = parts[-3:]                     # t0,t1,note (stable trailing)
        sibling = ",".join(parts[17:-3])      # everything between (comma-safe)
        label, workload, cfg, np_, ctx, slot_ctx, kv, reps, npred, rc, \
            pre_class, post_class, pre1, pre2, pre3, post1, post2 = head
        if workload == "w0":
            continue                          # anchor row — not an arm
        rows[label] = {
            "label": label, "workload": workload, "cfg": cfg,
            "np": int(np_) if np_.isdigit() else np_, "ctx": ctx,
            "slot_ctx": slot_ctx, "kv": kv,
            "reps": int(reps) if reps.isdigit() else reps,
            "npred": npred, "rc": rc,
            "pre_class": pre_class, "post_class": post_class,
            "probes": {"pre1": pre1, "pre2": pre2, "pre3": pre3,
                       "post1": post1, "post2": post2},
            "arm_class": arm_class(pre1, pre2, pre3, post1, post2),
            "sibling": sibling, "t0": tail[0], "t1": tail[1], "note": tail[2],
        }
    return rows


def gen_rates(path):
    """Extract per-response rates from a gen JSON. Returns dict or None.
    tg rate = predicted_n/predicted_ms*1000; pp rate = prompt_n/prompt_ms*1000;
    acceptance = draft_n_accepted/draft_n (spec arms; may be absent)."""
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict) or "error" in d:
        return None
    t = d.get("timings") or {}
    pn = t.get("predicted_n") or d.get("tokens_predicted") or 0
    pm = t.get("predicted_ms") or 0
    rn = t.get("prompt_n") or d.get("tokens_evaluated") or 0
    rm = t.get("prompt_ms") or 0
    out = {}
    if pn and pm:
        out["tg_tps"] = pn * 1000.0 / pm
        out["predicted_n"] = pn
    if rn and rm:
        out["pp_tps"] = rn * 1000.0 / rm
        out["prompt_n"] = rn
    for dk in ("draft_n", "draft_n_accepted"):
        if dk in d:
            out[dk] = d[dk]
        elif dk in t:
            out[dk] = t[dk]
    if out.get("draft_n") and out.get("draft_n_accepted") is not None:
        out["acceptance"] = out["draft_n_accepted"] / out["draft_n"] if out["draft_n"] else None
    return out or None


def arm_gens(out_dir, label, reps, np_):
    """Read all gen JSONs for an arm. Returns per-rep list of per-slot rate
    dicts. np=1: gen-<label>-<rep>.json; np>1: gen-<label>-<rep>-<i>.json."""
    per_rep = []
    for rep in range(1, int(reps) + 1):
        if str(np_) == "1":
            gf = os.path.join(out_dir, "gen-%s-%d.json" % (label, rep))
            files = [gf] if os.path.exists(gf) else []
        else:
            files = sorted(glob.glob(os.path.join(out_dir, "gen-%s-%d-*.json" % (label, rep))))
        slots = []
        for gf in files:
            r = gen_rates(gf)
            if r:
                slots.append(r)
        if slots:
            per_rep.append(slots)
    return per_rep


def rep_aggregate(per_rep):
    """Per-rep: aggregate tg = sum of slot tg rates; per-slot tg list; pp =
    mean pp rate; acceptance = mean. Returns verdict-quantity structures."""
    reps = []
    for slots in per_rep:
        tg = [s.get("tg_tps") for s in slots if s.get("tg_tps")]
        pp = [s.get("pp_tps") for s in slots if s.get("pp_tps")]
        acc = [s.get("acceptance") for s in slots if s.get("acceptance") is not None]
        reps.append({
            "agg_tg_tps": sum(tg) if tg else None,
            "per_slot_tg_tps": tg,
            "pp_tps": (sum(pp) / len(pp)) if pp else None,
            "acceptance": (sum(acc) / len(acc)) if acc else None,
            "n_slots": len(slots),
        })
    return reps


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def steady_mean(reps):
    """Steady set = reps 2..N (rep 1 carries the JIT dip in BOTH arms — the
    merged record's convention; PRE-REG §4). Returns (all_rep_mean, steady_mean,
    min_excl, drift)."""
    if not reps:
        return None, None, None, None
    allv = [r["agg_tg_tps"] for r in reps if r["agg_tg_tps"] is not None]
    all_mean = mean(allv)
    steady = [r["agg_tg_tps"] for r in reps[1:] if r["agg_tg_tps"] is not None]
    steady_m = mean(steady) if steady else None
    # min-excl = one-at-a-time ctrl-exclusion leg: the min all-rep value
    min_excl = min(allv) if allv else None
    # drift = steady-set mutual spread (max-min)/mean
    drift = None
    if len(steady) >= 2 and mean(steady):
        drift = (max(steady) - min(steady)) / mean(steady)
    return all_mean, steady_m, min_excl, drift


def pct(new, old):
    if new is None or old is None or old == 0:
        return None
    return (new - old) / old * 100.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="campaign OUT dir")
    ap.add_argument("--json", help="write verdict JSON here (else stdout)")
    ap.add_argument("-v", action="store_true")
    args = ap.parse_args()
    out = args.out

    # --- window + w0 + censuses + stack ---
    def rd(name):
        p = os.path.join(out, name)
        try:
            with open(p) as f:
                return f.read().strip()
        except OSError:
            return None
    w0 = rd("w0_value.txt")
    w0_gate = rd("w0_gate.txt")
    window_class = rd("window_class.txt")
    w0_tg = None
    if w0:
        try:
            w0_tg = float(w0)
        except ValueError:
            w0_tg = None
    w0_pass = (w0_gate == "PASS") if w0_gate else (w0_tg is not None and w0_tg >= W0_FLOOR)

    pers_firing = rd("census-pers-firing.txt")
    pers_fired = bool(pers_firing and "VERDICT=FIRED" in pers_firing)
    pers_census_ran = bool(pers_firing)

    rows = parse_arm_index(os.path.join(out, "arm_index.csv"))

    # --- per-arm KPI extraction ---
    arm_kpi = {}
    for label, row in rows.items():
        per_rep = arm_gens(out, label, row["reps"], row["np"])
        reps = rep_aggregate(per_rep)
        all_mean, steady_m, min_excl, drift = steady_mean(reps)
        arm_kpi[label] = {
            "row": row, "reps": reps,
            "agg_tg_allrep": all_mean, "agg_tg_steady": steady_m,
            "min_excl": min_excl, "drift": drift,
            "ctrl_gate_tps": (all_mean is not None and all_mean >= GATE_TPS),
            "ctrl_gate_drift": (drift is None or drift <= DRIFT_GATE),
        }

    # --- per-cell A/B ratios (same-window rule) ---
    cells_out = {}
    for geo, spec in CELLS.items():
        ctrl = spec["ctrl"]
        crow = rows.get(ctrl)
        ck = arm_kpi.get(ctrl)
        cell = {"ctrl": ctrl, "ctrl_present": bool(crow), "treats": {}}
        if ck and ck["agg_tg_allrep"] is not None:
            cell["ctrl_agg_tg"] = ck["agg_tg_allrep"]
            cell["ctrl_class"] = (crow or {}).get("arm_class")
            cell["ctrl_gate"] = {"tps": ck["ctrl_gate_tps"], "drift": ck["ctrl_gate_drift"]}
        for tlabel, role in spec["treats"].items():
            trow = rows.get(tlabel)
            tk = arm_kpi.get(tlabel)
            treat = {"label": tlabel, "role": role, "present": bool(trow)}
            if tk and tk["agg_tg_allrep"] is not None and cell.get("ctrl_agg_tg"):
                ratio = pct(tk["agg_tg_allrep"], cell["ctrl_agg_tg"])
                treat["agg_tg"] = tk["agg_tg_allrep"]
                treat["ratio_pct"] = ratio
                treat["class"] = (trow or {}).get("arm_class")
                # verdict class for this leg
                leg_quiet = ((crow or {}).get("arm_class") == "QUIET"
                             and (trow or {}).get("arm_class") == "QUIET")
                gates_ok = (cell.get("ctrl_gate", {}).get("tps")
                            and cell.get("ctrl_gate", {}).get("drift"))
                verdict_grade = bool(leg_quiet and w0_pass and gates_ok)
                # persistent-op cell is gated on the firing stamp
                if role == "persistent-op" and not pers_fired:
                    verdict_grade = False
                    treat["firing_stamp"] = ("NOT-FIRED" if pers_census_ran else "MISSING")
                if not verdict_grade:
                    treat["verdict_class"] = "REPORT-ONLY"
                elif ratio is None:
                    treat["verdict_class"] = "UNRATABLE"
                elif ratio >= FLIP_GATE_PCT:
                    treat["verdict_class"] = "VERDICT-GRADE-POSITIVE"
                elif ratio <= -FLIP_GATE_PCT:
                    treat["verdict_class"] = "VERDICT-GRADE-NEGATIVE"
                else:
                    treat["verdict_class"] = "VERDICT-GRADE-NEUTRAL"
            elif trow:
                treat["verdict_class"] = "MEASURED-NO-RATE"  # arm ran but no tg
            cell["treats"][tlabel] = treat
        # ctrl-only capacity cells: servability + rate (no A/B)
        if not spec["treats"]:
            cell["note"] = "capacity/servability cell (ctrl-only; spec DEFER/per-class)"
        cells_out[geo] = cell

    # --- stacking verdict vs the §2 ledger (the mission's deliverable) ---
    # The batch regime's measured position, reported against the ledger WITH
    # the conversion band; no extrapolation beyond the frontier.
    stacking = {
        "anchor_tg128": ANCHOR_LEDGER["single_stream_anchor_tg128"],
        "w0_this_window": w0_tg,
        "w0_gate": "PASS" if w0_pass else "FAIL-REPORT-ONLY",
        "window_class": (window_class or "").splitlines()[-1] if window_class else None,
        "note": ("same-window A/B ratios only; the ledger numbers are the REFERENCE "
                 "band (results/ngram-product, results/sparse-fa-w4-ext, "
                 "results/w4-remaining-cells); cross-era absolutes never mixed "
                 "(design §3.2). The batch regime's product surface is AGGREGATE "
                 "serving throughput + capacity, NOT the single-stream anchor rate "
                 "(design §2.1: single-stream is orthogonal to the batch phase)."),
        "cells": {},
    }
    for geo, cell in cells_out.items():
        stacking["cells"][geo] = {
            "ctrl_agg_tg": cell.get("ctrl_agg_tg"),
            "ctrl_class": cell.get("ctrl_class"),
            "treats": {t: {"ratio_pct": v.get("ratio_pct"),
                           "verdict_class": v.get("verdict_class"),
                           "role": v.get("role")}
                       for t, v in cell["treats"].items()},
        }

    # --- honest closes: every arm in the matrix that is absent/unmeasured ---
    all_labels = set()
    for geo, spec in CELLS.items():
        all_labels.add(spec["ctrl"])
        all_labels.update(spec["treats"].keys())
    missing = sorted(l for l in all_labels if l not in rows)
    honest_closes = {
        "missing_arms": missing,
        "reason": ("absent from arm_index.csv — scope-ladder drop, deadline, or "
                   "not-yet-run; each gets an explicit reason in the record README "
                   "(the honest-close rule, PRE-REG §14), never laundered"),
    }

    verdict = {
        "campaign": os.path.basename(out),
        "w0_tg128": w0_tg, "w0_floor": W0_FLOOR, "w0_gate": stacking["w0_gate"],
        "persistent_op_firing": ("FIRED" if pers_fired else
                                 ("NOT-FIRED" if pers_census_ran else "MISSING")),
        "cells": cells_out,
        "stacking_vs_ledger": stacking,
        "anchor_ledger_reference": ANCHOR_LEDGER,
        "honest_closes": honest_closes,
        "gate_discipline": {
            "flip_gate_pct": FLIP_GATE_PCT, "w0_floor": W0_FLOOR,
            "gate_tps": GATE_TPS, "drift_gate": DRIFT_GATE,
            "quiet_probe": QUIET_PROBE, "marginal_probe": MARGINAL_PROBE,
        },
    }
    txt = json.dumps(verdict, indent=2)
    if args.json:
        with open(args.json, "w") as f:
            f.write(txt + "\n")
        print("wrote %s" % args.json)
    else:
        print(txt)
    if args.v:
        sys.stderr.write("\n=== summary ===\n")
        for geo, cell in cells_out.items():
            for t, v in cell["treats"].items():
                sys.stderr.write("%s/%s ratio=%s class=%s\n" % (
                    geo, t, v.get("ratio_pct"), v.get("verdict_class")))
    return 0


if __name__ == "__main__":
    sys.exit(main())