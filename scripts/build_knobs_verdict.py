#!/usr/bin/env python3
"""build_knobs_verdict.py — verdict computation for the build/runtime knob probe
(branch build/knobs, 2026-12-14). Reads the campaign's arm_index.csv + stack.txt,
computes per-knob means/deltas vs the w0 control reference, applies the
pre-registered gates, and prints the verdict table for the record.

Gates (pre-registered, scripts/build_knobs_ab.sh):
  - VERDICT-GRADE candidate: w0 anchor >= 40 t/s AND control drift <= 10%
    AND every final arm QUIET (probe-post <= 6.2s; -b2 re-runs REPLACE
    violator samples — the CSV carries the replaced row too, use the last)
  - knob verdicts: POSITIVE >= +3.0% / NEUTRAL (-3.0%, +3.0%) / NEGATIVE <= -3.0%
    (the project's +3% flip bar), per metric (tg128 decode, pp512 prefill)
  - w0 reference = mean(w0-ctrl, w0-ctrl-2); knob mean = mean of its 3 rounds
    (rotation order round1/2/3 — drift cancelled by the mirrored passes)
"""
import csv
import sys
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else str(Path.home() / "arc-infer-build-knobs/ab"))
QUIET = 6.2
W0_FLOOR = 40.0
DRIFT_MAX = 10.0
FLIP = 3.0

rows = {}
with open(OUT / "arm_index.csv") as f:
    for r in csv.DictReader(f):
        rows[r["label"]] = r  # later rows replace earlier (-b2 re-runs)

def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None

def arm(label):
    r = rows.get(label)
    if r is None:
        return None
    tg, pp = fnum(r["tg128"]), fnum(r["pp512"])
    quiet = r["post_class"] == "QUIET" and fnum(r["probe_post"]) is not None and fnum(r["probe_post"]) <= QUIET
    return {"label": label, "tg": tg, "pp": pp, "quiet": quiet, "rc": r["rc"],
            "sibling": r["sibling"], "pre": fnum(r["probe_pre"]), "post": fnum(r["probe_post"])}

# --- w0 reference + gates ---
w0s = [arm(l) for l in ("w0-ctrl", "w0-ctrl-2") if arm(l)]
w0_tg = [a["tg"] for a in w0s if a["tg"] is not None]
w0_pp = [a["pp"] for a in w0s if a["pp"] is not None]
w0_tg_mean = sum(w0_tg) / len(w0_tg) if w0_tg else None
w0_pp_mean = sum(w0_pp) / len(w0_pp) if w0_pp else None
drift = None
if len(w0_tg) == 2 and w0_tg[0] and w0_tg[1]:
    drift = abs(w0_tg[1] - w0_tg[0]) / w0_tg[0] * 100.0

all_arms = [a for a in (arm(l) for l in rows) if a]
final_labels = [l for l in rows if not l.endswith("-b2")]
violators = [l for l in final_labels if (a := arm(l)) and not a["quiet"]]
gate_w0 = w0_tg_mean is not None and w0_tg_mean >= W0_FLOOR
gate_drift = drift is not None and drift <= DRIFT_MAX
gate_band = not violators
verdict_grade = gate_w0 and gate_drift and gate_band

def verdict(delta):
    if delta is None:
        return "NO-DATA"
    if delta >= FLIP:
        return f"POSITIVE (+{delta:.2f}%)"
    if delta <= -FLIP:
        return f"NEGATIVE ({delta:.2f}%)"
    return f"NEUTRAL ({delta:+.2f}%)"

print(f"== window: w0 tg128 mean {w0_tg_mean if w0_tg_mean else 'NO-DATA'} (samples {w0_tg})")
print(f"== drift: {drift if drift is not None else 'NO-DATA'}% (gate <= {DRIFT_MAX}%)")
print(f"== gates: w0>={W0_FLOOR}: {'PASS' if gate_w0 else 'FAIL'} | drift: {'PASS' if gate_drift else 'FAIL'} | all-arms-QUIET: {'PASS' if gate_band else 'FAIL ' + str(violators)}")
print(f"== VERDICT-GRADE: {'YES' if verdict_grade else 'NO (report-only)'}")
print()
print(f"{'knob':<14} {'tg128 mean':>11} {'d vs w0':>9} {'tg verdict':<22} {'pp512 mean':>11} {'d vs w0':>9} {'pp verdict':<22}")
for knob, prefix in (("aot", "aot-"), ("maxcols0", "maxcols0-"), ("immcmd", "immcmd-"), ("immcmdrelax", "immcmdrelax-")):
    arms = [arm(f"{prefix}{i}") for i in (1, 2, 3)]
    arms = [a for a in arms if a]
    tg = [a["tg"] for a in arms if a["tg"] is not None]
    pp = [a["pp"] for a in arms if a["pp"] is not None]
    if not tg and not pp:
        print(f"{knob:<14} {'NO-DATA':>11}")
        continue
    tg_mean = sum(tg) / len(tg) if tg else None
    pp_mean = sum(pp) / len(pp) if pp else None
    d_tg = (tg_mean - w0_tg_mean) / w0_tg_mean * 100 if (tg_mean and w0_tg_mean) else None
    d_pp = (pp_mean - w0_pp_mean) / w0_pp_mean * 100 if (pp_mean and w0_pp_mean) else None
    print(f"{knob:<14} {tg_mean if tg_mean else 'NO-DATA':>11} {f'{d_tg:+.2f}%' if d_tg is not None else '-':>9} {verdict(d_tg):<22} {pp_mean if pp_mean else 'NO-DATA':>11} {f'{d_pp:+.2f}%' if d_pp is not None else '-':>9} {verdict(d_pp):<22}")

# depth pair (B70-comparable 32K shape)
d_ctrl, d_mc = arm("d32k-ctrl"), arm("d32k-maxcols0")
if d_ctrl and d_mc and d_ctrl["pp"] and d_mc["pp"]:
    d = (d_mc["pp"] - d_ctrl["pp"]) / d_ctrl["pp"] * 100
    print(f"\n== d32k pair (pp32768): ctrl {d_ctrl['pp']:.2f} vs maxcols0 {d_mc['pp']:.2f} -> {d:+.2f}% {verdict(d)}")
    print(f"   (B70 #31068 measured +55% on Q5_K_M @32K; IQ2_XXS type-coverage caveat: multi-column XMX MMVQ covers Q2_K..Q8_0 only)")
for a in all_arms:
    sib = "SIB" if a["sibling"].split("/")[0].startswith("yes") or a["sibling"].split("/")[-1].startswith("yes") else "---"
    q = "QUIET" if a["quiet"] else a.get("post_class", "?")
    print(f"   arm {a['label']:<18} rc={a['rc']} tg={a['tg']} pp={a['pp']} post={a['post']}s {q} {sib}")
