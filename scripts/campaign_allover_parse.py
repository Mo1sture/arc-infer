#!/usr/bin/env python3
"""campaign_allover_parse.py — parser + pre-registered gates for the ALL-ON
composite verdict-grade campaign (results/campaign-allover/PROTOCOL.md).

Parses a campaign output dir (~/arc-infer-allover/ by convention), computes the
arm matrix legs, applies the pre-registered gates, and writes a machine-readable
verdict.json. Also carries the dry-run-validation machinery:

  --replay fep1-e2e|w2e2e|mtpdv-e2e DIR
      run THIS gate arithmetic against a committed prior-campaign raw dir and
      reproduce its recorded verdict (the S2-style dry-run-validation the
      conventions demand — gate logic proven on real committed log lines
      BEFORE launch, fused_perf_ab.sh:52 / mtpdv / fep1 discipline).
  --selftest [--repo-root .] [--evidence-dir DIR]
      run every --replay above, assert the recomputed gate arithmetic matches
      the RECORDED verdict strings in the committed evidence, classify the
      windows under BOTH the recorded-era gates and the new quiet-only rule,
      and write the evidence files (the dryrun/ record).
  --classify-window FILE
      classify a probe log (launcher probes.csv format OR the tolerant
      prior-campaign formats: bare floats / "probe...: X s" lines).
  --gate-check FILE
      simulate the launcher's window-gate loop against a fake probe file
      (quiet sequence -> WINDOW OPEN; degraded sequence -> DEFERRED) — the
      dry-run of the launcher gate logic the conventions require.

Extraction lessons encoded (measured, not guessed):
  * the "± dev" tail of a llama-bench pipe line breaks float() — extract with
    a LEADING-NUMERIC regex after the test label (fused_perf_ab.sh:52 fix;
    run_baseline gate arithmetic); never float() the raw tail.
  * server decode t/s = predicted_n / predicted_ms * 1000 from the /completion
    JSON (the mtp_dv_impl_e2e.sh tps_of pattern).
  * tok/J = t/s ÷ mean pkg W over the arm window, pkg = energy2_input µJ @1 Hz
    (the quiet-campaign collect_results.py convention; card rail recorded
    alongside, energy1_input).
  * acceptance = the LAST "draft acceptance = X (A accepted / G generated)"
    line of the server log (mtp_dv_impl_e2e.sh RE_ACC).

Pre-registered gates (campaign-allover class — STRICTER than the fep1/w2e2e
era by the quiet-window-only rule; the exit-anchor decision number must not
carry a degraded-window stamp):
  G1 floor:      every control arm tg128 >= ABORT_TPS (default 15)
  G2 drift:      control bracket drift (max-min)/mean*100 <= DRIFT_MAX (10%)
  G3 window:     the leg's arm probes + the campaign control anchor probes are
                 QUIET (probe <= QUIET_HI, default 6.2 s — the W0-stamped quiet
                 band 5.3-6.2 s; below the band floor = quieter, accepted)
  G4 anchor:     the leg-A control anchor (first stock arm) tg128 >=
                 ANCHOR_TPS (default 34.9 — the W0 healthy-class floor, the
                 12-08 stock-pin quiet band 34.87-36.98)
  DEFERRED rule: if NO leg reaches verdict-grade-in-quiet, the campaign verdict
                 is DEFERRED — never a degraded stamp (the task's decision-grade
                 window rule). Data is always kept + labelled.
Separation checks (diagnostics, reported — the mtpdv cross-pass pattern):
  * cross-pass direction agreement (pass1 vs pass2 ratio sign; >5pp spread flag)
  * bracket separation: treat mean inside/outside the control [min,max]
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

# --- band constants (single source of truth; the launcher exports the same
# values — PROTOCOL.md §window-protocol documents the equivalence) -----------
QUIET_LO = 5.3          # observed quiet-band floor (descriptive; faster = quieter)
QUIET_HI = 6.2          # HARD quiet ceiling (W0-stamped band 5.3-6.2 s)
MARGINAL_HI = 8.0       # 6.2-8.0 = MARGINAL (no verdicts); >8.0 = DEGRADED
                        # (the W2-amendment degraded band was 8.7-9.6 s; the
                        # 12-08 contended era 9-16 s)
ABORT_TPS = 15.0        # G1 floor (fep1/w2e2e/mtpdv class)
DRIFT_MAX = 10.0        # G2 (fep1/w2e2e/mtpdv class)
ANCHOR_TPS = 34.9       # G4 (W0 healthy-class floor; 12-08 stock-pin quiet band)
CONSEC_QUIET = 2        # window opens after N consecutive quiet probes (S0 pattern)

RE_BENCH = None  # built per test label


def bench_tps(path, test):
    """Leading-numeric extraction of a llama-bench pipe line.

    "… | tg128 | 40.28 ± 1.98 |" -> 40.28. The ± dev tail never reaches
    float() (the fused_perf_ab.sh:52 lesson: the old "tg128[ ]+[0-9.]+" regex
    never matched the pipe format and the gate misfired MISSING on healthy
    readings). Tolerant of any non-digit separator width.
    """
    try:
        txt = open(path, errors="replace").read()
    except OSError:
        return None
    m = re.search(test + r"[^0-9]*([0-9]+\.?[0-9]*)", txt)
    return float(m.group(1)) if m else None


def gen_tps(path):
    """Server /completion JSON decode t/s (mtp_dv_impl_e2e.sh tps_of pattern)."""
    try:
        d = json.load(open(path))
    except (OSError, ValueError):
        return None
    t = d.get("timings") or {}
    dn, dms = t.get("predicted_n", 0), t.get("predicted_ms", 0) or 0
    return (dn / dms * 1000) if dms else None


def gen_content(path):
    try:
        return (json.load(open(path)).get("content")) or ""
    except (OSError, ValueError):
        return None


RE_ACC = re.compile(r"draft acceptance = ([0-9.]+) \(\s*(\d+) accepted /\s*(\d+) generated\)")


def acceptance(serverlog):
    """LAST acceptance line of a server log (mtpdv pattern)."""
    try:
        txt = open(serverlog, errors="replace").read()
    except OSError:
        return None
    ms = RE_ACC.findall(txt)
    return ms[-1] if ms else None


def energy_rows(csvpath):
    rows = []
    try:
        for line in open(csvpath):
            p = line.split()
            if len(p) == 3:
                rows.append((float(p[0]), int(p[1]), int(p[2])))
    except OSError:
        pass
    return rows


def tokj(csvpath, tps):
    """tokens/J over the arm window: t/s ÷ mean pkg W (energy2_input, µJ→J).

    The quiet-campaign whole-window-mean convention (decode-phase bracketing
    deferred, raw CSVs archived — recorded as an estimate, as in every prior
    campaign). Card rail (energy1_input) computed alongside for the stamp.
    """
    rows = energy_rows(csvpath)
    if len(rows) < 2 or not tps:
        return None
    dt = rows[-1][0] - rows[0][0]
    if dt <= 0:
        return None
    w_pkg = (rows[-1][2] - rows[0][2]) / 1e6 / dt
    w_card = (rows[-1][1] - rows[0][1]) / 1e6 / dt
    return {"tps": round(tps, 3), "wall_s": round(dt, 1),
            "W_pkg": round(w_pkg, 2), "W_card": round(w_card, 2),
            "tok_per_J_pkg": round(tps / w_pkg, 3) if w_pkg > 0 else None}


# --- window classification ---------------------------------------------------

def probe_class(t):
    if t is None:
        return "NOPROBE"
    if t <= QUIET_HI:
        return "QUIET"
    if t <= MARGINAL_HI:
        return "MARGINAL"
    return "DEGRADED"


_RANK = {"NOPROBE": -1, "QUIET": 0, "MARGINAL": 1, "DEGRADED": 2}


def classify_probes(values):
    """Worst-class-wins window state (the expert_ab.sh wclass convention,
    re-banded to the W0 quiet-band rule)."""
    vals = [v for v in values if v is not None]
    if not vals:
        return "NOPROBE", []
    worst = max((probe_class(v) for v in vals), key=lambda c: _RANK[c])
    return worst, vals


RE_PROBE_CSV = re.compile(r"^\s*([0-9.]+)\s*,\s*([^,]+)\s*,\s*([0-9.]+)\s*$")
RE_PROBE_TOLERANT = re.compile(r"(?:probe[^0-9]*|,\s*)([0-9]+\.[0-9]+)\s*s?\s*$", re.I)


def read_probes(path):
    """Tolerant probe-log reader: launcher probes.csv (epoch,label,value),
    bare-float lines (quiet20261209 probes.log), or "[ts] probe-x: N.NN s"
    lines (w2e2e probes.log / driver logs). Returns [(label, value)]."""
    out = []
    try:
        lines = open(path, errors="replace").read().splitlines()
    except OSError:
        return out
    for ln in lines:
        m = RE_PROBE_CSV.match(ln)
        if m:
            out.append((m.group(2).strip(), float(m.group(3))))
            continue
        m = re.search(r"([0-9]+\.[0-9]+)\s*s\s*$", ln)
        if m and ("probe" in ln.lower() or "pre" in ln.lower() or "post" in ln.lower()):
            out.append((ln.strip()[:60], float(m.group(1))))
            continue
        m = re.fullmatch(r"\s*([0-9]+\.[0-9]+)\s*", ln)
        if m:
            out.append(("bare", float(m.group(1))))
    return out


# --- leg gate arithmetic (the fep1/w2e2e/mtpdv class, re-registered) --------

def leg_gate(name, ctrl, treat, abort_tps=ABORT_TPS, drift_max=DRIFT_MAX):
    """ctrl/treat: lists of (label, tps). Returns the leg dict.

    Reproduces the recorded gate arithmetic EXACTLY (validated by --selftest
    against the fep1 / w2e2e / mtpdv committed verdicts):
      mean_ctrl, drift=(max-min)/mean*100, ratio=(mean_treat/mean_ctrl-1)*100,
      grade = min(ctrl) >= abort_tps AND drift <= drift_max.
    """
    cv = [v for _, v in ctrl if v]
    tv = [v for _, v in treat if v]
    leg = {"name": name, "ctrl": ctrl, "treat": treat}
    if not cv or not tv:
        leg.update(grade=None, status="MISSING",
                   reason=f"missing arm data (ctrl={len(cv)} treat={len(tv)})")
        return leg
    mc = sum(cv) / len(cv)
    mt = sum(tv) / len(tv)
    drift = (max(cv) - min(cv)) / mc * 100 if len(cv) > 1 else 0.0
    ratio = (mt / mc - 1) * 100
    # separation diagnostics (reported, not gates — the mtpdv cross-pass class)
    sep = {"treat_outside_ctrl_bracket": bool(mt > max(cv) or mt < min(cv)),
           "ctrl_bracket": [round(min(cv), 2), round(max(cv), 2)],
           "treat_mean": round(mt, 2)}
    if len(cv) >= 2 and len(tv) >= 2:
        r1 = (tv[0] / cv[0] - 1) * 100
        r2 = (tv[1] / cv[1] - 1) * 100
        sep["pass_ratios"] = [round(r1, 1), round(r2, 1)]
        sep["direction_agree"] = (r1 > 0) == (r2 > 0)
        sep["spread_pp"] = round(abs(r1 - r2), 1)
        sep["spread_flag"] = sep["spread_pp"] > 5.0
    leg.update(mean_ctrl=round(mc, 2), mean_treat=round(mt, 2),
               drift=round(drift, 1), ratio=round(ratio, 1),
               min_ctrl=round(min(cv), 2), gates={"floor": min(cv) >= abort_tps,
               "drift": drift <= drift_max}, separation=sep)
    leg["status"] = "OK"
    return leg


def apply_window(leg, window_state, anchor_ok=None):
    """G3/G4 + the DEFERRED rule. Mutates leg in place.

    window_state: the leg's window class from its OWN arm probes (QUIET only).
    anchor_ok:    None (not applicable), True/False for the leg-A anchor gate.
    """
    leg["window"] = window_state
    g = leg.get("gates")
    if g is None:
        leg["grade"] = None
        leg["verdict"] = "MISSING"
        return leg
    quiet = window_state == "QUIET"
    anchor = True if anchor_ok is None else bool(anchor_ok)
    g["window_quiet"] = quiet
    if "anchor" in g or anchor_ok is not None:
        g["anchor"] = anchor
    ok = g["floor"] and g["drift"] and quiet and anchor
    leg["verdict"] = "VERDICT-GRADE" if ok else (
        "DEFERRED" if not quiet else "NOT-VERDICT-GRADE")
    leg["grade"] = ok
    return leg


# --- campaign parse ----------------------------------------------------------

def read_arm_index(out):
    path = os.path.join(out, "arm_index.csv")
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as fh:
        for row in csv.DictReader(fh):
            rows.append(row)
    return rows


def collect_arm(out, label):
    """Arm t/s + pp512 + tok/J + acceptance from the OUT dir (bench log OR
    gen JSONs — the two arm kinds of this campaign)."""
    arm = {"label": label}
    blog = os.path.join(out, f"bench-{label}.log")
    if os.path.exists(blog):
        arm["tg128"] = bench_tps(blog, "tg128")
        arm["pp512"] = bench_tps(blog, "pp512")
        arm["kind"] = "bench"
    gens = sorted(glob.glob(os.path.join(out, f"gen-{label}-*.json")))
    if gens:
        vals = [v for v in (gen_tps(g) for g in gens) if v]
        if vals:
            arm["tps"] = sum(vals) / len(vals)
            arm["kind"] = "server"
            arm["reps"] = len(vals)
            arm["content"] = gen_content(gens[0])
    slog = os.path.join(out, f"server-{label}.log")
    if os.path.exists(slog):
        arm["acceptance"] = acceptance(slog)
    ecsv = os.path.join(out, f"{label}.energy.csv")
    if os.path.exists(ecsv):
        arm["energy_samples"] = len(energy_rows(ecsv))
    return arm


def side_of(label):
    """Arm-label -> side mapping for the all-on campaign arm matrix.

    S* = stock-pin control | E0* = engine tree, runtime knobs OFF |
    E1* = engine tree, all-on | M1/M0/MN = MTP serving legs (all-on build).
    """
    if label.startswith("S-") or label.startswith("S_"):
        return "S"
    if label.startswith("E0-") or label.startswith("E0_"):
        return "E0"
    if label.startswith("E1-") or label.startswith("E1_"):
        return "E1"
    if label.startswith("mtpdv1-") or label.startswith("mtpdv1_"):
        return "M1"
    if label.startswith("mtpdv0-") or label.startswith("mtpdv0_"):
        return "M0"
    if label.startswith("nomtp-") or label.startswith("nomtp_"):
        return "MN"
    return "?"


def probe_values_for(out, labels):
    """Probe values recorded for the given arm labels (pre/post) from
    probes.csv — the per-leg window evidence."""
    path = os.path.join(out, "probes.csv")
    vals = []
    for label, v in read_probes(path):
        for lab in labels:
            if lab in label:
                vals.append(v)
    return vals


def parse_campaign(out, abort_tps=ABORT_TPS, drift_max=DRIFT_MAX,
                   anchor_tps=ANCHOR_TPS):
    rows = read_arm_index(out)
    labels = [r["label"] for r in rows]
    arms = {lab: collect_arm(out, lab) for lab in labels}
    for r in rows:  # carry rc/probes/wall from the index
        a = arms.setdefault(r["label"], {"label": r["label"]})
        a.update(rc=r.get("rc"), probe_pre=r.get("probe_pre_s"),
                 probe_post=r.get("probe_post_s"), wall_s=r.get("wall_s"),
                 env=r.get("env", ""))

    by_side = {}
    for lab, a in arms.items():
        by_side.setdefault(side_of(lab), []).append(lab)

    legs = {}
    # --- leg A: bench composite (the exit-anchor decision number) -----------
    S = sorted(by_side.get("S", []))
    E0 = sorted(by_side.get("E0", []))
    E1 = sorted(by_side.get("E1", []))

    def arm_tps(lab):
        a = arms.get(lab, {})
        return a.get("tg128") if a.get("kind") == "bench" else a.get("tps")

    def mk(side_labels):
        return [(l, arm_tps(l)) for l in side_labels]

    if S and E1:
        legs["legA1_composite"] = leg_gate("legA1 all-on vs stock (COMPOSITE HEADLINE)",
                                           mk(S), mk(E1), abort_tps, drift_max)
    if S and E0:
        legs["legA2_treedelta_fep1"] = leg_gate(
            "legA2 engine(knobs-off) vs stock (tree-delta + F-EP1; two-build, confounded)",
            mk(S), mk(E0), abort_tps, drift_max)
    if E0 and E1:
        legs["legA3_runtime_knobs"] = leg_gate(
            "legA3 all-on vs engine(knobs-off) — SAME BINARY (zero-confound lever split)",
            mk(E0), mk(E1), abort_tps, drift_max)

    # --- leg B: MTP serving legs on the all-on build ------------------------
    M1, M0, MN = (sorted(by_side.get(k, [])) for k in ("M1", "M0", "MN"))
    if M0 and M1:
        legs["legB1_mtpdv"] = leg_gate("legB1 MTP_DV=1 vs =0 (fusion prize, composite build)",
                                       mk(M0), mk(M1), abort_tps, drift_max)
    if MN and M1:
        legs["legB2_mtp_value"] = leg_gate("legB2 MTP-on(DV=1) vs no-MTP (LEG2 value question; prior -4.4%)",
                                           mk(MN), mk(M1), abort_tps, drift_max)

    # --- window classification per leg (G3) + anchor gate (G4) --------------
    all_probes = read_probes(os.path.join(out, "probes.csv"))
    # Window class = probes recorded DURING the campaign (arm pre/post +
    # campaign-post). Gate-loop probes, campaign-pre, and the campaign-open
    # marker precede/accompany window opening — they do not describe the
    # measurement window (a degraded gate probe that preceded the open window
    # must not void an otherwise-quiet campaign).
    PRE_WINDOW = ("campaign-gate-probe", "campaign-pre", "campaign-open")
    camp_probes = [v for lab, v in all_probes if not lab.startswith(PRE_WINDOW)]
    camp_state, _ = classify_probes(camp_probes)
    anchor_lab = S[0] if S else None
    anchor_tps_val = arm_tps(anchor_lab) if anchor_lab else None
    anchor_ok = None if anchor_tps_val is None else anchor_tps_val >= anchor_tps
    for name, leg in legs.items():
        side_labels = {"legA1_composite": S + E1, "legA2_treedelta_fep1": S + E0,
                       "legA3_runtime_knobs": E0 + E1, "legB1_mtpdv": M0 + M1,
                       "legB2_mtp_value": MN + M1}.get(name, [])
        leg_probes = probe_values_for(out, side_labels)
        leg_state, _ = classify_probes(leg_probes)
        # campaign-level probes count too (a degraded campaign window voids
        # every leg — no leg can be verdict-grade outside a quiet window);
        # worst-class-wins across the leg's own probes and the campaign record
        eff = camp_state if _RANK[camp_state] > _RANK[leg_state] else leg_state
        anchor_for_leg = anchor_ok if name.startswith("legA") else None
        apply_window(leg, eff, anchor_for_leg)

    # --- tok/J on every decode arm (leg C — folded into every arm) ----------
    tokj_out = {}
    for lab, a in arms.items():
        tps = a.get("tg128") if a.get("kind") == "bench" else a.get("tps")
        ecsv = os.path.join(out, f"{lab}.energy.csv")
        tj = tokj(ecsv, tps) if os.path.exists(ecsv) else None
        if tj:
            tokj_out[lab] = tj
        a["tokj"] = tj

    # --- V-D output preservation (MTP legs; hypothesis check, reported) -----
    vd = {}
    for p in (sorted({l.split("-")[-1] for l in M1 if "-" in l}) if M1 else []):
        cf = next((arms[l].get("content") for l in M1 if l.endswith("-" + p)), None)
        cn = next((arms[l].get("content") for l in MN if l.endswith("-" + p)), None)
        if cf is not None and cn is not None:
            same = cf == cn
            vd[f"pass{p}"] = "IDENTICAL" if same else "DIFFER"
            if not same:
                i = 0
                while i < min(len(cf), len(cn)) and cf[i] == cn[i]:
                    i += 1
                vd[f"pass{p}_first_divergence_char"] = i

    # --- top-level verdict + decision class ---------------------------------
    graded = [n for n, l in legs.items() if l.get("verdict") == "VERDICT-GRADE"]
    e1_mean = None
    if E1:
        vals = [v for v in (arm_tps(l) for l in E1) if v is not None]
        e1_mean = round(sum(vals) / len(vals), 2) if vals else None
    if not legs:
        verdict = "DEFERRED"
        reason = "no arms recorded (campaign never ran or window never opened)"
    elif not graded:
        verdict = "DEFERRED"
        if camp_state == "QUIET" and anchor_ok is False:
            reason = ("no leg verdict-grade: control anchor below the healthy class "
                      "(%s < %s t/s) — window inference-depressed despite quiet "
                      "sha256 probes; DEFERRED, never a degraded stamp"
                      % (anchor_tps_val, anchor_tps))
        else:
            reason = ("no leg reached verdict-grade-in-quiet (window class %s) — "
                      "DEFERRED, never a degraded stamp" % camp_state)
    else:
        verdict = "COMPLETE"
        reason = ""
    decision_class = None
    if verdict == "COMPLETE" and e1_mean is not None:
        if e1_mean >= 85:
            decision_class = "EXIT-ANCHOR-REDECISION-MATERIAL (>=2x incumbent 42.41 ~85 class)"
        elif e1_mean >= 60:
            decision_class = "ABOVE-50-60-BELOW-85 (record; user decision)"
        elif e1_mean >= 50:
            decision_class = "F-EP2-CLASS-BAR (decision material: different-arithmetic work + batch-serving sparse FA)"
        else:
            decision_class = "BELOW-50-60-CLASS (further kernel work needed)"

    result = {
        "campaign": "all-on composite (stock-pin vs all-levers-on)",
        "out_dir": out,
        "verdict": verdict,
        "reason": reason,
        "campaign_window": camp_state,
        "gates": {"abort_tps": abort_tps, "drift_max": drift_max,
                  "quiet_band_s": [QUIET_LO, QUIET_HI], "anchor_tps": anchor_tps,
                  "consecutive_quiet_to_open": CONSEC_QUIET},
        "anchor": {"arm": anchor_lab, "tg128": anchor_tps_val,
                   "ok": anchor_ok, "threshold": anchor_tps},
        "all_on_mean_tg128": e1_mean,
        "decision_class": decision_class,
        "arms": arms,
        "legs": legs,
        "tokJ": tokj_out,
        "vd_output_preservation": vd,
        "graded_legs": graded,
    }
    return result


def decision_bands(all_on_mean):
    """The post-campaign decision rules (PROTOCOL.md §decision-rules) as data."""
    if all_on_mean is None:
        return "UNDECIDED (no verdict-grade composite)"
    if all_on_mean >= 85:
        return ">=85 t/s class -> exit-anchor re-decision material (>=2x incumbent)"
    if all_on_mean >= 60:
        return "60-85 -> above the 50-60 bar, below the exit anchor; user decision"
    if all_on_mean >= 50:
        return "50-60 class -> the bar needs F-EP2-class different-arithmetic work + batch-serving sparse FA (decision material for the user)"
    return "<50 -> below class; further kernel work"


# --- replay adapters (dry-run validation against committed prior campaigns) --

def replay_fep1(d):
    """results/kernel-fep1/raw/e2e — ctrl-1..3 vs treat-1..3, tg128 A-B-A
    MIRRORS=2. Recorded verdict (e2e-ab.log): mean_control=40.93 drift=2.9%
    ratio=+1.8% => VERDICT-GRADE."""
    legs = []
    ctrl, treat = [], []
    for i in (1, 2, 3):
        for pre, bucket in (("ctrl", ctrl), ("treat", treat)):
            p = os.path.join(d, f"{pre}-{i}.log")
            if os.path.exists(p):
                bucket.append((f"{pre}-{i}", bench_tps(p, "tg128")))
    leg = leg_gate("fep1-replay", ctrl, treat)
    leg["window_recorded_gates"] = ("VERDICT-GRADE" if leg.get("gates", {}).get("floor")
                                    and leg.get("gates", {}).get("drift") else "NOT")
    # probes from arm_index.csv (label,which,rc,ts,pre,post,wall)
    probes = []
    ap = os.path.join(d, "arm_index.csv")
    if os.path.exists(ap):
        for row in csv.reader(open(ap)):
            if len(row) >= 6:
                for v in (row[4], row[5]):
                    try:
                        probes.append(float(v))
                    except ValueError:
                        pass
    leg["window_new_rule"], _ = classify_probes(probes)
    leg["probes"] = probes
    legs.append(leg)
    return legs


def replay_w2e2e(d):
    """results/kernel-sparsefa-impl/raw/w2e2e — knob0/knob1/knob0 tg128 A-B-A.
    Recorded verdict (ab_verdict.txt): A1=15.67 B=18.60 A2=16.48 delta=+15.71%
    drift=5.04% => VERDICT-GRADE (window was DEGRADED 8.7-9.6 s — the amendment
    re-stamp reason; under the new quiet-only rule this leg is DEFERRED)."""
    a1 = bench_tps(os.path.join(d, "bench_tkmoff_a1.log"), "tg128")
    b = bench_tps(os.path.join(d, "bench_tkmon_b.log"), "tg128")
    a2 = bench_tps(os.path.join(d, "bench_tkmoff_a2.log"), "tg128")
    leg = leg_gate("w2e2e-replay", [("off_a1", a1), ("off_a2", a2)], [("on_b", b)])
    leg["window_recorded_gates"] = ("VERDICT-GRADE" if leg.get("gates", {}).get("floor")
                                    and leg.get("gates", {}).get("drift") else "NOT")
    probes = []
    for src in ("probes.log",):
        p = os.path.join(d, src)
        if os.path.exists(p):
            probes += [v for _, v in read_probes(p)]
    idx = os.path.join(d, "ab_index.csv")
    if os.path.exists(idx):
        for row in csv.DictReader(open(idx)):
            for k in ("probe_pre", "probe_post"):
                try:
                    probes.append(float(row[k]))
                except (TypeError, ValueError):
                    pass
    leg["window_new_rule"], _ = classify_probes(probes)
    leg["probes"] = probes
    return [leg]


def replay_mtpdv(d):
    """results/kernel-mtpdv-impl/raw/wi5-e2e — server-based bounded gens.
    Recorded verdicts (e2e-driver.log): leg1 fused-vs-stock +4.1% drift 5.3%,
    leg2 fused-vs-nomtp -4.4% drift 1.0%, both VERDICT-GRADE; acceptance
    0.55602 (134/241) stock / 0.62832 (142/226) fused."""
    def arm_tps(label):
        gens = sorted(glob.glob(os.path.join(d, f"gen-{label}-*.json")))
        vals = [v for v in (gen_tps(g) for g in gens) if v]
        return (sum(vals) / len(vals)) if vals else None

    labels = ["stock-1", "stock-2", "fused-1", "fused-2", "nomtp-1", "nomtp-2"]
    tps = {l: arm_tps(l) for l in labels}
    legs = []
    legs.append(leg_gate("mtpdv-leg1", [(l, tps[l]) for l in ("stock-1", "stock-2")],
                         [(l, tps[l]) for l in ("fused-1", "fused-2")]))
    legs.append(leg_gate("mtpdv-leg2", [(l, tps[l]) for l in ("nomtp-1", "nomtp-2")],
                         [(l, tps[l]) for l in ("fused-1", "fused-2")]))
    acc = {l: acceptance(os.path.join(d, f"server-{l}.log")) for l in labels}
    # window from the driver log probes (probe-pre=N.NNs lines)
    probes = []
    dl = os.path.join(d, "e2e-driver.log")
    if os.path.exists(dl):
        for _, v in read_probes(dl):
            probes.append(v)
    for leg in legs:
        leg["window_new_rule"], _ = classify_probes(probes)
        leg["probes"] = probes
    return legs, acc


# --- gate-loop simulation (the launcher window-gate dry-run) ----------------

def gate_check(probe_file, budget_probes=12, quiet_hi=QUIET_HI,
               consec=CONSEC_QUIET):
    """Simulate the launcher's window-gate loop against a fake probe file.

    The launcher opens the window after `consec` consecutive QUIET probes
    (<= quiet_hi) and DEFERs when the probe budget is exhausted without one
    (the task's decision-grade rule: no quiet window -> DEFERRED, never a
    degraded stamp). Mirrors campaign_allover_launch.sh gate_loop exactly.
    Returns (decision, detail).
    """
    vals = []
    for lab, v in read_probes(probe_file):
        vals.append(v)
    if not vals:
        for ln in open(probe_file, errors="replace"):
            try:
                vals.append(float(ln.strip()))
            except ValueError:
                pass
    streak = 0
    trace = []
    for i, v in enumerate(vals[:budget_probes]):
        cls = probe_class(v)
        streak = streak + 1 if cls == "QUIET" else 0
        trace.append((i, v, cls, streak))
        if streak >= consec:
            return "OPEN", {"probe": v, "index": i, "streak": streak, "trace": trace}
        if i + 1 >= budget_probes:
            break
    return "DEFERRED", {"reason": "no quiet window within budget",
                        "classes": [c for _, _, c, _ in trace], "trace": trace}


# --- selftest (assert replays reproduce the recorded verdicts) --------------

def _close(a, b, tol=0.06):
    return a is not None and b is not None and abs(a - b) <= tol


def selftest(repo_root, evidence_dir):
    os.makedirs(evidence_dir, exist_ok=True)
    results = []

    def record(name, ok, detail):
        results.append((name, ok, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    # --- replay 1: fep1 e2e (committed: results/kernel-fep1/raw/e2e) --------
    d = os.path.join(repo_root, "results/kernel-fep1/raw/e2e")
    legs = replay_fep1(d)
    leg = legs[0]
    rec_log = open(os.path.join(d, "e2e-ab.log"), errors="replace").read()
    m = re.search(r"mean_control=([0-9.]+).*drift=([0-9.]+)%.*ratio=\+?(-?[0-9.]+)% => (VERDICT-GRADE|NOT-VERDICT-GRADE)", rec_log)
    ok = bool(m) and _close(leg.get("mean_ctrl"), float(m.group(1))) \
        and _close(leg.get("drift"), float(m.group(2))) \
        and _close(leg.get("ratio"), float(m.group(3)))
    record("replay-fep1-e2e", ok,
           f"recomputed mean_ctrl={leg.get('mean_ctrl')} drift={leg.get('drift')}% "
           f"ratio={leg.get('ratio')}% vs recorded {m.group(0) if m else 'MISSING'}; "
           f"new-rule window={leg.get('window_new_rule')} (probes {leg.get('probes')})")

    # --- replay 2: w2e2e (committed: results/kernel-sparsefa-impl/raw/w2e2e) -
    d = os.path.join(repo_root, "results/kernel-sparsefa-impl/raw/w2e2e")
    legs = replay_w2e2e(d)
    leg = legs[0]
    rec = open(os.path.join(d, "ab_verdict.txt"), errors="replace").read()
    m = re.search(r"A1=([0-9.]+) B=([0-9.]+) A2=([0-9.]+).*delta=\+?(-?[0-9.]+)% drift=([0-9.]+)% => (VERDICT-GRADE|NOT)", rec)
    ctrl_vals = [c[1] for c in leg["ctrl"]]
    ok = bool(m) and _close(ctrl_vals[0], float(m.group(1))) \
        and _close(ctrl_vals[1], float(m.group(3))) \
        and _close(leg["treat"][0][1], float(m.group(2))) \
        and _close(leg.get("ratio"), float(m.group(4))) \
        and _close(leg.get("drift"), float(m.group(5)))
    record("replay-w2e2e", ok,
           f"recomputed A={ctrl_vals} B={leg['treat'][0][1]} ratio={leg.get('ratio')}% "
           f"drift={leg.get('drift')}% vs recorded '{m.group(0).strip() if m else 'MISSING'}'; "
           f"new-rule window={leg.get('window_new_rule')} (DEGRADED expected — the "
           f"amendment re-stamp reason; under quiet-only this leg is DEFERRED)")

    # --- replay 3: mtpdv e2e (committed: results/kernel-mtpdv-impl/raw/wi5-e2e)
    d = os.path.join(repo_root, "results/kernel-mtpdv-impl/raw/wi5-e2e")
    legs, acc = replay_mtpdv(d)
    rec = open(os.path.join(d, "e2e-driver.log"), errors="replace").read()
    m1 = re.search(r"leg1 fused-vs-stock:.*mean_ctrl=([0-9.]+) mean_treat=([0-9.]+) drift=([0-9.]+)% ratio=\+?(-?[0-9.]+)% => (VERDICT-GRADE|NOT)", rec)
    m2 = re.search(r"leg2 fused-vs-nomtp:.*mean_ctrl=([0-9.]+) mean_treat=([0-9.]+) drift=([0-9.]+)% ratio=(-?[0-9.]+)% => (VERDICT-GRADE|NOT)", rec)
    l1, l2 = legs
    ok = bool(m1) and _close(l1.get("mean_ctrl"), float(m1.group(1))) \
        and _close(l1.get("mean_treat"), float(m1.group(2))) \
        and _close(l1.get("drift"), float(m1.group(3))) \
        and _close(l1.get("ratio"), float(m1.group(4))) \
        and bool(m2) and _close(l2.get("mean_ctrl"), float(m2.group(1))) \
        and _close(l2.get("drift"), float(m2.group(3))) \
        and _close(l2.get("ratio"), float(m2.group(4)))
    acc_ok = (acc.get("stock-1") or [""])[0].startswith("0.556") and \
             (acc.get("fused-1") or [""])[0].startswith("0.628")
    record("replay-mtpdv-e2e", ok and acc_ok,
           f"leg1 recomputed ctrl={l1.get('mean_ctrl')} treat={l1.get('mean_treat')} "
           f"drift={l1.get('drift')}% ratio={l1.get('ratio')}% (recorded {m1.group(0) if m1 else 'MISSING'}); "
           f"leg2 ratio={l2.get('ratio')}% drift={l2.get('drift')}% (recorded {m2.group(0) if m2 else 'MISSING'}); "
           f"acceptance stock={acc.get('stock-1')} fused={acc.get('fused-1')}; "
           f"new-rule window={l1.get('window_new_rule')} (QUIET expected — quiet-era campaign)")

    # --- gate dry-run: quiet + degraded fake probe sequences ----------------
    tmp = os.path.join(evidence_dir, "_fake")
    os.makedirs(tmp, exist_ok=True)
    quiet_f = os.path.join(tmp, "probes_quiet.txt")
    degr_f = os.path.join(tmp, "probes_degraded.txt")
    with open(quiet_f, "w") as fh:
        fh.write("\n".join("5.4\n5.6\n5.5\n5.9\n5.3\n5.7\n5.4\n5.5\n" .split()) + "\n")
    with open(degr_f, "w") as fh:
        fh.write("9.1\n8.8\n9.6\n11.0\n12.5\n9.9\n8.7\n10.2\n9.1\n8.9\n9.6\n11.9\n")
    dec_q, det_q = gate_check(quiet_f)
    dec_d, det_d = gate_check(degr_f)
    ok = dec_q == "OPEN" and dec_d == "DEFERRED"
    record("gate-dryrun", ok,
           f"quiet sequence -> {dec_q} (at probe {det_q.get('index')}={det_q.get('probe')}s, "
           f"streak {det_q.get('streak')}); degraded sequence -> {dec_d} "
           f"(classes {det_d.get('classes')}) — the gate fires correctly on both")
    os.remove(quiet_f)
    os.remove(degr_f)
    os.rmdir(tmp)

    # --- write the evidence record -------------------------------------------
    ev = os.path.join(evidence_dir, "SELFTEST.txt")
    with open(ev, "w") as fh:
        fh.write("# campaign-allover parser selftest — dry-run validation evidence\n")
        fh.write("# method: the gate arithmetic of campaign_allover_parse.py run against\n")
        fh.write("# COMMITTED real log lines from prior campaigns (fep1 e2e, w2e2e, mtpdv\n")
        fh.write("# e2e) — reproducing their recorded verdicts — plus a fake-probe dry-run\n")
        fh.write("# of the launcher window-gate loop (quiet + degraded sequences).\n")
        fh.write("# reproduce: python3 scripts/campaign_allover_parse.py --selftest \\\n")
        fh.write("#     --repo-root . --evidence-dir results/campaign-allover/dryrun\n\n")
        for name, ok, detail in results:
            fh.write(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}\n")
    n_fail = sum(1 for _, ok, _ in results if not ok)
    print(f"\nselftest: {len(results) - n_fail}/{len(results)} PASS; evidence -> {ev}")
    return n_fail == 0


def main():
    ap = argparse.ArgumentParser(description="ALL-ON composite campaign parser/gates (PROTOCOL.md)")
    ap.add_argument("--out", help="campaign OUT dir -> parse + verdict.json")
    ap.add_argument("--replay", choices=["fep1-e2e", "w2e2e", "mtpdv-e2e"],
                    help="dry-run the gate arithmetic against a committed prior-campaign raw dir")
    ap.add_argument("--selftest", action="store_true",
                    help="run every replay + assert vs recorded verdicts + write evidence")
    ap.add_argument("--repo-root", default=".", help="repo root for --selftest")
    ap.add_argument("--evidence-dir", default="results/campaign-allover/dryrun")
    ap.add_argument("--classify-window", metavar="FILE")
    ap.add_argument("--gate-check", metavar="FILE",
                    help="simulate the launcher window-gate loop against a fake probe file")
    ap.add_argument("--budget", type=int, default=12)
    ap.add_argument("--abort-tps", type=float, default=ABORT_TPS)
    ap.add_argument("--drift-max", type=float, default=DRIFT_MAX)
    ap.add_argument("--anchor-tps", type=float, default=ANCHOR_TPS)
    ap.add_argument("--json-out", help="verdict JSON path (default: <out>/verdict.json)")
    a = ap.parse_args()

    if a.selftest:
        sys.exit(0 if selftest(a.repo_root, a.evidence_dir) else 1)
    if a.replay:
        d = a.replay
        if a.replay == "fep1-e2e":
            legs = replay_fep1(d)
        elif a.replay == "w2e2e":
            legs = replay_w2e2e(d)
        else:
            legs, acc = replay_mtpdv(d)
            print(json.dumps({"acceptance": acc}, indent=1))
        for leg in legs:
            print(json.dumps(leg, indent=1, default=str))
        sys.exit(0)
    if a.classify_window:
        probes = read_probes(a.classify_window)
        state, vals = classify_probes([v for _, v in probes])
        print(json.dumps({"file": a.classify_window, "state": state,
                          "n": len(vals), "values": vals}, indent=1))
        sys.exit(0)
    if a.gate_check:
        dec, det = gate_check(a.gate_check, budget_probes=a.budget)
        print(json.dumps({"decision": dec, "detail": det}, indent=1, default=str))
        sys.exit(0 if dec == "OPEN" else 2)
    if a.out:
        res = parse_campaign(a.out, a.abort_tps, a.drift_max, a.anchor_tps)
        jpath = a.json_out or os.path.join(a.out, "verdict.json")
        with open(jpath, "w") as fh:
            json.dump(res, fh, indent=1, default=str)
        print(json.dumps({k: res[k] for k in
                          ("verdict", "reason", "campaign_window", "anchor",
                           "all_on_mean_tg128", "decision_class", "graded_legs")},
                         indent=1, default=str))
        for name, leg in res["legs"].items():
            print(f"  {name}: ratio={leg.get('ratio')}% drift={leg.get('drift')}% "
                  f"window={leg.get('window')} verdict={leg.get('verdict')}")
        print(f"verdict JSON -> {jpath}")
        sys.exit(0)
    ap.print_help()


if __name__ == "__main__":
    main()
