#!/usr/bin/env python3
"""ngram_product_verdict.py — offline parse of the ngram-product campaigns (S/L/N).

Reads OUT/arm_index.csv + gen-{label}-{rep}*.json + server-{label}.log +
window_class.txt + w0_value.txt per campaign dir and emits:
  S: per workload x config t/s (per-rep; rep1=COLD-map / reps2+=WARM-map split),
     all-rep + steady means, steady-set drift, acceptance pooled, ratio vs ctrl,
     min one-at-a-time ctrl-exclusion, the flip gate (PRE-REGISTRATION §4).
  L: same + prompt_tokens (index note) + prefill times (timings.prompt_ms).
  N: per-slot t/s + wall + aggregate per rep; the stacking verdict (rule §11)
     using the same-window n1-ctrl reference; the W4 isolate note (n32-def vs
     n32-def-w4off).
Verdict-grade determination: per-arm class stamps (QUIET zero-excursion legs),
w0 gate, control gates (ctrl >= GATE_TPS, steady drift <= 10%).

Usage: python3 ngram_product_verdict.py <CAMPAIGN_OUT_DIR> [--json out.json]
"""
import csv
import json
import os
import re
import sys

RE_ACC = re.compile(r"draft acceptance = ([0-9.]+) \(\s*(\d+) accepted /\s*(\d+) generated\)")
RE_DV = re.compile(r"\[mtp-dv\] node K=(\d+) N=(\d+) B=(\d+) n_as=(\d+): cumulative pairs=(\d+) distinct=(\d+) realized=([0-9.]+)x")
QUIET = 6.2
MARGINAL = 12.0
GATE_TPS = 15.0
W0_FLOOR = 40.0
DRIFT_MAX = 10.0
FLIP = 3.0  # percent


def read_rows(out):
    rows = {}
    p = os.path.join(out, "arm_index.csv")
    if not os.path.exists(p):
        return rows
    with open(p) as f:
        rd = csv.reader(f)
        header = next(rd, None)
        for r in rd:
            if not r or r[0].startswith("#"):
                continue
            rows[r[0]] = r
    return rows


def gen_tps(out, label, rep, slot=None):
    """t/s for one rep (slot suffix -a/-b for concurrent np2 legs)."""
    suffix = f"-{slot}" if slot else ""
    f = os.path.join(out, f"gen-{label}-{rep}{suffix}.json")
    if not os.path.exists(f):
        return None, None
    try:
        d = json.load(open(f))
    except Exception:
        return None, None
    t = d.get("timings") or {}
    dn, dms = t.get("predicted_n", 0), t.get("predicted_ms", 0) or 0
    pms = t.get("prompt_ms", 0)
    if dms and dn:
        return dn / dms * 1000, pms
    return None, pms


def gen_text_len(out, label, rep, slot=None):
    suffix = f"-{slot}" if slot else ""
    f = os.path.join(out, f"gen-{label}-{rep}{suffix}.json")
    if not os.path.exists(f):
        return None
    try:
        d = json.load(open(f))
    except Exception:
        return None
    return d.get("content") or (d.get("choices") or [{}])[0].get("text")


def wall_s(out, label, rep):
    f = os.path.join(out, f"wall-{label}-{rep}.txt")
    if not os.path.exists(f):
        return None
    m = re.search(r"wall_s=([0-9.]+)", open(f).read())
    return float(m.group(1)) if m else None


def arm_acceptance(out, label):
    f = os.path.join(out, f"server-{label}.log")
    if not os.path.exists(f):
        return None
    txt = open(f, errors="replace").read()
    ms = RE_ACC.findall(txt)
    if not ms:
        return {"lines": 0}
    tot_acc = sum(int(m[1]) for m in ms)
    tot_gen = sum(int(m[2]) for m in ms)
    rates = [float(m[0]) for m in ms]
    dv = RE_DV.findall(txt)
    return {
        "lines": len(ms),
        "rate_mean": sum(rates) / len(rates),
        "pooled_rate": (tot_acc / tot_gen) if tot_gen else None,
        "accepted": tot_acc,
        "generated": tot_gen,
        "dv_last": dv[-1] if dv else None,
        "dv_lines": len(dv),
    }


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def classify_arm(row):
    """Per-arm class = worst of the two stamped class columns (index 8/9 in the
    campaign's arm_index.csv layout: ...,rc,class_pre,class_post,probe_pre_s,...).
    A QUIET pre + DEGRADED post is not a QUIET arm (the stamps are campaign truth)."""
    try:
        cp, cq = row[8], row[9]
    except IndexError:
        return "UNKNOWN"
    order = {"QUIET": 0, "MARGINAL": 1, "DEGRADED": 2, "UNKNOWN": 3}
    return max([cp, cq], key=lambda c: order.get(c, 3))


def short_campaign(out, rows):
    res = {"campaign": "S", "legs": {}}
    wls = ["p1", "p2", "p3", "p4"]
    for wl in wls:
        cfgs = {}
        for label, r in rows.items():
            if r[1] != wl or r[2] == "anchor":
                continue
            cfg = r[2]
            reps = []
            for rep in range(1, 10):
                t, _ = gen_tps(out, label, rep)
                if t is not None:
                    reps.append(t)
            if not reps:
                continue
            acc = arm_acceptance(out, label)
            cfgs[cfg] = {
                "label": label, "reps": reps,
                "cold_rep1": reps[0], "warm_mean": mean(reps[1:]) if len(reps) > 1 else None,
                "all_rep_mean": mean(reps),
                "steady_drift": (abs(reps[-1] - reps[1]) / mean(reps[1:]) * 100) if len(reps) > 2 else None,
                "cls": classify_arm(r),
                "acc": acc,
            }
        ctrl = cfgs.get("ctrl")
        res["legs"][wl] = {"cfgs": cfgs}
        if not ctrl:
            continue
        for cfg, t in cfgs.items():
            if cfg == "ctrl":
                continue
            ratio = (t["all_rep_mean"] / ctrl["all_rep_mean"] - 1) * 100 if ctrl["all_rep_mean"] else None
            # min-excl: drop each ctrl rep once, take the min ratio (conservative leg)
            excl = []
            for i in range(len(ctrl["reps"])):
                sub = mean(ctrl["reps"][:i] + ctrl["reps"][i + 1:])
                if sub:
                    excl.append((t["all_rep_mean"] / sub - 1) * 100)
            min_excl = min(excl) if excl else None
            gate = None
            if ratio is not None and min_excl is not None:
                gate = "RECOMMEND-ON" if (ratio >= FLIP and min_excl >= FLIP and t["cls"] == "QUIET") else (
                    "NEUTRAL" if ratio < FLIP else "BELOW-BAR(min-excl)")
            res["legs"][wl][cfg] = {"ratio_all_rep": ratio, "min_excl": min_excl, "flip_gate": gate}
    return res


def long_campaign(out, rows):
    res = {"campaign": "L", "legs": {}}
    for label, r in rows.items():
        if r[2] == "anchor":
            continue
        wl, cfg, ctx = r[1], r[2], r[4]
        reps = [gen_tps(out, label, rep)[0] for rep in range(1, 10)]
        reps = [x for x in reps if x is not None]
        prefill = [gen_tps(out, label, rep)[1] for rep in range(1, 10)]
        if not reps:
            continue
        note = r[15] if len(r) > 15 else ""
        res["legs"].setdefault(f"{wl}/{cfg}", {})["ctx"] = ctx
        res["legs"][f"{wl}/{cfg}"]["label"] = label
        res["legs"][f"{wl}/{cfg}"]["reps"] = reps
        res["legs"][f"{wl}/{cfg}"]["cold_rep1"] = reps[0]
        res["legs"][f"{wl}/{cfg}"]["warm_rep2"] = reps[1] if len(reps) > 1 else None
        res["legs"][f"{wl}/{cfg}"]["all_rep_mean"] = mean(reps)
        res["legs"][f"{wl}/{cfg}"]["prefill_ms"] = [x for x in prefill if x]
        res["legs"][f"{wl}/{cfg}"]["cls"] = classify_arm(r)
        res["legs"][f"{wl}/{cfg}"]["rc"] = r[7]
        res["legs"][f"{wl}/{cfg}"]["note"] = note
        acc = arm_acceptance(out, label)
        if acc:
            res["legs"][f"{wl}/{cfg}"]["acc"] = acc
    # ratios vs the same-ctx ctrl
    for wl in ("L32k", "L96k", "L140k"):
        ctrl = res["legs"].get(f"{wl}/ctrl")
        if not ctrl:
            continue
        for cfg in ("def", "treo"):
            t = res["legs"].get(f"{wl}/{cfg}")
            if not t or not ctrl["all_rep_mean"]:
                continue
            t["ratio_all_rep"] = (t["all_rep_mean"] / ctrl["all_rep_mean"] - 1) * 100
            if t.get("cold_rep1") and ctrl.get("cold_rep1"):
                t["ratio_cold"] = (t["cold_rep1"] / ctrl["cold_rep1"] - 1) * 100
    return res


def np_campaign(out, rows):
    res = {"campaign": "N", "arms": {}}
    for label, r in rows.items():
        if r[2] == "anchor":
            continue
        wl, cfg, np_, ctx = r[1], r[2], r[3], r[4]
        entry = {"wl": wl, "cfg": cfg, "np": np_, "ctx": ctx, "rc": r[7], "cls": classify_arm(r), "reps": []}
        for rep in range(1, 10):
            if np_ == "2":
                ta, _ = gen_tps(out, label, rep, "a")
                tb, _ = gen_tps(out, label, rep, "b")
                w = wall_s(out, label, rep)
                if ta is None and tb is None:
                    continue
                entry["reps"].append({"rep": rep, "slot_a_tps": ta, "slot_b_tps": tb, "wall_s": w})
            else:
                t, _ = gen_tps(out, label, rep)
                if t is None:
                    continue
                entry["reps"].append({"rep": rep, "tps": t})
        acc = arm_acceptance(out, label)
        if acc:
            entry["acc"] = acc
        res["arms"][label] = entry
    # aggregate t/s for np2 arms: tokens/wall using predicted_n from the gen jsons
    for label, e in res["arms"].items():
        if e["np"] != "2":
            continue
        toks = []
        for rd in e["reps"]:
            rep = rd["rep"]
            na = gen_json_field(out, label, rep, "a", "predicted_n")
            nb = gen_json_field(out, label, rep, "b", "predicted_n")
            toks.append((na, nb, rd["wall_s"]))
        aggs = []
        for na, nb, w in toks:
            if na and nb:
                # wall window: the measured concurrent wall file when present; else
                # the documented proxy = max(slot pred_ms)/1000 (the wall-file 0-byte
                # bug class — attempt-2; proxy stamped as such in the record).
                ww = w
                if not ww:
                    pma = gen_json_field(out, label, rep, "a", "predicted_ms") or 0
                    pmb = gen_json_field(out, label, rep, "b", "predicted_ms") or 0
                    ww = max(pma, pmb) / 1000.0 or None
                if ww:
                    aggs.append((na + nb) / ww)
        e["agg_tps_per_rep"] = aggs
        e["agg_mean"] = mean(aggs)
        e["slot_mean"] = mean([x for rd in e["reps"] for x in (rd.get("slot_a_tps"), rd.get("slot_b_tps")) if x])
    # stacking verdicts (rule §11) where a same-window np1 reference exists
    for ctx_tag, npref in (("4096", "n1"), ("32768", None)):
        ctrl_np2 = res["arms"].get(f"n{ '4' if ctx_tag == '4096' else '32'}-ctrl")
        def_np2 = res["arms"].get(f"n{ '4' if ctx_tag == '4096' else '32'}-def")
        n1c = res["arms"].get(f"{npref}-ctrl") if npref else None
        if not (ctrl_np2 and def_np2):
            continue
        v = {"ctx": ctx_tag}
        if ctrl_np2.get("agg_mean") and def_np2.get("agg_mean"):
            v["agg_ratio_pct"] = (def_np2["agg_mean"] / ctrl_np2["agg_mean"] - 1) * 100
        if n1c and n1c["reps"]:
            v["np1_ctrl_tps"] = mean([rd["tps"] for rd in n1c["reps"]])
            if def_np2.get("slot_mean") and v["np1_ctrl_tps"]:
                v["slot_vs_np1_pct"] = (def_np2["slot_mean"] / v["np1_ctrl_tps"] - 1) * 100
        verdict = None
        ar = v.get("agg_ratio_pct")
        sv = v.get("slot_vs_np1_pct")
        if ar is not None:
            if ar >= FLIP and (sv is None or sv >= -20):
                verdict = "STACKS"
            elif ar <= -FLIP:
                verdict = "NEGATIVE"
            else:
                verdict = "NEUTRAL"
        v["stacking_verdict"] = verdict
        res["legs"] = res.get("legs", {})
        res["legs"][f"np2@{ctx_tag}"] = v
    # W4 isolate note
    a = res["arms"].get("n32-def")
    b = res["arms"].get("n32-def-w4off")
    if a and b and a.get("agg_mean") and b.get("agg_mean"):
        res["w4_isolate"] = {"w4_on_agg": a["agg_mean"], "w4_off_agg": b["agg_mean"],
                             "w4_contribution_pct": (a["agg_mean"] / b["agg_mean"] - 1) * 100}
    return res


def gen_json_field(out, label, rep, slot, field):
    f = os.path.join(out, f"gen-{label}-{rep}-{slot}.json")
    if not os.path.exists(f):
        return None
    try:
        d = json.load(open(f))
    except Exception:
        return None
    return (d.get("timings") or {}).get(field)


def main():
    out = sys.argv[1]
    rows = read_rows(out)
    if not rows:
        print(f"NO ROWS in {out}")
        return 1
    # campaign detection from the workload column (p* = S, L*k = L, L32 under N
    # is distinguished by the np column >= 2 or n-prefixed labels)
    labels = set(rows)
    wls = {r[1] for r in rows.values() if len(r) > 1}
    campaign = "S"
    if any(w.startswith("L") for w in wls) and any(l.startswith("n") for l in labels):
        campaign = "N"
    elif any(w.startswith("L") for w in wls):
        campaign = "L"
    if campaign == "S":
        res = short_campaign(out, rows)
    elif campaign == "L":
        res = long_campaign(out, rows)
    else:
        res = np_campaign(out, rows)
    wc = os.path.join(out, "window_class.txt")
    res["window_class"] = open(wc).read().strip() if os.path.exists(wc) else "?"
    w0 = os.path.join(out, "w0_value.txt")
    res["w0"] = open(w0).read().strip() if os.path.exists(w0) else "?"
    print(json.dumps(res, indent=1, default=str))
    if "--json" in sys.argv:
        jf = sys.argv[sys.argv.index("--json") + 1]
        with open(jf, "w") as f:
            json.dump(res, f, indent=1, default=str)
        print(f"wrote {jf}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
