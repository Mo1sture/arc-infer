#!/usr/bin/env python3
"""ngram_spec_verdict.py — offline parse of the ngram-spec A/B campaign output.

Reads OUT/arm_index.csv + gen-{label}-{rep}.json + server-{label}.log and
emits: per-workload x per-config t/s (per-rep + pass means + overall mean),
drift, acceptance stats, [mtp-dv] fused-kernel overlap stats, the legs
(ratio vs ctrl + min one-at-a-time ctrl-exclusion), the verdict-grade gates
and the flip-gate recommendation per workload. Stdlib only.

Usage: python3 ngram_spec_verdict.py <OUT_DIR> [--json out.json]
"""
import csv
import glob
import json
import os
import re
import sys

RE_ACC = re.compile(r"draft acceptance = ([0-9.]+) \(\s*(\d+) accepted /\s*(\d+) generated\)")
RE_DV = re.compile(r"\[mtp-dv\] node K=(\d+) N=(\d+) B=(\d+) n_as=(\d+): cumulative pairs=(\d+) distinct=(\d+) realized=([0-9.]+)x")
RE_BAIL = re.compile(r"\[mtp-dv\].*bail[=: ]+([A-Za-z0-9_\-/(),\s]+)", re.I)

WORKLOADS = ["p1", "p2", "p3"]
CONFIGS = ["ctrl", "def", "short", "treo", "k4v"]


def read_csv(out):
    rows = {}
    with open(os.path.join(out, "arm_index.csv")) as f:
        for r in csv.reader(f):
            if not r or r[0].startswith("#"):
                continue
            label = r[0]
            rows[label] = r
    return rows


def final_labels(rows, quiet=6.2):
    """-b2 replaces its base; return {label: (post_probe, is_violator)} for the final set."""
    final = {}
    for label in rows:
        if label.endswith("-b2"):
            base = label[:-3]
            final[base] = rows[label]
        elif label not in final:
            final[label] = rows[label]
    viol = set()
    for label, r in final.items():
        try:
            if float(r[6]) > quiet:
                viol.add(label)
        except (ValueError, IndexError):
            pass
    return final, viol


def arm_tps(out, label):
    vals = []
    for rep in range(1, 10):
        f = os.path.join(out, f"gen-{label}-{rep}.json")
        if not os.path.exists(f):
            continue
        try:
            d = json.load(open(f))
        except Exception:
            continue
        t = d.get("timings") or {}
        dn, dms = t.get("predicted_n", 0), t.get("predicted_ms", 0) or 0
        if dms and dn:
            vals.append(dn / dms * 1000)
    return vals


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
    bails = RE_BAIL.findall(txt)
    return {
        "lines": len(ms),
        "rate_mean": sum(rates) / len(rates),
        "rate_last": rates[-1],
        "accepted": tot_acc,
        "generated": tot_gen,
        "pooled_rate": (tot_acc / tot_gen) if tot_gen else None,
        "dv_lines": len(dv),
        "dv_last": dv[-1] if dv else None,
        "bail_last": bails[-1] if bails else None,
    }


def mean(v):
    return sum(v) / len(v) if v else None


def main():
    out = sys.argv[1]
    rows = read_csv(out)
    final, viol = final_labels(rows)
    window = "QUIET"
    wc_path = os.path.join(out, "window_class.txt")
    if os.path.exists(wc_path):
        window = open(wc_path).read().strip()

    # group arms: workload -> config -> {pass1: [labels], pass2: [labels]}
    groups = {}
    for label, r in final.items():
        if label.startswith("w0"):
            continue
        if len(r) < 3:
            continue
        wl, cfg = r[1], r[2]
        if wl not in WORKLOADS or cfg not in CONFIGS:
            continue
        pass_no = 2 if label.endswith("-2") else 1
        groups.setdefault(wl, {}).setdefault(cfg, {1: [], 2: []})[pass_no].append(label)

    result = {"window_class": window, "violators": sorted(viol), "workloads": {}}
    print(f"window_class={window}  violators={sorted(viol) or 'none'}")
    print(f"{'wl':<3} {'cfg':<6} {'pass':<5} {'reps(t/s)':<34} {'mean':>7} {'acc pooled':>10} {'acc lines':>9}")
    arm_stats = {}
    for wl in WORKLOADS:
        if wl not in groups:
            continue
        result["workloads"][wl] = {}
        for cfg in CONFIGS:
            if cfg not in groups[wl]:
                continue
            g = groups[wl][cfg]
            pass_means = []
            all_tps = []
            accs = []
            for p in (1, 2):
                labels = g[p]
                if not labels:
                    continue
                p_tps = []
                for lab in labels:
                    vals = arm_tps(out, lab)
                    p_tps.extend(vals)
                    all_tps.extend(vals)
                    a = arm_acceptance(out, lab)
                    if a:
                        accs.append(a)
                if p_tps:
                    pass_means.append(mean(p_tps))
                    print(f"{wl:<3} {cfg:<6} pass{p}   {str([round(v,2) for v in p_tps]):<34} {mean(p_tps):>7.2f}")
            if not all_tps:
                continue
            overall = mean(all_tps)
            drift = abs(pass_means[0] - pass_means[1]) / pass_means[0] * 100 if len(pass_means) == 2 else None
            acc_lines = sum(a["lines"] for a in accs)
            tot_acc = sum(a["accepted"] for a in accs)
            tot_gen = sum(a["generated"] for a in accs)
            pooled = tot_acc / tot_gen if tot_gen else None
            dv = [a["dv_last"] for a in accs if a.get("dv_last")]
            bails = [a["bail_last"] for a in accs if a.get("bail_last")]
            print(f"{wl:<3} {cfg:<6} ALL    (n={len(all_tps)}){'':<19} {overall:>7.2f} "
                  f"{(f'{pooled:.3f}' if pooled is not None else '-'):>10} {acc_lines:>9}"
                  + (f"  drift={drift:.1f}%" if drift is not None else "")
                  + (f"  dv={dv[-1][:60]}" if dv else "")
                  + (f"  bail={bails[-1][:30]}" if bails else ""))
            arm_stats[(wl, cfg)] = {
                "overall": overall, "reps": all_tps, "drift": drift,
                "acc_lines": acc_lines, "acc_pooled": pooled,
                "accepted": tot_acc, "generated": tot_gen,
                "dv_last": dv[-1] if dv else None, "bail_last": bails[-1] if bails else None,
            }
            result["workloads"][wl][cfg] = arm_stats[(wl, cfg)]

    # legs: ratio vs ctrl + min one-at-a-time ctrl-exclusion (per workload)
    print("\nLEGS (ratio vs ctrl, min one-at-a-time ctrl-exclusion):")
    for wl in WORKLOADS:
        if wl not in result["workloads"]:
            continue
        ctrl = result["workloads"][wl].get("ctrl")
        if not ctrl:
            continue
        ctrl_vals = ctrl["reps"]
        ctrl_mean = ctrl["overall"]
        for cfg in CONFIGS:
            if cfg == "ctrl" or cfg not in result["workloads"][wl]:
                continue
            t = result["workloads"][wl][cfg]
            tm = t["overall"]
            ratio = (tm / ctrl_mean - 1) * 100
            excl = []
            for i in range(len(ctrl_vals)):
                sub = ctrl_vals[:i] + ctrl_vals[i + 1:]
                if sub:
                    excl.append((tm / mean(sub) - 1) * 100)
            min_excl = min(excl) if excl else None
            ok = min(ctrl_vals) >= 15 and (ctrl["drift"] is None or ctrl["drift"] <= 10)
            rec = ratio >= 3.0 and min_excl is not None and min_excl >= 3.0 and ok
            print(f"  {wl}/{cfg:<6} ctrl={ctrl_mean:.2f} treat={tm:.2f} ratio={ratio:+.2f}% "
                  f"min-excl={min_excl:+.2f}% => {'VERDICT-GRADE' if ok else 'NOT-VERDICT-GRADE'}"
                  + ("  RECOMMEND-ON" if rec else ""))
            result["workloads"][wl].setdefault(cfg, {})["leg"] = {
                "ratio_pct": ratio, "min_ctrl_excl_pct": min_excl,
                "verdict_grade": ok, "recommend_on": rec,
            }

    # gates summary
    ctrl_gates = []
    for wl in WORKLOADS:
        c = result["workloads"].get(wl, {}).get("ctrl")
        if c:
            ctrl_gates.append((wl, c["overall"] >= 15, c["drift"] is None or c["drift"] <= 10))
    grade = window == "QUIET" and not viol and all(a and b for _, a, b in ctrl_gates)
    print(f"\nVERDICT-GRADE: {'YES' if grade else 'NO'} (window={window}, violators={sorted(viol) or 'none'}, "
          f"ctrl gates={ctrl_gates})")
    result["verdict_grade"] = grade

    if "--json" in sys.argv:
        jp = sys.argv[sys.argv.index("--json") + 1]
        with open(jp, "w") as f:
            json.dump(result, f, indent=1, default=str)
        print(f"json -> {jp}")


if __name__ == "__main__":
    main()
