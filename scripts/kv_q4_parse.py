#!/usr/bin/env python3
"""kv_q4_parse.py — parse the kv-q4 campaign outputs into verdict.json.

Inputs (OUT dir): arm_index.csv, frontier_index.csv, window_class.txt,
ppl32k-<tier>.log, ppl140k-<tier>.log, comp_long-<tier>.log, probes.log.
Gates (results/kv-q4/PREREG.md):
  capacity  — max single-stream FEASIBLE ctx (np1 ladder); slot separation at
              524,288 total (S524_1 np1 vs N2_262_2 np2 vs T64_8_rs np8);
              ratio vs f16 ceiling 262,144.
  decode 64k/140k — per-tier mean±sd, per-round ratio vs f16, worst ratio;
              q4_0 gate: min depth ratio >= 80% (A100 55% check).
  PPL 32k/140k — final estimates + delta vs f16 (q4_0 <= +1.5%, q8_0 <= +0.5%).
-b2 rows REPLACE their violator originals (pre-registered re-run convention).
"""
import csv, json, os, re, statistics, sys

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/arc-infer-kv-q4/OUT-1")
F16_CEILING = 262144  # PR #107 measured f16 servable ceiling (tokens)

rows = list(csv.DictReader(open(f"{OUT}/arm_index.csv")))
# -b2 replaces the violator original
by_base = {}
for r in rows:
    base = r["label"][:-3] if r["label"].endswith("-b2") else r["label"]
    if base not in by_base or r["label"].endswith("-b2"):
        by_base[base] = r
rows = list(by_base.values())


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


# --- decode sets: form in {w0, d64k, d140k} x tier ---
tiers = ["f16", "q8_0", "q4_0"]
decode = {}
for form in ("w0", "d64k", "d140k"):
    per = {t: [] for t in tiers}
    for r in rows:
        if r["form"] == form and r["rc"] == "0":
            v = fnum(r["tg128"])
            if v is not None:
                per[r["tier"]].append(v)
    stats = {}
    for t in tiers:
        xs = per[t]
        stats[t] = {
            "n": len(xs),
            "mean": round(statistics.mean(xs), 2) if xs else None,
            "stdev": round(statistics.stdev(xs), 2) if len(xs) > 1 else 0.0,
            "min": min(xs) if xs else None,
            "max": max(xs) if xs else None,
            "samples": xs,
        }
    # clean subset: sibling stamp exactly "no/no" (both pre and post)
    clean = {t: [] for t in tiers}
    for r in rows:
        if r["form"] == form and r["rc"] == "0" and r["sibling"] == "no/no":
            v = fnum(r["tg128"])
            if v is not None:
                clean[r["tier"]].append(v)
    cstats = {}
    for t in tiers:
        xs = clean[t]
        cstats[t] = {
            "n": len(xs),
            "mean": round(statistics.mean(xs), 2) if xs else None,
            "stdev": round(statistics.stdev(xs), 2) if len(xs) > 1 else 0.0,
            "samples": xs,
        }
    cratios = {}
    for t in ("q8_0", "q4_0"):
        if cstats["f16"]["mean"] and cstats[t]["mean"]:
            pr = [round((a / b - 1) * 100, 2) for a, b in zip(clean[t], clean["f16"]) if b]
            cratios[t] = {
                "clean_mean_ratio_pct": round((cstats[t]["mean"] / cstats["f16"]["mean"] - 1) * 100, 2),
                "clean_worst_pct": min(pr) if pr else None,
                "clean_per_sample_pct": pr,
            }
    ratios = {}
    for t in ("q8_0", "q4_0"):
        if stats["f16"]["mean"] and stats[t]["mean"]:
            per_round = [
                round((a / b - 1) * 100, 2)
                for a, b in zip(per[t], per["f16"])
                if b
            ]
            ratios[t] = {
                "mean_ratio_pct": round((stats[t]["mean"] / stats["f16"]["mean"] - 1) * 100, 2),
                "worst_round_pct": min(per_round) if per_round else None,
                "per_round_pct": per_round,
            }
    decode[form] = {"stats": stats, "clean_stats": cstats, "clean_ratios_vs_f16": cratios, "ratios_vs_f16": ratios}


# --- capacity ladder ---
cap_rows = list(csv.DictReader(open(f"{OUT}/frontier_index.csv")))
ladder = {}
np1_feasible = []
for r in cap_rows:
    ladder[r["label"]] = {
        "np": int(r["np"]),
        "ctx_slot": int(r["ctx_slot"]),
        "ctxarg": int(r["ctxarg"]),
        "type": r["type"],
        "verdict": r["verdict"],
        "mini_agg_tps": r["mini_agg_tps"],
        "n_ctx_slot": r["n_ctx_slot"],
    }
    if r["np"] == "1" and r["verdict"] == "FEASIBLE":
        np1_feasible.append(int(r["ctxarg"]))
sep = {k: ladder.get(k, {}).get("verdict") for k in ("S524_1", "N2_262_2", "T64_8_rs")}
max_np1 = max(np1_feasible) if np1_feasible else None
capacity = {
    "ladder": ladder,
    "np1_feasible_ctxs": sorted(np1_feasible),
    "max_single_stream_feasible_ctx": max_np1,
    "max_single_stream_ratio_vs_f16_262144": round(max_np1 / F16_CEILING, 2) if max_np1 else None,
    "slot_separation_at_524288": sep,
}

# --- PPL ---
ppl = {}
for tag in ("ppl32k", "ppl140k"):
    ppl[tag] = {}
    for t in (["f16", "q8_0", "q4_0"] if tag == "ppl32k" else ["f16", "q4_0"]):
        lf = f"{OUT}/{tag}-{t}.log"
        if not os.path.exists(lf):
            continue
        txt = open(lf, errors="replace").read()
        m = re.search(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.eE+-]+)", txt)
        nchunk = len(re.findall(r"^\[\d+\][\d.]+,", txt, re.M))
        ppl[tag][t] = {
            "ppl": float(m.group(1)) if m else None,
            "err": m.group(2) if m else None,
            "chunks": nchunk,
        }
    if "f16" in ppl[tag] and ppl[tag]["f16"]["ppl"]:
        base = ppl[tag]["f16"]["ppl"]
        for t in ppl[tag]:
            if ppl[tag][t]["ppl"]:
                ppl[tag][t]["delta_vs_f16_pct"] = round((ppl[tag][t]["ppl"] / base - 1) * 100, 3)

# --- greedy long-ctx completion divergence ---
comp = {}
texts = {}
for t in tiers:
    lf = f"{OUT}/comp_long-{t}.log"
    if os.path.exists(lf):
        texts[t] = open(lf, errors="replace").read()
if "f16" in texts:
    ref = texts["f16"]
    for t in tiers:
        if t == "f16" or t not in texts:
            continue
        a, b = ref, texts[t]
        n = min(len(a), len(b))
        i = 0
        while i < n and a[i] == b[i]:
            i += 1
        comp[t] = {
            "identical_to_f16": i >= n and len(a) == len(b),
            "first_divergence_char": i,
            "f16_tail": a[max(0, i - 40):i + 60],
            "other_tail": b[max(0, i - 40):i + 60],
        }

result = {
    "window_class": open(f"{OUT}/window_class.txt").read().strip() if os.path.exists(f"{OUT}/window_class.txt") else None,
    "decode": decode,
    "capacity": capacity,
    "ppl": ppl,
    "comp_long_divergence": comp,
}
json.dump(result, open(f"{OUT}/verdict.json", "w"), indent=1)

# --- console summary ---
print(f"window_class: {result['window_class']}")
for form in ("w0", "d64k", "d140k"):
    d = decode[form]
    line = f"{form}: "
    for t in tiers:
        s = d["stats"][t]
        if s["n"]:
            line += f"{t} {s['mean']}±{s['stdev']}(n={s['n']}) "
    for t in ("q8_0", "q4_0"):
        if t in d["ratios_vs_f16"]:
            r = d["ratios_vs_f16"][t]
            line += f"| {t} {r['mean_ratio_pct']}% (worst {r['worst_round_pct']}%) "
    print(line)
c = capacity
print(f"capacity: max np1 FEASIBLE = {c['max_single_stream_feasible_ctx']} "
      f"({c['max_single_stream_ratio_vs_f16_262144']}x f16 262144); separation@524288: {c['slot_separation_at_524288']}")
for tag in ("ppl32k", "ppl140k"):
    for t, v in ppl[tag].items():
        if v.get("ppl"):
            print(f"{tag} {t}: PPL {v['ppl']} ± {v['err']} (chunks {v['chunks']}) delta {v.get('delta_vs_f16_pct')}%")
for t, v in comp.items():
    print(f"comp_long {t}: identical={v['identical_to_f16']} first_div={v['first_divergence_char']}")
print(f"verdict.json -> {OUT}/verdict.json")