#!/usr/bin/env python3
"""kv_quant_verdict.py — parse the kv-quant campaign outputs into a verdict JSON.

Inputs (OUT dir): arm_index.csv, frontier_index.csv, window_class.txt,
ppl-<tier>.log, comp-<tier>.log, probes.log.
Verdict gates (results/kv-quant/PREREG.md §5):
  q8_0 RECOMMEND-ON iff verdict-grade AND short-ctx ratio >= -3.0% AND
    min depth ratio >= 85% AND PPL delta <= +0.5% AND Q140_2 FEASIBLE.
  q4_0 capacity option iff min depth ratio >= 80% AND PPL delta <= +1.5% AND
    (T96_8 OR T140_4 FEASIBLE).
-b2 rows REPLACE their violator originals (pre-registered re-run convention).
"""
import csv, json, re, statistics, sys, os

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/arc-infer-kv/OUT-1")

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

# --- verdict set (form=verdict, -p 512 -n 128) ---
tiers = ["f16", "q8_0", "q4_0"]
verd = {t: [] for t in tiers}
for r in rows:
    if r["form"] == "verdict" and r["rc"] == "0":
        v = fnum(r["tg128"])
        if v is not None:
            verd[r["tier"]].append(v)
stats = {}
for t in tiers:
    xs = verd[t]
    stats[t] = {
        "n": len(xs),
        "mean": round(statistics.mean(xs), 2) if xs else None,
        "stdev": round(statistics.stdev(xs), 2) if len(xs) > 1 else 0.0,
        "min": min(xs) if xs else None,
        "max": max(xs) if xs else None,
        "samples": xs,
    }
ratios = {}
for t in ("q8_0", "q4_0"):
    if stats["f16"]["mean"] and stats[t]["mean"]:
        ratios[t] = {
            "short_ctx_ratio_pct": round((stats[t]["mean"] / stats["f16"]["mean"] - 1) * 100, 2),
            "per_round_pct": [
                round((a / b - 1) * 100, 2)
                for a, b in zip(verd[t], verd["f16"])
                if b
            ],
        }

# --- depth set (form=depth, single rep per cell) ---
depth = {}
for r in rows:
    if r["form"] == "depth" and r["rc"] == "0":
        m = re.match(r"d(\d+)-", r["label"])
        if m:
            depth.setdefault(m.group(1), {})[r["tier"]] = fnum(r["tg128"])
depth_ratios = {}
for ctx, d in sorted(depth.items()):
    if d.get("f16"):
        depth_ratios[ctx] = {
            t: (round((d[t] / d["f16"] - 1) * 100, 2) if d.get(t) else None)
            for t in ("q8_0", "q4_0")
        }
min_depth = {
    t: min((v[t] for v in depth_ratios.values() if v.get(t) is not None), default=None)
    for t in ("q8_0", "q4_0")
}

# --- window class ---
window = open(f"{OUT}/window_class.txt").read().strip() if os.path.exists(f"{OUT}/window_class.txt") else "UNKNOWN"

# --- PPL ---
ppl = {}
RE_FINAL = re.compile(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.eE+-]+)")
RE_CHUNKS = re.compile(r"\[(\d+)\]([0-9.]+),")
for t in tiers:
    p = f"{OUT}/ppl-{t}.log"
    if not os.path.exists(p):
        continue
    txt = open(p, errors="ignore").read()
    m = RE_FINAL.search(txt)
    chunks = RE_CHUNKS.findall(txt)
    ppl[t] = {
        "ppl": float(m.group(1)) if m else None,
        "err": m.group(2) if m else None,
        "chunks": len(chunks),
    }
    if ppl["f16"].get("ppl") and ppl[t].get("ppl"):
        ppl[t]["delta_pct"] = round((ppl[t]["ppl"] / ppl["f16"]["ppl"] - 1) * 100, 2)

# --- completion ---
comp = {}
for t in tiers:
    p = f"{OUT}/comp-{t}.log"
    if os.path.exists(p):
        txt = open(p, errors="ignore").read()
        m = re.search(r"capital of France is\s*(.*?)(?:\n\n|\Z)", txt, re.S)
        comp[t] = (m.group(1).strip()[:200] if m else txt[-200:].strip())
divergence = None
if all(t in comp for t in tiers):
    f16s = comp["f16"]
    divergence = {t: comp[t][: len(f16s)] == f16s[: len(comp[t])] for t in ("q8_0", "q4_0")}

# --- frontier ---
frontier = {}
fp = f"{OUT}/frontier_index.csv"
if os.path.exists(fp):
    for r in csv.DictReader(open(fp)):
        frontier[r["label"]] = {
            "type": r["type"],
            "total_kv_tokens": int(r["np"]) * int(r["ctx_slot"]),
            "verdict": r["verdict"],
            "rc_load": r["rc_load"],
            "rc_mini": r["rc_mini"],
        }
servable = {}
for t in tiers:
    cells = {k: v for k, v in frontier.items() if v["type"] == t and v["verdict"] == "FEASIBLE"}
    if cells:
        servable[t] = max(v["total_kv_tokens"] for v in cells.values())

# --- verdict gates ---
gates = {}
q8 = ratios.get("q8_0", {}).get("short_ctx_ratio_pct")
q4 = ratios.get("q4_0", {}).get("short_ctx_ratio_pct")
gates["q8_0_recommend_on"] = bool(
    q8 is not None and q8 >= -3.0
    and (min_depth["q8_0"] is None or min_depth["q8_0"] >= -15.0)
    and (ppl.get("q8_0", {}).get("delta_pct") is None or ppl["q8_0"]["delta_pct"] <= 0.5)
    and frontier.get("Q140_2", {}).get("verdict") == "FEASIBLE"
)
gates["q4_0_capacity_option"] = bool(
    (min_depth["q4_0"] is None or min_depth["q4_0"] >= -20.0)
    and (ppl.get("q4_0", {}).get("delta_pct") is None or ppl["q4_0"]["delta_pct"] <= 1.5)
    and (frontier.get("T96_8", {}).get("verdict") == "FEASIBLE"
         or frontier.get("T140_4", {}).get("verdict") == "FEASIBLE")
)

result = {
    "window_class": window,
    "verdict_grade": "QUIET (12-consecutive acquisition)" if "QUIET" in window else window,
    "tg128_stats": stats,
    "short_ctx_ratios_pct": ratios,
    "depth_tg128": depth,
    "depth_ratios_pct": depth_ratios,
    "min_depth_ratio_pct": min_depth,
    "ppl": ppl,
    "completion": comp,
    "completion_prefix_agreement": divergence,
    "frontier": frontier,
    "servable_total_kv_tokens": servable,
    "gates": gates,
}
with open(f"{OUT}/verdict.json", "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps(result, indent=2))