#!/usr/bin/env python3
# Extract sweep results: per-config moe_gateup/moe_down/decode_w8 stage ms + per-type rows + GPU total + TTFT.
import re, sys, glob, os, statistics

O = "~/kernel-moe-gateup-20270101/logs/sweep2"
stage_re = re.compile(r"^\s+(moe_gateup|moe_down|decode_w8|moe_one_act)\s+([\d.]+) ms\s+([\d.]+)%\s+\((\d+) launches\)")
type_re  = re.compile(r"^\s+(moe_gateup|moe_down|decode_w8) \| (\S+ (?:gate|up|down))\s+([\d.]+) ms\s+\((\d+) launches\)\s+([\d.]+) GB/s\s+([\d.]+) TOPS")
tot_re   = re.compile(r"GPU time by kernel \(last profiled forward\): total ([\d.]+) ms")
ttft_re  = re.compile(r"time to first token ([\d.]+) ms \(([\d.]+) t/s\)")

def parse(path):
    d = {"stages": {}, "types": {}, "total": None, "ttft": None, "ttft_tps": None}
    for line in open(path, errors="replace"):
        m = stage_re.match(line)
        if m:
            d["stages"][m.group(1)] = d["stages"].get(m.group(1), 0) + float(m.group(2))
            continue
        m = type_re.match(line)
        if m:
            d["types"][(m.group(1), m.group(2))] = float(m.group(3))
            continue
        m = tot_re.search(line)
        if m: d["total"] = float(m.group(1)); continue
        m = ttft_re.search(line)
        if m and d["ttft"] is None:
            d["ttft"] = float(m.group(1)); d["ttft_tps"] = float(m.group(2))
    return d

def key_config(name):
    return name.rsplit("-p", 1)[0]

configs = {}
for f in sorted(glob.glob(os.path.join(O, "*.log"))):
    name = os.path.basename(f)[:-4]
    if name in ("sweep-driver",): continue
    d = parse(f)
    if d["total"] is None:  # incomplete run
        print(f"{name}: INCOMPLETE (no total)")
        continue
    configs.setdefault(key_config(name), []).append((name, d))

print(f"{'config':10s} {'pass':5s} {'GPUtot':>9s} {'TTFT_ms':>9s} {'moe_gu':>8s} {'moe_dn':>8s} {'dec_w8':>8s}  per-type gate/up ms")
for cfg, runs in sorted(configs.items()):
    for name, d in runs:
        p = name.rsplit("-p", 1)[1]
        st = d["stages"]
        types = {k: v for k, v in sorted(d["types"].items()) if k[0] == "moe_gateup"}
        tstr = " ".join(f"{k[1].split()[0]}:{v:.0f}" for k, v in types.items())
        print(f"{cfg:10s} {p:5s} {d['total']:9.1f} {(d['ttft'] or 0):9.1f} {st.get('moe_gateup',0):8.1f} {st.get('moe_down',0):8.1f} {st.get('decode_w8',0):8.1f}  {tstr}")

print("\n== warm-pass (p2) medians per config ==")
print(f"{'config':10s} {'GPUtot':>9s} {'TTFT':>9s} {'moe_gu':>8s} {'moe_dn':>8s} {'dec_w8':>8s} {'d_vs_base%':>10s}")
base = None
summary = {}
for cfg, runs in sorted(configs.items()):
    p2 = [d for name, d in runs if name.endswith("-p2")]
    if not p2: continue
    agg = {k: statistics.median([d[k] for d in p2]) for k in ("total", "ttft")}
    for stg in ("moe_gateup", "moe_down", "decode_w8"):
        agg[stg] = statistics.median([d["stages"].get(stg, 0) for d in p2])
    summary[cfg] = agg
if "base" in summary:
    b = summary["base"]
    for cfg, agg in summary.items():
        dv = 100 * (agg["total"] - b["total"]) / b["total"] if b["total"] else 0
        print(f"{cfg:10s} {agg['total']:9.1f} {agg['ttft']:9.1f} {agg['moe_gateup']:8.1f} {agg['moe_down']:8.1f} {agg['decode_w8']:8.1f} {dv:+10.2f}")
else:
    for cfg, agg in summary.items():
        print(f"{cfg:10s} {agg['total']:9.1f} {agg['ttft']:9.1f} {agg['moe_gateup']:8.1f} {agg['moe_down']:8.1f} {agg['decode_w8']:8.1f}")