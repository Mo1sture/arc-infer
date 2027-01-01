#!/usr/bin/env python3
# M1 A/B extraction: warm rounds r2-r4, medians per config.
import re, glob, os, statistics, sys

O = sys.argv[1] if len(sys.argv) > 1 else "logs/ab-onepf"
stage_re = re.compile(r"^\s+(moe_gateup|moe_down|decode_w8)\s+([\d.]+) ms")
tot_re = re.compile(r"GPU time by kernel \(last profiled forward\): total ([\d.]+) ms")
type_re = re.compile(r"^\s+(moe_gateup) \| (\S+ (?:gate|up|down))\s+([\d.]+) ms")
data = {}
for f in sorted(glob.glob(os.path.join(O, "r*.log"))):
    name = os.path.basename(f)[:-4]
    parts = name.split("-", 1)
    if len(parts) != 2 or parts[0] == "r1":
        continue
    rnd, cfg = parts
    d = {"stages": {}, "types": {}, "total": None}
    for line in open(f, errors="replace"):
        m = stage_re.match(line)
        if m:
            d["stages"][m.group(1)] = d["stages"].get(m.group(1), 0) + float(m.group(2))
            continue
        m = tot_re.search(line)
        if m:
            d["total"] = float(m.group(1))
            continue
        m = type_re.match(line)
        if m:
            d["types"][m.group(2)] = d["types"].get(m.group(2), 0) + float(m.group(3))
    if d["total"] is not None:
        data.setdefault(cfg, []).append(d)

hdr = "{:8s} {:>8s} {:>8s} {:>8s} {:>8s}   {}".format("cfg", "GPUtot", "moe_gu", "moe_dn", "dec_w8", "per-type")
print(hdr)
agg = {}
for cfg, ds in sorted(data.items()):
    tot = statistics.median([d["total"] for d in ds])
    gu = statistics.median([d["stages"].get("moe_gateup", 0) for d in ds])
    dn = statistics.median([d["stages"].get("moe_down", 0) for d in ds])
    dw = statistics.median([d["stages"].get("decode_w8", 0) for d in ds])
    types = {}
    for d in ds:
        for k, v in d["types"].items():
            types[k] = types.get(k, 0) + v / len(ds)
    agg[cfg] = (tot, gu)
    tstr = " ".join("{}:{:.0f}".format(k, v) for k, v in sorted(types.items()))
    print("{:8s} {:8.1f} {:8.1f} {:8.1f} {:8.1f}   {}  (n={})".format(cfg, tot, gu, dn, dw, tstr, len(ds)))
if "base" in agg:
    b = agg["base"]
    for cfg, (tot, gu) in agg.items():
        print("{}: GPUtot {:+.2f}%  moe_gateup {:+.2f}%".format(cfg, 100 * (tot - b[0]) / b[0], 100 * (gu - b[1]) / b[1]))