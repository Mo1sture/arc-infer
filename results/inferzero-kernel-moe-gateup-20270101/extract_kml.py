#!/usr/bin/env python3
"""KML window extraction: per-cell t/s for A1/B1/B2/A2 + rule arithmetic (ADDENDUM 1)."""
import re, sys, os

W = "~/kernel-moe-gateup-20270101/window-kml"
# LOG| line: prompt N tok (cached C) X.X s (T t/s) | gen G tok Y.Y s (U t/s) | ... [chatcmpl-arcN]
cell_re = re.compile(r"prompt (\d+) tok \(cached (\d+)\) ([\d.]+) s \(([\d.]+) t/s\) \| gen (\d+) tok ([\d.]+) s \(([\d.]+) t/s\)")
walls = {}
for bat in ["KMLA1", "KMLB1", "KMLB2", "KMLA2"]:
    f = os.path.join(W, bat.lower().replace("kml", "") + "-probe.out")
    f = os.path.join(W, {"KMLA1": "a1-probe.out", "KMLB1": "b1-probe.out",
                         "KMLB2": "b2-probe.out", "KMLA2": "a2-probe.out"}[bat])
    cells = []
    for line in open(f, errors="replace"):
        m = cell_re.search(line)
        if m:
            cells.append({"ptok": int(m.group(1)), "cached": int(m.group(2)),
                          "prefill_t": float(m.group(3)), "prefill_ts": float(m.group(4)),
                          "gen_t": float(m.group(6)), "gen_ts": float(m.group(7))})
    # wall times from tsv rows echoed in the probe output / driver log
    for line in open(f, errors="replace"):
        if line.startswith(bat + "\t"):
            parts = line.split("\t")
            if len(parts) >= 3:
                wl = re.search(r"wall=([\d.]+)", parts[2])
                if wl:
                    cells_w = wl.group(1)
    walls[bat] = cells
    print(f"== {bat} ==")
    for c in cells:
        print("  {ptok:>7}tok cached={cached} prefill {prefill_t:6.1f}s {prefill_ts:8.1f} t/s | gen {gen_t:4.1f}s {gen_ts:6.2f} t/s".format(**c))

def med(cells, key, ptok=None):
    v = [c[key] for c in cells if ptok is None or c["ptok"] == ptok]
    return v

print()
print("== per-cell deltas (B2 vs A1 primary; B1 vs A1 warm-up disclosure; A2 vs A1 noise floor) ==")
# match cells by prompt-token bucket
def bucket(c):
    if c["ptok"] < 10000: return "4K"
    if c["ptok"] < 60000: return "36K"
    return "106K"
rows = {}
for bat, cells in walls.items():
    for c in cells:
        rows.setdefault((bucket(c), bat), []).append(c)
for b in ["4K", "36K", "106K"]:
    line = [b.ljust(4)]
    a1 = rows.get((b, "KMLA1"), [])
    for bat in ["KMLA1", "KMLB1", "KMLB2", "KMLA2"]:
        cs = rows.get((b, bat), [])
        if cs:
            pts = ",".join(f"{c['prefill_ts']:.0f}" for c in cs)
            gts = ",".join(f"{c['gen_ts']:.1f}" for c in cs)
            line.append(f"{bat}: {pts}/{gts}")
    print("  ".join(line))
# delta summary
print()
for bat in ["KMLB1", "KMLB2", "KMLA2"]:
    for b in ["4K", "36K", "106K"]:
        a1c = rows.get((b, "KMLA1"), [])
        bc = rows.get((b, bat), [])
        if not a1c or not bc: continue
        for i in range(min(len(a1c), len(bc))):
            dp = 100 * (bc[i]["prefill_ts"] - a1c[i]["prefill_ts"]) / a1c[i]["prefill_ts"]
            dg = 100 * (bc[i]["gen_ts"] - a1c[i]["gen_ts"]) / a1c[i]["gen_ts"] if a1c[i]["gen_ts"] else 0
            flag = "  <-- BEYOND 5%" if abs(dp) >= 5 or abs(dg) >= 5 else ""
            print(f"{bat} vs KMLA1 {b} it{i}: prefill {dp:+.2f}%  gen {dg:+.2f}%{flag}")