#!/usr/bin/env python3
"""KML window extraction v2: probe's OWN cells only.
Foreign-line filters: (a) prompt-token buckets must match probe shapes (47xx/364xx/1065xx),
(b) prefill t/s must be >= 500 (excludes the crawled 54.4 t/s pre-window request lines),
(c) dedup identical (bucket, t/s) tuples (the probe tails repeated log views)."""
import re, os

W = "~/kernel-moe-gateup-20270101/window-kml"
cell_re = re.compile(r"prompt (\d+) tok \(cached (\d+)\) ([\d.]+) s \(([\d.]+) t/s\) \| gen (\d+) tok ([\d.]+) s \(([\d.]+) t/s\)")
FILES = {"KMLA1": "a1-probe.out", "KMLB1": "b1-probe.out", "KMLB2": "b2-probe.out", "KMLA2": "a2-probe.out"}

def bucket(ptok):
    if 4700 <= ptok <= 4800: return "14K"
    if 36400 <= ptok <= 36500: return "112K"
    if 106500 <= ptok <= 106600: return "336K"
    return None

data = {}
for bat, fn in FILES.items():
    seen = set()
    cells = []
    for line in open(os.path.join(W, fn), errors="replace"):
        m = cell_re.search(line)
        if not m: continue
        ptok = int(m.group(1)); b = bucket(ptok)
        if b is None: continue
        pts = float(m.group(4))
        if pts < 500: continue          # crawled foreign line
        key = (b, round(pts, 1), round(float(m.group(7)), 1))
        if key in seen: continue
        seen.add(key)
        cells.append((b, pts, float(m.group(7)), float(m.group(3)), int(m.group(5))))
    cells.sort(key=lambda c: (c[0], c[1]))
    data[bat] = cells
    print(f"== {bat} ==")
    for b, pts, gts, ptime, gtok in cells:
        print(f"   {b:>4}  prefill {ptime:6.1f}s {pts:8.1f} t/s | gen {gtok} tok {gts:6.2f} t/s")

print()
print("== fresh-vs-fresh comparison (B vs A2; A1 = stale-instance artifact, disclosed) ==")
for b in ["14K", "112K", "336K"]:
    for bat in ["KMLB1", "KMLB2"]:
        bc = [c for c in data[bat] if c[0] == b]
        ac = [c for c in data["KMLA2"] if c[0] == b]
        if not bc or not ac: continue
        bp = max(c[1] for c in bc); ap = max(c[1] for c in ac)
        bp_min = min(c[1] for c in bc); ap_min = min(c[1] for c in ac)
        bg = max(c[2] for c in bc); ag = max(c[2] for c in ac)
        print(f"  {b}: {bat} prefill {bp_min:.0f}-{bp:.0f} vs A2 {ap_min:.0f}-{ap:.0f} t/s "
              f"(best-vs-best {100*(bp-ap)/ap:+.1f}%) | gen best {bg:.1f} vs {ag:.1f} ({100*(bg-ag)/ag:+.1f}%)")
print()
print("== within-arm spread (the rig's own noise floor, same build+state) ==")
for bat in ["KMLB1", "KMLB2", "KMLA2"]:
    for b in ["14K", "112K", "336K"]:
        cs = [c[1] for c in data[bat] if c[0] == b]
        if len(cs) >= 2:
            print(f"  {bat} {b}: {min(cs):.0f}-{max(cs):.0f} t/s ({100*(max(cs)-min(cs))/min(cs):.1f}% spread)")