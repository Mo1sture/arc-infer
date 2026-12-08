#!/usr/bin/env python3
"""op_profile.py — per-op profile from GGML_SYCL_DEBUG logs.

Usage: op_profile.py <log> [tokens=128]

Aggregates "[SYCL][OP] call" lines: done-counts per op, and (op, src0-name,
src0-type, dims) triples from detail lines. Weight names normalized
(blk.N..., node_N...). Also counts timing-like lines (us/ms suffixes).
"""
import re
import sys
from collections import Counter

path = sys.argv[1]
ntok = int(sys.argv[2]) if len(sys.argv) > 2 else 128

op_re = re.compile(r"call (\S+)( done|:)")
name_re = re.compile(r"src0='([^']*)':type=(\w+);ne=\[([0-9, ]+)\]")
dst_re = re.compile(r"dst='([^']*)':type=(\w+);ne=\[([0-9, ]+)\]")
tim_re = re.compile(r"\b[0-9]+(?:\.[0-9]+)?\s*(?:us|ms)\b")


def pat(name):
    name = re.sub(r"node_\d+", "node_N", name)
    return re.sub(r"\.\d+\.", ".N.", name)


done = Counter()
triples = Counter()
timing = 0
total = 0
with open(path, errors="replace") as f:
    for line in f:
        total += 1
        if "[SYCL][OP] call" not in line:
            if tim_re.search(line):
                timing += 1
            continue
        m = op_re.search(line)
        if not m:
            continue
        op = m.group(1)
        if m.group(2) == " done":
            done[op] += 1
        else:
            s = name_re.search(line)
            d = dst_re.search(line)
            key = (op,
                   pat(s.group(1)) if s else "?",
                   s.group(2) if s else "?",
                   (s.group(3) if s else (d.group(3) if d else "?")).replace(" ", ""))
            triples[key] += 1

print(f"file={path} lines={total} timing_like={timing}")
print(f"== done-calls per token (/{ntok}) ==")
for op, c in done.most_common(40):
    print(f"  {op}: {c} ({c / ntok:.2f}/tok)")
print(f"== src0 triples per token (top 60) ==")
for k, c in triples.most_common(60):
    print(f"  {k[0]} src0={k[1]} type={k[2]} ne=[{k[3]}]: {c} ({c / ntok:.2f}/tok)")
