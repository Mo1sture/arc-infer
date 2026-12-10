#!/usr/bin/env python3
"""sparse_fa_impl_census_classify.py — classify a GGML_SCHED_DEBUG=2 graph-dump
log into probe vs production graphs (the results/sparse-fa-design README §2.2
method, re-stamped for the item-4 implementation).

Dump boundaries = "## SPLIT #0: CPU # 0 inputs" lines (first split of each
graph dump). Per dump: node count, TOP_K_MASK node count + placement, split
count, CPU-split count. Usage: python3 this.py <scheddbg.log>
"""
import re
import sys
from collections import Counter


def classify(path):
    lines = open(path, errors="replace").read().splitlines()
    bounds = [i for i, l in enumerate(lines) if l.startswith("## SPLIT #0: CPU # 0 inputs")]
    bounds.append(len(lines))
    print(f"dumps={len(bounds) - 1}")
    for d in range(len(bounds) - 1):
        seg = lines[bounds[d]:bounds[d + 1]]
        nodes = sum(1 for l in seg if l.startswith("node #"))
        tk = [l for l in seg if l.startswith("node #") and "TOP_K_MASK" in l]
        splits = sum(1 for l in seg if l.startswith("## SPLIT"))
        cpusplit = sum(1 for l in seg if l.startswith("## SPLIT") and ": CPU #" in l)
        placements = Counter()
        for l in tk:
            m = re.findall(r"\[\s*(CPU|SYCL0|NULL)\s*\]", l)
            placements[tuple(m[:1])] += 1
        kind = "probe" if tk else "production"
        print(f"dump {d} [{kind}]: nodes={nodes} top_k_mask_nodes={len(tk)} "
              f"placements={dict(placements)} splits={splits} cpu_splits={cpusplit}")


if __name__ == "__main__":
    classify(sys.argv[1])
