#!/usr/bin/env python3
"""count_router_census.py — router-role node census for GGML_SCHED_DEBUG=2 logs.

Splits a sched-debug log into graph dumps (delimited by repeated
"## SPLIT #0:" headers) and counts router-role node lines per dump:

  gemv        MUL_MAT rows consuming blk.N.ffn_gate_inp.weight (non-shexp)
  gemv_shexp  MUL_MAT rows consuming blk.N.ffn_gate_inp_shexp.weight
  softmax     SOFT_MAX rows producing ffn_moe_probs-*
  argsort     ARGSORT rows (total; router tail marker)
  tail_moe    GET_ROWS/SUM_ROWS/CLAMP/DIV rows with ffn_moe/moe tensor names
  topk_mask   TOP_K_MASK rows (indexer path — the real CPU-split source)
  fused       ROUTER_FUSED rows (post-patch only)
  nodes_total all "node # " lines

Usage: count_router_census.py <log> [<log2> ...]
Per-dump table + per-dump means. Decode dumps are the uniform ones
(gemv==gemv_shexp==softmax==40); prefill differs — judge from the table.
"""
import re, sys

NODE_RE = re.compile(r"^node #\s*(\d+)\s*\(\s*([A-Z_0-9]+)\s*\)", re.M)

def classify(line):
    if "MUL_MAT" in line and "ffn_moe_logits-" in line:
        return "gemv"
    if "MUL_MAT" in line and ("shared_expert_gate-" in line or "ffn_gate_inp_s" in line):
        # router shexp GEMV — output shared_expert_gate-N, weight truncated
        # to "blk.N.ffn_gate_inp_s" in the dump (fixed-width truncation).
        # MUL_MAT-only: the SIGMOID consumer line also contains the name.
        return "gemv_shexp"
    if "SOFT_MAX" in line and "ffn_moe_probs" in line:
        return "softmax"
    if re.search(r"\bARGSORT\b", line):
        return "argsort"
    if re.search(r"\bTOP_K_MASK\b", line):
        return "topk_mask"
    if re.search(r"\bROUTER_FUS", line):  # dump truncates op names to 10 chars ("ROUTER_FUS")
        return "fused"
    if re.search(r"\b(GET_ROWS|SUM_ROWS|CLAMP|DIV)\b", line) and re.search(r"ffn_moe|moe_", line):
        return "tail_moe"
    return None

def dumps_of(text):
    idx = [m.start() for m in re.finditer(r"^## SPLIT #0:", text, re.M)]
    idx.append(len(text))
    return [text[idx[i]:idx[i+1]] for i in range(len(idx)-1)]

CATS = ["gemv", "gemv_shexp", "softmax", "argsort", "tail_moe", "topk_mask", "fused"]

def main(paths):
    for p in paths:
        text = open(p, errors="replace").read()
        ds = dumps_of(text)
        print(f"== {p}: {len(ds)} dump(s)")
        rows = []
        for i, d in enumerate(ds):
            counts = {c: 0 for c in CATS}
            total = 0
            for line in d.splitlines():
                if line.startswith("node #"):
                    total += 1
                    c = classify(line)
                    if c:
                        counts[c] += 1
            rows.append((i, total, counts))
            print(f"  dump {i}: nodes_total={total:5d} " +
                  " ".join(f"{c}={counts[c]}" for c in CATS if counts[c]))
        if rows:
            import statistics
            tots = [r[1] for r in rows]
            print(f"  MEAN nodes_total={statistics.mean(tots):.1f} "
                  f"min={min(tots)} max={max(tots)}")
            for c in CATS:
                vals = [r[2][c] for r in rows if r[2][c]]
                if vals:
                    print(f"  MEAN {c}={statistics.mean(vals):.1f} "
                          f"(dumps with nonzero: {len(vals)}/{len(rows)}, "
                          f"range {min(vals)}-{max(vals)})")

if __name__ == "__main__":
    main(sys.argv[1:])