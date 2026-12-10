#!/usr/bin/env python3
"""mtp_dv_impl_wi0_census.py — WI-0 verify-batch dispatch census parser.

Parses GGML_SCHED_DEBUG=2 server logs (count_router_census.py dump-splitting
pattern) and answers the WI-0 questions (design record §9 WI-0):
  (a) which MUL_MAT_ID nodes exist per graph dump, at which batch sizes B
      (dst nbytes => B: gate/up dst [512,8,B] f32 = 16384*B; down dst
      [2048,8,B] f32 = 65536*B), and hence whether B>1 verify batches are
      present in the decode stream;
  (b) split-freeness: every node's assigned backend + every MUL_MAT_ID
      src's backend — any non-SYCL0 assignment on the expert path is a split
      (the engine-op census lesson: splits are invisible without this log).

Output: per-arm table + per-B>1-dump MUL_MAT_ID extracts (evidence snippets).
Usage: mtp_dv_impl_wi0_census.py <server.log> [<server2.log> ...]
"""
import re, sys

# node line: "node #145 (MUL_MAT_ID):   ffn_moe_gate-0 (  16K) [SYCL0 ...] use=1,c=1:"
# (server log lines carry a "0.00.597.985 D " prefix and run together; parse
# on the raw text, not line-anchored)
NODE_RE = re.compile(
    r"node #\s*(\d+)\s*\(\s*([A-Z_0-9]+)\s*\):\s*"      # idx, op
    r"([^\(\[]+?)\s*\(\s*([^)]+?)\s*\)\s*"              # dst name, size
    r"\[\s*([A-Za-z0-9]+)")                             # dst backend
SRC_RE = re.compile(r"([^\(\[]+?)\s*\(\s*([^)]+?)\s*\)\s*\[\s*([A-Za-z0-9]+)")

def size_bytes(s):
    s = s.strip()
    m = re.match(r"^([\d.]+)([KMG]?)$", s)
    if not m:
        return None
    v = float(m.group(1))
    return int(v * {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3}[m.group(2)])

def dumps_of(text):
    idx = [m.start() for m in re.finditer(r"## SPLIT #0:", text)]
    idx.append(len(text))
    return [text[idx[i]:idx[i + 1]] for i in range(len(idx) - 1)]

def parse_dump(d):
    """Return (nodes, mmid_nodes): nodes = list of (op, name, size, backend)."""
    nodes = []
    for m in NODE_RE.finditer(d):
        # gather src entries that follow until the next node/#-marker
        tail = d[m.end():m.end() + 4000]
        stop = re.search(r"node #\s*\d+\s*\(|## SPLIT|===+", tail)
        if stop:
            tail = tail[:stop.start()]
        srcs = [(sm.group(1).strip(), sm.group(2).strip(), sm.group(3))
                for sm in SRC_RE.finditer(tail)]
        nodes.append({
            "idx": int(m.group(1)), "op": m.group(2),
            "name": m.group(3).strip(), "size": size_bytes(m.group(4)),
            "backend": m.group(5), "srcs": srcs,
        })
    return nodes

def b_of_mmid(n):
    """Infer batch size B from a MUL_MAT_ID dst nbytes (f32)."""
    if n["size"] is None:
        return None
    name = n["name"]
    if name.startswith("ffn_moe_gate") or name.startswith("ffn_moe_up"):
        return n["size"] / 16384.0     # [512,8,B] f32
    if name.startswith("ffn_moe_down"):
        return n["size"] / 65536.0     # [2048,8,B] f32
    return None

def main(paths):
    for p in paths:
        text = open(p, errors="replace").read()
        ds = dumps_of(text)
        print(f"== {p}: {len(ds)} graph dump(s) ==")
        b_hist = {}
        non_sycl = []
        mmid_total = 0
        splits_per_dump = []
        vd_evidence = []
        for i, d in enumerate(ds):
            nodes = parse_dump(d)
            nsplits = len(re.findall(r"## SPLIT #", d))
            splits_per_dump.append(nsplits)
            backends = set(n["backend"] for n in nodes)
            for n in nodes:
                if n["backend"] != "SYCL0":
                    non_sycl.append((i, n["idx"], n["op"], n["name"], n["backend"]))
                if n["op"] == "MUL_MAT_ID":
                    mmid_total += 1
                    b = b_of_mmid(n)
                    key = (n["name"].rsplit("-", 1)[0], b)
                    b_hist[key] = b_hist.get(key, 0) + 1
                    for sname, ssize, sbackend in n["srcs"]:
                        if sbackend != "SYCL0":
                            non_sycl.append((i, n["idx"], "SRC:" + n["op"], sname, sbackend))
            # evidence: first dump containing a B>1 expert node
            if any(n["op"] == "MUL_MAT_ID" and (b_of_mmid(n) or 0) > 1 for n in nodes) and len(vd_evidence) < 2:
                lines = [ln for ln in d.splitlines() if "MUL_MAT_ID" in ln]
                vd_evidence.append((i, lines[:6]))
        print(f"  MUL_MAT_ID nodes total: {mmid_total}; splits/dump: min={min(splits_per_dump) if splits_per_dump else 0} max={max(splits_per_dump) if splits_per_dump else 0}")
        print("  per-role batch-size histogram (role, B) -> count:")
        for k in sorted(b_hist, key=lambda x: (str(x[0]), x[1] or 0)):
            print(f"    {k[0]:20s} B={k[1]}  x{b_hist[k]}")
        print(f"  backend purity: {'ALL SYCL0 (split-FREE)' if not non_sycl else str(len(non_sycl)) + ' NON-SYCL0 ASSIGNMENTS'}")
        for x in non_sycl[:10]:
            print(f"    split: dump={x[0]} node={x[1]} {x[2]} {x[3]} -> {x[4]}")
        for i, lines in vd_evidence:
            print(f"  -- evidence: dump #{i} B>1 MUL_MAT_ID lines (first {len(lines)}):")
            for ln in lines:
                print("    " + ln[:240])

if __name__ == "__main__":
    main(sys.argv[1:])