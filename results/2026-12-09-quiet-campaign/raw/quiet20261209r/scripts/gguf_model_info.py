#!/usr/bin/env python3
"""gguf_model_info.py — dump GGUF metadata + tensor-shape summary for kernel-lab planning.

Usage: python3 gguf_model_info.py model.gguf

Reads header sections only (safe on split/multi-GB files). Prints:
  - all KV metadata (values truncated at 200 chars)
  - tensor type histogram
  - aggregated tensor-name patterns (layer indices -> .N.) with counts + shapes
"""
import re
import struct
import sys
from collections import Counter, defaultdict

TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
         9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
         15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
         20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16",
         26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0",
         35: "TQ2_0", 39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0", 43: "F8_E4M3"}
# ^ verified against host ggml/include/ggml.h enum ggml_type (llama.cpp pin b12992, 2026-12-07)


def read_str(f):
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", "replace")


SIMPLE = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
          10: "Q", 11: "q", 12: "d"}


def read_value(f, t):
    if t == 8:
        return read_str(f)
    if t == 9:
        (et,) = struct.unpack("<I", f.read(4))
        (n,) = struct.unpack("<Q", f.read(8))
        if et == 8:
            return [read_str(f) for _ in range(n)]
        sz = struct.calcsize("<" + SIMPLE[et])
        return [struct.unpack("<" + SIMPLE[et], f.read(sz))[0] for _ in range(n)]
    sz = struct.calcsize("<" + SIMPLE[t])
    return struct.unpack("<" + SIMPLE[t], f.read(sz))[0]


def main():
    path = sys.argv[1]
    with open(path, "rb") as f:
        magic = f.read(4)
        (ver,) = struct.unpack("<I", f.read(4))
        (nt, nv) = struct.unpack("<QQ", f.read(16))
        print(f"file: {path}\nmagic: {magic!r} version: {ver} tensors: {nt} kv: {nv}")
        print("== metadata ==")
        for _ in range(nv):
            k = read_str(f)
            (t,) = struct.unpack("<I", f.read(4))
            v = read_value(f, t)
            s = str(v)
            print(f"  {k} = {s[:200]}{'...' if len(s) > 200 else ''}")
        type_hist = Counter()
        pats = defaultdict(list)
        show_off = len(sys.argv) > 2 and sys.argv[2] == "offsets"
        info_end = f.tell()
        for i in range(nt):
            name = read_str(f)
            (nd,) = struct.unpack("<I", f.read(4))
            dims = list(struct.unpack("<" + "Q" * nd, f.read(8 * nd))) if nd else []
            (tt,) = struct.unpack("<I", f.read(4))
            (off,) = struct.unpack("<Q", f.read(8))
            if show_off:
                print(f"T {i} off={off} type={TYPES.get(tt, '?')} dims={dims} name={name}")
            type_hist[tt] += 1
            pats[re.sub(r"\.\d+\.", ".N.", name)].append((tuple(dims), tt))
        if show_off:
            f.seek(0, 2)
            print(f"INFO_END={info_end} FILE_SIZE={f.tell()}")
            return
        print("\n== tensor type histogram ==")
        for t, c in sorted(type_hist.items()):
            print(f"  type {t} ({TYPES.get(t, '?')}): {c}")
        print(f"\n== {len(pats)} distinct name patterns (top 80 by count) ==")
        for pat, items in sorted(pats.items(), key=lambda x: -len(x[1]))[:80]:
            dimsc = Counter(d for d, _ in items)
            rep = ", ".join(f"{list(d)}x{c}" for d, c in dimsc.most_common(3))
            print(f"  {pat}  x{len(items)}  [{TYPES.get(items[0][1], '?')}]  dims: {rep}")


if __name__ == "__main__":
    main()
