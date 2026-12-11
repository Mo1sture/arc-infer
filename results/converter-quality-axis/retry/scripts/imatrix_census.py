#!/usr/bin/env python3
"""imatrix_census.py — exact coverage census for GGUF-format imatrix files.

Reads the per-tensor `.counts` tensors (F32, persisted by save_imatrix,
imatrix.cpp:966-985 of pin b12992-1-g0570c9701) + imatrix KVs, and reports:
  - KV: general.type, imatrix.chunk_count, imatrix.chunk_size, imatrix.datasets
  - dense token counts (nmat==1 tensors): C = max dense count = tokens accumulated
  - blk.40 census: presence + routed-expert counts for ffn_{gate,up,down}_exps
    (the NextN structural-exclusion question, D9)
  - expert-tensor partial-data summary (per-block routed/total)
  - seam model check: p0 = C - 9*2048 vs the [1024,1280) round-to-nearest band

Usage: imatrix_census.py FILE.gguf [--json OUT.json] [--quiet]
Stdlib only. Dry-run-verified against t2/imatrix_t2.gguf (the checkpoint).
"""
import json
import struct
import sys

SIMPLE = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
          10: "Q", 11: "q", 12: "d"}
ALIGN = 32  # GGUF_DEFAULT_ALIGNMENT


def read_str(f):
    (n,) = struct.unpack("<Q", f.read(8))
    if n > 4096:  # desync guard (gguf_validate.py precedent: plausible string lengths)
        raise ValueError(f"implausible string length {n} at file pos {f.tell() - 8}")
    return f.read(n).decode("utf-8", "replace")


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


def align(pos, a=ALIGN):
    r = pos % a
    return pos if r == 0 else pos + (a - r)


def main():
    path = sys.argv[1]
    out_json = None
    quiet = "--quiet" in sys.argv
    if "--json" in sys.argv:
        out_json = sys.argv[sys.argv.index("--json") + 1]

    kv = {}
    tensors = {}  # name -> (dims, dtype, offset)
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            print(f"FATAL: not GGUF (magic={magic!r})", file=sys.stderr)
            sys.exit(2)
        (ver,) = struct.unpack("<I", f.read(4))
        (nt, nv) = struct.unpack("<QQ", f.read(16))
        for _ in range(nv):
            k = read_str(f)
            (t,) = struct.unpack("<I", f.read(4))
            kv[k] = read_value(f, t)
        infos = []
        for _ in range(nt):
            name = read_str(f)
            (nd,) = struct.unpack("<I", f.read(4))
            if nd > 8:
                raise ValueError(f"tensor {name}: implausible ndim {nd}")
            # THIS TREE'S GGUF VARIANT stores dims as u64 (verified against the two
            # proven parsers: gguf_model_info.py + t2/tools/gguf_validate.py, both
            # "Q"*nd — first census dry-run desynced on u32, MemoryError; fixed 12:3xZ)
            dims = list(struct.unpack("<" + "Q" * nd, f.read(8 * nd))) if nd else []
            (dt,) = struct.unpack("<I", f.read(4))
            (off,) = struct.unpack("<Q", f.read(8))
            infos.append((name, dims, dt, off))
        info_end = f.tell()
        data_start = align(info_end)

        def read_counts(name, dims, off):
            n = 1
            for d in dims:
                n *= d
            f.seek(data_start + off)
            return list(struct.unpack("<" + "f" * n, f.read(4 * n)))

        results = {"file": path, "version": ver, "n_tensors": nt, "kv": {}}
        for k in ("general.type", "imatrix.chunk_count", "imatrix.chunk_size"):
            if k in kv:
                results["kv"][k] = kv[k]
        if "imatrix.datasets" in kv:
            results["kv"]["imatrix.datasets"] = kv["imatrix.datasets"]

        dense = {}       # name -> token count (nmat==1)
        expert = {}      # name -> counts list (nmat>1)
        blk40 = {}
        for name, dims, dt, off in infos:
            if not name.endswith(".counts"):
                continue
            if dt != 0:
                print(f"WARN: {name}.counts dtype {dt} != F32", file=sys.stderr)
                continue
            counts = read_counts(name, dims, off)
            base = name[: -len(".counts")]
            if len(counts) == 1:
                dense[base] = int(counts[0])
            else:
                expert[base] = [int(c) for c in counts]
                if base.startswith("blk.40."):
                    blk40[base] = expert[base]

        c_max = max(dense.values()) if dense else 0
        c_src = max(dense, key=dense.get) if dense else None
        results["census"] = {
            "n_dense_tensors": len(dense),
            "n_expert_tensors": len(expert),
            "C_max_dense_count": c_max,          # = tokens accumulated (D1 C0/C1/C_final)
            "C_source_tensor": c_src,
            "dense_count_spread": [min(dense.values()), max(dense.values())] if dense else None,
            "expert_max_single": max((max(v) for v in expert.values()), default=0),
        }
        # seam model check (checkpoint expectation: 9 full windows + p0 in [1024,1280))
        p0 = c_max - 9 * 2048
        results["census"]["seam_p0_if_9full"] = p0
        results["census"]["seam_band_ok"] = bool(1024 <= p0 < 1280)
        # blk.40 census (D9)
        b40 = {}
        for base, counts in sorted(blk40.items()):
            b40[base] = {"n_mats": len(counts), "n_routed": sum(1 for c in counts if c > 0),
                         "max": max(counts) if counts else 0}
        any_blk40 = [n for n, d, t, o in infos if n.startswith("blk.40.")]
        results["census"]["blk40"] = {
            "any_blk40_tensor_present": bool(any_blk40),
            "n_blk40_tensors": len(any_blk40),
            "counts_tensors": b40,
            "any_routed": any(v["n_routed"] > 0 for v in b40.values()),
        }
        # partial-data summary for expert tensors (sample: lowest coverage blocks)
        part = []
        for base, counts in sorted(expert.items()):
            nz = sum(1 for c in counts if c > 0)
            part.append((base, nz, len(counts), 100.0 * nz / len(counts)))
        part.sort(key=lambda x: x[3])
        results["census"]["expert_partial_lowest10"] = [
            {"tensor": b, "routed": n, "total": t, "pct": round(p, 2)} for b, n, t, p in part[:10]]
        results["census"]["expert_partial_full"] = sum(1 for x in part if x[3] == 100.0)

    if out_json:
        with open(out_json, "w") as f:
            json.dump(results, f, indent=1)
    if not quiet:
        c = results["census"]
        print(f"== census {path} ==")
        print(f"kv: {results['kv']}")
        print(f"C_max_dense_count = {c['C_max_dense_count']} (src {c['C_source_tensor']}; "
              f"dense spread {c['dense_count_spread']}; expert max single {c['expert_max_single']})")
        print(f"seam: p0_if_9full = {c['seam_p0_if_9full']} band_ok={c['seam_band_ok']}")
        print(f"blk40: present={c['blk40']['any_blk40_tensor_present']} "
              f"n_tensors={c['blk40']['n_blk40_tensors']} any_routed={c['blk40']['any_routed']}")
        for b, v in c["blk40"]["counts_tensors"].items():
            print(f"  {b}: {v}")
        print(f"expert tensors: {c['n_expert_tensors']} full={c['expert_partial_full']} "
              f"lowest: {c['expert_partial_lowest10'][:3]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
