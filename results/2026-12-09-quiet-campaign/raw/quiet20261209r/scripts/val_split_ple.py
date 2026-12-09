#!/usr/bin/env python3
"""val_split_ple.py — split a single-file Qwen4 GGUF (in-file PLE table) into
UD-style parts so the loader's PLE-only part-2 path can engage:

  part-1 = all tensors except per_layer_token_embd.weight (offsets remapped)
  part-2 = the PLE tensor alone (off=0)

GGUF facts verified on Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3.gguf (2026-12-08):
  - offsets are data-section-relative (T0.off == 0), tensor-info entries are
    in file order == offset order (monotonic)
  - PLE = tensor #4, off=421,666,816, span 11,520,258,048 B (80,001,792 IQ4_NL
    144B blocks), 32-aligned start and size
  - data section starts at align32(end of tensor-info array)

Usage: python3 val_split_ple.py [src.gguf] [outdir]
Writes <base>-00001-of-00002.gguf and <base>-00002-of-00002.gguf into outdir.
"""
import os
import struct
import sys

PLE_NAME = "per_layer_token_embd.weight"
ALIGN = 32
BUF = 8 * 1024 * 1024

SIMPLE = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
          10: "Q", 11: "q", 12: "d"}


def read_str(f):
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n)


def skip_value(f, t):
    if t == 8:
        read_str(f)
    elif t == 9:
        (et,) = struct.unpack("<I", f.read(4))
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            skip_value(f, et)
    else:
        f.read(struct.calcsize("<" + SIMPLE[t]))


def align32(x):
    return (x + 31) & ~31


def kv_u16(key: str, val: int) -> bytes:
    kb = key.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<IH", 2, val)


def kv_i32(key: str, val: int) -> bytes:
    kb = key.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<Ii", 5, val)


# split.* KV types verified against UD-IQ2_XXS parts (2026-12-08):
#   split.no = UINT16 (type 2), split.count = UINT16 (type 2),
#   split.tensors.count = INT32 (type 5) = TOTAL tensors across all parts.
# Loader (llama-model-loader.cpp ~600-710) requires split.count>1 in the
# passed file to expand sibling splits, split.no type-checked as UINT16.


def copy_range(src, dst, start, end):
    src.seek(start)
    remaining = end - start
    while remaining > 0:
        chunk = src.read(min(BUF, remaining))
        if not chunk:
            raise IOError(f"short read at {src.tell()} (want {end})")
        dst.write(chunk)
        remaining -= len(chunk)


def main():
    src_path = os.path.expanduser(
        sys.argv[1] if len(sys.argv) > 1
        else "~/models/Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3.gguf")
    outdir = os.path.expanduser(sys.argv[2] if len(sys.argv) > 2
                                else "~/models/val-split")
    os.makedirs(outdir, exist_ok=True)
    base = os.path.basename(src_path)
    if base.endswith(".gguf"):
        base = base[:-5]
    p1_path = os.path.join(outdir, f"{base}-00001-of-00002.gguf")
    p2_path = os.path.join(outdir, f"{base}-00002-of-00002.gguf")

    with open(src_path, "rb") as f:
        prologue = f.read(24)
        magic, ver, nt, nv = struct.unpack("<4sIQQ", prologue)
        assert magic == b"GGUF" and ver >= 2, f"bad GGUF {magic!r} v{ver}"

        # --- KV metadata: skip but capture raw bytes ---
        kv_start = f.tell()
        for _ in range(nv):
            read_str(f)
            (t,) = struct.unpack("<I", f.read(4))
            skip_value(f, t)
        kv_end = f.tell()
        f.seek(kv_start)
        kv_raw = f.read(kv_end - kv_start)

        # --- tensor-info entries: parse + cache raw bytes ---
        entries = []  # dicts: raw bytes, name, off
        for _ in range(nt):
            es = f.tell()
            name_b = read_str(f)
            (nd,) = struct.unpack("<I", f.read(4))
            f.read(8 * nd)
            f.read(4)  # type
            (off,) = struct.unpack("<Q", f.read(8))
            entry_size = f.tell() - es
            f.seek(es)
            raw = f.read(entry_size)
            entries.append({"raw": raw, "name": name_b, "off": off})
        info_end = f.tell()
        data_start = align32(info_end)
        file_size = os.fstat(f.fileno()).st_size

        offs = [e["off"] for e in entries]
        assert offs == sorted(offs), "tensor offsets not monotonic"
        ple_idx = [i for i, e in enumerate(entries) if e["name"] == PLE_NAME.encode()]
        assert len(ple_idx) == 1, f"expected 1 PLE tensor, got {len(ple_idx)}"
        pi = ple_idx[0]
        assert pi + 1 < nt, "PLE must not be last (span derived from next off)"
        ple_off = entries[pi]["off"]
        ple_size = entries[pi + 1]["off"] - ple_off
        assert ple_off % ALIGN == 0 and ple_size % ALIGN == 0, "PLE misaligned"
        ple_raw = entries[pi]["raw"]

        print(f"src={src_path} tensors={nt} kv={nv} kv_bytes={len(kv_raw)}")
        print(f"info_end={info_end} data_start={data_start} file_size={file_size}")
        print(f"PLE idx={pi} off={ple_off} size={ple_size} "
              f"({ple_size / 2**30:.3f} GiB)")

        # --- part-1: everything except PLE, later offsets shifted ---
        p1_entries = []
        for i, e in enumerate(entries):
            if i == pi:
                continue
            raw = bytearray(e["raw"])
            if e["off"] > ple_off:
                raw[-8:] = struct.pack("<Q", e["off"] - ple_size)
            p1_entries.append(bytes(raw))
        split_kv1 = (kv_u16("split.no", 0) + kv_i32("split.tensors.count", nt)
                     + kv_u16("split.count", 2))
        p1_info_end = info_end - len(ple_raw) + len(split_kv1)
        p1_data_start = align32(p1_info_end)
        with open(p1_path, "wb") as d1:
            d1.write(prologue[:8] + struct.pack("<QQ", nt - 1, nv + 3)
                     + kv_raw + split_kv1)
            for raw in p1_entries:
                d1.write(raw)
            d1.write(b"\0" * (p1_data_start - p1_info_end))
            copy_range(f, d1, data_start, data_start + ple_off)
            copy_range(f, d1, data_start + entries[pi + 1]["off"], file_size)

        # --- part-2: PLE only ---
        # part-2 mirrors UD's PLE-only part: minimal KV (3 split keys only)
        split_kv2 = (kv_u16("split.no", 1) + kv_u16("split.count", 2)
                     + kv_i32("split.tensors.count", nt))
        p2_info_end = 24 + len(split_kv2) + len(ple_raw)
        p2_data_start = align32(p2_info_end)
        ple_raw0 = bytearray(ple_raw)
        ple_raw0[-8:] = struct.pack("<Q", 0)
        with open(p2_path, "wb") as d2:
            d2.write(prologue[:8] + struct.pack("<QQ", 1, 3) + split_kv2)
            d2.write(bytes(ple_raw0))
            d2.write(b"\0" * (p2_data_start - p2_info_end))
            copy_range(f, d2, data_start + ple_off,
                       data_start + ple_off + ple_size)

        p1_size = os.path.getsize(p1_path)
        p2_size = os.path.getsize(p2_path)
        print(f"wrote {p1_path} ({p1_size} B, {p1_size / 2**30:.3f} GiB)")
        print(f"wrote {p2_path} ({p2_size} B, {p2_size / 2**30:.3f} GiB)")
        print("SPLIT_DONE")


if __name__ == "__main__":
    main()
