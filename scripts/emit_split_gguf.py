#!/usr/bin/env python3
"""emit_split_gguf.py — Phase 2 converter stage S3: UD-style split emitter
(docs/CONVERTER.md §3 S3). Generalizes the byte layout PROVEN by
scripts/val_split_ple.py (part-2 byte-identical in size to UD's; Phase 1) to
the converter pipeline's two-file form:

  mode pair   : --body BODY.gguf --ple PLE.gguf   (the S1/S2 pipeline output:
                --no-ple body + --ple-only PLE, each quantized separately)
  mode single : --src FILE.gguf                   (PLE in-file, e.g. VAL-APEX;
                the original val_split_ple.py behavior)

Emits <prefix>-00001-of-00002.gguf (body) + <prefix>-00002-of-00002.gguf
(PLE-only, exactly one per_layer_token_embd.weight) with the exact loader
contract (llama-model-loader.cpp @ 0570c9701, encoded as C1-C12 in
scripts/gguf_validate.py):
  - split.no UINT16(2) = filename position-1, split.count UINT16(2) = 2,
    split.tensors.count INT32(5) = TOTAL tensors across both parts
  - GGUF v3 layout: offsets data-section-relative (T0.off == 0), tensor-info
    in file order == offset order (monotonic), data section at align32(end of
    tensor-info), tensors 32-aligned and contained
  - part-2 KV = the 3 split keys only (mirrors UD's PLE-only part)

Offset note: adding the 3 split KV keys to part-1 shifts tensor-info and the
data section, but tensor offsets are DATA-SECTION-RELATIVE — the stored offset
values pass through unchanged (val_split_ple.py's proven part-1 mechanics).

--verify runs scripts/gguf_validate.py on the emitted set (exit 0 required).
"""
import argparse
import hashlib
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gguf_validate as gv  # noqa: E402  (parse + type table)

PLE_NAME = gv.PLE_NAME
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


def kv_u16(key, val):
    kb = key.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<IH", 2, val)


def kv_i32(key, val):
    kb = key.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<Ii", 5, val)


def copy_range(src, dst, start, end):
    src.seek(start)
    remaining = end - start
    while remaining > 0:
        chunk = src.read(min(BUF, remaining))
        if not chunk:
            raise IOError(f"short read at {src.tell()} (want {end})")
        dst.write(chunk)
        remaining -= len(chunk)


def read_header(f):
    """Parse prologue+KV+tensor-info; return (prologue8, nt, nv, kv_raw,
    entries[{raw,name,off,dims,type}], info_end, data_start, file_size)."""
    prologue = f.read(24)
    magic, ver, nt, nv = struct.unpack("<4sIQQ", prologue)
    if magic != b"GGUF" or ver < 2:
        raise ValueError(f"bad GGUF {magic!r} v{ver}")
    kv_start = f.tell()
    for _ in range(nv):
        read_str(f)
        (t,) = struct.unpack("<I", f.read(4))
        skip_value(f, t)
    kv_end = f.tell()
    f.seek(kv_start)
    kv_raw = f.read(kv_end - kv_start)
    entries = []
    for _ in range(nt):
        es = f.tell()
        name_b = read_str(f)
        (nd,) = struct.unpack("<I", f.read(4))
        dims = list(struct.unpack("<" + "Q" * nd, f.read(8 * nd))) if nd else []
        (tt,) = struct.unpack("<I", f.read(4))
        (off,) = struct.unpack("<Q", f.read(8))
        entry_size = f.tell() - es
        f.seek(es)
        raw = f.read(entry_size)
        entries.append({"raw": raw, "name": name_b.decode(), "off": off, "dims": dims,
                        "type": tt})
    info_end = f.tell()
    file_size = os.fstat(f.fileno()).st_size
    return prologue[:8], ver, nt, nv, kv_raw, entries, info_end, align32(info_end), file_size


def split_kv(no, count, total):
    return kv_u16("split.no", no) + kv_u16("split.count", count) + \
        kv_i32("split.tensors.count", total)


def emit_pair_from_files(body_path, ple_path, prefix, outdir, type_table):
    """Converter-pipeline form: separate body (--no-ple) + PLE (--ple-only) files."""
    os.makedirs(outdir, exist_ok=True)
    p1 = os.path.join(outdir, f"{prefix}-00001-of-00002.gguf")
    p2 = os.path.join(outdir, f"{prefix}-00002-of-00002.gguf")

    with open(body_path, "rb") as fb:
        prologue8, ver, nt, nv, kv_raw, entries, info_end, data_start, size = read_header(fb)
        offs = [e["off"] for e in entries]
        assert offs == sorted(offs), "body offsets not monotonic"
        ple_in_body = [e for e in entries if e["name"] == PLE_NAME]
        assert not ple_in_body, "body file must not carry the PLE tensor (--no-ple form)"
        total = nt  # body tensors + 1 PLE tensor computed below
        split_kv1 = split_kv(0, 2, total + 1)
        p1_info_end = info_end + len(split_kv1)
        p1_data_start = align32(p1_info_end)
        with open(p1, "wb") as d1:
            d1.write(prologue8 + struct.pack("<QQ", nt, nv + 3))  # prologue8 = magic+version
            d1.write(kv_raw)
            d1.write(split_kv1)
            for e in entries:
                d1.write(e["raw"])  # offsets unchanged (data-section-relative)
            d1.write(b"\0" * (p1_data_start - p1_info_end))
            copy_range(fb, d1, data_start, size)

    with open(ple_path, "rb") as fp:
        prologue8p, verp, ntp, nvp, kv_rawp, entries_p, info_endp, data_startp, sizep = read_header(fp)
        assert ntp == 1 and entries_p[0]["name"] == PLE_NAME, \
            f"PLE file must hold exactly one {PLE_NAME}, got {ntp} tensors"
        e = entries_p[0]
        te = type_table.get(e["type"]) if type_table else None
        if te and te.get("blck_size", 0) > 0:
            ne = 1
            for d in e["dims"]:
                ne *= d
            data_size = gv.row_size(te, ne)
        else:
            data_size = sizep - data_startp - e["off"]
        assert e["off"] == 0, "PLE tensor must be at data-section offset 0 in its source"
        split_kv2 = split_kv(1, 2, total + 1)
        ple_raw0 = bytearray(e["raw"])
        ple_raw0[-8:] = struct.pack("<Q", 0)  # offset field = data-relative 0
        p2_info_end = 24 + len(split_kv2) + len(ple_raw0)
        p2_data_start = align32(p2_info_end)
        with open(p2, "wb") as d2:
            d2.write(prologue8p + struct.pack("<QQ", 1, 3))
            d2.write(split_kv2)
            d2.write(bytes(ple_raw0))
            d2.write(b"\0" * (p2_data_start - p2_info_end))
            copy_range(fp, d2, data_startp + e["off"], data_startp + e["off"] + data_size)

    return p1, p2, {"body_tensors": nt, "ple_tensors": 1, "total": total + 1,
                    "body_bytes": os.path.getsize(p1), "ple_bytes": os.path.getsize(p2)}


def emit_single_split(src_path, prefix, outdir, type_table):
    """val_split_ple.py form: one file, PLE in-file -> body part + PLE part."""
    os.makedirs(outdir, exist_ok=True)
    base = os.path.basename(src_path)
    p1 = os.path.join(outdir, f"{prefix}-00001-of-00002.gguf")
    p2 = os.path.join(outdir, f"{prefix}-00002-of-00002.gguf")
    with open(src_path, "rb") as f:
        prologue8, ver, nt, nv, kv_raw, entries, info_end, data_start, size = read_header(f)
        offs = [e["off"] for e in entries]
        assert offs == sorted(offs), "source offsets not monotonic"
        ple_idx = [i for i, e in enumerate(entries) if e["name"] == PLE_NAME]
        assert len(ple_idx) == 1, f"expected 1 PLE tensor, got {len(ple_idx)}"
        pi = ple_idx[0]
        ple_off = entries[pi]["off"]
        ple_size = (entries[pi + 1]["off"] - ple_off) if pi + 1 < nt else \
            (size - data_start - ple_off)
        ple_raw = entries[pi]["raw"]
        # part-1: everything except PLE, later offsets shifted
        p1_entries = []
        for i, e in enumerate(entries):
            if i == pi:
                continue
            raw = bytearray(e["raw"])
            if e["off"] > ple_off:
                raw[-8:] = struct.pack("<Q", e["off"] - ple_size)
            p1_entries.append(bytes(raw))
        split_kv1 = split_kv(0, 2, nt)
        p1_info_end = info_end - len(ple_raw) + len(split_kv1)
        p1_data_start = align32(p1_info_end)
        with open(p1, "wb") as d1:
            d1.write(prologue8 + struct.pack("<QQ", nt - 1, nv + 3))
            d1.write(kv_raw)
            d1.write(split_kv1)
            for raw in p1_entries:
                d1.write(raw)
            d1.write(b"\0" * (p1_data_start - p1_info_end))
            copy_range(f, d1, data_start, data_start + ple_off)
            copy_range(f, d1, data_start + entries[pi + 1]["off"] if pi + 1 < nt
                       else data_start + ple_off + ple_size, size)
        # part-2: PLE only, minimal KV (mirrors UD part-2)
        split_kv2 = split_kv(1, 2, nt)
        p2_info_end = 24 + len(split_kv2) + len(ple_raw)
        p2_data_start = align32(p2_info_end)
        ple_raw0 = bytearray(ple_raw)
        ple_raw0[-8:] = struct.pack("<Q", 0)
        with open(p2, "wb") as d2:
            d2.write(prologue8 + struct.pack("<QQ", 1, 3))
            d2.write(split_kv2)
            d2.write(bytes(ple_raw0))
            d2.write(b"\0" * (p2_data_start - p2_info_end))
            copy_range(f, d2, data_start + ple_off, data_start + ple_off + ple_size)
    return p1, p2, {"body_tensors": nt - 1, "ple_tensors": 1, "total": nt,
                    "body_bytes": os.path.getsize(p1), "ple_bytes": os.path.getsize(p2)}


def verify(outdir, verbose=True):
    import subprocess
    r = subprocess.run([sys.executable, os.path.join(HERE, "gguf_validate.py"),
                        outdir, "--quiet"], capture_output=True, text=True)
    if verbose:
        print(r.stdout.strip())
    return r.returncode


def main(argv=None):
    ap = argparse.ArgumentParser(description="S3 UD-style split emitter")
    ap.add_argument("--body", help="body GGUF (--no-ple form)")
    ap.add_argument("--ple", help="PLE-only GGUF (--ple-only form)")
    ap.add_argument("--src", help="single-file GGUF with in-file PLE (val_split_ple form)")
    ap.add_argument("--prefix", required=True, help="output filename prefix")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--verify", action="store_true",
                    help="run gguf_validate.py on the emitted set (exit 0 required)")
    args = ap.parse_args(argv)

    type_table, _ = gv.load_type_table(os.path.join(HERE, "data", "ggml_type_sizes.json"))
    if args.body and args.ple:
        p1, p2, stats = emit_pair_from_files(args.body, args.ple, args.prefix,
                                             args.outdir, type_table)
    elif args.src:
        p1, p2, stats = emit_single_split(args.src, args.prefix, args.outdir, type_table)
    else:
        ap.error("provide --body+--ple or --src")
    print(f"part-1: {p1} ({stats['body_bytes']:,} B, {stats['body_tensors']} tensors)")
    print(f"part-2: {p2} ({stats['ple_bytes']:,} B, {stats['ple_tensors']} tensors)")
    print(f"split.tensors.count = {stats['total']} (body {stats['body_tensors']} + ple {stats['ple_tensors']})")
    if args.verify:
        rc = verify(args.outdir)
        print(f"gguf_validate: exit {rc}")
        if rc != 0:
            return rc
    print("S3_EMIT_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
