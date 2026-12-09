#!/usr/bin/env python3
"""recast_ple_conv1d.py — flip blk.1.ple_conv1d.weight BF16->F16 IN PLACE in a
split part-1 GGUF (confirmation experiment for the ple_conv1d bf16 pathology).

Why safe: GGUF tensor-info stores type as u32; BF16(30) and F16(1) are both
2 bytes/element, so tensor sizes, offsets, alignment, and the data section are
untouched. Only the 4 type bytes in the header change. Reversible: the script
prints the exact file offset + old value for restore.

Usage: python3 recast_ple_conv1d.py <part1.gguf> [restore]
"""
import struct
import sys

NAME = b"blk.1.ple_conv1d.weight"
BF16, F16 = 30, 1  # enum verified against pinned ggml.h (b12992)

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


def main():
    path = sys.argv[1]
    restore = len(sys.argv) > 2 and sys.argv[2] == "restore"
    with open(path, "r+b") as f:  # read-write on BOTH paths (write path needs it)
        magic = f.read(4)
        assert magic == b"GGUF", f"bad magic {magic!r}"
        ver = struct.unpack("<I", f.read(4))[0]
        nt, nv = struct.unpack("<QQ", f.read(16))
        for _ in range(nv):
            read_str(f)
            (t,) = struct.unpack("<I", f.read(4))
            skip_value(f, t)
        found = None
        for i in range(nt):
            es = f.tell()
            name = read_str(f)
            (nd,) = struct.unpack("<I", f.read(4))
            dims_pos = f.tell()
            f.read(8 * nd)
            type_pos = f.tell()
            (tt,) = struct.unpack("<I", f.read(4))
            f.read(8)  # offset field
            if name == NAME:
                found = (i, type_pos, tt, nd, dims_pos)
                break
        if found is None:
            print(f"ERROR: {NAME.decode()} not found in {nt} tensors")
            sys.exit(1)
        idx, type_pos, tt, nd, _ = found
        if restore:
            assert tt == F16, f"expected F16 for restore, got {tt}"
            f.seek(type_pos)
            f.write(struct.pack("<I", BF16))
            print(f"RESTORED {NAME.decode()}: type F16->BF16 at file offset {type_pos}")
        else:
            assert tt == BF16, f"expected BF16({BF16}), got {tt} — nothing to do?"
            f.seek(type_pos)
            f.write(struct.pack("<I", F16))
            print(f"RECAST {NAME.decode()} (tensor #{idx}/{nt}): type BF16->F16 "
                  f"at file offset {type_pos} (restore: rerun with 'restore')")


if __name__ == "__main__":
    main()
