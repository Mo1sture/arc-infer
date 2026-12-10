#!/usr/bin/env python3
"""mtp_dv_impl_g6_compare.py — G6 gate: stock grouped path (MTP_DV=0) vs
fused kernel (MTP_DV=1) output comparison. Both runs dump raw output floats
(--dump mode of test_mtp_dv_fused); this script pairs files by name and
gates NMSE <= 5e-4 (the test-backend-ops MUL_MAT_ID class — the two paths
associate fp32 accumulation differently, so NMSE not bitwise is the gate).

Usage: g6_compare.py <off-prefix> <on-prefix>
File naming (dump_bin): <prefix>_<tag>_<shape>_B<B>_inst<NN>.bin — BOTH arms
dump with the SAME base prefix (e.g. "d") into separate off/ and on/ dirs;
the compare pairs by basename across the dirs (the arm is the DIRECTORY, not
the filename prefix). The tag is the constant "fused" in the harness; the
off arm runs with GGML_SYCL_MTP_DV=0 (stock grouped path), the on arm with
=1 (the fused kernel) — both see identical inputs, so the gate is a valid
kernel-vs-kernel equivalence check.
Exit 0 = all pairs within tolerance; 1 = any violation or missing pairs.
"""
import glob
import os
import struct
import sys


def read_f32(path):
    with open(path, "rb") as f:
        data = f.read()
    return list(struct.unpack(f"<{len(data) // 4}f", data))


def nmse(a, b):
    se = sa = 0.0
    for x, y in zip(a, b):
        d = x - y
        se += d * d
        sa += x * x
    return se / sa if sa > 0 else se


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    off_dir, on_dir = sys.argv[1], sys.argv[2]
    off_files = sorted(glob.glob(os.path.join(off_dir, "*_fused_*_B*_inst*.bin")))
    if not off_files:
        print(f"FAIL: no off-arm dumps in {off_dir}")
        return 1
    worst = 0.0
    worst_name = ""
    n_ok = n_bad = 0
    for f in off_files:
        base = os.path.basename(f)
        g = os.path.join(on_dir, base)
        if not os.path.exists(g):
            print(f"FAIL: missing on-arm counterpart {base}")
            return 1
        a, b = read_f32(f), read_f32(g)
        if len(a) != len(b):
            print(f"FAIL: size mismatch {base}: {len(a)} vs {len(b)}")
            return 1
        nm = nmse(a, b)
        if nm > worst:
            worst, worst_name = nm, base
        if nm > 5e-4:
            n_bad += 1
            print(f"FAIL G6 {base}: NMSE={nm:.3e} > 5e-4")
        else:
            n_ok += 1
    print(f"G6 RESULT: {n_ok} ok, {n_bad} bad, worst NMSE={worst:.3e} ({worst_name}) tol=5e-4")
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())