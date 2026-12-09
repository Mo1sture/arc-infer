#!/usr/bin/env python3
"""F-EP1 production patch: vec_dot_iq2_xxs_q8_1 byte-pointer grid loads ->
uint64 grid-entry load + register byte extract (the lab v3 restructure,
bitwise-exact). Surgical single-function edit with count assertions — fails
loudly (no partial write) if the tree moved under the pointer.

Usage: python3 fep1_apply_patch.py [path-to-vecdotq.hpp]
"""
import sys

p = sys.argv[1] if len(sys.argv) > 1 else \
    "~/llama.cpp_mainline/ggml/src/ggml-sycl/vecdotq.hpp"
src = open(p, encoding="utf-8").read()

old1 = "        const uint8_t * grid = (const uint8_t *)(iq2xxs_grid + aux8[l]);\n"
new1 = (
    "        // F-EP1 (kernel-expert-path section 4 / lab v3 restructure): load the\n"
    "        // 8-byte grid entry ONCE and extract the 8 weight values in registers --\n"
    "        // replaces the 8 per-weight byte loads from the grid table (the\n"
    "        // compute-chain tax measured at 2.1-2.7x on the expert gather shapes;\n"
    "        // raw probes stream the same load pattern at 97-100% roofline with the\n"
    "        // math removed -- results/kernel-expert-path). Value-identical on\n"
    "        // little-endian => bitwise-exact output (int accumulation order\n"
    "        // preserved; the group-scale chain below is untouched -- production's\n"
    "        // int dot already applies the scale once per group, the structure the\n"
    "        // lab's re-associated v3b variant approximates on the fp path, so no\n"
    "        // v3b analogue exists here). In-tree precedent: the IQ2_XS dot below\n"
    "        // already uses the uint64-entry-load pattern.\n"
    "        const uint64_t entry = iq2xxs_grid[aux8[l]];\n"
)

old2 = "            sumi += q8[j] * grid[j] * (signs & kmask_iq2xs[j] ? -1 : 1);\n"
new2 = (
    "            const uint8_t gridj = (uint8_t)((entry >> (8 * j)) & 0xff);\n"
    "            sumi += q8[j] * gridj * (signs & kmask_iq2xs[j] ? -1 : 1);\n"
)

n1, n2 = src.count(old1), src.count(old2)
assert n1 == 1, f"old1 count={n1} (expected 1) — tree moved or pointer stale"
assert n2 == 1, f"old2 count={n2} (expected 1) — tree moved or pointer stale"
src = src.replace(old1, new1).replace(old2, new2)
open(p, "w", encoding="utf-8").write(src)
print(f"patched {p} (old1@{n1}, old2@{n2})")
