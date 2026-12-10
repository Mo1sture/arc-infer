#!/usr/bin/env python3
"""fep2_apply_patch.py — F-EP2-A production patch (design results/fe-p2-design/
README.md §4.1/§4.3/§4.4; S0 verdict: ship v1b = packed vec<int16> MAC +
in-kernel sign spread, +42-49% over the V0-replica all 3 shapes both passes).

Surgical anchored edits with count assertions — fails loudly (no partial write
across files) if the tree moved under any anchor (fep1_apply_patch.py pattern).

Edits (one logical change = the series engine-patches-fep2/0001-*.patch):
  E1 common.hpp  : ggml_sycl_fep2_enabled() knob helper (GGML_SYCL_MTP_DV pattern)
  E2 vecdotq.hpp : fep2_spread4 + fep2_dot4_packed helpers + the two *_fep2 dots
                   (legacy dots UNTOUCHED = the knob-0 path)
  E3 mmvq.cpp    : _moe fep2 adapters + launch-site knob branches (IQ2_XXS/XS)
  E4 mtp-dv.cpp  : vecdotq.hpp include + the B>1 verify sync (shared helpers;
                   value-preserving, so B>1 never diverges under either knob state)

Usage: python3 fep2_apply_patch.py [path-to-tree-root]
"""
import sys, os

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/llama.cpp_mainline")
SY = os.path.join(ROOT, "ggml", "src", "ggml-sycl")

def rd(p):
    with open(p, encoding="utf-8") as f: return f.read()

def sub1(src, old, new, tag):
    c = src.count(old)
    assert c == 1, f"{tag}: anchor count={c} (expected 1) — tree moved or anchor stale"
    return src.replace(old, new)

def replace_between(src, start, end, new, tag):
    """Replace [start..end] inclusive; both anchors must be unique."""
    assert src.count(start) == 1, f"{tag}: start anchor count={src.count(start)}"
    assert src.count(end) == 1, f"{tag}: end anchor count={src.count(end)}"
    i = src.index(start)
    j = src.index(end) + len(end)
    assert j > i, f"{tag}: end before start"
    return src[:i] + new + src[j:]

out = {}

# ---------------------------------------------------------------- E1 common.hpp
p = os.path.join(SY, "common.hpp")
s = rd(p)
old = "int ggml_sycl_get_env(const char *env_name, int default_val);\n"
new = old + """
// F-EP2 (results/fe-p2-design/): int8 codebook dot selector (the
// GGML_SYCL_MTP_DV / GGML_ROUTER_FUSED env-knob pattern). Default ON;
// GGML_SYCL_FEP2=0 reverts the MMVQ MoE expert dots to the pre-FEP2 form
// (same-binary A/B + instant rollback). Dispatch-level: branches at the MMVQ
// MoE launch sites (the production decode expert path). The MTP-DV verify
// kernel syncs to the codebook helpers unconditionally (design §4.4) — the
// codebook form is bitwise-identical to the scalar forms it replaces (int
// accumulation exact + order-free, design §5.2), so B>1 verify never diverges
// from B=1 decode under either knob state.
static inline bool ggml_sycl_fep2_enabled() {
    static const int v = ggml_sycl_get_env("GGML_SYCL_FEP2", 1);
    return v != 0;
}
"""
out[p] = sub1(s, old, new, "E1 common.hpp knob helper")

# ---------------------------------------------------------------- E2 vecdotq.hpp
p = os.path.join(SY, "vecdotq.hpp")
s = rd(p)
anchor = "#define VDR_IQ2_XS_Q8_1_MMVQ 1\n"
fep2_block = """// ============================================================================
// F-EP2-A (results/fe-p2-design/README.md §4.1; S0 verdict 2026-12-10: ship
// v1b = packed vec<int16> MAC + in-kernel sign spread — +42-49% over the
// V0-replica on all 3 expert shapes, both passes, QUIET window; the lab R1
// ship gate. Evidence: results/fe-p2-design/evidence/s0-lab-ab-r2/).
//
// int8 codebook dot: grid-entry load (kept from F-EP1) + in-kernel sign
// spread + XOR two's-complement pack + packed int16 MAC + the production fp
// epilogue VERBATIM. BITWISE-EXACT vs the scalar-chain dots above (§5.2
// overflow proof: codebook {+-8,+-25,+-43} verified from the verbatim tables,
// |x8| <= 128, per-32-group |sumi| <= 176128, per-row <= 11.3M << 2^31 =>
// int accumulation is exact and order-free; the fp epilogue expression is
// byte-identical to the legacy dots). Lab gates: bitwise V0==V1 mini+prod
// both formats + exactness max_rel <= 2.9e-6 (same evidence tree).
// ============================================================================

// iq_sign_mask (above) generalized: bit k -> byte k = 0xFF.
static __dpct_inline__ uint32_t fep2_spread4(const uint32_t b) {
    const uint32_t bits = (b & 0x01u) | ((b & 0x02u) << 7) | ((b & 0x04u) << 14) | ((b & 0x08u) << 21);
    return bits * 0xffu;
}

// Packed 4-lane int dot. wl/wh hold 4 signed int8 weight lanes each (the XOR
// two's-complement pack output: (g ^ s) + (s & 0x01010101), s = 0xFF byte
// masks); q8 = 8 int8 activations (two halves). int8 lanes sign-extend to
// int16 (exact: |43*128| = 5504 < 32768); the vec<int16,4> multiply is the
// S0-measured fast path (the packed-MAC-exists case, confirmed empirically —
// the lab A/B IS the design's decision evidence, §4.2). Int addition is
// exact => any lane/accum order yields the identical int32 (§5.2).
static __dpct_inline__ int fep2_dot4_packed(const uint32_t wl, const uint32_t wh,
                                            const int8_t * q8) {
    const sycl::vec<int8_t, 4> w8  = sycl::vec<int32_t, 1>((int32_t)wl).as<sycl::vec<int8_t, 4>>();
    const sycl::vec<int8_t, 4> x8  = *reinterpret_cast<const sycl::vec<int8_t, 4> *>(q8);
    const sycl::vec<int8_t, 4> w8h = sycl::vec<int32_t, 1>((int32_t)wh).as<sycl::vec<int8_t, 4>>();
    const sycl::vec<int8_t, 4> x8h = *reinterpret_cast<const sycl::vec<int8_t, 4> *>(q8 + 4);
    const sycl::vec<int16_t, 4> pr  = w8.convert<int16_t>()  * x8.convert<int16_t>();
    const sycl::vec<int16_t, 4> prh = w8h.convert<int16_t>() * x8h.convert<int16_t>();
    return (int)pr[0] + (int)pr[1] + (int)pr[2] + (int)pr[3]
         + (int)prh[0] + (int)prh[1] + (int)prh[2] + (int)prh[3];
}

// F-EP2-A twin of vec_dot_iq2_xxs_q8_1 (above; the knob-0 path stays as-is).
// Same signature (the _moe adapter binds the same globals). kmask_iq2xs is
// unused here (the spread consumes the sign byte directly; kmask_iq2xs[j] ==
// 1<<j) — kept for call-site symmetry with the legacy dot.
static __dpct_inline__ float
vec_dot_iq2_xxs_q8_1_fep2(const void *__restrict__ vbq,
                          const block_q8_1 *__restrict__ bq8_1, const int &iqs,
                          const uint64_t *iq2xxs_grid, const uint8_t *ksigns_iq2xs,
                          const uint8_t *kmask_iq2xs) {
#if QK_K == 256
    const block_iq2_xxs * bq2 = (const block_iq2_xxs *) vbq;

    const int ib32 = iqs;
    const uint16_t * q2 = bq2->qs + 4*ib32;
    const uint8_t  * aux8 = (const uint8_t *)q2;
    const int8_t   * q8 = bq8_1[ib32].qs;
    uint32_t aux32 = q2[2] | (q2[3] << 16);
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint64_t entry = iq2xxs_grid[aux8[l]];
        const uint8_t  signs = ksigns_iq2xs[aux32 & 127];
        const uint32_t gl = (uint32_t)entry, gh = (uint32_t)(entry >> 32);
        const uint32_t s_lo = fep2_spread4(signs & 0xfu);
        const uint32_t s_hi = fep2_spread4(signs >> 4);
        const uint32_t wl = (gl ^ s_lo) + (s_lo & 0x01010101u);
        const uint32_t wh = (gh ^ s_hi) + (s_hi & 0x01010101u);
        sumi += fep2_dot4_packed(wl, wh, q8);
        q8 += 8;
        aux32 >>= 7;
    }
    // legacy epilogue VERBATIM (aux32 after 4 shifts == the legacy's final
    // scale nibble; the fp expression is byte-identical => bitwise-exact):
    const float d = (float)bq2->d * (0.5f + aux32) * bq8_1[ib32].ds[0] * 0.25f;
    return d * sumi;
#else
    assert(false);
    return 0.f;
#endif
}

// F-EP2-A twin of vec_dot_iq2_xs_q8_1 (below; the knob-0 path stays as-is).
// The legacy sign path (iq_sign_bits + 2x iq_sign_mask) is KEPT (the S0
// A/B: the table-swap variant v1e measured SLOWER than spread+packed —
// IMPL-LOG D7/run-2 negative); the packed MAC replaces the emulated dp4a.
static __dpct_inline__ float
vec_dot_iq2_xs_q8_1_fep2(const void *__restrict__ vbq,
                         const block_q8_1 *__restrict__ bq8_1, const int &iqs,
                         const uint64_t *iq2xs_grid) {
#if DPCT_COMPATIBILITY_TEMP >= MIN_CC_DP4A // lowest compute capability for integer intrinsics
#if QK_K == 256
    const block_iq2_xs * bq2 = (const block_iq2_xs *) vbq;

    const int ib32 = iqs;
    const uint16_t * q2 = bq2->qs + 4*ib32;
    const int8_t   * q8 = bq8_1[ib32].qs;
    const uint8_t ls1 = bq2->scales[ib32] & 0xf;
    const uint8_t ls2 = bq2->scales[ib32] >>  4;
    int sumi1 = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const uint64_t grid = iq2xs_grid[q2[l] & 511];
        const uint32_t sign_bits = iq_sign_bits(q2[l] >> 9);
        const uint32_t signs0 = iq_sign_mask(sign_bits);
        const uint32_t signs1 = iq_sign_mask(sign_bits >> 4);
        const uint32_t wl = ((uint32_t)grid ^ signs0) + (signs0 & 0x01010101u);
        const uint32_t wh = ((uint32_t)(grid >> 32) ^ signs1) + (signs1 & 0x01010101u);
        sumi1 += fep2_dot4_packed(wl, wh, q8);
        q8 += 8;
    }
    int sumi2 = 0;
#pragma unroll
    for (int l = 2; l < 4; ++l) {
        const uint64_t grid = iq2xs_grid[q2[l] & 511];
        const uint32_t sign_bits = iq_sign_bits(q2[l] >> 9);
        const uint32_t signs0 = iq_sign_mask(sign_bits);
        const uint32_t signs1 = iq_sign_mask(sign_bits >> 4);
        const uint32_t wl = ((uint32_t)grid ^ signs0) + (signs0 & 0x01010101u);
        const uint32_t wh = ((uint32_t)(grid >> 32) ^ signs1) + (signs1 & 0x01010101u);
        sumi2 += fep2_dot4_packed(wl, wh, q8);
        q8 += 8;
    }
    // legacy epilogue VERBATIM:
    const float d = (float)bq2->d * bq8_1[ib32].ds[0] * 0.25f;
    return d * ((0.5f + ls1) * sumi1 + (0.5f + ls2) * sumi2);
#else
    assert(false);
    return 0.f;
#endif
#else
    assert(false);
    return 0.f;
#endif
}

"""
out[p] = sub1(s, anchor, fep2_block + anchor, "E2 vecdotq.hpp fep2 block")

# ---------------------------------------------------------------- E3 mmvq.cpp
p = os.path.join(SY, "mmvq.cpp")
s = rd(p)
# E3a: fep2 _moe adapters after the xs adapter
old = """static __dpct_inline__ float vec_dot_iq2_xs_q8_1_moe(const void * __restrict__ vbq,
                                                     const block_q8_1 * __restrict__ bq8_1,
                                                     const int & iqs) {
    return vec_dot_iq2_xs_q8_1(vbq, bq8_1, iqs, iq2xs_grid);
}
"""
new = old + """
// F-EP2-A (design §4.3): the codebook-dot twins. The GGML_SYCL_FEP2 knob
// selects at LAUNCH time (the dispatch-level branch below); both variants are
// template arguments of mul_mat_vec_q_moe — same-binary A/B + instant rollback.
static __dpct_inline__ float vec_dot_iq2_xxs_q8_1_moe_fep2(const void * __restrict__ vbq,
                                                      const block_q8_1 * __restrict__ bq8_1,
                                                      const int & iqs) {
    return vec_dot_iq2_xxs_q8_1_fep2(vbq, bq8_1, iqs, iq2xxs_grid, ksigns_iq2xs, kmask_iq2xs);
}

static __dpct_inline__ float vec_dot_iq2_xs_q8_1_moe_fep2(const void * __restrict__ vbq,
                                                     const block_q8_1 * __restrict__ bq8_1,
                                                     const int & iqs) {
    return vec_dot_iq2_xs_q8_1_fep2(vbq, bq8_1, iqs, iq2xs_grid);
}
"""
s = sub1(s, old, new, "E3a mmvq fep2 adapters")

# E3b: IQ2_XXS launch-site knob branch
old = """        case GGML_TYPE_IQ2_XXS:
            launch_mul_mat_vec_q_moe<QK_K, QI2_XXS/2, block_iq2_xxs, VDR_IQ2_XXS_Q8_1_MMVQ, vec_dot_iq2_xxs_q8_1_moe>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
"""
new = """        case GGML_TYPE_IQ2_XXS:
            if (ggml_sycl_fep2_enabled()) {
                launch_mul_mat_vec_q_moe<QK_K, QI2_XXS/2, block_iq2_xxs, VDR_IQ2_XXS_Q8_1_MMVQ, vec_dot_iq2_xxs_q8_1_moe_fep2>(
                    vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                    expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            } else {
                launch_mul_mat_vec_q_moe<QK_K, QI2_XXS/2, block_iq2_xxs, VDR_IQ2_XXS_Q8_1_MMVQ, vec_dot_iq2_xxs_q8_1_moe>(
                    vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                    expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            }
            return true;
"""
s = sub1(s, old, new, "E3b mmvq IQ2_XXS knob branch")

# E3c: IQ2_XS launch-site knob branch
old = """        case GGML_TYPE_IQ2_XS:
            launch_mul_mat_vec_q_moe<QK_K, QI2_XS/2, block_iq2_xs, VDR_IQ2_XS_Q8_1_MMVQ, vec_dot_iq2_xs_q8_1_moe>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
"""
new = """        case GGML_TYPE_IQ2_XS:
            if (ggml_sycl_fep2_enabled()) {
                launch_mul_mat_vec_q_moe<QK_K, QI2_XS/2, block_iq2_xs, VDR_IQ2_XS_Q8_1_MMVQ, vec_dot_iq2_xs_q8_1_moe_fep2>(
                    vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                    expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            } else {
                launch_mul_mat_vec_q_moe<QK_K, QI2_XS/2, block_iq2_xs, VDR_IQ2_XS_Q8_1_MMVQ, vec_dot_iq2_xs_q8_1_moe>(
                    vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                    expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            }
            return true;
"""
s = sub1(s, old, new, "E3c mmvq IQ2_XS knob branch")
out[p] = s

# ---------------------------------------------------------------- E4 mtp-dv.cpp
p = os.path.join(SY, "mtp-dv.cpp")
s = rd(p)
# E4a: include vecdotq.hpp (the shared-helper source; mmvq.cpp includes it the same way)
old = '#include "ggml.h"\n#include "quants.hpp"\n'
new = '#include "ggml.h"\n#include "quants.hpp"\n#include "vecdotq.hpp"  // F-EP2-A sync: the shared codebook-dot helpers (§4.4.1)\n'
s = sub1(s, old, new, "E4a mtp-dv include")

# E4b-1: XXS weight-side precompute -> shared pack (F-EP2-A sync)
old = """                            // v3 entry-extract (F-EP1 landed form): each 32-weight
                            // group's grid entries loaded ONCE, shared across pairs.
                            uint64_t entry[4];
                            uint8_t signs[4];
                            for (int l = 0; l < 4; ++l) {
                                entry[l] = iq2xxs_grid[aux8[l]];
                                signs[l] = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                            }
"""
new = """                            // F-EP2-A sync (design §4.4): weight-side pack ONCE per
                            // 32-group, shared across pairs (replaces the entry[]/
                            // signs[] arrays); the per-pair dot below is the shared
                            // codebook helper — bitwise-identical to the scalar form
                            // it replaces (int exact + order-free, §5.2), so B>1 verify
                            // never diverges from B=1 under either GGML_SYCL_FEP2 state.
                            uint32_t wl[4], wh[4];
                            for (int l = 0; l < 4; ++l) {
                                const uint64_t entry = iq2xxs_grid[aux8[l]];
                                const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                                const uint32_t gl = (uint32_t) entry, gh = (uint32_t) (entry >> 32);
                                const uint32_t s_lo = fep2_spread4(signs & 0xfu);
                                const uint32_t s_hi = fep2_spread4(signs >> 4);
                                wl[l] = (gl ^ s_lo) + (s_lo & 0x01010101u);
                                wh[l] = (gh ^ s_hi) + (s_hi & 0x01010101u);
                            }
"""
s = sub1(s, old, new, "E4b-1 mtp-dv xxs precompute")

# E4b-2: XXS per-pair scalar loop -> shared dot
old = """                                int sumi = 0;
                                for (int l = 0; l < 4; ++l) {
                                    for (int jj = 0; jj < 8; ++jj) {
                                        const uint8_t gridj = (uint8_t) ((entry[l] >> (8 * jj)) & 0xff);
                                        sumi += q8[8 * l + jj] * gridj * (signs[l] & kmask_iq2xs[jj] ? -1 : 1);
                                    }
                                }
"""
new = """                                int sumi = 0;
                                for (int l = 0; l < 4; ++l) {
                                    sumi += fep2_dot4_packed(wl[l], wh[l], q8 + 8 * l);
                                }
"""
s = sub1(s, old, new, "E4b-2 mtp-dv xxs dot")

# E4c-1: XS weight-side precompute -> shared pack (span replace: the comment
# block contains an em-dash; replace_between avoids re-typing it)
old_start = "                            uint64_t entry[4];\n                            uint8_t signs[4];\n                            for (int l = 0; l < 4; ++l) {\n                                entry[l] = iq2xs_grid[q2[l] & 511];\n"
old_end = "                                signs[l] = ksigns_iq2xs[q2[l] >> 9];\n                            }\n"
new = """                            // F-EP2-A sync (design §4.4): weight-side pack ONCE per
                            // 32-group, shared across pairs; per-pair dot = the shared
                            // codebook helper (bitwise-identical to the scalar form, §5.2).
                            // Sign semantics == the production dp4a fold BY CONSTRUCTION:
                            // ksigns_iq2xs[v] (ggml-common.h:513-527) = v's bits at 0-6
                            // PLUS bit 7 = popcount(v)&1 (verified: index 1 -> 129, 2 ->
                            // 130, 3 -> 3), and kmask_iq2xs[7] = 128 (ggml-common.h:509-511)
                            // -- i.e. exactly iq_sign_bits()'s parity-augmented fold
                            // (vecdotq.hpp:1533-1540). int-exact => value-identical to
                            // the production dp4a two's-complement fold.
                            uint32_t wl[4], wh[4];
                            for (int l = 0; l < 4; ++l) {
                                const uint64_t grid = iq2xs_grid[q2[l] & 511];
                                const uint8_t signs = ksigns_iq2xs[q2[l] >> 9];
                                const uint32_t gl = (uint32_t) grid, gh = (uint32_t) (grid >> 32);
                                const uint32_t s_lo = fep2_spread4(signs & 0xfu);
                                const uint32_t s_hi = fep2_spread4(signs >> 4);
                                wl[l] = (gl ^ s_lo) + (s_lo & 0x01010101u);
                                wh[l] = (gh ^ s_hi) + (s_hi & 0x01010101u);
                            }
"""
s = replace_between(s, old_start, old_end, new, "E4c-1 mtp-dv xs precompute")

# E4c-2: XS per-pair scalar loop -> shared dot (dual-acc split preserved)
old = """                                int sumi1 = 0, sumi2 = 0;   // production scale split (l<2 -> ls1, l>=2 -> ls2)
                                for (int l = 0; l < 4; ++l) {
                                    int & sumi = (l < 2) ? sumi1 : sumi2;
                                    for (int jj = 0; jj < 8; ++jj) {
                                        const uint8_t gridj = (uint8_t) ((entry[l] >> (8 * jj)) & 0xff);
                                        sumi += q8[8 * l + jj] * (int) gridj * (signs[l] & kmask_iq2xs[jj] ? -1 : 1);
                                    }
                                }
"""
new = """                                int sumi1 = 0, sumi2 = 0;   // production scale split (l<2 -> ls1, l>=2 -> ls2)
                                for (int l = 0; l < 4; ++l) {
                                    int & sumi = (l < 2) ? sumi1 : sumi2;
                                    sumi += fep2_dot4_packed(wl[l], wh[l], q8 + 8 * l);
                                }
"""
s = sub1(s, old, new, "E4c-2 mtp-dv xs dot")
out[p] = s

# ---------------------------------------------------------------- write all (atomic-ish: all asserts passed => write every file)
for p, content in out.items():
    with open(p, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"patched {p}")
print("F-EP2 patch applied to", ROOT, f"({len(out)} files)")