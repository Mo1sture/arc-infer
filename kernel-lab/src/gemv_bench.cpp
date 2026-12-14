// ============================================================================
// gemv_bench.cpp — arc-infer Phase 1 kernel lab: DPAS/GEMV microbench harness
//
// Measures decode GEMV weight-streaming bandwidth + latency for the dominant
// Qwen4-35B-A3B shapes (docs/MODEL.md) against the 224 GB/s GDDR6 roofline,
// on Intel Arc Pro B50. Compiled once with icx -fsycl; run under different
// SYCL device selectors (level_zero:gpu:0 vs opencl:gpu:1) for the bake-off.
//
// Variants:
//   stream  — exact GGML dequant (Q8_0/Q4_K/Q5_K/Q6_K/IQ2_XXS/IQ2_XS/FP32)
//             fused into an fp32-accumulating GEMV (the decode-shaped path).
//   ceil    — identical load pattern, dequant math skipped (raw byte dot):
//             isolates dequant-math cost at the same memory pattern.
//   int8    — Q8_0 only: int8 x int8 -> int32 block dots + fp32 rescale
//             (activations pre-quantized per 32-block; DP4A-style path).
//   gather  — routed-expert top-8-of-256 gather GEMV (B tokens x 8 experts,
//             per-token distinct expert ids; realistic decode pattern).
//   fused   — routed-expert GEMV, B tokens sharing one expert set: each weight
//             block dequantized once and FMAd into B accumulators (the MTP
//             draft-verify weight-read amortization data point).
//
// Byte accounting: weight bytes = exact GGML packed size (block structs are
// byte-identical to ggml b12992-1-g0570c9701; see quant_common.h). Synthetic
// weights: random values in format-valid ranges (timing is value-independent;
// correctness is checked kernel-vs-CPU-reference on the same packed bytes).
//
// Usage: gemv_bench --device <selector> [--list] [--quick] [--shape NAME]...
//                   [--no-correct] [--reps-ms N] [--csv PATH]
// ============================================================================
#include <sycl/sycl.hpp>
#include "quant_common.h"
// INT2 DPAS expert lane (2026-12-13): ESIMD XMX s2/s4 DPAS kernels — the lab
// builds with icpx -fsycl only (tree precedent: ggml-sycl esimd.hpp).
#ifdef __INTEL_LLVM_COMPILER
#include <sycl/ext/intel/esimd.hpp>
#endif
// F-EP2-A expanded-sign table literal (generated: kernel-lab/tools/gen_ksigns_exp.py;
// validity + runtime check in run_checks, IMPL-LOG D5/D6). Global scope: the dev::
// kernels reference it exactly like the iq2xxs_grid/ksigns_iq2xs globals.
#include "../tools/ksigns_exp_literal.inc"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#ifndef GEMV_COMPILER_VER
#define GEMV_COMPILER_VER "unknown"
#endif
#define ROOFLINE_GBS 224.0  // B50 GDDR6 peak spec (docs/MODEL.md / task brief)

using namespace sycl;
namespace qbb = qb;

// ============================================================================
// Small helpers (host + device safe, defined first — used everywhere)
// ============================================================================
static inline constexpr int nblk_of_shape(qbb::Fmt F, int K) {
    return K / qbb::fmt_meta(F).blk_elems;
}
static inline constexpr size_t row_bytes_of(qbb::Fmt F, int K) {
    return (size_t)nblk_of_shape(F, K) * (size_t)qbb::fmt_meta(F).blk_bytes;
}
static inline constexpr size_t mat_bytes_of(qbb::Fmt F, int K, int N) {
    return row_bytes_of(F, K) * (size_t)N;
}

// ============================================================================
// Device: per-format GEMV row kernels (exact GGML dequant semantics,
// ports of ggml-quants.c dequantize_row_*_ref at llama.cpp b12992)
// ============================================================================
namespace dev {
using namespace qbb;

template <bool DEQ>
inline void row_q8_0(const uint8_t* row, const float* xr, int nblk, float& acc) {
    for (int b = 0; b < nblk; ++b) {
        const block_q8_0* B = (const block_q8_0*)(row + (size_t)34 * b);
        const float d = f16_to_f32(B->d);
        const float* x = xr + 32 * b;
        float part = 0.f;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            float w = DEQ ? d * (float)B->qs[l] : (float)(uint8_t)B->qs[l] * 1e-9f;
            part += w * x[l];
        }
        acc += part;
    }
}

template <bool DEQ>
inline void row_q4_K(const uint8_t* row, const float* xr, int nblk, float& acc) {
    for (int b = 0; b < nblk; ++b) {
        const block_q4_K* B = (const block_q4_K*)(row + (size_t)144 * b);
        const float d = f16_to_f32(B->dm[0]), mn = f16_to_f32(B->dm[1]);
        const uint8_t* q = B->qs;
        const float* x = xr + 256 * b;
        int is = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(is + 0, B->scales, &sc0, &m0);
            get_scale_min_k4(is + 1, B->scales, &sc1, &m1);
            const float d1 = d * (float)sc0, f1 = mn * (float)m0;
            const float d2 = d * (float)sc1, f2 = mn * (float)m1;
            const float* xj = x + 64 * j;   // group j outputs live at 64j..64j+63
            for (int l = 0; l < 32; ++l) {
                const uint8_t byte = q[l];
                if (DEQ) {
                    acc += (d1 * (float)(byte & 0xF) - f1) * xj[l]
                         + (d2 * (float)(byte >> 4) - f2) * xj[32 + l];
                } else {
                    acc += (float)(byte & 0xF) * 1e-9f * xj[l]
                         + (float)(byte >> 4) * 1e-9f * xj[32 + l];
                }
            }
            q += 32; is += 2;
        }
    }
}

template <bool DEQ>
inline void row_q5_K(const uint8_t* row, const float* xr, int nblk, float& acc) {
    for (int b = 0; b < nblk; ++b) {
        const block_q5_K* B = (const block_q5_K*)(row + (size_t)176 * b);
        const float d = f16_to_f32(B->dm[0]), mn = f16_to_f32(B->dm[1]);
        const uint8_t* ql = B->qs;
        const uint8_t* qh = B->qh;
        const float* x = xr + 256 * b;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(is + 0, B->scales, &sc0, &m0);
            get_scale_min_k4(is + 1, B->scales, &sc1, &m1);
            const float d1 = d * (float)sc0, f1 = mn * (float)m0;
            const float d2 = d * (float)sc1, f2 = mn * (float)m1;
            const float* xj = x + 64 * j;   // group j outputs live at 64j..64j+63
            for (int l = 0; l < 32; ++l) {
                const int v1 = (ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0);
                const int v2 = (ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                if (DEQ) {
                    acc += (d1 * (float)v1 - f1) * xj[l] + (d2 * (float)v2 - f2) * xj[32 + l];
                } else {
                    acc += (float)v1 * 1e-9f * xj[l] + (float)v2 * 1e-9f * xj[32 + l];
                }
            }
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
}

template <bool DEQ>
inline void row_q6_K(const uint8_t* row, const float* xr, int nblk, float& acc) {
    for (int b = 0; b < nblk; ++b) {
        const block_q6_K* B = (const block_q6_K*)(row + (size_t)210 * b);
        const float d = f16_to_f32(B->d);
        const uint8_t* ql = B->ql;
        const uint8_t* qh = B->qh;
        const int8_t* sc = B->scales;
        const float* x = xr + 256 * b;
        for (int n = 0; n < 2; ++n) {
            const uint8_t* qln = ql + 64 * n;
            const uint8_t* qhn = qh + 32 * n;
            const int8_t* scn = sc + 8 * n;
            const float* xn = x + 128 * n;   // half n outputs live at 128n..128n+127
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = ((qln[l] & 0xF) | (((qhn[l] >> 0) & 3) << 4)) - 32;
                const int q2 = ((qln[l + 32] & 0xF) | (((qhn[l] >> 2) & 3) << 4)) - 32;
                const int q3 = ((qln[l] >> 4) | (((qhn[l] >> 4) & 3) << 4)) - 32;
                const int q4 = ((qln[l + 32] >> 4) | (((qhn[l] >> 6) & 3) << 4)) - 32;
                if (DEQ) {
                    const float s0 = d * (float)scn[is + 0], s2 = d * (float)scn[is + 2];
                    const float s4 = d * (float)scn[is + 4], s6 = d * (float)scn[is + 6];
                    acc += s0 * (float)q1 * xn[l] + s2 * (float)q2 * xn[l + 32]
                         + s4 * (float)q3 * xn[l + 64] + s6 * (float)q4 * xn[l + 96];
                } else {
                    acc += (float)q1 * 1e-9f * xn[l] + (float)q2 * 1e-9f * xn[l + 32]
                         + (float)q3 * 1e-9f * xn[l + 64] + (float)q4 * 1e-9f * xn[l + 96];
                }
            }
        }
    }
}

// ---- v3 dequant variants (expert-path increment 2026-12-09) ----
// Smoke-probe finding: on the gather shape the dequant COMPUTE structure
// (per-weight grid-byte L1 loads + per-weight scale chain) is the 1.4-2.8x
// tax vs the same load pattern with trivial math (down-shape raw probe =
// 213.6 GB/s = 95.3% roof vs 75.1 full-dequant). v3 = identical arithmetic
// order, but each 32-weight group's grid entry is loaded ONCE as uint64 and
// the 8 values extracted in registers (bit-identical output to the baseline
// on little-endian — verified by the bitwise-equality gate). v3b additionally
// factors the per-group scale db out of the inner product (acc += db*inner):
// one fewer fp mul per weight; accumulation re-associated -> fp32-noise class
// (~1e-7 rel), gated against the double-accum reference like the other checks.
template <int MODE>  // 0 = baseline byte loads, 1 = v3 entry-extract, 2 = v3b factored
inline void row_iq2_xxs_m(const uint8_t* row, const float* xr, int nblk, float& acc) {
    for (int b = 0; b < nblk; ++b) {
        const block_iq2_xxs* B = (const block_iq2_xxs*)(row + (size_t)66 * b);
        const float d = f16_to_f32(B->d);
        const uint16_t* qs = B->qs;
        const float* x = xr + 256 * b;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t lo = (uint32_t)qs[4 * ib32] | ((uint32_t)qs[4 * ib32 + 1] << 16);
            const uint32_t hi = (uint32_t)qs[4 * ib32 + 2] | ((uint32_t)qs[4 * ib32 + 3] << 16);
            const float db = d * (0.5f + (float)(hi >> 28)) * 0.25f;
            if (MODE == 2) {
                float inner = 0.f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t gidx = (uint8_t)(lo >> (8 * l));
                    const uint64_t entry = iq2xxs_grid[gidx];
                    const uint8_t signs = ksigns_iq2xs[(hi >> (7 * l)) & 127];
                    for (int j = 0; j < 8; ++j) {
                        float w = (float)((uint8_t)(entry >> (8 * j)) & 0xFF);
                        if (signs & kmask_iq2xs[j]) w = -w;
                        inner += w * x[32 * ib32 + 8 * l + j];
                    }
                }
                acc += db * inner;
            } else if (MODE == 1) {
                for (int l = 0; l < 4; ++l) {
                    const uint8_t gidx = (uint8_t)(lo >> (8 * l));
                    const uint64_t entry = iq2xxs_grid[gidx];
                    const uint8_t signs = ksigns_iq2xs[(hi >> (7 * l)) & 127];
                    for (int j = 0; j < 8; ++j) {
                        float w = db * (float)((uint8_t)(entry >> (8 * j)) & 0xFF);
                        if (signs & kmask_iq2xs[j]) w = -w;
                        acc += w * x[32 * ib32 + 8 * l + j];
                    }
                }
            } else {
                for (int l = 0; l < 4; ++l) {
                    const uint8_t gidx = (uint8_t)(lo >> (8 * l));
                    const uint8_t* g = (const uint8_t*)(iq2xxs_grid + gidx);
                    const uint8_t signs = ksigns_iq2xs[(hi >> (7 * l)) & 127];
                    for (int j = 0; j < 8; ++j) {
                        float w = db * (float)g[j];
                        if (signs & kmask_iq2xs[j]) w = -w;
                        acc += w * x[32 * ib32 + 8 * l + j];
                    }
                }
            }
        }
    }
}

template <int MODE>  // see row_iq2_xxs_m
inline void row_iq2_xs_m(const uint8_t* row, const float* xr, int nblk, float& acc) {
    for (int b = 0; b < nblk; ++b) {
        const block_iq2_xs* B = (const block_iq2_xs*)(row + (size_t)74 * b);
        const float d = f16_to_f32(B->d);
        const uint16_t* qs = B->qs;
        const float* x = xr + 256 * b;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t s = B->scales[ib32];
            const float db0 = d * (0.5f + (float)(s & 0xF)) * 0.25f;
            const float db1 = d * (0.5f + (float)(s >> 4)) * 0.25f;
            if (MODE == 2) {
                float inner0 = 0.f, inner1 = 0.f;
                for (int l = 0; l < 4; ++l) {
                    const uint16_t v = qs[4 * ib32 + l];
                    const uint64_t entry = iq2xs_grid[v & 511];
                    const uint8_t signs = ksigns_iq2xs[v >> 9];
                    float& inner = (l < 2) ? inner0 : inner1;
                    for (int j = 0; j < 8; ++j) {
                        float w = (float)((uint8_t)(entry >> (8 * j)) & 0xFF);
                        if (signs & kmask_iq2xs[j]) w = -w;
                        inner += w * x[32 * ib32 + 8 * l + j];
                    }
                }
                acc += db0 * inner0 + db1 * inner1;
            } else if (MODE == 1) {
                for (int l = 0; l < 4; ++l) {
                    const uint16_t v = qs[4 * ib32 + l];
                    const uint64_t entry = iq2xs_grid[v & 511];
                    const uint8_t signs = ksigns_iq2xs[v >> 9];
                    const float db = (l < 2) ? db0 : db1;
                    for (int j = 0; j < 8; ++j) {
                        float w = db * (float)((uint8_t)(entry >> (8 * j)) & 0xFF);
                        if (signs & kmask_iq2xs[j]) w = -w;
                        acc += w * x[32 * ib32 + 8 * l + j];
                    }
                }
            } else {
                for (int l = 0; l < 4; ++l) {
                    const uint16_t v = qs[4 * ib32 + l];
                    const uint8_t* g = (const uint8_t*)(iq2xs_grid + (v & 511));
                    const uint8_t signs = ksigns_iq2xs[v >> 9];
                    const float db = (l < 2) ? db0 : db1;
                    for (int j = 0; j < 8; ++j) {
                        float w = db * (float)g[j];
                        if (signs & kmask_iq2xs[j]) w = -w;
                        acc += w * x[32 * ib32 + 8 * l + j];
                    }
                }
            }
        }
    }
}

template <bool DEQ>
inline void row_iq2_xxs(const uint8_t* row, const float* xr, int nblk, float& acc) {
    for (int b = 0; b < nblk; ++b) {
        const block_iq2_xxs* B = (const block_iq2_xxs*)(row + (size_t)66 * b);
        const float d = f16_to_f32(B->d);
        const uint16_t* qs = B->qs;
        const float* x = xr + 256 * b;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            // 8 bytes per 32-weight group: [4B grid indices][4B scale+signs]
            const uint32_t lo = (uint32_t)qs[4 * ib32] | ((uint32_t)qs[4 * ib32 + 1] << 16);
            const uint32_t hi = (uint32_t)qs[4 * ib32 + 2] | ((uint32_t)qs[4 * ib32 + 3] << 16);
            const float db = d * (0.5f + (float)(hi >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t gidx = (uint8_t)(lo >> (8 * l));
                const uint8_t* g = (const uint8_t*)(iq2xxs_grid + gidx);
                const uint8_t signs = ksigns_iq2xs[(hi >> (7 * l)) & 127];
                for (int j = 0; j < 8; ++j) {
                    float w;
                    if (DEQ) {
                        w = db * (float)g[j];
                        if (signs & kmask_iq2xs[j]) w = -w;
                    } else {
                        w = (float)g[j] * 1e-9f;
                    }
                    acc += w * x[32 * ib32 + 8 * l + j];
                }
            }
        }
    }
}

template <bool DEQ>
inline void row_iq2_xs(const uint8_t* row, const float* xr, int nblk, float& acc) {
    for (int b = 0; b < nblk; ++b) {
        const block_iq2_xs* B = (const block_iq2_xs*)(row + (size_t)74 * b);
        const float d = f16_to_f32(B->d);
        const uint16_t* qs = B->qs;
        const float* x = xr + 256 * b;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t s = B->scales[ib32];
            const float db0 = d * (0.5f + (float)(s & 0xF)) * 0.25f;
            const float db1 = d * (0.5f + (float)(s >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint16_t v = qs[4 * ib32 + l];
                const uint8_t* g = (const uint8_t*)(iq2xs_grid + (v & 511));
                const uint8_t signs = ksigns_iq2xs[v >> 9];
                const float db = (l < 2) ? db0 : db1;
                for (int j = 0; j < 8; ++j) {
                    float w;
                    if (DEQ) {
                        w = db * (float)g[j];
                        if (signs & kmask_iq2xs[j]) w = -w;
                    } else {
                        w = (float)g[j] * 1e-9f;
                    }
                    acc += w * x[32 * ib32 + 8 * l + j];
                }
            }
        }
    }
}

template <bool DEQ>
inline void row_iq3_s(const uint8_t* row, const float* xr, int nblk, float& acc) {
    for (int b = 0; b < nblk; ++b) {
        const block_iq3_s* B = (const block_iq3_s*)(row + (size_t)110 * b);
        const float d = f16_to_f32(B->d);
        const uint8_t* qs = B->qs;
        const uint8_t* qh = B->qh;
        const uint8_t* signs = B->signs;
        const float* x = xr + 256 * b;
        // 4 iterations x 64 outputs; each: two 32-halves with 4-bit scales
        for (int t = 0; t < 4; ++t) {
            const float db1 = d * (1.f + 2.f * (float)(B->scales[t] & 0xf));
            const float db2 = d * (1.f + 2.f * (float)(B->scales[t] >> 4));
            const uint8_t* qs_t = qs + 16 * t;
            const uint8_t* qh_t = qh + 2 * t;
            const uint8_t* sg_t = signs + 8 * t;
            for (int half = 0; half < 2; ++half) {
                const float db = half ? db2 : db1;
                const uint8_t* qs_h = qs_t + 8 * half;
                const uint8_t qhb = qh_t[half];
                const uint8_t* sg_h = sg_t + 4 * half;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t i1 = qs_h[2 * l] | ((qhb << (8 - 2 * l)) & 256);
                    const uint32_t i2 = qs_h[2 * l + 1] | ((qhb << (7 - 2 * l)) & 256);
                    const uint8_t* g1 = (const uint8_t*)(iq3s_grid + i1);
                    const uint8_t* g2 = (const uint8_t*)(iq3s_grid + i2);
                    for (int j = 0; j < 4; ++j) {
                        float w1 = (float)g1[j], w2 = (float)g2[j];
                        if (DEQ) {
                            if (sg_h[l] & kmask_iq2xs[j]) w1 = -w1;
                            if (sg_h[l] & kmask_iq2xs[j + 4]) w2 = -w2;
                            w1 *= db; w2 *= db;
                        } else {
                            w1 *= 1e-9f; w2 *= 1e-9f;
                        }
                        acc += w1 * x[64 * t + 32 * half + 8 * l + j]
                             + w2 * x[64 * t + 32 * half + 8 * l + 4 + j];
                    }
                }
            }
        }
    }
}

inline void row_fp32(const uint8_t* row, const float* xr, int nblk, float& acc) {
    const float* w = (const float*)row;
    for (int b = 0; b < nblk; ++b) {
        const float* wb = w + 256 * b;
        const float* x = xr + 256 * b;
        for (int l = 0; l < 256; ++l) acc += wb[l] * x[l];
    }
}

template <bool DEQ, qbb::Fmt F>
inline void row_dispatch(const uint8_t* row, const float* xr, int nblk, float& acc) {
    if constexpr (F == qbb::FMT_Q8_0)         row_q8_0<DEQ>(row, xr, nblk, acc);
    else if constexpr (F == qbb::FMT_Q4_K)    row_q4_K<DEQ>(row, xr, nblk, acc);
    else if constexpr (F == qbb::FMT_Q5_K)    row_q5_K<DEQ>(row, xr, nblk, acc);
    else if constexpr (F == qbb::FMT_Q6_K)    row_q6_K<DEQ>(row, xr, nblk, acc);
    else if constexpr (F == qbb::FMT_IQ2_XXS) row_iq2_xxs<DEQ>(row, xr, nblk, acc);
    else if constexpr (F == qbb::FMT_IQ2_XS)  row_iq2_xs<DEQ>(row, xr, nblk, acc);
    else if constexpr (F == qbb::FMT_IQ3_S)   row_iq3_s<DEQ>(row, xr, nblk, acc);
    else                                      row_fp32(row, xr, nblk, acc);
}

// ---- fused (multi-token, shared weights): dequant once, FMA into B accs ----
template <int B>
inline void row_iq2_xxs_fused(const uint8_t* row, const float* const* xs, float* accs, int nblk) {
    for (int b = 0; b < nblk; ++b) {
        const block_iq2_xxs* Bl = (const block_iq2_xxs*)(row + (size_t)66 * b);
        const float d = f16_to_f32(Bl->d);
        const uint16_t* qs = Bl->qs;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            float w[32];
            const uint32_t lo = (uint32_t)qs[4 * ib32] | ((uint32_t)qs[4 * ib32 + 1] << 16);
            const uint32_t hi = (uint32_t)qs[4 * ib32 + 2] | ((uint32_t)qs[4 * ib32 + 3] << 16);
            const float db = d * (0.5f + (float)(hi >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t gidx = (uint8_t)(lo >> (8 * l));
                const uint8_t* g = (const uint8_t*)(iq2xxs_grid + gidx);
                const uint8_t signs = ksigns_iq2xs[(hi >> (7 * l)) & 127];
                for (int j = 0; j < 8; ++j) {
                    float v = db * (float)g[j];
                    if (signs & kmask_iq2xs[j]) v = -v;
                    w[8 * l + j] = v;
                }
            }
            const int kbase = 256 * b + 32 * ib32;
            for (int t = 0; t < B; ++t) {
                const float* x = xs[t] + kbase;
#pragma unroll
                for (int i = 0; i < 32; ++i) accs[t] += w[i] * x[i];
            }
        }
    }
}

template <int B>
inline void row_iq2_xs_fused(const uint8_t* row, const float* const* xs, float* accs, int nblk) {
    for (int b = 0; b < nblk; ++b) {
        const block_iq2_xs* Bl = (const block_iq2_xs*)(row + (size_t)74 * b);
        const float d = f16_to_f32(Bl->d);
        const uint16_t* qs = Bl->qs;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            float w[32];
            const uint8_t s = Bl->scales[ib32];
            const float db0 = d * (0.5f + (float)(s & 0xF)) * 0.25f;
            const float db1 = d * (0.5f + (float)(s >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint16_t v = qs[4 * ib32 + l];
                const uint8_t* g = (const uint8_t*)(iq2xs_grid + (v & 511));
                const uint8_t signs = ksigns_iq2xs[v >> 9];
                const float db = (l < 2) ? db0 : db1;
                for (int j = 0; j < 8; ++j) {
                    float vv = db * (float)g[j];
                    if (signs & kmask_iq2xs[j]) vv = -vv;
                    w[8 * l + j] = vv;
                }
            }
            const int kbase = 256 * b + 32 * ib32;
            for (int t = 0; t < B; ++t) {
                const float* x = xs[t] + kbase;
#pragma unroll
                for (int i = 0; i < 32; ++i) accs[t] += w[i] * x[i];
            }
        }
    }
}

// ============================================================================
// F-EP2-A (2026-12-10): int8 codebook dot — lab arms. Design of record:
// results/fe-p2-design/README.md §4.1; gates §5.1; decisions D1-D6 in
// results/fe-p2-design/IMPL-LOG.md (committed pre-data).
//
// V0 replica = the production dot structure verbatim (post-F-EP1 IQ2_XXS
// scalar chain; IQ2_XS iq_sign_bits + 2x iq_sign_mask + XOR two's-complement
// pack + emulated dp4a + dual accumulators) on the q8_1-mirror activation
// (D2/D3). V1 arms = the F-EP2-A codebook dot: entry load (kept) + XOR
// two's-complement pack + int dot4 accumulation, with §4.1's compressions:
// in-kernel sign spread (v1a), packed sycl::vec MAC (v1b), the expanded-sign
// table ksigns_exp (v1c), dual accumulators (v1d).
//
// BITWISE CONTRACT (§5.2): weight values are {+-8,+-25,+-43} (verified from
// the verbatim tables), |x8| <= 128, per-32-group |sumi| <= 176128, per row
// <= 11.3M << 2^31 => int accumulation is exact and order-free => all V0/V1
// arms produce the IDENTICAL int32 sumi and share the production fp epilogue
// expression => bitwise-identical outputs (the §5.1.2 gate).
// ============================================================================

// iq_sign_mask (vecdotq.hpp:1526-1532) generalized: bit k -> byte k = 0xFF.
static inline uint32_t fep2_spread4(uint32_t b) {
    const uint32_t bits = (b & 0x01u) | ((b & 0x02u) << 7) | ((b & 0x04u) << 14) | ((b & 0x08u) << 21);
    return bits * 0xffu;
}

// dpct::dp4a LZ-emulation mirror (dpct/helper.hpp:1859-1869: per-lane
// sign-extended byte mul-add, little-endian lane order, ascending-k adds).
static inline int32_t fep2_dp4a_emul(int32_t a, int32_t b, int32_t c) {
    int32_t r = c;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        r += (int32_t)(int8_t)((uint32_t)a >> (8 * k)) * (int32_t)(int8_t)((uint32_t)b >> (8 * k));
    }
    return r;
}

// ---- V0 replica row kernels (production structure x q8_1-mirror activation) ----
// Epilogue = the production fp expression order verbatim (D3):
//   XXS: d = d_w * (0.5f + scale4) * ds * 0.25f ; acc += d * (float)sumi
//   XS : d = d_w * ds * 0.25f ; acc += d * ((0.5f + ls1)*sumi1 + (0.5f + ls2)*sumi2)
// Lab accumulation across 32-groups is serial-fixed-order (lab-internal
// contract; production bitwise identity is the S1 160/160 gate, not a lab
// claim — production's MMVQ reduce is a lane-xor tree).

inline void row_fep2_v0_xxs(const uint8_t* row, const int8_t* act8, const float* actds,
                            int nblk, float& acc) {
    for (int b = 0; b < nblk; ++b) {
        const block_iq2_xxs* B = (const block_iq2_xxs*)(row + (size_t)66 * b);
        const float d_w = f16_to_f32(B->d);
        const uint16_t* qs = B->qs;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t lo = (uint32_t)qs[4 * ib32] | ((uint32_t)qs[4 * ib32 + 1] << 16);
            const uint32_t hi = (uint32_t)qs[4 * ib32 + 2] | ((uint32_t)qs[4 * ib32 + 3] << 16);
            const uint8_t* aux8 = (const uint8_t*)&lo;
            uint32_t aux32 = hi;
            const int8_t* q8 = act8 + 32 * (8 * b + ib32);
            int sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint64_t entry = iq2xxs_grid[aux8[l]];
                const uint8_t signs = ksigns_iq2xs[aux32 & 127];
                for (int j = 0; j < 8; ++j) {
                    const uint8_t gridj = (uint8_t)((entry >> (8 * j)) & 0xff);
                    sumi += q8[j] * gridj * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
                aux32 >>= 7;
            }
            const float d = d_w * (0.5f + (float)(hi >> 28)) * actds[8 * b + ib32] * 0.25f;
            acc += d * (float)sumi;
        }
    }
}

inline void row_fep2_v0_xs(const uint8_t* row, const int8_t* act8, const float* actds,
                           int nblk, float& acc) {
    for (int b = 0; b < nblk; ++b) {
        const block_iq2_xs* B = (const block_iq2_xs*)(row + (size_t)74 * b);
        const float d_w = f16_to_f32(B->d);
        const uint16_t* qs = B->qs;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t s = B->scales[ib32];
            const uint8_t ls1 = s & 0xf, ls2 = s >> 4;
            const int8_t* q8 = act8 + 256 * b + 32 * ib32;
            int sumi1 = 0, sumi2 = 0;
            for (int l = 0; l < 4; ++l) {
                const uint16_t v = qs[4 * ib32 + l];
                const uint64_t grid = iq2xs_grid[v & 511];
                const uint32_t e7 = (uint32_t)(v >> 9) & 127u;
                const uint32_t sb = e7 | ((uint32_t)(__builtin_popcount(e7) & 1u) << 7);  // iq_sign_bits
                const uint32_t signs0 = fep2_spread4(sb);
                const uint32_t signs1 = fep2_spread4(sb >> 4);
                const int grid_l = (int)(((uint32_t)grid ^ signs0) + (signs0 & 0x01010101u));
                const int grid_h = (int)(((uint32_t)(grid >> 32) ^ signs1) + (signs1 & 0x01010101u));
                int& sumi = (l < 2) ? sumi1 : sumi2;
                sumi = fep2_dp4a_emul(grid_l, *(const int*)q8, sumi);
                sumi = fep2_dp4a_emul(grid_h, *(const int*)(q8 + 4), sumi);
                q8 += 8;
            }
            const float d = d_w * actds[8 * b + ib32] * 0.25f;
            acc += d * ((0.5f + (float)ls1) * (float)sumi1 + (0.5f + (float)ls2) * (float)sumi2);
        }
    }
}

// ---- V1 codebook-dot row kernels ----
// MODE (IQ2_XXS): 0=v1a in-kernel spread, 1=v1b packed vec MAC, 2=v1c table,
//                 3=v1d table+dual-acc.  MODE (IQ2_XS): 1=v1b-xs packed,
//                 2=v1c-xs table. All modes produce the identical int32 sumi
// (§5.2 order-free) and share the V0 epilogue expression => bitwise-identical.
template <int MODE>
inline void row_fep2_v1_xxs(const uint8_t* row, const int8_t* act8, const float* actds,
                            int nblk, float& acc) {
    for (int b = 0; b < nblk; ++b) {
        const block_iq2_xxs* B = (const block_iq2_xxs*)(row + (size_t)66 * b);
        const float d_w = f16_to_f32(B->d);
        const uint16_t* qs = B->qs;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t lo = (uint32_t)qs[4 * ib32] | ((uint32_t)qs[4 * ib32 + 1] << 16);
            const uint32_t hi = (uint32_t)qs[4 * ib32 + 2] | ((uint32_t)qs[4 * ib32 + 3] << 16);
            const uint8_t* aux8 = (const uint8_t*)&lo;
            uint32_t aux32 = hi;
            const int8_t* q8 = act8 + 32 * (8 * b + ib32);
            int32_t sumi1 = 0;
            int32_t sumi2 = 0;  // MODE 3 only (dual-acc ILP); else dead
            for (int l = 0; l < 4; ++l) {
                const uint64_t entry = iq2xxs_grid[aux8[l]];
                const uint32_t gl = (uint32_t)entry, gh = (uint32_t)(entry >> 32);
                const uint32_t sidx = aux32 & 127u;
                uint32_t s_lo, s_hi;
                if (MODE == 2 || MODE == 3 || MODE == 4) {
                    s_lo = ksigns_exp[sidx].lo;   // table swap (§4.1.2)
                    s_hi = ksigns_exp[sidx].hi;
                } else {
                    const uint8_t signs = ksigns_iq2xs[sidx];
                    s_lo = fep2_spread4(signs & 0xfu);
                    s_hi = fep2_spread4(signs >> 4);
                }
                const uint32_t wl = (gl ^ s_lo) + (s_lo & 0x01010101u);   // XOR two's-complement pack
                const uint32_t wh = (gh ^ s_hi) + (s_hi & 0x01010101u);
                if (MODE == 1 || MODE == 4) {
                    // v1b: packed-MAC compiler bet — int8 lanes sign-extended to
                    // int16 (exact: |43*128| = 5504 < 32768), lane products exact.
                    // BOTH halves (smoke-fix B2: the first draft missed the hi half).
                    const sycl::vec<int8_t, 4> w8 = sycl::vec<int32_t, 1>((int32_t)wl).as<sycl::vec<int8_t, 4>>();
                    const sycl::vec<int8_t, 4> x8 = *reinterpret_cast<const sycl::vec<int8_t, 4>*>(q8);
                    const sycl::vec<int8_t, 4> w8h = sycl::vec<int32_t, 1>((int32_t)wh).as<sycl::vec<int8_t, 4>>();
                    const sycl::vec<int8_t, 4> x8h = *reinterpret_cast<const sycl::vec<int8_t, 4>*>(q8 + 4);
                    const sycl::vec<int16_t, 4> pr = w8.convert<int16_t>() * x8.convert<int16_t>();
                    const sycl::vec<int16_t, 4> prh = w8h.convert<int16_t>() * x8h.convert<int16_t>();
                    sumi1 += (int32_t)pr[0] + (int32_t)pr[1] + (int32_t)pr[2] + (int32_t)pr[3]
                           + (int32_t)prh[0] + (int32_t)prh[1] + (int32_t)prh[2] + (int32_t)prh[3];
                } else {
                    int32_t& sumi = (MODE == 3) ? ((l < 2) ? sumi1 : sumi2) : sumi1;
                    sumi = fep2_dp4a_emul((int32_t)wl, *(const int*)q8, sumi);
                    sumi = fep2_dp4a_emul((int32_t)wh, *(const int*)(q8 + 4), sumi);
                }
                q8 += 8;
                aux32 >>= 7;
            }
            const int32_t sumi = (MODE == 3) ? sumi1 + sumi2 : sumi1;
            const float d = d_w * (0.5f + (float)(hi >> 28)) * actds[8 * b + ib32] * 0.25f;
            acc += d * (float)sumi;
        }
    }
}

template <int MODE>
inline void row_fep2_v1_xs(const uint8_t* row, const int8_t* act8, const float* actds,
                           int nblk, float& acc) {
    for (int b = 0; b < nblk; ++b) {
        const block_iq2_xs* B = (const block_iq2_xs*)(row + (size_t)74 * b);
        const float d_w = f16_to_f32(B->d);
        const uint16_t* qs = B->qs;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t s = B->scales[ib32];
            const uint8_t ls1 = s & 0xf, ls2 = s >> 4;
            const int8_t* q8 = act8 + 256 * b + 32 * ib32;
            int sumi1 = 0, sumi2 = 0;
            for (int l = 0; l < 4; ++l) {
                const uint16_t v = qs[4 * ib32 + l];
                const uint64_t grid = iq2xs_grid[v & 511];
                uint32_t s_lo, s_hi;
                if (MODE == 2 || MODE == 3) {
                    s_lo = ksigns_exp[v >> 9].lo;   // table swap; parity pre-baked (D5)
                    s_hi = ksigns_exp[v >> 9].hi;
                } else {
                    const uint32_t e7 = (uint32_t)(v >> 9) & 127u;
                    const uint32_t sb = e7 | ((uint32_t)(__builtin_popcount(e7) & 1u) << 7);
                    s_lo = fep2_spread4(sb);
                    s_hi = fep2_spread4(sb >> 4);
                }
                const uint32_t wl = ((uint32_t)grid ^ s_lo) + (s_lo & 0x01010101u);
                const uint32_t wh = ((uint32_t)(grid >> 32) ^ s_hi) + (s_hi & 0x01010101u);
                int& sumi = (l < 2) ? sumi1 : sumi2;
                if (MODE == 1 || MODE == 3) {
                    // v1b-xs/v1e-xs: packed MAC (smoke-fix B2: BOTH halves + the dual-acc
                    // `sumi` reference — the first draft missed the hi half and wrote
                    // sumi1 unconditionally, breaking the ls1/ls2 scale split).
                    const sycl::vec<int8_t, 4> w8 = sycl::vec<int32_t, 1>((int32_t)wl).as<sycl::vec<int8_t, 4>>();
                    const sycl::vec<int8_t, 4> x8 = *reinterpret_cast<const sycl::vec<int8_t, 4>*>(q8);
                    const sycl::vec<int8_t, 4> w8h = sycl::vec<int32_t, 1>((int32_t)wh).as<sycl::vec<int8_t, 4>>();
                    const sycl::vec<int8_t, 4> x8h = *reinterpret_cast<const sycl::vec<int8_t, 4>*>(q8 + 4);
                    const sycl::vec<int16_t, 4> pr = w8.convert<int16_t>() * x8.convert<int16_t>();
                    const sycl::vec<int16_t, 4> prh = w8h.convert<int16_t>() * x8h.convert<int16_t>();
                    sumi += (int32_t)pr[0] + (int32_t)pr[1] + (int32_t)pr[2] + (int32_t)pr[3]
                           + (int32_t)prh[0] + (int32_t)prh[1] + (int32_t)prh[2] + (int32_t)prh[3];
                } else {
                    sumi = fep2_dp4a_emul((int32_t)wl, *(const int*)q8, sumi);
                    sumi = fep2_dp4a_emul((int32_t)wh, *(const int*)(q8 + 4), sumi);
                }
                q8 += 8;
            }
            const float d = d_w * actds[8 * b + ib32] * 0.25f;
            acc += d * ((0.5f + (float)ls1) * (float)sumi1 + (0.5f + (float)ls2) * (float)sumi2);
        }
    }
}


}  // namespace dev

// ============================================================================
// INT2 DPAS expert lane (2026-12-13): ESIMD XMX s2/s4 DPAS gather kernels.
// Native 2-bit (and 4-bit) codes straight to the Xe2 XMX DPAS — no widening
// to 8/16-bit, no codebook grid loads / sign spreads. PR #294 structure
// (measured on this exact GPU): one DPAS = 8 tokens × 16 rows × 32 k; the B
// operand is the packed 2-bit code block (transposed 2D block load -> DPAS
// layout [j*16+n] = dword j of row n); s2 stored value+1 is recovered with
// the borrow-free per-field subtract-1 trick. B=1 decode: token lane 0 valid,
// lanes 1..7 zero (the activation buffer carries 8 rows). K-split S threads
// per tile + SLM reduce for occupancy (target ~4096 threads, PR #294 decode
// target); scatter into the lab's ypart[bs*N*S + r*S + g] reduce layout.
// ============================================================================
#ifdef __INTEL_LLVM_COMPILER
namespace int2x {
using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using dpas_arg = sycl::ext::intel::esimd::xmx::dpas_argument_type;

// stored (value+1) -> s2, borrow-free per 2-bit field (PR #294)
template <int N>
ESIMD_INLINE simd<uint32_t, N> codes_to_s2(simd<uint32_t, N> x) {
    constexpr uint32_t H = 0xAAAAAAAAu, L = 0x55555555u;
    return ((x | H) - L) ^ (~x & H);
}

// ---- per-32-scale arm: s2 (DW=2, convert) or s4 (DW=4, direct signed) ----
// Weights: codes SoA per row (nb32 groups × DW*4 bytes); scales [row][group]
// fp16. Activation: q8_1-mirror int8 per 32 + fp32 ds per 32 (token 0 only,
// B=1). One DPAS per 32-group; rescale per group (the baseline's structure —
// activation ds varies per 32, so no int32 cross-group accumulation).
template <dpas_arg PREC, int S>
ESIMD_INLINE void r32_thread(const uint32_t* wq, const uint16_t* wd, const int32_t* eid,
                             const uint32_t* a8, const float* ads, float* ypart,
                             int K, int N, int nb32, int n_row_tiles, int tile, int ks,
                             size_t exp_codes_dw, size_t exp_scales) {
    constexpr int DW = (PREC == dpas_arg::s2) ? 2 : 4;
    if constexpr (S > 1) slm_init<S * 16 * sizeof(float)>();
    const int slot = tile / n_row_tiles;
    const int row0 = (tile % n_row_tiles) * 16;
    const int e = eid[slot];
    const uint32_t* wq_e = wq + (size_t)e * exp_codes_dw;
    const uint16_t* wd_e = wd + (size_t)e * exp_scales;
    const int b0 = (int)((int64_t)ks * nb32 / S);
    const int b1 = (int)((int64_t)(ks + 1) * nb32 / S);
    const unsigned wsurf_w = (unsigned)(nb32 * DW * 4) - 1;  // row bytes - 1
    const unsigned wsurf_h = (unsigned)N - 1;
    const unsigned asurf_w = (unsigned)K - 1;
    const unsigned asurf_h = 7;  // 8 token rows (row 0 = the token; 1..7 zero)
    simd<float, 16> acc = 0.0f;
    for (int g = b0; g < b1; ++g) {
        // B: 16 rows × 32 k codes, transposed -> DPAS B layout
        simd<uint32_t, 16 * DW> bd = load_2d<uint32_t, DW, 16, 1, true, false>(
            wq_e, wsurf_w, wsurf_h, wsurf_w, g * DW, row0);
        simd<signed char, 16 * DW * 4> bm;
        if constexpr (PREC == dpas_arg::s2) {
            simd<uint32_t, 16 * DW> bs2 = codes_to_s2<16 * DW>(bd);
            bm = bs2.template bit_cast_view<signed char>();
        } else {
            bm = bd.template bit_cast_view<signed char>();  // s4: signed 4-bit, direct
        }
        // A: 8 token rows × 32 k int8 (row 0 valid; rows 1..7 zero)
        simd<uint32_t, 64> ad = load_2d<uint32_t, 8, 8, 1, false, false>(
            a8, asurf_w, asurf_h, asurf_w, g * 8, 0);
        const simd<signed char, 256> am = ad.template bit_cast_view<signed char>();
        simd<int, 128> ci = 0;
        ci = xmx::dpas<8, 8, int, int, signed char, signed char, PREC, dpas_arg::s8>(ci, bm, am);
        // scales: 16 rows' fp16 group scale (byte-offset gather); ds = token-0 scale
        const simd<uint32_t, 16> lane(0, 1);
        const simd<uint32_t, 16> off = (row0 + lane) * (uint32_t)(nb32 * 2) + (uint32_t)(g * 2);
        simd<uint16_t, 16> dbits = gather<uint16_t, 16>(wd_e, off);
        const simd<sycl::half, 16> dh = dbits.template bit_cast_view<sycl::half>();
        const simd<float, 16> dw = convert<float>(dh);
        const float ds = ads[g];
        const simd<int, 16> cit0 = ci.template select<16, 1>(0);
        acc += convert<float>(cit0) * (dw * ds);
    }
    if constexpr (S > 1) {
        slm_block_store<float, 16>((uint32_t)(ks * 16 * sizeof(float)), acc);
        barrier();
        if (ks != 0) return;
        for (int o = 1; o < S; ++o)
            acc += slm_block_load<float, 16>((uint32_t)(o * 16 * sizeof(float)));
    }
    const simd<uint32_t, 16> lane(0, 1);
    const simd<uint32_t, 16> n = lane + (uint32_t)row0;
    const simd_mask<16> ok = n < (uint32_t)N;
    float* base = ypart + (size_t)slot * N * S + ks;
    scatter<float, 16>(base, n * (uint32_t)(S * (int)sizeof(float)), acc, ok);
}

// ---- PQ2_0-native arm (PR #294 structure): per-128 scale + per-128 fp32
// activation scale; the four DPAS of a 128 block accumulate in int32 before
// a single rescale. Synthetic uniform 2-bit weights (Ternary Bonsai layout).
template <int S>
ESIMD_INLINE void p128_thread(const uint32_t* wq, const uint16_t* wd, const int32_t* eid,
                              const uint32_t* a8, const float* ads, float* ypart,
                              int K, int N, int nb128, int n_row_tiles, int tile, int ks,
                              size_t exp_codes_dw, size_t exp_scales) {
    if constexpr (S > 1) slm_init<S * 16 * sizeof(float)>();
    const int slot = tile / n_row_tiles;
    const int row0 = (tile % n_row_tiles) * 16;
    const int e = eid[slot];
    const uint32_t* wq_e = wq + (size_t)e * exp_codes_dw;
    const uint16_t* wd_e = wd + (size_t)e * exp_scales;
    const int b0 = (int)((int64_t)ks * nb128 / S);
    const int b1 = (int)((int64_t)(ks + 1) * nb128 / S);
    const unsigned wsurf_w = (unsigned)(nb128 * 32) - 1;
    const unsigned wsurf_h = (unsigned)N - 1;
    const unsigned asurf_w = (unsigned)K - 1;
    const unsigned asurf_h = 7;
    simd<float, 16> acc = 0.0f;
    for (int b = b0; b < b1; ++b) {
        simd<uint32_t, 128> w = codes_to_s2<128>(load_2d<uint32_t, 8, 16, 1, true, false>(
            wq_e, wsurf_w, wsurf_h, wsurf_w, b * 8, row0));
        const simd<uint32_t, 16> lane(0, 1);
        const simd<uint32_t, 16> off = (row0 + lane) * (uint32_t)(nb128 * 2) + (uint32_t)(b * 2);
        simd<uint16_t, 16> dbits = gather<uint16_t, 16>(wd_e, off);
        const simd<sycl::half, 16> dh = dbits.template bit_cast_view<sycl::half>();
        const simd<float, 16> dw = convert<float>(dh);
        simd<int, 128> ci = 0;
        for (int c = 0; c < 4; ++c) {
            simd<uint32_t, 64> ad = load_2d<uint32_t, 8, 8, 1, false, false>(
                a8, asurf_w, asurf_h, asurf_w, b * 32 + 8 * c, 0);
            const simd<signed char, 256> am = ad.template bit_cast_view<signed char>();
            simd<uint32_t, 32> bds = w.template select<32, 1>(32 * c);
            const simd<signed char, 128> bm = bds.template bit_cast_view<signed char>();
            ci = xmx::dpas<8, 8, int, int, signed char, signed char, dpas_arg::s2, dpas_arg::s8>(ci, bm, am);
        }
        const float da = ads[b];  // token-0 per-128 activation scale
        const simd<int, 16> cit0 = ci.template select<16, 1>(0);
        acc += convert<float>(cit0) * (dw * da);
    }
    if constexpr (S > 1) {
        slm_block_store<float, 16>((uint32_t)(ks * 16 * sizeof(float)), acc);
        barrier();
        if (ks != 0) return;
        for (int o = 1; o < S; ++o)
            acc += slm_block_load<float, 16>((uint32_t)(o * 16 * sizeof(float)));
    }
    const simd<uint32_t, 16> lane(0, 1);
    const simd<uint32_t, 16> n = lane + (uint32_t)row0;
    const simd_mask<16> ok = n < (uint32_t)N;
    float* base = ypart + (size_t)slot * N * S + ks;
    scatter<float, 16>(base, n * (uint32_t)(S * (int)sizeof(float)), acc, ok);
}

// K split: smallest power of two reaching the thread target, >= 4 groups per
// thread (PR #294 decode target 4096; B50 runs 1024 hw threads)
static inline int int2_pick_split(int n_tiles, int nb_blk, int target = 4096) {
    int split = 1;
    while (split < 16 && n_tiles * split < target && nb_blk >= 4 * split) split *= 2;
    return split;
}

template <dpas_arg PREC, int S>
static void int2_r32_h(handler& h, const uint32_t* wq, const uint16_t* wd, const int32_t* eid,
                       const uint32_t* a8, const float* ads, float* ypart,
                       int K, int N, int nb32, int n_row_tiles, int n_tiles,
                       size_t exp_codes_dw, size_t exp_scales) {
    if constexpr (S > 1) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)n_tiles * S), sycl::range<1>(S)),
                       [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                           r32_thread<PREC, S>(wq, wd, eid, a8, ads, ypart, K, N, nb32, n_row_tiles,
                                               (int)it.get_group(0), (int)it.get_local_id(0),
                                               exp_codes_dw, exp_scales);
                       });
    } else {
        const size_t global = (size_t)(((n_tiles + 15) / 16) * 16);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(16)),
                       [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                           const int tile = (int)it.get_global_id(0);
                           if (tile < n_tiles)
                               r32_thread<PREC, 1>(wq, wd, eid, a8, ads, ypart, K, N, nb32, n_row_tiles,
                                                   tile, 0, exp_codes_dw, exp_scales);
                       });
    }
}

template <dpas_arg PREC>
static void int2_r32_launch(handler& h, const uint32_t* wq, const uint16_t* wd, const int32_t* eid,
                            const uint32_t* a8, const float* ads, float* ypart,
                            int K, int N, int S) {
    const int nb32 = K / 32;
    const int n_row_tiles = N / 16;
    const int n_tiles = 8 * n_row_tiles;
    const size_t exp_codes_dw = (size_t)N * nb32 * ((PREC == dpas_arg::s2) ? 2 : 4);
    const size_t exp_scales = (size_t)N * nb32;
    switch (S) {
        case 1:  int2_r32_h<PREC, 1>(h, wq, wd, eid, a8, ads, ypart, K, N, nb32, n_row_tiles, n_tiles, exp_codes_dw, exp_scales); break;
        case 2:  int2_r32_h<PREC, 2>(h, wq, wd, eid, a8, ads, ypart, K, N, nb32, n_row_tiles, n_tiles, exp_codes_dw, exp_scales); break;
        case 4:  int2_r32_h<PREC, 4>(h, wq, wd, eid, a8, ads, ypart, K, N, nb32, n_row_tiles, n_tiles, exp_codes_dw, exp_scales); break;
        case 8:  int2_r32_h<PREC, 8>(h, wq, wd, eid, a8, ads, ypart, K, N, nb32, n_row_tiles, n_tiles, exp_codes_dw, exp_scales); break;
        default: int2_r32_h<PREC, 16>(h, wq, wd, eid, a8, ads, ypart, K, N, nb32, n_row_tiles, n_tiles, exp_codes_dw, exp_scales); break;
    }
}

template <int S>
static void int2_p128_h(handler& h, const uint32_t* wq, const uint16_t* wd, const int32_t* eid,
                        const uint32_t* a8, const float* ads, float* ypart,
                        int K, int N, int nb128, int n_row_tiles, int n_tiles,
                        size_t exp_codes_dw, size_t exp_scales) {
    if constexpr (S > 1) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)n_tiles * S), sycl::range<1>(S)),
                       [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                           p128_thread<S>(wq, wd, eid, a8, ads, ypart, K, N, nb128, n_row_tiles,
                                          (int)it.get_group(0), (int)it.get_local_id(0),
                                          exp_codes_dw, exp_scales);
                       });
    } else {
        const size_t global = (size_t)(((n_tiles + 15) / 16) * 16);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(16)),
                       [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                           const int tile = (int)it.get_global_id(0);
                           if (tile < n_tiles)
                               p128_thread<1>(wq, wd, eid, a8, ads, ypart, K, N, nb128, n_row_tiles,
                                              tile, 0, exp_codes_dw, exp_scales);
                       });
    }
}

static void int2_p128_launch(handler& h, const uint32_t* wq, const uint16_t* wd, const int32_t* eid,
                             const uint32_t* a8, const float* ads, float* ypart,
                             int K, int N, int S) {
    const int nb128 = K / 128;
    const int n_row_tiles = N / 16;
    const int n_tiles = 8 * n_row_tiles;
    const size_t exp_codes_dw = (size_t)N * nb128 * 8;
    const size_t exp_scales = (size_t)N * nb128;
    switch (S) {
        case 1:  int2_p128_h<1>(h, wq, wd, eid, a8, ads, ypart, K, N, nb128, n_row_tiles, n_tiles, exp_codes_dw, exp_scales); break;
        case 2:  int2_p128_h<2>(h, wq, wd, eid, a8, ads, ypart, K, N, nb128, n_row_tiles, n_tiles, exp_codes_dw, exp_scales); break;
        case 4:  int2_p128_h<4>(h, wq, wd, eid, a8, ads, ypart, K, N, nb128, n_row_tiles, n_tiles, exp_codes_dw, exp_scales); break;
        case 8:  int2_p128_h<8>(h, wq, wd, eid, a8, ads, ypart, K, N, nb128, n_row_tiles, n_tiles, exp_codes_dw, exp_scales); break;
        default: int2_p128_h<16>(h, wq, wd, eid, a8, ads, ypart, K, N, nb128, n_row_tiles, n_tiles, exp_codes_dw, exp_scales); break;
    }
}

}  // namespace int2x

// ============================================================================
// fp16-packed 2-bit lane (2026-12-14, kernel/fp16-packed-2bit): pack 8 2-bit
// values into one fp16 (16-bit) word. The s2-repack layout of the INT2 DPAS
// lane (PR #101) is already that packing (value+1, 2-bit LSB-first, 8 B per
// 32-group = 4 fp16 words), so all three compute routes read the same bytes:
//   (1) int2 DPAS          — int2x::r32 (the precedent arm, re-measured here)
//   (2) ESIMD SIMD16       — below: per-k 2-bit field extraction -> 2-bit
//       signed -> fp16 bits, mingled with the row's per-32 scale (fp32 product
//       RNE'd to fp16 — bit-identical to one fp16 multiply; the product is
//       13-bit exact), widened to fp32, FMA-accumulated against the q8_1-mirror
//       activation widened host-side. lane = output row (16 rows/tile).
//   (3) fp16-mingled DPAS  — below: same unpack + mingle to fp16, placed in
//       the XMX fp16 VNNI layout [K/2][N][2] halves (k-pair interleaved:
//       int32 kp*16+n = even-k bits | odd-k bits << 16), A = 8 token rows x
//       16 k fp16 (row 0 = the RNE-rounded q8_1-mirror activation), fp16 x
//       fp16 -> fp32 DPAS accumulated across all K/16 halves — no per-group
//       rescale: the scale rides in the weight operand (no dequant).
// ============================================================================
namespace fp16x {
using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

// ---- route 2: ESIMD SIMD16 (no DPAS) ----
template <int S>
ESIMD_INLINE void esimd_thread(const uint32_t* wq, const uint16_t* wd, const int32_t* eid,
                               const float* a32, float* ypart,
                               int K, int N, int nb32, int n_row_tiles, int tile, int ks,
                               size_t exp_codes_dw, size_t exp_scales,
                               float* dbg = nullptr, uint32_t* dbg4 = nullptr,
                               float* dbg3 = nullptr) {
    if constexpr (S > 1) slm_init<S * 16 * sizeof(float)>();
    const int slot = tile / n_row_tiles;
    const int row0 = (tile % n_row_tiles) * 16;
    const int e = eid[slot];
    const uint32_t* wq_e = wq + (size_t)e * exp_codes_dw;
    const uint16_t* wd_e = wd + (size_t)e * exp_scales;
    const int b0 = (int)((int64_t)ks * nb32 / S);
    const int b1 = (int)((int64_t)(ks + 1) * nb32 / S);
    const unsigned wsurf_w = (unsigned)(nb32 * 8) - 1;  // compact-code row bytes - 1
    const unsigned wsurf_h = (unsigned)N - 1;
    const simd<uint32_t, 16> lane(0, 1);
    simd<float, 16> acc = 0.0f;
    for (int g = b0; g < b1; ++g) {
        // the row's fp16 group scale (byte-offset gather, the int2x pattern)
        const simd<uint32_t, 16> off = (row0 + lane) * (uint32_t)(nb32 * 2) + (uint32_t)(g * 2);
        simd<uint16_t, 16> dbits = gather<uint16_t, 16>(wd_e, off);
        const simd<sycl::half, 16> sh = dbits.template bit_cast_view<sycl::half>();
        const simd<float, 16> sf = convert<float>(sh);
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {  // the 32-group's two k16 halves
            const int h = g * 2 + hh;    // dword within the row = 16 codes
            // per-row dword gather (row stride nb32*8 B, dword h at byte h*4) —
            // the load_2d DW=1 transposed load misreads some (row, dword) pairs
            // at the 512 B pitch (verified: per-row gather exact, load_2d off)
            const simd<uint32_t, 16> d = gather<uint32_t, 16>(
                wq_e, (row0 + lane) * (uint32_t)(nb32 * 8) + (uint32_t)(h * 4));
            const simd<float, 16> xf = block_load<float, 16>(a32 + h * 16);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const simd<uint32_t, 16> st = (d >> (2 * i)) & 3u;  // per-lane 2-bit field
                const simd<uint32_t, 16> vp = (st + 3u) & 3u;       // value+1 -> 2-bit pattern
                const simd<uint32_t, 16> odd = vp & 1u;
                const simd<uint32_t, 16> neg = vp >> 1;             // 0: {0,1}  1: {2,3}
                // fp16 bits of the 2-bit signed value {0,1,-2,-1}, arithmetically
                // (no int->half conversion): pos = vp*0x3C00 for vp<2;
                // neg = 0xC000 - odd*0x400 for vp>=2 (2 -> 0xC000, 3 -> 0xBC00)
                const simd<uint32_t, 16> vb32 =
                    (vp * 0x3C00u) * (neg ^ 1u) + (0xC000u - odd * 0x400u) * neg;
                // narrow to the 16 half bits (values 0x0000/0x3C00/0xC000/0xBC00 fit);
                // non-const: bit_cast_view is &-qualified, and the half view of a
                // uint32 lane-pair doubles the lane count — narrow first, then cast
                simd<uint16_t, 16> vb = convert<uint16_t>(vb32);
                const simd<sycl::half, 16> vh = vb.template bit_cast_view<sycl::half>();
                const simd<float, 16> wf = convert<float>(vh) * sf;  // mingled product (exact in fp32)
                simd<sycl::half, 16> wh = wf;                        // RNE to fp16 (the mingle rounding)
                acc += convert<float>(wh) * xf[i];                   // fp32 FMA
            }
        }
    }
    if constexpr (S > 1) {
        slm_block_store<float, 16>((uint32_t)(ks * 16 * sizeof(float)), acc);
        barrier();
        if (ks != 0) return;
        for (int o = 1; o < S; ++o)
            acc += slm_block_load<float, 16>((uint32_t)(o * 16 * sizeof(float)));
    }
    const simd<uint32_t, 16> n = lane + (uint32_t)row0;
    const simd_mask<16> ok = n < (uint32_t)N;
    float* base = ypart + (size_t)slot * N * S + ks;
    scatter<float, 16>(base, n * (uint32_t)(S * (int)sizeof(float)), acc, ok);
}

// ---- route 3: fp16-mingled DPAS (fp16 x fp16 -> fp32, no per-group rescale) ----
template <int S>
ESIMD_INLINE void dpas_thread(const uint32_t* wq, const uint16_t* wd, const int32_t* eid,
                              const sycl::half* a16, float* ypart,
                              int K, int N, int nb32, int n_row_tiles, int tile, int ks,
                              size_t exp_codes_dw, size_t exp_scales) {
    if constexpr (S > 1) slm_init<S * 128 * sizeof(float)>();
    const int slot = tile / n_row_tiles;
    const int row0 = (tile % n_row_tiles) * 16;
    const int e = eid[slot];
    const uint32_t* wq_e = wq + (size_t)e * exp_codes_dw;
    const uint16_t* wd_e = wd + (size_t)e * exp_scales;
    const int b0 = (int)((int64_t)ks * nb32 / S);
    const int b1 = (int)((int64_t)(ks + 1) * nb32 / S);
    const unsigned wsurf_w = (unsigned)(nb32 * 8) - 1;
    const unsigned wsurf_h = (unsigned)N - 1;
    const simd<uint32_t, 16> lane(0, 1);
    simd<float, 128> acc = 0.0f;  // C = 8 token rows x 16 output rows (rows 1..7 stay zero)
    for (int g = b0; g < b1; ++g) {
        const simd<uint32_t, 16> off = (row0 + lane) * (uint32_t)(nb32 * 2) + (uint32_t)(g * 2);
        simd<uint16_t, 16> dbits = gather<uint16_t, 16>(wd_e, off);
        const simd<sycl::half, 16> sh = dbits.template bit_cast_view<sycl::half>();
        const simd<float, 16> sf = convert<float>(sh);
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = g * 2 + hh;
            const simd<uint32_t, 16> d = gather<uint32_t, 16>(
                wq_e, (row0 + lane) * (uint32_t)(nb32 * 8) + (uint32_t)(h * 4));
            simd<uint32_t, 128> b32 = 0;                    // VNNI B: [K/2][N][2] halves
            simd<sycl::half, 128> ah = 0.0f;                // A: 8 rows x 16 k (row 0 = token)
            ah.template select<16, 1>(0) = block_load<sycl::half, 16>(a16 + h * 16);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const simd<uint32_t, 16> st = (d >> (2 * i)) & 3u;
                const simd<uint32_t, 16> vp = (st + 3u) & 3u;
                const simd<uint32_t, 16> odd = vp & 1u;
                const simd<uint32_t, 16> neg = vp >> 1;
                const simd<uint32_t, 16> vb32 =
                    (vp * 0x3C00u) * (neg ^ 1u) + (0xC000u - odd * 0x400u) * neg;
                // narrow to the 16 half bits (values 0x0000/0x3C00/0xC000/0xBC00 fit);
                // non-const: bit_cast_view is &-qualified, and the half view of a
                // uint32 lane-pair doubles the lane count — narrow first, then cast
                simd<uint16_t, 16> vb = convert<uint16_t>(vb32);
                const simd<sycl::half, 16> vh = vb.template bit_cast_view<sycl::half>();
                const simd<float, 16> wf = convert<float>(vh) * sf;  // mingled product (exact)
                simd<sycl::half, 16> wh = wf;                        // RNE to fp16
                const simd<uint16_t, 16> wb = wh.template bit_cast_view<uint16_t>();
                const simd<uint32_t, 16> wu = convert<uint32_t>(wb); // zero-extended half bits
                if (i & 1) {  // odd k: high half of the pair's int32
                    const simd<uint32_t, 16> cur = b32.template select<16, 1>((i >> 1) * 16);
                    b32.template select<16, 1>((i >> 1) * 16) = cur | (wu << 16);
                } else {
                    b32.template select<16, 1>((i >> 1) * 16) = wu;
                }
            }
            const simd<sycl::half, 256> bh = b32.template bit_cast_view<sycl::half>();  // materialized: dpas takes simd, not simd_view
            acc = xmx::dpas<8, 8, float, float>(acc, bh, ah);
        }
    }
    if constexpr (S > 1) {
        slm_block_store<float, 128>((uint32_t)(ks * 128 * sizeof(float)), acc);
        barrier();
        if (ks != 0) return;
        for (int o = 1; o < S; ++o)
            acc += slm_block_load<float, 128>((uint32_t)(o * 128 * sizeof(float)));
    }
    const simd<float, 16> cit0 = acc.template select<16, 1>(0);  // row 0 = the 16 outputs
    const simd<uint32_t, 16> n = lane + (uint32_t)row0;
    const simd_mask<16> ok = n < (uint32_t)N;
    float* base = ypart + (size_t)slot * N * S + ks;
    scatter<float, 16>(base, n * (uint32_t)(S * (int)sizeof(float)), cit0, ok);
}

template <int S>
static void esimd_h(handler& h, const uint32_t* wq, const uint16_t* wd, const int32_t* eid,
                    const float* a32, float* ypart, int K, int N, int nb32, int n_row_tiles,
                    int n_tiles, size_t exp_codes_dw, size_t exp_scales,
                    float* dbg = nullptr, uint32_t* dbg4 = nullptr,
                    float* dbg3 = nullptr) {
    if constexpr (S > 1) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)n_tiles * S), sycl::range<1>(S)),
                       [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                           esimd_thread<S>(wq, wd, eid, a32, ypart, K, N, nb32, n_row_tiles,
                                           (int)it.get_group(0), (int)it.get_local_id(0),
                                           exp_codes_dw, exp_scales, dbg, dbg4, dbg3);
                       });
    } else {
        const size_t global = (size_t)(((n_tiles + 15) / 16) * 16);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(16)),
                       [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                           const int tile = (int)it.get_global_id(0);
                           if (tile < n_tiles)
                               esimd_thread<1>(wq, wd, eid, a32, ypart, K, N, nb32, n_row_tiles,
                                               tile, 0, exp_codes_dw, exp_scales, dbg, dbg4, dbg3);
                       });
    }
}

static void esimd_launch(handler& h, const uint32_t* wq, const uint16_t* wd, const int32_t* eid,
                         const float* a32, float* ypart, int K, int N, int S,
                         float* dbg = nullptr, uint32_t* dbg4 = nullptr,
                         float* dbg3 = nullptr) {
    const int nb32 = K / 32;
    const int n_row_tiles = N / 16;
    const int n_tiles = 8 * n_row_tiles;
    const size_t exp_codes_dw = (size_t)N * nb32 * 2;
    const size_t exp_scales = (size_t)N * nb32;
    switch (S) {
        case 1:  esimd_h<1>(h, wq, wd, eid, a32, ypart, K, N, nb32, n_row_tiles, n_tiles, exp_codes_dw, exp_scales, dbg, dbg4, dbg3); break;
        case 2:  esimd_h<2>(h, wq, wd, eid, a32, ypart, K, N, nb32, n_row_tiles, n_tiles, exp_codes_dw, exp_scales, dbg, dbg4, dbg3); break;
        case 4:  esimd_h<4>(h, wq, wd, eid, a32, ypart, K, N, nb32, n_row_tiles, n_tiles, exp_codes_dw, exp_scales, dbg, dbg4, dbg3); break;
        case 8:  esimd_h<8>(h, wq, wd, eid, a32, ypart, K, N, nb32, n_row_tiles, n_tiles, exp_codes_dw, exp_scales, dbg, dbg4, dbg3); break;
        default: esimd_h<16>(h, wq, wd, eid, a32, ypart, K, N, nb32, n_row_tiles, n_tiles, exp_codes_dw, exp_scales, dbg, dbg4, dbg3); break;
    }
}

template <int S>
static void dpas_h(handler& h, const uint32_t* wq, const uint16_t* wd, const int32_t* eid,
                   const sycl::half* a16, float* ypart, int K, int N, int nb32, int n_row_tiles,
                   int n_tiles, size_t exp_codes_dw, size_t exp_scales) {
    if constexpr (S > 1) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)n_tiles * S), sycl::range<1>(S)),
                       [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                           dpas_thread<S>(wq, wd, eid, a16, ypart, K, N, nb32, n_row_tiles,
                                          (int)it.get_group(0), (int)it.get_local_id(0),
                                          exp_codes_dw, exp_scales);
                       });
    } else {
        const size_t global = (size_t)(((n_tiles + 15) / 16) * 16);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(16)),
                       [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                           const int tile = (int)it.get_global_id(0);
                           if (tile < n_tiles)
                               dpas_thread<1>(wq, wd, eid, a16, ypart, K, N, nb32, n_row_tiles,
                                              tile, 0, exp_codes_dw, exp_scales);
                       });
    }
}

static void dpas_launch(handler& h, const uint32_t* wq, const uint16_t* wd, const int32_t* eid,
                        const sycl::half* a16, float* ypart, int K, int N, int S) {
    const int nb32 = K / 32;
    const int n_row_tiles = N / 16;
    const int n_tiles = 8 * n_row_tiles;
    const size_t exp_codes_dw = (size_t)N * nb32 * 2;
    const size_t exp_scales = (size_t)N * nb32;
    switch (S) {
        case 1:  dpas_h<1>(h, wq, wd, eid, a16, ypart, K, N, nb32, n_row_tiles, n_tiles, exp_codes_dw, exp_scales); break;
        case 2:  dpas_h<2>(h, wq, wd, eid, a16, ypart, K, N, nb32, n_row_tiles, n_tiles, exp_codes_dw, exp_scales); break;
        case 4:  dpas_h<4>(h, wq, wd, eid, a16, ypart, K, N, nb32, n_row_tiles, n_tiles, exp_codes_dw, exp_scales); break;
        case 8:  dpas_h<8>(h, wq, wd, eid, a16, ypart, K, N, nb32, n_row_tiles, n_tiles, exp_codes_dw, exp_scales); break;
        default: dpas_h<16>(h, wq, wd, eid, a16, ypart, K, N, nb32, n_row_tiles, n_tiles, exp_codes_dw, exp_scales); break;
    }
}

}  // namespace fp16x
#endif  // __INTEL_LLVM_COMPILER

// ============================================================================
// Host: shape registry (docs/MODEL.md tensor inventory, decode GEMV shapes)
// ============================================================================
struct ShapeDef {
    std::string name;
    int K, N;
    qbb::Fmt fmt;
    int per_token;       // instances per token (byte accounting)
    std::string role;    // model role note
    bool expert;         // routed-expert shape (gather/fused variants apply)
};

static std::vector<ShapeDef> shape_registry() {
    using namespace qbb;
    return {
        // (a) routed experts — dominant decode cost; top-8 of 256, x41 layers
        {"expert_gate_iq2xxs", 2048, 512, FMT_IQ2_XXS, 8, "ffn_gate_exps [2048,512]x256 x41L", true},
        {"expert_up_iq2xxs",   2048, 512, FMT_IQ2_XXS, 8, "ffn_up_exps [2048,512]x256 x41L", true},
        {"expert_down_iq2xs",   512, 2048, FMT_IQ2_XS,  8, "ffn_down_exps [512,2048]x256 x41L", true},
        // (b) shared expert — Q8_0, x41 layers
        {"shared_gu_q80",      2048,  512, FMT_Q8_0, 2, "ffn_gate/up_shexp [2048,512] x41L (gate+up)", false},
        {"shared_down_q80",     512, 2048, FMT_Q8_0, 1, "ffn_down_shexp [512,2048] x41L", false},
        // (c) projections
        {"hc_up_q4k",           256, 8192, FMT_Q4_K, 2, "hc_*_up [256,8192] x2/L x41L", false},
        {"hc_down_inject_q80", 8192,  260, FMT_Q8_0, 2, "hc_*_down_inject [8192,260] x2/L x41L", false},
        {"ssm_out_q6k",        4096, 2048, FMT_Q6_K, 1, "ssm_out [4096,2048] x30 (SSM layers)", false},
        {"attn_out_q6k",       4096, 2048, FMT_Q6_K, 1, "attn_output [4096,2048] x11 (same dims as ssm_out)", false},
        {"qkv_gate_q4k",       2048, 12288, FMT_Q4_K, 1, "attn_qkv_gate [2048,12288] x30 (SSM layers)", false},
        {"attn_q_q6k",         2048, 8192, FMT_Q6_K, 1, "attn_q [2048,8192] x11", false},
        {"attn_kv_q6k",        2048,  512, FMT_Q6_K, 2, "attn_k/v [2048,512] x2/L x11", false},
        {"router_f32",         2048,  256, FMT_FP32, 1, "ffn_gate_inp [2048,256] F32 x41", false},
        // (d) logits head
        {"logits_q5k",         2048, 248320, FMT_Q5_K, 1, "output.weight [2048,248320] Q5_K", false},
        // (e) tier-A comparison rows (Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3: experts IQ3_S,
        //     shared/attn/ssm Q5_K — dims assumed same family; stream/ceil only)
        {"expert_gate_iq3s",   2048, 512, FMT_IQ3_S, 8, "TIER-A ffn_gate_exps IQ3_S [2048,512] (dims assumed)", false},
        {"expert_up_iq3s",     2048, 512, FMT_IQ3_S, 8, "TIER-A ffn_up_exps IQ3_S [2048,512] (dims assumed)", false},
        {"expert_down_iq3s",    512, 2048, FMT_IQ3_S, 8, "TIER-A ffn_down_exps IQ3_S [512,2048] (dims assumed)", false},
        {"shared_gu_q5k",      2048, 512, FMT_Q5_K, 2, "TIER-A ffn_gate/up_shexp Q5_K (vs shared_gu_q80)", false},
        {"ssm_out_q5k",        4096, 2048, FMT_Q5_K, 1, "TIER-A ssm_out Q5_K (vs ssm_out_q6k)", false},
    };
}

// ============================================================================
// Host: synthetic packers (format-valid random values; deterministic seeds)
// ============================================================================
static uint16_t rand_f16_normal(std::mt19937& rng) {
    // normal-range fp16: exp in {12,13,14} => |d| in [0.125, 1.0), random sign/mantissa
    std::uniform_int_distribution<int> e(12, 14), m(0, 1023), sg(0, 1);
    return (uint16_t)((sg(rng) << 15) | (e(rng) << 10) | m(rng));
}

static void pack_matrix(qbb::Fmt fmt, uint8_t* W, int K, int N, std::mt19937& rng) {
    const auto meta = qbb::fmt_meta(fmt);
    const int nb = K / meta.blk_elems;  // blocks per row
    std::uniform_int_distribution<uint32_t> r32(0, 0xFFFFFFFFu);
    for (int n = 0; n < N; ++n) {
        uint8_t* row = W + (size_t)n * row_bytes_of(fmt, K);
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = row + (size_t)b * meta.blk_bytes;
            switch (fmt) {
                case qbb::FMT_Q8_0: {
                    auto* B = (qbb::block_q8_0*)blk;
                    B->d = rand_f16_normal(rng);
                    for (int l = 0; l < 32; ++l) B->qs[l] = (int8_t)(r32(rng) & 0xFF);
                    break;
                }
                case qbb::FMT_Q4_K: {
                    auto* B = (qbb::block_q4_K*)blk;
                    B->dm[0] = rand_f16_normal(rng);
                    B->dm[1] = rand_f16_normal(rng);
                    for (int l = 0; l < 12; ++l) B->scales[l] = (uint8_t)(r32(rng) & 0xFF);
                    for (int l = 0; l < 128; ++l) B->qs[l] = (uint8_t)(r32(rng) & 0xFF);
                    break;
                }
                case qbb::FMT_Q5_K: {
                    auto* B = (qbb::block_q5_K*)blk;
                    B->dm[0] = rand_f16_normal(rng);
                    B->dm[1] = rand_f16_normal(rng);
                    for (int l = 0; l < 12; ++l) B->scales[l] = (uint8_t)(r32(rng) & 0xFF);
                    for (int l = 0; l < 32; ++l) B->qh[l] = (uint8_t)(r32(rng) & 0xFF);
                    for (int l = 0; l < 128; ++l) B->qs[l] = (uint8_t)(r32(rng) & 0xFF);
                    break;
                }
                case qbb::FMT_Q6_K: {
                    auto* B = (qbb::block_q6_K*)blk;
                    B->d = rand_f16_normal(rng);
                    for (int l = 0; l < 128; ++l) B->ql[l] = (uint8_t)(r32(rng) & 0xFF);
                    for (int l = 0; l < 64; ++l) B->qh[l] = (uint8_t)(r32(rng) & 0xFF);
                    for (int l = 0; l < 16; ++l) B->scales[l] = (int8_t)(r32(rng) & 0x7F);
                    break;
                }
                case qbb::FMT_IQ2_XXS: {
                    auto* B = (qbb::block_iq2_xxs*)blk;
                    B->d = rand_f16_normal(rng);
                    for (int l = 0; l < 32; ++l) B->qs[l] = (uint16_t)(r32(rng) & 0xFFFF);
                    break;
                }
                case qbb::FMT_IQ2_XS: {
                    auto* B = (qbb::block_iq2_xs*)blk;
                    B->d = rand_f16_normal(rng);
                    for (int l = 0; l < 32; ++l) B->qs[l] = (uint16_t)(r32(rng) & 0xFFFF);
                    for (int l = 0; l < 8; ++l) B->scales[l] = (uint8_t)(r32(rng) & 0xFF);
                    break;
                }
                case qbb::FMT_IQ3_S: {
                    auto* B = (qbb::block_iq3_s*)blk;
                    B->d = rand_f16_normal(rng);
                    for (int l = 0; l < 64; ++l) B->qs[l] = (uint8_t)(r32(rng) & 0xFF);
                    for (int l = 0; l < 8; ++l) B->qh[l] = (uint8_t)(r32(rng) & 0xFF);
                    for (int l = 0; l < 32; ++l) B->signs[l] = (uint8_t)(r32(rng) & 0xFF);
                    for (int l = 0; l < 4; ++l) B->scales[l] = (uint8_t)(r32(rng) & 0xFF);
                    break;
                }
                case qbb::FMT_FP32: {
                    float* F = (float*)blk;
                    for (int l = 0; l < 256; ++l) {
                        uint32_t u = r32(rng);
                        float f = (float)(int32_t)u * (1.0f / 2147483648.0f) - 0.5f;
                        F[l] = f * 0.1f;
                    }
                    break;
                }
            }
        }
    }
}

// ============================================================================
// Host: CPU reference (exact dequant, double accumulation)
// ============================================================================
static void ref_dequant_row(qbb::Fmt fmt, const uint8_t* row, float* y, int K) {
    const auto meta = qbb::fmt_meta(fmt);
    const int nb = K / meta.blk_elems;
    if (fmt == qbb::FMT_FP32) { memcpy(y, row, (size_t)K * 4); return; }
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t)b * meta.blk_bytes;
        float* out = y + (size_t)b * meta.blk_elems;  // Q8_0: 32/block; K-variants+IQ2/IQ3: 256
        switch (fmt) {
            case qbb::FMT_Q8_0: {
                auto* B = (const qbb::block_q8_0*)blk;
                float d = qbb::f16_to_f32(B->d);
                for (int l = 0; l < 32; ++l) out[l] = d * (float)B->qs[l];
                break;
            }
            case qbb::FMT_Q4_K: {
                auto* B = (const qbb::block_q4_K*)blk;
                float d = qbb::f16_to_f32(B->dm[0]), mn = qbb::f16_to_f32(B->dm[1]);
                const uint8_t* q = B->qs;   // advances per 64-elem group (ggml semantics)
                int is = 0;
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc, m;
                    qbb::get_scale_min_k4(is, B->scales, &sc, &m);
                    float d1 = d * (float)sc, f1 = mn * (float)m;
                    qbb::get_scale_min_k4(is + 1, B->scales, &sc, &m);
                    float d2 = d * (float)sc, f2 = mn * (float)m;
                    float* oj = out + 64 * j;   // group j outputs at 64j..
                    for (int l = 0; l < 32; ++l) oj[l] = d1 * (float)(q[l] & 0xF) - f1;
                    for (int l = 0; l < 32; ++l) oj[32 + l] = d2 * (float)(q[l] >> 4) - f2;
                    q += 32; is += 2;
                }
                break;
            }
            case qbb::FMT_Q5_K: {
                auto* B = (const qbb::block_q5_K*)blk;
                float d = qbb::f16_to_f32(B->dm[0]), mn = qbb::f16_to_f32(B->dm[1]);
                const uint8_t* ql = B->qs;  // advance per group (ggml semantics)
                const uint8_t* qh = B->qh;
                int is = 0; uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc, m;
                    qbb::get_scale_min_k4(is, B->scales, &sc, &m);
                    float d1 = d * (float)sc, f1 = mn * (float)m;
                    qbb::get_scale_min_k4(is + 1, B->scales, &sc, &m);
                    float d2 = d * (float)sc, f2 = mn * (float)m;
                    float* oj = out + 64 * j;   // group j outputs at 64j..
                    for (int l = 0; l < 32; ++l)
                        oj[l] = d1 * (float)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - f1;
                    for (int l = 0; l < 32; ++l)
                        oj[32 + l] = d2 * (float)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - f2;
                    ql += 32; is += 2; u1 <<= 2; u2 <<= 2;  // qh does NOT advance (ggml semantics)
                }
                break;
            }
            case qbb::FMT_Q6_K: {
                auto* B = (const qbb::block_q6_K*)blk;
                float d = qbb::f16_to_f32(B->d);
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* ql = B->ql + 64 * n;
                    const uint8_t* qh = B->qh + 32 * n;
                    const int8_t* sc = B->scales + 8 * n;
                    float* o = out + 128 * n;
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        o[l]      = d * (float)sc[is + 0] * (float)q1;
                        o[l + 32] = d * (float)sc[is + 2] * (float)q2;
                        o[l + 64] = d * (float)sc[is + 4] * (float)q3;
                        o[l + 96] = d * (float)sc[is + 6] * (float)q4;
                    }
                }
                break;
            }
            case qbb::FMT_IQ2_XXS: {
                auto* B = (const qbb::block_iq2_xxs*)blk;
                float d = qbb::f16_to_f32(B->d);
                uint32_t aux32[2];
                const uint8_t* aux8 = (const uint8_t*)aux32;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    memcpy(aux32, B->qs + 4 * ib32, 8);
                    float db = d * (0.5f + (float)(aux32[1] >> 28)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* grid = (const uint8_t*)(::iq2xxs_grid + aux8[l]);
                        uint8_t signs = ::ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127];
                        for (int j = 0; j < 8; ++j)
                            out[32 * ib32 + 8 * l + j] =
                                db * (float)grid[j] * ((signs & ::kmask_iq2xs[j]) ? -1.f : 1.f);
                    }
                }
                break;
            }
            case qbb::FMT_IQ2_XS: {
                auto* B = (const qbb::block_iq2_xs*)blk;
                float d = qbb::f16_to_f32(B->d);
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    float db[2];
                    db[0] = d * (0.5f + (float)(B->scales[ib32] & 0xF)) * 0.25f;
                    db[1] = d * (0.5f + (float)(B->scales[ib32] >> 4)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        uint16_t v = B->qs[4 * ib32 + l];
                        const uint8_t* grid = (const uint8_t*)(::iq2xs_grid + (v & 511));
                        uint8_t signs = ::ksigns_iq2xs[v >> 9];
                        for (int j = 0; j < 8; ++j)
                            out[32 * ib32 + 8 * l + j] =
                                db[l / 2] * (float)grid[j] * ((signs & ::kmask_iq2xs[j]) ? -1.f : 1.f);
                    }
                }
                break;
            }
            case qbb::FMT_IQ3_S: {
                auto* B = (const qbb::block_iq3_s*)blk;
                float d = qbb::f16_to_f32(B->d);
                const uint8_t* qs = B->qs;
                const uint8_t* qh = B->qh;
                const uint8_t* signs = B->signs;
                for (int t = 0; t < 4; ++t) {
                    float db[2];
                    db[0] = d * (1.f + 2.f * (float)(B->scales[t] & 0xf));
                    db[1] = d * (1.f + 2.f * (float)(B->scales[t] >> 4));
                    for (int half = 0; half < 2; ++half) {
                        const uint8_t* qs_h = qs + 16 * t + 8 * half;
                        const uint8_t qhb = qh[2 * t + half];
                        const uint8_t* sg_h = signs + 8 * t + 4 * half;
                        float* o = out + 64 * t + 32 * half;
                        for (int l = 0; l < 4; ++l) {
                            uint32_t i1 = qs_h[2 * l] | ((qhb << (8 - 2 * l)) & 256);
                            uint32_t i2 = qs_h[2 * l + 1] | ((qhb << (7 - 2 * l)) & 256);
                            const uint8_t* g1 = (const uint8_t*)(::iq3s_grid + i1);
                            const uint8_t* g2 = (const uint8_t*)(::iq3s_grid + i2);
                            for (int j = 0; j < 4; ++j) {
                                o[8 * l + j]     = db[half] * (float)g1[j] * ((sg_h[l] & ::kmask_iq2xs[j]) ? -1.f : 1.f);
                                o[8 * l + 4 + j] = db[half] * (float)g2[j] * ((sg_h[l] & ::kmask_iq2xs[j + 4]) ? -1.f : 1.f);
                            }
                        }
                    }
                }
                break;
            }
            default: break;
        }
    }
}

static void ref_gemv_all(qbb::Fmt fmt, const uint8_t* W, const float* x, float* y, int K, int N) {
    std::vector<float> row(K);
    for (int n = 0; n < N; ++n) {
        ref_dequant_row(fmt, W + (size_t)n * row_bytes_of(fmt, K), row.data(), K);
        double a = 0;
        for (int k = 0; k < K; ++k) a += (double)row[k] * (double)x[k];
        y[n] = (float)a;
    }
}

// ---- F-EP2-A host helpers (D2): fp16-RNE codec + q8_1 activation mirror ----
// fp32 -> fp16 round-to-nearest-even. The production q8_1 pre-kernel stores
// ds as sycl::half (RNE) and the dot promotes it to float; the lab's existing
// f32_to_f16 is round-up-on-sticky (synthetic-weight use only) — NOT used for
// activations (IMPL-LOG D2).
static inline uint16_t fep2_f32_to_f16_rne(float f) {
    uint32_t bits;
    __builtin_memcpy(&bits, &f, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int e32 = (int32_t)((bits >> 23) & 0xFFu);
    const uint32_t man = bits & 0x7FFFFFu;
    if (e32 == 0xFF)  // inf / nan
        return (uint16_t)(sign | 0x7C00u | (man ? ((man >> 13) | 1u) : 0u));
    int e16 = e32 - 112;  // fp16 biased exponent = fp32 exp - 127 + 15
    if (e16 >= 0x1F) return (uint16_t)(sign | 0x7C00u);  // overflow -> inf
    if (e16 >= 1) {  // normal result
        const uint32_t rem = man & 0x1FFFu;
        uint32_t m16 = man >> 13;
        if (rem > 0x1000u || (rem == 0x1000u && (m16 & 1u))) ++m16;  // RNE
        if (m16 == 0x400u) {  // mantissa carry
            m16 = 0;
            ++e16;
            if (e16 >= 0x1F) return (uint16_t)(sign | 0x7C00u);
        }
        return (uint16_t)(sign | ((uint32_t)e16 << 10) | m16);
    }
    // e16 <= 0: fp16 subnormal (or underflow). shift = 14 - e16 >= 14.
    const uint32_t m24 = man | 0x800000u;
    const int shift = 14 - e16;
    if (shift >= 32) return (uint16_t)sign;  // underflow to zero (m24 < 2^24, tie class unreachable)
    uint32_t m16 = m24 >> shift;
    const uint32_t rem = m24 & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (m16 & 1u))) ++m16;  // RNE; m16 == 0x400 carries into the exp field = min normal (correct)
    return (uint16_t)(sign | m16);
}

static inline float fep2_f32_to_f16_rne_as_f32(float f) {
    return qbb::f16_to_f32(fep2_f32_to_f16_rne(f));
}

struct q81_act { std::vector<int8_t> qs; std::vector<float> ds; };  // per-32 q8_1 mirror

// Mirror of quantize_row_q8_1_sycl / quantize_q8_1_impl (quantize.hpp:24-56,
// engine tree 848682f12): per-32 amax -> d = amax/127 (fp32; the quantize
// divide uses the fp32 d) -> qs = round(x/d) (round-half-away: lround ==
// sycl::round) -> stored ds = fp16-RNE(d) (production stores sycl::half; the
// dot promotes to float). amax == 0 -> d_stored = 0, qs = 0 (production:
// d = 1 for the divide, 0 stored — all-zero block). sum (ds[1]) is unused by
// the dot and not mirrored.
static void quantize_q81_mirror(const float* x, int K, q81_act& out) {
    const int nb = K / 32;
    out.qs.assign(K, 0);
    out.ds.assign(nb, 0.f);
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + 32 * b;
        float amax = 0.f;
        for (int l = 0; l < 32; ++l) amax = std::max(amax, std::fabs(xb[l]));
        const float d = (amax == 0.f) ? 1.f : amax / 127.f;
        out.ds[b] = (amax == 0.f) ? 0.f : fep2_f32_to_f16_rne_as_f32(d);
        for (int l = 0; l < 32; ++l) out.qs[32 * b + l] = (int8_t)std::lround(xb[l] / d);
    }
}

// ============================================================================
// INT2 DPAS expert lane (2026-12-13): host repack + synthetic PQ2_0 packer.
// Layout question (a) vs (b): (a) repack the IQ2_XXS/IQ2_XS codebook weights
// into a packed 2-bit DPAS layout — 4-level s2 {−2,−1,0,1} × per-32 scale
// (lossy vs the {±8,±25,±43} codebook; the error is measured, not assumed);
// (a') s4 near-lossless variant: codebook magnitudes {8,25,43} -> s4 {1,3,5}
// (ratios 8:25:43 ≈ 1:3.125:5.375 vs 1:3:5, ≤ ~7% per-weight), per-group
// least-squares scale; (b) PQ2_0-native synthetic weights (uniform 2-bit,
// per-128 scale — the PR #294 / Ternary Bonsai layout, 34 B per 128 = 2.125
// bpw). s2 stored = (value+1) & 3, LSB-first per 2-bit field: as a
// little-endian dword this is already the DPAS 2-bit operand packing (PR
// #294); the kernel recovers s2 with the borrow-free per-field subtract-1.
// s4 stored = signed 4-bit two's complement, 2 per byte (low nibble = lower k).
// ============================================================================
struct repack_2bit {
    std::vector<uint8_t>  codes;   // SoA per row: nb groups × bytes_per_group
    std::vector<uint16_t> scales;  // [row][group] fp16 (RNE)
};

// (a) per-32-group best-fit: levels {−2,−1,0,1}×s; search s over a small
// candidate grid (scale-relative to max|v|), nearest-level assignment, SSE.
static float repack_s2_bestfit(const float* v, int32_t c[32]) {
    float m = 0.f;
    for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(v[i]));
    if (m == 0.f) { for (int i = 0; i < 32; ++i) c[i] = 0; return 0.f; }
    const float cands[5] = { m / 4.f, m / 3.f, m / 2.f, 2.f * m / 3.f, m };
    float best_s = cands[0];
    double best_sse = -1;
    for (int ci = 0; ci < 5; ++ci) {
        const float s = cands[ci];
        double sse = 0;
        for (int i = 0; i < 32; ++i) {
            int cc = (int)std::lround(v[i] / s);
            cc = std::max(-2, std::min(1, cc));
            sse += (double)(v[i] - (float)cc * s) * (double)(v[i] - (float)cc * s);
        }
        if (best_sse < 0 || sse < best_sse) { best_sse = sse; best_s = s; }
    }
    for (int i = 0; i < 32; ++i) {
        int cc = (int)std::lround(v[i] / best_s);
        c[i] = std::max(-2, std::min(1, cc));
    }
    return best_s;
}

// (a) repack one expert matrix (IQ2_XXS/IQ2_XS source) -> s2 codes + fp16
// scales, written at the expert slot (codes: N×nb32×8 B; scales: N×nb32 fp16).
static void repack_iq2_s2(qbb::Fmt fmt, const uint8_t* W, int K, int N,
                          uint8_t* codes_dst, uint16_t* scales_dst) {
    const int nb32 = K / 32;
    std::vector<float> scratch(K);
    int32_t c[32];
    for (int r = 0; r < N; ++r) {
        ref_dequant_row(fmt, W + (size_t)r * row_bytes_of(fmt, K), scratch.data(), K);
        for (int g = 0; g < nb32; ++g) {
            const float s = repack_s2_bestfit(scratch.data() + 32 * g, c);
            scales_dst[(size_t)r * nb32 + g] = fep2_f32_to_f16_rne(s);
            uint8_t* cp = codes_dst + ((size_t)r * nb32 + g) * 8;
            for (int i = 0; i < 32; ++i)
                cp[i >> 2] |= (uint8_t)(((uint32_t)(c[i] + 1) & 3u) << (2 * (i & 3)));
        }
    }
}

// (a') s4 repack: codebook magnitude {8,25,43} -> s4 {1,3,5} (normalized
// thresholds, db-invariant), per-group least-squares scale sum(v·c)/sum(c²).
static void repack_iq2_s4(qbb::Fmt fmt, const uint8_t* W, int K, int N,
                          uint8_t* codes_dst, uint16_t* scales_dst) {
    const int nb32 = K / 32;
    std::vector<float> scratch(K);
    for (int r = 0; r < N; ++r) {
        ref_dequant_row(fmt, W + (size_t)r * row_bytes_of(fmt, K), scratch.data(), K);
        for (int g = 0; g < nb32; ++g) {
            const float* v = scratch.data() + 32 * g;
            float mx = 0.f;
            for (int i = 0; i < 32; ++i) mx = std::max(mx, std::fabs(v[i]));
            int32_t c[32];
            double num = 0, den = 0;
            for (int i = 0; i < 32; ++i) {
                const float t = (mx > 0.f) ? std::fabs(v[i]) / mx : 0.f;
                const int mag = (t < 0.38f) ? 1 : (t < 0.79f) ? 3 : 5;  // 8:25:43 ≈ 0.19:0.58:1
                c[i] = (v[i] < 0.f) ? -mag : mag;
                num += (double)v[i] * c[i];
                den += (double)c[i] * c[i];
            }
            const float s = (den > 0) ? (float)(num / den) : 0.f;
            scales_dst[(size_t)r * nb32 + g] = fep2_f32_to_f16_rne(s);
            uint8_t* cp = codes_dst + ((size_t)r * nb32 + g) * 16;
            for (int i = 0; i < 32; i += 2)
                cp[i >> 1] = (uint8_t)((c[i] & 0xF) | ((c[i + 1] & 0xF) << 4));
        }
    }
}

// repack fidelity: repacked (fp16 scale × code) vs ORIGINAL dequant, sampled
// rows (~16). bpg = 8 (s2) or 16 (s4).
static void repack_err(qbb::Fmt fmt, const uint8_t* W, const repack_2bit& rp, int K, int N,
                       int bpg, double& max_rel, double& mean_rel) {
    const int nb32 = K / 32;
    std::vector<float> scratch(K);
    double max_r = 0, sum_r = 0;
    long cnt = 0;
    const int step = std::max(1, N / 16);
    for (int r = 0; r < N; r += step) {
        ref_dequant_row(fmt, W + (size_t)r * row_bytes_of(fmt, K), scratch.data(), K);
        for (int g = 0; g < nb32; ++g) {
            const float s = qbb::f16_to_f32(rp.scales[(size_t)r * nb32 + g]);
            const uint8_t* cp = rp.codes.data() + ((size_t)r * nb32 + g) * bpg;
            for (int i = 0; i < 32; ++i) {
                float v_rep;
                if (bpg == 8) {
                    const int st = (cp[i >> 2] >> (2 * (i & 3))) & 3;
                    const int val = (st == 3) ? -2 : st - 1;  // stored -> s2
                    v_rep = s * (float)val;
                } else {
                    const int nib = (cp[i >> 1] >> (4 * (i & 1))) & 0xF;
                    const int val = (nib & 8) ? nib - 16 : nib;  // signed 4-bit
                    v_rep = s * (float)val;
                }
                const float v0 = scratch[32 * g + i];
                if (std::fabs(v0) > 1e-9f) {
                    const double rel = std::fabs((double)v0 - (double)v_rep) / (double)std::fabs(v0);
                    max_r = std::max(max_r, rel);
                    sum_r += rel;
                    ++cnt;
                }
            }
        }
    }
    max_rel = max_r;
    mean_rel = cnt ? sum_r / (double)cnt : 0;
}

// (b) PQ2_0-native synthetic weights: uniform 2-bit values {−2,−1,0,1}
// (stored = value+1), fp16 scale per 128 (normal-range, like pack_matrix).
static void pack_pq2_0(int K, int N, repack_2bit& out, std::mt19937& rng) {
    const int nb128 = K / 128;
    out.codes.assign((size_t)N * nb128 * 32, 0);
    out.scales.assign((size_t)N * nb128, 0);
    std::uniform_int_distribution<int> uv(-2, 1);
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < nb128; ++b) {
            out.scales[(size_t)r * nb128 + b] = rand_f16_normal(rng);
            uint8_t* cp = out.codes.data() + ((size_t)r * nb128 + b) * 32;
            for (int i = 0; i < 128; ++i)
                cp[i >> 2] |= (uint8_t)(((uint32_t)(uv(rng) + 1) & 3u) << (2 * (i & 3)));
        }
    }
}

// per-128 activation quantization (PR #294: int8, one fp32 scale per 128).
struct p128_act { std::vector<int8_t> qs; std::vector<float> ds; };
static void quantize_p128(const float* x, int K, p128_act& out) {
    const int nb = K / 128;
    out.qs.assign(K, 0);
    out.ds.assign(nb, 0.f);
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + 128 * b;
        float amax = 0.f;
        for (int l = 0; l < 128; ++l) amax = std::max(amax, std::fabs(xb[l]));
        const float d = (amax == 0.f) ? 1.f : amax / 127.f;
        out.ds[b] = d;
        for (int l = 0; l < 128; ++l) out.qs[128 * b + l] = (int8_t)std::lround(xb[l] / d);
    }
}

// ============================================================================
// Kernel launchers
// ============================================================================
static inline int64_t pad_to(int64_t n, int b) { return ((n + b - 1) / b) * b; }

static inline int pick_split(int N, int nblk, int target_wi = 16384) {
    if ((int64_t)N >= target_wi) return 1;
    int best = 1;
    for (int s = 2; s <= 64; s <<= 1)
        if (nblk % s == 0 && (int64_t)N * s <= target_wi * 2) best = s;
    return best;
}

// ---- handler-based launches (no internal waits; queue wrappers for checks) ----

template <bool DEQ, qbb::Fmt F>
static void gemv_stream_h(handler& h, const uint8_t* W, const float* x, float* y, float* ypart,
                          int K, int N, int split) {
    const int nblk = nblk_of_shape(F, K);
    const int rb = (int)row_bytes_of(F, K);
    const int bb = qbb::fmt_meta(F).blk_bytes;
    const int ksplit = K / split;
    const int nbs = nblk / split;
    const int total = N * split;
    const int blk = 128;
    h.parallel_for(nd_range<1>(pad_to(total, blk), blk), [=](nd_item<1> it) {
        int gid = it.get_global_id(0);
        if (gid >= total) return;
        int n = gid / split, s = gid % split;
        const uint8_t* row = W + (size_t)n * rb + (size_t)s * nbs * bb;
        float acc = 0.f;
        dev::row_dispatch<DEQ, F>(row, x + (size_t)s * ksplit, nbs, acc);
        if (split == 1) y[n] = acc;
        else ypart[(size_t)n * split + s] = acc;
    });
}

// split-K reduce: separate command group (SYCL: one action per command group)
static void reduce_kernel_h(handler& h, const float* ypart, float* y, int N, int split) {
    const int blk = 128;
    h.parallel_for(nd_range<1>(pad_to(N, blk), blk), [=](nd_item<1> it) {
        int n = it.get_global_id(0);
        if (n >= N) return;
        float s = 0.f;
        for (int i = 0; i < split; ++i) s += ypart[(size_t)n * split + i];
        y[n] = s;
    });
}

static void run_gemv_variant_h(handler& h, const std::string& variant, qbb::Fmt F,
                               const uint8_t* W, const float* x, float* y, float* ypart,
                               int K, int N, int split) {
    const bool deq = (variant != "ceil");
    switch (F) {
        case qbb::FMT_Q8_0:
            if (deq) gemv_stream_h<true, qbb::FMT_Q8_0>(h, W, x, y, ypart, K, N, split);
            else     gemv_stream_h<false, qbb::FMT_Q8_0>(h, W, x, y, ypart, K, N, split);
            break;
        case qbb::FMT_Q4_K:
            if (deq) gemv_stream_h<true, qbb::FMT_Q4_K>(h, W, x, y, ypart, K, N, split);
            else     gemv_stream_h<false, qbb::FMT_Q4_K>(h, W, x, y, ypart, K, N, split);
            break;
        case qbb::FMT_Q5_K:
            if (deq) gemv_stream_h<true, qbb::FMT_Q5_K>(h, W, x, y, ypart, K, N, split);
            else     gemv_stream_h<false, qbb::FMT_Q5_K>(h, W, x, y, ypart, K, N, split);
            break;
        case qbb::FMT_Q6_K:
            if (deq) gemv_stream_h<true, qbb::FMT_Q6_K>(h, W, x, y, ypart, K, N, split);
            else     gemv_stream_h<false, qbb::FMT_Q6_K>(h, W, x, y, ypart, K, N, split);
            break;
        case qbb::FMT_IQ2_XXS:
            if (deq) gemv_stream_h<true, qbb::FMT_IQ2_XXS>(h, W, x, y, ypart, K, N, split);
            else     gemv_stream_h<false, qbb::FMT_IQ2_XXS>(h, W, x, y, ypart, K, N, split);
            break;
        case qbb::FMT_IQ2_XS:
            if (deq) gemv_stream_h<true, qbb::FMT_IQ2_XS>(h, W, x, y, ypart, K, N, split);
            else     gemv_stream_h<false, qbb::FMT_IQ2_XS>(h, W, x, y, ypart, K, N, split);
            break;
        case qbb::FMT_IQ3_S:
            if (deq) gemv_stream_h<true, qbb::FMT_IQ3_S>(h, W, x, y, ypart, K, N, split);
            else     gemv_stream_h<false, qbb::FMT_IQ3_S>(h, W, x, y, ypart, K, N, split);
            break;
        case qbb::FMT_FP32:
            gemv_stream_h<true, qbb::FMT_FP32>(h, W, x, y, ypart, K, N, split);  // ceil==stream for fp32
            break;
    }
}

static void run_gemv_variant(queue& q, const std::string& variant, qbb::Fmt F,
                             const uint8_t* W, const float* x, float* y, float* ypart,
                             int K, int N, int split) {
    q.submit([&](handler& h) { run_gemv_variant_h(h, variant, F, W, x, y, ypart, K, N, split); })
     .wait_and_throw();
}

// ---- int8 (Q8_0): int8 x int8 block dots, fp32 rescale ----
static void gemv_int8_h(handler& h, const uint8_t* W, const int8_t* xq, const float* xs,
                        float* y, float* ypart, int K, int N, int split) {
    const int nblk = K / 32;
    const int rb = 34 * nblk;
    const int nbs = nblk / split;
    const int total = N * split;
    const int blk = 128;
    h.parallel_for(nd_range<1>(pad_to(total, blk), blk), [=](nd_item<1> it) {
        int gid = it.get_global_id(0);
        if (gid >= total) return;
        int n = gid / split, s = gid % split;
        const uint8_t* row = W + (size_t)n * rb + (size_t)s * nbs * 34;
        const int8_t* xqr = xq + (size_t)s * nbs * 32;
        const float* xsr = xs + (size_t)s * nbs;
        float acc = 0.f;
        for (int b = 0; b < nbs; ++b) {
            const qbb::block_q8_0* B = (const qbb::block_q8_0*)(row + (size_t)34 * b);
            int32_t dot = 0;
            for (int l = 0; l < 32; ++l) dot += (int32_t)B->qs[l] * (int32_t)xqr[32 * b + l];
            acc += qbb::f16_to_f32(B->d) * xsr[b] * (float)dot;
        }
        if (split == 1) y[n] = acc;
        else ypart[(size_t)n * split + s] = acc;
    });
}
static void gemv_int8(queue& q, const uint8_t* W, const int8_t* xq, const float* xs,
                      float* y, int K, int N, int split) {
    q.submit([&](handler& h) { gemv_int8_h(h, W, xq, xs, y, nullptr, K, N, split); }).wait_and_throw();
}

// ---- expert gather: B tokens x top-8, per-token expert ids ----
// deq flag (added 2026-12-09, expert-path increment): false = ceil probe
// (identical load pattern + grid-table reads, dequant arithmetic skipped —
// mirrors the stream/ceil pair for the gather shape).
// mode (added 2026-12-09): 0 = baseline byte loads; 1 = v3 entry-extract;
// 2 = v3b entry-extract + factored group scale (see row_iq2_*_m). mode>0
// forces full dequant (ceil x v3 combination not measured).
static void expert_gather_h(handler& h, qbb::Fmt F, const uint8_t* W_full, const int32_t* eid,
                            const float* x, float* y, int K, int N, int B, bool deq = true, int mode = 0) {
    const size_t mb = mat_bytes_of(F, K, N);
    const size_t rb = row_bytes_of(F, K);
    const int nblk = nblk_of_shape(F, K);
    const int total = B * 8 * N;
    const int blk = 128;
    if (F == qbb::FMT_IQ2_XXS) {
        h.parallel_for(nd_range<1>(pad_to(total, blk), blk), [=](nd_item<1> it) {
            int gid = it.get_global_id(0);
            if (gid >= total) return;
            int b = gid / (8 * N), r2 = gid % (8 * N), s = r2 / N, r = r2 % N;
            int e = eid[b * 8 + s];
            const uint8_t* row = W_full + (size_t)e * mb + (size_t)r * rb;
            float acc = 0.f;
            if (mode == 1)      dev::row_iq2_xxs_m<1>(row, x + (size_t)b * K, nblk, acc);
            else if (mode == 2) dev::row_iq2_xxs_m<2>(row, x + (size_t)b * K, nblk, acc);
            else if (deq)       dev::row_iq2_xxs<true>(row, x + (size_t)b * K, nblk, acc);
            else                dev::row_iq2_xxs<false>(row, x + (size_t)b * K, nblk, acc);
            y[(size_t)(b * 8 + s) * N + r] = acc;
        });
    } else if (F == qbb::FMT_IQ2_XS) {
        h.parallel_for(nd_range<1>(pad_to(total, blk), blk), [=](nd_item<1> it) {
            int gid = it.get_global_id(0);
            if (gid >= total) return;
            int b = gid / (8 * N), r2 = gid % (8 * N), s = r2 / N, r = r2 % N;
            int e = eid[b * 8 + s];
            const uint8_t* row = W_full + (size_t)e * mb + (size_t)r * rb;
            float acc = 0.f;
            if (mode == 1)      dev::row_iq2_xs_m<1>(row, x + (size_t)b * K, nblk, acc);
            else if (mode == 2) dev::row_iq2_xs_m<2>(row, x + (size_t)b * K, nblk, acc);
            else if (deq)       dev::row_iq2_xs<true>(row, x + (size_t)b * K, nblk, acc);
            else                dev::row_iq2_xs<false>(row, x + (size_t)b * K, nblk, acc);
            y[(size_t)(b * 8 + s) * N + r] = acc;
        });
    }
}
static void expert_gather(queue& q, qbb::Fmt F, const uint8_t* W_full, const int32_t* eid,
                          const float* x, float* y, int K, int N, int B) {
    q.submit([&](handler& h) { expert_gather_h(h, F, W_full, eid, x, y, K, N, B); }).wait_and_throw();
}

// ---- F-EP2-A arms: v2k split-K mapping x q8_1-mirror activation x V0/V1 row
// kernels (design §4.1/§7.1; IMPL-LOG D1/D4). variant codes:
//   IQ2_XXS: 0=v0prodxxs 1=v1a 2=v1b 3=v1c 4=v1d
//   IQ2_XS : 10=v0prodxs 11=v1b-xs 12=v1c-xs
static void expert_gather_v2k_q81_h(handler& h, qbb::Fmt F, const uint8_t* W_full, const int32_t* eid,
                                    const int8_t* act8, const float* actds, float* ypart,
                                    int K, int N, int B, int RS, int variant) {
    const size_t mb = mat_bytes_of(F, K, N);
    const size_t rb = row_bytes_of(F, K);
    const int nblk = nblk_of_shape(F, K);
    const int bps = nblk / RS;  // blocks per split (production shapes: 1)
    const size_t bb = qbb::fmt_meta(F).blk_bytes;
    const int total = B * 8 * N * RS;
    const int blk = 128;
    h.parallel_for(nd_range<1>(pad_to(total, blk), blk), [=](nd_item<1> it) {
        int gid = it.get_global_id(0);
        if (gid >= total) return;
        int bs = gid / (N * RS);
        int rem = gid % (N * RS);
        int r = rem / RS, g = rem % RS;
        int b = bs / 8;
        int e = eid[bs];
        const uint8_t* row = W_full + (size_t)e * mb + (size_t)r * rb + (size_t)g * bps * bb;
        const int8_t* a8 = act8 + (size_t)b * K + (size_t)g * bps * 256;
        const float* ads = actds + (size_t)b * (K / 32) + (size_t)g * bps * 8;
        float acc0 = 0.f, acc1 = 0.f;
        for (int i = 0; i < bps; ++i) {
            float& a = (i & 1) ? acc1 : acc0;
            const uint8_t* blkptr = row + (size_t)i * bb;
            const int8_t* aa = a8 + (size_t)i * 256;
            const float* ad = ads + (size_t)i * 8;
            if (F == qbb::FMT_IQ2_XXS) {
                switch (variant) {
                    case 0:  dev::row_fep2_v0_xxs(blkptr, aa, ad, 1, a); break;
                    case 1:  dev::row_fep2_v1_xxs<0>(blkptr, aa, ad, 1, a); break;
                    case 2:  dev::row_fep2_v1_xxs<1>(blkptr, aa, ad, 1, a); break;
                    case 3:  dev::row_fep2_v1_xxs<2>(blkptr, aa, ad, 1, a); break;
                    case 4:  dev::row_fep2_v1_xxs<3>(blkptr, aa, ad, 1, a); break;
                    default: dev::row_fep2_v1_xxs<4>(blkptr, aa, ad, 1, a); break;  // 5 = v1e (D7)
                }
            } else {
                switch (variant) {
                    case 10: dev::row_fep2_v0_xs(blkptr, aa, ad, 1, a); break;
                    case 11: dev::row_fep2_v1_xs<1>(blkptr, aa, ad, 1, a); break;
                    case 12: dev::row_fep2_v1_xs<2>(blkptr, aa, ad, 1, a); break;
                    default: dev::row_fep2_v1_xs<3>(blkptr, aa, ad, 1, a); break;  // 13 = v1e-xs (D7)
                }
            }
        }
        ypart[(size_t)bs * N * RS + (size_t)r * RS + g] = acc0 + acc1;
    });
}

// ---- raw load-pattern probe (expert-path increment 2026-12-09) ----
// IDENTICAL thread mapping + addressing + 2-byte load granularity as
// expert_gather_h, but the dequant math / grid-table reads / FMA-heavy inner
// loop are replaced by a trivial 4-way-split accumulate over the raw bytes.
// Purpose: separate "load pattern machine limit" from "dequant compute limit"
// for the gather shape (NOT a correctness variant — perf probe only).
static void expert_gather_raw_h(handler& h, qbb::Fmt F, const uint8_t* W_full, const int32_t* eid,
                                const float* x, float* y, int K, int N, int B) {
    const size_t mb = mat_bytes_of(F, K, N);
    const size_t rb = row_bytes_of(F, K);
    const int total = B * 8 * N;
    const int blk = 128;
    const int nwords = (int)(rb / 2);  // row bytes are even for both IQ2 formats
    (void)K;
    h.parallel_for(nd_range<1>(pad_to(total, blk), blk), [=](nd_item<1> it) {
        int gid = it.get_global_id(0);
        if (gid >= total) return;
        int b = gid / (8 * N), r2 = gid % (8 * N), s = r2 / N, r = r2 % N;
        int e = eid[b * 8 + s];
        const uint8_t* row = W_full + (size_t)e * mb + (size_t)r * rb;
        const uint16_t* row16 = (const uint16_t*)row;
        const float* xr = x + (size_t)b * K;
        float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
        for (int i = 0; i < nwords; ++i) {
            float v = (float)row16[i];
            switch (i & 3) {
                case 0: acc0 += v * xr[i]; break;
                case 1: acc1 += v * xr[i]; break;
                case 2: acc2 += v * xr[i]; break;
                default: acc3 += v * xr[i]; break;
            }
        }
        y[(size_t)(b * 8 + s) * N + r] = acc0 + acc1 + acc2 + acc3;
    });
}

// ---- v2k: split-K routed-expert gather (expert-path increment 2026-12-09) ----
// Hypothesis under test: the baseline gather's limit is per-thread chain length
// (8 serial block phases/thread), CU coverage (4096 threads = 32 workgroups on
// 128 CUs), and warp-level load dispersion (consecutive lanes read rows 528 B
// apart -> every warp load instruction touches ~32 distinct cache lines).
// v2k: RS row-splits per (token,slot); ONE quant block per thread; block-major
// linear mapping (consecutive gids -> consecutive 66/74-B blocks -> contiguous
// per-lane streams, ~1 line-group per warp instruction); fp32 partials +
// split-K reduce (reuses reduce_kernel_h layout ypart[out*RS+g]).
// RS = largest power-of-two <= 8 dividing nblk (gate/up nblk=8 -> RS=8;
// down nblk=2 -> RS=2; both production shapes land on 1 block/thread).
static inline int gather_rs_for(int nblk) {
    for (int s = 8; s >= 2; s >>= 1) if (nblk % s == 0) return s;
    return 1;
}

template <bool DEQ>
static void gather_v2k_block(const uint8_t* blkptr, const float* xr, qbb::Fmt F, float& acc, int mode = 0) {
    if (F == qbb::FMT_IQ2_XXS) {
        if (mode == 1)      dev::row_iq2_xxs_m<1>(blkptr, xr, 1, acc);
        else if (mode == 2) dev::row_iq2_xxs_m<2>(blkptr, xr, 1, acc);
        else                dev::row_iq2_xxs<DEQ>(blkptr, xr, 1, acc);
    } else {
        if (mode == 1)      dev::row_iq2_xs_m<1>(blkptr, xr, 1, acc);
        else if (mode == 2) dev::row_iq2_xs_m<2>(blkptr, xr, 1, acc);
        else                dev::row_iq2_xs<DEQ>(blkptr, xr, 1, acc);
    }
}

static void expert_gather_v2k_h(handler& h, qbb::Fmt F, const uint8_t* W_full, const int32_t* eid,
                                const float* x, float* ypart, int K, int N, int B, int RS, bool deq = true, int mode = 0) {
    const size_t mb = mat_bytes_of(F, K, N);
    const size_t rb = row_bytes_of(F, K);
    const int nblk = nblk_of_shape(F, K);
    const int bps = nblk / RS;  // blocks per split (production shapes: 1)
    const size_t bb = qbb::fmt_meta(F).blk_bytes;
    const int total = B * 8 * N * RS;
    const int blk = 128;
    h.parallel_for(nd_range<1>(pad_to(total, blk), blk), [=](nd_item<1> it) {
        int gid = it.get_global_id(0);
        if (gid >= total) return;
        int bs = gid / (N * RS);          // b*8+s
        int rem = gid % (N * RS);
        int r = rem / RS, g = rem % RS;   // row, split-within-row
        int b = bs / 8, s = bs % 8;
        int e = eid[bs];
        const uint8_t* row = W_full + (size_t)e * mb + (size_t)r * rb + (size_t)g * bps * bb;
        const float* xr = x + (size_t)b * K + (size_t)g * bps * 256;
        float acc0 = 0.f, acc1 = 0.f;
        for (int i = 0; i < bps; ++i) {
            float& a = (i & 1) ? acc1 : acc0;
            if (deq) gather_v2k_block<true>(row + (size_t)i * bb, xr + (size_t)i * 256, F, a, mode);
            else     gather_v2k_block<false>(row + (size_t)i * bb, xr + (size_t)i * 256, F, a, mode);
        }
        ypart[(size_t)bs * N * RS + (size_t)r * RS + g] = acc0 + acc1;
    });
}

// v2k mapping + RAW trivial-math block (the decisive "machine ceiling at full
// coverage" probe: same split-K distribution as v2k, same 2-byte load
// granularity, dequant math removed — partials + same reduce).
static void expert_gather_v2k_raw_h(handler& h, qbb::Fmt F, const uint8_t* W_full, const int32_t* eid,
                                    const float* x, float* ypart, int K, int N, int B, int RS) {
    const size_t mb = mat_bytes_of(F, K, N);
    const size_t rb = row_bytes_of(F, K);
    const int nblk = nblk_of_shape(F, K);
    const int bps = nblk / RS;
    const size_t bb = qbb::fmt_meta(F).blk_bytes;
    const int total = B * 8 * N * RS;
    const int blk = 128;
    const int nwords = (int)(bb / 2);
    h.parallel_for(nd_range<1>(pad_to(total, blk), blk), [=](nd_item<1> it) {
        int gid = it.get_global_id(0);
        if (gid >= total) return;
        int bs = gid / (N * RS);
        int rem = gid % (N * RS);
        int r = rem / RS, g = rem % RS;
        int b = bs / 8, s = bs % 8;
        int e = eid[bs];
        const uint8_t* row = W_full + (size_t)e * mb + (size_t)r * rb + (size_t)g * bps * bb;
        const float* xr = x + (size_t)b * K + (size_t)g * bps * 256;
        float acc0 = 0.f, acc1 = 0.f;
        for (int i = 0; i < bps; ++i) {
            const uint16_t* row16 = (const uint16_t*)(row + (size_t)i * bb);
            const float* xk = xr + (size_t)i * 256;
            float& a = (i & 1) ? acc1 : acc0;
            for (int w = 0; w < nwords; ++w) {
                // 66/74-B blocks: consume every byte with a trivial FMA
                a += (float)row16[w] * xk[(w * 2) & 255];
            }
        }
        ypart[(size_t)bs * N * RS + (size_t)r * RS + g] = acc0 + acc1;
    });
}

// ---- fused expert: B tokens share one expert set; weights read once ----
template <qbb::Fmt F, int B>
static void expert_fused_h(handler& h, const uint8_t* W_full, const int32_t* eid_shared,
                           const float* x, float* y, int K, int N) {
    const size_t mb = mat_bytes_of(F, K, N);
    const size_t rb = row_bytes_of(F, K);
    const int nblk = nblk_of_shape(F, K);
    const int total = 8 * N;
    const int blk = 128;
    h.parallel_for(nd_range<1>(pad_to(total, blk), blk), [=](nd_item<1> it) {
        int gid = it.get_global_id(0);
        if (gid >= total) return;
        int s = gid / N, r = gid % N;
        int e = eid_shared[s];
        const uint8_t* row = W_full + (size_t)e * mb + (size_t)r * rb;
        float accs[B];
        const float* xptr[B];
        for (int t = 0; t < B; ++t) { accs[t] = 0.f; xptr[t] = x + (size_t)t * K; }
        if constexpr (F == qbb::FMT_IQ2_XXS) dev::row_iq2_xxs_fused<B>(row, xptr, accs, nblk);
        else                                 dev::row_iq2_xs_fused<B>(row, xptr, accs, nblk);
        for (int t = 0; t < B; ++t) y[(size_t)(t * 8 + s) * N + r] = accs[t];
    });
}
template <qbb::Fmt F, int B>
static void expert_fused(queue& q, const uint8_t* W_full, const int32_t* eid_shared,
                         const float* x, float* y, int K, int N) {
    q.submit([&](handler& h) { expert_fused_h<F, B>(h, W_full, eid_shared, x, y, K, N); }).wait_and_throw();
}

// ---- rep submission: returns (first-event, last-event) bracketing one rep ----
// split>1 reps = main kernel + depends_on reduce (two command groups, one rep).
using RepEvents = std::pair<event, event>;

static RepEvents submit_stream_rep(queue& q, const std::string& variant, qbb::Fmt F,
                                   const uint8_t* W, const float* x, float* y, float* ypart,
                                   int K, int N, int split) {
    if (split == 1) {
        auto e = q.submit([&](handler& h) { run_gemv_variant_h(h, variant, F, W, x, y, nullptr, K, N, 1); });
        return {e, e};
    }
    auto e1 = q.submit([&](handler& h) { run_gemv_variant_h(h, variant, F, W, x, y, ypart, K, N, split); });
    auto e2 = q.submit([&](handler& h) { h.depends_on(e1); reduce_kernel_h(h, ypart, y, N, split); });
    return {e1, e2};
}

static RepEvents submit_int8_rep(queue& q, const uint8_t* W, const int8_t* xq, const float* xs,
                                 float* y, float* ypart, int K, int N, int split) {
    if (split == 1) {
        auto e = q.submit([&](handler& h) { gemv_int8_h(h, W, xq, xs, y, nullptr, K, N, 1); });
        return {e, e};
    }
    auto e1 = q.submit([&](handler& h) { gemv_int8_h(h, W, xq, xs, y, ypart, K, N, split); });
    auto e2 = q.submit([&](handler& h) { h.depends_on(e1); reduce_kernel_h(h, ypart, y, N, split); });
    return {e1, e2};
}

// ============================================================================
// Timing harness
// ============================================================================
struct BenchResult {
    std::string shape, variant, selector, device;
    int reps = 0, split = 1, copies = 1;
    double med_us = 0, mean_us = 0, std_us = 0, p5_us = 0, p95_us = 0;
    double wall_us = 0;
    double gbps = 0, gflops = 0, roof_pct = 0;
    uint64_t weight_bytes = 0;
    bool dev_time = false;
};

static std::vector<BenchResult> g_results;
static std::string g_csv_path;

static void stats_of(std::vector<double>& v, double& med, double& mean, double& sd, double& p5, double& p95) {
    std::sort(v.begin(), v.end());
    double s = 0; for (double x : v) s += x;
    mean = s / (double)v.size();
    double vv = 0; for (double x : v) vv += (x - mean) * (x - mean);
    sd = std::sqrt(vv / (double)v.size());
    med = v[v.size() / 2];
    p5 = v[(size_t)(0.05 * (double)(v.size() - 1))];
    p95 = v[(size_t)(0.95 * (double)(v.size() - 1))];
}

static void print_bench(const BenchResult& r) {
    printf("%-22s %-8s reps=%-6d split=%-3d cpy=%-2d %s med=%9.2fus mean=%9.2f sd=%8.2f p5=%9.2f p95=%9.2f wall=%9.2fus  %8.1f GB/s (%5.1f%% roof) %9.1f GFLOPS  wbytes=%.2fMB\n",
           r.shape.c_str(), r.variant.c_str(), r.reps, r.split, r.copies,
           r.dev_time ? "dev " : "wall",
           r.med_us, r.mean_us, r.std_us, r.p5_us, r.p95_us, r.wall_us,
           r.gbps, r.roof_pct, r.gflops, (double)r.weight_bytes / 1048576.0);
    fflush(stdout);
    if (!g_csv_path.empty()) {
        std::ofstream f(g_csv_path, std::ios::app);
        f << "CSV," << r.shape << "," << r.variant << "," << r.selector << "," << r.device << ","
          << r.reps << "," << r.split << "," << r.copies << "," << (r.dev_time ? "dev" : "wall") << ","
          << r.med_us << "," << r.mean_us << "," << r.std_us << "," << r.p5_us << "," << r.p95_us << ","
          << r.wall_us << "," << r.weight_bytes << "," << r.gbps << "," << r.gflops << "," << r.roof_pct << "\n";
    }
}

// Times one (shape, variant) config. submit_one(rep) enqueues a single rep.
static BenchResult bench_config(queue& q, const std::string& shape, const std::string& variant,
                                const std::string& selector, const std::string& device,
                                std::function<RepEvents(int)> submit_one,
                                int copies, uint64_t weight_bytes, double flops,
                                int reps_ms_target) {
    BenchResult r;
    r.shape = shape; r.variant = variant; r.selector = selector; r.device = device;
    r.copies = copies; r.weight_bytes = weight_bytes;

    // estimate single-rep cost
    auto t0 = std::chrono::steady_clock::now();
    submit_one(0).second.wait_and_throw();
    auto t1 = std::chrono::steady_clock::now();
    double est_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (est_ms <= 0) est_ms = 0.01;

    int reps = (int)(reps_ms_target / est_ms);
    reps = std::max(4, std::min(reps, 4096));
    r.reps = reps;

    // warmup
    for (int i = 0; i < 2; ++i) submit_one(i + 1).second.wait_and_throw();

    // timed reps: per-rep (first,last) event pairs; dev time = last.end - first.start
    std::vector<event> evs_first, evs_last;
    evs_first.reserve(reps); evs_last.reserve(reps);
    auto tw0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) {
        auto pr = submit_one(i);
        evs_first.push_back(pr.first);
        evs_last.push_back(pr.second);
    }
    q.wait_and_throw();
    auto tw1 = std::chrono::steady_clock::now();
    double wall_total_us = std::chrono::duration<double, std::micro>(tw1 - tw0).count();
    r.wall_us = wall_total_us / reps;

    // device times from events (if profiling available)
    std::vector<double> dev_us;
    for (size_t i = 0; i < evs_first.size(); ++i) {
        try {
            uint64_t start = evs_first[i].get_profiling_info<info::event_profiling::command_start>();
            uint64_t end = evs_last[i].get_profiling_info<info::event_profiling::command_end>();
            if (end > start && start > 0) dev_us.push_back((double)(end - start) / 1000.0);
        } catch (...) { break; }
    }
    if (dev_us.size() == evs_first.size() && !dev_us.empty()) {
        r.dev_time = true;
        stats_of(dev_us, r.med_us, r.mean_us, r.std_us, r.p5_us, r.p95_us);
    } else {
        r.dev_time = false;
        std::vector<double> wallv(reps, r.wall_us);
        stats_of(wallv, r.med_us, r.mean_us, r.std_us, r.p5_us, r.p95_us);
    }
    r.gbps = (double)weight_bytes / (r.med_us * 1e-6) / 1e9;
    r.roof_pct = 100.0 * r.gbps / ROOFLINE_GBS;
    r.gflops = flops / (r.med_us * 1e-6) / 1e9;
    return r;
}

// ============================================================================
// Correctness checks (small instances, kernel vs CPU reference)
// ============================================================================
static bool check_compare(const std::string& label, const float* gpu, const float* ref, int n) {
    double max_abs = 0, max_ref = 0;
    for (int i = 0; i < n; ++i) {
        double d = std::fabs((double)gpu[i] - (double)ref[i]);
        max_abs = std::max(max_abs, d);
        max_ref = std::max(max_ref, std::fabs((double)ref[i]));
    }
    double tol = 1e-3 * max_ref + 1e-5;
    bool pass = max_abs <= tol;
    printf("CHECK %-34s max_abs_err=%.3e max_ref=%.3e tol=%.3e %s\n",
           label.c_str(), max_abs, max_ref, tol, pass ? "PASS" : "FAIL");
    fflush(stdout);
    return pass;
}

static void run_checks(queue& q, const std::string& selector) {
    std::mt19937 rng(1234567u);
    const int K = 512, N = 64;
    std::vector<float> x(K), y_gpu(N), y_ref(N);
    std::uniform_real_distribution<float> ux(-0.5f, 0.5f);
    for (int i = 0; i < K; ++i) x[i] = ux(rng);

    // device scratch (kernels must not see host pointers)
    float* xd = (float*)malloc_device(sizeof(float) * K, q);
    q.memcpy(xd, x.data(), sizeof(float) * K).wait();
    float* yd = (float*)malloc_device(sizeof(float) * N, q);

    const qbb::Fmt fmts[] = {qbb::FMT_Q8_0, qbb::FMT_Q4_K, qbb::FMT_Q5_K,
                             qbb::FMT_Q6_K, qbb::FMT_IQ2_XXS, qbb::FMT_IQ2_XS,
                             qbb::FMT_IQ3_S, qbb::FMT_FP32};
    for (qbb::Fmt F : fmts) {
        size_t mb = mat_bytes_of(F, K, N);
        std::vector<uint8_t> W(mb);
        pack_matrix(F, W.data(), K, N, rng);
        uint8_t* Wd = (uint8_t*)malloc_device(mb, q);
        q.memcpy(Wd, W.data(), mb).wait();
        run_gemv_variant(q, "stream", F, Wd, xd, yd, nullptr, K, N, 1);
        q.memcpy(y_gpu.data(), yd, sizeof(float) * N).wait();
        ref_gemv_all(F, W.data(), x.data(), y_ref.data(), K, N);
        char label[128];
        snprintf(label, sizeof(label), "stream[%s %dx%d]", qbb::fmt_meta(F).name, K, N);
        check_compare(label, y_gpu.data(), y_ref.data(), N);
        free(Wd, q);
    }
    free(xd, q); free(yd, q);

    // int8 path (Q8_0): quantize x per 32-block
    {
        qbb::Fmt F = qbb::FMT_Q8_0;
        size_t mb = mat_bytes_of(F, K, N);
        std::vector<uint8_t> W(mb);
        pack_matrix(F, W.data(), K, N, rng);
        int nblk = K / 32;
        std::vector<int8_t> xq(K);
        std::vector<float> xs(nblk);
        for (int b = 0; b < nblk; ++b) {
            float mx = 1e-8f;
            for (int l = 0; l < 32; ++l) mx = std::max(mx, std::fabs(x[32 * b + l]));
            float sc = mx / 127.f;
            xs[b] = sc;
            for (int l = 0; l < 32; ++l) xq[32 * b + l] = (int8_t)std::lround(x[32 * b + l] / sc);
        }
        uint8_t* Wd = (uint8_t*)malloc_device(mb, q);
        q.memcpy(Wd, W.data(), mb).wait();
        int8_t* xqd = (int8_t*)malloc_device(K, q);
        q.memcpy(xqd, xq.data(), K).wait();
        float* xsd = (float*)malloc_device(sizeof(float) * nblk, q);
        q.memcpy(xsd, xs.data(), sizeof(float) * nblk).wait();
        float* yd = (float*)malloc_device(sizeof(float) * N, q);
        gemv_int8(q, Wd, xqd, xsd, yd, K, N, 1);
        q.memcpy(y_gpu.data(), yd, sizeof(float) * N).wait();
        // reference: dequantized weights x (xq*xs) in double
        std::vector<float> row(K);
        std::vector<double> y_ref2(N, 0);
        for (int n = 0; n < N; ++n) {
            ref_dequant_row(F, W.data() + (size_t)n * row_bytes_of(F, K), row.data(), K);
            for (int b = 0; b < nblk; ++b) {
                double a = 0;
                for (int l = 0; l < 32; ++l)
                    a += (double)row[32 * b + l] * (double)((float)xq[32 * b + l] * xs[b]);
                y_ref2[n] += a;
            }
        }
        for (int i = 0; i < N; ++i) y_ref[i] = (float)y_ref2[i];
        check_compare("int8[Q8_0 512x64]", y_gpu.data(), y_ref.data(), N);
        free(Wd, q); free(xqd, q); free(xsd, q); free(yd, q);
    }

    // expert gather + fused (mini 16-expert IQ2_XXS tensor)
    {
        const int KE = 512, NE = 64, NE_experts = 16, B = 4;
        qbb::Fmt F = qbb::FMT_IQ2_XXS;
        size_t mb = mat_bytes_of(F, KE, NE);
        std::vector<uint8_t> Wf((size_t)mb * NE_experts);
        for (int e = 0; e < NE_experts; ++e) pack_matrix(F, Wf.data() + (size_t)e * mb, KE, NE, rng);
        std::vector<float> xB((size_t)B * KE);
        for (auto& v : xB) v = ux(rng);
        std::vector<int32_t> eid((size_t)B * 8), eid_sh(8);
        std::uniform_int_distribution<int> ue(0, NE_experts - 1);
        for (auto& v : eid) v = ue(rng);
        for (int s = 0; s < 8; ++s) eid_sh[s] = ue(rng);

        uint8_t* Wfd = (uint8_t*)malloc_device((size_t)mb * NE_experts, q);
        q.memcpy(Wfd, Wf.data(), (size_t)mb * NE_experts).wait();
        float* xbd = (float*)malloc_device(sizeof(float) * B * KE, q);
        q.memcpy(xbd, xB.data(), sizeof(float) * B * KE).wait();
        int32_t* eidd = (int32_t*)malloc_device(sizeof(int32_t) * B * 8, q);
        q.memcpy(eidd, eid.data(), sizeof(int32_t) * B * 8).wait();
        int32_t* eidsh = (int32_t*)malloc_device(sizeof(int32_t) * 8, q);
        q.memcpy(eidsh, eid_sh.data(), sizeof(int32_t) * 8).wait();
        float* yd = (float*)malloc_device(sizeof(float) * B * 8 * NE, q);

        std::vector<float> y(B * 8 * NE, 0.f), yf(B * 8 * NE, 0.f);
        expert_gather(q, F, Wfd, eidd, xbd, yd, KE, NE, B);
        q.memcpy(y.data(), yd, sizeof(float) * B * 8 * NE).wait();
        // reference for a sample of outputs
        std::vector<float> row(KE);
        double max_abs = 0, max_ref = 0;
        std::uniform_int_distribution<int> us(0, B * 8 - 1);
        for (int t = 0; t < 32; ++t) {
            int idx = us(rng);
            int b = idx / 8, s = idx % 8;
            int e = eid[idx];
            ref_dequant_row(F, Wf.data() + (size_t)e * mb, row.data(), KE);  // row 0
            double a = 0;
            for (int k = 0; k < KE; ++k) a += (double)row[k] * (double)xB[(size_t)b * KE + k];
            max_abs = std::max(max_abs, std::fabs(a - (double)y[(size_t)idx * NE + 0]));
            max_ref = std::max(max_ref, std::fabs(a));
        }
        bool pass = max_abs <= 1e-3 * max_ref + 1e-5;
        printf("CHECK %-34s max_abs_err=%.3e max_ref=%.3e %s\n", "gather[iq2xxs mini]", max_abs, max_ref, pass ? "PASS" : "FAIL");

        // v2k split-K variant (expert-path increment 2026-12-09): same
        // double-accum reference + sampled-output comparison as the gather check.
        {
            const int RS = gather_rs_for(KE / 256);
            float* yp = (float*)malloc_device(sizeof(float) * (size_t)B * 8 * NE * RS, q);
            float* yv = (float*)malloc_device(sizeof(float) * (size_t)B * 8 * NE, q);
            auto e1 = q.submit([&](handler& h) { expert_gather_v2k_h(h, F, Wfd, eidd, xbd, yp, KE, NE, B, RS); });
            auto e2 = q.submit([&](handler& h) { h.depends_on(e1); reduce_kernel_h(h, yp, yv, B * 8 * NE, RS); });
            (void)e2;
            q.wait_and_throw();
            std::vector<float> yv2((size_t)B * 8 * NE, 0.f);
            q.memcpy(yv2.data(), yv, sizeof(float) * (size_t)B * 8 * NE).wait();
            max_abs = 0; max_ref = 0;
            for (int t = 0; t < 32; ++t) {
                int idx = us(rng);
                int b = idx / 8, s = idx % 8;
                int e = eid[idx];
                ref_dequant_row(F, Wf.data() + (size_t)e * mb, row.data(), KE);
                double a = 0;
                for (int k = 0; k < KE; ++k) a += (double)row[k] * (double)xB[(size_t)b * KE + k];
                max_abs = std::max(max_abs, std::fabs(a - (double)yv2[(size_t)idx * NE + 0]));
                max_ref = std::max(max_ref, std::fabs(a));
            }
            bool pass2 = max_abs <= 1e-3 * max_ref + 1e-5;
            printf("CHECK %-34s max_abs_err=%.3e max_ref=%.3e %s\n", "gather-v2k[iq2xxs mini]", max_abs, max_ref, pass2 ? "PASS" : "FAIL");
            free(yp, q); free(yv, q);
        }

        // v3 entry-extract gate (expert-path increment 2026-12-09):
        // (a) BITWISE equality vs the baseline gather on identical packed bytes
        //     (v3 preserves arithmetic order exactly — the strongest contract);
        // (b) v2k mapping x v3 blocks bitwise == v2k mapping x baseline blocks
        //     (transitive: block fn bitwise-identical => distribution unchanged);
        // (c) v3b (factored group scale — re-associated accumulation) and
        //     v2kv3b vs the double-accum reference, sampled like the others.
        {
            const int RS = gather_rs_for(KE / 256);
            const size_t nfloats = (size_t)B * 8 * NE;
            float* y0 = (float*)malloc_device(sizeof(float) * nfloats, q);   // baseline mapping
            float* y1 = (float*)malloc_device(sizeof(float) * nfloats, q);   // v3 mapping
            expert_gather(q, F, Wfd, eidd, xbd, y0, KE, NE, B);              // mode 0
            q.submit([&](handler& h) { expert_gather_h(h, F, Wfd, eidd, xbd, y1, KE, NE, B, true, 1); }).wait_and_throw();
            std::vector<float> h0(nfloats), h1(nfloats);
            q.memcpy(h0.data(), y0, sizeof(float) * nfloats).wait();
            q.memcpy(h1.data(), y1, sizeof(float) * nfloats).wait();
            bool bitexact = (h0 == h1);
            printf("CHECK %-34s %s (bitwise vs baseline, %zu floats)\n",
                   "gather-v3[iq2xxs mini] bitwise", bitexact ? "PASS" : "FAIL", nfloats);
            // (b) v2k mode1 vs v2k mode0 partials bitwise
            float* p0 = (float*)malloc_device(sizeof(float) * nfloats * RS, q);
            float* p1 = (float*)malloc_device(sizeof(float) * nfloats * RS, q);
            q.submit([&](handler& h) { expert_gather_v2k_h(h, F, Wfd, eidd, xbd, p0, KE, NE, B, RS); }).wait_and_throw();
            q.submit([&](handler& h) { expert_gather_v2k_h(h, F, Wfd, eidd, xbd, p1, KE, NE, B, RS, true, 1); }).wait_and_throw();
            std::vector<float> q0(nfloats * RS), q1(nfloats * RS);
            q.memcpy(q0.data(), p0, sizeof(float) * nfloats * RS).wait();
            q.memcpy(q1.data(), p1, sizeof(float) * nfloats * RS).wait();
            bool bitexact2 = (q0 == q1);
            printf("CHECK %-34s %s (bitwise vs v2k mode0, %zu partials)\n",
                   "gather-v2kv3[iq2xxs mini] bitwise", bitexact2 ? "PASS" : "FAIL", nfloats * RS);
            // (c) v3b + v2kv3b vs double-accum reference (sampled)
            for (int v3b_mode : {0, 1}) {  // 0 = baseline mapping, 1 = v2k mapping
                std::vector<float> yv2(nfloats, 0.f);
                float* ydst = (float*)malloc_device(sizeof(float) * nfloats, q);
                if (v3b_mode == 0) {
                    q.submit([&](handler& h) { expert_gather_h(h, F, Wfd, eidd, xbd, ydst, KE, NE, B, true, 2); }).wait_and_throw();
                } else {
                    float* yp2 = (float*)malloc_device(sizeof(float) * nfloats * RS, q);
                    auto e1 = q.submit([&](handler& h) { expert_gather_v2k_h(h, F, Wfd, eidd, xbd, yp2, KE, NE, B, RS, true, 2); });
                    auto e2 = q.submit([&](handler& h) { h.depends_on(e1); reduce_kernel_h(h, yp2, ydst, (int)nfloats, RS); });
                    (void)e2;
                    q.wait_and_throw();
                    free(yp2, q);
                }
                q.memcpy(yv2.data(), ydst, sizeof(float) * nfloats).wait();
                max_abs = 0; max_ref = 0;
                for (int t = 0; t < 32; ++t) {
                    int idx = us(rng);
                    int b = idx / 8, s = idx % 8;
                    int e = eid[idx];
                    ref_dequant_row(F, Wf.data() + (size_t)e * mb, row.data(), KE);
                    double a = 0;
                    for (int k = 0; k < KE; ++k) a += (double)row[k] * (double)xB[(size_t)b * KE + k];
                    max_abs = std::max(max_abs, std::fabs(a - (double)yv2[(size_t)idx * NE + 0]));
                    max_ref = std::max(max_ref, std::fabs(a));
                }
                bool pass3 = max_abs <= 1e-3 * max_ref + 1e-5;
                printf("CHECK %-34s max_abs_err=%.3e max_ref=%.3e %s\n",
                       v3b_mode == 0 ? "gather-v3b[iq2xxs mini]" : "gather-v2kv3b[iq2xxs mini]",
                       max_abs, max_ref, pass3 ? "PASS" : "FAIL");
                free(ydst, q);
            }
            free(y0, q); free(y1, q); free(p0, q); free(p1, q);
        }

        expert_fused<qbb::FMT_IQ2_XXS, B>(q, Wfd, eidsh, xbd, yd, KE, NE);
        q.memcpy(yf.data(), yd, sizeof(float) * B * 8 * NE).wait();
        max_abs = 0; max_ref = 0;
        for (int t = 0; t < 32; ++t) {
            int idx = us(rng);
            int b = idx / 8, s = idx % 8;
            int e = eid_sh[s];
            ref_dequant_row(F, Wf.data() + (size_t)e * mb, row.data(), KE);
            double a = 0;
            for (int k = 0; k < KE; ++k) a += (double)row[k] * (double)xB[(size_t)b * KE + k];
            max_abs = std::max(max_abs, std::fabs(a - (double)yf[(size_t)idx * NE + 0]));
            max_ref = std::max(max_ref, std::fabs(a));
        }
        pass = max_abs <= 1e-3 * max_ref + 1e-5;
        printf("CHECK %-34s max_abs_err=%.3e max_ref=%.3e %s\n", "fused[iq2xxs B=4 mini]", max_abs, max_ref, pass ? "PASS" : "FAIL");
        fflush(stdout);
        free(Wfd, q); free(xbd, q); free(eidd, q); free(eidsh, q); free(yd, q);
    }

    // ---- F-EP2-A gates (§5.1, IMPL-LOG D6): ksigns_exp validity + mini-instance
    // exactness (double-ref, SAME packed bytes + SAME quantized activations) +
    // bitwise (V1 arms == V0 arm on identical inputs, full outputs). Mini
    // instances: 16 experts x [512,64], v2k mapping (RS=2) — the arm mapping.
    {
        int texp_bad = 0;
        for (int i = 0; i < 128; ++i) {
            const uint32_t s = ksigns_iq2xs[i];
            if (ksigns_exp[i].lo != dev::fep2_spread4(s & 0xfu) ||
                ksigns_exp[i].hi != dev::fep2_spread4(s >> 4)) ++texp_bad;
        }
        printf("CHECK %-34s %s (ksigns_exp literal vs computed spread, 128 entries, %d bad)\n",
               "fep2-ksigns_exp[table]", texp_bad == 0 ? "PASS" : "FAIL", texp_bad);
        fflush(stdout);

        for (int xs = 0; xs <= 1; ++xs) {  // 0 = IQ2_XXS mini, 1 = IQ2_XS mini
            const qbb::Fmt F = xs ? qbb::FMT_IQ2_XS : qbb::FMT_IQ2_XXS;
            const char* fname = xs ? "xs" : "xxs";
            const int KE = 512, NE = 64, NE_experts = 16, B = 4;
            const size_t mb = mat_bytes_of(F, KE, NE);
            const int RS = gather_rs_for(KE / 256);
            std::vector<uint8_t> Wf((size_t)mb * NE_experts);
            std::mt19937 rng(31337u + (uint32_t)mb);
            for (int e = 0; e < NE_experts; ++e) pack_matrix(F, Wf.data() + (size_t)e * mb, KE, NE, rng);
            std::vector<float> xB((size_t)B * KE);
            std::uniform_real_distribution<float> ux(-0.5f, 0.5f);
            for (auto& v : xB) v = ux(rng);
            std::vector<int32_t> eid((size_t)B * 8);
            std::uniform_int_distribution<int> ue(0, NE_experts - 1);
            for (auto& v : eid) v = ue(rng);
            // q8_1-mirror activations (D2) — the SAME bytes/scales every arm sees
            std::vector<int8_t> act8((size_t)B * KE);
            std::vector<float> actds((size_t)B * (KE / 32));
            for (int b = 0; b < B; ++b) {
                q81_act a;
                quantize_q81_mirror(xB.data() + (size_t)b * KE, KE, a);
                std::memcpy(act8.data() + (size_t)b * KE, a.qs.data(), (size_t)KE);
                std::memcpy(actds.data() + (size_t)b * (KE / 32), a.ds.data(), (size_t)(KE / 32) * sizeof(float));
            }
            uint8_t* Wfd = (uint8_t*)malloc_device((size_t)mb * NE_experts, q);
            q.memcpy(Wfd, Wf.data(), (size_t)mb * NE_experts).wait();
            int8_t* a8d = (int8_t*)malloc_device((size_t)B * KE, q);
            q.memcpy(a8d, act8.data(), (size_t)B * KE).wait();
            float* adsd = (float*)malloc_device((size_t)B * (KE / 32) * sizeof(float), q);
            q.memcpy(adsd, actds.data(), (size_t)B * (KE / 32) * sizeof(float)).wait();
            int32_t* eidd = (int32_t*)malloc_device(sizeof(int32_t) * (size_t)B * 8, q);
            q.memcpy(eidd, eid.data(), sizeof(int32_t) * (size_t)B * 8).wait();
            const size_t nout = (size_t)B * 8 * NE;
            float* ypart = (float*)malloc_device(sizeof(float) * nout * RS, q);
            float* yfin = (float*)malloc_device(sizeof(float) * nout, q);

            std::vector<std::pair<int, const char*>> arms = xs
                ? std::vector<std::pair<int, const char*>>{{10, "v0prodxs"}, {11, "v1b-xs"}, {12, "v1c-xs"}, {13, "v1e-xs"}}
                : std::vector<std::pair<int, const char*>>{{0, "v0prodxxs"}, {1, "v1a"}, {2, "v1b"}, {3, "v1c"}, {4, "v1d"}, {5, "v1e"}};
            std::vector<std::vector<float>> outs(arms.size());
            for (size_t vi = 0; vi < arms.size(); ++vi) {
                auto e1 = q.submit([&](handler& h) {
                    expert_gather_v2k_q81_h(h, F, Wfd, eidd, a8d, adsd, ypart, KE, NE, B, RS, arms[vi].first);
                });
                auto e2 = q.submit([&](handler& h) { h.depends_on(e1); reduce_kernel_h(h, ypart, yfin, (int)nout, RS); });
                (void)e2;
                q.wait_and_throw();
                outs[vi].resize(nout);
                q.memcpy(outs[vi].data(), yfin, sizeof(float) * nout).wait();
            }
            // (a) bitwise: every V1 arm == the V0 arm (full outputs)
            for (size_t vi = 1; vi < arms.size(); ++vi) {
                const bool bit = (outs[0] == outs[vi]);
                int ndiff = 0;
                if (!bit) for (size_t i = 0; i < nout; ++i) ndiff += (outs[0][i] != outs[vi][i]);
                printf("CHECK %-34s %s (bitwise vs %s[mini %s], %zu outputs, %d differ)\n",
                       arms[vi].second, bit ? "PASS" : "FAIL", arms[0].second, fname, nout, ndiff);
                fflush(stdout);
            }
            // (b) exactness: sampled outputs vs double-accum reference built from
            //     the SAME packed bytes + the SAME quantized activations (§5.1.1;
            //     the int side is exact, so the only delta is fp-epilogue noise)
            std::vector<float> row(KE);
            const int nsm = 64;
            double max_abs = 0, max_ref = 0, max_rel = 0;
            for (int t = 0; t < nsm; ++t) {
                const size_t o = (size_t)t * nout / nsm;
                const int bs = (int)(o / NE);
                const int r = (int)(o % NE);   // smoke-fix B3: the ref must dequant
                const int b = bs / 8;          // the SAMPLED row, not row 0
                const int e = eid[bs];
                ref_dequant_row(F, Wf.data() + (size_t)e * mb + (size_t)r * row_bytes_of(F, KE),
                                row.data(), KE);
                double a = 0;
                for (int k = 0; k < KE; ++k)
                    a += (double)row[k] * (double)act8[(size_t)b * KE + k] *
                         (double)actds[(size_t)b * (KE / 32) + k / 32];
                const double got = (double)outs[0][o];
                max_abs = std::max(max_abs, std::fabs(a - got));
                max_ref = std::max(max_ref, std::fabs(a));
                if (std::fabs(a) > 1e-9) max_rel = std::max(max_rel, std::fabs(a - got) / std::fabs(a));
            }
            const bool ok = max_abs <= 1e-3 * max_ref + 1e-5;
            printf("CHECK %-34s max_abs=%.3e max_ref=%.3e max_rel=%.3e tol=%.3e %s (sampled %d/%zu, double-ref, same q8_1 bytes)\n",
                   (std::string("fep2-exact-") + fname + "[mini]").c_str(),
                   max_abs, max_ref, max_rel, 1e-3 * max_ref + 1e-5, ok ? "PASS" : "FAIL", nsm, nout);
            fflush(stdout);
            free(Wfd, q); free(a8d, q); free(adsd, q); free(eidd, q); free(ypart, q); free(yfin, q);
        }
    }

}

// ============================================================================
// Deterministic K-family self-test (hand-computed expected values)
// ============================================================================
static void run_dbgK(queue& q) {
    printf("\n== DBGK: deterministic K-family self-test ==\n");
    const int K = 256, N = 1;
    struct Case { qbb::Fmt F; const char* name; std::vector<uint8_t> blk; float expected; };
    std::vector<Case> cases;
    {   // Q4_K: d=1.0, dmin=0, scales=1, qs=0x11 -> w=1 for all -> y=256
        std::vector<uint8_t> b(144, 0);
        b[0] = 0x00; b[1] = 0x3C;             // d = fp16 1.0
        b[2] = 0x00; b[3] = 0x00;             // dmin = 0.0
        for (int i = 0; i < 12; ++i) b[4 + i] = 0x01;
        for (int i = 0; i < 128; ++i) b[16 + i] = 0x11;
        cases.push_back({qbb::FMT_Q4_K, "Q4_K", b, 256.0f});
    }
    {   // Q5_K: same, qh=0 -> w=1 -> y=256
        std::vector<uint8_t> b(176, 0);
        b[0] = 0x00; b[1] = 0x3C; b[2] = 0x00; b[3] = 0x00;
        for (int i = 0; i < 12; ++i) b[4 + i] = 0x01;
        for (int i = 0; i < 32; ++i) b[16 + i] = 0x00;   // qh
        for (int i = 0; i < 128; ++i) b[48 + i] = 0x11;  // qs
        cases.push_back({qbb::FMT_Q5_K, "Q5_K", b, 256.0f});
    }
    {   // Q6_K: d=1.0, ql=qh=0, scales=+1 -> q=-32, w=-32 -> y=-8192
        std::vector<uint8_t> b(210, 0);
        for (int i = 0; i < 16; ++i) b[192 + i] = 0x01;  // scales = +1
        b[208] = 0x00; b[209] = 0x3C;                    // d = 1.0
        cases.push_back({qbb::FMT_Q6_K, "Q6_K", b, -8192.0f});
    }
    for (auto& c : cases) {
        std::vector<float> row(K), yref(N);
        ref_dequant_row(c.F, c.blk.data(), row.data(), K);
        double a = 0; for (int k = 0; k < K; ++k) a += (double)row[k];
        yref[0] = (float)a;
        uint8_t* Wd = (uint8_t*)malloc_device(c.blk.size(), q);
        q.memcpy(Wd, c.blk.data(), c.blk.size()).wait();
        std::vector<float> x(K, 1.0f);
        float* xd = (float*)malloc_device(sizeof(float) * K, q);
        q.memcpy(xd, x.data(), sizeof(float) * K).wait();
        float* yd = (float*)malloc_device(sizeof(float) * N, q);
        run_gemv_variant(q, "stream", c.F, Wd, xd, yd, nullptr, K, N, 1);
        float ygot = 0;
        q.memcpy(&ygot, yd, sizeof(float)).wait();
        bool ok = std::fabs(ygot - c.expected) < 1e-2 && std::fabs((double)yref[0] - c.expected) < 1e-2;
        int nz = 0; double rsum = 0;
        for (int k = 0; k < K; ++k) { if (row[k] != 0.f) ++nz; rsum += row[k]; }
        printf("DBGK %s: kernel=%.3f hand_expected=%.3f host_ref=%.3f w0=%.4f nz=%d rsum=%.1f"
               " [w32=%.3f w64=%.3f w128=%.3f w255=%.3f] %s\n",
               c.name, ygot, c.expected, (double)yref[0], row[0], nz, rsum,
               row[32], row[64], row[128], row[255], ok ? "OK" : "MISMATCH");
        fflush(stdout);
        free(Wd, q); free(xd, q); free(yd, q);
    }
}

// ============================================================================
// Probes: memcpy bandwidth, fp32 FMA compute ceiling, launch overhead
// ============================================================================
static void run_probes(queue& q, const std::string& selector, const std::string& device) {
    printf("\n== PROBES (%s / %s) ==\n", selector.c_str(), device.c_str());

    // --- memcpy ---
    {
        const size_t SZ = 256u << 20;
        uint8_t *a = (uint8_t*)malloc_device(SZ, q), *b = (uint8_t*)malloc_device(SZ, q);
        q.memset(a, 1, SZ); q.memset(b, 2, SZ);
        q.wait_and_throw();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 4; ++i) q.memcpy(b, a, SZ).wait();
        auto t1 = std::chrono::steady_clock::now();
        double s = std::chrono::duration<double>(t1 - t0).count();
        printf("memcpy d2d      %6.1f GB/s (4 x %zu MB)\n", 4.0 * SZ / s / 1e9, SZ >> 20);

        const size_t SZ2 = 64u << 20;
        uint8_t* h = (uint8_t*)malloc_host(SZ2, q);  // pinned
        memset(h, 3, SZ2);
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 4; ++i) q.memcpy(b, h, SZ2).wait();
        t1 = std::chrono::steady_clock::now();
        s = std::chrono::duration<double>(t1 - t0).count();
        printf("memcpy h2d pin  %6.1f GB/s (4 x %zu MB)\n", 4.0 * SZ2 / s / 1e9, SZ2 >> 20);

        std::vector<uint8_t> hp(SZ2);
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 4; ++i) q.memcpy(b, hp.data(), SZ2).wait();
        t1 = std::chrono::steady_clock::now();
        s = std::chrono::duration<double>(t1 - t0).count();
        printf("memcpy h2d page %6.1f GB/s (4 x %zu MB)\n", 4.0 * SZ2 / s / 1e9, SZ2 >> 20);

        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 4; ++i) q.memcpy(h, a, SZ2).wait();
        t1 = std::chrono::steady_clock::now();
        s = std::chrono::duration<double>(t1 - t0).count();
        printf("memcpy d2h pin  %6.1f GB/s (4 x %zu MB)\n", 4.0 * SZ2 / s / 1e9, SZ2 >> 20);

        free(a, q); free(b, q); free(h, q);
    }

    // --- fp32 FMA compute probe (register-resident, ILP=8 chains) ---
    {
        const int NWI = 4096, CHAINS = 8, ITERS = 200000;
        double flops = (double)NWI * CHAINS * ITERS * 2.0;
        float* sink_ptr = (float*)malloc_device(sizeof(float), q);
        auto t0 = std::chrono::steady_clock::now();
        q.parallel_for(nd_range<1>(pad_to(NWI, 128), 128), [=](nd_item<1> it) {
            int gid = it.get_global_id(0);
            if (gid >= NWI) return;
            float acc[CHAINS];
            for (int c = 0; c < CHAINS; ++c) acc[c] = 1.f + 0.001f * (float)(gid * CHAINS + c);
            for (int i = 0; i < ITERS; ++i)
                for (int c = 0; c < CHAINS; ++c)
                    acc[c] = acc[c] * 1.0000001f + 0.5f;
            float sink = 0;
            for (int c = 0; c < CHAINS; ++c) sink += acc[c];
            if (sink == 12345.f) *sink_ptr = sink;  // keep chain live, never true
        }).wait_and_throw();
        auto t1 = std::chrono::steady_clock::now();
        double s = std::chrono::duration<double>(t1 - t0).count();
        printf("fma32 probe     %6.2f TFLOPS (%.2f GFLOP in %.1f ms)\n", flops / s / 1e12, flops / 1e9, s * 1e3);
        free(sink_ptr, q);
    }

    // --- launch overhead: empty kernel submit+wait ---
    {
        const int N = 200;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < N; ++i) q.single_task([=] { volatile int z = 0; (void)z; }).wait_and_throw();
        auto t1 = std::chrono::steady_clock::now();
        printf("launch overhead %6.2f us/empty-kernel (submit+wait, %d reps)\n",
               std::chrono::duration<double, std::micro>(t1 - t0).count() / N, N);
    }
    fflush(stdout);
}

// ============================================================================
// main
// ============================================================================
int main(int argc, char** argv) {
    std::string device_str, csv_path = "gemv_bench.csv";
    std::vector<std::string> shape_filter;
    bool do_list = false, quick = false, do_correct = true, do_dbgK = false;
    int reps_ms = 400;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) device_str = argv[++i];
        else if (a == "--csv" && i + 1 < argc) csv_path = argv[++i];
        else if (a == "--shape" && i + 1 < argc) shape_filter.push_back(argv[++i]);
        else if (a == "--list") do_list = true;
        else if (a == "--quick") quick = true;
        else if (a == "--no-correct") do_correct = false;
        else if (a == "--dbgK") do_dbgK = true;
        else if (a == "--reps-ms" && i + 1 < argc) reps_ms = atoi(argv[++i]);
        else { fprintf(stderr, "unknown arg: %s\n", a.c_str()); return 2; }
    }
    if (quick) reps_ms = std::min(reps_ms, 60);
    setvbuf(stdout, nullptr, _IOLBF, 0);

    auto shapes = shape_registry();
    if (do_list) {
        printf("%-22s %6s %7s %-8s %5s  role\n", "shape", "K", "N", "fmt", "tok");
        for (auto& s : shapes)
            printf("%-22s %6d %7d %-8s %5d  %s\n", s.name.c_str(), s.K, s.N,
                   qbb::fmt_meta(s.fmt).name, s.per_token, s.role.c_str());
        return 0;
    }
    if (device_str.empty()) { fprintf(stderr, "need --device <selector> (see sycl-ls)\n"); return 2; }

    g_csv_path = csv_path;

    // ---- device selection: manual enumeration (version-proof across
    //      selector-API changes; spec = "<backend>[:gpu[:idx]]", idx is
    //      0-based within that backend's GPU list; sycl-ls global ids like
    //      "opencl:gpu:1" are also accepted by falling back to idx-1) ----
    auto pick_device = [](const std::string& spec) -> device {
        std::string backend = spec.substr(0, spec.find(':'));
        size_t c2 = spec.find(':', backend.size() + 1);
        int idx = (c2 == std::string::npos) ? 0 : atoi(spec.c_str() + c2 + 1);
        sycl::backend be;
        if (backend == "level_zero" || backend == "ext_oneapi_level_zero")
            be = sycl::backend::ext_oneapi_level_zero;
        else if (backend == "opencl")
            be = sycl::backend::opencl;
        else {
            fprintf(stderr, "unknown backend '%s' (want level_zero|opencl)\n", backend.c_str());
            throw std::runtime_error("bad backend: " + backend);
        }
        std::vector<device> matching;
        for (auto& d : device::get_devices()) {
            if (!d.is_gpu()) continue;
            if (d.get_backend() != be) continue;
            matching.push_back(d);
        }
        if (idx >= 0 && idx < (int)matching.size()) return matching[idx];
        if (idx > 0 && idx - 1 < (int)matching.size()) return matching[idx - 1];  // sycl-ls global-id tolerance
        fprintf(stderr, "no %s gpu #%d (found %zu)\n", backend.c_str(), idx, matching.size());
        for (auto& d : device::get_devices())
            fprintf(stderr, "  [%d] %s\n", (int)d.get_backend(),
                    d.get_info<info::device::name>().c_str());
        throw std::runtime_error("device not found: " + spec);
    };
    device dev_sel;
    try {
        dev_sel = pick_device(device_str);
    } catch (std::exception& e) {
        fprintf(stderr, "device select failed: %s\n", e.what());
        return 3;
    }
    queue q{dev_sel, property::queue::enable_profiling{}};

    auto dv = q.get_device();
    auto dname = dv.get_info<info::device::name>();
    printf("== gemv_bench (arc-infer kernel lab) ==\n");
    printf("selector=%s device=\"%s\" driver=%s cu=%d gmem=%.1fGB lmem=%.0fMB ssg=[",
           device_str.c_str(), dname.c_str(),
           dv.get_info<info::device::driver_version>().c_str(),
           dv.get_info<info::device::max_compute_units>(),
           dv.get_info<info::device::global_mem_size>() / 1e9,
           dv.get_info<info::device::local_mem_size>() / 1e6);
    {
        auto ssg = dv.get_info<info::device::sub_group_sizes>();
        for (size_t i = 0; i < ssg.size(); ++i) printf("%s%u", i ? "," : "", (unsigned)ssg[i]);
    }
    printf("]\n");
    printf("build: icx=%s %s %s | roofline=%.0f GB/s | reps_ms=%d\n",
           GEMV_COMPILER_VER, __DATE__, __TIME__, ROOFLINE_GBS, reps_ms);
    fflush(stdout);

    if (do_dbgK) { run_dbgK(q); return 0; }
    if (do_correct) {
        printf("\n== CORRECTNESS (small instances, kernel vs CPU ref) ==\n");
        run_checks(q, device_str);
    }

    // ---- expert full tensors (shared by expert shapes) ----
    std::vector<uint8_t*> expert_W;  // gate, up, down full 256-expert tensors
    auto alloc_experts = [&](qbb::Fmt F, int K, int N, int nexp) {
        size_t mb = mat_bytes_of(F, K, N);
        uint8_t* p = (uint8_t*)malloc_device(mb * nexp, q);
        std::vector<uint8_t> host(mb * nexp);
        std::mt19937 rng(424242u + (uint32_t)mb);
        pack_matrix(F, host.data(), K, N, rng);
        // pack all experts with advancing rng
        for (int e = 1; e < nexp; ++e) pack_matrix(F, host.data() + (size_t)e * mb, K, N, rng);
        q.memcpy(p, host.data(), mb * nexp).wait();
        expert_W.push_back(p);
        return p;
    };

    // lazily allocate full expert tensors (needed by gather/fused variants)
    bool need_experts = false;
    for (auto& s : shapes)
        if (s.expert && (shape_filter.empty() ||
            std::find(shape_filter.begin(), shape_filter.end(), s.name) != shape_filter.end()))
            need_experts = true;
    if (need_experts) {
        alloc_experts(qbb::FMT_IQ2_XXS, 2048, 512, 256);  // expert gate
        alloc_experts(qbb::FMT_IQ2_XXS, 2048, 512, 256);  // expert up
        alloc_experts(qbb::FMT_IQ2_XS, 512, 2048, 256);   // expert down
    }

    // ---- shape loop ----
    for (auto& sd : shapes) {
        if (!shape_filter.empty() &&
            std::find(shape_filter.begin(), shape_filter.end(), sd.name) == shape_filter.end())
            continue;
        printf("\n== SHAPE %s [%s %d->%d] %s ==\n", sd.name.c_str(),
               qbb::fmt_meta(sd.fmt).name, sd.K, sd.N, sd.role.c_str());

        const size_t mb = mat_bytes_of(sd.fmt, sd.K, sd.N);
        const int nblk = nblk_of_shape(sd.fmt, sd.K);
        int split = pick_split(sd.N, nblk);
        // rotating copies to defeat cross-rep cache residency for small matrices
        int copies = (int)std::max<size_t>(1, std::min<size_t>(32, (256u << 20) / mb));
        if (sd.expert) copies = std::min(copies, 8);  // expert single-matrix: keep mem sane

        std::vector<uint8_t*> Wcop;
        std::mt19937 rng(97531u + (uint32_t)(mb & 0xFFFF));
        for (int c = 0; c < copies; ++c) {
            uint8_t* p = (uint8_t*)malloc_device(mb, q);
            std::vector<uint8_t> host(mb);
            pack_matrix(sd.fmt, host.data(), sd.K, sd.N, rng);
            q.memcpy(p, host.data(), mb).wait();
            Wcop.push_back(p);
        }
        std::vector<float> x(sd.K), y(sd.N), ypart((size_t)sd.N * split + 16);
        {
            std::uniform_real_distribution<float> ux(-0.5f, 0.5f);
            for (auto& v : x) v = ux(rng);
        }
        uint8_t* xd = (uint8_t*)malloc_device(sizeof(float) * sd.K, q);
        q.memcpy(xd, x.data(), sizeof(float) * sd.K).wait();
        float* xdev = (float*)xd;
        float* ydev = (float*)malloc_device(sizeof(float) * (sd.N + (size_t)sd.N * split + 16), q);

        double flops1 = 2.0 * sd.K * sd.N;
        uint64_t wb1 = mb;

        // stream + ceil (+ int8 for Q8_0)
        const char* variants[] = {"stream", "ceil"};
        for (const char* v : variants) {
            std::string variant = v;
            if (variant == "ceil" && sd.fmt == qbb::FMT_FP32) continue;  // identical for fp32
            auto fn = [&, variant](int rep) -> RepEvents {
                const uint8_t* W = Wcop[rep % copies];
                return submit_stream_rep(q, variant, sd.fmt, W, xdev, ydev, ydev + sd.N, sd.K, sd.N, split);
            };
            auto r = bench_config(q, sd.name, variant, device_str, dname, fn, copies, wb1, flops1, reps_ms);
            r.split = split;
            g_results.push_back(r);
            print_bench(r);
        }
        if (sd.fmt == qbb::FMT_Q8_0) {
            // int8 path: pre-quantize x per 32-block
            int nblk32 = sd.K / 32;
            std::vector<int8_t> xq(sd.K);
            std::vector<float> xs(nblk32);
            for (int b = 0; b < nblk32; ++b) {
                float mx = 1e-8f;
                for (int l = 0; l < 32; ++l) mx = std::max(mx, std::fabs(x[32 * b + l]));
                float sc = mx / 127.f;
                xs[b] = sc;
                for (int l = 0; l < 32; ++l) xq[32 * b + l] = (int8_t)std::lround(x[32 * b + l] / sc);
            }
            int8_t* xqd = (int8_t*)malloc_device(sd.K, q);
            float* xsd = (float*)malloc_device(sizeof(float) * nblk32, q);
            q.memcpy(xqd, xq.data(), sd.K).wait();
            q.memcpy(xsd, xs.data(), sizeof(float) * nblk32).wait();
            auto fn = [&, xqd, xsd](int rep) -> RepEvents {
                const uint8_t* W = Wcop[rep % copies];
                return submit_int8_rep(q, W, xqd, xsd, ydev, ydev + sd.N, sd.K, sd.N, split);
            };
            auto r = bench_config(q, sd.name, "int8", device_str, dname, fn, copies, wb1, flops1, reps_ms);
            r.split = split;
            g_results.push_back(r);
            print_bench(r);
            free(xqd, q); free(xsd, q);
        }

        // expert gather + fused variants (need full expert tensor)
        if (sd.expert) {
            // map shape -> which full tensor (index in expert_W): gate=0, up=1, down=2
            int ti = -1;
            if (sd.name == "expert_gate_iq2xxs") ti = 0;
            else if (sd.name == "expert_up_iq2xxs") ti = 1;
            else if (sd.name == "expert_down_iq2xs") ti = 2;
            if (ti >= 0 && (int)expert_W.size() > ti && expert_W[ti]) {
                const uint8_t* Wf = expert_W[ti];
                std::vector<int32_t> eid(64), eid_sh(8);  // 8 tokens x 8 slots (gather B<=8)
                std::mt19937 rng2(555 + ti);
                std::uniform_int_distribution<int> ue(0, 255);
                for (int b = 0; b < 8; ++b)
                    for (int s = 0; s < 8; ++s) eid[b * 8 + s] = ue(rng2);
                for (int s = 0; s < 8; ++s) eid_sh[s] = ue(rng2);
                int32_t* eidd = (int32_t*)malloc_device(sizeof(int32_t) * 64, q);
                q.memcpy(eidd, eid.data(), sizeof(int32_t) * 64).wait();
                int32_t* eidsh = (int32_t*)malloc_device(sizeof(int32_t) * 8, q);
                q.memcpy(eidsh, eid_sh.data(), sizeof(int32_t) * 8).wait();

                for (int B : {1, 8}) {
                    std::vector<float> xB((size_t)B * sd.K);
                    { std::uniform_real_distribution<float> ux(-0.5f, 0.5f);
                      for (auto& v : xB) v = ux(rng2); }
                    uint8_t* xbd = (uint8_t*)malloc_device(sizeof(float) * B * sd.K, q);
                    q.memcpy(xbd, xB.data(), sizeof(float) * B * sd.K).wait();
                    float* ybig = (float*)malloc_device(sizeof(float) * B * 8 * sd.N, q);
                    uint64_t wb = (uint64_t)mb * 8 * B;  // each (token,slot) matrix read
                    double fl = 2.0 * sd.K * sd.N * 8 * B;
                    auto fn = [&, xbd, ybig](int rep) -> RepEvents {
                        auto e = q.submit([&](handler& h) {
                            expert_gather_h(h, sd.fmt, Wf, eidd, (float*)xbd, ybig, sd.K, sd.N, B);
                        });
                        return {e, e};
                    };
                    char vname[32];
                    snprintf(vname, sizeof(vname), "gatherB%d", B);
                    auto r = bench_config(q, sd.name, vname, device_str, dname, fn, 1, wb, fl, reps_ms);
                    g_results.push_back(r);
                    print_bench(r);
                    free(xbd, q); free(ybig, q);
                }
                // ---- expert-path increment arms (2026-12-09): B=1 decode shape ----
                // ceil (dequant-math cost on the gather pattern) / raw (load-pattern
                // ceiling) / v2k (split-K restructure candidate). See record:
                // results/kernel-expert-path/README.md
                if (sd.K == 2048 || sd.K == 512) {
                    const int B1 = 1;
                    std::vector<float> xB1(sd.K);
                    { std::uniform_real_distribution<float> ux(-0.5f, 0.5f);
                      for (auto& v : xB1) v = ux(rng2); }
                    uint8_t* xbd1 = (uint8_t*)malloc_device(sizeof(float) * B1 * sd.K, q);
                    q.memcpy(xbd1, xB1.data(), sizeof(float) * B1 * sd.K).wait();
                    float* x1 = (float*)xbd1;
                    uint64_t wb1g = (uint64_t)mb * 8 * B1;
                    double fl1g = 2.0 * sd.K * sd.N * 8 * B1;
                    {   // ceil probe: same loads+mapping, dequant arithmetic off
                        float* ybig = (float*)malloc_device(sizeof(float) * B1 * 8 * sd.N, q);
                        auto fn = [&, ybig](int rep) -> RepEvents {
                            auto e = q.submit([&](handler& h) {
                                expert_gather_h(h, sd.fmt, Wf, eidd, x1, ybig, sd.K, sd.N, B1, false);
                            });
                            return {e, e};
                        };
                        auto r = bench_config(q, sd.name, "gatherB1ceil", device_str, dname, fn, 1, wb1g, fl1g, reps_ms);
                        g_results.push_back(r);
                        print_bench(r);
                        free(ybig, q);
                    }
                    {   // raw load-pattern probe (not a correctness variant)
                        float* ybig = (float*)malloc_device(sizeof(float) * B1 * 8 * sd.N, q);
                        auto fn = [&, ybig](int rep) -> RepEvents {
                            auto e = q.submit([&](handler& h) {
                                expert_gather_raw_h(h, sd.fmt, Wf, eidd, x1, ybig, sd.K, sd.N, B1);
                            });
                            return {e, e};
                        };
                        auto r = bench_config(q, sd.name, "gatherB1raw", device_str, dname, fn, 1, wb1g, fl1g, reps_ms);
                        g_results.push_back(r);
                        print_bench(r);
                        free(ybig, q);
                    }
                    {   // v2k split-K candidate (main kernel + split-K reduce, one rep)
                        const int RS = gather_rs_for(nblk);
                        float* ypart = (float*)malloc_device(sizeof(float) * (size_t)B1 * 8 * sd.N * RS, q);
                        float* yfin = (float*)malloc_device(sizeof(float) * (size_t)B1 * 8 * sd.N, q);
                        const int nout = B1 * 8 * sd.N;
                        auto fn = [&, RS, ypart, yfin, nout](int rep) -> RepEvents {
                            auto e1 = q.submit([&](handler& h) {
                                expert_gather_v2k_h(h, sd.fmt, Wf, eidd, x1, ypart, sd.K, sd.N, B1, RS);
                            });
                            auto e2 = q.submit([&](handler& h) {
                                h.depends_on(e1);
                                reduce_kernel_h(h, ypart, yfin, nout, RS);
                            });
                            return {e1, e2};
                        };
                        auto r = bench_config(q, sd.name, "gatherB1v2k", device_str, dname, fn, 1, wb1g, fl1g, reps_ms);
                        r.split = RS;
                        g_results.push_back(r);
                        print_bench(r);
                        free(ypart, q); free(yfin, q);
                    }
                    {   // v2k + ceil (dequant math off at FULL coverage — isolates
                        // the compute tax from distribution; includes reduce kernel)
                        const int RS = gather_rs_for(nblk);
                        float* ypart = (float*)malloc_device(sizeof(float) * (size_t)B1 * 8 * sd.N * RS, q);
                        float* yfin = (float*)malloc_device(sizeof(float) * (size_t)B1 * 8 * sd.N, q);
                        const int nout = B1 * 8 * sd.N;
                        auto fn = [&, RS, ypart, yfin, nout](int rep) -> RepEvents {
                            auto e1 = q.submit([&](handler& h) {
                                expert_gather_v2k_h(h, sd.fmt, Wf, eidd, x1, ypart, sd.K, sd.N, B1, RS, false);
                            });
                            auto e2 = q.submit([&](handler& h) {
                                h.depends_on(e1);
                                reduce_kernel_h(h, ypart, yfin, nout, RS);
                            });
                            return {e1, e2};
                        };
                        auto r = bench_config(q, sd.name, "gatherB1v2kceil", device_str, dname, fn, 1, wb1g, fl1g, reps_ms);
                        r.split = RS;
                        g_results.push_back(r);
                        print_bench(r);
                        free(ypart, q); free(yfin, q);
                    }
                    {   // v2k + RAW trivial math (machine ceiling at full coverage)
                        const int RS = gather_rs_for(nblk);
                        float* ypart = (float*)malloc_device(sizeof(float) * (size_t)B1 * 8 * sd.N * RS, q);
                        float* yfin = (float*)malloc_device(sizeof(float) * (size_t)B1 * 8 * sd.N, q);
                        const int nout = B1 * 8 * sd.N;
                        auto fn = [&, RS, ypart, yfin, nout](int rep) -> RepEvents {
                            auto e1 = q.submit([&](handler& h) {
                                expert_gather_v2k_raw_h(h, sd.fmt, Wf, eidd, x1, ypart, sd.K, sd.N, B1, RS);
                            });
                            auto e2 = q.submit([&](handler& h) {
                                h.depends_on(e1);
                                reduce_kernel_h(h, ypart, yfin, nout, RS);
                            });
                            return {e1, e2};
                        };
                        auto r = bench_config(q, sd.name, "gatherB1v2kraw", device_str, dname, fn, 1, wb1g, fl1g, reps_ms);
                        r.split = RS;
                        g_results.push_back(r);
                        print_bench(r);
                        free(ypart, q); free(yfin, q);
                    }
                    {   // v3 / v3b dequant restructure at the BASELINE mapping
                        for (int mode : {1, 2}) {
                            char vn[32];
                            snprintf(vn, sizeof(vn), mode == 1 ? "gatherB1v3" : "gatherB1v3b");
                            float* ybig = (float*)malloc_device(sizeof(float) * B1 * 8 * sd.N, q);
                            auto fn = [&, ybig, mode](int rep) -> RepEvents {
                                auto e = q.submit([&](handler& h) {
                                    expert_gather_h(h, sd.fmt, Wf, eidd, x1, ybig, sd.K, sd.N, B1, true, mode);
                                });
                                return {e, e};
                            };
                            auto r = bench_config(q, sd.name, vn, device_str, dname, fn, 1, wb1g, fl1g, reps_ms);
                            g_results.push_back(r);
                            print_bench(r);
                            free(ybig, q);
                        }
                    }
                    {   // v2k + v3/v3b (split-K distribution x restructured dequant)
                        const int RS = gather_rs_for(nblk);
                        float* ypart = (float*)malloc_device(sizeof(float) * (size_t)B1 * 8 * sd.N * RS, q);
                        float* yfin = (float*)malloc_device(sizeof(float) * (size_t)B1 * 8 * sd.N, q);
                        const int nout = B1 * 8 * sd.N;
                        for (int mode : {1, 2}) {
                            char vn[32];
                            snprintf(vn, sizeof(vn), mode == 1 ? "gatherB1v2kv3" : "gatherB1v2kv3b");
                            auto fn = [&, RS, ypart, yfin, nout, mode](int rep) -> RepEvents {
                                auto e1 = q.submit([&](handler& h) {
                                    expert_gather_v2k_h(h, sd.fmt, Wf, eidd, x1, ypart, sd.K, sd.N, B1, RS, true, mode);
                                });
                                auto e2 = q.submit([&](handler& h) {
                                    h.depends_on(e1);
                                    reduce_kernel_h(h, ypart, yfin, nout, RS);
                                });
                                return {e1, e2};
                            };
                            auto r = bench_config(q, sd.name, vn, device_str, dname, fn, 1, wb1g, fl1g, reps_ms);
                            r.split = RS;
                            g_results.push_back(r);
                            print_bench(r);
                        }
                        free(ypart, q); free(yfin, q);
                    }
                    // ---- F-EP2-A (S0): production-shape gates + V0/V1 timing arms ----
                    // (a) bitwise: V1 arms == V0 arm on the REAL tensors (full outputs);
                    // (b) exactness: sampled outputs vs double-ref from re-packed expert
                    //     bytes (deterministic rng replay of alloc_experts) + the same
                    //     q8_1-mirror activations (§5.1.1, production shapes, D6);
                    // (c) timing arms: v2k mapping x q8_1 mirror, same window as the
                    //     ceiling anchors (D1/D4). Gates run before timing (checks-first
                    //     contract preserved).
                    {
                        const int RSf = gather_rs_for(nblk);
                        const bool is_xxs = (sd.fmt == qbb::FMT_IQ2_XXS);
                        q81_act act;
                        quantize_q81_mirror(xB1.data(), sd.K, act);
                        int8_t* act8d = (int8_t*)malloc_device(act.qs.size(), q);
                        q.memcpy(act8d, act.qs.data(), act.qs.size()).wait();
                        float* actdsd = (float*)malloc_device(act.ds.size() * sizeof(float), q);
                        q.memcpy(actdsd, act.ds.data(), act.ds.size() * sizeof(float)).wait();
                        const int nout = B1 * 8 * sd.N;
                        float* ypart = (float*)malloc_device(sizeof(float) * (size_t)nout * RSf, q);
                        float* yfin = (float*)malloc_device(sizeof(float) * (size_t)nout, q);
                        std::vector<std::pair<int, const char*>> arms = is_xxs
                            ? std::vector<std::pair<int, const char*>>{
                                  {0, "gatherB1v0prodxxs"}, {1, "gatherB1v1a"}, {2, "gatherB1v1b"},
                                  {3, "gatherB1v1c"}, {4, "gatherB1v1d"}, {5, "gatherB1v1e"}}
                            : std::vector<std::pair<int, const char*>>{
                                  {10, "gatherB1v0prodxs"}, {11, "gatherB1v1b"}, {12, "gatherB1v1c"}, {13, "gatherB1v1e"}};
                        auto run_variant = [&](int var, std::vector<float>& out) {
                            auto e1 = q.submit([&](handler& h) {
                                expert_gather_v2k_q81_h(h, sd.fmt, Wf, eidd, act8d, actdsd, ypart,
                                                        sd.K, sd.N, B1, RSf, var);
                            });
                            auto e2 = q.submit([&](handler& h) {
                                h.depends_on(e1); reduce_kernel_h(h, ypart, yfin, nout, RSf);
                            });
                            (void)e2;
                            q.wait_and_throw();
                            out.resize((size_t)nout);
                            q.memcpy(out.data(), yfin, sizeof(float) * (size_t)nout).wait();
                        };
                        // (a) bitwise gate
                        std::vector<float> y0;
                        run_variant(arms[0].first, y0);
                        for (size_t vi = 1; vi < arms.size(); ++vi) {
                            std::vector<float> yv;
                            run_variant(arms[vi].first, yv);
                            const bool bit = (y0 == yv);
                            printf("CHECK %-34s %s (bitwise vs %s, %d floats, production shape)\n",
                                   arms[vi].second, bit ? "PASS" : "FAIL", arms[0].second, nout);
                            fflush(stdout);
                        }
                        // (b) exactness gate (sampled; replay alloc_experts' rng chain
                        //     for byte-exact host weights — same seed sequence)
                        {
                            std::vector<uint8_t> W0(mb * 256);
                            std::mt19937 rng0(424242u + (uint32_t)mb);
                            pack_matrix(sd.fmt, W0.data(), sd.K, sd.N, rng0);
                            for (int e = 1; e < 256; ++e)
                                pack_matrix(sd.fmt, W0.data() + (size_t)e * mb, sd.K, sd.N, rng0);
                            std::vector<float> row(sd.K);
                            const int nsm = 8;
                            double max_abs = 0, max_ref = 0, max_rel = 0;
                            for (int t = 0; t < nsm; ++t) {
                                const int bs = t;                     // B=1: slots 0..7
                                const int r = (t * 131 + 7) % sd.N;   // spread rows
                                const int e = eid[bs];
                                ref_dequant_row(sd.fmt, W0.data() + (size_t)e * mb
                                                        + (size_t)r * row_bytes_of(sd.fmt, sd.K),  // B3 fix
                                                row.data(), sd.K);
                                double a = 0;
                                for (int k = 0; k < sd.K; ++k)
                                    a += (double)row[k] * (double)act.qs[(size_t)k] * (double)act.ds[k / 32];
                                const double got = (double)y0[(size_t)bs * sd.N + r];
                                max_abs = std::max(max_abs, std::fabs(a - got));
                                max_ref = std::max(max_ref, std::fabs(a));
                                if (std::fabs(a) > 1e-9)
                                    max_rel = std::max(max_rel, std::fabs(a - got) / std::fabs(a));
                            }
                            const bool ok = max_abs <= 1e-3 * max_ref + 1e-5;
                            printf("CHECK %-34s max_abs=%.3e max_ref=%.3e max_rel=%.3e tol=%.3e %s (sampled %d, production shape)\n",
                                   (std::string("fep2-exact-") + (is_xxs ? "xxs" : "xs") + "[prod]").c_str(),
                                   max_abs, max_ref, max_rel, 1e-3 * max_ref + 1e-5, ok ? "PASS" : "FAIL", nsm);
                            fflush(stdout);
                        }
                        // GPU clock warmup burn: the gate's host-side work (exactness
                        // re-pack) + any idle gap leaves the GPU downclocked; run-1
                        // showed the first timed arm's med ramp-contaminated (V0 p1
                        // 32.8us/sd8.4 vs p2 25.7us/sd3.9 — arm-position artifact,
                        // NOT window contention: probes stable 5.3s). Burn ~100 ms
                        // of the V0 kernel back-to-back (host submits overlap the
                        // queue) so every timed arm starts hot. r2 addition (D7).
                        for (int i = 0; i < 3000; ++i) {
                            q.submit([&](handler& h) {
                                expert_gather_v2k_q81_h(h, sd.fmt, Wf, eidd, act8d, actdsd, ypart,
                                                        sd.K, sd.N, B1, RSf, arms[0].first);
                            });
                        }
                        q.wait_and_throw();
                        // (c) timing arms
                        for (size_t vi = 0; vi < arms.size(); ++vi) {
                            const int var = arms[vi].first;
                            const char* vn = arms[vi].second;
                            auto fn = [&, var](int rep) -> RepEvents {
                                auto e1 = q.submit([&](handler& h) {
                                    expert_gather_v2k_q81_h(h, sd.fmt, Wf, eidd, act8d, actdsd, ypart,
                                                            sd.K, sd.N, B1, RSf, var);
                                });
                                auto e2 = q.submit([&](handler& h) {
                                    h.depends_on(e1);
                                    reduce_kernel_h(h, ypart, yfin, nout, RSf);
                                });
                                return {e1, e2};
                            };
                            auto r = bench_config(q, sd.name, vn, device_str, dname, fn, 1, wb1g, fl1g, reps_ms);
                            r.split = RSf;
                            g_results.push_back(r);
                            print_bench(r);
                        }
                        free(ypart, q); free(yfin, q); free(act8d, q); free(actdsd, q);
                    }
                    // ---- INT2 DPAS arms (2026-12-13): native s2/s4 XMX DPAS
                    // vs the F-EP2 v1b baseline (same window, same activations).
                    // Layout (a) = IQ2 repack (per-32 scale: s2 lossy 4-level +
                    // s4 near-lossless), (b) = PQ2_0-native (per-128, PR #294
                    // structure). Gates: repack fidelity (evidence), kernel-vs-
                    // repack-ref exactness (PASS/FAIL), warmup burn, then timing.
                    {
                        const int nb32 = sd.K / 32;
                        const int nb128 = sd.K / 128;
                        // host expert bytes — same rng chain as alloc_experts
                        std::vector<uint8_t> Wh((size_t)mb * 256);
                        {
                            std::mt19937 rng0(424242u + (uint32_t)mb);
                            pack_matrix(sd.fmt, Wh.data(), sd.K, sd.N, rng0);
                            for (int e = 1; e < 256; ++e)
                                pack_matrix(sd.fmt, Wh.data() + (size_t)e * mb, sd.K, sd.N, rng0);
                        }
                        // (a) s2 + (a') s4 repack, all 256 experts
                        std::vector<uint8_t>  codes2((size_t)256 * sd.N * nb32 * 8, 0);
                        std::vector<uint16_t> scal2((size_t)256 * sd.N * nb32, 0);
                        std::vector<uint8_t>  codes4((size_t)256 * sd.N * nb32 * 16, 0);
                        std::vector<uint16_t> scal4((size_t)256 * sd.N * nb32, 0);
                        for (int e = 0; e < 256; ++e) {
                            const uint8_t* We = Wh.data() + (size_t)e * mb;
                            repack_iq2_s2(sd.fmt, We, sd.K, sd.N,
                                          codes2.data() + (size_t)e * sd.N * nb32 * 8,
                                          scal2.data() + (size_t)e * sd.N * nb32);
                            repack_iq2_s4(sd.fmt, We, sd.K, sd.N,
                                          codes4.data() + (size_t)e * sd.N * nb32 * 16,
                                          scal4.data() + (size_t)e * sd.N * nb32);
                        }
                        // (b) PQ2_0-native synthetic (advancing rng chain)
                        std::vector<uint8_t>  codesp((size_t)256 * sd.N * nb128 * 32, 0);
                        std::vector<uint16_t> scalp((size_t)256 * sd.N * nb128, 0);
                        {
                            std::mt19937 rngp(31337u + (uint32_t)mb);
                            repack_2bit tmp;
                            for (int e = 0; e < 256; ++e) {
                                pack_pq2_0(sd.K, sd.N, tmp, rngp);
                                memcpy(codesp.data() + (size_t)e * sd.N * nb128 * 32,
                                       tmp.codes.data(), tmp.codes.size());
                                memcpy(scalp.data() + (size_t)e * sd.N * nb128,
                                       tmp.scales.data(), tmp.scales.size() * sizeof(uint16_t));
                            }
                        }
                        // device buffers
                        uint8_t*  c2d = (uint8_t*)malloc_device(codes2.size(), q);
                        uint16_t* s2d = (uint16_t*)malloc_device(scal2.size() * sizeof(uint16_t), q);
                        uint8_t*  c4d = (uint8_t*)malloc_device(codes4.size(), q);
                        uint16_t* s4d = (uint16_t*)malloc_device(scal4.size() * sizeof(uint16_t), q);
                        uint8_t*  cpd = (uint8_t*)malloc_device(codesp.size(), q);
                        uint16_t* spd = (uint16_t*)malloc_device(scalp.size() * sizeof(uint16_t), q);
                        q.memcpy(c2d, codes2.data(), codes2.size()).wait();
                        q.memcpy(s2d, scal2.data(), scal2.size() * sizeof(uint16_t)).wait();
                        q.memcpy(c4d, codes4.data(), codes4.size()).wait();
                        q.memcpy(s4d, scal4.data(), scal4.size() * sizeof(uint16_t)).wait();
                        q.memcpy(cpd, codesp.data(), codesp.size()).wait();
                        q.memcpy(spd, scalp.data(), scalp.size() * sizeof(uint16_t)).wait();
                        // activations: q8_1 mirror (per-32, = the baseline's) + per-128 (PR #294)
                        q81_act act;
                        quantize_q81_mirror(xB1.data(), sd.K, act);
                        p128_act actp;
                        quantize_p128(xB1.data(), sd.K, actp);
                        std::vector<int8_t> a8buf((size_t)8 * sd.K, 0);
                        memcpy(a8buf.data(), act.qs.data(), (size_t)sd.K);
                        int8_t* a8d = (int8_t*)malloc_device(a8buf.size(), q);
                        q.memcpy(a8d, a8buf.data(), a8buf.size()).wait();
                        float* dsd = (float*)malloc_device(act.ds.size() * sizeof(float), q);
                        q.memcpy(dsd, act.ds.data(), act.ds.size() * sizeof(float)).wait();
                        std::vector<int8_t> a8pbuf((size_t)8 * sd.K, 0);
                        memcpy(a8pbuf.data(), actp.qs.data(), (size_t)sd.K);
                        int8_t* a8pd = (int8_t*)malloc_device(a8pbuf.size(), q);
                        q.memcpy(a8pd, a8pbuf.data(), a8pbuf.size()).wait();
                        float* dspd = (float*)malloc_device(actp.ds.size() * sizeof(float), q);
                        q.memcpy(dspd, actp.ds.data(), actp.ds.size() * sizeof(float)).wait();
                        const int nout = 8 * sd.N;
                        const int n_row_tiles = sd.N / 16;
                        const int n_tiles = 8 * n_row_tiles;
                        // (1) repack fidelity (evidence; sampled rows, expert 0)
                        {
                            repack_2bit rp2{codes2, scal2}, rp4{codes4, scal4};
                            double mr2, me2, mr4, me4;
                            repack_err(sd.fmt, Wh.data(), rp2, sd.K, sd.N, 8, mr2, me2);
                            repack_err(sd.fmt, Wh.data(), rp4, sd.K, sd.N, 16, mr4, me4);
                            printf("CHECK %-34s s2 max_rel=%.3e mean_rel=%.3e | s4 max_rel=%.3e mean_rel=%.3e (repack fidelity vs codebook, sampled rows)\n",
                                   "int2-repack-err", mr2, me2, mr4, me4);
                            fflush(stdout);
                        }
                        // (2) exactness gates: kernel vs repack CPU reference (double)
                        auto run_arm = [&](int arm, std::vector<float>& out, int& S_out,
                                           float* ypart, float* yfin) {
                            int S;
                            const uint32_t* wq; const uint16_t* wd;
                            const uint32_t* a8; const float* ads;
                            if (arm == 0) {
                                S = int2x::int2_pick_split(n_tiles, nb32);
                                wq = (const uint32_t*)c2d; wd = (const uint16_t*)s2d;
                                a8 = (const uint32_t*)a8d; ads = dsd;
                            } else if (arm == 1) {
                                S = int2x::int2_pick_split(n_tiles, nb32);
                                wq = (const uint32_t*)c4d; wd = (const uint16_t*)s4d;
                                a8 = (const uint32_t*)a8d; ads = dsd;
                            } else {
                                S = int2x::int2_pick_split(n_tiles, nb128);
                                wq = (const uint32_t*)cpd; wd = (const uint16_t*)spd;
                                a8 = (const uint32_t*)a8pd; ads = dspd;
                            }
                            S_out = S;
                            auto e1 = q.submit([&](handler& h) {
                                if (arm == 2)      int2x::int2_p128_launch(h, wq, wd, eidd, a8, ads, ypart, sd.K, sd.N, S);
                                else if (arm == 0) int2x::int2_r32_launch<int2x::dpas_arg::s2>(h, wq, wd, eidd, a8, ads, ypart, sd.K, sd.N, S);
                                else               int2x::int2_r32_launch<int2x::dpas_arg::s4>(h, wq, wd, eidd, a8, ads, ypart, sd.K, sd.N, S);
                            });
                            auto e2 = q.submit([&](handler& h) {
                                h.depends_on(e1);
                                reduce_kernel_h(h, ypart, yfin, nout, S);
                            });
                            (void)e2;
                            q.wait_and_throw();
                            out.resize((size_t)nout);
                            q.memcpy(out.data(), yfin, sizeof(float) * (size_t)nout).wait();
                        };
                        {
                            std::vector<float> y2, y4, yp;
                            int S2 = 0, S4 = 0, Sp = 0;
                            float* ypb2 = (float*)malloc_device(sizeof(float) * (size_t)nout * 16, q);
                            float* yfb2 = (float*)malloc_device(sizeof(float) * (size_t)nout, q);
                            run_arm(0, y2, S2, ypb2, yfb2);
                            run_arm(1, y4, S4, ypb2, yfb2);
                            run_arm(2, yp, Sp, ypb2, yfb2);
                            free(ypb2, q); free(yfb2, q);
                            // s2/s4 ref: per-32 groups, q8_1 activation (double)
                            const int nsm = 8;
                            double max_abs = 0, max_ref = 0, max_rel = 0;
                            for (int t = 0; t < nsm; ++t) {
                                const int slot = t;  // B=1: slots 0..7
                                const int r = (t * 131 + 7) % sd.N;
                                const int e = eid[slot];
                                double a2 = 0, a4 = 0;
                                for (int g = 0; g < nb32; ++g) {
                                    const float s2v = qbb::f16_to_f32(scal2[(size_t)e * sd.N * nb32 + (size_t)r * nb32 + g]);
                                    const float s4v = qbb::f16_to_f32(scal4[(size_t)e * sd.N * nb32 + (size_t)r * nb32 + g]);
                                    const uint8_t* cp2 = codes2.data() + ((size_t)e * sd.N + r) * nb32 * 8 + (size_t)g * 8;
                                    const uint8_t* cp4 = codes4.data() + ((size_t)e * sd.N + r) * nb32 * 16 + (size_t)g * 16;
                                    double i2 = 0, i4 = 0;
                                    for (int i = 0; i < 32; ++i) {
                                        const int st = (cp2[i >> 2] >> (2 * (i & 3))) & 3;
                                        const int v2 = (st == 3) ? -2 : st - 1;
                                        const int nib = (cp4[i >> 1] >> (4 * (i & 1))) & 0xF;
                                        const int v4 = (nib & 8) ? nib - 16 : nib;
                                        const int a8v = act.qs[(size_t)32 * g + i];
                                        i2 += (double)v2 * a8v;
                                        i4 += (double)v4 * a8v;
                                    }
                                    a2 += (double)s2v * (double)act.ds[g] * i2;
                                    a4 += (double)s4v * (double)act.ds[g] * i4;
                                }
                                const double got2 = (double)y2[(size_t)slot * sd.N + r];
                                const double got4 = (double)y4[(size_t)slot * sd.N + r];
                                max_abs = std::max(max_abs, std::max(std::fabs(a2 - got2), std::fabs(a4 - got4)));
                                max_ref = std::max(max_ref, std::max(std::fabs(a2), std::fabs(a4)));
                                if (std::fabs(a2) > 1e-9) max_rel = std::max(max_rel, std::fabs(a2 - got2) / std::fabs(a2));
                                if (std::fabs(a4) > 1e-9) max_rel = std::max(max_rel, std::fabs(a4 - got4) / std::fabs(a4));
                            }
                            const bool ok = max_abs <= 1e-3 * max_ref + 1e-5;
                            printf("CHECK %-34s max_abs=%.3e max_ref=%.3e max_rel=%.3e tol=%.3e %s (s2+s4 vs repack ref, sampled %d)\n",
                                   "int2-exact-r32[prod]", max_abs, max_ref, max_rel, 1e-3 * max_ref + 1e-5, ok ? "PASS" : "FAIL", nsm);
                            fflush(stdout);
                            // p128 ref: per-128 groups, per-128 activation (double)
                            double mp_abs = 0, m_ref = 0, m_rel = 0;
                            for (int t = 0; t < nsm; ++t) {
                                const int slot = t;
                                const int r = (t * 131 + 7) % sd.N;
                                const int e = eid[slot];
                                double a = 0;
                                for (int b = 0; b < nb128; ++b) {
                                    const float s = qbb::f16_to_f32(scalp[(size_t)e * sd.N * nb128 + (size_t)r * nb128 + b]);
                                    const uint8_t* cp = codesp.data() + ((size_t)e * sd.N + r) * nb128 * 32 + (size_t)b * 32;
                                    double inner = 0;
                                    for (int i = 0; i < 128; ++i) {
                                        const int st = (cp[i >> 2] >> (2 * (i & 3))) & 3;
                                        const int v = (st == 3) ? -2 : st - 1;
                                        inner += (double)v * (double)actp.qs[(size_t)128 * b + i];
                                    }
                                    a += (double)s * (double)actp.ds[b] * inner;
                                }
                                const double got = (double)yp[(size_t)slot * sd.N + r];
                                mp_abs = std::max(mp_abs, std::fabs(a - got));
                                m_ref = std::max(m_ref, std::fabs(a));
                                if (std::fabs(a) > 1e-9) m_rel = std::max(m_rel, std::fabs(a - got) / std::fabs(a));
                            }
                            const bool okp = mp_abs <= 1e-3 * m_ref + 1e-5;
                            printf("CHECK %-34s max_abs=%.3e max_ref=%.3e max_rel=%.3e tol=%.3e %s (pq2-native vs ref, sampled %d)\n",
                                   "int2-exact-p128[prod]", mp_abs, m_ref, m_rel, 1e-3 * m_ref + 1e-5, okp ? "PASS" : "FAIL", nsm);
                            fflush(stdout);
                        }
                        // (3) warmup burn (D7 ramp-contamination guard) + timing
                        {
                            const int S_burn = int2x::int2_pick_split(n_tiles, nb32);
                            float* ypb = (float*)malloc_device(sizeof(float) * (size_t)nout * S_burn, q);
                            for (int i = 0; i < 3000; ++i) {
                                q.submit([&](handler& h) {
                                    int2x::int2_r32_launch<int2x::dpas_arg::s2>(
                                        h, (const uint32_t*)c2d, (const uint16_t*)s2d, eidd,
                                        (const uint32_t*)a8d, dsd, ypb, sd.K, sd.N, S_burn);
                                });
                            }
                            q.wait_and_throw();
                            free(ypb, q);
                        }
                        for (int arm = 0; arm < 3; ++arm) {
                            int S = 0;
                            const uint32_t* wq; const uint16_t* wd;
                            const uint32_t* a8; const float* ads;
                            uint64_t wb;
                            const char* vname;
                            if (arm == 0) {
                                S = int2x::int2_pick_split(n_tiles, nb32);
                                wq = (const uint32_t*)c2d; wd = (const uint16_t*)s2d;
                                a8 = (const uint32_t*)a8d; ads = dsd;
                                wb = (uint64_t)8 * sd.N * nb32 * 10;   // 8B codes + 2B fp16 scale / 32 w
                                vname = "gatherB1int2r32";
                            } else if (arm == 1) {
                                S = int2x::int2_pick_split(n_tiles, nb32);
                                wq = (const uint32_t*)c4d; wd = (const uint16_t*)s4d;
                                a8 = (const uint32_t*)a8d; ads = dsd;
                                wb = (uint64_t)8 * sd.N * nb32 * 18;   // 16B codes + 2B scale / 32 w
                                vname = "gatherB1int2s4";
                            } else {
                                S = int2x::int2_pick_split(n_tiles, nb128);
                                wq = (const uint32_t*)cpd; wd = (const uint16_t*)spd;
                                a8 = (const uint32_t*)a8pd; ads = dspd;
                                wb = (uint64_t)8 * sd.N * nb128 * 34;  // PQ2_0: 34 B / 128 w
                                vname = "gatherB1int2p128";
                            }
                            float* ypart = (float*)malloc_device(sizeof(float) * (size_t)nout * S, q);
                            float* yfin = (float*)malloc_device(sizeof(float) * (size_t)nout, q);
                            auto fn = [&, arm, wq, wd, a8, ads, ypart, yfin, S, vname](int rep) -> RepEvents {
                                auto e1 = q.submit([&](handler& h) {
                                    if (arm == 2)      int2x::int2_p128_launch(h, wq, wd, eidd, a8, ads, ypart, sd.K, sd.N, S);
                                    else if (arm == 0) int2x::int2_r32_launch<int2x::dpas_arg::s2>(h, wq, wd, eidd, a8, ads, ypart, sd.K, sd.N, S);
                                    else               int2x::int2_r32_launch<int2x::dpas_arg::s4>(h, wq, wd, eidd, a8, ads, ypart, sd.K, sd.N, S);
                                });
                                auto e2 = q.submit([&](handler& h) {
                                    h.depends_on(e1);
                                    reduce_kernel_h(h, ypart, yfin, nout, S);
                                });
                                return {e1, e2};
                            };
                            auto r = bench_config(q, sd.name, vname, device_str, dname, fn, 1, wb, fl1g, reps_ms);
                            r.split = S;
                            g_results.push_back(r);
                            print_bench(r);
                            free(ypart, q); free(yfin, q);
                        }
                        // ---- fp16-packed 2-bit lane (2026-12-14): routes 2+3 ----
                        // The same s2-repack bytes (c2d/s2d — 8 codes per fp16
                        // word) + the q8_1-mirror activation: route 2 (ESIMD
                        // SIMD16) consumes the mirror widened to fp32 (host-side,
                        // exact), route 3 (fp16-mingled DPAS) the mirror RNE-
                        // rounded to fp16 (the DPAS A operand). CHECKs vs the
                        // repack reference (double) carry the same fp16 mingled-
                        // weight bits (RNE of the exact 13-bit product); the
                        // tol (1e-3, the int2-exact form) stamps the fp32-
                        // accumulation-vs-double delta — measured ~1e-7.
                        {
                            std::vector<float> a32((size_t)sd.K);
                            std::vector<sycl::half> a16((size_t)sd.K);
                            for (int k = 0; k < sd.K; ++k) {
                                const float v = (float)act.qs[k] * act.ds[k / 32];
                                a32[k] = v;
                                a16[k] = sycl::half(v);
                            }
                            float* a32d = (float*)malloc_device(a32.size() * sizeof(float), q);
                            q.memcpy(a32d, a32.data(), a32.size() * sizeof(float)).wait();
                            sycl::half* a16d = (sycl::half*)malloc_device(a16.size() * sizeof(sycl::half), q);
                            q.memcpy(a16d, a16.data(), a16.size() * sizeof(sycl::half)).wait();
                            const int S_f = int2x::int2_pick_split(n_tiles, nb32);
                            const uint64_t wb_f = (uint64_t)8 * sd.N * nb32 * 10;  // same bytes as int2r32
                            // (1) correctness: kernel vs repack reference (sampled rows)
                            {
                                const int nsm = 8;
                                double m2 = 0, r2 = 0, mr2 = 0, m3 = 0, r3 = 0, mr3 = 0;
                                std::vector<float> y2((size_t)nout, 0.f), y3((size_t)nout, 0.f);
                                {
                                    float* yp = (float*)malloc_device(sizeof(float) * (size_t)nout * S_f, q);
                                    float* yf = (float*)malloc_device(sizeof(float) * (size_t)nout, q);
                                    // the kernel writes only the ks==0 slot (the SLM reduce lands there);
                                    // zero the split-K buffer so the reduce's stale-slot sum is exact
                                    q.memset(yp, 0, sizeof(float) * (size_t)nout * S_f).wait();
                                    float* dbgp = (float*)malloc_device(sizeof(float) * (size_t)16 * nb32, q);
                                    q.memset(dbgp, 0, sizeof(float) * (size_t)16 * nb32).wait();
                                    uint32_t* dbg4p = (uint32_t*)malloc_device(sizeof(uint32_t) * (size_t)16 * 128, q);
                                    q.memset(dbg4p, 0, sizeof(uint32_t) * (size_t)16 * 128).wait();
                                    float* dbg3p = (float*)malloc_device(sizeof(float) * (size_t)16 * nb32, q);
                                    q.memset(dbg3p, 0, sizeof(float) * (size_t)16 * nb32).wait();
                                    auto e1 = q.submit([&](handler& h) {
                                        fp16x::esimd_launch(h, (const uint32_t*)c2d, (const uint16_t*)s2d,
                                                            eidd, a32d, yp, sd.K, sd.N, S_f, dbgp, dbg4p, dbg3p);
                                    });
                                    auto e2 = q.submit([&](handler& h) {
                                        h.depends_on(e1);
                                        reduce_kernel_h(h, yp, yf, nout, S_f);
                                    });
                                    (void)e2;
                                    q.wait_and_throw();
                                    q.memcpy(y2.data(), yf, sizeof(float) * (size_t)nout).wait();
                                    free(yp, q); free(yf, q); free(dbgp, q); free(dbg4p, q); free(dbg3p, q);
                                }
                                {
                                    float* yp = (float*)malloc_device(sizeof(float) * (size_t)nout * S_f, q);
                                    float* yf = (float*)malloc_device(sizeof(float) * (size_t)nout, q);
                                    q.memset(yp, 0, sizeof(float) * (size_t)nout * S_f).wait();  // stale-slot guard
                                    auto e1 = q.submit([&](handler& h) {
                                        fp16x::dpas_launch(h, (const uint32_t*)c2d, (const uint16_t*)s2d,
                                                           eidd, a16d, yp, sd.K, sd.N, S_f);
                                    });
                                    auto e2 = q.submit([&](handler& h) {
                                        h.depends_on(e1);
                                        reduce_kernel_h(h, yp, yf, nout, S_f);
                                    });
                                    (void)e2;
                                    q.wait_and_throw();
                                    q.memcpy(y3.data(), yf, sizeof(float) * (size_t)nout).wait();
                                    free(yp, q); free(yf, q);
                                }
                                for (int t = 0; t < nsm; ++t) {
                                    const int slot = t;
                                    const int r = (t * 131 + 7) % sd.N;
                                    const int e = eid[slot];
                                    double a2 = 0, a3 = 0;
                                    for (int g = 0; g < nb32; ++g) {
                                        const float s = qbb::f16_to_f32(scal2[(size_t)e * sd.N * nb32 + (size_t)r * nb32 + g]);
                                        const uint8_t* cp = codes2.data() + ((size_t)e * sd.N + r) * nb32 * 8 + (size_t)g * 8;
                                        for (int i = 0; i < 32; ++i) {
                                            const int st = (cp[i >> 2] >> (2 * (i & 3))) & 3;
                                            const int v = (st == 3) ? -2 : st - 1;
                                            // kernel mingled-weight bits: RNE_half(v x s),
                                            // widened back to f32 for the double reference
                                            const double wh = (double)qbb::f16_to_f32(
                                                sycl::bit_cast<uint16_t>(sycl::half((float)v * s)));
                                            a2 += wh * (double)a32[32 * g + i];
                                            a3 += wh * (double)a16[32 * g + i];
                                        }
                                    }
                                    const double g2 = (double)y2[(size_t)slot * sd.N + r];
                                    const double g3 = (double)y3[(size_t)slot * sd.N + r];
                                    m2 = std::max(m2, std::fabs(a2 - g2)); r2 = std::max(r2, std::fabs(a2));
                                    if (std::fabs(a2) > 1e-9) mr2 = std::max(mr2, std::fabs(a2 - g2) / std::fabs(a2));
                                    m3 = std::max(m3, std::fabs(a3 - g3)); r3 = std::max(r3, std::fabs(a3));
                                    if (std::fabs(a3) > 1e-9) mr3 = std::max(mr3, std::fabs(a3 - g3) / std::fabs(a3));
                                }
                                const double tol2 = 1e-3 * r2 + 1e-5;
                                const double tol3 = 1e-3 * r3 + 1e-5;
                                printf("CHECK %-34s max_abs=%.3e max_ref=%.3e max_rel=%.3e tol=%.3e %s (fp16-esimd vs repack ref, sampled %d)\n",
                                       "fp16-exact-esimd[prod]", m2, r2, mr2, tol2, m2 <= tol2 ? "PASS" : "FAIL", nsm);
                                fflush(stdout);
                                printf("CHECK %-34s max_abs=%.3e max_ref=%.3e max_rel=%.3e tol=%.3e %s (fp16-dpas vs repack ref, sampled %d)\n",
                                       "fp16-exact-dpas[prod]", m3, r3, mr3, tol3, m3 <= tol3 ? "PASS" : "FAIL", nsm);
                                fflush(stdout);
                            }
                            // (2) warmup burn (D7 ramp-contamination guard)
                            {
                                float* ypb = (float*)malloc_device(sizeof(float) * (size_t)nout * S_f, q);
                                for (int i = 0; i < 1500; ++i) {
                                    q.submit([&](handler& h) {
                                        fp16x::esimd_launch(h, (const uint32_t*)c2d, (const uint16_t*)s2d,
                                                            eidd, a32d, ypb, sd.K, sd.N, S_f);
                                    });
                                }
                                q.wait_and_throw();
                                free(ypb, q);
                            }
                            // (3) timing arms
                            for (int arm = 0; arm < 2; ++arm) {
                                const char* vname = (arm == 0) ? "gatherB1fp16esimd" : "gatherB1fp16dpas";
                                float* ypart = (float*)malloc_device(sizeof(float) * (size_t)nout * S_f, q);
                                float* yfin = (float*)malloc_device(sizeof(float) * (size_t)nout, q);
                                auto fn = [&, arm, ypart, yfin](int rep) -> RepEvents {
                                    auto e1 = q.submit([&](handler& h) {
                                        if (arm == 0)
                                            fp16x::esimd_launch(h, (const uint32_t*)c2d, (const uint16_t*)s2d,
                                                                eidd, a32d, ypart, sd.K, sd.N, S_f);
                                        else
                                            fp16x::dpas_launch(h, (const uint32_t*)c2d, (const uint16_t*)s2d,
                                                               eidd, a16d, ypart, sd.K, sd.N, S_f);
                                    });
                                    auto e2 = q.submit([&](handler& h) {
                                        h.depends_on(e1);
                                        reduce_kernel_h(h, ypart, yfin, nout, S_f);
                                    });
                                    return {e1, e2};
                                };
                                auto r = bench_config(q, sd.name, vname, device_str, dname, fn, 1, wb_f, fl1g, reps_ms);
                                r.split = S_f;
                                g_results.push_back(r);
                                print_bench(r);
                                free(ypart, q); free(yfin, q);
                            }
                            free(a32d, q); free(a16d, q);
                        }
                        free(c2d, q); free(s2d, q); free(c4d, q); free(s4d, q);
                        free(cpd, q); free(spd, q);
                        free(a8d, q); free(dsd, q); free(a8pd, q); free(dspd, q);
                    }
                    free(xbd1, q);
                }
                for (int B : {2, 4, 8}) {
                    std::vector<float> xB((size_t)B * sd.K);
                    { std::uniform_real_distribution<float> ux(-0.5f, 0.5f);
                      for (auto& v : xB) v = ux(rng2); }
                    uint8_t* xbd = (uint8_t*)malloc_device(sizeof(float) * B * sd.K, q);
                    q.memcpy(xbd, xB.data(), sizeof(float) * B * sd.K).wait();
                    float* ybig = (float*)malloc_device(sizeof(float) * B * 8 * sd.N, q);
                    uint64_t wb = (uint64_t)mb * 8;  // shared experts: read once
                    double fl = 2.0 * sd.K * sd.N * 8 * B;
                    auto fn = [&, xbd, ybig, B](int rep) -> RepEvents {
                        auto e = q.submit([&](handler& h) {
                            // down shape is IQ2_XS; gate/up are IQ2_XXS
                            if (sd.fmt == qbb::FMT_IQ2_XS) {
                                if (B == 2) expert_fused_h<qbb::FMT_IQ2_XS, 2>(h, Wf, eidsh, (float*)xbd, ybig, sd.K, sd.N);
                                else if (B == 4) expert_fused_h<qbb::FMT_IQ2_XS, 4>(h, Wf, eidsh, (float*)xbd, ybig, sd.K, sd.N);
                                else expert_fused_h<qbb::FMT_IQ2_XS, 8>(h, Wf, eidsh, (float*)xbd, ybig, sd.K, sd.N);
                            } else {
                                if (B == 2) expert_fused_h<qbb::FMT_IQ2_XXS, 2>(h, Wf, eidsh, (float*)xbd, ybig, sd.K, sd.N);
                                else if (B == 4) expert_fused_h<qbb::FMT_IQ2_XXS, 4>(h, Wf, eidsh, (float*)xbd, ybig, sd.K, sd.N);
                                else expert_fused_h<qbb::FMT_IQ2_XXS, 8>(h, Wf, eidsh, (float*)xbd, ybig, sd.K, sd.N);
                            }
                        });
                        return {e, e};
                    };
                    char vname[32];
                    snprintf(vname, sizeof(vname), "fusedB%d", B);
                    auto r = bench_config(q, sd.name, vname, device_str, dname, fn, 1, wb, fl, reps_ms);
                    g_results.push_back(r);
                    print_bench(r);
                    free(xbd, q); free(ybig, q);
                }
                free(eidd, q); free(eidsh, q);
            }
        }

        // cleanup shape buffers
        for (auto p : Wcop) free(p, q);
        free(xd, q); free(ydev, q);
    }

    // expert full tensors
    for (auto p : expert_W) if (p) free(p, q);

    // ---- probes ----
    run_probes(q, device_str, dname);

    // ---- summary ----
    printf("\n== SUMMARY (%s) ==\n", device_str.c_str());
    double best = 0; std::string best_what;
    for (auto& r : g_results)
        if (r.gbps > best) { best = r.gbps; best_what = r.shape + "/" + r.variant; }
    printf("best achieved: %.1f GB/s (%s) — %.1f%% of %.0f GB/s roofline\n",
           best, best_what.c_str(), 100 * best / ROOFLINE_GBS, ROOFLINE_GBS);
    printf("rows=%zu csv=%s\n", g_results.size(), csv_path.c_str());
    return 0;
}