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