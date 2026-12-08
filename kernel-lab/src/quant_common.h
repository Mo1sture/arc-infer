#pragma once
// ============================================================================
// quant_common.h — GGML quant block formats for the arc-infer kernel lab
//
// Block layouts and dequant semantics mirror llama.cpp b12992-1-g0570c9701:
//   - struct layouts:  ggml/src/ggml-common.h  (static_assert-verified sizes)
//   - dequant math:    ggml/src/ggml-quants.c  (dequantize_row_*_ref ports)
//   - IQ2 grid tables: extracted verbatim from ggml-common.h (quant_tables.inc)
//
// Device-safe: no <vector>/<random>, no host-only types. fp16 codec is pure
// integer bit manipulation so it works in both host and device compilation.
// ============================================================================
#include <cstdint>
#include <cstring>
#include <sycl/sycl.hpp>  // only for sycl::half interop; included first by bench TU
#include "quant_tables.inc"  // GGML_TABLE_BEGIN/END blocks verbatim from ggml-common.h

namespace qb {

#define QK_K 256
#define K_SCALE_SIZE 12

// ---------------------------------------------------------------- fp16 codec
// Pure-integer IEEE half <-> float (host and device safe).
inline float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t man  = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (man << 13);          // Inf / NaN
    } else if (exp != 0) {
        bits = sign | ((exp + (127u - 15u)) << 23) | (man << 13);
    } else if (man == 0) {
        bits = sign;                                       // +-0
    } else {
        // denormal: value = man * 2^-24; normalize into fp32
        int e = -14;
        uint32_t m = man;
        while (!(m & 0x400u)) { m <<= 1; --e; }
        bits = sign | ((uint32_t)(e + 127) << 23) | ((m & 0x3FFu) << 13);
    }
    uint32_t out_bits = bits;
    float out;
    __builtin_memcpy(&out, &out_bits, 4);
    return out;
}

inline uint16_t f32_to_f16(float f) {
    uint32_t bits;
    __builtin_memcpy(&bits, &f, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu) - 127;
    uint32_t man  = bits & 0x7FFFFFu;
    if (exp == 128) return (uint16_t)(sign | 0x7C00u | (man ? (man >> 13) | ((man & 0x1FFF) ? 1u : 0u) : 0u));
    if (exp > 15)  return (uint16_t)(sign | 0x7C00u);                 // overflow -> inf
    if (exp < -14) {                                                    // denormal or underflow
        if (exp < -24) return (uint16_t)sign;
        man |= 0x800000u;
        uint32_t shift = (uint32_t)(exp + 24 - 13);
        uint32_t m16 = man >> shift;
        if (man & ((1u << shift) - 1)) m16 |= 1u;                       // round up (sticky)
        return (uint16_t)(sign | m16);
    }
    uint32_t m16 = man >> 13;
    if (man & 0x1FFFu) m16 += 1u;                                       // round to nearest
    return (uint16_t)(sign | ((uint32_t)(exp + 15) << 10) | m16);
}

// ---------------------------------------------------------------- block structs
// Layouts must match ggml exactly (byte-identical packing => honest byte counts).

struct block_q8_0 {                    // 34 B / 32 weights
    uint16_t d;                        // fp16 delta
    int8_t   qs[32];
};
static_assert(sizeof(block_q8_0) == 34, "q8_0 layout");

struct block_q4_K {                    // 144 B / 256 weights
    uint16_t dm[2];                    // {d, dmin} fp16
    uint8_t  scales[K_SCALE_SIZE];     // 6-bit scales/mins, 8 sub-blocks
    uint8_t  qs[128];                  // 4-bit quants (nibbles)
};
static_assert(sizeof(block_q4_K) == 144, "q4_K layout");

struct block_q5_K {                    // 176 B / 256 weights
    uint16_t dm[2];
    uint8_t  scales[K_SCALE_SIZE];
    uint8_t  qh[32];                   // 5th bit
    uint8_t  qs[128];
};
static_assert(sizeof(block_q5_K) == 176, "q5_K layout");

struct block_q6_K {                    // 210 B / 256 weights
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];               // int8 sub-block scales
    uint16_t d;
};
static_assert(sizeof(block_q6_K) == 210, "q6_K layout");

struct block_iq2_xxs {                 // 66 B / 256 weights  (2.0625 bpw)
    uint16_t d;
    uint16_t qs[32];                   // 8 B per 32-weight group: 4B grid idx + 4B (scale|signs)
};
static_assert(sizeof(block_iq2_xxs) == 66, "iq2_xxs layout");

struct block_iq2_xs {                  // 74 B / 256 weights  (2.3125 bpw)
    uint16_t d;
    uint16_t qs[32];
    uint8_t  scales[8];                // two 4-bit scales per 32-weight group
};
static_assert(sizeof(block_iq2_xxs) == 66, "iq2_xxs size");
static_assert(sizeof(block_iq2_xs) == 74, "iq2_xs size");

struct block_iq3_s {                   // 110 B / 256 weights (3.4375 bpw)
    uint16_t d;
    uint8_t  qs[64];                   // 3-bit quants (low)
    uint8_t  qh[8];                    // 3-bit quants (high bit, per 32-half)
    uint8_t  signs[32];                // sign bits (8 per byte)
    uint8_t  scales[4];                // two 4-bit scales per byte, per 64-weight chunk
};
static_assert(sizeof(block_iq3_s) == 110, "iq3_s size");

// Format metadata
enum Fmt : int {
    FMT_Q8_0 = 0,
    FMT_Q4_K = 1,
    FMT_Q5_K = 2,
    FMT_Q6_K = 3,
    FMT_IQ2_XXS = 4,
    FMT_IQ2_XS = 5,
    FMT_FP32 = 6,
    FMT_IQ3_S = 7
};

struct FmtMeta {
    Fmt fmt;
    const char* name;
    int blk_elems;        // elements per block
    int blk_bytes;        // bytes per block
};

// bytes-per-weight (exact, from block sizes)
inline constexpr double bpw_bytes(Fmt f) {
    switch (f) {
        case FMT_Q8_0:    return 34.0 / 32.0;
        case FMT_Q4_K:    return 144.0 / 256.0;
        case FMT_Q5_K:    return 176.0 / 256.0;
        case FMT_Q6_K:    return 210.0 / 256.0;
        case FMT_IQ2_XXS: return 66.0 / 256.0;
        case FMT_IQ2_XS:  return 74.0 / 256.0;
        case FMT_FP32:    return 4.0;
        case FMT_IQ3_S:   return 110.0 / 256.0;
    }
    return 0.0;
}

inline constexpr FmtMeta fmt_meta(Fmt f) {
    switch (f) {
        case FMT_Q8_0:    return {FMT_Q8_0, "Q8_0", 32, 34};
        case FMT_Q4_K:    return {FMT_Q4_K, "Q4_K", 256, 144};
        case FMT_Q5_K:    return {FMT_Q5_K, "Q5_K", 256, 176};
        case FMT_Q6_K:    return {FMT_Q6_K, "Q6_K", 256, 210};
        case FMT_IQ2_XXS: return {FMT_IQ2_XXS, "IQ2_XXS", 256, 66};
        case FMT_IQ2_XS:  return {FMT_IQ2_XS, "IQ2_XS", 256, 74};
        case FMT_IQ3_S:   return {FMT_IQ3_S, "IQ3_S", 256, 110};
        case FMT_FP32:    return {FMT_FP32, "FP32", 256, 1024};  // virtual 256-elem block
    }
    return {FMT_FP32, "?", 0, 0};
}

// K-quant scale unpack (ggml get_scale_min_k4, exact port)
inline void get_scale_min_k4(int j, const uint8_t* scales, uint8_t* sc, uint8_t* m) {
    if (j < 4) {
        *sc = scales[j] & 63;
        *m  = scales[j + 4] & 63;
    } else {
        *sc = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
        *m  = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
    }
}

}  // namespace qb