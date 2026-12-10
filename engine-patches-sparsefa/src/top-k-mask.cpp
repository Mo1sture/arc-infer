// top-k-mask.cpp — GGML_OP_TOP_K_MASK SYCL implementation (arc-infer kernel
// backlog item 4, W2 — the QSA keep-list builder).
//
// Contract: ggml/include/ggml.h:2580-2598 (ggml_top_k_mask) + the CPU
// reference ggml_compute_forward_top_k_mask (ggml/src/ggml-cpu/ops.cpp,
// "ggml_compute_forward_top_k_mask") — this kernel is a line-by-line device
// transcription of that reference:
//   res[c, i] = mask[c, i % m]  when c is a cell of a LIVE pick of row i or
//   an extra (tail) cell of row i;  -inf otherwise.
//     - pick p comes from top_k[i][j]; skipped when p < 0 or p >= n_pick.
//     - with `score`, a pick is LIVE only if score[p][i] > -inf
//       (`!(s > -inf)` skips -inf AND NaN, exactly as the reference).
//     - with `blocks`, a live pick keeps blocks[k][p] for every k (qwen4exp:
//       kpool=4 member cells per picked pool); without blocks the pick IS the
//       cell.
//     - `extra` cells are kept unconditionally (range-checked only).
//     - duplicate keeps are idempotent (same mask value written twice).
//
// The op output is DISCRETE (mask-value bits / -inf bits — pure data
// movement, no fp arithmetic), so this kernel copies RAW BITS (uint16 for
// F16, uint32 for F32 — the same memcpy semantics as the CPU reference) and
// writes the type's -inf bit pattern (F16 0xFC00 = GGML_CPU_FP32_TO_FP16(-inf);
// F32 0xFF800000 = float -inf). Bit-exact parity with the CPU golden is
// therefore achievable and is the gate (engine-op §B.ii-5's FMA-contraction
// tolerance class does not apply to data movement).
//
// Structure: TWO ordered launches on the compute stream (in-order queue =>
// phase 2 observes phase 1's completion; a single launch would race fills
// against scatters across workgroups):
//   phase 1 (fill):  -inf across every dst row cell — flat, fully parallel;
//   phase 2 (keep):  one thread per (row, selection) — top_k path (range +
//                    score-liveness gates, blocks fan-out) then extra path;
//                    duplicate writes are same-value idempotent (benign).
//
// Tree lessons applied (results/sparse-fa-design/IMPLEMENTATION-BRIEF.md §2.2):
//   - nd_range global padded to WG multiples + in-kernel gid guards (LZ
//     rejects non-uniform workgroups; fattn-sparse.cpp:36-39 idiom);
//   - USM device pointers ONLY — tensor->data under SYCL compute, passed as
//     raw void* (host-pointer kernel args = the 2026-10/12 wedge class);
//     tensor metadata is extracted to a POD layout struct captured BY VALUE
//     (never dereference a host struct inside the kernel);
//   - no host waits/memcpys inside (graph-capture safe).
//
// Why this op exists (results/sparse-fa-design/README.md §2.1-2.3): the op,
// CPU reference, graph emission (qwen4exp.cpp fused branch) and the
// resolve_fused_ops probe ALL pre-exist; only the SYCL kernel was missing,
// so the probe disabled the fused emission at ctx init and production fell
// back to a ~22-node/layer device mask chain (~220 nodes/token). This kernel
// makes the fused emission survive on SYCL (census gate: decode graph
// 3424 -> ~3204 nodes, TOP_K_MASK=10/dump ON SYCL0).

#include "ggml-impl.h"
#include "top-k-mask.hpp"

#include <cmath>
#include <cstdint>

namespace {

static constexpr int64_t TKM_WG = 256;

// -inf bit patterns per copy type (see header comment)
template <typename CT> struct tkmt;
template <> struct tkmt<uint16_t> { static constexpr uint16_t neg_inf = 0xFC00u;    };  // f16 -inf
template <> struct tkmt<uint32_t> { static constexpr uint32_t neg_inf = 0xFF800000u; };  // f32 -inf

// All strides/shapes extracted host-side into a POD, captured by value.
// nb[] are byte strides exactly as ggml stores them; the index arithmetic
// mirrors the CPU reference line-for-line (including the i % ne[] row
// broadcasting for mask and the (i1, i2, i3) decomposition of the flat row id).
struct tkm_layout {
    int64_t n_kv;      // mask->ne[0] == dst->ne[0]
    int64_t ne1, ne2, ne3;
    int64_t n_rows;    // ne1*ne2*ne3
    int64_t n_top;     // top_k->ne[0]
    int64_t n_blk;     // blocks ? blocks->ne[0] : 1
    int64_t n_pick;    // blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv
    int64_t n_extra;   // extra ? extra->ne[0] : 0
    bool    has_score, has_blocks, has_extra;

    size_t mask_nb[4];    // [n_kv, m1, m2, m3] broadcast source
    size_t mask_ne[4];
    size_t dst_nb[4];     // [n_kv, ne1, ne2, ne3] result
    size_t topk_nb[4];    // [n_top, ne1, ne2, ne3] i32 picks
    size_t score_nb[4];   // [n_pick, ne1, ne2, ne3] f32 liveness
    size_t blocks_nb[2];  // [n_blk, n_pick] i32 member cells
    size_t extra_nb[4];   // [n_extra, ne1, ne2, ne3] i32 always-kept cells
};

template <typename CT>
static void top_k_mask_launch(
        const void * __restrict__ mask,
        const void * __restrict__ top_k,
        const void * __restrict__ score,
        const void * __restrict__ blocks,
        const void * __restrict__ extra,
        void * __restrict__ dst,
        const tkm_layout L,
        queue_ptr stream) {

    constexpr size_t TS = sizeof(CT);
    constexpr uint64_t NEG_INF = (uint64_t) tkmt<CT>::neg_inf;

    // ---- phase 1: fill every dst row with the -inf bit pattern -------------
    {
        const int64_t total = L.n_rows * L.n_kv;
        const int64_t global = GGML_PAD(total, (int64_t) TKM_WG);
        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) global), sycl::range<1>((size_t) TKM_WG)),
            [=](sycl::nd_item<1> item) {
                const int64_t gid = (int64_t) item.get_global_id(0);
                if (gid >= total) {
                    return;  // padding guard (LZ uniform-WG class)
                }
                const int64_t ir = gid / L.n_kv;
                const int64_t c  = gid % L.n_kv;
                const int64_t i1 = ir % L.ne1;
                const int64_t i2 = (ir / L.ne1) % L.ne2;
                const int64_t i3 = ir / (L.ne1 * L.ne2);
                char * dst_row = (char *) dst
                    + (size_t) (i1 * L.dst_nb[1] + i2 * L.dst_nb[2] + i3 * L.dst_nb[3]);
                ((CT *) dst_row)[c] = (CT) NEG_INF;
            });
    }

    // ---- phase 2: keep cells — one thread per (row, selection) -------------
    {
        const int64_t n_sel_total = L.n_top + L.n_extra;
        const int64_t total = L.n_rows * n_sel_total;
        if (total <= 0) {
            return;
        }
        const int64_t global = GGML_PAD(total, (int64_t) TKM_WG);
        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) global), sycl::range<1>((size_t) TKM_WG)),
            [=](sycl::nd_item<1> item) {
                const int64_t gid = (int64_t) item.get_global_id(0);
                if (gid >= total) {
                    return;  // padding guard
                }
                const int64_t ir = gid / n_sel_total;
                const int64_t j  = gid % n_sel_total;

                const int64_t i1 = ir % L.ne1;
                const int64_t i2 = (ir / L.ne1) % L.ne2;
                const int64_t i3 = ir / (L.ne1 * L.ne2);

                const char * mask_row = (const char *) mask
                    + (size_t) ((i1 % (int64_t) L.mask_ne[1]) * L.mask_nb[1]
                              + (i2 % (int64_t) L.mask_ne[2]) * L.mask_nb[2]
                              + (i3 % (int64_t) L.mask_ne[3]) * L.mask_nb[3]);
                char * dst_row = (char *) dst
                    + (size_t) (i1 * L.dst_nb[1] + i2 * L.dst_nb[2] + i3 * L.dst_nb[3]);

                // keep(c): raw-bit copy of the mask value (CPU reference memcpy
                // semantics; idempotent for duplicate selections)
                auto keep = [&](int32_t c) {
                    if (c >= 0 && (int64_t) c < L.n_kv) {
                        ((CT *) dst_row)[c] = ((const CT *) mask_row)[c];
                    }
                };

                if (j < L.n_top) {
                    const char * top_k_row = (const char *) top_k
                        + (size_t) (i1 * L.topk_nb[1] + i2 * L.topk_nb[2] + i3 * L.topk_nb[3]);
                    const int32_t p = *(const int32_t *) (top_k_row + (size_t) j * L.topk_nb[0]);
                    if (p < 0 || (int64_t) p >= L.n_pick) {
                        return;  // out-of-range pick skipped
                    }
                    if (L.has_score) {
                        const float s = *(const float *) ((const char *) score
                            + (size_t) p * L.score_nb[0]
                            + (size_t) (i1 * L.score_nb[1] + i2 * L.score_nb[2] + i3 * L.score_nb[3]));
                        if (!(s > -INFINITY)) {
                            return;  // invisible pool (-inf) or NaN — skipped
                        }
                    }
                    if (!L.has_blocks) {
                        keep(p);
                        return;
                    }
                    for (int64_t k = 0; k < L.n_blk; ++k) {
                        const int32_t c = *(const int32_t *) ((const char *) blocks
                            + (size_t) k * L.blocks_nb[0] + (size_t) p * L.blocks_nb[1]);
                        keep(c);
                    }
                } else {
                    const int64_t je = j - L.n_top;
                    const char * extra_row = (const char *) extra
                        + (size_t) (i1 * L.extra_nb[1] + i2 * L.extra_nb[2] + i3 * L.extra_nb[3]);
                    const int32_t c = *(const int32_t *) (extra_row + (size_t) je * L.extra_nb[0]);
                    keep(c);
                }
            });
    }
}

}  // namespace

void ggml_sycl_op_top_k_mask(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/5);

    ggml_tensor * mask   = dst->src[0];
    ggml_tensor * top_k  = dst->src[1];
    ggml_tensor * score  = dst->src[2];  // nullable
    ggml_tensor * blocks = dst->src[3];  // nullable
    ggml_tensor * extra  = dst->src[4];  // nullable

    GGML_ASSERT(mask && top_k);
    GGML_ASSERT(dst->type == mask->type);
    GGML_ASSERT(dst->nb[0] == (size_t) ggml_type_size(dst->type));
    GGML_ASSERT(top_k->type == GGML_TYPE_I32);
    GGML_ASSERT(!score  || score->type  == GGML_TYPE_F32);
    GGML_ASSERT(!blocks || blocks->type == GGML_TYPE_I32);
    GGML_ASSERT(!extra  || extra->type  == GGML_TYPE_I32);
    GGML_ASSERT(dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_F32);

    tkm_layout L = {};
    L.n_kv    = mask->ne[0];
    L.ne1     = dst->ne[1];
    L.ne2     = dst->ne[2];
    L.ne3     = dst->ne[3];
    L.n_rows  = dst->ne[1] * dst->ne[2] * dst->ne[3];
    L.n_top   = top_k->ne[0];
    L.n_blk   = blocks ? blocks->ne[0] : 1;
    L.n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : L.n_kv;
    L.n_extra = extra ? extra->ne[0] : 0;
    L.has_score  = score  != nullptr;
    L.has_blocks = blocks != nullptr;
    L.has_extra  = extra  != nullptr;

    for (int i = 0; i < 4; ++i) {
        L.mask_nb[i]   = mask->nb[i];
        L.mask_ne[i]   = (size_t) mask->ne[i];
        L.dst_nb[i]    = dst->nb[i];
        L.topk_nb[i]   = top_k->nb[i];
        L.score_nb[i]  = score  ? score->nb[i]  : 0;
        L.extra_nb[i]  = extra  ? extra->nb[i]  : 0;
    }
    L.blocks_nb[0] = blocks ? blocks->nb[0] : 0;
    L.blocks_nb[1] = blocks ? blocks->nb[1] : 0;

    GGML_ASSERT(L.n_kv > 0);

    queue_ptr stream = ctx.stream();
    ggml_sycl_set_device(ctx.device);

    if (dst->type == GGML_TYPE_F16) {
        top_k_mask_launch<uint16_t>(
            mask->data, top_k->data, score ? score->data : nullptr,
            blocks ? blocks->data : nullptr, extra ? extra->data : nullptr,
            dst->data, L, stream);
    } else {
        top_k_mask_launch<uint32_t>(
            mask->data, top_k->data, score ? score->data : nullptr,
            blocks ? blocks->data : nullptr, extra ? extra->data : nullptr,
            dst->data, L, stream);
    }
}