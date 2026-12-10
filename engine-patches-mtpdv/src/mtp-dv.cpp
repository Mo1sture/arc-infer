// ============================================================================
// mtp-dv.cpp — MTP fused draft-verify: fused batched expert-read kernel
// (production; Phase 2 kernel backlog item 3, WI-2).
//
// Design of record: docs/MTP-DRAFT-VERIFY.md + results/mtp-draft-verify-
// design/README.md §3.2 — a backend-internal, eligibility-gated kernel
// selection inside ggml_sycl_mul_mat_id for the B>1 verify batch (NO new
// GGML_OP; the MMVQ fused path is the in-tree precedent). The verify batch's
// B=k+1 tokens each carry their own router top-8 ids; this kernel groups
// (token,slot) pairs by expert id ON DEVICE (stable counting sort — the
// in-tree precedent mmid_counting_sort_rows, ggml-sycl.cpp, iterated
// token-major/slot-minor), reads each DISTINCT expert's row ONCE, and
// accumulates into per-pair accumulators: realized byte-amortization =
// (B*n_ids)/|distinct experts| ∈ [1, B] (the lab's 4.73×/token ceiling is
// the full-overlap end — results/2026-12-07-gemv-roofline.md:244-267).
//
// ARITHMETIC (the F-EP1 sync, results/kernel-fep1/README.md §1.1 + design
// §3.5 activation-arithmetic refinement): the int-accum form with v3
// weight-side entry-extract — the production B=1 MMVQ dot's arithmetic
// class:
//   - activations pre-quantized to q8_1 by the in-tree quantizer (the B=1
//     path's own pre-kernel — one arithmetic for the whole tree);
//   - per 32-weight group: INT dot `sumi += q8[jj] * gridj * (sign ? -1 : 1)`
//     with the v3 uint64 grid-entry load (F-EP1's landed form,
//     vecdotq.hpp vec_dot_iq2_xxs_q8_1) — int arithmetic is exact, so the
//     scalar form is value-identical to the production dp4a fold for IQ2_XS;
//   - group scale applied ONCE per group (the production factored int-accum
//     structure — vecdotq.hpp:1566-1567 / the xs dot's
//     d*((0.5f+ls1)*sumi1 + (0.5f+ls2)*sumi2));
//   - fp accumulation across groups in FIXED order (block, ib32 ascending;
//     stable pair grouping; no atomics) — deterministic per build. The B=1
//     MMVQ reduce is a lane-xor tree (a different association): bitwise
//     identity with B=1 is NOT claimed — same arithmetic CLASS + strongest
//     determinism posture (fixed order), per the design's refinement.
//
// The B=8 IQ2_XXS gate/up local-memory wall (lab: 172.6-173.4 µs = 12.5
// GB/s; accs[8]+xptr[8]+w[32] fp spill) does not arise here: the int form
// materializes NO w[32] (weights enter as uint64-entry register extracts)
// and NO xptr[B] (token strides computed from the pair list); the live set
// is accs[8] fp + tidx[8]/sidx[8] int + transients. WI-1 lab A/B
// (kernel-lab/src/mtp_dv_fused.cpp) measured the fp-path wall fixes; this
// kernel is the production productization.
//
// Zero host syncs (the SYNC prize vs the :5838-5848 fallback): ids consumed
// on device (grouping kernel); no D2H, no stream->wait() anywhere. Skipped
// slots (id == -1) are folded into a sentinel expert (index n_as) whose
// work items zero the corresponding dst rows — production semantics
// preserved without a host-side check or an extra launch.
//
// USM only (R1): every kernel argument is a device pointer (ggml-sycl USM
// buffers). R2 (LZ non-uniform WG class): nd_range padded to the workgroup
// multiple + gid guards on every kernel. R4 (VRAM): scratch from the
// compute pool only (ggml_sycl_pool_alloc precedent) — no new resident
// tensors. Env override: GGML_SYCL_MTP_DV=0/1 (the GGML_ROUTER_FUSED
// pattern; default 1). Other backends decline via supports_op default.
// ============================================================================
#include "common.hpp"
#include "mtp-dv.hpp"
#include "quantize.hpp"
#include "presets.hpp"

#include "ggml.h"
#include "quants.hpp"

#define MTP_DV_BMAX 8   // pairs per chunk (register-bounded; cnt may exceed — chunked)
#define MTP_DV_WG   128 // workgroup size (lab-proven; LZ uniform)

namespace {

static inline int64_t mtp_dv_pad_to(int64_t n, int b) { return ((n + b - 1) / b) * b; }

static bool mtp_dv_enabled() {
    static const int v = ggml_sycl_get_env("GGML_SYCL_MTP_DV", 1);
    return v != 0;
}

static bool mtp_dv_stats_verbose() {
    static const int v = ggml_sycl_get_env("GGML_SYCL_MTP_DV_STATS_VERBOSE", 0);
    return v != 0;
}

// ---- WI-4 v1 overlap instrumentation (scope decision, recorded: the design's
// server-side counter surface — TRC line + slot-JSON + /metrics — is a
// follow-up; this kernel-side cumulative counter answers the go/no-go overlap
// question — realized = Σpairs/Σdistinct across the verify-batch expert nodes
// — with zero hot-path cost and zero server-layer patch surface).
// 8-byte permanent USM counter (int32 pairs, int32 distinct), allocated on
// first fused dispatch; single-WI grouping kernel is the only writer,
// stream-ordered => deterministic (no atomics). Verbose readout (env-gated)
// does a synchronous 8-byte D2H AT DISPATCH TIME (queue provably alive — the
// atexit/static-destruction lifetime trap avoided); production runs with it
// off = zero syncs. The permanent 8 B is raw USM, outside the BMG model-buffer
// accounting (R4 unaffected — verified by the load-time VRAM-delta gate).
struct mtp_dv_stats_t {
    void * dev = nullptr;
};
static mtp_dv_stats_t g_mtp_dv_stats;

// eligibility debug (GGML_SYCL_MTP_DV_DEBUG=1): rate-limited bail-reason +
// selection prints — the production-flow diagnostic (the first server probe
// ran MTP-on with zero selections; this finds WHICH check bails).
static bool mtp_dv_debug_enabled() {
    static const int v = ggml_sycl_get_env("GGML_SYCL_MTP_DV_DEBUG", 0);
    return v != 0;
}
static int g_mtp_dv_debug_count = 0;
static inline void mtp_dv_debug(const char * reason, const ggml_tensor * dst) {
    if (!mtp_dv_debug_enabled()) return;
    if (g_mtp_dv_debug_count++ > 200) return;
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    fprintf(stderr, "[mtp-dv-debug] %s: src0[%lld,%lld,%lld] src1[%lld,%lld,%lld] ids[%lld,%lld] dst[%lld,%lld,%lld] n=%d\n",
            reason,
            (long long) src0->ne[0], (long long) src0->ne[1], (long long) src0->ne[2],
            (long long) src1->ne[0], (long long) src1->ne[1], (long long) src1->ne[2],
            (long long) dst->src[2]->ne[0], (long long) dst->src[2]->ne[1],
            (long long) dst->ne[0], (long long) dst->ne[1], (long long) dst->ne[2],
            g_mtp_dv_debug_count);
    fflush(stderr);
}

// eligibility gate — sibling to ggml_sycl_mul_mat_id_mmvq_eligible
// (ggml-sycl.cpp:5634-5651) + ggml_sycl_mul_mat_id_device_sched_eligible
// (:5769-5777). Conservative: any unexpected shape bails to the stock paths.
static bool mtp_dv_eligible(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t n_ids = ids->ne[0];
    const int64_t n_as = src0->ne[2];

    const char * bail = nullptr;
    if (!mtp_dv_enabled())                                                          bail = "env-off";
    else if (ne12 <= 1 || ne12 > 8)                                                 bail = "B-out-of-(1,8]";   // ne12==1 is the B=1 MMVQ path's; prefill (B large) stays stock
    else if (ne11 != 1 && ne11 != ids->ne[0])                                      bail = "ne11-not-{1,n_ids}"; // PRODUCTION LAYOUTS (probe3, 2026-12-09): gate/up src1 [K,1,B] broadcast (llama-graph reshape_3d(n_embd,1,n_tokens)); down src1 [K,n_expert_used,B] PER-SLOT activations (the weight_before_ffn path) — ne11==n_ids selects the per-slot layout
    else if (src0->type != GGML_TYPE_IQ2_XXS && src0->type != GGML_TYPE_IQ2_XS)    bail = "type";
    else if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32)            bail = "f32";
    else if (ne10 != src0->ne[0] || ne10 % QK_K != 0)                               bail = "K-mismatch";
    else if (!ggml_is_contiguous(src1))                                             bail = "src1-not-contig";
    else if ((size_t) src1->nb[2] != (size_t) ne11 * ne10 * sizeof(float))          bail = "src1-token-stride"; // token stride = ne11*K*4 (broadcast: K*4; per-slot: n_ids*K*4 — the flat buffer is ne11*B contiguous K-rows either way)
    else if (!ggml_is_contiguous(src0))                                             bail = "src0-not-contig";
    else if (src0->extra && ((const ggml_tensor_extra_gpu *) src0->extra)->optimized_feature.reorder)
                                                                                   bail = "reordered";        // v1 reads the standard layout
    else if (ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t))          bail = "ids-type";
    else if (ids->ne[1] != ne12)                                                    bail = "ids-B-mismatch";
    else if (ids->nb[1] % sizeof(int32_t) != 0 || ids->nb[1] < (size_t) n_ids * sizeof(int32_t))
                                                                                   bail = "ids-stride";       // PRODUCTION: ids [n_ids,B] is a STRIDED view (nb[1] != n_ids*4 — the topk-output transpose); pair (s,t) read at s*4 + t*nb[1] (2D indexing, the stride passed to the kernels)
    else if (n_ids <= 0 || n_ids > 64)                                              bail = "n_ids-range";
    else if (n_as <= 0 || n_as > 256)                                               bail = "n_as-range";      // grouping-kernel local-array bound
    else if (dst->ne[0] != src0->ne[1])                                             bail = "dst-rows-mismatch";
    else if (dst->nb[0] != sizeof(float))                                           bail = "dst-f32";

    if (bail) { mtp_dv_debug(bail, dst); return false; }
    return true;
}

// ---- device-side stable grouping: counting sort of (token,slot) pairs by
// expert id. Single work-item (n_pairs <= 64 at B<=8 — sub-microsecond;
// parallelizable, recorded). Stable = pairs appended in ascending pair order
// within each expert (token-major, slot-minor — the production
// mmid_counting_sort_rows iteration order). id == -1 routes to the sentinel
// expert n_as (its work items zero the dst rows — production skip semantics).
// PRODUCTION ids is a STRIDED view (nb[1] != n_ids*4 — the topk-output
// transpose, probe3): pair (s,t) is read at ids_dev[t*ids_stride + s]; the
// stored pair index remains p = t*n_ids + s (the main kernel decodes
// tidx/sidx from it).
static void mtp_dv_group_kernel(sycl::handler & cgh, const int32_t * ids_dev,
                                int n_pairs, int n_ids, int ids_stride,
                                int n_as, int32_t * off_dev, int32_t * pairs_dev,
                                int32_t * stats_dev) {
    cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(1), sycl::range<1>(1)),
        [=](sycl::nd_item<1>) {
            int32_t l_cnt[258];
            for (int e = 0; e <= n_as + 1; ++e) l_cnt[e] = 0;
            for (int t = 0; t * n_ids < n_pairs; ++t) {
                for (int s = 0; s < n_ids; ++s) {
                    const int p = t * n_ids + s;
                    int e = ids_dev[(size_t) t * ids_stride + s];
                    if (e == -1) e = n_as;
                    if (e >= 0 && e <= n_as) l_cnt[e + 1]++;
                }
            }
            for (int e = 0; e <= n_as; ++e) l_cnt[e + 1] += l_cnt[e];
            int32_t cursor[258];   // MUST match l_cnt size: e reaches n_as+1 (257 at n_as=256)
            for (int e = 0; e <= n_as + 1; ++e) cursor[e] = l_cnt[e];
            int32_t distinct = 0;
            for (int e = 0; e < n_as; ++e) if (l_cnt[e + 1] > l_cnt[e]) distinct++;
            for (int t = 0; t * n_ids < n_pairs; ++t) {
                for (int s = 0; s < n_ids; ++s) {
                    const int p = t * n_ids + s;
                    int e = ids_dev[(size_t) t * ids_stride + s];
                    if (e == -1) e = n_as;
                    if (e >= 0 && e <= n_as) pairs_dev[cursor[e]++] = (int32_t) p;
                }
            }
            for (int e = 0; e <= n_as + 1; ++e) off_dev[e] = l_cnt[e];
            // WI-4 v1: cumulative overlap counters (single-WI writer, stream-ordered)
            if (stats_dev != nullptr) {
                stats_dev[0] += (int32_t) n_pairs;
                stats_dev[1] += distinct;
            }
        });
}

// ---- fused main kernel: per (expert, row) work item; read-once per distinct
// expert; m accumulators over the expert's pair range (chunked at BMAX).
// IS_XXS: IQ2_XXS gate/up (F-EP1's landed dot arithmetic mirrored); else
// IQ2_XS down (production scale composition + the lab-value-verified scalar
// sign semantics — int-exact == the production dp4a fold).
template <bool IS_XXS>
static void mtp_dv_fused_main_kernel(sycl::handler & cgh,
        const void * W, const size_t w_expert_stride,
        const void * q8buf, const size_t q8_row_stride,
        const int32_t * off_dev, const int32_t * pairs_dev,
        void * y, const size_t dst_slot_stride, const size_t dst_tok_stride,
        const int K, const int N, const int n_as, const int n_ids,
        const int q8_pair_mode) {   // 0=broadcast (ne11==1: q8 row = token); 1=per-slot (ne11==n_ids: q8 row = pair p = t*n_ids+s)
    const int total = (n_as + 1) * N;
    const int nblk = K / QK_K;
    const size_t rb = (size_t) nblk * (IS_XXS ? 66 : 74);
    cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(mtp_dv_pad_to(total, MTP_DV_WG)), sycl::range<1>(MTP_DV_WG)),
        [=](sycl::nd_item<1> it) {
            const int gid = it.get_global_id(0);
            if (gid >= total) return;             // R2 gid guard (padded launch)
            const int e = gid / N;
            const int r = gid % N;
            const int cnt = off_dev[e + 1] - off_dev[e];
            if (cnt <= 0) return;
            char * yrow = (char *) y + (size_t) r * sizeof(float);
            for (int base = off_dev[e]; base < off_dev[e + 1]; base += MTP_DV_BMAX) {
                const int rem = off_dev[e + 1] - base;
                const int m = rem < MTP_DV_BMAX ? rem : MTP_DV_BMAX;
                float accs[MTP_DV_BMAX];
                int tidx[MTP_DV_BMAX];
                int sidx[MTP_DV_BMAX];
                size_t qrow[MTP_DV_BMAX];
                for (int j = 0; j < MTP_DV_BMAX; ++j) {
                    accs[j] = 0.f;
                    const int p = (j < m) ? pairs_dev[base + j] : 0;
                    tidx[j] = p / n_ids;
                    sidx[j] = p % n_ids;
                    qrow[j] = q8_pair_mode ? ((size_t) tidx[j] * n_ids + sidx[j]) : (size_t) tidx[j];
                }
                if (e == n_as) {
                    // sentinel expert: zero the dst rows of skipped slots (-1 ids)
                    for (int j = 0; j < m; ++j) {
                        *(float *) (yrow + (size_t) sidx[j] * dst_slot_stride
                                        + (size_t) tidx[j] * dst_tok_stride) = 0.0f;
                    }
                    continue;
                }
                const char * Wrow = (const char *) W + (size_t) e * w_expert_stride + (size_t) r * rb;
                for (int b = 0; b < nblk; ++b) {
                    const char * blkp = Wrow + (size_t) b * (IS_XXS ? 66 : 74);
                    for (int ib32 = 0; ib32 < 8; ++ib32) {
                        if constexpr (IS_XXS) {
                            const block_iq2_xxs * Bl = (const block_iq2_xxs *) blkp;
                            const float d_w = (float) Bl->d;
                            const uint16_t * q2 = Bl->qs + 4 * ib32;
                            const uint8_t * aux8 = (const uint8_t *) q2;
                            const uint32_t aux32 = q2[2] | (q2[3] << 16);
                            // v3 entry-extract (F-EP1 landed form): each 32-weight
                            // group's grid entries loaded ONCE, shared across pairs.
                            uint64_t entry[4];
                            uint8_t signs[4];
                            for (int l = 0; l < 4; ++l) {
                                entry[l] = iq2xxs_grid[aux8[l]];
                                signs[l] = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                            }
                            const uint32_t scale_nib = aux32 >> 28;
                            for (int j = 0; j < m; ++j) {
                                const block_q8_1 * q8b = (const block_q8_1 *)
                                    ((const char *) q8buf + qrow[j] * q8_row_stride
                                     + (size_t) (b * 8 + ib32) * sizeof(block_q8_1));
                                const int8_t * q8 = q8b->qs;
                                int sumi = 0;
                                for (int l = 0; l < 4; ++l) {
                                    for (int jj = 0; jj < 8; ++jj) {
                                        const uint8_t gridj = (uint8_t) ((entry[l] >> (8 * jj)) & 0xff);
                                        sumi += q8[8 * l + jj] * gridj * (signs[l] & kmask_iq2xs[jj] ? -1 : 1);
                                    }
                                }
                                // production group-scale chain (vecdotq.hpp:1566-1567 form)
                                const float dsc = d_w * (0.5f + (float) scale_nib) * (float) q8b->ds[0] * 0.25f;
                                accs[j] += dsc * (float) sumi;
                            }
                        } else {
                            const block_iq2_xs * Bl = (const block_iq2_xs *) blkp;
                            const float d_w = (float) Bl->d;
                            const uint16_t * q2 = Bl->qs + 4 * ib32;
                            const uint8_t ls1 = Bl->scales[ib32] & 0xf;
                            const uint8_t ls2 = Bl->scales[ib32] >> 4;
                            uint64_t entry[4];
                            uint8_t signs[4];
                            for (int l = 0; l < 4; ++l) {
                                entry[l] = iq2xs_grid[q2[l] & 511];
                                // sign semantics == the production dp4a fold BY CONSTRUCTION:
                                // ksigns_iq2xs[v] (ggml-common.h:513-527) = v's bits at 0-6
                                // PLUS bit 7 = popcount(v)&1 (verified: index 1 -> 129, 2 ->
                                // 130, 3 -> 3), and kmask_iq2xs[7] = 128 (ggml-common.h:509-511)
                                // — i.e. exactly iq_sign_bits()'s parity-augmented fold
                                // (vecdotq.hpp:1533-1540). int-exact => value-identical to
                                // the production dp4a two's-complement fold.
                                signs[l] = ksigns_iq2xs[q2[l] >> 9];
                            }
                            for (int j = 0; j < m; ++j) {
                                const block_q8_1 * q8b = (const block_q8_1 *)
                                    ((const char *) q8buf + qrow[j] * q8_row_stride
                                     + (size_t) (b * 8 + ib32) * sizeof(block_q8_1));
                                const int8_t * q8 = q8b->qs;
                                int sumi1 = 0, sumi2 = 0;   // production scale split (l<2 -> ls1, l>=2 -> ls2)
                                for (int l = 0; l < 4; ++l) {
                                    int & sumi = (l < 2) ? sumi1 : sumi2;
                                    for (int jj = 0; jj < 8; ++jj) {
                                        const uint8_t gridj = (uint8_t) ((entry[l] >> (8 * jj)) & 0xff);
                                        sumi += q8[8 * l + jj] * (int) gridj * (signs[l] & kmask_iq2xs[jj] ? -1 : 1);
                                    }
                                }
                                const float dsc = d_w * (float) q8b->ds[0] * 0.25f;
                                accs[j] += dsc * ((0.5f + (float) ls1) * (float) sumi1
                                                + (0.5f + (float) ls2) * (float) sumi2);
                            }
                        }
                    }
                }
                for (int j = 0; j < m; ++j) {
                    *(float *) (yrow + (size_t) sidx[j] * dst_slot_stride
                                + (size_t) tidx[j] * dst_tok_stride) = accs[j];
                }
            }
        });
}

}  // namespace

bool ggml_sycl_mtp_dv_fused(ggml_backend_sycl_context & ctx,
                            const ggml_tensor * src0, const ggml_tensor * src1,
                            const ggml_tensor * ids, ggml_tensor * dst) {
    if (!mtp_dv_eligible(dst)) return false;

    const int64_t ne10 = src1->ne[0];          // K
    const int64_t ne12 = src1->ne[2];          // B (verify batch)
    const int64_t n_ids = ids->ne[0];
    const int64_t N = src0->ne[1];             // rows per expert == dst->ne[0]
    const int64_t n_as = src0->ne[2];
    const queue_ptr stream = ctx.stream();
    const int padded_cols = GGML_PAD((int) ne10, MATRIX_ROW_PADDING);
    // PRODUCTION LAYOUTS (probe3): gate/up src1 [K,1,B] broadcast (q8 row =
    // token); down src1 [K,n_ids,B] PER-SLOT activations (the flat buffer is
    // n_ids*B contiguous K-rows in pair order p = t*n_ids+s — q8 row = pair).
    const bool per_slot = (src1->ne[1] != 1);
    const int64_t q8_rows = per_slot ? ne12 * n_ids : ne12;
    const int ids_stride = (int) (ids->nb[1] / sizeof(int32_t));  // production ids: strided view

    // WI-4 v1: allocate the permanent 8-byte overlap counter on first use
    // (single-threaded graph compute; recorded scope decision)
    if (g_mtp_dv_stats.dev == nullptr) {
        g_mtp_dv_stats.dev = sycl::malloc_device(2 * sizeof(int32_t), *stream);  // oneAPI 2026.1: (size, queue) overload
        stream->memset(g_mtp_dv_stats.dev, 0, 2 * sizeof(int32_t));
        stream->wait();
    }
    int32_t * stats_dev = (int32_t *) g_mtp_dv_stats.dev;

    // pool scratch (R4: compute-pool only — no new resident tensors)
    ggml_sycl_pool_alloc<char> q8_alloc(ctx.pool(),
        (size_t) q8_rows * padded_cols * sizeof(block_q8_1) / QK8_1);
    char * q8buf = q8_alloc.get();
    ggml_sycl_pool_alloc<char> grp_alloc(ctx.pool(),
        (size_t) (n_as + 2) * sizeof(int32_t) + (size_t) ne12 * n_ids * sizeof(int32_t));
    int32_t * off_dev = (int32_t *) grp_alloc.get();
    int32_t * pairs_dev = off_dev + (n_as + 2);

    // 1. pre-quantize activations to q8_1 (the B=1 MMVQ path's own quantizer —
    //    one arithmetic for the whole tree; B rows broadcast, or n_ids*B
    //    per-slot rows in pair order — the flat src1 buffer either way)
    quantize_row_q8_1_sycl<quantize_q8_1>((const float *) src1->data, q8buf,
                                          (int) ne10, (int) q8_rows, padded_cols, stream);
    // 2. device-side stable grouping (zero host syncs — ids consumed on device)
    stream->submit([&](sycl::handler & cgh) {
        mtp_dv_group_kernel(cgh, (const int32_t *) ids->data,
                            (int) (ne12 * n_ids), (int) n_ids, ids_stride,
                            (int) n_as, off_dev, pairs_dev, stats_dev);
    });
    // 3. fused main kernel (read-once per distinct expert; sentinel zero-fills)
    const size_t q8_row_stride = (size_t) padded_cols * sizeof(block_q8_1) / QK8_1;
    const int q8_pair_mode = per_slot ? 1 : 0;
    stream->submit([&](sycl::handler & cgh) {
        if (src0->type == GGML_TYPE_IQ2_XXS) {
            mtp_dv_fused_main_kernel<true>(cgh, src0->data, src0->nb[2], q8buf, q8_row_stride,
                off_dev, pairs_dev, dst->data, dst->nb[1], dst->nb[2],
                (int) ne10, (int) N, (int) n_as, (int) n_ids, q8_pair_mode);
        } else {
            mtp_dv_fused_main_kernel<false>(cgh, src0->data, src0->nb[2], q8buf, q8_row_stride,
                off_dev, pairs_dev, dst->data, dst->nb[1], dst->nb[2],
                (int) ne10, (int) N, (int) n_as, (int) n_ids, q8_pair_mode);
        }
    });
    // 4. WI-4 v1 verbose readout (env-gated; synchronous 8-byte D2H at dispatch
    //    time — queue provably alive; OFF in production = zero syncs; the
    //    bounded overlap probe arm enables it, the timing arms do not)
    if (mtp_dv_stats_verbose()) {
        int32_t host_stats[2] = {0, 0};
        stream->memcpy(host_stats, stats_dev, sizeof(host_stats));
        stream->wait();
        const double realized = host_stats[1] > 0 ? (double) host_stats[0] / (double) host_stats[1] : 0.0;
        fprintf(stderr, "[mtp-dv] node K=%d N=%d B=%d n_as=%lld: cumulative pairs=%d distinct=%d realized=%.3fx\n",
                (int) ne10, (int) N, (int) ne12, (long long) n_as, host_stats[0], host_stats[1], realized);
    }
    if (mtp_dv_debug_enabled() && g_mtp_dv_debug_count++ < 400) {
        fprintf(stderr, "[mtp-dv-debug] SELECT: K=%d N=%lld B=%lld n_ids=%lld n_as=%lld\n",
                (int) ne10, (long long) N, (long long) ne12, (long long) n_ids, (long long) n_as);
        fflush(stderr);
    }
    return true;
}