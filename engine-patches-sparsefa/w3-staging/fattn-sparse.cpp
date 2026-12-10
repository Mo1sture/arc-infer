#include "fattn.hpp"
#include "fattn-sparse.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>

static constexpr int64_t SPARSE_FA_PAD       = 256;
static constexpr int64_t SPARSE_FA_MIN_RATIO = 2;

extern int g_ggml_sycl_enable_sparse_fa;
extern int g_ggml_sycl_debug_sparse_fa;
extern int g_ggml_sycl_sparse_fa_margin;

static int sparse_fa_enabled(void) {
    return g_ggml_sycl_enable_sparse_fa;
}

static int sparse_fa_debug(void) {
    return g_ggml_sycl_debug_sparse_fa;
}

// slack above n_kv_max; callers may exceed the hint by a few always-attended positions
static int sparse_fa_margin(void) {
    return g_ggml_sycl_sparse_fa_margin;
}

// Deterministic (index-order) compaction — W3 determinism hardening
// (backlog item 4; design risk R5, SERVING.md §6.1 MTP-off contract).
//
// The upstream form (atomic fetch_add into a global counter) made the
// gathered K/V ORDER run-dependent. "Softmax over the selected set is
// permutation invariant" holds in EXACT arithmetic, NOT under fp32
// online-softmax accumulation — a run-to-run ulp-level non-determinism
// source. This 3-pass form produces the SAME SET in ASCENDING INDEX ORDER
// on every run (no atomics anywhere):
//   pass 1: per-chunk finite counts (one thread per chunk, serial scan —
//           deterministic by construction);
//   pass 2: exclusive prefix sum over the chunk counts (single_task; also
//           writes *count CLAMPED to n_kv_g and the *overflow flag);
//   pass 3: per-chunk re-scan scatter at the chunk's prefix offset; entries
//           past n_kv_g are dropped IN ORDER (deterministic degradation).
//
// Overflow guard (R4 — replaces the silent drop): the old form left *count
// possibly > n_kv_g while indices[] only holds n_kv_g slots, so a wrong
// hint made the gather kernels read indices[] OUT OF BOUNDS (silent
// corruption class). Here *count is clamped (no OOB possible) and
// *overflow/*total record the event; the DEBUG path reports it loudly
// (first-decode verification protocol). Production-loud WITHOUT a host sync
// is impossible by construction (any host read serializes the queue) — the
// clamp makes production overflow bounded + deterministic instead, and the
// DEBUG flag + the W1 first-decode verification gates are the loud-
// validation mechanism (decision recorded in the impl record).
//
// Cost: one extra mask read (n_kv × 2 B; 280 KB @ 140k — negligible vs the
// ~2.6 GiB/token the path saves; design §4 W3).
static constexpr int64_t SPARSE_FA_CHUNK = 1024;

static void sparse_fa_compact_mask(sycl::queue * stream,
                                   const sycl::half * __restrict__ mask,
                                   int32_t * __restrict__ indices,
                                   int32_t * __restrict__ count,   // [0] clamped total
                                   int32_t * __restrict__ overflow, // [1] 0/1 flag
                                   int32_t * __restrict__ total,    // [2] unclamped
                                   int32_t * __restrict__ chunk_counts,
                                   int32_t * __restrict__ chunk_offsets,
                                   const int64_t n_kv,
                                   const int64_t n_kv_g) {
    constexpr size_t WG = 256;
    const int64_t n_chunks = (n_kv + SPARSE_FA_CHUNK - 1) / SPARSE_FA_CHUNK;
    const int64_t global = GGML_PAD(n_chunks, (int64_t) WG);

    // pass 1: per-chunk finite counts (serial scan per owning thread)
    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) global), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) {
            const int64_t c = (int64_t) item.get_global_id(0);
            if (c >= n_chunks) {
                return;  // padding guard (LZ uniform-WG class)
            }
            const int64_t lo = c * SPARSE_FA_CHUNK;
            int64_t hi = lo + SPARSE_FA_CHUNK;
            if (hi > n_kv) {
                hi = n_kv;
            }
            int32_t cnt = 0;
            for (int64_t i = lo; i < hi; ++i) {
                cnt += sycl::isfinite((float) mask[i]) ? 1 : 0;
            }
            chunk_counts[c] = cnt;
        });

    // pass 2: exclusive prefix sum + clamped count + overflow flag
    stream->single_task([=]() {
        int32_t off = 0;
        for (int64_t c = 0; c < n_chunks; ++c) {
            chunk_offsets[c] = off;
            off += chunk_counts[c];
        }
        chunk_offsets[n_chunks] = off;  // == total
        *total    = off;
        *overflow = off > (int32_t) n_kv_g ? 1 : 0;
        *count    = off > (int32_t) n_kv_g ? (int32_t) n_kv_g : off;
    });

    // pass 3: scatter in index order at the chunk prefix offsets
    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) global), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) {
            const int64_t c = (int64_t) item.get_global_id(0);
            if (c >= n_chunks) {
                return;  // padding guard
            }
            const int64_t lo = c * SPARSE_FA_CHUNK;
            int64_t hi = lo + SPARSE_FA_CHUNK;
            if (hi > n_kv) {
                hi = n_kv;
            }
            int32_t pos = chunk_offsets[c];
            for (int64_t i = lo; i < hi; ++i) {
                if (sycl::isfinite((float) mask[i])) {
                    if (pos < (int32_t) n_kv_g) {  // overflow guard: drop in order
                        indices[pos] = (int32_t) i;
                    }
                    ++pos;
                }
            }
        });
}

// Rows along ne[0] are contiguous for every type used as a KV cache, so this is
// a plain byte copy and needs no per-type code. Padding slots are zeroed.
static void sparse_fa_gather_rows(sycl::queue * stream,
                                  const uint8_t * __restrict__ src,
                                  uint8_t * __restrict__ dst,
                                  const int32_t * __restrict__ indices,
                                  const int32_t * __restrict__ count,
                                  const size_t row_size,
                                  const size_t src_nb1,
                                  const size_t src_nb2,
                                  const int64_t n_kv_g,
                                  const int64_t n_head) {
    GGML_ASSERT(row_size % sizeof(uint32_t) == 0);
    const size_t words = row_size / sizeof(uint32_t);

    stream->parallel_for(
        sycl::range<3>((size_t) n_head, (size_t) n_kv_g, words),
        [=](sycl::id<3> id) {
            const int64_t h    = (int64_t) id[0];
            const int64_t slot = (int64_t) id[1];
            const size_t  w    = id[2];

            uint32_t * dst_row =
                (uint32_t *) (dst + ((size_t) (h * n_kv_g + slot)) * row_size);

            if (slot >= (int64_t) *count) {
                dst_row[w] = 0;
                return;
            }

            const uint32_t * src_row =
                (const uint32_t *) (src + (size_t) indices[slot] * src_nb1 +
                                    (size_t) h * src_nb2);
            dst_row[w] = src_row[w];
        });
}

static void sparse_fa_gather_mask(sycl::queue * stream,
                                  const sycl::half * __restrict__ mask,
                                  sycl::half * __restrict__ mask_g,
                                  const int32_t * __restrict__ indices,
                                  const int32_t * __restrict__ count,
                                  const int64_t n_kv_g,
                                  const int64_t n_rows,
                                  const size_t mask_s1) {
    stream->parallel_for(
        sycl::range<2>((size_t) n_rows, (size_t) n_kv_g),
        [=](sycl::id<2> id) {
            const int64_t r    = (int64_t) id[0];
            const int64_t slot = (int64_t) id[1];

            sycl::half v = sycl::half(-INFINITY);
            if (slot < (int64_t) *count) {
                v = mask[(size_t) r * mask_s1 + (size_t) indices[slot]];
            }
            mask_g[(size_t) r * n_kv_g + slot] = v;
        });
}

static bool sparse_fa_applicable(const ggml_tensor * dst, int64_t & n_kv_g_out) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    if (!Q || !K || !V || !mask) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    if (n_kv_max <= 0) {
        return false;
    }

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    // single-token decode only; prefill amortises the scan already
    if (Q->ne[1] != 1) {
        return false;
    }
    if (K->ne[3] != 1 || V->ne[3] != 1 || mask->ne[2] != 1 || mask->ne[3] != 1) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16 || mask->ne[0] < K->ne[1]) {
        return false;
    }
    if (K->ne[2] != V->ne[2]) {
        return false;
    }

    // nb[1] may stride over heads (interleaved cache); only ne[0] must be contiguous
    if (K->nb[0] != ggml_type_size(K->type) || V->nb[0] != ggml_type_size(V->type)) {
        return false;
    }

    const size_t k_row = ggml_row_size(K->type, K->ne[0]);
    const size_t v_row = ggml_row_size(V->type, V->ne[0]);
    if (k_row % sizeof(uint32_t) || v_row % sizeof(uint32_t)) {
        return false;
    }

    const int64_t n_kv_g = GGML_PAD((int64_t) n_kv_max + sparse_fa_margin(), SPARSE_FA_PAD);
    if (n_kv_g * SPARSE_FA_MIN_RATIO > K->ne[1]) {
        return false;
    }

    n_kv_g_out = n_kv_g;
    return true;
}

bool ggml_sycl_flash_attn_ext_sparse(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    int64_t n_kv_g = 0;
    if (!sparse_fa_enabled() || !sparse_fa_applicable(dst, n_kv_g)) {
        return false;
    }

    ggml_tensor * K    = dst->src[1];
    ggml_tensor * V    = dst->src[2];
    ggml_tensor * mask = dst->src[3];

    const int64_t n_kv     = K->ne[1];
    const int64_t n_head_k = K->ne[2];
    const int64_t n_rows_m = mask->ne[1];

    const size_t k_row = ggml_row_size(K->type, K->ne[0]);
    const size_t v_row = ggml_row_size(V->type, V->ne[0]);

    dpct::queue_ptr stream = ctx.stream();

    const int64_t n_chunks = (n_kv + SPARSE_FA_CHUNK - 1) / SPARSE_FA_CHUNK;

    ggml_sycl_pool_alloc<int32_t>    idx_alloc(ctx.pool(), (size_t) n_kv_g);
    // stats block: [0] clamped count, [1] overflow flag, [2] unclamped total.
    // The W3 compaction WRITES all three unconditionally — the old atomic
    // counter needed a reset kernel ("on Level Zero a queue memset is not
    // always ordered before the next kernel"); plain writes need none.
    ggml_sycl_pool_alloc<int32_t>    cnt_alloc(ctx.pool(), 3);
    ggml_sycl_pool_alloc<int32_t>    ccnt_alloc(ctx.pool(), (size_t) n_chunks + 1);
    ggml_sycl_pool_alloc<int32_t>    coffs_alloc(ctx.pool(), (size_t) n_chunks + 1);
    ggml_sycl_pool_alloc<uint8_t>    k_alloc(ctx.pool(), (size_t) n_head_k * n_kv_g * k_row);
    ggml_sycl_pool_alloc<uint8_t>    v_alloc(ctx.pool(), (size_t) n_head_k * n_kv_g * v_row);
    ggml_sycl_pool_alloc<sycl::half> m_alloc(ctx.pool(), (size_t) n_rows_m * n_kv_g);

    int32_t *    d_idx  = idx_alloc.get();
    int32_t *    d_cnt  = cnt_alloc.get();
    int32_t *    d_ccnt = ccnt_alloc.get();
    int32_t *    d_cofs = coffs_alloc.get();
    uint8_t *    d_K    = k_alloc.get();
    uint8_t *    d_V    = v_alloc.get();
    sycl::half * d_mask = m_alloc.get();

    sparse_fa_compact_mask(stream, (const sycl::half *) mask->data,
                           d_idx, d_cnt, d_cnt + 1, d_cnt + 2,
                           d_ccnt, d_cofs, n_kv, n_kv_g);

    sparse_fa_gather_rows(stream, (const uint8_t *) K->data, d_K, d_idx, d_cnt,
                          k_row, K->nb[1], K->nb[2], n_kv_g, n_head_k);

    sparse_fa_gather_rows(stream, (const uint8_t *) V->data, d_V, d_idx, d_cnt,
                          v_row, V->nb[1], V->nb[2], n_kv_g, n_head_k);

    sparse_fa_gather_mask(stream, (const sycl::half *) mask->data, d_mask,
                          d_idx, d_cnt, n_kv_g, n_rows_m,
                          mask->nb[1] / sizeof(sycl::half));

    if (sparse_fa_debug() && stream->ext_oneapi_get_state() != sycl::ext::oneapi::experimental::queue_state::recording) {
        int32_t h_stat[3] = { 0, 0, 0 };  // [0] clamped count, [1] overflow flag, [2] total
        SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(&h_stat, d_cnt, sizeof(h_stat))));
        SYCL_CHECK(CHECK_TRY_ERROR(stream->wait()));
        // loud overflow report (W3/R4): the base line format is unchanged so
        // the W1 first-decode parsers (finite=, OVERFLOW) keep working; the
        // OVERFLOW case additionally carries the dropped count + total.
        char ovf[64] = "";
        if (h_stat[1]) {
            snprintf(ovf, sizeof(ovf), "  OVERFLOW dropped=%d total=%d",
                     h_stat[2] - h_stat[0], h_stat[2]);
        }
        fprintf(stderr, "[FA-SPARSE] n_kv=%lld n_kv_max=%d n_kv_g=%lld finite=%d%s\n",
                (long long) n_kv, ggml_get_op_params_i32(dst, 4),
                (long long) n_kv_g, (int) h_stat[0], ovf);
    }

    // shallow copies retargeted at the gathered buffers; kernels are unchanged
    ggml_tensor K_g = *K;
    K_g.data      = d_K;
    K_g.ne[1]     = n_kv_g;
    K_g.nb[1]     = k_row;
    K_g.nb[2]     = (size_t) n_kv_g * k_row;
    K_g.nb[3]     = (size_t) n_head_k * n_kv_g * k_row;
    K_g.view_src  = nullptr;
    K_g.view_offs = 0;

    ggml_tensor V_g = *V;
    V_g.data      = d_V;
    V_g.ne[1]     = n_kv_g;
    V_g.nb[1]     = v_row;
    V_g.nb[2]     = (size_t) n_kv_g * v_row;
    V_g.nb[3]     = (size_t) V->ne[2] * n_kv_g * v_row;
    V_g.view_src  = nullptr;
    V_g.view_offs = 0;

    ggml_tensor M_g = *mask;
    M_g.data      = d_mask;
    M_g.ne[0]     = n_kv_g;
    M_g.nb[1]     = (size_t) n_kv_g * sizeof(sycl::half);
    M_g.nb[2]     = M_g.nb[1] * mask->ne[1];
    M_g.nb[3]     = M_g.nb[2];
    M_g.view_src  = nullptr;
    M_g.view_offs = 0;

    ggml_tensor dst_g = *dst;
    dst_g.src[1] = &K_g;
    dst_g.src[2] = &V_g;
    dst_g.src[3] = &M_g;
    dst_g.op_params[4] = 0;   // avoid re-entering this path

    ggml_sycl_flash_attn_ext(ctx, &dst_g);

    return true;
}
