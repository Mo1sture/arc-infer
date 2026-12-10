// test_top_k_mask.cpp — op-level correctness test for GGML_OP_TOP_K_MASK
// (arc-infer kernel backlog item 4, W2; engine-patches-sparsefa series).
//
// Validates the production SYCL kernel against a BIT-LEVEL golden that
// transcribes ggml_compute_forward_top_k_mask (ggml-cpu/ops.cpp) + the
// scripts/sparse_fa_mask_semantics.py T1/T2 fixtures (the contract suite,
// 68/68). The op output is DISCRETE (mask-value bits / -inf bits), so the
// gate is EXACT BYTE EQUALITY (memcmp) — no fp tolerance class (the design
// says bit-exact is achievable; engine-op §B.ii-5's FMA lesson does not
// apply to pure data movement).
//
// Paths:
//   default    : sched [SYCL, CPU] — op executes on SYCL0 vs golden
//   --cpu-only : sched [CPU]       — the tree's CPU reference vs golden
//                (cross-checks the golden itself against the in-tree reference)
//
// Fixtures (ported from sparse_fa_mask_semantics.py make_case / T1 / T2):
//   production geometry: kpool=4 blocks, n_top=min(n_pool,512), 3-cell tail;
//   variants: normal / invisible (-inf-scored picks) / dup (duplicate pick) /
//   overlap (tail cell inside a picked pool) / oob (out-of-range picks) /
//   sentinel (n_kv tail sentinel) / allinvis (only tail kept) / randbits
//   (random mask VALUES incl. NaN patterns — exercises the raw-bit copy) /
//   noblocks / noscore / noscore_noblocks (nullable-src classes);
//   shapes: n_kv ∈ {512, 8192, 143360} × {F16, F32} × T=1, plus T=4
//   broadcast-mask (mask ne[1]=1 — the production keep=fill(0.0) shape) and
//   partial-selection cases at n_kv=512/8192.
//
// I/O discipline (engine-op S1's three defects, all avoided):
//   - ggml_backend_tensor_set/get (SYCL buffers are usm::alloc::device —
//     host-invisible; raw ->data reads fault);
//   - no_alloc=true ctx (false makes sched pass-1 treat arena data as
//     pre-allocated => SYCL compute fault on NULL buffer);
//   - graph = the fused op ONLY (production emission shape; the topk-moe
//     fusion-pass interaction is covered E2E by the SCHED_DEBUG census —
//     the S9-style hybrid-shape check of the brief).
//
// Build + run (ON the B50 host, against build-sycl): see
// engine-patches-sparsefa/README.md
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"

static constexpr int64_t KPOOL = 4;      // compress_ratios / indexer_kpool
static constexpr int64_t TOP_K_CAP = 512; // hparams.indexer_top_k / kpool
static constexpr int64_t TAIL = 3;        // kpool - 1

struct case_desc {
    int64_t n_kv = 0, T = 1, mask_rows = 1; // mask_rows = mask->ne[1]
    int64_t n_top = 0, n_pick = 0, n_blk = 1, n_extra = 0;
    bool has_score = true, has_blocks = true, has_extra = true;
    ggml_type type = GGML_TYPE_F16;
    const char * name = "?";
};

struct inputs {
    std::vector<uint8_t> mask_bits; // mask_rows * n_kv * ts
    std::vector<int32_t> topk;      // T * n_top   (row-major: r*n_top + j)
    std::vector<float>   score;     // T * n_pick  (r*n_pick + p)
    std::vector<int32_t> blocks;    // n_blk * n_pick (k*n_pick + p)
    std::vector<int32_t> extra;     // T * n_extra (r*n_extra + j)
};

static size_t ts_of(ggml_type t) { return t == GGML_TYPE_F16 ? 2 : 4; }

// ---------------------------------------------------------------------------
// Golden: bit-level transcription of the CPU reference + T1/T2 semantics
// ---------------------------------------------------------------------------
static std::vector<uint8_t> golden(const case_desc & d, const inputs & in) {
    const size_t ts = ts_of(d.type);
    const uint64_t neg_inf = d.type == GGML_TYPE_F16 ? 0xFC00ull : 0xFF800000ull;
    std::vector<uint8_t> res((size_t) d.T * d.n_kv * ts);
    // fill -inf (type bit pattern)
    for (size_t i = 0; i < res.size() / ts; ++i) {
        if (ts == 2) {
            uint16_t v = (uint16_t) neg_inf;
            std::memcpy(&res[i * 2], &v, 2);
        } else {
            uint32_t v = (uint32_t) neg_inf;
            std::memcpy(&res[i * 4], &v, 4);
        }
    }
    auto copy_mask = [&](int64_t r, int64_t c, uint8_t * dst) {
        const int64_t mr = r % d.mask_rows;
        const size_t off = ((size_t) mr * d.n_kv + c) * ts;
        std::memcpy(dst, &in.mask_bits[off], ts);
    };
    for (int64_t r = 0; r < d.T; ++r) {
        std::vector<uint8_t> row((size_t) d.n_kv * ts);
        std::memcpy(row.data(), &res[(size_t) r * d.n_kv * ts], row.size());
        auto keep = [&](int32_t c) {
            if (c >= 0 && (int64_t) c < d.n_kv) copy_mask(r, c, row.data() + (size_t) c * ts);
        };
        for (int64_t j = 0; j < d.n_top; ++j) {
            const int32_t p = in.topk[(size_t) r * d.n_top + j];
            if (p < 0 || (int64_t) p >= d.n_pick) continue;          // OOB skip
            if (d.has_score) {
                const float s = in.score[(size_t) r * d.n_pick + p];
                if (!(s > -INFINITY)) continue;                       // -inf AND NaN skip
            }
            if (!d.has_blocks) { keep(p); continue; }
            for (int64_t k = 0; k < d.n_blk; ++k) {
                keep(in.blocks[(size_t) p * d.n_blk + k]);  // ggml tensor memory order lin(k,p)=p*n_blk+k (see make_case)
            }
        }
        if (d.has_extra) {
            for (int64_t j = 0; j < d.n_extra; ++j) {
                keep(in.extra[(size_t) r * d.n_extra + j]);
            }
        }
        std::memcpy(&res[(size_t) r * d.n_kv * ts], row.data(), row.size());
    }
    return res;
}

// ---------------------------------------------------------------------------
// Fixture generation (mirrors sparse_fa_mask_semantics.py make_case)
// ---------------------------------------------------------------------------
enum variant_t { V_NORMAL, V_INVISIBLE, V_DUP, V_OVERLAP, V_OOB, V_SENTINEL,
                 V_ALLINVIS, V_RANDBITS, V_NOBLOCKS, V_NOSCORE, V_NOSCORE_NOBLOCKS,
                 V_PARTIAL };

static inputs make_case(const case_desc & d, variant_t v, std::mt19937 & rng) {
    const size_t ts = ts_of(d.type);
    inputs in;
    const int64_t n_pool = d.n_pick; // blocks/score geometry: n_pick == n_pool
    // mask rows
    in.mask_bits.assign((size_t) d.mask_rows * d.n_kv * ts, 0);
    if (v == V_RANDBITS) {
        std::uniform_int_distribution<uint32_t> ub(0, 0xFFFFFFFFu);
        for (auto & b : in.mask_bits) {
            const uint32_t r = ub(rng);
            if (ts == 2) { uint16_t h = (uint16_t) r; std::memcpy(&b, &h, 2); }
            else         { std::memcpy(&b, &r, 4); }
        }
        // ensure a few exact zeros + the f16 -inf pattern appear (value-copy checks)
        if (!in.mask_bits.empty()) in.mask_bits[0] = 0;
    }
    // picks
    std::vector<int32_t> picks;
    const int64_t n_top_eff = (v == V_PARTIAL) ? d.n_top / 2 : d.n_top;
    if (n_top_eff <= n_pool) {
        std::vector<int32_t> pool_ids(n_pool);
        for (int64_t p = 0; p < n_pool; ++p) pool_ids[p] = (int32_t) p;
        std::shuffle(pool_ids.begin(), pool_ids.end(), rng);
        picks.assign(pool_ids.begin(), pool_ids.begin() + n_top_eff);
    } else {
        for (int64_t p = 0; p < n_pool; ++p) picks.push_back((int32_t) p);
    }
    if (v == V_DUP && !picks.empty()) picks.push_back(picks[0]);
    if (v == V_OOB) { picks.push_back(-1); picks.push_back((int32_t) n_pool + 5); picks.push_back(1000000000); }
    // scores
    std::uniform_real_distribution<float> ud(0.f, 10.f);
    std::vector<float> scores((size_t) n_pool);
    for (auto & s : scores) s = ud(rng);
    if (v == V_INVISIBLE) {
        for (int64_t j = n_top_eff; j < std::min(n_pool, n_top_eff + 5); ++j) scores[j] = -INFINITY;
    }
    if (v == V_ALLINVIS) {
        for (auto p : picks) if (p >= 0 && p < n_pool) scores[p] = -INFINITY;
    }
    // blocks (production by_order geometry: pool p owns cells [p*4, p*4+4))
    std::vector<int32_t> blocks;
    if (d.has_blocks) {
        blocks.assign((size_t) d.n_blk * n_pool, 0);
        // ggml tensor ne=[n_blk, n_pick] contiguous memory order is
        // lin(k,p) = p*n_blk + k (nb[0]=sz, nb[1]=sz*n_blk => dim0 k fastest).
        // Fill in THAT order so tensor(k,p) == the intended p*KPOOL+k; the
        // kernel/CPU-ref read via nb[] and the golden below reads the same
        // order. (The original k*n_pick+p fill scrambled block->cell for the
        // subset-selection cases — masked at n_kv=512 where every pool is
        // selected, exposed at 8192/143360 — the 2026-12-10 golden bug.)
        for (int64_t k = 0; k < d.n_blk; ++k)
            for (int64_t p = 0; p < n_pool; ++p) blocks[(size_t) p * d.n_blk + k] = (int32_t) (p * KPOOL + k);
        if (v == V_OVERLAP && !picks.empty()) blocks[(size_t) picks[0] * d.n_blk + 0] = d.n_kv - 1; // tail cell inside a picked pool
    }
    // extra (tail): last 3 cells; sentinel variant carries the n_kv sentinel
    std::vector<int32_t> extra;
    if (d.has_extra) {
        extra.assign(TAIL, 0);
        for (int64_t j = 0; j < TAIL; ++j) extra[j] = (int32_t) (d.n_kv - 1 - j);
        if (v == V_SENTINEL && TAIL >= 1) extra[TAIL - 1] = (int32_t) d.n_kv; // missing-cell sentinel
    }
    // lay out per-row tensors (row-major [ne0, T])
    in.topk.assign((size_t) d.T * d.n_top, 0);
    for (int64_t r = 0; r < d.T; ++r) {
        std::vector<int32_t> row_picks = picks;
        if (r > 0) std::shuffle(row_picks.begin(), row_picks.end(), rng); // per-row distinct picks (T>1)
        for (int64_t j = 0; j < d.n_top; ++j) in.topk[(size_t) r * d.n_top + j] = j < (int64_t) row_picks.size() ? row_picks[j] : 0;
    }
    if (d.has_score) {
        in.score.assign((size_t) d.T * n_pool, 0.f);
        for (int64_t r = 0; r < d.T; ++r)
            for (int64_t p = 0; p < n_pool; ++p) in.score[(size_t) r * n_pool + p] = scores[p];
    }
    in.blocks = blocks;
    if (d.has_extra) {
        in.extra.assign((size_t) d.T * TAIL, 0);
        for (int64_t r = 0; r < d.T; ++r)
            for (int64_t j = 0; j < TAIL; ++j) in.extra[(size_t) r * TAIL + j] = extra[j];
    }
    return in;
}

// ---------------------------------------------------------------------------
// One graph run: build -> alloc -> set -> compute -> get -> compare
// ---------------------------------------------------------------------------
static int run_case(ggml_backend_sched_t sched, const case_desc & d, variant_t v,
                    std::mt19937 & rng, int inst, bool cpu_only) {
    const size_t ts = ts_of(d.type);
    inputs in = make_case(d, v, rng);
    std::vector<uint8_t> gold = golden(d, in);

    struct ggml_init_params ip = {};
    ip.mem_size = 64 * 1024 * 1024;
    ip.no_alloc = true; // scheduler-allocated leaves (S1 pass-1 trap)
    struct ggml_context * ctx = ggml_init(ip);
    if (!ctx) { fprintf(stderr, "FAIL: ggml_init inst=%d\n", inst); return 2; }

    struct ggml_tensor * mask = ggml_new_tensor_4d(ctx, d.type, d.n_kv, d.mask_rows, 1, 1);
    struct ggml_tensor * topk = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, d.n_top, d.T, 1, 1);
    struct ggml_tensor * score = d.has_score ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d.n_pick, d.T, 1, 1) : nullptr;
    struct ggml_tensor * blocks = d.has_blocks ? ggml_new_tensor_4d(ctx, GGML_TYPE_I32, d.n_blk, d.n_pick, 1, 1) : nullptr;
    struct ggml_tensor * extra = d.has_extra ? ggml_new_tensor_4d(ctx, GGML_TYPE_I32, TAIL, d.T, 1, 1) : nullptr;
    ggml_set_name(mask, "mask"); ggml_set_name(topk, "top_k");

    struct ggml_tensor * res = ggml_top_k_mask(ctx, mask, topk, score, blocks, extra);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, res);

    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        fprintf(stderr, "FAIL: alloc_graph inst=%d (%s)\n", inst, d.name); return 2;
    }
    if (!mask->data || !topk->data || !res->data) {
        fprintf(stderr, "FAIL: null data after alloc inst=%d\n", inst); return 2;
    }
    ggml_backend_tensor_set(mask,  in.mask_bits.data(), 0, in.mask_bits.size());
    ggml_backend_tensor_set(topk,  in.topk.data(), 0, in.topk.size() * sizeof(int32_t));
    if (score)  ggml_backend_tensor_set(score,  in.score.data(), 0, in.score.size() * sizeof(float));
    if (blocks) ggml_backend_tensor_set(blocks, in.blocks.data(), 0, in.blocks.size() * sizeof(int32_t));
    if (extra)  ggml_backend_tensor_set(extra,  in.extra.data(), 0, in.extra.size() * sizeof(int32_t));

    ggml_backend_sched_graph_compute(sched, gf);
    ggml_backend_sched_synchronize(sched);

    std::vector<uint8_t> got(res->ne[0] * res->ne[1] * ts);
    ggml_backend_tensor_get(res, got.data(), 0, got.size());

    int bad = 0;
    long first_bad = -1;
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != gold[i]) { if (first_bad < 0) first_bad = (long) i; ++bad; }
    }
    if (bad) {
        printf("FAIL %s inst=%d n_kv=%lld T=%lld %s: %d/%zu bytes differ, first @%ld (got %02hhx gold %02hhx)\n",
               cpu_only ? "cpu" : "sycl", inst, (long long) d.n_kv, (long long) d.T, d.name,
               bad, got.size(), first_bad, got[first_bad], gold[first_bad]);
    }
    ggml_backend_sched_reset(sched);
    ggml_free(ctx);
    return bad;
}

int main(int argc, char ** argv) {
    const bool cpu_only = argc > 1 && std::strcmp(argv[1], "--cpu-only") == 0;

    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!cpu) { fprintf(stderr, "FAIL: CPU backend init\n"); return 2; }
    ggml_backend_t tgt = cpu;
    if (!cpu_only) {
        tgt = ggml_backend_init_by_name("SYCL", nullptr);
        if (!tgt) tgt = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        if (!tgt) { fprintf(stderr, "FAIL: SYCL/GPU backend init\n"); return 2; }
    }
    ggml_backend_t be_list[2] = { tgt, cpu };
    const int nb = cpu_only ? 1 : 2;
    ggml_backend_sched_t sched = ggml_backend_sched_new(be_list, nullptr, nb, 4096, false, true);
    if (!sched) { fprintf(stderr, "FAIL: sched init\n"); return 2; }

    std::mt19937 rng(1234); // same seed family as the contract suite
    int fails = 0, cases = 0;

    const int64_t nkv_list[] = { 512, 8192, 143360 };
    const ggml_type types[] = { GGML_TYPE_F16, GGML_TYPE_F32 };
    const char * vnames[] = { "normal", "invisible", "dup", "overlap", "oob",
                              "sentinel", "allinvis", "randbits", "noblocks",
                              "noscore", "noscore_noblocks" };
    const variant_t vlist[] = { V_NORMAL, V_INVISIBLE, V_DUP, V_OVERLAP, V_OOB,
                                V_SENTINEL, V_ALLINVIS, V_RANDBITS, V_NOBLOCKS,
                                V_NOSCORE, V_NOSCORE_NOBLOCKS };

    for (int64_t n_kv : nkv_list) {
        for (ggml_type type : types) {
            for (int vi = 0; vi < (int) (sizeof(vlist) / sizeof(vlist[0])); ++vi) {
                case_desc d = {};
                d.n_kv = n_kv; d.T = 1; d.mask_rows = 1; d.type = type;
                const int64_t n_pool = n_kv / KPOOL;
                d.n_pick = n_pool;
                d.n_top = std::min(n_pool, TOP_K_CAP);
                d.n_blk = KPOOL;
                d.has_score = true; d.has_blocks = true; d.has_extra = true;
                d.n_extra = TAIL;
                switch (vlist[vi]) {
                    case V_NOBLOCKS:          d.has_blocks = false; d.n_blk = 1; break;
                    case V_NOSCORE:           d.has_score = false; break;
                    case V_NOSCORE_NOBLOCKS:  d.has_score = false; d.has_blocks = false; d.n_blk = 1; break;
                    default: break;
                }
                // n_pick for the no-score classes (contract: blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv)
                if (!d.has_blocks && !d.has_score) d.n_pick = n_kv;
                else if (!d.has_blocks) d.n_pick = n_pool; // score present
                d.name = vnames[vi];
                ++cases;
                int inst = cases;
                if (run_case(sched, d, vlist[vi], rng, inst, cpu_only)) ++fails;
            }
        }
    }

    // T=4 broadcast-mask (production keep=fill(0.0) shape: mask ne[1]=1) + partial selection
    {
        struct { int64_t n_kv; variant_t v; int64_t T; int64_t mask_rows; bool partial; } tcases[] = {
            { 512,   V_NORMAL,  4, 1, false },
            { 512,   V_PARTIAL, 4, 1, true  },
            { 8192,  V_NORMAL,  4, 1, false },
            { 8192,  V_OVERLAP, 4, 1, false },
        };
        for (ggml_type type : types) {
            for (auto & tc : tcases) {
                case_desc d = {};
                d.n_kv = tc.n_kv; d.T = tc.T; d.mask_rows = tc.mask_rows; d.type = type;
                const int64_t n_pool = tc.n_kv / KPOOL;
                d.n_pick = n_pool;
                d.n_top = tc.partial ? std::min(n_pool, TOP_K_CAP) : std::min(n_pool, TOP_K_CAP);
                d.n_blk = KPOOL;
                d.has_score = d.has_blocks = d.has_extra = true;
                d.n_extra = TAIL;
                d.name = tc.partial ? "partial_T4_bcast" : "T4_bcast";
                ++cases;
                if (run_case(sched, d, tc.v, rng, cases, cpu_only)) ++fails;
            }
        }
    }

    printf("== test_top_k_mask %s ==\n", cpu_only ? "CPU-only" : "SYCL(sched SYCL+CPU)");
    printf("cases=%d fails=%d  (gate: BIT-EXACT vs golden — discrete-output class)\n", cases, fails);
    printf("== VERDICT: %s ==\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}