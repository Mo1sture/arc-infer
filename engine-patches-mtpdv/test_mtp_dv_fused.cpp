// test_mtp_dv_fused.cpp — op-level correctness for the MTP fused draft-verify
// kernel (arc-infer Phase 2 kernel backlog item 3; WI-2 production kernel).
//
// Validates ggml_sycl_mtp_dv_fused (engine-patches-mtpdv/src/mtp-dv.cpp —
// the B>1 verify-batch fused batched expert-read selected inside
// ggml_sycl_mul_mat_id) on the production UD-IQ2_XXS shapes:
//   gate/up : as IQ2_XXS [2048, 512, 256]  (K=2048, N=512, 256 experts, top-8)
//   down    : as IQ2_XS  [ 512,2048, 256]  (K=512,  N=2048, 256 experts, top-8)
// Activation layout = production verify batch: b [K, 1, B] f32 (ne11==1
// broadcast — llama-graph.cpp:2648), ids [8, B] i32. B ∈ {2,3,4,5,8} (the
// design's wall set) + B=1 (the MMVQ-path adjacency class, the G1 reference).
//
// Gate set (engine-op bar — results/2026-12-09-engine-op/ precedent + the
// design's V-gates):
//   G1  fused(B>1, token t) vs the PRODUCTION-VERIFIED B=1 MMVQ path on the
//       same token (same q8_1 quantizer — the in-tree quantize_row_q8_1_sycl
//       pre-kernel both paths use; value-identical weight decode — the F-EP1
//       int-accum v3 form; the only difference is fp32 accumulation ORDER:
//       MMVQ's lane-xor tree vs the fused kernel's fixed group order):
//       NMSE <= 1e-8. This is the strict structural gate — it validates the
//       quantizer replication, weight decode, device-side grouping, and the
//       group-scale chain against the production-verified arithmetic with no
//       host reference of my own to get wrong. (Bitwise equality is NOT
//       expected across the two kernels' accumulation orders — NMSE ~1e-13
//       class; the 1e-8 gate carries 5 orders of margin.)
//   G2  self-determinism: two identical fused runs bitwise-identical.
//   G3  cross-B bitwise (the design's determinism-posture V-gate): a token's
//       output row is bitwise-identical across B values when its ids row is
//       identical (the fused kernel's per-(expert,row) accumulation is
//       token-independent — fixed group order, no atomics).
//   G4  -1 sentinel: dst rows of skipped (id==-1) slots are exactly 0.0f;
//       non-sentinel rows stay non-zero.
//   G5  fused (SYCL) vs CPU-backend sched NMSE <= 5e-4 (the F-EP1 harness's
//       accepted cross-backend class — q8_1 vs q8_K quantizer difference).
//   G6  (out-of-process) MTP_DV=0 stock path vs MTP_DV=1 fused: --dump mode
//       writes raw output floats; the compare script gates NMSE <= 5e-4.
//   G7  B=1 path equivalence — subsumed by G1 (the B=1 MMVQ run IS the
//       reference); reported per token as its own NMSE line.
//
// Weights: F-EP1 harness convention (std::mt19937, seed 1234 + inst; every
// qs byte random — all byte patterns are format-valid packings; d = exact
// fp16 power-of-two scales 2^-9..2^-4). x ~ N(0,1). 40 rotating instances.
// ids modes: rho=0 (8 distinct experts per token, tokens independent —
// no-overlap end), rho=1 (all tokens share the same 8 — full-overlap end),
// rho=0.5 (mixed: half of each token's top-8 drawn from token 0's set).
//
// Build + run (host, against build-sycl): see engine-patches-mtpdv/README.md
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>

#include "ggml.h"
#include "ggml-backend.h"

static constexpr int    RINST         = 40;       // rotating instances
static constexpr int    NIDS           = 8;       // top-8 routing
static constexpr double TOL_NMSE       = 5e-4;    // test-backend-ops MUL_MAT_ID class (F-EP1 precedent)
static constexpr double TOL_NMSE_STRICT = 1e-8;   // G1: same-quantizer, order-difference class
static const int BSET[] = {2, 3, 4, 5, 8};        // the design's wall set

struct shape_spec {
    const char * name;
    ggml_type    wtype;
    int64_t      k, n, nexp;
    int          blk;            // bytes per quant block (66 IQ2_XXS / 74 IQ2_XS)
};

static const shape_spec SHAPES[] = {
    {"gate_up_iq2xxs", GGML_TYPE_IQ2_XXS, 2048,  512, 256, 66},
    {"down_iq2xs",     GGML_TYPE_IQ2_XS,   512, 2048, 256, 74},
};

// exact fp16 power-of-two scale bits: exp field e+15 in [6,11] => 2^-9..2^-4
static inline uint16_t fp16_pow2_scale(std::mt19937 & rng) {
    return (uint16_t)((6 + (int)(rng() % 6)) << 10);
}

static void gen_weights(std::vector<uint8_t> & w, const shape_spec & s, std::mt19937 & rng) {
    const size_t nblk = (size_t)(s.k / 256) * (size_t) s.n * (size_t) s.nexp;
    w.assign(nblk * (size_t) s.blk, 0);
    std::uniform_int_distribution<int> dist(0, 255);
    for (size_t b = 0; b < nblk; ++b) {
        uint8_t * blk = w.data() + b * (size_t) s.blk;
        const uint16_t hbits = fp16_pow2_scale(rng);
        memcpy(blk, &hbits, 2);                       // d (ggml_half storage)
        for (int i = 2; i < s.blk; ++i) blk[i] = (uint8_t) dist(rng);  // qs (+scales for IQ2_XS)
    }
}

// ---- ids generation: rho modes over the [0, nexp) expert space
// rho=0: every token draws 8 fresh distinct experts (no-overlap end)
// rho=1: every token uses token 0's 8 experts (full-overlap end)
// rho=0.5: each token takes 4 of token 0's experts + 4 fresh distinct
static void gen_ids(std::vector<int32_t> & ids, int B, double rho, std::mt19937 & rng, bool sentinel = false) {
    ids.assign((size_t) NIDS * B, 0);
    std::vector<int> base;
    for (int e = 0; e < 256; ++e) base.push_back(e);
    std::shuffle(base.begin(), base.end(), rng);
    base.resize(NIDS);                       // token 0's expert set
    std::vector<int> pool = base;
    for (int t = 0; t < B; ++t) {
        std::vector<int> row;
        if (t == 0 || rho >= 1.0) {
            row = base;
        } else if (rho <= 0.0) {
            std::vector<int> fresh = base;    // copy of the full space order
            // draw 8 distinct fresh experts (exclude token 0's set for a true no-overlap end)
            std::vector<int> cand;
            for (int e = 0; e < 256; ++e) {
                if (std::find(base.begin(), base.end(), e) == base.end()) cand.push_back(e);
            }
            std::shuffle(cand.begin(), cand.end(), rng);
            row.assign(cand.begin(), cand.begin() + NIDS);
            (void) fresh;
        } else {
            // mixed: 4 from base + 4 fresh distinct
            std::vector<int> half = base;
            std::shuffle(half.begin(), half.end(), rng);
            half.resize(NIDS / 2);
            std::vector<int> cand;
            for (int e = 0; e < 256; ++e) {
                if (std::find(half.begin(), half.end(), e) == half.end() &&
                    std::find(base.begin(), base.end(), e) == base.end()) cand.push_back(e);
            }
            std::shuffle(cand.begin(), cand.end(), rng);
            row.assign(half.begin(), half.end());
            row.insert(row.end(), cand.begin(), cand.begin() + NIDS / 2);
            std::shuffle(row.begin(), row.end(), rng);
        }
        for (int s_i = 0; s_i < NIDS; ++s_i) ids[(size_t) s_i + (size_t) t * NIDS] = row[s_i];
    }
    if (sentinel) {
        // mark slot 0 of every token as skipped (id = -1) — G4 case
        for (int t = 0; t < B; ++t) ids[0 + (size_t) t * NIDS] = -1;
    }
    (void) pool;
}

struct run_out {
    std::vector<float> y;
    double compute_ms = 0.0;
};

// env-gated trace (GGML_MTPDV_TRACE=1): crash-localization checkpoints
static int g_trace_n = 0;
static inline void trace(const char * what, int B, const void * sched = nullptr) {
    if (getenv("GGML_MTPDV_TRACE")) {
        fprintf(stderr, "[trace] #%d %s B=%d sched=%p\n", ++g_trace_n, what, B, sched);
        fflush(stderr);
    }
}

// run one MUL_MAT_ID instance: b [k, 1, B], ids [NIDS, B] -> out [n, NIDS, B]
static bool run_instance(ggml_backend_sched_t sched, const shape_spec & s,
                         const std::vector<uint8_t> & w, const std::vector<float> & x,
                         const std::vector<int32_t> & ids, int B, run_out & ro) {
    struct ggml_init_params ip = {};
    ip.mem_size   = 8 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;   // scheduler-allocated leaves (F-EP1/test_router_fused pattern)
    struct ggml_context * ctx = ggml_init(ip);
    if (!ctx) return false;

    struct ggml_tensor * as  = ggml_new_tensor_3d(ctx, s.wtype, s.k, s.n, s.nexp);
    struct ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.k, 1, B);
    struct ggml_tensor * idf = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, NIDS, B);
    ggml_set_name(as, "as"); ggml_set_name(b, "b"); ggml_set_name(idf, "ids");
    struct ggml_tensor * out = ggml_mul_mat_id(ctx, as, b, idf);   // [n, NIDS, B, 1] f32
    if (!out) { ggml_free(ctx); return false; }

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    const bool ok = ggml_backend_sched_alloc_graph(sched, gf);
    if (!ok || !as->data || !b->data || !idf->data || !out->data) {
        if (!ok) fprintf(stderr, "FAIL: alloc_graph %s B=%d\n", s.name, B);
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(as,  w.data(),  0, w.size());
    ggml_backend_tensor_set(b,   x.data(),  0, (size_t) s.k * B * sizeof(float));
    ggml_backend_tensor_set(idf, ids.data(), 0, (size_t) NIDS * B * sizeof(int32_t));

    const auto t0 = std::chrono::steady_clock::now();
    trace("graph_compute-enter", B, sched);
    ggml_backend_sched_graph_compute(sched, gf);
    trace("graph_compute-exit", B, sched);
    ggml_backend_sched_synchronize(sched);
    trace("synchronize-exit", B, sched);
    const auto t1 = std::chrono::steady_clock::now();
    ro.compute_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const int64_t nout = out->ne[0] * out->ne[1] * out->ne[2];   // n * NIDS * B
    ro.y.assign((size_t) nout, 0.f);
    ggml_backend_tensor_get(out, ro.y.data(), 0, (size_t) nout * sizeof(float));

    ggml_backend_sched_reset(sched);
    ggml_free(ctx);
    return true;
}

// extract one token's output row [n * NIDS] from the [n, NIDS, B] column-major
// output (element (r, slot, t) at r + slot*n + t*n*NIDS)
static void token_row(const run_out & ro, int64_t n, int B, int t, std::vector<float> & out_row) {
    out_row.assign((size_t) n * NIDS, 0.f);
    for (int64_t r = 0; r < n; ++r)
        for (int slot = 0; slot < NIDS; ++slot)
            out_row[(size_t) r * NIDS + slot] = ro.y[(size_t) r + (size_t) slot * n + (size_t) t * n * NIDS];
}

static double nmse(const std::vector<float> & a, const std::vector<float> & b, double & max_abs) {
    if (a.size() != b.size()) { max_abs = 1e9; return 1e9; }
    double se = 0.f, sa = 0.f;
    max_abs = 0.f;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        se += d * d;
        sa += (double) a[i] * (double) a[i];
        if (fabs(d) > max_abs) max_abs = fabs(d);
    }
    return sa > 0 ? se / sa : se;
}

static bool bitwise_eq(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

static void dump_bin(const char * prefix, const char * tag, const char * shape, int B, int inst, const std::vector<float> & y) {
    char path[512];
    snprintf(path, sizeof(path), "%s_%s_%s_B%d_inst%02d.bin", prefix, tag, shape, B, inst);
    FILE * f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "FAIL: cannot open %s\n", path); return; }
    fwrite(y.data(), sizeof(float), y.size(), f);
    fclose(f);
}

int main(int argc, char ** argv) {
    bool cpu_only = false, sycl_only = false, no_check = false, stats_verbose = false;
    bool diag = false;
    const char * dump_prefix = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--cpu-only"))       cpu_only = true;
        else if (!std::strcmp(argv[i], "--sycl-only")) sycl_only = true;
        else if (!std::strcmp(argv[i], "--no-check"))  no_check = true;
        else if (!std::strcmp(argv[i], "--stats-verbose")) stats_verbose = true;
        else if (!std::strcmp(argv[i], "--diag"))      diag = true;
        else if (!std::strcmp(argv[i], "--dump") && i + 1 < argc) dump_prefix = argv[++i];
        else { fprintf(stderr, "FAIL: unknown arg %s\n", argv[i]); return 2; }
    }
    if (stats_verbose) setenv("GGML_SYCL_MTP_DV_STATS_VERBOSE", "1", 1);

    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!cpu) { fprintf(stderr, "FAIL: CPU backend init\n"); return 2; }

    ggml_backend_t tgt = cpu;
    if (!cpu_only) {
        tgt = ggml_backend_init_by_name("SYCL", nullptr);
        if (!tgt) tgt = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        if (!tgt) { fprintf(stderr, "FAIL: SYCL/GPU backend init\n"); return 2; }
    }

    // TWO schedulers with INDEPENDENT backends (F-EP1 harness pattern — the
    // first harness revision's vacuous-SYCL-vs-SYCL lesson): [SYCL, CPU]
    // places the op on SYCL (fused when eligible+enabled); a CPU-only
    // scheduler gives the genuine CPU-backend reference run (G5).
    ggml_backend_sched_t sched_multi = nullptr, sched_cpu = nullptr;
    if (!cpu_only) {
        ggml_backend_t be_list[2] = { tgt, cpu };
        sched_multi = ggml_backend_sched_new(be_list, nullptr, 2, 4096, false, true);
        if (!sched_multi) { fprintf(stderr, "FAIL: sched init (multi)\n"); return 2; }
        ggml_backend_t cpu_ref = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (!cpu_ref) { fprintf(stderr, "FAIL: CPU ref backend init\n"); return 2; }
        ggml_backend_t be_cpu_only[1] = { cpu_ref };
        sched_cpu = ggml_backend_sched_new(be_cpu_only, nullptr, 1, 4096, false, true);
        if (!sched_cpu) { fprintf(stderr, "FAIL: sched init (cpu)\n"); return 2; }
    } else {
        ggml_backend_t be_cpu_only[1] = { cpu };
        sched_cpu = ggml_backend_sched_new(be_cpu_only, nullptr, 1, 4096, false, true);
        if (!sched_cpu) { fprintf(stderr, "FAIL: sched init (cpu)\n"); return 2; }
    }

    int fail = 0, checks = 0;
    printf("# test_mtp_dv_fused — MTP fused draft-verify kernel op-level gates\n");
    printf("# gates: G1 fused-vs-B1-MMVQ NMSE<=%.0e | G2 self-det bitwise | G3 cross-B bitwise | G4 sentinel zero | G5 vs-CPU NMSE<=%.0e\n",
           TOL_NMSE_STRICT, TOL_NMSE);

    // ---- --diag: inst=0 B=2 gate-shape correlation matrix (the G1-failure
    // discriminator: broadcast vs permutation vs uncorrelated) ----
    if (diag) {
        const shape_spec & s = SHAPES[0];
        std::mt19937 rng(1234u);
        std::vector<uint8_t> w; gen_weights(w, s, rng);
        std::vector<float> x((size_t) s.k * 2);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto & v : x) v = nd(rng);
        std::vector<int32_t> ids_full; gen_ids(ids_full, 2, 0.0, rng);
        std::vector<int32_t> ids((size_t) NIDS * 2);
        for (int t = 0; t < 2; ++t)
            for (int slot = 0; slot < NIDS; ++slot)
                ids[(size_t) slot + (size_t) t * NIDS] = ids_full[(size_t) slot + (size_t) t * NIDS];
        run_out f2, m0, m1, c2;
        // ORDER DISCRIMINATOR: B=1 refs FIRST (before any fused B>1 run) —
        // if they match CPU now, the B>1 fused runs were corrupting state;
        // if still garbage, the B=1 reference setup itself differs.
        std::vector<float> x1(x.begin(), x.begin() + s.k);
        std::vector<int32_t> ids1((size_t) NIDS);
        for (int slot = 0; slot < NIDS; ++slot) ids1[slot] = ids[slot];
        run_instance(sched_multi, s, w, x1, ids1, 1, m0);
        std::vector<float> x2(x.begin() + s.k, x.begin() + 2 * s.k);
        std::vector<int32_t> ids2((size_t) NIDS);
        for (int slot = 0; slot < NIDS; ++slot) ids2[slot] = ids[(size_t) slot + NIDS];
        run_instance(sched_multi, s, w, x2, ids2, 1, m1);
        run_instance(sched_cpu, s, w, x, ids, 2, c2);
        run_instance(sched_multi, s, w, x, ids, 2, f2);
        std::vector<float> r_f0, r_f1, r_c0, r_c1;
        token_row(f2, s.n, 2, 0, r_f0);
        token_row(f2, s.n, 2, 1, r_f1);
        token_row(c2, s.n, 2, 0, r_c0);
        token_row(c2, s.n, 2, 1, r_c1);
        double ma;
        printf("DIAG corr-matrix (NMSE; rows=fused-B2 tokens, cols=refs):\n");
        printf("  fused_t0 vs mmvq_t0: %.3e | vs mmvq_t1: %.3e | vs cpu_t0: %.3e | vs cpu_t1: %.3e\n",
               nmse(r_f0, m0.y, ma), nmse(r_f0, m1.y, ma), nmse(r_f0, r_c0, ma), nmse(r_f0, r_c1, ma));
        printf("  fused_t1 vs mmvq_t0: %.3e | vs mmvq_t1: %.3e | vs cpu_t0: %.3e | vs cpu_t1: %.3e\n",
               nmse(r_f1, m0.y, ma), nmse(r_f1, m1.y, ma), nmse(r_f1, r_c0, ma), nmse(r_f1, r_c1, ma));
        printf("  mmvq_t0 vs cpu_t0: %.3e | mmvq_t1 vs cpu_t1: %.3e\n", nmse(m0.y, r_c0, ma), nmse(m1.y, r_c1, ma));
        printf("  raw first-4: fused_t0=[%g %g %g %g] mmvq_t0=[%g %g %g %g] cpu_t0=[%g %g %g %g]\n",
               r_f0[0], r_f0[1], r_f0[2], r_f0[3], m0.y[0], m0.y[1], m0.y[2], m0.y[3], r_c0[0], r_c0[1], r_c0[2], r_c0[3]);
        printf("  raw first-4: fused_t1=[%g %g %g %g] mmvq_t1=[%g %g %g %g] cpu_t1=[%g %g %g %g]\n",
               r_f1[0], r_f1[1], r_f1[2], r_f1[3], m1.y[0], m1.y[1], m1.y[2], m1.y[3], r_c1[0], r_c1[1], r_c1[2], r_c1[3]);
        // --- misalignment search: where do the mmvq_t0 values actually live? ---
        // scan every output element of the fused B=2 run, the cpu B=2 run, and
        // the mmvq B=1 runs themselves for near-exact matches of mmvq_t0[1..3].
        {
            const float probes[3] = { m0.y[1], m0.y[2], m0.y[3] };
            auto scan = [&](const char * tag, const std::vector<float> & v) {
                for (int pi = 0; pi < 3; ++pi) {
                    const float target = probes[pi];
                    for (size_t i = 0; i < v.size(); ++i) {
                        if (fabs(v[i] - target) < 1e-3f * (fabs(target) + 1e-6f)) {
                            const size_t Bx = (tag[0] == 'f' || tag[0] == 'c') ? 2 : 1;
                            const size_t r = i % s.n, sl = (i / s.n) % NIDS, t = i / (s.n * NIDS);
                            printf("  MATCH mmvq_t0[%d]=%g found in %s at (r=%zu,slot=%zu,t=%zu) flat=%zu (B=%zu)\n",
                                   pi + 1, target, tag, r, sl, t, i, Bx);
                        }
                    }
                }
            };
            scan("fusedB2", f2.y);
            scan("cpuB2", c2.y);
            scan("mmvqB1a", m0.y);
            scan("mmvqB1b", m1.y);
        }
        return 0;
    }

    for (const shape_spec & s : SHAPES) {
        double shape_g1_max = 0, shape_g5_max = 0;
        int shape_fails = 0;
        std::vector<double> ms_fused;

        for (int inst = 0; inst < RINST; ++inst) {
            std::mt19937 rng(1234u + (uint32_t) inst);
            const double rho = (inst % 3 == 0) ? 0.0 : (inst % 3 == 1) ? 0.5 : 1.0;
            const bool sentinel_inst = (inst == RINST - 1);   // last instance carries the G4 case

            std::vector<uint8_t> w;
            gen_weights(w, s, rng);
            int Bmax = BSET[sizeof(BSET) / sizeof(BSET) - 1];
            std::vector<float> x((size_t) s.k * Bmax);
            std::normal_distribution<float> nd(0.f, 1.f);
            for (auto & v : x) v = nd(rng);

            // per-B ids: token t's row is IDENTICAL across B values (the G3
            // precondition) — generate the Bmax-row id matrix once and take
            // prefixes... NOTE: prefixing changes nothing per-token (rows are
            // independent per token by construction of gen_ids for rho<=0.5;
            // for rho=1 all rows are base — also prefix-stable).
            std::vector<int32_t> ids_full;
            gen_ids(ids_full, Bmax, rho, rng, sentinel_inst);

            for (int B : BSET) {
                std::vector<int32_t> ids((size_t) NIDS * B);
                for (int t = 0; t < B; ++t)
                    for (int slot = 0; slot < NIDS; ++slot)
                        ids[(size_t) slot + (size_t) t * NIDS] = ids_full[(size_t) slot + (size_t) t * NIDS];

                run_out fused, fused2;
                if (!run_instance(sched_multi, s, w, x, ids, B, fused)) { shape_fails++; continue; }
                ms_fused.push_back(fused.compute_ms);
                if (dump_prefix) dump_bin(dump_prefix, "fused", s.name, B, inst, fused.y);

                if (no_check) continue;
                checks++;

                // G2: self-determinism (bitwise)
                if (!run_instance(sched_multi, s, w, x, ids, B, fused2)) { shape_fails++; continue; }
                if (!bitwise_eq(fused.y, fused2.y)) {
                    printf("FAIL G2 %s inst=%d B=%d: self-determinism mismatch\n", s.name, inst, B);
                    shape_fails++;
                }
                // G1/G5 skip on the sentinel instance: its ids carry -1 slots and
                // the B=1 MMVQ path's -1 handling is unspecified in-tree (production
                // top-8 is always valid) — G4 is the sentinel's dedicated gate.
                if (sentinel_inst) continue;

                // G1 (+G7): per-token vs B=1 MMVQ reference (strict, 1e-8)
                double tok_nmse_max = 0;
                for (int t = 0; t < B; ++t) {
                    std::vector<float> x1(x.begin() + (size_t) t * s.k, x.begin() + (size_t) (t + 1) * s.k);
                    std::vector<int32_t> ids1((size_t) NIDS);
                    for (int slot = 0; slot < NIDS; ++slot) ids1[slot] = ids[(size_t) slot + (size_t) t * NIDS];
                    run_out mmvq1;
                    if (!run_instance(sched_multi, s, w, x1, ids1, 1, mmvq1)) { shape_fails++; continue; }
                    if (dump_prefix) dump_bin(dump_prefix, "mmvq_b1", s.name, 1, inst * 16 + t, mmvq1.y);
                    std::vector<float> row_fused, row_mmvq;
                    token_row(fused, s.n, B, t, row_fused);
                    // SAME index convention on both sides: the B=1 output is
                    // raw flat y[r + s*n] — remap it through token_row exactly
                    // like the fused side (the first G1 revision compared the
                    // remapped fused row against the RAW B=1 array — element
                    // (0,0) coincides under both conventions, the rest compared
                    // scrambled indices => the NMSE ~2.0 first-run failure;
                    // the B=1 MMVQ output itself is correct — the diag value
                    // scan located them at their correct (r,slot) positions,
                    // and the F-EP1 dedicated B=1 harness passes on this tree).
                    token_row(mmvq1, s.n, 1, 0, row_mmvq);
                    double ma;
                    const double nm = nmse(row_fused, row_mmvq, ma);
                    if (nm > tok_nmse_max) tok_nmse_max = nm;
                    if (nm > TOL_NMSE_STRICT) {
                        printf("FAIL G1 %s inst=%d B=%d tok=%d: NMSE=%.3e max_abs=%.3e > %.0e\n",
                               s.name, inst, B, t, nm, ma, TOL_NMSE_STRICT);
                        shape_fails++;
                    }
                }
                if (tok_nmse_max > shape_g1_max) shape_g1_max = tok_nmse_max;

                // G3: cross-B bitwise — token 0's row vs the B=2 run's token 0
                // (cached across the B loop below via static storage per shape)
                static std::vector<float> tok0_ref;   // per-shape (shapes are sequential)
                static int tok0_ref_B = -1;
                if (B == 2) {
                    token_row(fused, s.n, B, 0, tok0_ref);
                    tok0_ref_B = B;
                } else if (!tok0_ref.empty()) {
                    std::vector<float> tok0_now;
                    token_row(fused, s.n, B, 0, tok0_now);
                    if (!bitwise_eq(tok0_ref, tok0_now)) {
                        printf("FAIL G3 %s inst=%d B=%d vs B=%d: token-0 row mismatch (non-bitwise)\n",
                               s.name, inst, B, tok0_ref_B);
                        shape_fails++;
                    }
                }
            }

            // G4: sentinel instance (slot 0 == -1 for all tokens) — dst rows
            // of slot 0 exactly zero; slots 1..NIDS-1 non-zero (sanity)
            if (sentinel_inst) {
                const int B = 4;
                std::vector<int32_t> ids((size_t) NIDS * B, -1);
                for (int t = 0; t < B; ++t)
                    for (int slot = 1; slot < NIDS; ++slot)
                        ids[(size_t) slot + (size_t) t * NIDS] = (int32_t)((inst * 7 + slot * 13 + t * 29) % 256);
                run_out fused;
                if (!run_instance(sched_multi, s, w, x, ids, B, fused)) { shape_fails++; }
                else {
                    int zero_ok = 1, nonzero_ok = 1;
                    for (int t = 0; t < B; ++t)
                        for (int64_t r = 0; r < s.n; ++r) {
                            if (fused.y[(size_t) r + 0 * s.n + (size_t) t * s.n * NIDS] != 0.0f) zero_ok = 0;
                            bool any_nonzero = false;
                            for (int slot = 1; slot < NIDS; ++slot)
                                if (fused.y[(size_t) r + (size_t) slot * s.n + (size_t) t * s.n * NIDS] != 0.0f) any_nonzero = true;
                            if (!any_nonzero) nonzero_ok = 0;
                        }
                    if (!zero_ok) { printf("FAIL G4 %s inst=%d: sentinel slot-0 rows not all zero\n", s.name, inst); shape_fails++; }
                    if (!nonzero_ok) { printf("FAIL G4 %s inst=%d: non-sentinel rows all zero (degenerate?)\n", s.name, inst); shape_fails++; }
                    checks++;
                }
            }

            // G5: fused vs CPU-backend sched (5e-4 class — cross-quantizer)
            if (!cpu_only && !no_check && inst % 8 == 0) {   // every 8th instance (cost control)
                const int B = 4;
                std::vector<int32_t> ids((size_t) NIDS * B);
                for (int t = 0; t < B; ++t)
                    for (int slot = 0; slot < NIDS; ++slot)
                        ids[(size_t) slot + (size_t) t * NIDS] = ids_full[(size_t) slot + (size_t) t * NIDS];
                run_out fused, cpub;
                if (run_instance(sched_multi, s, w, x, ids, B, fused) &&
                    run_instance(sched_cpu, s, w, x, ids, B, cpub)) {
                    double ma;
                    const double nm = nmse(fused.y, cpub.y, ma);
                    if (nm > shape_g5_max) shape_g5_max = nm;
                    if (nm > TOL_NMSE) {
                        printf("FAIL G5 %s inst=%d B=%d: NMSE=%.3e > %.0e\n", s.name, inst, B, nm, TOL_NMSE);
                        shape_fails++;
                    }
                    checks++;
                }
            }
        }

        std::sort(ms_fused.begin(), ms_fused.end());
        const double ms_med = ms_fused.empty() ? 0.0 : ms_fused[ms_fused.size() / 2];
        printf("SHAPE %s: inst=%d B={%d..} checks=%d fails=%d G1_maxNMSE=%.3e (tol %.0e) G5_maxNMSE=%.3e (tol %.0e) fused_ms_median=%.3f\n",
               s.name, RINST, BSET[0], checks, shape_fails, shape_g1_max, TOL_NMSE_STRICT, shape_g5_max, TOL_NMSE, ms_med);
        fail += shape_fails;
    }

    printf("%s: %d checks, %d fails\n", fail == 0 ? "PASS" : "FAIL", checks, fail);
    return fail == 0 ? 0 : 1;
}