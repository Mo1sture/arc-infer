// test_router_fused.cpp — op-level correctness test for GGML_OP_ROUTER_FUSED
// (arc-infer engine-op step B; engine-patches series).
//
// Validates the production op against TWO references on production shapes
// (K=2048, N=256, topk=8, T=1) over RINST=40 rotating instances (the 40
// trunk-layer routers), mirroring the kernel-lab data generation
// (kernel-lab/src/router_fusion.cpp: W ~ N(0, 0.02), x ~ N(0, 1), seed 1234):
//
//   (a) golden   — kernel-lab/src/router_ref.h chain_ref (host, double-accum
//                  GEMV + softmax_ref + topk_ref + weights_norm_ref clamp path)
//   (b) eager    — the production chain (MUL_MAT + SOFT_MAX + ARGSORT_TOP_K +
//                  GET_ROWS + SUM_ROWS/CLAMP/DIV norm) run through the SAME
//                  scheduler/backend — the pre-patch production path
//
// Paths:
//   default       : sched [SYCL, CPU] — fused op on SYCL vs golden (tol) and
//                   vs the eager chain (tol; ids exact), eager chain vs golden
//   --cpu-only    : sched [CPU] — fused op on the CPU backend vs golden
//                   (bit-exact expected: the CPU impl mirrors chain_ref)
//
// The test ALSO gates the scheduler mechanism the op relies on: `ids` is a
// producer-less leaf written IN-PLACE by the op (ggml-backend.cpp pass-4
// "4.cur" assigns it to the op's backend); alloc_graph+graph_compute must
// allocate and fill it without a host round-trip. A failure here (crash /
// garbage ids) means the in-place mechanism needs the documented pivot
// (two produced-output ops) — see engine-patches/README.md.
//
// Build + run (ON the B50 host, against build-sycl): see engine-patches/README.md
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"
#include "router_ref.h" // -I <arc-infer>/kernel-lab/src

static constexpr int64_t K    = 2048; // n_embd
static constexpr int64_t N    = 256;  // n_expert
static constexpr int64_t TOPK = 8;    // n_expert_used
static constexpr int     RINST = 40;  // trunk layers (rotating instances)
static constexpr float   WSUM_EPS = 6.103515625e-5f; // 2^-14 clamp floor

// tolerances: f32 split-K accumulation vs double-accum golden. The lab gate
// (results/2026-12-08-kernel-fusion/WINDOW-STATE.md) measured weights
// max_abs <= 1.19e-7 for the prototype; 1e-5 is generous but meaningful.
static constexpr double TOL_W = 1e-5;

struct outs {
    std::vector<int32_t> ids;
    std::vector<float>   weights;
};

static bool read_back(ggml_tensor * ids_t, ggml_tensor * w_t, outs & o) {
    if (!ids_t->data || !w_t->data) return false;
    o.ids.assign(ids_t->data, ids_t->data + TOPK);
    o.weights.assign((const float *) w_t->data, (const float *) w_t->data + TOPK);
    return true;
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

    std::mt19937 rng(1234);
    std::normal_distribution<float> ndw(0.f, 0.02f);
    std::normal_distribution<float> ndx(0.f, 1.f);

    int fail = 0, tie_events = 0;
    double max_abs_w_sycl_golden = 0, max_abs_w_eager_golden = 0, max_abs_w_fused_eager = 0;
    int id_mismatch_sycl = 0, id_mismatch_eager = 0;

    for (int inst = 0; inst < RINST; ++inst) {
        std::vector<float> hW((size_t) K * N), hx((size_t) K);
        for (auto & v : hW) v = ndw(rng);
        for (auto & v : hx) v = ndx(rng);

        // (a) golden
        std::vector<int32_t> gold_ids(TOPK);
        std::vector<float>   gold_probs(N), gold_w(TOPK);
        float gate = 0.f;
        router_ref::chain_ref(hW.data(), hx.data(), nullptr, (int) N, (int) K, (int) TOPK,
                              gold_ids.data(), gold_probs.data(), gold_w.data(), &gate);

        // graph: fused op + eager reference chain sharing x/w
        struct ggml_init_params ip = {};
        ip.mem_size = 32 * 1024 * 1024;
        ip.mem_buffer = nullptr;
        ip.no_alloc = false;
        struct ggml_context * ctx = ggml_init(ip);
        if (!ctx) { fprintf(stderr, "FAIL: ggml_init inst=%d\n", inst); return 2; }

        struct ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
        struct ggml_tensor * w  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        struct ggml_tensor * idf = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, TOPK, 1);
        ggml_set_name(x, "x"); ggml_set_name(w, "w"); ggml_set_name(idf, "ids_fused");

        struct ggml_tensor * wf = ggml_router_fused(ctx, x, w, idf); // [TOPK,1] f32 (dst)

        // eager production chain (build_moe_ffn sequence, clamp-norm path)
        struct ggml_tensor * lg  = ggml_mul_mat(ctx, w, x);            // [N,1]
        struct ggml_tensor * pr  = ggml_soft_max(ctx, lg);             // [N,1]
        struct ggml_tensor * ide = ggml_argsort_top_k(ctx, pr, TOPK);  // [TOPK,1] i32 view
        struct ggml_tensor * pr3 = ggml_reshape_3d(ctx, pr, 1, N, 1);
        struct ggml_tensor * wsel = ggml_get_rows(ctx, pr3, ide);      // [1,TOPK,1]
        struct ggml_tensor * w2  = ggml_reshape_2d(ctx, wsel, TOPK, 1);
        struct ggml_tensor * sm  = ggml_sum_rows(ctx, w2);             // [1,1]
        struct ggml_tensor * cl  = ggml_clamp(ctx, sm, WSUM_EPS, INFINITY);
        struct ggml_tensor * wn  = ggml_div(ctx, w2, cl);              // [TOPK,1]

        struct ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, wf);
        ggml_build_forward_expand(gf, wn);

        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            fprintf(stderr, "FAIL: alloc_graph inst=%d\n", inst); return 2;
        }

        // fill inputs (device pointers post-alloc; USM => plain memcpy)
        if (!x->data || !w->data || !idf->data) {
            fprintf(stderr, "FAIL: null data after alloc inst=%d (x=%p w=%p ids=%p)\n",
                    inst, (void *) x->data, (void *) w->data, (void *) idf->data);
            return 2;
        }
        std::memcpy(w->data, hW.data(), (size_t) K * N * 4);
        std::memcpy(x->data, hx.data(), (size_t) K * 4);
        // poison ids: detects the in-place write (and any uninitialized read)
        std::memset(idf->data, 0x5A, (size_t) TOPK * 4);

        ggml_backend_sched_graph_compute(sched, gf);
        ggml_backend_sched_synchronize(sched);

        outs of, oe;
        if (!read_back(idf, wf, of) || !read_back(ide, wn, oe)) {
            fprintf(stderr, "FAIL: read_back inst=%d\n", inst); return 2;
        }

        // --- comparisons ---
        for (int64_t r = 0; r < TOPK; ++r) {
            double d_s = std::fabs((double) of.weights[r] - gold_w[r]);
            double d_e = std::fabs((double) oe.weights[r] - gold_w[r]);
            double d_f = std::fabs((double) of.weights[r] - oe.weights[r]);
            max_abs_w_sycl_golden = std::max(max_abs_w_sycl_golden, d_s);
            max_abs_w_eager_golden = std::max(max_abs_w_eager_golden, d_e);
            max_abs_w_fused_eager = std::max(max_abs_w_fused_eager, d_f);
            if (d_s > TOL_W || d_e > TOL_W || d_f > TOL_W) {
                printf("FAIL inst=%d r=%lld weights sylv=%g sgv=%g sfe=%g (gold=%g)\n",
                       inst, (long long) r, d_s, d_e, d_f, gold_w[r]);
                fail = 1;
            }
            if (of.ids[r] != gold_ids[r]) {
                printf("FAIL inst=%d r=%lld fused id=%d gold=%d\n",
                       inst, (long long) r, of.ids[r], gold_ids[r]);
                fail = 1; id_mismatch_sycl++;
            }
            if (oe.ids[r] != gold_ids[r]) {
                // eager ARGSORT is an UNSTABLE sort (ops.cpp:8845) — exact ties
                // are unspecified in production (router_ref.h documents this);
                // count, don't hard-fail.
                tie_events++;
                id_mismatch_eager++;
            }
        }
        // CPU-only mode: the CPU impl mirrors chain_ref -> demand bit-exactness
        if (cpu_only) {
            for (int64_t r = 0; r < TOPK; ++r) {
                if (of.weights[r] != gold_w[r] || of.ids[r] != gold_ids[r]) {
                    printf("FAIL(cpu-exact) inst=%d r=%lld w=%g/%g id=%d/%d\n",
                           inst, (long long) r, of.weights[r], gold_w[r], of.ids[r], gold_ids[r]);
                    fail = 1;
                }
            }
        }

        ggml_backend_sched_reset(sched);
        ggml_free(ctx);
    }

    printf("== test_router_fused %s ==\n", cpu_only ? "CPU-only (bit-exact vs golden)" : "SYCL+CPU");
    printf("instances=%d  fused-vs-golden weights max_abs=%.3e  ids mismatches=%d\n",
           RINST, max_abs_w_sycl_golden, id_mismatch_sycl);
    printf("eager-vs-golden          weights max_abs=%.3e  id tie events=%d\n",
           max_abs_w_eager_golden, tie_events);
    printf("fused-vs-eager           weights max_abs=%.3e\n", max_abs_w_fused_eager);
    printf("tolerance=%.0e  => %s\n", TOL_W, fail ? "FAIL" : "PASS");

    ggml_backend_sched_free(sched);
    ggml_backend_free(tgt);
    ggml_backend_free(cpu);
    return fail;
}