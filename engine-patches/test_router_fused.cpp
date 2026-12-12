// test_router_fused.cpp — op-level correctness test for GGML_OP_ROUTER_FUSED
// (arc-infer engine-op step B; engine-patches series).
//
// Validates the production op against the kernel-lab golden
// (kernel-lab/src/router_ref.h chain_ref — double-accum GEMV + softmax_ref +
// topk_ref + weights_norm_ref clamp path; the golden documents production
// file:line semantics, so golden agreement == production-path agreement)
// on production shapes (K=2048, N=256, topk=8, T=1) over RINST=40 rotating
// instances (the 40 trunk-layer routers), mirroring the kernel-lab data
// generation (router_fusion.cpp: W ~ N(0, 0.02), x ~ N(0, 1), seed 1234).
//
// Paths:
//   default    : sched [SYCL, CPU] — op executes on SYCL0 vs golden
//   --cpu-only : sched [CPU]       — op executes on the CPU backend vs golden
//
// Comparison gates:
//   - ids: EXACT (op tie-break = golden: value DESC, index ASC)
//   - weights: SYCL vs TOL_W (1e-5 abs; the lab measured 1.19e-7 for the
//     prototype); CPU vs TOL_W_CPU (2e-6 abs) — NOT bit-exact across
//   - gate row (fusion stage 1): fused gate vs TOL_GATE (2e-3 abs; the lab's
//     fused_1wg gate check was 1e-3 + 1e-5 — the float 8-element partial-sum
//     order differs from the double-accum golden)
//     toolchains: the double-accum GEMV contracts to FMA under the icx -O3
//     lib build but not under the g++ -O2 baseline test TU (fp-contract
//     difference) => ulp-level logits/probs/weights drift, ids stable.
//     Max drift is measured + reported (number stamped in the results record).
//
// Graph design (per instance): fused op ONLY — no eager tail chain in the
// same graph. Two S1 debugging findings forced this (2026-12-09):
//   (1) the in-tree topk-moe fusion pass (ggml-sycl/topk-moe.cpp, #25217)
//       NULL-derefs on a TRUNCATED tail chain (missing the production
//       trailing RESHAPE; crash ip inside ggml_sycl_fuse_topk_moe, fault
//       @0x50). Production graphs always carry the full tail, and the fused
//       emission replaces it entirely, so the hybrid/truncated shape is
//       test-only — the eager production path stays covered E2E (S5
//       fused_det_ab: op ON vs OFF at server level) + the 12-08 censuses.
//   (2) a hybrid graph (op + chain in one split) also corrupted the heap in
//       CPU-only mode (double free after ~27 instances — suspected
//       ggml_cpu_try_fuse_ops traversal on the same truncated shape).
//
// The test ALSO gates the scheduler mechanism the op relies on: `ids` is a
// producer-less leaf written IN-PLACE by the op; alloc_graph+graph_compute
// must allocate and fill it without a host round-trip. I/O uses
// ggml_backend_tensor_set/get — ggml-sycl allocates usm::alloc::device
// buffers (host-invisible): raw memcpy/memset/->data reads fault.
// The ctx uses no_alloc=true: false makes scheduler pass-1 treat arena data
// as pre-allocated (buffer stays NULL => SYCL compute fault @+0x44).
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

static constexpr double TOL_W     = 1e-5; // fused(SYCL) weights vs golden
static constexpr double TOL_W_CPU = 2e-6; // fused(CPU) weights vs golden
static constexpr double TOL_GATE  = 2e-3; // fused gate row vs golden (lab fused_1wg gate: 1e-3 + 1e-5;
                                          // float 8-elem partial order vs the double-accum golden)

struct outs {
    std::vector<int32_t> ids;
    std::vector<float>   weights;
    float                gate;
};

static bool read_back(ggml_tensor * ids_t, ggml_tensor * w_t, ggml_tensor * g_t, outs & o) {
    if (!ids_t->data || !w_t->data || !g_t->data) return false;
    o.ids.resize(TOPK);
    o.weights.resize(TOPK);
    // backend API, NOT raw ->data: ggml-sycl buffers are usm::alloc::device
    // (host-invisible) — raw pointer reads fault on the SYCL path
    ggml_backend_tensor_get(ids_t, o.ids.data(),     0, (size_t) TOPK * sizeof(int32_t));
    ggml_backend_tensor_get(w_t,   o.weights.data(), 0, (size_t) TOPK * sizeof(float));
    ggml_backend_tensor_get(g_t,   &o.gate,          0, sizeof(float));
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

    int fail = 0, id_mm = 0;
    double max_w_tgt_golden = 0, max_w_cpu_golden = 0;
    int tgt_w_fails = 0, cpu_w_fails = 0;
    double max_gate_err = 0;
    int gate_fails = 0;

    for (int inst = 0; inst < RINST; ++inst) {
        std::vector<float> hW((size_t) K * N), hx((size_t) K), hwsh((size_t) K);
        for (auto & v : hW) v = ndw(rng);
        for (auto & v : hx) v = ndx(rng);
        for (auto & v : hwsh) v = ndw(rng);

        // golden (double-accum chain_ref == production semantics)
        std::vector<int32_t> gold_ids(TOPK);
        std::vector<float>   gold_probs(N), gold_w(TOPK);
        float gold_gate = 0.f;
        router_ref::chain_ref(hW.data(), hx.data(), hwsh.data(), (int) N, (int) K, (int) TOPK,
                              gold_ids.data(), gold_probs.data(), gold_w.data(), &gold_gate);

        // graph: fused op ONLY (see header comment for why no eager chain)
        struct ggml_init_params ip = {};
        ip.mem_size = 32 * 1024 * 1024;
        ip.mem_buffer = nullptr;
        ip.no_alloc = true; // scheduler-allocated leaves (pass-1 trap documented above)
        struct ggml_context * ctx = ggml_init(ip);
        if (!ctx) { fprintf(stderr, "FAIL: ggml_init inst=%d\n", inst); return 2; }

        struct ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
        struct ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        struct ggml_tensor * idf  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, TOPK, 1);
        struct ggml_tensor * wshf = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
        struct ggml_tensor * gatef = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1);
        ggml_set_name(x, "x"); ggml_set_name(w, "w"); ggml_set_name(idf, "ids_fused");
        ggml_set_name(wshf, "wsh"); ggml_set_name(gatef, "gate_fused");

        struct ggml_tensor * wf = ggml_router_fused(ctx, x, w, idf, wshf, gatef); // [TOPK,1] f32 (dst)

        struct ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, wf);

        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            fprintf(stderr, "FAIL: alloc_graph inst=%d\n", inst); return 2;
        }

        // fill inputs via the backend API (device-USM-safe)
        if (!x->data || !w->data || !idf->data || !wshf->data || !gatef->data) {
            fprintf(stderr, "FAIL: null data after alloc inst=%d (x=%p w=%p ids=%p wsh=%p gate=%p)\n",
                    inst, (void *) x->data, (void *) w->data, (void *) idf->data,
                    (void *) wshf->data, (void *) gatef->data);
            return 2;
        }
        ggml_backend_tensor_set(w,    hW.data(),   0, (size_t) K * N * sizeof(float));
        ggml_backend_tensor_set(x,    hx.data(),   0, (size_t) K * sizeof(float));
        ggml_backend_tensor_set(wshf, hwsh.data(), 0, (size_t) K * sizeof(float));
        // poison ids + gate: detects the in-place writes (and any uninitialized read)
        std::vector<int32_t> poison((size_t) TOPK, 0x5A5A5A5A);
        ggml_backend_tensor_set(idf, poison.data(), 0, (size_t) TOPK * sizeof(int32_t));
        std::vector<float> poison_g(1, -12345.f);
        ggml_backend_tensor_set(gatef, poison_g.data(), 0, sizeof(float));

        ggml_backend_sched_graph_compute(sched, gf);
        ggml_backend_sched_synchronize(sched);

        outs of;
        if (!read_back(idf, wf, gatef, of)) {
            fprintf(stderr, "FAIL: read_back inst=%d\n", inst); return 2;
        }

        // --- comparisons vs golden ---
        for (int64_t r = 0; r < TOPK; ++r) {
            const double d = std::fabs((double) of.weights[r] - (double) gold_w[r]);
            if (cpu_only) {
                max_w_cpu_golden = std::max(max_w_cpu_golden, d);
                if (d > TOL_W_CPU) {
                    printf("FAIL(cpu) inst=%d r=%lld w=%.9g/%.9g d=%.3e\n",
                           inst, (long long) r, of.weights[r], gold_w[r], d);
                    fail = 1; cpu_w_fails++;
                }
            } else {
                max_w_tgt_golden = std::max(max_w_tgt_golden, d);
                if (d > TOL_W) {
                    printf("FAIL(sycl) inst=%d r=%lld w=%.9g/%.9g d=%.3e\n",
                           inst, (long long) r, of.weights[r], gold_w[r], d);
                    fail = 1; tgt_w_fails++;
                }
            }
            if (of.ids[r] != gold_ids[r]) {
                printf("FAIL id inst=%d r=%lld fused=%d gold=%d\n",
                       inst, (long long) r, of.ids[r], gold_ids[r]);
                fail = 1; id_mm++;
            }
        }

        // gate row (fusion stage 1): sigmoid(shexp . x) vs the chain_ref golden
        const double gd = std::fabs((double) of.gate - (double) gold_gate);
        max_gate_err = std::max(max_gate_err, gd);
        if (gd > TOL_GATE) {
            printf("FAIL gate inst=%d fused=%.9g gold=%.9g d=%.3e\n", inst, of.gate, gold_gate, gd);
            fail = 1; gate_fails++;
        }

        ggml_backend_sched_reset(sched);
        ggml_free(ctx);
    }

    printf("== test_router_fused %s ==\n", cpu_only ? "CPU-only" : "SYCL(sched SYCL+CPU)");
    printf("instances=%d  ids mismatches=%d\n", RINST, id_mm);
    if (cpu_only) {
        printf("cpu weights vs golden: max_abs=%.3e (tol %.1e, fails=%d)\n",
               max_w_cpu_golden, TOL_W_CPU, cpu_w_fails);
    } else {
        printf("sycl weights vs golden: max_abs=%.3e (tol %.1e, fails=%d)\n",
               max_w_tgt_golden, TOL_W, tgt_w_fails);
    }
    printf("gate vs golden: max_abs=%.3e (tol %.1e, fails=%d)\n",
           max_gate_err, TOL_GATE, gate_fails);
    printf("== VERDICT: %s ==\n", fail ? "FAIL" : "PASS");
    return fail;
}