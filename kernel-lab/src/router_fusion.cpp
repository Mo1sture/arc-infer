// ============================================================================
// router_fusion.cpp — arc-infer kernel-fusion prototype: Qwen4 MoE router
// chain (GEMV + softmax + top-8 + weight-normalize + shared-expert gate),
// production shape [K=2048, N=256] f32 + shexp [2048] f32, top-8 of 256.
//
// WHY (measured baselines, results/2026-12-08-tier-envelope/.../optime/):
//   production router role = 19.9 ms/tok (UD) / 15.9 (VAL) tok_med serialized:
//     ffn_gate_inp MUL_MAT  med 334.0 us/call x40.31  (F32 GEMV, oneMKL path:
//       gemm_flops 524288 < SYCL_F32_DNNL_MIN_GEMM_FLOPS -> dpct::gemm direct,
//       ggml-sycl.cpp:3277,3427-3445; no DMMV/MMQ for F32)
//     ffn_gate_inp_shexp    med 103.0 us/call x40.31
//     SOFT_MAX              med 106.7 us/call x40.31
//   lab FP32 GEMV for the same shape: 13.12 us (159.8 GB/s, 71% roofline,
//   results/2026-12-07-gemv-roofline.md) -> ~25x dispatch gap on the GEMV alone.
//   The top-k/weight-norm tail (ARGSORT/GET_ROWS/SUM_ROWS/CLAMP/DIV x40 layers)
//   is absent from BOTH SYCL instruments (round-3 GGML_SYCL_DEBUG census +
//   optime per-node agg) -> scheduler places it on CPU splits (per-layer
//   host work + split copies/syncs; mechanism flagged for source confirmation).
//
// ARMS (identical math, different launch decomposition; one rep = one chain
// instance = one "layer router"; 40 rotating instances = the 40 trunk layers):
//   split_emul : 6 launches  [gemv_main, gemv_reduce, softmax, topk, norm,
//                 shexp+sigmoid] — optimistic split baseline (lab-quality GEMV;
//                 production pays ~10 graph nodes + CPU splits per layer).
//   fused_2k   : 2 launches  [gemv_main(257 rows incl. shexp), fused_tail
//                 (split-reduce + softmax + top-8 + weight-norm + sigmoid)]
//   fused_1wg  : 1 launch    [single 1024-thread workgroup: split-K GEMV +
//                 shexp dot + full chain in local memory] — min dispatch tax,
//                 single-CU bandwidth bound (the trade-off the A/B quantifies).
//
// PRODUCTION CONTRACT (pinned tree b12992-1-g0570c9701; see router_ref.h):
//   llama-graph.cpp:2437-2565 (chain), qwen4exp.cpp:1264-1272 (shexp gate),
//   clamp floor 6.103515625e-5 (eps path inactive: expert_weights_norm_eps=0).
//
// Usage: router_fusion --device <selector> [--list] [--quick] [--no-correct]
//                      [--reps-ms N] [--csv PATH] [--arms a,b,c]
// ============================================================================
#include <sycl/sycl.hpp>
#include "router_ref.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#ifndef RF_COMPILER_VER
#define RF_COMPILER_VER "unknown"
#endif
#define ROOFLINE_GBS 224.0

using namespace sycl;
namespace rr = router_ref;

// production constants (docs/MODEL.md:34; qwen4exp.cpp:308,312)
static constexpr int RK   = 2048;              // n_embd
static constexpr int RN   = 256;               // n_expert routed
static constexpr int RTOPK = 8;                // n_expert_used
static constexpr int RINST = 40;               // trunk layers (identical shape)
static constexpr int RSPLIT = 8;               // split-K for GEMV arms
static constexpr int RBLK = 128;               // work-item granularity
static constexpr size_t RWB_PER_INST = (size_t)RN * RK * 4 + (size_t)RK * 4; // W + wshexp bytes

// tail workgroup size: RN+1 active threads, padded to a 128 multiple
// (barrier cost scales with workgroup size; 1024 was ~2x the tail work)
static constexpr int RTAIL_WG = 384;

static inline constexpr int pad_to(int v, int m) { return (v + m - 1) / m * m; }

// ============================================================================
// Device kernels
// ============================================================================

// split-K GEMV main. rows = RN (experts only) or RN+1 (row RN reads Wsh).
// ypart layout: [rows][RSPLIT] f32 partials.
static void gemv_main_h(handler& h, const float* W, const float* Wsh,
                        const float* x, float* ypart, int rows) {
    const int total = rows * RSPLIT;
    const int ksplit = RK / RSPLIT;
    h.parallel_for(nd_range<1>(pad_to(total, RBLK), RBLK), [=](nd_item<1> it) {
        int gid = it.get_global_id(0);
        if (gid >= total) return;
        int n = gid / RSPLIT, s = gid % RSPLIT;
        const float* row = (n < RN ? W + (size_t)n * RK : Wsh) + (size_t)s * ksplit;
        const float* xs = x + (size_t)s * ksplit;
        // 4 independent accumulator chains for ILP (scalar loads: memory-bound,
        // matches the proven gemv_bench FP32 row pattern)
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (int k = 0; k + 3 < ksplit; k += 4) {
            a0 += row[k + 0] * xs[k + 0];
            a1 += row[k + 1] * xs[k + 1];
            a2 += row[k + 2] * xs[k + 2];
            a3 += row[k + 3] * xs[k + 3];
        }
        for (int k = ksplit & ~3; k < ksplit; ++k) a0 += row[k] * xs[k];
        float acc = (a0 + a1) + (a2 + a3);
        ypart[(size_t)n * RSPLIT + s] = acc;
    });
}

// split-K reduce: ypart[rows][RSPLIT] -> y[rows]
static void reduce_h(handler& h, const float* ypart, float* y, int rows) {
    h.parallel_for(nd_range<1>(pad_to(rows, RBLK), RBLK), [=](nd_item<1> it) {
        int n = it.get_global_id(0);
        if (n >= rows) return;
        float s = 0.f;
        for (int i = 0; i < RSPLIT; ++i) s += ypart[(size_t)n * RSPLIT + i];
        y[n] = s;
    });
}

// softmax kernel (split_emul): global logits -> global probs, ggml semantics.
// One workgroup of 256; in-place tree reduction for max/sum (race-free:
// per-step reader slots [s,2s) and writer slots [0,s) are disjoint).
// Mirrors ggml_vec_soft_max_f32 (vec.cpp:704).
// local_accessor + group_barrier(get_group()) = the pinned tree's idiom
// (ggml-sycl.cpp:3043+).
static void softmax_h(handler& h, const float* logits, float* probs) {
    local_accessor<float, 1> lprobs(range<1>(RN), h);
    local_accessor<float, 1> lred(range<1>(RN), h);
    h.parallel_for(nd_range<1>(RN, RN), [=](nd_item<1> it) {
        int tid = it.get_local_id(0);
        lred[tid] = logits[tid];
        group_barrier(it.get_group());
        for (int s = RN / 2; s >= 1; s >>= 1) {
            if (tid < s) lred[tid] = sycl::max(lred[tid], lred[tid + s]);
            group_barrier(it.get_group());
        }
        float mx = lred[0];
        group_barrier(it.get_group());
        lprobs[tid] = sycl::exp(logits[tid] - mx);
        group_barrier(it.get_group());
        lred[tid] = lprobs[tid];
        group_barrier(it.get_group());
        for (int s = RN / 2; s >= 1; s >>= 1) {
            if (tid < s) lred[tid] += lred[tid + s];
            group_barrier(it.get_group());
        }
        float sum = lred[0];
        group_barrier(it.get_group());
        probs[tid] = lprobs[tid] / sum;
    });
}

// top-k kernel (split_emul): global probs -> global ids (DESC, tie: idx ASC).
// Parallel rank-based selection: each thread counts how many elements precede
// it under (value DESC, index ASC) — identical order to router_ref's serial
// scan, but O(RN) work spread across RN threads instead of one serial thread.
static void topk_h(handler& h, const float* probs, int32_t* ids) {
    local_accessor<float, 1> lprobs(range<1>(RN), h);
    local_accessor<int, 1>   lrank(range<1>(RN), h);
    h.parallel_for(nd_range<1>(RN, RN), [=](nd_item<1> it) {
        int tid = it.get_local_id(0);
        lprobs[tid] = probs[tid];
        group_barrier(it.get_group());
        float p = lprobs[tid];
        int rank = 0;
        for (int j = 0; j < RN; ++j) {
            float q = lprobs[j];
            if (q > p || (q == p && j < tid)) ++rank;
        }
        lrank[tid] = rank;
        group_barrier(it.get_group());
        if (lrank[tid] < RTOPK) ids[lrank[tid]] = tid;  // ranks distinct: unique slots
    });
}

// weight-norm kernel (split_emul): production GET_ROWS+SUM_ROWS+CLAMP+DIV
// collapsed into ONE kernel (favorable to the split arm; production pays 4
// nodes — llama-graph.cpp:2535-2565). Single work-item.
static void norm_h(handler& h, const float* probs, const int32_t* ids, float* weights) {
    h.parallel_for(range<1>(1), [=](id<1>) {
        float wsel[RTOPK];
        float s = 0.f;
        for (int r = 0; r < RTOPK; ++r) { wsel[r] = probs[ids[r]]; s += wsel[r]; }
        float denom = s > rr::ROUTER_WSUM_EPS ? s : rr::ROUTER_WSUM_EPS;  // clamp path
        for (int r = 0; r < RTOPK; ++r) weights[r] = wsel[r] / denom;
    });
}

// shared-expert gate kernel (split_emul): dot(wsh, x) + sigmoid, one launch
// (production pays MUL_MAT + SIGMOID + MUL nodes — qwen4exp.cpp:1264-1272).
static void shexp_h(handler& h, const float* Wsh, const float* x, float* gate) {
    local_accessor<float, 1> lsh(range<1>(RN), h);
    h.parallel_for(nd_range<1>(RN, RN), [=](nd_item<1> it) {
        int tid = it.get_local_id(0);
        float acc = 0.f;
        for (int k = tid * (RK / RN); k < (tid + 1) * (RK / RN); ++k)
            acc += Wsh[k] * x[k];
        lsh[tid] = acc;
        group_barrier(it.get_group());
        if (tid == 0) {
            float s = 0.f;
            for (int i = 0; i < RN; ++i) s += lsh[i];
            gate[0] = 1.0f / (1.0f + sycl::exp(-s));
        }
    });
}

// ---- fused tail (fused_2k kernel 2): split-reduce + softmax + top-8 +
//      weight-norm + sigmoid, one workgroup. Tree-reduction softmax +
//      rank-based parallel top-8 (no serial thread-0 scans). ----
// ypart layout: [RN+1][RSPLIT] (row RN = shexp partials).
static void fused_tail_h(handler& h, int wg, const float* ypart,
                         int32_t* ids, float* weights, float* gate) {
    local_accessor<float, 1> llogits(range<1>(RN), h);
    local_accessor<float, 1> lprobs(range<1>(RN), h);
    local_accessor<float, 1> lred(range<1>(RN), h);
    local_accessor<float, 1> lsel(range<1>(RTOPK), h);
    local_accessor<float, 1> lshlogit(range<1>(1), h);
    h.parallel_for(nd_range<1>(wg, wg), [=](nd_item<1> it) {
        int tid = it.get_local_id(0);
        // phase A: reduce split partials (threads 0..RN-1), shexp by thread RN
        if (tid < RN) {
            float s = 0.f;
            for (int i = 0; i < RSPLIT; ++i) s += ypart[(size_t)tid * RSPLIT + i];
            llogits[tid] = s;
        } else if (tid == RN) {
            float s = 0.f;
            for (int i = 0; i < RSPLIT; ++i) s += ypart[(size_t)RN * RSPLIT + i];
            lshlogit[0] = s;
        }
        group_barrier(it.get_group());
        // phase B: softmax — tree max, parallel exp, tree sum (threads < RN)
        if (tid < RN) lred[tid] = llogits[tid];
        group_barrier(it.get_group());
        for (int s = RN / 2; s >= 1; s >>= 1) {
            if (tid < s) lred[tid] = sycl::max(lred[tid], lred[tid + s]);
            group_barrier(it.get_group());
        }
        float mx = lred[0];
        group_barrier(it.get_group());
        if (tid < RN) lprobs[tid] = sycl::exp(llogits[tid] - mx);
        group_barrier(it.get_group());
        if (tid < RN) lred[tid] = lprobs[tid];
        group_barrier(it.get_group());
        for (int s = RN / 2; s >= 1; s >>= 1) {
            if (tid < s) lred[tid] += lred[tid + s];
            group_barrier(it.get_group());
        }
        float sum = lred[0];
        group_barrier(it.get_group());
        // phase C: rank-based top-8 (value DESC, index ASC — router_ref
        //          contract) + weight-norm + sigmoid. Normalize-then-barrier
        //          so the rank loop reads a stable array (no write race).
        if (tid < RN) lprobs[tid] = lprobs[tid] / sum;
        group_barrier(it.get_group());
        if (tid < RN) {
            float p = lprobs[tid];
            int rank = 0;
            for (int j = 0; j < RN; ++j) {
                float q = lprobs[j];
                if (q > p || (q == p && j < tid)) ++rank;
            }
            if (rank < RTOPK) { ids[rank] = tid; lsel[rank] = p; }
        }
        group_barrier(it.get_group());
        if (tid == 0) {
            float s = 0.f;
            for (int r = 0; r < RTOPK; ++r) s += lsel[r];
            float denom = s > rr::ROUTER_WSUM_EPS ? s : rr::ROUTER_WSUM_EPS;
            for (int r = 0; r < RTOPK; ++r) weights[r] = lsel[r] / denom;
            gate[0] = 1.0f / (1.0f + sycl::exp(-lshlogit[0]));
        }
    });
}

// ---- fused_1wg: single workgroup does GEMV + shexp + full chain. ----
// Mapping: tid = s*RN + e (s = K-slice, e = expert); SLICES = wg/RN.
// Each thread streams a contiguous RK/SLICES-float slice of its expert row
// (float4-vectorized; per-warp footprint = 32 * slice bytes, L1-resident).
static void fused_1wg_h(handler& h, int wg, const float* W, const float* Wsh,
                        const float* x, int32_t* ids, float* weights, float* gate) {
    const int SLICES = wg / RN;             // 4 @ wg=1024, 2 @ wg=512
    const int ksplit = RK / SLICES;
    local_accessor<float, 1> lpart(range<1>(wg), h);
    local_accessor<float, 1> llogits(range<1>(RN), h);
    local_accessor<float, 1> lprobs(range<1>(RN), h);
    local_accessor<float, 1> lsh(range<1>(RN), h);
    local_accessor<float, 1> lred(range<1>(RN), h);
    local_accessor<float, 1> lsel(range<1>(RTOPK), h);
    local_accessor<float, 1> lshlogit(range<1>(1), h);
    h.parallel_for(nd_range<1>(wg, wg), [=](nd_item<1> it) {
        int tid = it.get_local_id(0);
        int s = tid / RN, e = tid % RN;
        // phase A: split-K GEMV partial (thread (s,e): row e, slice s)
        {
            const float* row = W + (size_t)e * RK + (size_t)s * ksplit;
            const float* xs = x + (size_t)s * ksplit;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            for (int k = 0; k + 3 < ksplit; k += 4) {
                a0 += row[k + 0] * xs[k + 0];
                a1 += row[k + 1] * xs[k + 1];
                a2 += row[k + 2] * xs[k + 2];
                a3 += row[k + 3] * xs[k + 3];
            }
            for (int k = ksplit & ~3; k < ksplit; ++k) a0 += row[k] * xs[k];
            lpart[tid] = (a0 + a1) + (a2 + a3);
        }
        // phase B: shexp partial dot (threads 0..RN-1, 8 elems each)
        if (tid < RN) {
            float acc = 0.f;
            for (int k = tid * (RK / RN); k < (tid + 1) * (RK / RN); ++k)
                acc += Wsh[k] * x[k];
            lsh[tid] = acc;
        }
        group_barrier(it.get_group());
        // phase C: reduce partials -> logits; shexp logit by thread RN
        if (tid < RN) {
            float sm = 0.f;
            for (int i = 0; i < SLICES; ++i) sm += lpart[i * RN + tid];
            llogits[tid] = sm;
        } else if (tid == RN) {
            float sm = 0.f;
            for (int i = 0; i < RN; ++i) sm += lsh[i];
            lshlogit[0] = sm;
        }
        group_barrier(it.get_group());
        // phase D: softmax — tree max, parallel exp, tree sum (threads < RN)
        if (tid < RN) lred[tid] = llogits[tid];
        group_barrier(it.get_group());
        for (int s = RN / 2; s >= 1; s >>= 1) {
            if (tid < s) lred[tid] = sycl::max(lred[tid], lred[tid + s]);
            group_barrier(it.get_group());
        }
        float mx = lred[0];
        group_barrier(it.get_group());
        if (tid < RN) lprobs[tid] = sycl::exp(llogits[tid] - mx);
        group_barrier(it.get_group());
        if (tid < RN) lred[tid] = lprobs[tid];
        group_barrier(it.get_group());
        for (int s = RN / 2; s >= 1; s >>= 1) {
            if (tid < s) lred[tid] += lred[tid + s];
            group_barrier(it.get_group());
        }
        float sum = lred[0];
        group_barrier(it.get_group());
        // phase E: rank-based top-8 (value DESC, index ASC) + weight-norm +
        // sigmoid. Normalize-then-barrier so the rank loop is race-free.
        if (tid < RN) lprobs[tid] = lprobs[tid] / sum;
        group_barrier(it.get_group());
        if (tid < RN) {
            float p = lprobs[tid];
            int rank = 0;
            for (int j = 0; j < RN; ++j) {
                float q = lprobs[j];
                if (q > p || (q == p && j < tid)) ++rank;
            }
            if (rank < RTOPK) { ids[rank] = tid; lsel[rank] = p; }
        }
        group_barrier(it.get_group());
        if (tid == 0) {
            float sm = 0.f;
            for (int r = 0; r < RTOPK; ++r) sm += lsel[r];
            float denom = sm > rr::ROUTER_WSUM_EPS ? sm : rr::ROUTER_WSUM_EPS;
            for (int r = 0; r < RTOPK; ++r) weights[r] = lsel[r] / denom;
            gate[0] = 1.0f / (1.0f + sycl::exp(-lshlogit[0]));
        }
    });
}

// ============================================================================
// Host: data, correctness, timing
// ============================================================================
struct RFResult {
    std::string shape, variant, selector, device;
    int reps = 0, launches = 0, instances = 0;
    double med_us = 0, mean_us = 0, std_us = 0, p5_us = 0, p95_us = 0, wall_us = 0;
    double gbps = 0;
    uint64_t weight_bytes = 0;
    bool dev_time = false;
};

static std::vector<RFResult> g_results;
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

static void print_res(const RFResult& r) {
    printf("%-26s %-10s reps=%-6d launches=%d cpy=%-2d %s med=%9.2fus mean=%9.2f sd=%8.2f p5=%9.2f p95=%9.2f wall=%9.2fus  %8.1f GB/s  wbytes/inst=%.3fMB\n",
           r.shape.c_str(), r.variant.c_str(), r.reps, r.launches, r.instances,
           r.dev_time ? "dev " : "wall",
           r.med_us, r.mean_us, r.std_us, r.p5_us, r.p95_us, r.wall_us,
           r.gbps, (double)r.weight_bytes / 1048576.0);
    fflush(stdout);
    if (!g_csv_path.empty()) {
        std::ofstream f(g_csv_path, std::ios::app);
        f << "CSVFUS," << r.shape << "," << r.variant << "," << r.selector << "," << r.device << ","
          << r.reps << "," << r.launches << "," << r.instances << "," << (r.dev_time ? "dev" : "wall") << ","
          << r.med_us << "," << r.mean_us << "," << r.std_us << "," << r.p5_us << "," << r.p95_us << ","
          << r.wall_us << "," << r.weight_bytes << "," << r.gbps << "\n";
    }
}

// ---- device instance data (40 layers: distinct W/x/wsh) ----
struct InstData {
    float *W, *x, *wsh;                 // device, [RINST] each
    int32_t *ids;                       // device outs (all arms)
    float *weights, *gate;
    float *ypart, *logits, *probs;      // scratch (device)
    std::vector<float> hW, hx, hwsh;    // host packs
    std::vector<int32_t> hids_ref;      // golden refs (host)
    std::vector<float> hw_ref, hgate_ref;
};

static void gen_instances(InstData& D, queue& q, unsigned seed) {
    D.hW.resize((size_t)RINST * RN * RK);
    D.hx.resize((size_t)RINST * RK);
    D.hwsh.resize((size_t)RINST * RK);
    std::mt19937 rng(seed);
    // realistic scales: trained-router-like weights (~0.02 std) x O(1)
    // normalized activations -> logit std ~1, top-8 boundary gaps ~1e-3..1e-2
    // (exercises near-tie tolerance paths; unit-variance would make softmax
    // one-hot and the id check vacuous)
    std::normal_distribution<float> ndw(0.f, 0.02f);
    std::normal_distribution<float> ndx(0.f, 1.f);
    for (size_t i = 0; i < D.hW.size(); ++i) D.hW[i] = ndw(rng);
    for (size_t i = 0; i < D.hx.size(); ++i) D.hx[i] = ndx(rng);
    for (size_t i = 0; i < D.hwsh.size(); ++i) D.hwsh[i] = ndw(rng);
    D.W = (float*)malloc_device((size_t)RINST * RN * RK * 4, q);
    D.x = (float*)malloc_device((size_t)RINST * RK * 4, q);
    D.wsh = (float*)malloc_device((size_t)RINST * RK * 4, q);
    q.memcpy(D.W, D.hW.data(), D.hW.size() * 4).wait();
    q.memcpy(D.x, D.hx.data(), D.hx.size() * 4).wait();
    q.memcpy(D.wsh, D.hwsh.data(), D.hwsh.size() * 4).wait();
    // scratch + outputs
    D.ids = (int32_t*)malloc_device((size_t)RINST * RTOPK * 4, q);
    D.weights = (float*)malloc_device((size_t)RINST * RTOPK * 4, q);
    D.gate = (float*)malloc_device(RINST * 4, q);
    D.ypart = (float*)malloc_device((size_t)RINST * (RN + 1) * RSPLIT * 4, q);
    D.logits = (float*)malloc_device((size_t)RINST * RN * 4, q);
    D.probs = (float*)malloc_device((size_t)RINST * RN * 4, q);
    // golden refs (host, double accum — router_ref.h)
    D.hids_ref.resize((size_t)RINST * RTOPK);
    D.hw_ref.resize((size_t)RINST * RTOPK);
    D.hgate_ref.resize(RINST);
    std::vector<float> probs((size_t)RN);
    for (int i = 0; i < RINST; ++i) {
        rr::chain_ref(D.hW.data() + (size_t)i * RN * RK,
                      D.hx.data() + (size_t)i * RK,
                      D.hwsh.data() + (size_t)i * RK,
                      RN, RK, RTOPK,
                      D.hids_ref.data() + (size_t)i * RTOPK,
                      probs.data(),
                      D.hw_ref.data() + (size_t)i * RTOPK,
                      D.hgate_ref.data() + i);
    }
}

// correctness compare for one arm's outputs across all instances
static bool check_arm(const std::string& arm, const InstData& D, queue& q) {
    std::vector<int32_t> ids((size_t)RINST * RTOPK);
    std::vector<float> w((size_t)RINST * RTOPK), g(RINST);
    q.memcpy(ids.data(), D.ids, ids.size() * 4).wait();
    q.memcpy(w.data(), D.weights, w.size() * 4).wait();
    q.memcpy(g.data(), D.gate, g.size() * 4).wait();
    double max_werr = 0, max_wref = 0, max_gerr = 0;
    int id_mismatch = 0, tie_boundary = 0;
    for (int i = 0; i < RINST; ++i) {
        for (int r = 0; r < RTOPK; ++r) {
            size_t j = (size_t)i * RTOPK + r;
            double dw = std::fabs((double)w[j] - (double)D.hw_ref[j]);
            max_werr = std::max(max_werr, dw);
            max_wref = std::max(max_wref, std::fabs((double)D.hw_ref[j]));
            if (ids[j] != D.hids_ref[j]) {
                // tolerate only when the selected weight is numerically
                // indistinguishable from golden (rank-boundary ties)
                if (dw < 1e-3) tie_boundary++;
                else id_mismatch++;
            }
        }
        max_gerr = std::max(max_gerr, std::fabs((double)g[i] - (double)D.hgate_ref[i]));
    }
    double wtol = 1e-3 * max_wref + 1e-5;
    bool wpass = max_werr <= wtol;
    bool gpass = max_gerr <= 1e-3 * 1.0 + 1e-5;   // gate in (0,1)
    bool ipass = id_mismatch == 0;
    printf("CHECK %-22s weights max_abs=%.3e tol=%.3e %s | gate max_abs=%.3e %s | ids mismatch=%d (tie-boundary tolerated=%d) %s\n",
           arm.c_str(), max_werr, wtol, wpass ? "PASS" : "FAIL",
           max_gerr, gpass ? "PASS" : "FAIL",
           id_mismatch, tie_boundary, ipass ? "PASS" : "FAIL");
    fflush(stdout);
    return wpass && gpass && ipass;
}

// ---- fixtures (constructed inputs at production shape) ----
// F1: all-zero W -> all logits 0 -> all probs tie (1/256) -> ids must be 0..7
//     (documented deterministic tie-break), weights = 1/8 each.
// F2: logit = [10,0,...,0] -> probs[0]~1 -> ids[0]=0, rest ascending ties.
// F3: rank-8/9 boundary near-tie (golden prob gap ~2.6e-7) -> deterministic pick.
// Each fixture: device arm vs router_ref golden AND golden vs hand property.
static bool run_fixtures(queue& q, int wg, const std::string& arm) {
    std::vector<float> hW((size_t)RN * RK, 0.f), hx(RK, 0.f), hwsh(RK, 0.f);
    float *W = (float*)malloc_device((size_t)RN * RK * 4, q);
    float *x = (float*)malloc_device(RK * 4, q);
    float *wsh = (float*)malloc_device(RK * 4, q);
    int32_t *ids = (int32_t*)malloc_device(RTOPK * 4, q);
    float *weights = (float*)malloc_device(RTOPK * 4, q);
    float *gate = (float*)malloc_device(4, q);
    float *ypart = (float*)malloc_device((size_t)(RN + 1) * RSPLIT * 4, q);
    float *logits = (float*)malloc_device(RN * 4, q);
    float *probs = (float*)malloc_device(RN * 4, q);
    bool ok = true;
    std::vector<int32_t> gid(RTOPK);   // device outputs
    std::vector<float> gw(RTOPK);
    float ggate = 0.f;

    auto run_arm = [&](const float* hWp, const float* hxp, const float* hwshp) {
        q.memcpy(W, hWp, (size_t)RN * RK * 4).wait();
        q.memcpy(x, hxp, RK * 4).wait();
        q.memcpy(wsh, hwshp, RK * 4).wait();
        if (arm == "split_emul") {
            auto e1 = q.submit([&](handler& h) { gemv_main_h(h, W, wsh, x, ypart, RN); });
            auto e2 = q.submit([&](handler& h) { h.depends_on(e1); reduce_h(h, ypart, logits, RN); });
            auto e3 = q.submit([&](handler& h) { h.depends_on(e2); softmax_h(h, logits, probs); });
            auto e4 = q.submit([&](handler& h) { h.depends_on(e3); topk_h(h, probs, ids); });
            auto e5 = q.submit([&](handler& h) { h.depends_on(e4); norm_h(h, probs, ids, weights); });
            q.submit([&](handler& h) { h.depends_on(e5); shexp_h(h, wsh, x, gate); }).wait_and_throw();
        } else if (arm == "fused_2k") {
            auto e1 = q.submit([&](handler& h) { gemv_main_h(h, W, wsh, x, ypart, RN + 1); });
            q.submit([&](handler& h) { h.depends_on(e1); fused_tail_h(h, RTAIL_WG, ypart, ids, weights, gate); }).wait_and_throw();
        } else {
            q.submit([&](handler& h) { fused_1wg_h(h, wg, W, wsh, x, ids, weights, gate); }).wait_and_throw();
        }
        q.memcpy(gid.data(), ids, RTOPK * 4).wait();
        q.memcpy(gw.data(), weights, RTOPK * 4).wait();
        q.memcpy(&ggate, gate, 4).wait();
    };

    auto golden = [&](std::vector<int32_t>& gi, std::vector<float>& gwt, float& ggh) {
        std::vector<float> gp(RN);
        rr::chain_ref(hW.data(), hx.data(), hwsh.data(), RN, RK, RTOPK,
                      gi.data(), gp.data(), gwt.data(), &ggh);
    };

    auto dev_vs_golden = [&](const std::string& tag,
                             const std::vector<int32_t>& gi, const std::vector<float>& gwt, float ggh) {
        double maxw = 0, maxg = 0; int mism = 0, tieb = 0;
        for (int r = 0; r < RTOPK; ++r) {
            double d = std::fabs((double)gw[r] - (double)gwt[r]);
            maxw = std::max(maxw, d);
            if (gid[r] != gi[r]) { if (d < 1e-3) tieb++; else mism++; }
        }
        maxg = std::fabs((double)ggate - (double)ggh);
        bool good = maxw <= 1e-3 + 1e-5 && maxg <= 1e-3 + 1e-5 && mism == 0;
        printf("CHECK fixture %-12s %-10s dev-vs-golden w=%.3e gate=%.3e mism=%d tie=%d %s\n",
               tag.c_str(), arm.c_str(), maxw, maxg, mism, tieb, good ? "PASS" : "FAIL");
        fflush(stdout);
        return good;
    };

    std::vector<int32_t> gi(RTOPK);
    std::vector<float> gwt(RTOPK);
    float ggh = 0.f;

    // F1: zero W
    std::fill(hW.begin(), hW.end(), 0.f);
    std::fill(hx.begin(), hx.end(), 0.f);
    std::fill(hwsh.begin(), hwsh.end(), 0.f);
    run_arm(hW.data(), hx.data(), hwsh.data());
    golden(gi, gwt, ggh);
    bool f1p = true;
    for (int r = 0; r < RTOPK; ++r)
        if (gi[r] != r || std::fabs(gwt[r] - 0.125f) > 1e-5f) f1p = false;
    bool f1 = f1p && dev_vs_golden("F1(uniform)", gi, gwt, ggh);
    printf("CHECK fixture F1 property   %-10s golden ids=0..7 w=1/8 %s\n", arm.c_str(), f1p ? "PASS" : "FAIL");
    ok = ok && f1 && f1p;

    // F2: logit[0]=10 dominates
    std::fill(hW.begin(), hW.end(), 0.f);
    std::fill(hx.begin(), hx.end(), 0.f);
    hW[0] = 10.f; hx[0] = 1.f;
    run_arm(hW.data(), hx.data(), hwsh.data());
    golden(gi, gwt, ggh);
    bool f2p = (gi[0] == 0) && (std::fabs(gwt[0] - 1.0f) < 5e-3f);
    for (int r = 1; r < RTOPK; ++r) if (gi[r] != r) f2p = false;  // ties -> ascending
    bool f2 = f2p && dev_vs_golden("F2(dominant)", gi, gwt, ggh);
    printf("CHECK fixture F2 property   %-10s golden ids[0]=0 w[0]~1 ties-asc %s\n", arm.c_str(), f2p ? "PASS" : "FAIL");
    ok = ok && f2 && f2p;

    // F3: boundary near-tie — logits[0]=logits[7]=1, logits[8]=1-2.5e-5
    std::fill(hW.begin(), hW.end(), 0.f);
    std::fill(hx.begin(), hx.end(), 0.f);
    hx[0] = 1.f;
    hW[0] = 1.f; hW[7 * RK] = 1.f; hW[8 * RK] = 1.f - 2.5e-5f;
    run_arm(hW.data(), hx.data(), hwsh.data());
    golden(gi, gwt, ggh);
    bool f3p = (gi[0] == 0) && (gi[1] == 7) && (gi[2] == 8);  // tie 0<7 idx-asc, then 8
    bool f3 = f3p && dev_vs_golden("F3(near-tie)", gi, gwt, ggh);
    printf("CHECK fixture F3 property   %-10s golden ids[0..2]=0,7,8 %s\n", arm.c_str(), f3p ? "PASS" : "FAIL");
    ok = ok && f3 && f3p;

    sycl::free(W, q); sycl::free(x, q); sycl::free(wsh, q); sycl::free(ids, q);
    sycl::free(weights, q); sycl::free(gate, q); sycl::free(ypart, q);
    sycl::free(logits, q); sycl::free(probs, q);
    fflush(stdout);
    return ok;
}

// ---- timing: rep = one chain instance (round-robin over RINST) ----
static RFResult bench_arm(queue& q, const std::string& arm, const std::string& selector,
                          const std::string& device, const InstData& D, int wg, int reps_ms_target) {
    RFResult r;
    r.shape = "router_q4[2048x256]f32";
    r.variant = arm;
    r.selector = selector; r.device = device;
    r.instances = RINST;
    r.weight_bytes = RWB_PER_INST;
    r.launches = (arm == "split_emul") ? 6 : (arm == "fused_2k") ? 2 : 1;

    auto submit_one = [&](int rep) -> std::pair<event, event> {
        int i = rep % RINST;
        const float *W = D.W + (size_t)i * RN * RK;
        const float *x = D.x + (size_t)i * RK;
        const float *wsh = D.wsh + (size_t)i * RK;
        int32_t *ids = D.ids + (size_t)i * RTOPK;
        float *weights = D.weights + (size_t)i * RTOPK;
        float *gate = D.gate + i;
        float *ypart = D.ypart + (size_t)i * (RN + 1) * RSPLIT;
        float *logits = D.logits + (size_t)i * RN;
        float *probs = D.probs + (size_t)i * RN;
        if (arm == "split_emul") {
            auto e1 = q.submit([&](handler& h) { gemv_main_h(h, W, wsh, x, ypart, RN); });
            auto e2 = q.submit([&](handler& h) { h.depends_on(e1); reduce_h(h, ypart, logits, RN); });
            auto e3 = q.submit([&](handler& h) { h.depends_on(e2); softmax_h(h, logits, probs); });
            auto e4 = q.submit([&](handler& h) { h.depends_on(e3); topk_h(h, probs, ids); });
            auto e5 = q.submit([&](handler& h) { h.depends_on(e4); norm_h(h, probs, ids, weights); });
            auto e6 = q.submit([&](handler& h) { h.depends_on(e5); shexp_h(h, wsh, x, gate); });
            return {e1, e6};
        } else if (arm == "fused_2k") {
            auto e1 = q.submit([&](handler& h) { gemv_main_h(h, W, wsh, x, ypart, RN + 1); });
            auto e2 = q.submit([&](handler& h) { h.depends_on(e1); fused_tail_h(h, RTAIL_WG, ypart, ids, weights, gate); });
            return {e1, e2};
        } else {
            auto e1 = q.submit([&](handler& h) { fused_1wg_h(h, wg, W, wsh, x, ids, weights, gate); });
            return {e1, e1};
        }
    };

    // NOTE: all arms write ids/weights/gate through the per-instance output
    // buffers captured above (D.ids/D.weights/D.gate), so check_arm is uniform.

    auto t0 = std::chrono::steady_clock::now();
    submit_one(0).second.wait_and_throw();
    auto t1 = std::chrono::steady_clock::now();
    double est_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (est_ms <= 0) est_ms = 0.01;
    int reps = (int)(reps_ms_target / est_ms);
    reps = std::max(4, std::min(reps, 4096));
    r.reps = reps;
    for (int i = 0; i < 2; ++i) submit_one(i + 1).second.wait_and_throw();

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
    r.wall_us = std::chrono::duration<double, std::micro>(tw1 - tw0).count() / reps;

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
    r.gbps = (double)r.weight_bytes / (r.med_us * 1e-6) / 1e9;
    return r;
}

int main(int argc, char** argv) {
    std::string device_str, csv_path = "router_fusion.csv";
    bool do_list = false, quick = false, do_correct = true;
    int reps_ms = 400;
    std::vector<std::string> arms = {"split_emul", "fused_2k", "fused_1wg"};

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) device_str = argv[++i];
        else if (a == "--csv" && i + 1 < argc) csv_path = argv[++i];
        else if (a == "--list") do_list = true;
        else if (a == "--quick") quick = true;
        else if (a == "--no-correct") do_correct = false;
        else if (a == "--reps-ms" && i + 1 < argc) reps_ms = atoi(argv[++i]);
        else if (a == "--arms" && i + 1 < argc) {
            arms.clear();
            std::string spec = argv[++i], cur;
            for (char c : spec) { if (c == ',') { arms.push_back(cur); cur.clear(); } else cur += c; }
            if (!cur.empty()) arms.push_back(cur);
        }
        else { fprintf(stderr, "unknown arg: %s\n", a.c_str()); return 2; }
    }
    if (quick) reps_ms = std::min(reps_ms, 60);
    setvbuf(stdout, nullptr, _IOLBF, 0);
    g_csv_path = csv_path;

    if (do_list) {
        printf("router_fusion — Qwen4 MoE router chain prototype\n");
        printf("  shape   : K=%d N=%d topk=%d f32 (+ shexp K=%d)  x%d instances (layers)\n", RK, RN, RTOPK, RK, RINST);
        printf("  arms    : split_emul(6 launches) fused_2k(2) fused_1wg(1)\n");
        printf("  contract: llama-graph.cpp:2437-2565 + qwen4exp.cpp:1264-1272 (see router_ref.h)\n");
        return 0;
    }
    if (device_str.empty()) { fprintf(stderr, "need --device <selector> (see sycl-ls)\n"); return 2; }

    // ---- device selection (same version-proof pattern as gemv_bench) ----
    auto pick_device = [](const std::string& spec) -> device {
        std::string backend = spec.substr(0, spec.find(':'));
        size_t c2 = spec.find(':', backend.size() + 1);
        int idx = (c2 == std::string::npos) ? 0 : atoi(spec.c_str() + c2 + 1);
        sycl::backend be;
        if (backend == "level_zero" || backend == "ext_oneapi_level_zero")
            be = sycl::backend::ext_oneapi_level_zero;
        else if (backend == "opencl")
            be = sycl::backend::opencl;
        else { fprintf(stderr, "unknown backend '%s'\n", backend.c_str()); throw std::runtime_error("bad backend"); }
        std::vector<device> matching;
        for (auto& d : device::get_devices()) {
            if (!d.is_gpu()) continue;
            if (d.get_backend() != be) continue;
            matching.push_back(d);
        }
        if (idx >= 0 && idx < (int)matching.size()) return matching[idx];
        if (idx > 0 && idx - 1 < (int)matching.size()) return matching[idx - 1];
        fprintf(stderr, "no %s gpu #%d (found %zu)\n", backend.c_str(), idx, matching.size());
        throw std::runtime_error("device not found: " + spec);
    };
    device dev_sel;
    try { dev_sel = pick_device(device_str); }
    catch (std::exception& e) { fprintf(stderr, "device select failed: %s\n", e.what()); return 3; }
    queue q{dev_sel, property::queue::enable_profiling{}};

    auto dv = q.get_device();
    printf("== router_fusion (arc-infer kernel lab) ==\n");
    printf("selector=%s device=\"%s\" driver=%s cu=%d max_wg=%u\n",
           device_str.c_str(), dv.get_info<info::device::name>().c_str(),
           dv.get_info<info::device::driver_version>().c_str(),
           dv.get_info<info::device::max_compute_units>(),
           (unsigned)dv.get_info<info::device::max_work_group_size>());
    printf("build: icx=%s %s %s | reps_ms=%d\n", RF_COMPILER_VER, __DATE__, __TIME__, reps_ms);
    // production baseline annotation (self-contained log; sources in header)
    printf("baseline(prod, serialized scale, optime agg_UD.csv): router GEMV med=334.0us x40.31 + shexp 103.0us + SOFT_MAX 106.7us = 19.9ms/tok tok_med; lab FP32 GEMV same shape = 13.12us (2026-12-07 campaign)\n");
    fflush(stdout);

    // workgroup size for fused arms: min(1024, device max), multiple of RN
    unsigned max_wg = dv.get_info<info::device::max_work_group_size>();
    int wg = (int)std::min<unsigned>(1024u, max_wg);
    wg = wg / RN * RN;
    if (wg < RN) { fprintf(stderr, "device max_work_group_size %u < %d\n", max_wg, RN); return 4; }
    printf("fused workgroup size = %d (SLICES=%d)\n", wg, wg / RN);

    InstData D{};
    gen_instances(D, q, 0x50260808u);  // deterministic seed (2026-12-08)

    bool all_ok = true;
    if (do_correct) {
        printf("\n== CORRECTNESS (fixtures + %d production-shape instances vs router_ref golden) ==\n", RINST);
        for (auto& arm : arms) {
            bool fok = run_fixtures(q, wg, arm);
            // run the arm once over all instances, then check
            for (int i = 0; i < RINST; ++i) {
                const float *W = D.W + (size_t)i * RN * RK;
                const float *x = D.x + (size_t)i * RK;
                const float *wsh = D.wsh + (size_t)i * RK;
                if (arm == "split_emul") {
                    // one kernel per command group (SYCL requirement); chain via depends_on
                    auto e1 = q.submit([&](handler& h) { gemv_main_h(h, W, wsh, x, D.ypart + (size_t)i * (RN + 1) * RSPLIT, RN); });
                    auto e2 = q.submit([&](handler& h) { h.depends_on(e1); reduce_h(h, D.ypart + (size_t)i * (RN + 1) * RSPLIT, D.logits + (size_t)i * RN, RN); });
                    auto e3 = q.submit([&](handler& h) { h.depends_on(e2); softmax_h(h, D.logits + (size_t)i * RN, D.probs + (size_t)i * RN); });
                    auto e4 = q.submit([&](handler& h) { h.depends_on(e3); topk_h(h, D.probs + (size_t)i * RN, D.ids + (size_t)i * RTOPK); });
                    auto e5 = q.submit([&](handler& h) { h.depends_on(e4); norm_h(h, D.probs + (size_t)i * RN, D.ids + (size_t)i * RTOPK, D.weights + (size_t)i * RTOPK); });
                    q.submit([&](handler& h) { h.depends_on(e5); shexp_h(h, wsh, x, D.gate + i); }).wait_and_throw();
                } else if (arm == "fused_2k") {
                    auto e1 = q.submit([&](handler& h) { gemv_main_h(h, W, wsh, x, D.ypart + (size_t)i * (RN + 1) * RSPLIT, RN + 1); });
                    q.submit([&](handler& h) { h.depends_on(e1); fused_tail_h(h, RTAIL_WG, D.ypart + (size_t)i * (RN + 1) * RSPLIT, D.ids + (size_t)i * RTOPK, D.weights + (size_t)i * RTOPK, D.gate + i); }).wait_and_throw();
                } else {
                    q.submit([&](handler& h) { fused_1wg_h(h, wg, W, wsh, x, D.ids + (size_t)i * RTOPK, D.weights + (size_t)i * RTOPK, D.gate + i); }).wait_and_throw();
                }
            }
            q.wait_and_throw();
            bool cok = check_arm(arm, D, q);
            fflush(stdout);
            all_ok = all_ok && fok && cok;
        }
        printf("CORRECTNESS: %s\n", all_ok ? "ALL PASS" : "FAILURES PRESENT");
        if (!all_ok) { fprintf(stderr, "correctness failed — aborting before timing\n"); return 5; }
    }

    printf("\n== TIMING (same-window arms, rep = 1 chain instance, %d rotating instances) ==\n", RINST);
    for (auto& arm : arms) {
        RFResult r = bench_arm(q, arm, device_str, dv.get_info<info::device::name>(), D, wg, reps_ms);
        print_res(r);
        g_results.push_back(r);
        // per-token extrapolation hint (40.31 router calls/tok production census)
        printf("   -> est %.2f ms/tok device (x40.31 calls/tok) | wall %.2f ms/tok host-submit (x40.31)\n",
               r.med_us * 40.31 / 1000.0, r.wall_us * 40.31 / 1000.0);
        fflush(stdout);
    }

    printf("\nSUMMARY: %s\n", all_ok ? "correctness PASS" : "correctness FAIL");
    return all_ok ? 0 : 5;
}
