// router_ref.h — reference semantics of the Qwen4 MoE router chain, shared by
// the host-side fixture tests (tests/test_router_ref.cpp) and the device
// prototype (router_fusion.cpp). Pure C++17, no SYCL, no containers: safe to
// include from both a plain host TU and an icpx -fsycl TU.
//
// Production contract (pinned tree b12992-1-g0570c9701, file:line verified
// 2026-12-08):
//   src/llama-graph.cpp:2437-2442  logits = MUL_MAT(ffn_gate_inp [K=2048,N=256] f32, x)
//   src/llama-graph.cpp:2452-2456  probs  = SOFT_MAX(logits)            (scale=1, max_bias=0)
//   src/llama-graph.cpp:2522       ids    = ARGSORT_TOP_K(probs, 8)     (DESC, see ggml.c:5467-5481)
//   src/llama-graph.cpp:2535-2537  wsel   = GET_ROWS(probs, ids)
//   src/llama-graph.cpp:2550-2565  weights= wsel / clamp(sum(wsel), 6.103515625e-5, inf)
//                                  (eps path exists at :2557-2559 but qwen4exp leaves
//                                   expert_weights_norm_eps=0 -> clamp path is production)
//   src/models/qwen4exp.cpp:1264-1272
//                                  gate = SIGMOID(MUL_MAT(ffn_gate_inp_shexp [2048] f32, x))
//
// Softmax reference: ggml/src/ggml-cpu/vec.cpp:704 ggml_vec_soft_max_f32
//   (subtract max, exp, sum, multiply by 1/sum).
// Argsort reference: ggml/src/ggml-cpu/ops.cpp:8845 uses std::sort with
//   cmp data[a] > data[b] — NOT stable, so exact-tie order is unspecified in
//   production. This reference uses a deterministic tie-break (value DESC,
//   then index ASC) and the fixture suite pins it; any divergence on exact
//   ties is a documented deviation, not a bug (ties are measure-zero on
//   random f32 activations; a tie fixture covers it explicitly).

#pragma once

#include <cmath>
#include <cstdint>

namespace router_ref {

// Production constants (docs/MODEL.md:34, src/models/qwen4exp.cpp:308,312).
constexpr int ROUTER_N   = 256;             // n_expert (routed)
constexpr int ROUTER_K   = 2048;            // n_embd
constexpr int ROUTER_TOPK = 8;              // n_expert_used
// Clamp floor from llama-graph.cpp:2560 (6.103515625e-5 = 2^-14).
constexpr float ROUTER_WSUM_EPS = 6.103515625e-5f;

// softmax over n values, ggml semantics (max-subtract, exp, sum, 1/sum scale).
// in/out: n floats. Returns sum of exp values (for reference checks).
inline double softmax_ref(const float * logits, float * probs, int n) {
    float mx = logits[0];
    for (int i = 1; i < n; ++i) mx = logits[i] > mx ? logits[i] : mx;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        float e = std::exp(static_cast<double>(logits[i]) - static_cast<double>(mx));
        probs[i] = static_cast<float>(e);
        sum += e;
    }
    float inv = static_cast<float>(1.0 / sum);
    for (int i = 0; i < n; ++i) probs[i] *= inv;
    return sum;
}

// top-k selection from probs (DESC), deterministic tie-break (value DESC,
// index ASC). Writes k ids and the corresponding selected probabilities
// (wsel), in descending order. Mirrors ARGSORT_TOP_K(probs, k) + GET_ROWS.
inline void topk_ref(const float * probs, int n, int k, int32_t * ids, float * wsel) {
    bool used[4096]; // n <= 4096 supported by fixtures; production n=256
    for (int i = 0; i < n; ++i) used[i] = false;
    for (int r = 0; r < k; ++r) {
        int best = -1;
        for (int i = 0; i < n; ++i) {
            if (used[i]) continue;
            if (best < 0 || probs[i] > probs[best] ||
                (probs[i] == probs[best] && i < best)) {
                best = i;
            }
        }
        used[best] = true;
        ids[r] = best;
        wsel[r] = probs[best];
    }
}

// Weight normalization, production clamp path (eps <= 0):
//   s = sum(wsel); weights[i] = wsel[i] / max(s, ROUTER_WSUM_EPS)
// eps path (eps > 0, llama-graph.cpp:2557-2559):
//   weights[i] = wsel[i] / (sum(wsel) + eps)
inline void weights_norm_ref(const float * wsel, int k, float * weights, double eps) {
    double s = 0.0;
    for (int i = 0; i < k; ++i) s += wsel[i];
    float denom = eps > 0.0
        ? static_cast<float>(s + eps)
        : (static_cast<float>(s) > ROUTER_WSUM_EPS ? static_cast<float>(s) : ROUTER_WSUM_EPS);
    for (int i = 0; i < k; ++i) weights[i] = wsel[i] / denom;
}

// sigmoid, ggml semantics (1/(1+exp(-x)), f32).
inline float sigmoid_ref(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

// Full router chain, golden reference (double accumulation in the GEMV).
//   W:      n*k floats, row-major per expert (row e contiguous, k elements)
//   x:      k floats (activation)
//   wshexp: k floats (shared-expert gate weight) — may be nullptr to skip
// Outputs: ids[k], weights[k], gate (sigmoid of shexp logit; NaN if skipped)
inline void chain_ref(const float * W, const float * x, const float * wshexp,
                      int n, int k, int topk,
                      int32_t * ids, float * probs, float * weights, float * gate) {
    // logits (double accum for golden reference)
    float * logits = new float[n];
    for (int e = 0; e < n; ++e) {
        double acc = 0.0;
        const float * w = W + static_cast<size_t>(e) * k;
        for (int j = 0; j < k; ++j) acc += static_cast<double>(w[j]) * x[j];
        logits[e] = static_cast<float>(acc);
    }
    softmax_ref(logits, probs, n);
    float * wsel = new float[topk];
    topk_ref(probs, n, topk, ids, wsel);
    weights_norm_ref(wsel, topk, weights, 0.0 /* production: clamp path */);
    if (wshexp) {
        double acc = 0.0;
        for (int j = 0; j < k; ++j) acc += static_cast<double>(wshexp[j]) * x[j];
        *gate = sigmoid_ref(static_cast<float>(acc));
    } else {
        *gate = NAN;
    }
    delete[] logits;
    delete[] wsel;
}

} // namespace router_ref
