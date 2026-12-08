// test_router_ref.cpp — host-only fixture tests for the router-chain
// reference semantics (router_ref.h). Runs anywhere with a C++17 compiler
// (no SYCL): this is the off-host half of the kernel-fusion correctness
// story — the device bench (router_fusion.cpp) checks arms against the same
// reference; this test pins the reference itself against hand-computed
// fixtures. Run via tests/run_local_tests.sh.
//
// Fixtures:
//   T1 softmax: known vector [1,2,3] -> exact expected probs; shift-invariance
//      (logits+100 -> identical probs); sum==1.
//   T2 topk: known ordering; exact-tie -> index-ascending pick (documented
//      deterministic tie-break; production std::sort is unstable on ties —
//      divergence is a documented deviation, not a bug).
//   T3 weights_norm: clamp path (sum<eps -> weights=wsel/eps; sum>eps ->
//      normalized); eps path (denominator sum+eps).
//   T4 sigmoid: known values, bounds, monotonicity.
//   T5 chain_ref end-to-end on a small seeded instance: weights sum to 1,
//      ids distinct, weights descending, gate in (0,1); plus a production-
//      shape smoke (N=256,K=2048,topk=8) verifying the same properties.
#include "router_ref.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static int g_fail = 0;

static void expect(bool cond, const char* what) {
    printf("  %s %s\n", cond ? "ok  " : "FAIL", what);
    if (!cond) g_fail++;
}

static bool close(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

int main() {
    using namespace router_ref;
    printf("== test_router_ref (host-only router semantics fixtures) ==\n");

    // T1 softmax
    printf("T1 softmax_ref:\n");
    {
        float lg[3] = {1.f, 2.f, 3.f};
        float pr[3];
        double sum = softmax_ref(lg, pr, 3);
        // reference sums f32-rounded exp(x - max) in double (ggml semantics)
        double e1 = (double)(float)std::exp(1.0 - 3.0), e2 = (double)(float)std::exp(2.0 - 3.0), e3 = 1.0;
        double s = e1 + e2 + e3;
        expect(close(pr[0], e1 / s, 1e-6) && close(pr[1], e2 / s, 1e-6) && close(pr[2], e3 / s, 1e-6),
               "known [1,2,3] probs match exp/sum");
        expect(close(sum, s, 1e-9), "returned sum matches (f32 exp(x-max) accumulation)");
        double t = 0; for (int i = 0; i < 3; ++i) t += pr[i];
        expect(close(t, 1.0, 1e-5), "probs sum to 1");
        float lg2[3] = {101.f, 102.f, 103.f};
        float pr2[3];
        softmax_ref(lg2, pr2, 3);
        expect(close(pr2[0], pr[0], 1e-6) && close(pr2[1], pr[1], 1e-6) && close(pr2[2], pr[2], 1e-6),
               "shift-invariance (+100)");
    }

    // T2 topk
    printf("T2 topk_ref:\n");
    {
        float p[10] = {0.5f, 0.25f, 0.125f, 0.0625f, 0.03125f,
                       0.015625f, 0.0078125f, 0.00390625f, 0.001953125f, 0.0009765625f};
        int32_t ids[4]; float wsel[4];
        topk_ref(p, 10, 4, ids, wsel);
        expect(ids[0] == 0 && ids[1] == 1 && ids[2] == 2 && ids[3] == 3, "descending order pick");
        expect(close(wsel[0], 0.5, 1e-7) && close(wsel[3], 0.0625, 1e-7), "wsel matches probs");
        // exact ties -> index ascending
        float q[6] = {0.2f, 0.2f, 0.2f, 0.2f, 0.1f, 0.2f};
        int32_t qids[4]; float qw[4];
        topk_ref(q, 6, 4, qids, qw);
        expect(qids[0] == 0 && qids[1] == 1 && qids[2] == 2 && qids[3] == 3,
               "exact ties -> index ascending (documented deviation from unstable std::sort)");
        // unsorted input: top-3 of {0.1,0.4,0.2,0.5,0.3} = idx 3,1,4 (0.3>0.2)
        float u[5] = {0.1f, 0.4f, 0.2f, 0.5f, 0.3f};
        int32_t uids[3]; float uw[3];
        topk_ref(u, 5, 3, uids, uw);
        expect(uids[0] == 3 && uids[1] == 1 && uids[2] == 4, "unsorted input picks true top-3");
    }

    // T3 weights_norm
    printf("T3 weights_norm_ref:\n");
    {
        float wsel[4] = {0.1f, 0.2f, 0.3f, 0.4f};  // sum 1.0 > eps -> normalized
        float w[4];
        weights_norm_ref(wsel, 4, w, 0.0);
        expect(close(w[0], 0.1, 1e-6) && close(w[3], 0.4, 1e-6), "clamp path: sum>eps -> identity");
        double t = 0; for (int i = 0; i < 4; ++i) t += w[i];
        expect(close(t, 1.0, 1e-6), "clamp path: weights sum to 1");
        float tiny[3] = {1e-6f, 1e-6f, 1e-6f};  // sum 3e-6 < 6.1e-5 -> clamp floor
        float tw[3];
        weights_norm_ref(tiny, 3, tw, 0.0);
        expect(close(tw[0], 1e-6f / ROUTER_WSUM_EPS, 1e-9), "clamp path: sum<eps -> floor applied");
        expect(close(tw[0] + tw[1] + tw[2], 3e-6 / ROUTER_WSUM_EPS, 1e-8), "floored sum == 3e-6/eps");
        float ew[3];
        weights_norm_ref(tiny, 3, ew, 1e-3);  // eps path: denom = sum+eps (f32 division)
        expect(close(ew[0], 1e-6 / (3e-6 + 1e-3), 1e-9), "eps path: denom = sum+eps");
    }

    // T4 sigmoid
    printf("T4 sigmoid_ref:\n");
    {
        expect(close(sigmoid_ref(0.f), 0.5, 1e-7), "sigmoid(0)=0.5");
        expect(sigmoid_ref(20.f) > 1.f - 1e-9 && sigmoid_ref(20.f) <= 1.f, "sigmoid(large)->1");
        expect(sigmoid_ref(-20.f) >= 0.f && sigmoid_ref(-20.f) < 1e-8, "sigmoid(-large)->0");
        bool mono = true;
        float prev = -1.f;
        for (float v = -10.f; v <= 10.f; v += 0.1f) {
            float s = sigmoid_ref(v);
            if (s < prev) mono = false;
            prev = s;
        }
        expect(mono, "monotonic on [-10,10]");
    }

    // T5 chain_ref end-to-end (small seeded + production-shape smoke)
    printf("T5 chain_ref end-to-end:\n");
    {
        auto run_case = [&](int n, int k, int topk, unsigned seed, const char* tag) {
            std::mt19937 rng(seed);
            std::normal_distribution<float> nd(0.f, 1.f);
            std::vector<float> W((size_t)n * k), x(k), wsh(k);
            for (auto& v : W) v = nd(rng);
            for (auto& v : x) v = nd(rng);
            for (auto& v : wsh) v = nd(rng);
            std::vector<int32_t> ids(topk);
            std::vector<float> probs(n), weights(topk);
            float gate;
            chain_ref(W.data(), x.data(), wsh.data(), n, k, topk,
                      ids.data(), probs.data(), weights.data(), &gate);
            // properties
            bool distinct = true;
            for (int i = 0; i < topk; ++i)
                for (int j = i + 1; j < topk; ++j)
                    if (ids[i] == ids[j]) distinct = false;
            expect(distinct, (std::string(tag) + ": ids distinct").c_str());
            bool desc = true;
            for (int i = 0; i + 1 < topk; ++i) if (weights[i] < weights[i + 1]) desc = false;
            expect(desc, (std::string(tag) + ": weights descending").c_str());
            double t = 0; for (int i = 0; i < topk; ++i) t += weights[i];
            expect(close(t, 1.0, 1e-4), (std::string(tag) + ": weights sum to 1").c_str());
            expect(gate > 0.f && gate < 1.f, (std::string(tag) + ": gate in (0,1)").c_str());
            bool inrange = true;
            for (int i = 0; i < topk; ++i) if (weights[i] <= 0.f || weights[i] > 1.f) inrange = false;
            expect(inrange, (std::string(tag) + ": weights in (0,1]").c_str());
        };
        run_case(16, 32, 4, 12345u, "small[16x32]");
        run_case(ROUTER_N, ROUTER_K, ROUTER_TOPK, 0x50260808u, "prod[256x2048]");
    }

    printf("== %s (%d failure%s) ==\n", g_fail ? "FAIL" : "ALL PASS", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
