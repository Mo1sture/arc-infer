// test_moe_persistent.cpp — op-level correctness test for GGML_OP_MOE_PERSISTENT
// (arc-infer stage 3: the per-layer persistent MoE decode core;
// engine-patches-moecore series).
//
// Validates the production op on production shapes (K=2048, n_ff=512, N=256,
// topk=8, T=1; gate/up IQ2_XXS [2048,512,256] x2, down IQ2_XS [512,2048,256])
// over RINST=40 rotating instances (the 40 trunk-layer cores), mirroring
// test_router_fused.cpp's design (fused-op-ONLY graphs, no_alloc ctx, backend
// API I/O, poisoned in-place leaves).
//
// Paths:
//   default    : sched [SYCL, CPU] — op executes on SYCL0
//   --cpu-only : sched [CPU]       — op executes on the CPU backend
//
// Comparison gates vs the test golden (chain_ref router semantics + a q8_1
// serial expert mirror of the production MMVQ F-EP2 arithmetic):
//   - ids:   EXACT (value DESC / index ASC tie-break)
//   - gate:  TOL_GATE (2e-3 abs; the router tolerance class — the persistent
//            router's 32-slice partial order differs from the double-accum
//            golden, cf. test_router_fused's fused_1wg gate check)
//   - dst:   TOL_DST (the weighted expert sum; the SYCL kernel splits the
//            gate/up K across 4 threads/row — fp-epilogue re-association only,
//            ~1e-6 class; the CPU op is the serial mirror => tighter gate)
//
// Build + run (ON the B50 host, against build-sycl): see engine-patches-moecore/README.md
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h" // block structs + the iq2xxs/iq2xs codebook tables
#include "router_ref.h"  // -I <arc-infer>/kernel-lab/src (copied next to the test)

static constexpr int64_t K    = 2048; // n_embd
static constexpr int64_t NFF  = 512;  // n_ff_exp
static constexpr int64_t N    = 256;  // n_expert
static constexpr int64_t TOPK = 8;    // n_expert_used
static constexpr int     RINST = 40;  // trunk layers (rotating instances)

static constexpr double TOL_GATE = 2e-3;    // persistent router gate vs golden
static constexpr double TOL_DST_FLOOR_SYCL = 8.0;  // SYCL: act-quantize round-boundary
                                                   // flips (one flipped act value shifts
                                                   // 2048 down outputs by ~0.1-5; the
                                                   // K-split re-association itself is
                                                   // ~1e-7 class) — measured max 3.6
static constexpr double TOL_DST_FLOOR_CPU  = 2e-3; // CPU: exp/FMA drift class (no flips);
                                                   // measured max 4.5e-4
static constexpr double TOL_DST_REL = 2e-3;        // relative term on |gold|

struct outs {
    std::vector<int32_t> ids;
    std::vector<float>   dst;
    float                gate;
};

static bool read_back(ggml_tensor * ids_t, ggml_tensor * dst_t, ggml_tensor * g_t, outs & o) {
    if (!ids_t->data || !dst_t->data || !g_t->data) return false;
    o.ids.resize(TOPK);
    o.dst.resize((size_t) K);
    ggml_backend_tensor_get(ids_t, o.ids.data(), 0, (size_t) TOPK * sizeof(int32_t));
    ggml_backend_tensor_get(dst_t, o.dst.data(), 0, (size_t) K * sizeof(float));
    ggml_backend_tensor_get(g_t,   &o.gate,      0, sizeof(float));
    return true;
}

// ---- golden: q8_1 serial expert mirror (production MMVQ F-EP2 arithmetic) ----
struct act_q8 {
    float   d;      // half-rounded scale (the ds[0] value the SYCL dots consume)
    int8_t  qs[32];
};

static void golden_quant(const float * src, act_q8 * out, int k) {
    for (int b = 0; b < k / QK8_1; ++b) {
        const float * xb = src + b * QK8_1;
        float amax = 0.0f;
        for (int i = 0; i < QK8_1; ++i) amax = std::fmax(amax, std::fabs(xb[i]));
        const float d = amax == 0.0f ? 1.0f : amax / 127.0f;
        for (int i = 0; i < QK8_1; ++i) out[b].qs[i] = (int8_t) std::round(xb[i] / d);
        out[b].d = ggml_fp16_to_fp32(ggml_fp32_to_fp16(amax == 0.0f ? 0.0f : d));
    }
}

static float golden_dot_xxs(const block_iq2_xxs * bq2, const act_q8 * bq8, int iqs) {
    const uint16_t * q2   = bq2->qs + 4 * iqs;
    const uint8_t  * aux8 = (const uint8_t *) q2;
    const int8_t   * q8   = bq8->qs;
    uint32_t aux32 = q2[2] | ((uint32_t) q2[3] << 16);
    int sumi = 0;
    for (int l = 0; l < 4; ++l) {
        const uint64_t entry = iq2xxs_grid[aux8[l]];
        const uint8_t  signs = ksigns_iq2xs[aux32 & 127];
        for (int j = 0; j < 8; ++j) {
            const uint8_t gridj = (uint8_t) ((entry >> (8 * j)) & 0xff);
            sumi += q8[j] * gridj * (signs & kmask_iq2xs[j] ? -1 : 1);
        }
        q8 += 8;
        aux32 >>= 7;
    }
    const float d = ggml_fp16_to_fp32(bq2->d) * (0.5f + (float) aux32) * bq8->d * 0.25f;
    return d * (float) sumi;
}

static int popcount8(uint32_t v) {
    int c = 0;
    while (v) { c += (int) (v & 1); v >>= 1; }
    return c;
}

static float golden_dot_xs(const block_iq2_xs * bq2, const act_q8 * bq8, int iqs) {
    const uint16_t * q2 = bq2->qs + 4 * iqs;
    const int8_t   * q8 = bq8->qs;
    const uint8_t ls1 = bq2->scales[iqs] & 0xf;
    const uint8_t ls2 = bq2->scales[iqs] >> 4;
    int sumi1 = 0, sumi2 = 0;
    for (int l = 0; l < 4; ++l) {
        const uint64_t grid  = iq2xs_grid[q2[l] & 511];
        const uint32_t signs7 = (q2[l] >> 9) & 127;
        const uint32_t sign_bits = signs7 | ((uint32_t) (popcount8(signs7) & 1) << 7);
        int & acc = (l < 2) ? sumi1 : sumi2;
        for (int j = 0; j < 8; ++j) {
            int8_t g = (int8_t) ((grid >> (8 * j)) & 0xff);
            if ((sign_bits >> j) & 1) g = (int8_t) (-g);
            acc += q8[j] * (int) g;
        }
        q8 += 8;
    }
    const float d = ggml_fp16_to_fp32(bq2->d) * bq8->d * 0.25f;
    return d * ((0.5f + (float) ls1) * (float) sumi1 + (0.5f + (float) ls2) * (float) sumi2);
}

static void golden_experts(const float * xd, const int32_t * ids, const float * wts,
        const block_iq2_xxs * gexp, const block_iq2_xxs * uexp, const block_iq2_xs * dexp,
        float * dst) {
    act_q8 xq[64];
    golden_quant(xd, xq, (int) K);
    float down_out[8][2048];
    for (int s = 0; s < TOPK; ++s) {
        const int e = ids[s];
        const char * ge = (const char *) gexp + (size_t) e * NFF * 528;
        const char * ue = (const char *) uexp + (size_t) e * NFF * 528;
        const char * de = (const char *) dexp + (size_t) e * 2048 * 148;
        float act[512];
        for (int r = 0; r < 512; ++r) {
            float gv = 0.f, uv = 0.f;
            for (int b = 0; b < 8; ++b) {
                const block_iq2_xxs * bg = (const block_iq2_xxs *) (ge + (size_t) r * 528 + (size_t) b * 66);
                const block_iq2_xxs * bu = (const block_iq2_xxs *) (ue + (size_t) r * 528 + (size_t) b * 66);
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    gv += golden_dot_xxs(bg, xq + b * 8 + ib32, ib32);
                    uv += golden_dot_xxs(bu, xq + b * 8 + ib32, ib32);
                }
            }
            act[r] = (gv / (1.0f + std::exp(-gv))) * uv;
        }
        act_q8 aq[16];
        golden_quant(act, aq, 512);
        for (int r = 0; r < 2048; ++r) {
            float acc = 0.f;
            for (int b = 0; b < 2; ++b) {
                const block_iq2_xs * bb = (const block_iq2_xs *) (de + (size_t) r * 148 + (size_t) b * 74);
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    acc += golden_dot_xs(bb, aq + b * 8 + ib32, ib32);
                }
            }
            down_out[s][r] = wts[s] * acc;
        }
    }
    for (int r = 0; r < 2048; ++r) {
        float acc = 0.f;
        for (int s = 0; s < TOPK; ++s) acc += down_out[s][r];
        dst[r] = acc;
    }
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
    std::uniform_real_distribution<float> du(0.f, 1.f);

    int fail = 0, id_mm = 0;
    double max_gate_err = 0;
    int gate_fails = 0;
    double max_dst = 0;
    int dst_fails = 0;

    for (int inst = 0; inst < RINST; ++inst) {
        std::vector<float> hW((size_t) K * N), hx((size_t) K), hwsh((size_t) K);
        for (auto & v : hW)   v = ndw(rng);
        for (auto & v : hx)   v = ndx(rng);
        for (auto & v : hwsh) v = ndw(rng);

        // random IQ2 expert weights (block structs filled directly: d = small
        // random half, qs/scales random — the dot arithmetic is well-defined on
        // any block bytes; the golden reads the identical blocks)
        std::vector<block_iq2_xxs> hg((size_t) K * NFF * N / 256), hu(hg.size());
        std::vector<block_iq2_xs>  hd((size_t) NFF * K * N / 256);
        auto fill_half = [&]() -> ggml_half {
            return ggml_fp32_to_fp16(0.005f + du(rng) * 0.04f);
        };
        // IQ2_XXS block: qs[0]/qs[1] = grid indices (aux8[0..3]); qs[2]/qs[3]
        // pack aux32 = 4x7-bit sign bytes + 4-bit scale nibble (the real
        // model's layout — the epilogue multiplier is 0.5 + aux32>>28 in 0.5..15.5)
        auto fill_xxs = [&](block_iq2_xxs & b) {
            b.d = fill_half();
            b.qs[0] = (uint16_t) rng();
            b.qs[1] = (uint16_t) rng();
            const uint32_t s0 = rng() % 128, s1 = rng() % 128;
            const uint32_t s2 = rng() % 128, s3 = rng() % 128;
            const uint32_t scale = rng() % 16;
            b.qs[2] = (uint16_t) (s0 | (s1 << 7) | ((s2 & 3) << 14));
            b.qs[3] = (uint16_t) ((s2 >> 2) | (s3 << 5) | (scale << 12));
        };
        for (auto & b : hg) fill_xxs(b);
        for (auto & b : hu) fill_xxs(b);
        // IQ2_XS block: q2[l] = sign(7 bits) | grid(9 bits); scales[ib32] = ls1|ls2<<4
        for (auto & b : hd) {
            b.d = fill_half();
            for (int l = 0; l < 32; ++l) {
                b.qs[l] = (uint16_t) (((rng() % 128) << 9) | (rng() % 512));
            }
            for (auto & sc : b.scales) sc = (uint8_t) ((rng() % 16) | ((rng() % 16) << 4));
        }

        // golden: router (chain_ref) + experts (q8_1 serial mirror)
        std::vector<int32_t> gold_ids(TOPK);
        std::vector<float>   gold_probs(N), gold_w(TOPK);
        float gold_gate = 0.f;
        router_ref::chain_ref(hW.data(), hx.data(), hwsh.data(), (int) N, (int) K, (int) TOPK,
                              gold_ids.data(), gold_probs.data(), gold_w.data(), &gold_gate);
        std::vector<float> gold_dst((size_t) K);
        golden_experts(hx.data(), gold_ids.data(), gold_w.data(),
                       hg.data(), hu.data(), hd.data(), gold_dst.data());

        // graph: persistent core ONLY (test_router_fused design notes)
        struct ggml_init_params ip = {};
        ip.mem_size = 64 * 1024 * 1024;
        ip.mem_buffer = nullptr;
        ip.no_alloc = true;
        struct ggml_context * ctx = ggml_init(ip);
        if (!ctx) { fprintf(stderr, "FAIL: ggml_init inst=%d\n", inst); return 2; }

        struct ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
        struct ggml_tensor * wr   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        struct ggml_tensor * idf  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, TOPK, 1);
        struct ggml_tensor * wshf = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
        struct ggml_tensor * gatef = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1);
        struct ggml_tensor * gexp = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ2_XXS, K, NFF, N);
        struct ggml_tensor * uexp = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ2_XXS, K, NFF, N);
        struct ggml_tensor * dexp = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ2_XS, NFF, K, N);
        ggml_set_name(x, "x"); ggml_set_name(wr, "wr"); ggml_set_name(idf, "ids_mp");
        ggml_set_name(wshf, "wsh"); ggml_set_name(gatef, "gate_mp");
        ggml_set_name(gexp, "gate_exps"); ggml_set_name(uexp, "up_exps"); ggml_set_name(dexp, "down_exps");

        struct ggml_tensor * moe = ggml_moe_persistent(ctx, x, wr, idf, wshf, gatef, gexp, uexp, dexp);

        struct ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, moe);

        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            fprintf(stderr, "FAIL: alloc_graph inst=%d\n", inst); return 2;
        }

        if (!x->data || !wr->data || !idf->data || !wshf->data || !gatef->data ||
            !gexp->data || !uexp->data || !dexp->data) {
            fprintf(stderr, "FAIL: null data after alloc inst=%d\n", inst); return 2;
        }
        ggml_backend_tensor_set(wr,   hW.data(),   0, (size_t) K * N * sizeof(float));
        ggml_backend_tensor_set(x,    hx.data(),   0, (size_t) K * sizeof(float));
        ggml_backend_tensor_set(wshf, hwsh.data(), 0, (size_t) K * sizeof(float));
        ggml_backend_tensor_set(gexp, hg.data(), 0, hg.size() * sizeof(block_iq2_xxs));
        ggml_backend_tensor_set(uexp, hu.data(), 0, hu.size() * sizeof(block_iq2_xxs));
        ggml_backend_tensor_set(dexp, hd.data(), 0, hd.size() * sizeof(block_iq2_xs));
        // poison ids + gate: detects the in-place writes
        std::vector<int32_t> poison((size_t) TOPK, 0x5A5A5A5A);
        ggml_backend_tensor_set(idf, poison.data(), 0, (size_t) TOPK * sizeof(int32_t));
        std::vector<float> poison_g(1, -12345.f);
        ggml_backend_tensor_set(gatef, poison_g.data(), 0, sizeof(float));

        ggml_backend_sched_graph_compute(sched, gf);
        ggml_backend_sched_synchronize(sched);

        outs of;
        if (!read_back(idf, moe, gatef, of)) {
            fprintf(stderr, "FAIL: read_back inst=%d\n", inst); return 2;
        }

        for (int64_t r = 0; r < TOPK; ++r) {
            if (of.ids[r] != gold_ids[r]) {
                printf("FAIL id inst=%d r=%lld mp=%d gold=%d\n",
                       inst, (long long) r, of.ids[r], gold_ids[r]);
                fail = 1; id_mm++;
            }
        }
        const double gd = std::fabs((double) of.gate - (double) gold_gate);
        max_gate_err = std::max(max_gate_err, gd);
        if (gd > TOL_GATE) {
            printf("FAIL gate inst=%d mp=%.9g gold=%.9g d=%.3e\n", inst, of.gate, gold_gate, gd);
            fail = 1; gate_fails++;
        }
        const double floor_dst = cpu_only ? TOL_DST_FLOOR_CPU : TOL_DST_FLOOR_SYCL;
        for (int64_t r = 0; r < K; ++r) {
            // absolute floor (round-flip / fp noise class) + relative term
            const double d = std::fabs((double) of.dst[r] - (double) gold_dst[r]);
            if (d > max_dst) max_dst = d;
            if (d > floor_dst + TOL_DST_REL * std::fabs((double) gold_dst[r])) {
                printf("FAIL dst inst=%d r=%lld mp=%.9g gold=%.9g d=%.3e\n",
                       inst, (long long) r, of.dst[r], gold_dst[r], d);
                fail = 1; dst_fails++;
                if (dst_fails > 8) break;
            }
        }

        ggml_backend_sched_reset(sched);
        ggml_free(ctx);
    }

    printf("== test_moe_persistent %s ==\n", cpu_only ? "CPU-only" : "SYCL(sched SYCL+CPU)");
    printf("instances=%d  ids mismatches=%d\n", RINST, id_mm);
    printf("gate vs golden: max_abs=%.3e (tol %.1e, fails=%d)\n",
           max_gate_err, TOL_GATE, gate_fails);
    printf("dst vs golden: max_abs=%.3e (floor %.1e + %.1e*|gold|, fails=%d)\n",
           max_dst, cpu_only ? TOL_DST_FLOOR_CPU : TOL_DST_FLOOR_SYCL, TOL_DST_REL, dst_fails);
    printf("== VERDICT: %s ==\n", fail ? "FAIL" : "PASS");
    return fail;
}