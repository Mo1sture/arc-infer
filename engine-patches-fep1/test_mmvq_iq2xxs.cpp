// test_mmvq_iq2xxs.cpp — op-level correctness for the production MMVQ IQ2
// expert path (arc-infer F-EP1; engine-patches-fep1 series).
//
// Validates the production decode expert path (ggml-sycl MUL_MAT_ID -> fused
// MMVQ MoE kernel -> vec_dot_iq2_xxs_q8_1, the F-EP1 patch target) on the
// production UD-IQ2_XXS shapes, on BOTH backends:
//   gate/up : as IQ2_XXS [2048, 512, 256]  (K=2048, N=512, 256 experts, top-8)
//   down    : as IQ2_XS  [ 512,2048, 256]  (the IQ2_XS dot is the in-tree
//             uint64-entry precedent — UNPATCHED adjacency/regression control)
// Activation layout = production decode: b [K, 1, 1] f32 (shared, ne11=1),
// ids [8, 1] i32 distinct in [0, 256) — every MMVQ eligibility condition
// (ggml_sycl.cpp:5634-5651: ne12==1, f32 src1/dst, contiguous src1, ids i32
// [n_ids,1], ne11==1; type gate mmvq.cpp:2758-2760) so the SYCL backend takes
// the fused MMVQ path (dispatch :5793-5797 -> mmvq_fused :5661-5717 ->
// launch_mul_mat_vec_q_moe IQ2_XXS/XXS insts :2869-2875).
//
// Modes:
//   default        : per instance run sched [SYCL, CPU] (op -> SYCL) AND
//                    sched [CPU] (op -> CPU); compare in-process.
//                    NOT a bitwise gate across backends: the two backends
//                    quantize activations differently (SYCL MMVQ: q8_1
//                    symmetric; CPU: q8_K asymmetric — ggml_vec_dot_iq2_xxs_q8_K)
//                    => tolerance class (NMSE, test-backend-ops MUL_MAT_ID
//                    precedent 5e-4) + reported max_abs/max_rel.
//   --cpu-only     : sched [CPU] only (reference dump mode)
//   --sycl-only    : sched [SYCL, CPU] only (treatment dump mode)
//   --dump PREFIX  : write raw output floats (f32 LE) per (shape, inst) to
//                    PREFIX_<shape>_<inst>.bin — the PRE/POST-PATCH
//                    bitwise-equality gate compares these across builds
//                    (the v3 restructure is value-preserving by construction:
//                    one uint64 grid-entry load + register byte extracts ==
//                    eight byte loads on little-endian; lab gate 2048/2048
//                    bit-identical, results/kernel-expert-path §2.2).
//   --no-check     : skip the in-process comparison (dump-only runs)
//
// Also reports per-instance device-compute wall time (graph_compute only,
// excluding H2D) medians — a corroborating device-level A/B signal for the
// patch (NOT verdict-grade; the E2E tg128 A-B-A is the product measurement).
//
// Weights: synthetic packed bytes, deterministic (std::mt19937, seed 1234 +
// inst — engine-op data-generation convention): every qs byte random (all
// byte patterns are format-valid IQ2 packings: grid indices 0-255, sign bits,
// scale nibbles), d = exact fp16 power-of-two scales 2^-9..2^-4 (bits
// (e+15)<<10) so both backends convert d identically. x ~ N(0,1). ids = 8
// distinct random experts per instance (40 rotating instances = 40 trunk
// layers, engine-op convention).
//
// Build + run (host, against build-sycl): see engine-patches-fep1/README.md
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

static constexpr int    RINST     = 40;           // rotating instances
static constexpr int    NIDS      = 8;            // top-8 routing
static constexpr double TOL_NMSE  = 5e-4;         // test-backend-ops MUL_MAT_ID class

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

struct run_out {
    std::vector<float> y;
    double compute_ms = 0.0;
};

static bool run_instance(ggml_backend_sched_t sched, const shape_spec & s,
                         const std::vector<uint8_t> & w, const std::vector<float> & x,
                         const std::vector<int32_t> & ids, run_out & ro) {
    struct ggml_init_params ip = {};
    ip.mem_size   = 8 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;   // scheduler-allocated leaves (test_router_fused pattern)
    struct ggml_context * ctx = ggml_init(ip);
    if (!ctx) return false;

    struct ggml_tensor * as  = ggml_new_tensor_3d(ctx, s.wtype, s.k, s.n, s.nexp);
    struct ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.k, 1, 1);
    struct ggml_tensor * idf = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, NIDS, 1);
    ggml_set_name(as, "as"); ggml_set_name(b, "b"); ggml_set_name(idf, "ids");
    struct ggml_tensor * out = ggml_mul_mat_id(ctx, as, b, idf);   // [n, NIDS, 1, 1] f32
    if (!out) { ggml_free(ctx); return false; }

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    const bool ok = ggml_backend_sched_alloc_graph(sched, gf);
    if (!ok || !as->data || !b->data || !idf->data || !out->data) {
        if (!ok) fprintf(stderr, "FAIL: alloc_graph %s\n", s.name);
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(as,  w.data(),  0, w.size());
    ggml_backend_tensor_set(b,   x.data(),  0, (size_t) s.k * sizeof(float));
    ggml_backend_tensor_set(idf, ids.data(), 0, (size_t) NIDS * sizeof(int32_t));

    const auto t0 = std::chrono::steady_clock::now();
    ggml_backend_sched_graph_compute(sched, gf);
    ggml_backend_sched_synchronize(sched);
    const auto t1 = std::chrono::steady_clock::now();
    ro.compute_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const int64_t nout = out->ne[0] * out->ne[1];   // n * NIDS
    ro.y.assign((size_t) nout, 0.f);
    ggml_backend_tensor_get(out, ro.y.data(), 0, (size_t) nout * sizeof(float));

    ggml_backend_sched_reset(sched);
    ggml_free(ctx);
    return true;
}

static void dump_bin(const char * prefix, const char * tag, const char * shape, int inst, const std::vector<float> & y) {
    char path[512];
    snprintf(path, sizeof(path), "%s_%s_%s_%02d.bin", prefix, tag, shape, inst);
    FILE * f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "FAIL: cannot open %s\n", path); return; }
    fwrite(y.data(), sizeof(float), y.size(), f);
    fclose(f);
}

int main(int argc, char ** argv) {
    bool cpu_only = false, sycl_only = false, no_check = false;
    const char * dump_prefix = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--cpu-only"))       cpu_only = true;
        else if (!std::strcmp(argv[i], "--sycl-only")) sycl_only = true;
        else if (!std::strcmp(argv[i], "--no-check"))  no_check = true;
        else if (!std::strcmp(argv[i], "--dump") && i + 1 < argc) dump_prefix = argv[++i];
        else { fprintf(stderr, "FAIL: unknown arg %s\n", argv[i]); return 2; }
    }

    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!cpu) { fprintf(stderr, "FAIL: CPU backend init\n"); return 2; }

    ggml_backend_t tgt = cpu;
    if (!cpu_only) {
        tgt = ggml_backend_init_by_name("SYCL", nullptr);
        if (!tgt) tgt = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        if (!tgt) { fprintf(stderr, "FAIL: SYCL/GPU backend init\n"); return 2; }
    }

    ggml_backend_t be_list[2] = { tgt, cpu };
    // TWO schedulers with INDEPENDENT backends: the [SYCL, CPU] one places
    // the op on SYCL (first supporting backend); a CPU-only scheduler gives
    // the genuine CPU-backend reference run. (First harness revision reused
    // the SYCL scheduler for both runs — the cross-check compared SYCL vs
    // SYCL, a vacuous 0.0 gate. Backend objects are never shared across the
    // two scheds.)
    ggml_backend_sched_t sched_multi = nullptr, sched_cpu = nullptr;
    if (!cpu_only) {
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

    int fail = 0;
    std::vector<double> med_ms_sycl, med_ms_cpu;

    for (const shape_spec & s : SHAPES) {
        std::vector<double> nmsei, maxabsi, maxrel, ms_sycl_i, ms_cpu_i;
        double shape_nmse = 0, shape_maxabs = 0, shape_maxrel = 0;
        int shape_fails = 0;

        for (int inst = 0; inst < RINST; ++inst) {
            std::mt19937 rng(1234u + (uint32_t) inst * 7919u);
            std::normal_distribution<float> ndx(0.f, 1.f);

            std::vector<uint8_t> w;
            gen_weights(w, s, rng);
            std::vector<float> x((size_t) s.k);
            for (auto & v : x) v = ndx(rng);
            std::vector<int32_t> ids((size_t) NIDS);
            {   // 8 distinct experts in [0, 256)
                std::vector<int> pool(256);
                for (int i = 0; i < 256; ++i) pool[i] = i;
                for (int i = 0; i < NIDS; ++i) {
                    std::uniform_int_distribution<int> d(i, 255);
                    std::swap(pool[i], pool[d(rng)]);
                    ids[i] = pool[i];
                }
            }

            run_out y_sycl, y_cpu;
            bool ok_sycl = false, ok_cpu = false;
            const bool need_sycl = !cpu_only, need_cpu = !sycl_only;
            if (need_cpu)  ok_cpu  = run_instance(sched_cpu, s, w, x, ids, y_cpu);
            if (need_sycl) ok_sycl = run_instance(sched_multi, s, w, x, ids, y_sycl);
            if ((need_sycl && !ok_sycl) || (need_cpu && !ok_cpu)) {
                fprintf(stderr, "FAIL: run %s inst=%d (sycl=%d cpu=%d)\n", s.name, inst, (int) ok_sycl, (int) ok_cpu);
                fail = 1;
                continue;
            }

            if (dump_prefix) {
                if (ok_sycl) dump_bin(dump_prefix, "sycl", s.name, inst, y_sycl.y);
                if (ok_cpu)  dump_bin(dump_prefix, "cpu",  s.name, inst, y_cpu.y);
            }
            if (ok_sycl) ms_sycl_i.push_back(y_sycl.compute_ms);
            if (ok_cpu)  ms_cpu_i.push_back(y_cpu.compute_ms);

            // sanity: finite + nonzero
            bool finite = true;
            double rms = 0;
            for (float v : y_sycl.y.empty() ? y_cpu.y : y_sycl.y) {
                if (!std::isfinite(v)) { finite = false; break; }
                rms += (double) v * v;
            }
            rms = std::sqrt(rms / (double)(y_sycl.y.empty() ? y_cpu.y.size() : y_sycl.y.size()));
            if (!finite || rms <= 0) {
                printf("FAIL(sanity) %s inst=%d finite=%d rms=%.3e\n", s.name, inst, (int) finite, rms);
                fail = 1; shape_fails++;
                continue;
            }

            if (!no_check && ok_sycl && ok_cpu) {
                double se = 0, sr = 0, ma = 0, mr = 0;
                const size_t n = std::min(y_sycl.y.size(), y_cpu.y.size());
                for (size_t i = 0; i < n; ++i) {
                    const double d = (double) y_sycl.y[i] - (double) y_cpu.y[i];
                    se += d * d;
                    sr += (double) y_cpu.y[i] * y_cpu.y[i];
                    ma = std::max(ma, std::fabs(d));
                    mr = std::max(mr, std::fabs(d) / (std::fabs((double) y_cpu.y[i]) + 1e-6));
                }
                const double nmse = sr > 0 ? se / sr : se;
                nmsei.push_back(nmse); maxabsi.push_back(ma); maxrel.push_back(mr);
                shape_nmse   = std::max(shape_nmse, nmse);
                shape_maxabs = std::max(shape_maxabs, ma);
                shape_maxrel = std::max(shape_maxrel, mr);
                if (nmse > TOL_NMSE) {
                    printf("FAIL(nmse) %s inst=%d nmse=%.3e (tol %.1e) max_abs=%.3e\n",
                           s.name, inst, nmse, TOL_NMSE, ma);
                    fail = 1; shape_fails++;
                }
            }
        }

        auto med = [](std::vector<double> v) {
            if (v.empty()) return 0.0;
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        const double ms_s = med(ms_sycl_i), ms_c = med(ms_cpu_i);
        if (ms_s > 0) med_ms_sycl.push_back(ms_s);
        if (ms_c > 0) med_ms_cpu.push_back(ms_c);

        printf("%-16s inst=%d  compute_ms median: sycl=%.3f cpu=%.3f", s.name, RINST, ms_s, ms_c);
        if (!no_check) {
            printf("  | vs-CPU: max_nmse=%.3e max_abs=%.3e max_rel=%.3e (tol_nmse %.0e) fails=%d",
                   shape_nmse, shape_maxabs, shape_maxrel, TOL_NMSE, shape_fails);
        }
        printf("\n");
        if (shape_fails > 0) fail = 1;
    }

    printf("== test_mmvq_iq2xxs %s ==\n",
           cpu_only ? "CPU-only" : (sycl_only ? "SYCL-only" : "SYCL+CPU cross-check"));
    printf("instances/shape=%d  shapes=%zu\n", RINST, sizeof(SHAPES) / sizeof(SHAPES[0]));
    printf("== VERDICT: %s ==\n", fail ? "FAIL" : "PASS");
    return fail;
}
