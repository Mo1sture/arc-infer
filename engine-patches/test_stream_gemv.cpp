// test_stream_gemv.cpp — op-level correctness for the small-K Q4_K stream GEMV
// (latency-roles lane, results/fused-ops/; engine-patches series).
//
// The hc_up [256, 8192] Q4_K class: the ESIMD row-pair kernel leaves all but one
// lane idle when a row is a single QK_K super-block (num_blocks_per_row == 1 —
// the recorded DMMV inversion: 34 us/call vs the Q8_0 twin), while kernel-lab's
// per-row streaming kernel does the same shape in 11.14 us device time
// (results/2026-12-07-gemv-roofline.md, hc_up_q4k stream). The stream kernel
// (GGML_SYCL_STREAM_GEMV=1 default) ports that structure: one work-item per
// output row, the ggml reference dequant formula, original weight layout.
//
// This test gates the stream kernel on the production shape (K=256, N=8192)
// against an f64 golden (dequantize the Q4_K blocks + exact dot), rotating
// instances (seed 4321, W ~ N(0, 0.5), x ~ N(0, 1) — the kernel-lab data-gen
// class). The CPU-backend mul_mat is reported as a reference (it quantizes the
// activation to q8_1, so it carries its own ~0.3% activation error — not the
// gate). Gate: max_abs <= 1e-2 (the f32 accumulation order differs from the
// f64 golden; a dequant formula bug is O(1) and fails loudly).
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
#include "ggml-quants.h" // -I <tree>/ggml/src — quantize_row_q4_K_ref + block structs

static constexpr int64_t K     = 256;   // hc_up low-rank dim (one QK_K super-block per row)
static constexpr int64_t N     = 8192;  // hc_dim
static constexpr int     RINST = 8;     // rotating instances

static constexpr double TOL_ABS = 1e-2; // stream(SYCL) vs the f64 golden

// fp16 -> f32 (the test TU takes the C decl: ggml_half = uint16_t, anonymous
// d/dmin members — the conversion is golden-only, kept local to avoid ggml-impl.h)
static inline float h2f(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    const int      exp  = (int)((h >> 10) & 0x1F);
    const uint32_t mant = h & 0x3FF;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            int e = -1;
            uint32_t m = mant;
            while (!(m & 0x400)) { m <<= 1; e++; }
            f = sign | ((uint32_t)(127 - 15 - e) << 23) | ((m & 0x3FF) << 13);
        }
    } else if (exp == 0x1F) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((uint32_t)(exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

// f64 golden: dequantize the Q4_K blocks (the ggml reference formula) + exact dot
static void gemv_q4_k_golden(const block_q4_K * w, const float * x, double * y, int64_t k, int64_t n) {
    const int64_t nblk = k / QK_K;
    for (int64_t row = 0; row < n; ++row) {
        double acc = 0.0;
        for (int64_t b = 0; b < nblk; ++b) {
            const block_q4_K * B = w + row * nblk + b;
            const double d  = (double) h2f(B->d);
            const double mn = (double) h2f(B->dmin);
            const uint8_t * q = B->qs;
            const float * xb = x + b * QK_K;
            int is = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc0, m0, sc1, m1;
                if (is + 0 < 4) { sc0 = B->scales[is + 0] & 63; m0 = B->scales[is + 4] & 63; }
                else {
                    sc0 = (B->scales[is + 4] & 0xF) | ((B->scales[is - 4] >> 6) << 4);
                    m0  = (B->scales[is + 4] >> 4) | ((B->scales[is] >> 6) << 4);
                }
                if (is + 1 < 4) { sc1 = B->scales[is + 1] & 63; m1 = B->scales[is + 5] & 63; }
                else {
                    sc1 = (B->scales[is + 5] & 0xF) | ((B->scales[is - 3] >> 6) << 4);
                    m1  = (B->scales[is + 5] >> 4) | ((B->scales[is + 1] >> 6) << 4);
                }
                const double d1 = d * (double) sc0, f1 = mn * (double) m0;
                const double d2 = d * (double) sc1, f2 = mn * (double) m1;
                const float * xj = xb + 64 * j;
                for (int l = 0; l < 32; ++l) {
                    acc += (d1 * (double) (q[l] & 0xF) - f1) * (double) xj[l]
                         + (d2 * (double) (q[l] >> 4)    - f2) * (double) xj[32 + l];
                }
                q += 32;
                is += 2;
            }
        }
        y[row] = acc;
    }
}

// one arm: fresh ctx + tensors + graph + sched (the router-test pattern —
// reusing tensors/graph across two scheds leaves stale backend state and the
// scheduler aborts in backend_id_from_cur / tensor_set)
static void run_arm(ggml_backend_t * backends, int n_backends,
                    const std::vector<block_q4_K> & wq, const std::vector<float> & hx,
                    int64_t K, int64_t N, std::vector<float> & out, const char * tag) {
    struct ggml_init_params ip = {};
    ip.mem_size = 8 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc = true;
    struct ggml_context * ctx = ggml_init(ip);
    if (!ctx) { fprintf(stderr, "FAIL: ggml_init %s\n", tag); exit(2); }

    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
    struct ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, N);
    struct ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, n_backends, 4096, false, true);
    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        fprintf(stderr, "FAIL: alloc_graph %s\n", tag); exit(2);
    }
    if (!w->data || !x->data || !y->data) {
        fprintf(stderr, "FAIL: null data after alloc %s\n", tag); exit(2);
    }
    ggml_backend_tensor_set(w, wq.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(x, hx.data(), 0, ggml_nbytes(x));
    ggml_backend_sched_graph_compute(sched, gf);
    ggml_backend_sched_synchronize(sched);
    out.assign((size_t) N, 0.0f);
    ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
    ggml_backend_sched_free(sched);
    ggml_free(ctx);
}

int main() {
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!cpu) { fprintf(stderr, "FAIL: CPU backend init\n"); return 2; }
    ggml_backend_t sycl = ggml_backend_init_by_name("SYCL", nullptr);
    if (!sycl) sycl = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!sycl) { fprintf(stderr, "FAIL: SYCL/GPU backend init\n"); return 2; }

    std::mt19937 rng(4321);
    std::normal_distribution<float> ndw(0.f, 0.5f);
    std::normal_distribution<float> ndx(0.f, 1.f);

    int fail = 0;
    double max_abs = 0.0, max_abs_cpu = 0.0;

    for (int inst = 0; inst < RINST; ++inst) {
        // random f32 weights -> Q4_K per column (the reference quantizer)
        std::vector<float> hw((size_t) K * N);
        for (auto & v : hw) v = ndw(rng);
        std::vector<block_q4_K> wq((size_t) (K / QK_K) * N);
        std::vector<float> col((size_t) K);
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t k = 0; k < K; ++k) col[k] = hw[k * N + n]; // column-major read
            quantize_row_q4_K_ref(col.data(), wq.data() + n * (K / QK_K), K);
        }
        std::vector<float> hx((size_t) K);
        for (auto & v : hx) v = ndx(rng);

        // f64 golden (exact dot of the quantized blocks)
        std::vector<double> gold((size_t) N);
        gemv_q4_k_golden(wq.data(), hx.data(), gold.data(), K, N);

        // SYCL arm (stream kernel: Q4_K + ncols <= 512 + no reorder); the
        // scheduler asserts the last backend is CPU — pass {sycl, cpu} and
        // op_offload keeps the GEMV on SYCL (the router-test pattern).
        std::vector<float> ys, yc;
        ggml_backend_t backends_s[2] = { sycl, cpu };
        run_arm(backends_s, 2, wq, hx, K, N, ys, "sycl");
        // CPU arm (reference — q8_1 activation quantization, reported not gated)
        ggml_backend_t backends_c[1] = { cpu };
        run_arm(backends_c, 1, wq, hx, K, N, yc, "cpu");

        double inst_max = 0.0, inst_max_cpu = 0.0;
        for (int64_t n = 0; n < N; ++n) {
            double e  = std::fabs(ys[n] - gold[n]);
            double ec = std::fabs(yc[n] - gold[n]);
            if (e > inst_max) inst_max = e;
            if (ec > inst_max_cpu) inst_max_cpu = ec;
        }
        if (inst_max > max_abs) max_abs = inst_max;
        if (inst_max_cpu > max_abs_cpu) max_abs_cpu = inst_max_cpu;
        bool ok = inst_max <= TOL_ABS;
        if (!ok) fail++;
        printf("inst %d: stream vs f64 golden max_abs=%.3e %s (cpu-mulmat vs golden max_abs=%.3e, ref)\n",
               inst, inst_max, ok ? "PASS" : "FAIL", inst_max_cpu);
    }

    printf("\n%s: RINST=%d shape [%lld x %lld] Q4_K, stream vs f64 golden max_abs=%.3e (tol %.0e), "
           "cpu-mulmat ref max_abs=%.3e\n",
           fail == 0 ? "PASS" : "FAIL", RINST, (long long) K, (long long) N, max_abs, TOL_ABS, max_abs_cpu);
    return fail == 0 ? 0 : 1;
}
