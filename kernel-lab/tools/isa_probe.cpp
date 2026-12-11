// isa_probe.cpp — F-EP2-A stage-0 ISA/IR probe (design §4.2 v1b evidence).
// Minimal standalone kernels mirroring the lab's dot shapes, compiled for
// spir64_gen so the IR/ISA is inspectable. Purpose: record whether the packed
// vec<int16> MAC (v1b) compiles to a packed integer multiply-add path or
// scalarizes (the decisive ISA question for S3). The RATE A/B remains the
// decision evidence; this is the static companion (best effort — honest
// record if the toolchain blocks it).
#include <sycl/sycl.hpp>

// v1a/v1c/v1d shape: emulated dp4a (per-lane sign-extended byte mul-add)
static inline int fep2_dp4a_emul(int a, int b, int c) {
    int r = c;
#pragma unroll
    for (int k = 0; k < 4; ++k)
        r += (int)(int8_t)((unsigned)a >> (8 * k)) * (int)(int8_t)((unsigned)b >> (8 * k));
    return r;
}

struct k_emul_fn {
    const unsigned* wl; const unsigned* wh; const signed char* q8; int* out;
    void operator()(sycl::nd_item<1> it) const {
        int gid = it.get_global_id(0);
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            sumi = fep2_dp4a_emul((int)wl[l], *(const int*)(q8 + 8 * l), sumi);
            sumi = fep2_dp4a_emul((int)wh[l], *(const int*)(q8 + 8 * l + 4), sumi);
        }
        out[gid] = sumi;
    }
};

struct k_packed_fn {
    const unsigned* wl; const unsigned* wh; const signed char* q8; int* out;
    void operator()(sycl::nd_item<1> it) const {
        int gid = it.get_global_id(0);
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            // v1b shape: int8 lanes sign-extended to int16, lane products, widen-add
            sycl::vec<signed char, 4> w8 = sycl::vec<int, 1>((int)wl[l]).as<sycl::vec<signed char, 4>>();
            sycl::vec<signed char, 4> x8 = *reinterpret_cast<const sycl::vec<signed char, 4>*>(q8 + 8 * l);
            sycl::vec<signed char, 4> w8h = sycl::vec<int, 1>((int)wh[l]).as<sycl::vec<signed char, 4>>();
            sycl::vec<signed char, 4> x8h = *reinterpret_cast<const sycl::vec<signed char, 4>*>(q8 + 8 * l + 4);
            sycl::vec<short, 4> pr = w8.convert<short>() * x8.convert<short>();
            sycl::vec<short, 4> prh = w8h.convert<short>() * x8h.convert<short>();
            sumi += (int)pr[0] + (int)pr[1] + (int)pr[2] + (int)pr[3]
                  + (int)prh[0] + (int)prh[1] + (int)prh[2] + (int)prh[3];
        }
        out[gid] = sumi;
    }
};

int main() {
    sycl::queue q;
    const unsigned n = 128;
    unsigned* wl = (unsigned*)sycl::malloc_device(sizeof(unsigned) * n * 4, q);
    unsigned* wh = (unsigned*)sycl::malloc_device(sizeof(unsigned) * n * 4, q);
    signed char* q8 = (signed char*)sycl::malloc_device(n * 32, q);
    int* out = (int*)sycl::malloc_device(sizeof(int) * n, q);
    q.memset(wl, 1, sizeof(unsigned) * n * 4).wait();
    q.memset(wh, 2, sizeof(unsigned) * n * 4).wait();
    q.memset(q8, 3, n * 32).wait();
    q.parallel_for(sycl::nd_range<1>(n, 32), k_emul_fn{wl, wh, q8, out}).wait();
    q.parallel_for(sycl::nd_range<1>(n, 32), k_packed_fn{wl, wh, q8, out}).wait();
    int host[1];
    q.memcpy(host, out, sizeof(int)).wait();
    printf("ISA probe ran; out[0]=%d\n", host[0]);
    sycl::free(wl, q); sycl::free(wh, q); sycl::free(q8, q); sycl::free(out, q);
    return 0;
}