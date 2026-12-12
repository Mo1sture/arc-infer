// ============================================================================
// persistent_proto.cpp — arc-infer kernel-lab: minimal persistent-kernel
// prototype (stage-3 de-risk; docs/ARCHITECTURAL-RETHINK-20261212.md §5).
//
// QUESTION: does dispatch elimination beyond fusion convert on this stack?
// Graph capture was neutral (three paths); F-EP2 inverted isolated->in-graph.
// A resident work-group-loop kernel with a device-side work queue vs the
// per-call launch path, same-window wall. Pre-registered go/no-go:
//   persistent beats per-call by >= 1.5x same-window wall
//   (host tax eliminated + no occupancy loss) -> GO (stage 3 active)
//   else -> NO-GO (fusion-only path, anchor ~45-55, stage 3 dormant).
//
// SCOPE (pre-registered):
//   Role E — routed-expert gather (dominant decode role, 264 MiB/tok):
//     41 layers x { gate/up [2048,512] IQ2_XXS x8, down [512,2048] IQ2_XS x8 }
//     top-8 of 256, B=1. Per-call: 3 launches/layer = 123 launches/tok
//     (baseline mapping: 1 thread/row, serial K loop — gemv_bench gatherB1,
//     bitwise-identical row kernel). Persistent: 1 launch/tok — work-group
//     loop over a device-side atomic queue of (layer, matrix, row-group)
//     items; also recovers the per-call under-occupancy (gate/up launches
//     run 32 workgroups on a 128-core device; the work-group loop decouples
//     workgroup count from row count).
//   Role R — router chain (router_f32 [2048,256] f32 class — the +212%
//     host-tax shape): GEMV + shexp + softmax + top-8 + weight-norm +
//     sigmoid gate, 40 instances (= 40 trunk layers). Per-call: split_emul
//     decomposition, 6 launches/instance = 240 launches/tok (the lab's
//     per-call baseline; production pays ~10 nodes + CPU splits per layer).
//     Persistent: 1 launch/tok — work-group loop over (instance, k-slice)
//     items; the workgroup that finishes an instance's last slice runs the
//     chain tail inline (finisher pattern; no global barrier).
//   Combined (in-graph context — the F-EP2 lesson): per-layer interleaved
//     router+expert = 363 launches/tok per-call vs 2 launches/tok persistent.
//     The verdict metric is the combined same-window wall.
//   Context arm: R_percall_fused2k — the fusion-only path (2 launches/
//     instance = 80/tok), the stage-1 anchor the persistent variant must
//     be read against.
//
// Queue protocol (both persistent kernels): monotonic device counter, no
// reset between reps — item index = pull_value % (n_items + n_wgs); the
// last n_wgs pulls of each epoch are exhaustions. Router done-counters use
// the same epoch trick (tail fires when prev % RSPLIT == RSPLIT-1).
//
// Correctness gates (before timing; exit 5 on FAIL):
//   E: persistent vs per-call BITWISE on identical packed bytes (same
//      mapping + serial order — precedent: v3/v2kv3 bitwise gates).
//   R: persistent vs router_ref golden (chain_ref, double accum) — ids
//      exact, weights/gate <= 3.43e-4 (the 2026-12-08 kernel-fusion
//      tolerance class); plus a persistent-vs-split_emul cross-check.
//
// Usage: persistent_proto --device <selector> [--list] [--quick]
//        [--no-correct] [--reps-ms N] [--csv PATH] [--arms a,b,c] [--wgs N]
// ============================================================================
#include <sycl/sycl.hpp>
#include "router_ref.h"
#include "quant_common.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <vector>

#ifndef PP_COMPILER_VER
#define PP_COMPILER_VER "unknown"
#endif
#define ROOFLINE_GBS 224.0  // B50 GDDR6 peak spec (docs/MODEL.md)

using namespace sycl;
namespace rr = router_ref;
namespace qbb = qb;

// ---------------------------------------------------------------- constants
// Role E — routed experts (shape registry x41L; 264 MiB/tok)
static constexpr int EL   = 41;             // layers
static constexpr int EK   = 2048, EN = 512;   // gate/up [K,N]
static constexpr int DK   = 512,  DN = 2048;  // down   [K,N]
static constexpr int EEXP = 256, ETOP = 8;        // 256 experts, top-8
static constexpr int EBLK = 128;                  // threads/WG = rows per item
static constexpr int RB_XXS = 528;                // row bytes IQ2_XXS (8 blk x 66)
static constexpr int RB_XS  = 148;                // row bytes IQ2_XS  (2 blk x 74)
static constexpr int NBLK_XXS = EK / 256;         // 8
static constexpr int NBLK_XS  = DK / 256;         // 2
// Role R — router (router_fusion.cpp production contract)
static constexpr int RK = 2048, RN = 256, RTOPK = 8, RINST = 40, RSPLIT = 8;
static constexpr int RTAIL_WG = 384;  // RN+1 active, padded to a 128 multiple
static constexpr size_t R_WBYTES_PER_INST = (size_t)RN * RK * 4 + (size_t)RK * 4;

// byte accounting (per rep = one token's role)
static const uint64_t E_BYTES =
    (uint64_t)EL * ((uint64_t)2 * ETOP * EN * RB_XXS + (uint64_t)ETOP * DN * RB_XS);
static const uint64_t R_BYTES = (uint64_t)RINST * R_WBYTES_PER_INST;

static inline constexpr int pad_to(int v, int m) { return (v + m - 1) / m * m; }

using atom_i = atomic_ref<int, memory_order::seq_cst, memory_scope::device>;

// ============================================================================
// Device: IQ2 row kernels (verbatim ports of gemv_bench.cpp row_iq2_xxs /
// row_iq2_xs — baseline mapping, bitwise-identical dequant semantics)
// ============================================================================
namespace ppr {

using namespace qbb;  // block structs (gemv_bench namespace dev does the same)

template <bool DEQ>
inline void row_iq2_xxs(const uint8_t* row, const float* xr, int nblk, float& acc) {
    for (int b = 0; b < nblk; ++b) {
        const block_iq2_xxs* B = (const block_iq2_xxs*)(row + (size_t)66 * b);
        const float d = f16_to_f32(B->d);
        const uint16_t* qs = B->qs;
        const float* x = xr + 256 * b;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t lo = (uint32_t)qs[4 * ib32] | ((uint32_t)qs[4 * ib32 + 1] << 16);
            const uint32_t hi = (uint32_t)qs[4 * ib32 + 2] | ((uint32_t)qs[4 * ib32 + 3] << 16);
            const float db = d * (0.5f + (float)(hi >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t gidx = (uint8_t)(lo >> (8 * l));
                const uint8_t* g = (const uint8_t*)(iq2xxs_grid + gidx);
                const uint8_t signs = ksigns_iq2xs[(hi >> (7 * l)) & 127];
                for (int j = 0; j < 8; ++j) {
                    float w;
                    if (DEQ) {
                        w = db * (float)g[j];
                        if (signs & kmask_iq2xs[j]) w = -w;
                    } else {
                        w = (float)g[j] * 1e-9f;
                    }
                    acc += w * x[32 * ib32 + 8 * l + j];
                }
            }
        }
    }
}

template <bool DEQ>
inline void row_iq2_xs(const uint8_t* row, const float* xr, int nblk, float& acc) {
    for (int b = 0; b < nblk; ++b) {
        const block_iq2_xs* B = (const block_iq2_xs*)(row + (size_t)74 * b);
        const float d = f16_to_f32(B->d);
        const uint16_t* qs = B->qs;
        const float* x = xr + 256 * b;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t s = B->scales[ib32];
            const float db0 = d * (0.5f + (float)(s & 0xF)) * 0.25f;
            const float db1 = d * (0.5f + (float)(s >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint16_t v = qs[4 * ib32 + l];
                const uint8_t* g = (const uint8_t*)(iq2xs_grid + (v & 511));
                const uint8_t signs = ksigns_iq2xs[v >> 9];
                const float db = (l < 2) ? db0 : db1;
                for (int j = 0; j < 8; ++j) {
                    float w;
                    if (DEQ) {
                        w = db * (float)g[j];
                        if (signs & kmask_iq2xs[j]) w = -w;
                    } else {
                        w = (float)g[j] * 1e-9f;
                    }
                    acc += w * x[32 * ib32 + 8 * l + j];
                }
            }
        }
    }
}

// ---- per-call expert gather (baseline mapping: 1 thread/row, serial K) ----
// Identical to gemv_bench expert_gather_h (B=1) — the per-call launch path.
static void expert_gather_call_h(handler& h, const uint8_t* Wfull, const int32_t* eid8,
                                 const float* x, float* y, int N, int rb, int nblk,
                                 bool xxs) {
    const int total = ETOP * N;
    h.parallel_for(nd_range<1>(pad_to(total, EBLK), EBLK), [=](nd_item<1> it) {
        int gid = it.get_global_id(0);
        if (gid >= total) return;
        int s = gid / N, r = gid % N;
        int e = eid8[s];
        const uint8_t* row = Wfull + (size_t)e * N * rb + (size_t)r * rb;
        float acc = 0.f;
        if (xxs) row_iq2_xxs<true>(row, x, nblk, acc);
        else     row_iq2_xs<true>(row, x, nblk, acc);
        y[(size_t)s * N + r] = acc;
    });
}

// ---- persistent expert gather: work-group loop over a device-side queue ----
// item = (layer, matrix, row-group of EBLK rows). Per layer: 32 gate + 32 up
// + 128 down row-group items = 192; total EL*192 = 7872 items. Each item:
// EBLK threads, one row each (baseline mapping preserved -> bitwise parity).
static void expert_persistent_h(handler& h, const uint8_t* Wg, const uint8_t* Wu,
                                const uint8_t* Wd, const float* xg, const float* xd,
                                const int32_t* eid, float* y, int* ctr, int G) {
    const int items_per_layer = 32 + 32 + 128;          // 192
    const int n_items = EL * items_per_layer;          // 7872
    const int epoch = n_items + G;
    local_accessor<int, 1> lidx(range<1>(1), h);
    h.parallel_for(nd_range<1>(G * EBLK, EBLK), [=](nd_item<1> it) {
        const int tid = it.get_local_id(0);
        atom_i c(*ctr);
        while (true) {
            if (tid == 0) lidx[0] = c.fetch_add(1);
            group_barrier(it.get_group());
            const int idx = lidx[0] % epoch;
            group_barrier(it.get_group());
            if (idx >= n_items) break;
            const int layer = idx / items_per_layer;
            const int r = idx % items_per_layer;
            const uint8_t* Wfull;
            const float* x;
            int N, rb, nblk;
            bool xxs;
            float* ybase;
            int group;
            // per-layer output block: gate 4096 + up 4096 + down 16384 floats
            const size_t y_layer = (size_t)(2 * ETOP * EN + ETOP * DN);
            if (r < 64) {  // gate (0..31) / up (32..63)
                const int m = (r < 32) ? 0 : 1;
                Wfull = (m == 0 ? Wg : Wu) + (size_t)layer * EEXP * EN * RB_XXS;
                x = xg + (size_t)layer * EK;
                N = EN; rb = RB_XXS; nblk = NBLK_XXS; xxs = true;
                ybase = y + (size_t)layer * y_layer + (size_t)m * (ETOP * EN);
                group = (r < 32) ? r : (r - 32);
            } else {       // down (64..191)
                Wfull = Wd + (size_t)layer * EEXP * DN * RB_XS;
                x = xd + (size_t)layer * DK;
                N = DN; rb = RB_XS; nblk = NBLK_XS; xxs = false;
                ybase = y + (size_t)layer * y_layer + (size_t)2 * (ETOP * EN);
                group = r - 64;
            }
            const int row = group * EBLK + tid;
            const int s = row / N, rr = row % N;
            const int e = eid[((size_t)layer * 3 + (xxs ? (r < 32 ? 0 : 1) : 2)) * ETOP + s];
            const uint8_t* wrow = Wfull + (size_t)e * N * rb + (size_t)rr * rb;
            float acc = 0.f;
            if (xxs) row_iq2_xxs<true>(wrow, x, nblk, acc);
            else     row_iq2_xs<true>(wrow, x, nblk, acc);
            ybase[(size_t)s * N + rr] = acc;
            group_barrier(it.get_group());
        }
    });
}

// ---- router chain kernels (split_emul per-call path — verbatim ports of
// router_fusion.cpp; the lab's per-call baseline, 6 launches/instance) ----
static constexpr int RBLK = 128;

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

static void reduce_h(handler& h, const float* ypart, float* y, int rows) {
    h.parallel_for(nd_range<1>(pad_to(rows, RBLK), RBLK), [=](nd_item<1> it) {
        int n = it.get_global_id(0);
        if (n >= rows) return;
        float s = 0.f;
        for (int i = 0; i < RSPLIT; ++i) s += ypart[(size_t)n * RSPLIT + i];
        y[n] = s;
    });
}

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
        if (lrank[tid] < RTOPK) ids[lrank[tid]] = tid;
    });
}

static void norm_h(handler& h, const float* probs, const int32_t* ids, float* weights) {
    h.parallel_for(range<1>(1), [=](id<1>) {
        float wsel[RTOPK];
        float s = 0.f;
        for (int r = 0; r < RTOPK; ++r) { wsel[r] = probs[ids[r]]; s += wsel[r]; }
        float denom = s > rr::ROUTER_WSUM_EPS ? s : rr::ROUTER_WSUM_EPS;
        for (int r = 0; r < RTOPK; ++r) weights[r] = wsel[r] / denom;
    });
}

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

// fused tail (fused_2k kernel 2): split-reduce + softmax + top-8 + weight-
// norm + sigmoid, one workgroup. ypart layout: [RN+1][RSPLIT].
static void fused_tail_h(handler& h, int wg, const float* ypart,
                         int32_t* ids, float* weights, float* gate) {
    local_accessor<float, 1> llogits(range<1>(RN), h);
    local_accessor<float, 1> lprobs(range<1>(RN), h);
    local_accessor<float, 1> lred(range<1>(RN), h);
    local_accessor<float, 1> lsel(range<1>(RTOPK), h);
    local_accessor<float, 1> lshlogit(range<1>(1), h);
    h.parallel_for(nd_range<1>(wg, wg), [=](nd_item<1> it) {
        int tid = it.get_local_id(0);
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

// ---- persistent router chain: work-group loop over (instance, k-slice) ----
// 320 items (40 x 8); each item: one K-slice of one instance — threads
// 0..RN-1 do expert rows, thread RN does the shexp row, the rest idle.
// The workgroup whose slice completes an instance (done[inst] epoch counter)
// runs the chain tail inline (finisher pattern). No global barrier, no reset.
static void router_persistent_h(handler& h, const float* W, const float* Wsh,
                                const float* x, float* ypart, int32_t* ids,
                                float* weights, float* gate, int* done, int* ctr,
                                int G) {
    const int n_items = RINST * RSPLIT;   // 320
    const int epoch = n_items + G;
    const int ksplit = RK / RSPLIT;      // 256
    local_accessor<int, 1> lmeta(range<1>(2), h);   // [0]=item idx, [1]=finisher
    local_accessor<float, 1> llogits(range<1>(RN), h);
    local_accessor<float, 1> lprobs(range<1>(RN), h);
    local_accessor<float, 1> lred(range<1>(RN), h);
    local_accessor<float, 1> lsel(range<1>(RTOPK), h);
    local_accessor<float, 1> lshlogit(range<1>(1), h);
    h.parallel_for(nd_range<1>(G * RTAIL_WG, RTAIL_WG), [=](nd_item<1> it) {
        const int tid = it.get_local_id(0);
        atom_i c(*ctr);
        while (true) {
            if (tid == 0) lmeta[0] = c.fetch_add(1);
            group_barrier(it.get_group());
            const int idx = lmeta[0] % epoch;
            group_barrier(it.get_group());
            if (idx >= n_items) break;
            const int inst = idx / RSPLIT, s = idx % RSPLIT;
            const float* Winst = W + (size_t)inst * RN * RK;
            const float* Wshinst = Wsh + (size_t)inst * RK;
            const float* xs_base = x + (size_t)inst * RK;
            float* yp = ypart + (size_t)inst * (RN + 1) * RSPLIT;
            const int k0 = s * ksplit;
            if (tid < RN) {
                const float* row = Winst + (size_t)tid * RK + k0;
                const float* xs = xs_base + k0;
                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                for (int k = 0; k + 3 < ksplit; k += 4) {
                    a0 += row[k + 0] * xs[k + 0];
                    a1 += row[k + 1] * xs[k + 1];
                    a2 += row[k + 2] * xs[k + 2];
                    a3 += row[k + 3] * xs[k + 3];
                }
                for (int k = ksplit & ~3; k < ksplit; ++k) a0 += row[k] * xs[k];
                yp[(size_t)tid * RSPLIT + s] = (a0 + a1) + (a2 + a3);
            } else if (tid == RN) {
                const float* xs = xs_base + k0;
                float a = 0.f;
                for (int k = 0; k < ksplit; ++k) a += Wshinst[k0 + k] * xs[k];
                yp[(size_t)RN * RSPLIT + s] = a;
            }
            group_barrier(it.get_group());
            // completion check (thread 0): epoch counter — tail fires on the
            // instance's last slice (prev % RSPLIT == RSPLIT-1)
            if (tid == 0) {
                atom_i dinst(done[inst]);
                int prev = dinst.fetch_add(1);
                lmeta[1] = (prev % RSPLIT == RSPLIT - 1) ? 1 : 0;
            }
            group_barrier(it.get_group());
            if (lmeta[1] == 1) {
                // acquire: synchronize with all slice writers via the counter
                atom_i dinst2(done[inst]);
                (void)dinst2.load();
                // phase A: reduce split partials (threads < RN), shexp by thread RN
                if (tid < RN) {
                    float s2 = 0.f;
                    for (int i = 0; i < RSPLIT; ++i) s2 += yp[(size_t)tid * RSPLIT + i];
                    llogits[tid] = s2;
                } else if (tid == RN) {
                    float s2 = 0.f;
                    for (int i = 0; i < RSPLIT; ++i) s2 += yp[(size_t)RN * RSPLIT + i];
                    lshlogit[0] = s2;
                }
                group_barrier(it.get_group());
                // phase B: softmax (tree max, parallel exp, tree sum)
                if (tid < RN) lred[tid] = llogits[tid];
                group_barrier(it.get_group());
                for (int st = RN / 2; st >= 1; st >>= 1) {
                    if (tid < st) lred[tid] = sycl::max(lred[tid], lred[tid + st]);
                    group_barrier(it.get_group());
                }
                float mx = lred[0];
                group_barrier(it.get_group());
                if (tid < RN) lprobs[tid] = sycl::exp(llogits[tid] - mx);
                group_barrier(it.get_group());
                if (tid < RN) lred[tid] = lprobs[tid];
                group_barrier(it.get_group());
                for (int st = RN / 2; st >= 1; st >>= 1) {
                    if (tid < st) lred[tid] += lred[tid + st];
                    group_barrier(it.get_group());
                }
                float sum = lred[0];
                group_barrier(it.get_group());
                if (tid < RN) lprobs[tid] = lprobs[tid] / sum;
                group_barrier(it.get_group());
                // phase C: rank-based top-8 + weight-norm + sigmoid
                if (tid < RN) {
                    float p = lprobs[tid];
                    int rank = 0;
                    for (int j = 0; j < RN; ++j) {
                        float q = lprobs[j];
                        if (q > p || (q == p && j < tid)) ++rank;
                    }
                    if (rank < RTOPK) {
                        ids[(size_t)inst * RTOPK + rank] = tid;
                        lsel[rank] = p;
                    }
                }
                group_barrier(it.get_group());
                if (tid == 0) {
                    float s2 = 0.f;
                    for (int r = 0; r < RTOPK; ++r) s2 += lsel[r];
                    float denom = s2 > rr::ROUTER_WSUM_EPS ? s2 : rr::ROUTER_WSUM_EPS;
                    for (int r = 0; r < RTOPK; ++r)
                        weights[(size_t)inst * RTOPK + r] = lsel[r] / denom;
                    gate[inst] = 1.0f / (1.0f + sycl::exp(-lshlogit[0]));
                }
            }
            group_barrier(it.get_group());
        }
    });
}

}  // namespace ppr

// ============================================================================
// Host: fast deterministic RNG (timing is value-independent; weights are
// format-valid synthetic — same contract as gemv_bench/router_fusion)
// ============================================================================
struct fast_rng {
    uint32_t s;
    explicit fast_rng(uint32_t seed) : s(seed ? seed : 1u) {}
    uint32_t operator()() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
};

static inline uint16_t fast_f16_normal(fast_rng& r) {
    const uint32_t v = r();
    const int e = 12 + (int)((v & 3u) % 3u);   // exp in {12,13,14} -> |d| in [0.125,1)
    const int m = (int)((v >> 2) & 0x3FFu);
    const int sg = (int)((v >> 12) & 1u);
    return (uint16_t)((sg << 15) | (e << 10) | m);
}

static inline float fast_normal(fast_rng& r, float mean, float sd) {
    // u in (0,1]: +1 avoids log(0); 2^24 scale keeps 24-bit resolution
    float u1 = (float)((r() & 0xFFFFFFu) + 1u) * (1.0f / 16777216.0f);
    float u2 = (float)((r() & 0xFFFFFFu) + 1u) * (1.0f / 16777216.0f);
    const float z = std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
    return mean + sd * z;
}

// pack one IQ2_XXS matrix [K,N] (N rows of K elements) into dst
static void pack_iq2xxs(uint8_t* dst, int K, int N, fast_rng& r) {
    const int nb = K / 256;
    for (int n = 0; n < N; ++n) {
        uint8_t* row = dst + (size_t)n * RB_XXS;
        for (int b = 0; b < nb; ++b) {
            auto* B = (qbb::block_iq2_xxs*)(row + (size_t)b * 66);
            B->d = fast_f16_normal(r);
            for (int l = 0; l < 32; ++l) B->qs[l] = (uint16_t)(r() & 0xFFFFu);
        }
    }
}

// pack one IQ2_XS matrix [K,N]
static void pack_iq2xs(uint8_t* dst, int K, int N, fast_rng& r) {
    const int nb = K / 256;
    for (int n = 0; n < N; ++n) {
        uint8_t* row = dst + (size_t)n * RB_XS;
        for (int b = 0; b < nb; ++b) {
            auto* B = (qbb::block_iq2_xs*)(row + (size_t)b * 74);
            B->d = fast_f16_normal(r);
            for (int l = 0; l < 32; ++l) B->qs[l] = (uint16_t)(r() & 0xFFFFu);
            for (int l = 0; l < 8; ++l) B->scales[l] = (uint8_t)(r() & 0xFFu);
        }
    }
}

// ============================================================================
// Data
// ============================================================================
struct ExpertData {
    uint8_t *Wg = nullptr, *Wu = nullptr, *Wd = nullptr;  // device [EL][EEXP][rows][rb]
    float *xg = nullptr, *xd = nullptr;                   // device [EL][EK], [EL][DK]
    int32_t *eid = nullptr;                               // device [EL][3][ETOP]
    float *y = nullptr, *y2 = nullptr;                    // device outputs
    int *ctr = nullptr;                                   // device queue counter
};

struct RouterData {
    float *W = nullptr, *Wsh = nullptr, *x = nullptr;     // device [RINST] each
    float *ypart = nullptr;                               // device [RINST][RN+1][RSPLIT]
    int32_t *ids = nullptr;                               // device [RINST][RTOPK]
    float *weights = nullptr, *gate = nullptr;            // device outs
    int *ctr = nullptr, *done = nullptr;                  // device counters
    std::vector<float> hW, hx, hwsh;                      // host copies (golden + upload)
    std::vector<int32_t> g_ids;                           // golden (router_ref, double)
    std::vector<float> g_weights, g_gate;
};

static void gen_expert(ExpertData& E, queue& q) {
    fast_rng r(0x51D260808u);  // deterministic seed
    const size_t g_layer_bytes = (size_t)EEXP * EN * RB_XXS;   // 69.2 MB
    const size_t d_layer_bytes = (size_t)EEXP * DN * RB_XS;    // 77.6 MB
    E.Wg = (uint8_t*)malloc_device((size_t)EL * g_layer_bytes, q);
    E.Wu = (uint8_t*)malloc_device((size_t)EL * g_layer_bytes, q);
    E.Wd = (uint8_t*)malloc_device((size_t)EL * d_layer_bytes, q);
    E.xg = (float*)malloc_device((size_t)EL * EK * 4, q);
    E.xd = (float*)malloc_device((size_t)EL * DK * 4, q);
    E.eid = (int32_t*)malloc_device((size_t)EL * 3 * ETOP * 4, q);
    const size_t y_layer = (size_t)(ETOP * EN * 2 + ETOP * DN) * 4;
    E.y = (float*)malloc_device((size_t)EL * y_layer, q);
    E.y2 = (float*)malloc_device((size_t)EL * y_layer, q);
    E.ctr = (int*)malloc_device(4, q);
    q.memset(E.ctr, 0, 4).wait();

    // host scratch: pack per layer (guest RAM is tight — reuse one buffer)
    std::vector<uint8_t> hbuf(std::max(g_layer_bytes, d_layer_bytes));
    std::vector<float> hxg((size_t)EL * EK), hxd((size_t)EL * DK);
    std::vector<int32_t>heid((size_t)EL * 3 * ETOP);
    for (int l = 0; l < EL; ++l) {
        pack_iq2xxs(hbuf.data(), EK, EN, r);
        q.memcpy(E.Wg + (size_t)l * g_layer_bytes, hbuf.data(), g_layer_bytes).wait();
        pack_iq2xxs(hbuf.data(), EK, EN, r);
        q.memcpy(E.Wu + (size_t)l * g_layer_bytes, hbuf.data(), g_layer_bytes).wait();
        pack_iq2xs(hbuf.data(), DK, DN, r);
        q.memcpy(E.Wd + (size_t)l * d_layer_bytes, hbuf.data(), d_layer_bytes).wait();
        for (int i = 0; i < EK; ++i) hxg[(size_t)l * EK + i] = -0.5f + (float)(r() & 0xFFFFFFu) * (1.0f / 16777216.0f);
        for (int i = 0; i < DK; ++i) hxd[(size_t)l * DK + i] = -0.5f + (float)(r() & 0xFFFFFFu) * (1.0f / 16777216.0f);
        for (int m = 0; m < 3; ++m)
            for (int s = 0; s < ETOP; ++s)
                heid[(size_t)(l * 3 + m) * ETOP + s] = (int32_t)(r() % EEXP);
    }
    q.memcpy(E.xg, hxg.data(), hxg.size() * 4).wait();
    q.memcpy(E.xd, hxd.data(), hxd.size() * 4).wait();
    q.memcpy(E.eid, heid.data(), heid.size() * 4).wait();
}

static void gen_router(RouterData& D, queue& q) {
    fast_rng r(0x50260808u);  // deterministic seed (router_fusion lineage)
    D.hW.resize((size_t)RINST * RN * RK);
    D.hx.resize((size_t)RINST * RK);
    D.hwsh.resize((size_t)RINST * RK);
    // realistic scales (router_fusion.cpp: trained-router-like weights ~0.02
    // std x O(1) activations -> logit std ~1, near-tie top-8 boundary paths)
    for (auto& v : D.hW) v = fast_normal(r, 0.f, 0.02f);
    for (auto& v : D.hx) v = fast_normal(r, 0.f, 1.f);
    for (auto& v : D.hwsh) v = fast_normal(r, 0.f, 0.02f);
    D.W = (float*)malloc_device((size_t)RINST * RN * RK * 4, q);
    D.x = (float*)malloc_device((size_t)RINST * RK * 4, q);
    D.Wsh = (float*)malloc_device((size_t)RINST * RK * 4, q);
    q.memcpy(D.W, D.hW.data(), D.hW.size() * 4).wait();
    q.memcpy(D.x, D.hx.data(), D.hx.size() * 4).wait();
    q.memcpy(D.Wsh, D.hwsh.data(), D.hwsh.size() * 4).wait();
    D.ypart = (float*)malloc_device((size_t)RINST * (RN + 1) * RSPLIT * 4, q);
    D.ids = (int32_t*)malloc_device((size_t)RINST * RTOPK * 4, q);
    D.weights = (float*)malloc_device((size_t)RINST * RTOPK * 4, q);
    D.gate = (float*)malloc_device(RINST * 4, q);
    D.ctr = (int*)malloc_device(4, q);
    D.done = (int*)malloc_device(RINST * 4, q);
    q.memset(D.ctr, 0, 4).wait();
    q.memset(D.done, 0, RINST * 4).wait();
    // golden refs (router_ref.h — double accumulation)
    D.g_ids.resize((size_t)RINST * RTOPK);
    D.g_weights.resize((size_t)RINST * RTOPK);
    D.g_gate.resize(RINST);
    std::vector<float> probs((size_t)RN);
    for (int i = 0; i < RINST; ++i) {
        rr::chain_ref(D.hW.data() + (size_t)i * RN * RK,
                      D.hx.data() + (size_t)i * RK,
                      D.hwsh.data() + (size_t)i * RK,
                      RN, RK, RTOPK,
                      D.g_ids.data() + (size_t)i * RTOPK,
                      probs.data(),
                      D.g_weights.data() + (size_t)i * RTOPK,
                      D.g_gate.data() + i);
    }
}

// ============================================================================
// Timing harness (bench_config pattern: estimate -> warmup -> back-to-back
// submits with per-rep event pairs; wall = host submit loop total / reps)
// ============================================================================
struct PresResult {
    std::string arm, selector, device;
    int reps = 0, launches = 0;
    double med_us = 0, mean_us = 0, std_us = 0, p5_us = 0, p95_us = 0;
    double wall_us = 0;
    uint64_t weight_bytes = 0;
    double gbps = 0;
    bool dev_time = false;
};

static std::vector<PresResult> g_results;
static std::string g_csv_path;

static void stats_of(std::vector<double>& v, double& med, double& mean, double& sd,
                     double& p5, double& p95) {
    std::sort(v.begin(), v.end());
    double s = 0; for (double x : v) s += x;
    mean = s / (double)v.size();
    double vv = 0; for (double x : v) vv += (x - mean) * (x - mean);
    sd = std::sqrt(vv / (double)v.size());
    med = v[v.size() / 2];
    p5 = v[(size_t)(0.05 * (double)(v.size() - 1))];
    p95 = v[(size_t)(0.95 * (double)(v.size() - 1))];
}

static void print_pres(const PresResult& r) {
    printf("%-18s reps=%-5d launches/rep=%-4d %s med=%9.2fus mean=%9.2f sd=%8.2f "
           "p5=%9.2f p95=%9.2f wall=%9.2fus  %7.1f GB/s  wbytes=%.1fMiB  ms/tok(wall)=%.3f\n",
           r.arm.c_str(), r.reps, r.launches, r.dev_time ? "dev " : "wall",
           r.med_us, r.mean_us, r.std_us, r.p5_us, r.p95_us, r.wall_us,
           r.gbps, (double)r.weight_bytes / 1048576.0, r.wall_us / 1000.0);
    fflush(stdout);
    if (!g_csv_path.empty()) {
        std::ofstream f(g_csv_path, std::ios::app);
        f << "CSVPRE," << r.arm << "," << r.selector << "," << r.device << ","
          << r.reps << "," << r.launches << "," << (r.dev_time ? "dev" : "wall") << ","
          << r.med_us << "," << r.mean_us << "," << r.std_us << "," << r.p5_us << ","
          << r.p95_us << "," << r.wall_us << "," << r.weight_bytes << "," << r.gbps << "\n";
    }
}

static PresResult bench_arm(queue& q, const std::string& arm, const std::string& selector,
                            const std::string& device, int launches_per_rep,
                            std::function<std::pair<event, event>(int)> submit_one,
                            uint64_t weight_bytes, int reps_ms_target) {
    PresResult r;
    r.arm = arm; r.selector = selector; r.device = device; r.launches = launches_per_rep;
    r.weight_bytes = weight_bytes;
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
    r.gbps = (double)weight_bytes / (r.med_us * 1e-6) / 1e9;
    return r;
}

// ---- per-rep submission: router chain helpers ----

// router chain, one instance (split_emul: 6 launches)
static void router_chain_split(queue& q, int inst, const RouterData& D,
                               float* ypart_i, float* logits, float* probs,
                               int32_t* ids_i, float* weights_i, float* gate_i,
                               event& e_first, event& e_last) {
    const float* W = D.W + (size_t)inst * RN * RK;
    const float* wsh = D.Wsh + (size_t)inst * RK;
    const float* x = D.x + (size_t)inst * RK;
    auto e1 = q.submit([&](handler& h) { ppr::gemv_main_h(h, W, wsh, x, ypart_i, RN); });
    auto e2 = q.submit([&](handler& h) { h.depends_on(e1); ppr::reduce_h(h, ypart_i, logits, RN); });
    auto e3 = q.submit([&](handler& h) { h.depends_on(e2); ppr::softmax_h(h, logits, probs); });
    auto e4 = q.submit([&](handler& h) { h.depends_on(e3); ppr::topk_h(h, probs, ids_i); });
    auto e5 = q.submit([&](handler& h) { h.depends_on(e4); ppr::norm_h(h, probs, ids_i, weights_i); });
    auto e6 = q.submit([&](handler& h) { h.depends_on(e5); ppr::shexp_h(h, wsh, x, gate_i); });
    e_first = e1; e_last = e6;
}

int main(int argc, char** argv) {
    std::string device_str, csv_path;
    std::vector<std::string> arms = {"R_percall", "R_persistent", "R_percall_fused2k",
                                     "E_percall", "E_persistent", "C_percall", "C_persistent"};
    bool do_list = false, quick = false, do_correct = true;
    int reps_ms = 400, wgs_cli = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) device_str = argv[++i];
        else if (a == "--csv" && i + 1 < argc) csv_path = argv[++i];
        else if (a == "--list") do_list = true;
        else if (a == "--quick") quick = true;
        else if (a == "--no-correct") do_correct = false;
        else if (a == "--reps-ms" && i + 1 < argc) reps_ms = atoi(argv[++i]);
        else if (a == "--wgs" && i + 1 < argc) wgs_cli = atoi(argv[++i]);
        else if (a == "--arms" && i + 1 < argc) {
            arms.clear();
            std::string s = argv[++i];
            size_t p = 0;
            while (p < s.size()) {
                size_t c = s.find(',', p);
                if (c == std::string::npos) c = s.size();
                arms.push_back(s.substr(p, c - p));
                p = c + 1;
            }
        }
    }
    if (do_list) {
        printf("arms:\n");
        printf("  R_percall          router chain per-call (split_emul, 6 launches/inst x40 = 240/tok)\n");
        printf("  R_persistent      router chain persistent (1 launch/tok, device-side queue)\n");
        printf("  R_percall_fused2k router chain per-call fused_2k (2 launches/inst x40 = 80/tok) [context]\n");
        printf("  E_percall          expert gather per-call (3 launches/layer x41 = 123/tok)\n");
        printf("  E_persistent      expert gather persistent (1 launch/tok, device-side queue)\n");
        printf("  C_percall          combined in-graph per-call (router+expert interleaved, 363/tok)\n");
        printf("  C_persistent      combined in-graph persistent (2 launches/tok)\n");
        return 0;
    }
    if (device_str.empty()) { fprintf(stderr, "need --device <selector> (see sycl-ls)\n"); return 2; }

    // ---- device selection (version-proof pattern, gemv_bench/router_fusion) ----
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
    const unsigned cu = dv.get_info<info::device::max_compute_units>();
    const int G = (wgs_cli > 0) ? wgs_cli : (int)cu;
    if (quick) reps_ms = std::min(reps_ms, 60);
    g_csv_path = csv_path;

    printf("== persistent_proto (arc-infer kernel lab — stage-3 de-risk) ==\n");
    printf("selector=%s device=\"%s\" driver=%s cu=%u max_wg=%u\n",
           device_str.c_str(), dv.get_info<info::device::name>().c_str(),
           dv.get_info<info::device::driver_version>().c_str(), cu,
           (unsigned)dv.get_info<info::device::max_work_group_size>());
    printf("build: icx=%s %s %s | reps_ms=%d | workgroups/launch=%d\n",
           PP_COMPILER_VER, __DATE__, __TIME__, reps_ms, G);
    printf("scope: E=expert gather 41L x {gate/up IQ2_XXS [2048,512] x8, down IQ2_XS [512,2048] x8}"
           " top-8/256 B=1 (%.1f MiB/tok) | R=router chain [2048,256] f32 x%d inst (+212%% tax shape)\n",
           (double)E_BYTES / 1048576.0, RINST);
    printf("pre-registered go/no-go: persistent >= 1.5x per-call same-window wall (combined in-graph)\n");
    fflush(stdout);

    ExpertData E;
    RouterData D;
    {
        auto t0 = std::chrono::steady_clock::now();
        gen_expert(E, q);
        gen_router(D, q);
        // scratch for the split_emul arm (logits/probs per instance)
        auto t1 = std::chrono::steady_clock::now();
        const uint64_t e_total = (uint64_t)EL * ((uint64_t)2 * EEXP * EN * RB_XXS +
                                                 (uint64_t)EEXP * DN * RB_XS);
        printf("data gen: %.1f s (expert weights %.2f GiB total, %.1f MiB/tok streamed | router %.1f MiB)\n",
               std::chrono::duration<double>(t1 - t0).count(),
               (double)e_total / 1073741824.0,
               (double)E_BYTES / 1048576.0,
               (double)R_BYTES / 1048576.0);
    }
    // split_emul scratch: logits/probs [RINST][RN]
    float* logits = (float*)malloc_device((size_t)RINST * RN * 4, q);
    float* probs = (float*)malloc_device((size_t)RINST * RN * 4, q);

    // ---- correctness gates ----
    bool all_ok = true;
    if (do_correct) {
        printf("\n== CORRECTNESS ==\n");
        // R: split_emul vs golden, persistent vs golden + cross-check
        std::vector<int32_t> s_ids((size_t)RINST * RTOPK);
        std::vector<float> s_w((size_t)RINST * RTOPK), s_g(RINST);
        std::vector<int32_t> p_ids((size_t)RINST * RTOPK);
        std::vector<float> p_w((size_t)RINST * RTOPK), p_g(RINST);
        for (int i = 0; i < RINST; ++i) {
            event ef, el;
            router_chain_split(q, i, D,
                               D.ypart + (size_t)i * (RN + 1) * RSPLIT,
                               logits + (size_t)i * RN, probs + (size_t)i * RN,
                               D.ids + (size_t)i * RTOPK, D.weights + (size_t)i * RTOPK,
                               D.gate + i, ef, el);
            el.wait_and_throw();
        }
        q.memcpy(s_ids.data(), D.ids, s_ids.size() * 4).wait();
        q.memcpy(s_w.data(), D.weights, s_w.size() * 4).wait();
        q.memcpy(s_g.data(), D.gate, s_g.size() * 4).wait();
        // split_emul vs golden
        int s_id_mm = 0; double s_w_mx = 0, s_g_mx = 0;
        for (int i = 0; i < RINST; ++i) {
            for (int r = 0; r < RTOPK; ++r) if (s_ids[(size_t)i * RTOPK + r] != D.g_ids[(size_t)i * RTOPK + r]) ++s_id_mm;
            for (int r = 0; r < RTOPK; ++r) s_w_mx = std::max(s_w_mx, (double)std::fabs(s_w[(size_t)i * RTOPK + r] - D.g_weights[(size_t)i * RTOPK + r]));
            s_g_mx = std::max(s_g_mx, (double)std::fabs(s_g[i] - D.g_gate[i]));
        }
        printf("R split_emul  vs golden : ids mismatches=%d  weights max_abs=%.2e  gate max_abs=%.2e\n",
               s_id_mm, s_w_mx, s_g_mx);
        printf("  inst0 golden ids=[%d %d %d %d %d %d %d %d] w=[%.4f %.4f %.4f %.4f] gate=%.6f\n",
               D.g_ids[0], D.g_ids[1], D.g_ids[2], D.g_ids[3], D.g_ids[4], D.g_ids[5], D.g_ids[6], D.g_ids[7],
               D.g_weights[0], D.g_weights[1], D.g_weights[2], D.g_weights[3], D.g_gate[0]);
        printf("  inst0 split  ids=[%d %d %d %d %d %d %d %d] w=[%.4f %.4f %.4f %.4f] gate=%.6f\n",
               s_ids[0], s_ids[1], s_ids[2], s_ids[3], s_ids[4], s_ids[5], s_ids[6], s_ids[7],
               s_w[0], s_w[1], s_w[2], s_w[3], s_g[0]);
        if (s_id_mm != 0 || s_w_mx > 3.43e-4 || s_g_mx > 3.43e-4) { printf("  FAIL\n"); all_ok = false; }
        // persistent vs golden
        {
            auto e = q.submit([&](handler& h) {
                ppr::router_persistent_h(h, D.W, D.Wsh, D.x, D.ypart, D.ids, D.weights,
                                         D.gate, D.done, D.ctr, G);
            });
            e.wait_and_throw();
        }
        q.memcpy(p_ids.data(), D.ids, p_ids.size() * 4).wait();
        q.memcpy(p_w.data(), D.weights, p_w.size() * 4).wait();
        q.memcpy(p_g.data(), D.gate, p_g.size() * 4).wait();
        int p_id_mm = 0; double p_w_mx = 0, p_g_mx = 0, x_w_mx = 0, x_g_mx = 0; int x_id_mm = 0;
        for (int i = 0; i < RINST; ++i) {
            for (int r = 0; r < RTOPK; ++r) {
                if (p_ids[(size_t)i * RTOPK + r] != D.g_ids[(size_t)i * RTOPK + r]) ++p_id_mm;
                if (p_ids[(size_t)i * RTOPK + r] != s_ids[(size_t)i * RTOPK + r]) ++x_id_mm;
            }
            for (int r = 0; r < RTOPK; ++r) {
                p_w_mx = std::max(p_w_mx, (double)std::fabs(p_w[(size_t)i * RTOPK + r] - D.g_weights[(size_t)i * RTOPK + r]));
                x_w_mx = std::max(x_w_mx, (double)std::fabs(p_w[(size_t)i * RTOPK + r] - s_w[(size_t)i * RTOPK + r]));
            }
            p_g_mx = std::max(p_g_mx, (double)std::fabs(p_g[i] - D.g_gate[i]));
            x_g_mx = std::max(x_g_mx, (double)std::fabs(p_g[i] - s_g[i]));
        }
        printf("R persistent  vs golden : ids mismatches=%d  weights max_abs=%.2e  gate max_abs=%.2e\n",
               p_id_mm, p_w_mx, p_g_mx);
        printf("R persistent  vs split  : ids mismatches=%d  weights max_abs=%.2e  gate max_abs=%.2e\n",
               x_id_mm, x_w_mx, x_g_mx);
        if (p_id_mm != 0 || p_w_mx > 3.43e-4 || p_g_mx > 3.43e-4) { printf("  FAIL\n"); all_ok = false; }
        // E: per-call vs persistent bitwise
        {
            const size_t y_layer = (size_t)(ETOP * EN * 2 + ETOP * DN);
            for (int l = 0; l < EL; ++l) {
                q.submit([&](handler& h) {
                    ppr::expert_gather_call_h(h, E.Wg + (size_t)l * EEXP * EN * RB_XXS,
                                              E.eid + (size_t)(l * 3 + 0) * ETOP,
                                              E.xg + (size_t)l * EK, E.y + (size_t)l * y_layer,
                                              EN, RB_XXS, NBLK_XXS, true);
                }).wait_and_throw();
                q.submit([&](handler& h) {
                    ppr::expert_gather_call_h(h, E.Wu + (size_t)l * EEXP * EN * RB_XXS,
                                              E.eid + (size_t)(l * 3 + 1) * ETOP,
                                              E.xg + (size_t)l * EK, E.y + (size_t)l * y_layer + ETOP * EN,
                                              EN, RB_XXS, NBLK_XXS, true);
                }).wait_and_throw();
                q.submit([&](handler& h) {
                    ppr::expert_gather_call_h(h, E.Wd + (size_t)l * EEXP * DN * RB_XS,
                                              E.eid + (size_t)(l * 3 + 2) * ETOP,
                                              E.xd + (size_t)l * DK, E.y + (size_t)l * y_layer + 2 * ETOP * EN,
                                              DN, RB_XS, NBLK_XS, false);
                }).wait_and_throw();
            }
            q.wait_and_throw();
            std::vector<float> y1((size_t)EL * y_layer), y2((size_t)EL * y_layer);
            q.memcpy(y1.data(), E.y, y1.size() * 4).wait();
            auto e = q.submit([&](handler& h) {
                ppr::expert_persistent_h(h, E.Wg, E.Wu, E.Wd, E.xg, E.xd, E.eid, E.y2, E.ctr, G);
            });
            e.wait_and_throw();
            q.memcpy(y2.data(), E.y2, y2.size() * 4).wait();
            size_t mm = 0; double mx = 0;
            for (size_t i = 0; i < y1.size(); ++i) {
                if (y1[i] != y2[i]) { ++mm; mx = std::max(mx, (double)std::fabs(y1[i] - y2[i])); }
            }
            printf("E persistent  vs per-call: bitwise %s (mismatches=%zu max_abs=%.2e of %zu outputs)\n",
                   mm == 0 ? "PASS" : "FAIL", mm, mx, y1.size());
            if (mm != 0) all_ok = false;
        }
        if (!all_ok) { printf("\nCORRECTNESS FAIL — timing skipped (exit 5)\n"); return 5; }
        printf("ALL CORRECTNESS PASS\n");
    }

    // ---- timing (same window) ----
    printf("\n== TIMING (same-window arms; rep = one token's role) ==\n");
    const size_t y_layer = (size_t)(ETOP * EN * 2 + ETOP * DN);
    std::map<std::string, PresResult> by_arm;
    auto run_arm = [&](const std::string& arm) {
        PresResult r;
        if (arm == "R_percall") {
            r = bench_arm(q, arm, device_str, dv.get_info<info::device::name>().c_str(),
                          6 * RINST, [&](int rep) -> std::pair<event, event> {
                event ef, el;
                for (int i = 0; i < RINST; ++i) {
                    event e2f, e2l;
                    router_chain_split(q, i, D,
                                       D.ypart + (size_t)i * (RN + 1) * RSPLIT,
                                       logits + (size_t)i * RN, probs + (size_t)i * RN,
                                       D.ids + (size_t)i * RTOPK, D.weights + (size_t)i * RTOPK,
                                       D.gate + i, e2f, e2l);
                    if (i == 0) { ef = e2f; }
                    el = e2l;
                }
                (void)rep;
                return {ef, el};
            }, R_BYTES, reps_ms);
        } else if (arm == "R_persistent") {
            r = bench_arm(q, arm, device_str, dv.get_info<info::device::name>().c_str(),
                          1, [&](int rep) -> std::pair<event, event> {
                auto e = q.submit([&](handler& h) {
                    ppr::router_persistent_h(h, D.W, D.Wsh, D.x, D.ypart, D.ids, D.weights,
                                             D.gate, D.done, D.ctr, G);
                });
                (void)rep;
                return {e, e};
            }, R_BYTES, reps_ms);
        } else if (arm == "R_percall_fused2k") {
            r = bench_arm(q, arm, device_str, dv.get_info<info::device::name>().c_str(),
                          2 * RINST, [&](int rep) -> std::pair<event, event> {
                event ef, el;
                for (int i = 0; i < RINST; ++i) {
                    const float* W = D.W + (size_t)i * RN * RK;
                    const float* wsh = D.Wsh + (size_t)i * RK;
                    const float* x = D.x + (size_t)i * RK;
                    float* ypart_i = D.ypart + (size_t)i * (RN + 1) * RSPLIT;
                    auto e1 = q.submit([&](handler& h) { ppr::gemv_main_h(h, W, wsh, x, ypart_i, RN + 1); });
                    auto e2 = q.submit([&](handler& h) {
                        h.depends_on(e1);
                        ppr::fused_tail_h(h, RTAIL_WG, ypart_i,
                                          D.ids + (size_t)i * RTOPK,
                                          D.weights + (size_t)i * RTOPK, D.gate + i);
                    });
                    if (i == 0) ef = e1;
                    el = e2;
                }
                (void)rep;
                return {ef, el};
            }, R_BYTES, reps_ms);
        } else if (arm == "E_percall") {
            r = bench_arm(q, arm, device_str, dv.get_info<info::device::name>().c_str(),
                          3 * EL, [&](int rep) -> std::pair<event, event> {
                event ef, el;
                for (int l = 0; l < EL; ++l) {
                    auto g = q.submit([&](handler& h) {
                        ppr::expert_gather_call_h(h, E.Wg + (size_t)l * EEXP * EN * RB_XXS,
                                                  E.eid + (size_t)(l * 3 + 0) * ETOP,
                                                  E.xg + (size_t)l * EK, E.y + (size_t)l * y_layer,
                                                  EN, RB_XXS, NBLK_XXS, true);
                    });
                    auto u = q.submit([&](handler& h) {
                        ppr::expert_gather_call_h(h, E.Wu + (size_t)l * EEXP * EN * RB_XXS,
                                                  E.eid + (size_t)(l * 3 + 1) * ETOP,
                                                  E.xg + (size_t)l * EK, E.y + (size_t)l * y_layer + ETOP * EN,
                                                  EN, RB_XXS, NBLK_XXS, true);
                    });
                    auto d = q.submit([&](handler& h) {
                        ppr::expert_gather_call_h(h, E.Wd + (size_t)l * EEXP * DN * RB_XS,
                                                  E.eid + (size_t)(l * 3 + 2) * ETOP,
                                                  E.xd + (size_t)l * DK, E.y + (size_t)l * y_layer + 2 * ETOP * EN,
                                                  DN, RB_XS, NBLK_XS, false);
                    });
                    if (l == 0) ef = g;
                    el = d;
                }
                (void)rep;
                return {ef, el};
            }, E_BYTES, reps_ms);
        } else if (arm == "E_persistent") {
            r = bench_arm(q, arm, device_str, dv.get_info<info::device::name>().c_str(),
                          1, [&](int rep) -> std::pair<event, event> {
                auto e = q.submit([&](handler& h) {
                    ppr::expert_persistent_h(h, E.Wg, E.Wu, E.Wd, E.xg, E.xd, E.eid, E.y, E.ctr, G);
                });
                (void)rep;
                return {e, e};
            }, E_BYTES, reps_ms);
        } else if (arm == "C_percall") {
            r = bench_arm(q, arm, device_str, dv.get_info<info::device::name>().c_str(),
                          6 * RINST + 3 * EL, [&](int rep) -> std::pair<event, event> {
                event ef, el;
                bool first = true;
                for (int l = 0; l < EL; ++l) {
                    if (l < RINST) {
                        event r2f, r2l;
                        router_chain_split(q, l, D,
                                           D.ypart + (size_t)l * (RN + 1) * RSPLIT,
                                           logits + (size_t)l * RN, probs + (size_t)l * RN,
                                           D.ids + (size_t)l * RTOPK, D.weights + (size_t)l * RTOPK,
                                           D.gate + l, r2f, r2l);
                        if (first) { ef = r2f; first = false; }
                        el = r2l;
                    }
                    auto g = q.submit([&](handler& h) {
                        ppr::expert_gather_call_h(h, E.Wg + (size_t)l * EEXP * EN * RB_XXS,
                                                  E.eid + (size_t)(l * 3 + 0) * ETOP,
                                                  E.xg + (size_t)l * EK, E.y + (size_t)l * y_layer,
                                                  EN, RB_XXS, NBLK_XXS, true);
                    });
                    auto u = q.submit([&](handler& h) {
                        ppr::expert_gather_call_h(h, E.Wu + (size_t)l * EEXP * EN * RB_XXS,
                                                  E.eid + (size_t)(l * 3 + 1) * ETOP,
                                                  E.xg + (size_t)l * EK, E.y + (size_t)l * y_layer + ETOP * EN,
                                                  EN, RB_XXS, NBLK_XXS, true);
                    });
                    auto d = q.submit([&](handler& h) {
                        ppr::expert_gather_call_h(h, E.Wd + (size_t)l * EEXP * DN * RB_XS,
                                                  E.eid + (size_t)(l * 3 + 2) * ETOP,
                                                  E.xd + (size_t)l * DK, E.y + (size_t)l * y_layer + 2 * ETOP * EN,
                                                  DN, RB_XS, NBLK_XS, false);
                    });
                    el = d;
                }
                (void)rep;
                return {ef, el};
            }, E_BYTES + R_BYTES, reps_ms);
        } else if (arm == "C_persistent") {
            r = bench_arm(q, arm, device_str, dv.get_info<info::device::name>().c_str(),
                          2, [&](int rep) -> std::pair<event, event> {
                auto e1 = q.submit([&](handler& h) {
                    ppr::router_persistent_h(h, D.W, D.Wsh, D.x, D.ypart, D.ids, D.weights,
                                             D.gate, D.done, D.ctr, G);
                });
                auto e2 = q.submit([&](handler& h) {
                    h.depends_on(e1);
                    ppr::expert_persistent_h(h, E.Wg, E.Wu, E.Wd, E.xg, E.xd, E.eid, E.y, E.ctr, G);
                });
                (void)rep;
                return {e1, e2};
            }, E_BYTES + R_BYTES, reps_ms);
        } else {
            fprintf(stderr, "unknown arm '%s'\n", arm.c_str());
            return;
        }
        g_results.push_back(r);
        print_pres(r);
        by_arm[arm] = r;
    };
    for (auto& arm : arms) run_arm(arm);

    // ---- summary + pre-registered verdict ----
    printf("\n== SUMMARY (wall = host submit+wait loop; rep = one token's role) ==\n");
    auto ratio = [](const PresResult& a, const PresResult& b) {
        return (b.wall_us > 0) ? a.wall_us / b.wall_us : 0.0;
    };
    if (by_arm.count("R_percall") && by_arm.count("R_persistent"))
        printf("R router  : per-call %.3f ms/tok  persistent %.3f ms/tok  ratio=%.2fx\n",
               by_arm["R_percall"].wall_us / 1000.0, by_arm["R_persistent"].wall_us / 1000.0,
               ratio(by_arm["R_percall"], by_arm["R_persistent"]));
    if (by_arm.count("R_percall_fused2k"))
        printf("R fused2k : per-call %.3f ms/tok (fusion-only context)\n",
               by_arm["R_percall_fused2k"].wall_us / 1000.0);
    if (by_arm.count("E_percall") && by_arm.count("E_persistent"))
        printf("E expert  : per-call %.3f ms/tok  persistent %.3f ms/tok  ratio=%.2fx\n",
               by_arm["E_percall"].wall_us / 1000.0, by_arm["E_persistent"].wall_us / 1000.0,
               ratio(by_arm["E_percall"], by_arm["E_persistent"]));
    double c_ratio = 0;
    if (by_arm.count("C_percall") && by_arm.count("C_persistent")) {
        c_ratio = ratio(by_arm["C_percall"], by_arm["C_persistent"]);
        printf("C combined: per-call %.3f ms/tok  persistent %.3f ms/tok  ratio=%.2fx  <-- VERDICT METRIC\n",
               by_arm["C_percall"].wall_us / 1000.0, by_arm["C_persistent"].wall_us / 1000.0, c_ratio);
        printf("\nVERDICT (pre-registered, combined in-graph wall >= 1.5x): %s (%.2fx)\n",
               c_ratio >= 1.5 ? "GO — promote persistent kernel (stage 3 active)"
                              : "NO-GO — fusion-only path (stage 3 dormant)", c_ratio);
    }
    fflush(stdout);
    return 0;
}