# engine-patches-moecore/ — host-tree patch series for the persistent MoE decode core

Versioned patch series for `~/llama.cpp_mainline` on the B50 host (stage 3 of
docs/ARCHITECTURAL-RETHINK-20261212.md §5: the per-layer persistent MoE decode
core — `GGML_OP_MOE_PERSISTENT`). Follows the `engine-patches/` precedent
(patch + README committed to the repo, applied to the host checkout).

## Provenance

- Base: `99b823190` (fusion stage 1, branch `fusion/stage1` on the host tree;
  pin b12992-17-g0570c9701 lineage)
- Series branch: `persistent/moe-core` (host tree), 5 commits, `git format-patch`:
  - `9f630d1f5` ggml: GGML_OP_MOE_PERSISTENT op declaration (core)
  - `11596b67c` ggml-cpu: GGML_OP_MOE_PERSISTENT reference implementation
  - `a972153d2` ggml-sycl: GGML_OP_MOE_PERSISTENT persistent kernel
  - `af1f81155` llama: gated emission of GGML_OP_MOE_PERSISTENT
  - `653ee8573` llama: GGML_MOE_PERSISTENT default OFF (tg128 A/B verdict NO-GO)
- Files: `0001-*.patch` … `0005-*.patch` (regenerate if the series is amended)
- Build notes (engine-patches/ precedent): the `GGML_OP_COUNT` static asserts
  (ggml.c) pin the op count — bumped 102 -> 103 in 0001. ggml-sycl's
  CMakeLists uses `file(GLOB *.cpp)` at configure time — a cmake re-configure
  is required after adding moe-persistent.{hpp,cpp} (verified: build.make
  carries the moe-persistent references after re-configure).

## Patch contents (logical deliverables)

1. **ggml core**: `GGML_OP_MOE_PERSISTENT` — op enum + ctor decl (ggml.h),
   name/symbol tables + ctor impl (ggml.c), meta-backend split case
   (ggml-backend-meta.cpp). Ctor pins the production contract
   (K=2048, n_ff=512, N=256, topk=8, T=1; gate/up [2048,512,256] IQ2_XXS,
   down [512,2048,256] IQ2_XS; ids + the optional shexp gate row written in
   place; dst = the weighted expert sum).
2. **CPU backend**: `ggml_compute_forward_moe_persistent` (ops.cpp/ops.h),
   dispatch + n_tasks=1 (ggml-cpu.c), supports_op case (ggml-cpu.cpp).
   Serial (graph-level nth guard). Router chain = the chain_ref golden
   semantics; expert gather = the production MMVQ F-EP2 arithmetic on q8_1
   activations in serial order (the reference for the op-level test).
3. **SYCL backend**: `moe-persistent.{hpp,cpp}` — the persistent kernel
   (resident work-group loop + device-side atomic work queue; the
   kernel-lab/src/persistent_proto.cpp protocol: monotonic counter, epoch
   trick, finisher pattern) + dispatch/supports_op cases (ggml-sycl.cpp) +
   the per-context state member (`moe_persist_state`, common.hpp).
   Per-layer item census (305 items): xq(1) + router k-slices(32; the 32nd
   slice's workgroup runs the chain tail inline) + gate/up row-groups(128;
   4 threads/row, the slot's 16th item quantizes act inline) + down
   row-groups(128) + weighted-sum(16). Cross-phase deps spin on monotonic
   counters (thread-0 spin + group barrier). G = max_compute_units workgroups
   x 128 threads. Expert arithmetic = the production F-EP2 int8 codebook dots
   on q8_1 activations (vecdotq.hpp helpers verbatim); the gu K-split
   re-associates the per-row fp epilogue sum only.
4. **llama**: gated emission in `build_moe_ffn` (llama-graph.cpp) — the
   fused-router contract minus the router op + separate IQ2_XXS gate/up +
   IQ2_XS down (device-resident) + swiglu without clamp + decode B=1 +
   w_scale in {0,1}; `GGML_MOE_PERSISTENT=0` forces the per-call path for A/B
   (llama-cparams.h + llama-context.cpp knob + resolve probe);
   LLM_FUSED_OP_MOE_PERSISTENT fused-node enum (llama-graph.h).

## Op-level correctness (test_moe_persistent.cpp)

40 rotating production-shape instances (test_router_fused.cpp design: fused-
op-ONLY graphs, no_alloc ctx, backend-API I/O, poisoned in-place leaves).
Golden: chain_ref router semantics + a q8_1 serial expert mirror of the
production F-EP2 arithmetic. Gates: ids EXACT; gate 2e-3; dst 8.0 abs floor +
2e-3 rel (the act-quantize round-boundary flip class: one flipped act value
shifts 2048 down outputs by ~0.1-5; the K-split re-association itself is
~1e-7 class).

```sh
g++ -O2 -std=c++17 -I ~/llama.cpp_mainline/ggml/include \
    -I ~/llama.cpp_mainline/ggml/src -I ~/arc-infer-moecore \
    test_moe_persistent.cpp -o test_moe_persistent \
    -L ~/llama.cpp_mainline/build-sycl/bin \
    -L/opt/intel/oneapi/compiler/2026.1/linux/lib \
    -lggml -lggml-base -lggml-cpu -lggml-sycl -lsycl \
    -Wl,-rpath,$HOME/llama.cpp_mainline/build-sycl/bin \
    -Wl,-rpath,/opt/intel/oneapi/compiler/2026.1/linux/lib
./test_moe_persistent             # SYCL(sched SYCL+CPU)
./test_moe_persistent --cpu-only  # CPU backend
```

Measured (2026-12-13, B50 host): SYCL arm — ids mismatches 0, gate max
1.192e-07, dst max_abs 6.491 (floor 8.0) — PASS; CPU-only arm — ids 0, gate
0.0 (bit-exact), dst max_abs 6.265 (floor 8.0) — PASS. (router_ref.h is
copied next to the test on the host; the lab copy stays the single golden.)

## A/B

Verdict-grade A/B (tg128, persistent vs per-call): **NO-GO** — 37.65-38.25 vs
40.34-40.55 t/s (−5.7% … −6.7%, QUIET-window A-B-A-B, drift 1.1%); E2E output
identical in the deterministic zone. The op + knob land default OFF
(`GGML_MOE_PERSISTENT=0`), kept for the MTP batch-first lane (B>1). Record:
results/persistent-engine-core/ in the repo (driver
scripts/persistent_engine_core_ab.sh).