# engine-patches/ — host-tree patch series for the production fused router op

Versioned patch series for `~/llama.cpp_mainline` on the B50 host (engine-op
step B of docs/KERNEL-FUSION.md §6-B: the production fused MoE router op,
following the in-tree `dsv4_hc` fused-op precedent). Follows the
`optime.diff` precedent in
`results/2026-12-08-tier-envelope/pathology-investigation/optime/` (patch +
README committed to the repo, applied to the host checkout).

## Provenance

- Base: `0570c9701` (b12992-1-g0570c9701, pinned tree — `git describe` on host)
- Series branch: `engine-op-router-fused` (host tree), 5 commits, `git format-patch`:
  - `8d3d0c5e7` ggml: GGML_OP_ROUTER_FUSED op declaration (core)
  - `83004e1e0` ggml-cpu: GGML_OP_ROUTER_FUSED reference implementation
  - `70af6d8f0` ggml-sycl: GGML_OP_ROUTER_FUSED fused_1wg kernel
  - `55bee63c5` llama: gated emission of GGML_OP_ROUTER_FUSED in the MoE router path
    (amended 03:05Z: `hparams.n_expert_used()` call fix — the pinned tree declares
    it as a member function, llama-hparams.h:505; build #2 caught it at llama-context.cpp:332)
  - `c0589dc8c` ggml-cpu: serial-guard fix (series 5/5 — S1 finding 2026-12-09:
    the CPU threadpool passes GRAPH-level `nth` to every node, so the original
    `ith==0&&nth==1` assert fired on all threads; replaced with the tree-convention
    serial guard `if (params->ith != 0) return;` per sum_rows_f32:1496. Without
    this the CPU fallback path would abort in production too.)
- Files: `0001-*.patch` … `0005-*.patch` (regenerate if the series is amended;
  this README is committed alongside)
- Host tree state when applied: master's optime WIP (`M ggml-sycl.cpp`, +72)
  preserved as `git stash` ("GGML_SYCL_OPTIME instrumentation (pre-engine-op;
  preserved also as arc-infer results/2026-12-08-tier-envelope/…/optime.diff)");
  user's untracked `out.txt` untouched. Post-apply `git status --short`: only
  `?? out.txt`.
- Build note: the first build failed on the `GGML_OP_COUNT` static asserts
  (ggml.c:1124/:1242 pin 101) — fixed to 102 in 0001 (the tree pins the op
  count; any op addition bumps it). ggml-sycl/CMakeLists.txt uses
  `file(GLOB *.cpp)` evaluated at configure time — a cmake re-configure is
  required after adding router-fused.{hpp,cpp} (verified: build.make carries
  13 router-fused references after re-configure).

## Patch contents (logical deliverables)

1. **ggml core**: `GGML_OP_ROUTER_FUSED` — op enum + ctor decl (ggml.h),
   name/desc tables + ctor impl (ggml.c), meta-backend case
   (ggml-backend-meta.cpp). Ctor pins the production contract
   (K=2048, N=256, topk=8, T=1; ids written in place).
2. **CPU backend**: `ggml_compute_forward_router_fused` (ops.cpp/ops.h),
   dispatch + n_tasks=1 (ggml-cpu.c), supports_op case (ggml-cpu.cpp).
   Line-by-line transcription of the kernel-lab golden
   (`kernel-lab/src/router_ref.h` `chain_ref`: double-accum GEMV +
   softmax_ref + topk_ref + clamp-path norm) — one golden, shared by the lab
   tests and the production op. **Tolerance-gated, not bit-exact**: cross-
   toolchain bit-exactness is unachievable for this arithmetic (icx -O3
   contracts the double-accum GEMV to FMA; the g++ -O2 test TU does not) —
   measured drift 1.49e-8 weights / ids exact at 40 production shapes
   (results/2026-12-09-engine-op §B.ii). Serial execution follows the
   tree convention (`ith != 0` guard — the threadpool passes graph-level
   `nth` to every node; per-node n_tasks is planning-only).
3. **SYCL backend**: `router-fused.{hpp,cpp}` — single-workgroup fused kernel
   (port of the correctness-gated lab prototype `kernel-lab/src/router_fusion.cpp`
   `fused_1wg` arm, arithmetic order preserved), dispatch + supports_op cases
   (ggml-sycl.cpp). Picked up by the existing `file(GLOB *.cpp)` — re-running
   cmake is required after adding the files (`touch CMakeLists.txt`).
4. **llama integration**: `cparams.fused_router/auto_frouter` (llama-cparams.h),
   `LLM_FUSED_OP_ROUTER_FUSED` (llama-graph.h), probe + defaults + env override
   `GGML_ROUTER_FUSED=0` + resolve_fused_ops block (llama-context.cpp), gated
   emission in `build_moe_ffn` (llama-graph.cpp). Emission gate = production
   contract pins (softmax gating, no bias, no groups, clamp-path norm, f32
   contiguous weights/activation, decode B=1, trunk layers il>=0, no bench
   random routing). CPU fallback = the unchanged eager chain; the resolve
   probe disables emission on device mismatch (auto_ftkm pattern).

## Apply (host)

```sh
cd ~/llama.cpp_mainline
git status --short                      # record state (expect: clean or the optime stash note)
git stash push -m "optime" -- ggml/src/ggml-sycl/ggml-sycl.cpp   # if the optime WIP is present
git checkout -b engine-op-router-fused 0570c9701  # or current pin
git am engine-patches/000*.patch        # or: git apply + manual commit
touch ggml/src/ggml-sycl/CMakeLists.txt # re-glob the new SYCL sources
cmake --build build-sycl -j3            # icpx via oneAPI setvars (set +u guard)
```

## Test (host)

`test_router_fused.cpp` (this dir) — op-level correctness vs the lab golden
(`kernel-lab/src/router_ref.h`) on 40 rotating production-shape instances;
gates the producer-less-leaf in-place-ids scheduler mechanism. Design notes
(from the S1 debugging journey, results/2026-12-09-engine-op §B.ii):
fused-op-ONLY graphs per instance (a hybrid graph with the eager tail chain
trips the in-tree topk-moe fusion pass's NULL-fragile truncated-chain
detection — production never builds that shape); `no_alloc=true` ctx
(false makes scheduler pass-1 treat arena data as pre-allocated → NULL
backend buffers); I/O via `ggml_backend_tensor_set/get` (ggml-sycl buffers
are `usm::alloc::device` — host-invisible, raw memcpy faults). Gates: ids
EXACT both backends; weights tol 1e-5 (SYCL) / 2e-6 (CPU, FMA-drift
bounded). Measured: 0 ids mismatches, 1.49e-7 / 1.49e-8 — PASS.

```sh
g++ -O2 -std=c++17 -I ~/llama.cpp_mainline/ggml/include \
    -I ~/arc-infer-engine-op/kernel-lab-src \
    test_router_fused.cpp -o test_router_fused \
    -L ~/llama.cpp_mainline/build-sycl/bin \
    -lggml -lggml-base -lggml-cpu -lggml-sycl \
    -Wl,-rpath,$HOME/llama.cpp_mainline/build-sycl/bin
./test_router_fused             # SYCL+CPU paths
./test_router_fused --cpu-only  # CPU backend bit-exactness vs golden
```

(router_ref.h is copied next to the test on the host; the lab copy stays the
single golden — see kernel-lab/src/router_ref.h header comment.)

## 0006 — fusion stage 1: shexp router gate row + indexer q/k merge

`0006-fusion-stage1-shexp-router-and-indexer-qk.patch` (guest commit
`99b823190` on branch `fusion/stage1`, base f6661b76a = W4 WIP flip on
b2f3b8b0d). The two remaining measured latency-bound classes
(docs/ARCHITECTURAL-RETHINK-20261212.md §4a):

- **shexp router**: GGML_OP_ROUTER_FUSED grows an optional shared-expert
  gate row — src[3] `wsh` (ffn_gate_inp_shexp, f32 [2048]) + src[4] `gate`
  (f32 [1,T] producer-less leaf, written IN-PLACE with sigmoid(wsh·x)).
  Arithmetic = lab `router_fusion.cpp` fused_1wg phases B/C/E ported
  verbatim; CPU reference = chain_ref golden (double-accum). Kills the
  standalone shexp GEMV + sigmoid UNARY dispatches (~38+22 µs × 40.3/tok).
  Knob `GGML_SHEXP_FUSED=0` (eager gate).
- **indexer q/k**: post-load merged weight `blk.N.indexer.qk_proj` [2048,640]
  bf16 = byte-concat of q_proj then k_proj (new `post_load_tensors()` hook +
  `create_post_load_tensor` helper, hadamard precedent); one MUL_MAT replaces
  the two GEMVs (46+51 µs × 10.08/tok); graph view-splits the f32 output
  (wq-full precedent). Knob `GGML_INDEXER_QK=0` (two-GEMV path).

`test_router_fused.cpp` (this dir) extended with the gate row: SYCL max_abs
1.788e-7 / CPU 0.0 vs golden (40 instances; ids exact; weights 1.043e-7 /
2.980e-8) — PASS both backends. A/B: `results/fusion-stage1/README.md`.

## 0008 — fusion stage 3: small-K stream GEMV + GDN beta/alpha merge

`0008-fused-ops-stage3-small-k-stream-gemv-and-ssm-ba-merge.patch` (guest
commit `53b03a182` on branch `fused/latency-roles`, base 3fa2d131d = PR #105
head). The two remaining TODO roles (research lever #2,
docs/FRESH-LEVERS-20261213.md; results/fused-ops/README.md):

- **hc_up small-K stream GEMV** (the DMMV inversion fix): dmmv.cpp grows a
  per-row stream kernel for Q4_K ncols ≤ 512 — one work-item per output row
  (WG-padded + gid guard for LZ), the ggml reference dequant formula
  (get_scale_min_k4 verbatim), original weight layout. The ESIMD row-pair
  kernel leaves all but one lane idle at a single QK_K super-block/row (the
  recorded hc_up [256,8192] inversion: 34 µs vs the Q8_0 twin's 34 µs).
  ggml-sycl.cpp: `opt_for_reorder` skips the reorder for the class + knob
  `GGML_SYCL_STREAM_GEMV` (default 1; =0 restores ESIMD/DMMV + reorder).
  Census3: hc_up 34 → 27 µs/call median (−20.6%, both roles, OPTIME form).
- **GDN beta/alpha merge**: post-load `blk.N.wqkv_z_ba` [2048,12352] Q4_K =
  wqkv_z [2048,12288] + the beta/alpha columns recast Q8_0 → Q4_K (reference
  quantizer per column); build_qkvz view-splits the ba rows out of the merged
  GEMV (the beta/alpha role eliminated: −18 µs × 30.2 calls/tok + −30.2
  dispatches/tok). Knob `GGML_SSM_BA_FUSED=0` (two-GEMV path). VRAM +~429 MB
  (merged copy; originals kept — stage-1 pattern).

`test_stream_gemv.cpp` (this dir) — op-level correctness vs the f64 golden on
8 rotating instances of the production shape [256,8192] Q4_K: stream arm
max_abs 1.513e-05 (tol 1e-2), ESIMD arm 6.0-7.2e-06 — PASS both (the
accumulation-order difference confirms the knob switches kernels). Harness:
fresh ctx/tensors/graph/sched per arm (stale backend state across scheds
aborts the scheduler), `{sycl, cpu}` backend list (the scheduler asserts the
last backend is CPU), no_alloc=true ctx, backend-API I/O (USM device buffers).

## Validation status

Router-fused series (0001-0005): see `results/2026-12-09-engine-op/` (stamped
record: build config, op-level numbers, E2E determinism/PPL, perf A/B,
call-count census). Fusion stage 1 (0006): see `results/fusion-stage1/` —
op-level correctness PASS both backends; E2E verdict: QUIET +0.2% GATE-FAIL
(the fusion lever is exhausted at quiet grade) + window-stable 42.66-43.43 vs
base 28.9-43.2 + contention win +2.6 to +19.4% (docs/KERNEL-FUSION.md §15).
This README is the provenance doc; the results dirs carry the measured
evidence. Fusion stage 3 (0008): see `results/fused-ops/` — op test PASS both
knob states; verdict-grade A/B in progress (hc_up stream GEMV + beta/alpha
merge; census3 device-time deltas −20.6% hc_up / beta/alpha role eliminated).