# Upstream bug report draft — bf16 GEMV dispatch gap (ggml-sycl)

Status: **FILED 2026-12-10 — ggml-org/llama.cpp issue #34322**
(https://github.com/ggml-org/llama.cpp/issues/34322; readback-verified via
API). **Restructured same-day to full repo compliance** after an AGENTS.md +
template-011-bug-results audit: template-field sections (Name and Version /
Operating systems / GGML backends / Hardware / Models / Problem description &
steps to reproduce / Expected vs actual / Relevant log output), long content
in `<details>` blocks (template console-fence convention for logs), pure-ASCII
prose, two-sentence what+why lead, SHA-pinned master code link
(ggml-sycl.cpp#L4096-L4112 @ 9aeaa889c6f6 — the F16-only dispatch gate
RE-VERIFIED live on current master, issue is current not stale), template
title prefix "Eval bug: ", and the mandatory agent footer — consolidated
2026-12-10 (user) into a single non-redundant line: `_Written with Hermes
(AI agent; human-supervised; every number above is from real hardware runs
on the stamped environment)_`. Filed with a fresh classic PAT at ~/.config/github_token (600 perms,
persistent path — value never in chat/logs), authenticated as Mo1sture.
Duplicate scan pre-filing: no prior SYCL bf16-GEMV report (nearest open hits
were BF16X-type proposal #29896, Vulkan topics #29165/#34069/#18808/#33704 —
reviewed and clear). History: approved for filing 2026-12-08 (user
interview); the prior stored PAT returned 401 Bad credentials and was
superseded 2026-12-10. Provenance recorded in docs/QUANT-CO-DESIGN.md
(recommendation #2).
Numbers and code refs are stamped from the 2026-12-08 investigation (all raw
evidence in results/2026-12-08-tier-envelope/pathology-investigation/).

## Proposed issue title

    [SYCL] bf16 src0 misses the F16-only GEMV fast-path chain — up to ~1300x
    slowdown on small non-contiguous weights (Qwen4-A3B ple_conv1d)

## Environment (stamped)

- llama.cpp b12992 / build 0570c9701 (12993), SYCL backend, stock build flags
  (GGML_SYCL_DNNL / F16 / SUPPORT_XMX / GRAPH = yes)
- Intel Arc Pro B50 (BMG G21), 16 GB, xe driver 1.18.40196+15
- oneAPI 2026.1 (icx 2026.1.1 b20260724), Level Zero 1.34.0,
  compute-runtime 26.40.40196.15
- Host: KVM guest, Ubuntu 26.04.1, kernel 7.0.0-44-generic
- Discovered 2026-12-08 with per-op instrumented timing (env-gated
  queue-drain patch, +73 lines, zero change when unset; measurement-only,
  not part of any proposed fix)

## Summary

GEMV (mul_mat_vec) ops whose src0 weight is **BF16** and small/non-contiguous
(measured case: [4,1,8192] -> [1,1,8192], 64 KB) execute ~**1319x slower**
than the identical shape in **F16**. The GEMV fast-path chain in
ggml-sycl.cpp (~lines 5256-5271: mul_mat_vec_p021, mul_mat_vec_nc, batched
to_fp16_nc) is gated on `src0->type == GGML_TYPE_F16`; BF16 src0 falls
through to the generic per-element path. End-to-end effect on a real model:
one such op per token (Qwen4-A3B `blk.1.ple_conv1d.weight`) costs
637 ms/token = **83.9% of total decode device time**; the model decodes at
roughly 1/10 of its expected rate — silently (no error, no warning).

## Measured numbers (tg128, per-op device timing, GPU exclusive)

| op | type | shape | median/call | note |
|---|---|---|---|---|
| ple_conv1d GEMV | bf16 | [4,1,8192] | 637 ms (n=129, every call >= 314 ms) | 83.9% of device time |
| ple_conv1d GEMV | f16 | identical shape | 0.483 ms | 1319x faster |

- 637 ms ~= 8192 x 78 us — consistent with per-element execution.
- BF16 is NOT universally slow: ple_value bf16 [2048,2048] = 117 us
  (different shape class / path). The gap is the F16-only gate on the
  vec/batched GEMV fast paths hitting small non-contiguous weights.
- Same-class second instance: ssm_beta_alpha bf16 [2048,64] x30/token —
  spike-tail cost (mean 35.1 vs median 3.2 ms/token).
- End-to-end confirmation: recasting only that tensor's GGUF type field
  BF16->F16 (4-byte header edit; both types are 2 B/elem — no data motion,
  no requantization) moved tg128 0.97 -> 6.82 t/s same-day (**7.0x**;
  pp512 1.9x), reaching 84.5% of the F16-tier control model's same-day
  rate. (Same-day host was anomalously degraded — 806 MHz vCPU reading +
  mmap refaults; ratios robust, absolutes depressed 2-4x.)

## Impact

Any GGUF artifact carrying BF16 weights in small/odd shapes (this family:
Qwen4-A3B PLE conv weights [4,1,8192]) silently decodes at a fraction of
speed on the SYCL backend. Model-side workarounds exist (recast the type
field) but every artifact publisher will hit this silently, and the failure
mode is invisible to users ("this model is just slow").

## Proposed fix directions (either rescues it)

1. Extend the F16-only gates in the GEMV fast-path chain to BF16 — a
   BF16->FP16 conversion is cheap on the DPAS path (or add native BF16 vec
   kernel variants).
2. Route non-contiguous BF16 GEMV shapes to a fast path (bulk convert +
   vec kernel) instead of the per-element generic path.

## Reproduction

- Micro: ggml-sycl GEMV with src0 BF16 [4,1,8192] (non-contiguous) vs F16
  same shape — time per call; expect the ~1000x class gap.
- Real artifact: Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3 GGUF (~26.7 GB;
  available from the authors on request). Observe ple_conv1d's share with
  per-op timing, or end-to-end tg128 against the UD-IQ2_XXS build (its
  F16 ple_conv1d twin is the control).
- Measurement recipe (env-gated drain timing + aggregation): arc-infer repo,
  results/2026-12-08-tier-envelope/pathology-investigation/optime/.

## Notes for filing

- Found during arc-infer (B50 XMX-native engine project); full investigation
  record: 9-hypothesis elimination chain + production kernel-rate matrix,
  all stamped with config + driver/runtime versions.
- Model-side recast tool + verification: arc-infer scripts/recast_ple_conv1d.py.
- Tone check before filing: state measurements, offer the repro artifact,
  propose both fix directions without prescribing implementation.

## Fix posted upstream — PR #34671 (investigated 2026-12-15)

On 2026-12-14T08:11:05Z user `arthw` commented on #34322 one minute after
opening https://github.com/ggml-org/llama.cpp/pull/34671 ("[SYCL] Add to
support bf16 in GEMV and support permuted tensors of fp16 and bf16"; head
19d9bfdf177cab1739980ed95861aeca998ca485, fork arthw/llama.cpp branch
support_bf16_gemv, base 467be7e230; 1 commit, 1 file
ggml/src/ggml-sycl/ggml-sycl.cpp +100/-18; AI-assist disclosure YES; state
open, mergeable=True / mergeable_state=blocked (awaiting review), 0 reviews
and 0 PR comments as of 2026-12-15). The comment asks the reporter
(Mo1sture) to check whether the PR fixes the issue — no verification claims
in it.

### What the PR changes (code-level assessment)

1. New kernel `mul_mat_vec_nc_bf16_f32` + launcher — a bf16 twin of the f16
   non-contiguous GEMV kernel: per-element bf16->float convert + FMA,
   sub-group xor reduction, same launch geometry (block_dims(1,1,WARP_SIZE)).
   Same perf CLASS as the f16 nc kernel that measured 0.483 ms on the
   [4,1,8192] shape; NOT DPAS; the PR body carries no perf numbers.
2. Dispatch branch-2 gate (master L5407 @ 4f0f9685: `!split && src0 F16 &&
   !contiguous(src0) && !transposed(src1) && src1->ne[1]==1 && ne[3]==1` ->
   ggml_sycl_mul_mat_vec_nc) extended with `|| src0->type == GGML_TYPE_BF16`
   — the exact branch the ple_conv1d case falls on (the issue's proposed fix
   direction 1, native bf16 vec kernel variant).
3. f16 nc kernel + launcher generalized to full stride indexing (stride0_x..
   stride3_x from nb[0..3]; old code assumed col-stride 1 and carried only
   nb[1]/nb[2]), and `GGML_ASSERT(!ggml_is_permuted(src0))` removed from
   vec_nc — this also fixes a latent assert-crash: branch 1 (p021) requires
   permuted(src1), so a permuted f16 src0 with non-permuted src1 previously
   reached vec_nc and tripped the assert. Index math is identical for
   stride0==1 (the ple_conv1d class) — behavior-preserving there.
4. channel_stride_y source changed nb11 -> nb12 (src1->nb[1] -> nb[2]):
   equivalent whenever ne11==1, which the vec_nc gate enforces — no behavior
   change on legal inputs.
5. Branches 1 (p021 permuted) and 3 (multi-batch) stay F16-only: the issue's
   BROADER bf16-GEMV class is only partially covered. Contiguous bf16 GEMV
   keeps the pre-existing DNNL fast path (master L3341: GGML_SYCL_DNNL &&
   GGML_SYCL_HAS_BF16 && enable_dnn && optimized-gemm && contiguous) — the
   PR does not touch it; complementary, not overlapping.

### Buildability on our stack

GGML_SYCL_HAS_BF16 is auto-defined by common.hpp L37-42 (@ master 4f0f9685):
`#if defined(__INTEL_LLVM_COMPILER) && __has_include(<sycl/ext/oneapi/
bfloat16.hpp>)`. No cmake/txt definition anywhere (code-search: 0 hits) — on
our icx 2026.1 builds the bf16 path is LIVE by default. The kernel's
sycl::ext::oneapi::bfloat16 exists in oneAPI 2026.1 dpct.

### Verdict (code-level)

The PR implements fix direction 1 for the MEASURED case (branch-2 vec_nc,
non-contiguous bf16 src0) with a stride-generalized kernel; expected perf
class = the f16 nc kernel (the recast experiment showed that class converts
to 7.0x E2E on VAL-APEX: 0.97 -> 6.82 t/s tg128). NOT yet verified on our
hardware — no host build/run as of this assessment. Residual risks: (a) the
f16 path is also touched (stride generalization + assert removal) — regression
surface; the author claims test-backend-ops MUL_MAT type_a=bf16.*/f16.* pass
on their machine; (b) branches 1/3 remain F16-only — do not over-claim "bf16
GEMV fixed" for contiguous/permuted/multi-batch shapes; (c) the kernel is
scalar-convert FMA — fine for the 64 KB case, unknown for larger
non-contiguous bf16 GEMV shapes.

### Verification lane (pending user decision)

- Build: pinned llama.cpp tree + PR head 19d9bfdf (cherry-pick or fork
  branch), stock flags (GGML_SYCL_F16=ON, GGML_NATIVE=ON); confirm
  GGML_SYCL_HAS_BF16 fires (icx -> expected yes).
- Correctness: the author's UT commands (test-backend-ops -b SYCL0 -o MUL_MAT
  -p "type_a=bf16.*" plus the f16.* pair) + the engine-slice determinism
  harness.
- Measured case: ~/models/Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3.gguf (present
  on host, confirmed 2026-12-15) with optime per-op timing: ple_conv1d bf16
  637 ms -> expect sub-ms class; A/B arms: PR-build+bf16 model vs pinned-
  build+recast-f16 model (the 7.0x reference) vs UD control.
- Window discipline: 5.45 is shared with the chunker worker again (2026-12-15
  user directive) — sibling ps-check + sibling_active stamps + three-way
  probe attribution per the standing protocol.
- Reply policy: UPSTREAM rules — any comment on #34322 needs user
  confirmation first; a reply carrying our measured verdict is stronger than
  a code-level ack (draft held until the decision).