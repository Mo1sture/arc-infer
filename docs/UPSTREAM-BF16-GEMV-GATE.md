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

## DRAFT reply for ggml-org/llama.cpp#34322 (post-lane addendum, 2026-12-15)

STATUS: **POSTED 2026-12-16T00:06:10Z** — user sign-off "post it"; posted
verbatim between the markers below as ONE comment: id 7754113746,
https://github.com/ggml-org/llama.cpp/issues/34322#issuecomment-7754113746
— read-back exact-match verified (4692 chars, footer last). Prepared by the verification
lane 2026-12-15T23:2xZ from the measured record
(results/bf16-gemv-pr34671/, PR: Gitea admin/arc-infer #112). Post as a
comment on issue #34322, in the thread of arthw's 2026-12-14T08:11:05Z
comment. UPSTREAM compliance: ASCII-only prose, agent footer, SHA-pinned
permanent code links, two-sentence what+why lead, long content in
<details> blocks.

### Draft text (post exactly what sits between the markers)

<<<DRAFT-BEGIN

We built PR #34671 (head 19d9bfdf) on an Intel Arc Pro B50 (Intel xe driver,
oneAPI 2026.1, icx 2026.1) and ran the full verification battery: your
test-backend-ops commands, an E2E A/B on the issue's model
(Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3), a base-isolation arm, and an f16
regression control on a second model. Headline result: the fix is confirmed
real and safe at the op level -- your UT claim reproduces exactly and we
measure no f16 regression -- but the issue model still cannot complete an E2E
run on current master-era trees because of a separate, pre-existing bf16 gap
in conv2d-dw that this PR does not touch (numbers and links below).

Verified (fix real + safe at op level):

- UT on the PR build: 240/240 MUL_MAT type_a=bf16.* and 298/298
  type_a=f16.* PASS (0 FAIL); the PR-base tree gives the same counts, our
  older control tree 240/240 + 295/295. No correctness regression from the
  stride-generalized f16 kernel + assert removal.
- The bf16 nc kernel and the BF16 gate extension are live in the build:
  https://github.com/arthw/llama.cpp/blob/19d9bfdf177cab1739980ed95861aeca998ca485/ggml/src/ggml-sycl/ggml-sycl.cpp#L2474-L2511
  (kernel) and
  https://github.com/arthw/llama.cpp/blob/19d9bfdf177cab1739980ed95861aeca998ca485/ggml/src/ggml-sycl/ggml-sycl.cpp#L4205-L4213
  (gate), at PR head 19d9bfdf.
- f16 regression surface (UD-IQ2_XXS control, tg128): PR-head 26.14 +/- 2.72
  vs PR-base 26.45 +/- 3.54 t/s -- a -0.31 t/s delta, inside noise; no
  PR-attributable regression on the f16 vec_nc surface.

New finding (blocks E2E on the issue model, outside this PR's scope): the
model's bf16 blk.1.ple_conv1d.weight reaches the depthwise-conv kernel, whose
type assert accepts F32/F16 only --
https://github.com/ggml-org/llama.cpp/blob/467be7e230bcba3ba9464fd6b3e594b3c6ed1beb/ggml/src/ggml-sycl/conv2d-dw.cpp#L121-L123
at PR base 467be7e230 (byte-identical in the PR head). The assert aborts GGML
in BOTH phases on current trees: prefill (-p 512, test_prompt) and decode
(-p 0, at the first blk.1 conv op). Our A/B: PR-head and PR-base builds crash
identically (rc=134, same assert), so the gap is pre-existing at the PR base
and PR-neutral. Isolation proof: flipping only that tensor's type field
bf16->f16 (a 4-byte GGUF header edit, no data change) makes the SAME build +
model complete E2E cleanly (tg128 21.81 t/s, rc=0) -- the conv2d-dw bf16 gap
is the sole E2E blocker. The issue's original 637 ms non-contiguous bf16 GEMV
shape no longer appears as MUL_MAT in current trees (it is a conv op now), so
bf16 support in conv2d-dw (or a graph-level conversion for the ple_conv1d
class) is the remaining piece for the issue model's E2E path.

<details>
<summary>Measurement setup + per-arm data (click to expand)</summary>

- Host: KVM guest, Intel Arc Pro B50 (LZ 1.18.40196 / NEO 26.40.40196.15),
  kernel 7.0.0-48, 3 vCPU / 9.4 GB; shared with a sibling workload during
  part of the campaign.
- Builds: PR head 19d9bfdf (build gate PASS: GGML_SYCL_F16=ON,
  GGML_NATIVE=ON, icx 2026.1); PR base 467be7e230 (isolation); older control
  tree ec56d6506 (f16 control only).
- Bench command (all E2E arms): llama-bench -m MODEL -ngl 99 -fa 1 -p 512
  -n 128 -r 3.
- Window classes per arm (sha256-1GB probe battery, 3 pre + 2 post probes):
  B arms DEGRADED (probes 8.4-14.7 s vs the 5.2-6.2 s quiet band; rc=134
  crash rows), C/C2/E arms MARGINAL (7.4-11.8 s). No QUIET window was
  achievable (host contention + 26.7 GB model page-cache churn on a 9.4 GB
  guest); absolutes are depressed by the regime, while the crash-isolation
  and parity findings are categorical.
- Numbers (t/s, tg128 +/-): control tree 29.93 +/- 2.83, PR-head 26.14 +/-
  2.72, PR-base 26.45 +/- 3.54 (the control tree carries 27 engine-patch
  commits, hence its edge; the base-isolation arm separates PR delta from
  tree drift: PR delta = -0.31, inside noise). pp512: 550.64 +/- 85.75 /
  395.77 +/- 324.84 / 559.92 +/- 6.56 (PR-head prefill variance recorded
  as-is).
- Recast arm (PR build, recast-f16 model copy): pp512 535.78 +/- 112.89,
  tg128 21.81 +/- 3.82, rc=0.
- Optime per-op instrumentation (drain-based; 76 ops captured on the decode
  graph before the conv abort): the bf16 MUL_MAT ops present in the current
  graph are the contiguous fast path (98-185 us); first-occurrence ops are
  JIT-inflated and excluded from claims.
- Full record (commands, per-arm stamps, raw logs): internal lane record,
  available on request.
</details>

Caveat: absolute throughputs above are depressed-host numbers (shared host,
CPU contention; per-arm probe classes recorded). The fix-real/fix-safe and
crash-isolation findings do not depend on the absolutes.

_Written with Hermes_

DRAFT-END>>>

### Draft compliance checklist (for the sign-off reviewer)

- [x] ASCII-only prose (no em-dash / multiplication / arrow / ellipsis chars)
- [x] two-sentence what+why lead
- [x] SHA-pinned permanent links (fork head 19d9bfdf... for the PR file;
      ggml-org 467be7e230... for the conv2d-dw assert)
- [x] long content in <details> blocks
- [x] agent footer `_Written with Hermes_` as the last line
- [x] verdict carries numbers + window-class caveat (no laundering)
- [x] user sign-off ("post it", 2026-12-16) — posted verbatim, comment 7754113746
