# Upstream issue draft — conv2d-dw bf16 E2E blocker (ggml-sycl) — lane B1

Status: **DRAFT — NOT POSTED**

Sign-off gate: posting the issue requires explicit user sign-off on the final
text (UPSTREAM rules, binding per the arc-infer skill + the gate-doc precedent:
user confirmation before issue create; the repo is template-enforced,
blank_issues_enabled: false; no batch submissions). The postable unit is the
text between the DRAFT markers in §4 — extract it VERBATIM at posting time
(assert head-prefix + footer-suffix + ASCII-only at extraction; never
hand-type the body into the API call). The #34322 thread is cross-referenced
from the issue, NOT re-commented (the reply comment 7754113746 already
previews the finding; this issue is the dedicated follow-up record).

Lane: B1 (docs/ROADMAP-20261216.md §B) · dispatch: docs/PLAN.md decision log
2026-12-16 03:5xZ · worktree arc-infer-wt/upstream-conv-gap, branch
docs/upstream-conv2d-dw-gap. HOST-FREE lane: zero host access — every measured
number is cited from the committed records (results/bf16-gemv-pr34671/ README +
raw/, docs/UPSTREAM-BF16-GEMV-GATE.md); every upstream-state fact was verified
live against the GitHub API at draft time (2026-12-16T04:2x-04:3xZ).

## 1. Draft-time findings (2026-12-16) — READ BEFORE SIGN-OFF

### 1.1 The #34391 discovery (changes the issue's premise; verified live at draft time)

The mission framed the issue as "bf16 support is missing in conv2d-dw — here
is the E2E blocker". A draft-time duplicate scan of ggml-org/llama.cpp
(GitHub API, authenticated, 2026-12-16T04:2x-04:3xZ) found the SYCL-side fix
ALREADY LANDED:

- **PR #34391** "sycl: fix CONV_2D_DW crash for BF16 on SYCL" (user oalterg),
  created 2026-12-11T10:02:21Z, **MERGED 2026-12-14T17:09:28Z** (merge commit
  330962f16de2aa57a27a5a7ba391675f29841302). Its body explicitly names this
  model: "so does ggml-org's Qwen4-35B-A3B GGUF, whose
  `blk.1.ple_conv1d.weight` is BF16", and reports a B60 + Q4_K_M run: without
  the change the model aborts at the same assert; with it "the model runs with
  the direct depthwise conv on SYCL", BF16 matching F16 within noise. It also
  quantifies the naive alternative: supports_op-rejection alone would drop
  decode 42 -> 5.6 t/s (im2col + BF16 mul_mat fallback).
- The fix content (diff-verified at the merge commit): conv2d-dw.cpp gains a
  BF16 kernel case `conv2d_dw_sycl_launch<sycl::ext::oneapi::bfloat16>` under
  `#ifdef GGML_SYCL_HAS_BF16` (L170-L174 @ 330962f1), the type assert relaxes
  to input/dst F32 only (L135), and supports_op accepts a BF16 kernel with a
  layout-consistency check (ggml-sycl.cpp L7703-L7708 @ 330962f1).
- **Timeline vs the tested trees** (commit dates verified via API):
  - PR #34671 base 467be7e230 committed 2026-12-14T08:09:00Z
  - PR #34671 head 19d9bfdf committed 2026-12-14T16:27:05Z
  - #34391 merged 2026-12-14T17:09:26Z — **42 min AFTER the PR head, ~9 h
    after its base**. Both tested trees PREDATE the fix.
  - Byte-identity re-verified at draft time: conv2d-dw.cpp at 467be7e230 and
    at 19d9bfdf is the SAME git blob (8755a4c95f95, 170 lines, ZERO BF16
    occurrences); current master (96ffc6887ffc, 2026-12-16T04:18:30Z) carries
    the BF16 case. So the crash we measured on 2026-12-15 is real and
    pre-fix — the gap existed on those trees and was closed upstream 42 min
    after the PR-head commit (and before our campaign ran).
- Graph-change attribution (why the weight is a conv op now): **PR #34164**
  "qwen4exp: use ggml_conv_2d_dw_direct for the PLE conv" (jeffbolznv),
  MERGED 2026-12-10T05:41:41Z — the same day #34322 was filed (the 637 ms
  bf16 GEMV shape was measured 2026-12-08, pre-#34164). #34164 also added the
  bf16 CONV_2D_DW UT cases that #34391's body references. Earlier graph
  simplification: #33380 (ggerganov, merged 2026-12-01T07:26:04Z).
- Sibling backends: Vulkan bf16 conv_2d_dw #34476 MERGED 2026-12-13; CUDA
  equivalent #34367 still OPEN (created 2026-12-11) — the CUDA gap persists.
- Duplicate-scan result: NO existing ISSUE reports the conv2d-dw bf16 crash
  (is:issue + conv2d_dw + bf16 = 0 total; nearest hits are the PRs above +
  #34322 itself, the GEMV issue). The crash signature has no dedicated public
  record — a filing would not be a duplicate issue.

**Consequence for the draft**: an issue asking for bf16 support would be stale
at filing time. The honest artifact is a verification/status issue: the
E2E-level blocker evidence (which #34391 does NOT carry — its verification was
UT + a B60/Q4_K_M model run, not B50 E2E crash isolation), the #34322/#34671
connection (the GEMV fix's E2E confirmation was blocked by this gap), and the
residual ask (E2E re-verification on a post-#34391 tree — no post-fix E2E run
of this model is on record: the fix merged 2026-12-14T17:09Z, our campaign ran
2026-12-15 on the pre-fix trees; the recast proof shows the build otherwise
E2E-healthy, so a post-fix tree should complete).

### 1.2 Filing options (user decision at sign-off)

1. **Option A (RECOMMENDED): file the issue with the post-#34391 framing** —
   §4's draft text implements this: measured E2E blocker + isolation/recast/
   optime evidence + #34391 status (landed 42 min after the tested head) +
   E2E re-verification request/offer + the #34671 connection. Value: a
   dedicated upstream record of the E2E isolation evidence + thread
   cross-links + prompts the post-fix E2E re-run nobody has done yet. Risk:
   could be read as already-fixed; mitigated by the explicit status note +
   the re-verification ask (the issue asks for confirmation, not the fix).
2. **Option B: do not file.** Record the finding in the gate doc + roadmap
   only; the #34322 reply (comment 7754113746) already previews it. Zero
   duplicate-risk; cost: no dedicated home for the E2E evidence, the #34671
   E2E-verification story stays comment-only.
3. **Option C: narrower artifact instead** — a comment on #34671 (its E2E
   verification was blocked by conv2d-dw; fixed by #34391 after the PR base)
   or on #34391 (the E2E evidence + re-verification offer). Each is a
   separate user-gated submission (no batch submissions); #34322 itself stays
   comment-free per the mission.

### 1.3 Template-category determination (template-enforced repo)

Repo state fetched at draft time (2026-12-16): config.yml confirms
blank_issues_enabled: false; templates = 010-bug-compilation ("Compile bug: ",
compilation failures), 011-bug-results ("Bug (model use)", title prefix
"Eval bug: ", labels bug-unconfirmed + model-evaluation — "something goes
wrong when running a model (crashes, garbled outputs, etc.)"), 019-bug-misc
("Bug (misc.)", prefix "Misc. bug: ", label bug-unconfirmed — for things "not
covered by any of the above"), 020-enhancement, 030-research, 040-refactor.

**Determination: 011-bug-results** — the symptom is a crash during model
evaluation with a named model + quant (the template's own description), and
it matches the #34322 precedent in the same thread family. §4 mirrors the 011
field headings exactly: Name and Version / Operating systems / GGML backends /
Hardware / Models / Problem description & steps to reproduce / First Bad
Commit / Relevant log output (template log convention: <details> + console
fence). Labels (bug-unconfirmed + model-evaluation) are applied by triage,
not by the filer.

**Ambiguity note (per the mission's rule — present, don't guess)**:
019-bug-misc is the defensible alternative if the user prefers the "backend
capability gap / verification status" framing over the "model-eval crash"
framing; 019 lacks the Hardware/Models/Backends fields (a worse fit for a
hardware+model-specific crash report). Recommendation stands at 011; the
decision is the user's at sign-off. Note: the "Expected vs actual" section
the #34322 filing carried is NOT a current 011 field — expected/actual is
folded into the Problem description field here.

## 2. Evidence base (cited from committed records; nothing re-measured)

Host-free lane: every measured number below is cited from the committed
records; upstream-state facts were verified live against the GitHub API at
draft time (2026-12-16T04:2x-04:3xZ) and are marked [API].

| fact | value (exact) | source |
|---|---|---|
| assert text | `GGML_ASSERT((kernel->type == GGML_TYPE_F32 \|\| kernel->type == GGML_TYPE_F16) && input->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) failed` at conv2d-dw.cpp:123 (statement spans L122-L123 @ 467be7e230) | raw/B_prhead.log:68, raw/B2_prbase.log:68, raw/armD_optime_val.log:145; source verified [API] |
| crash rc + phases | rc=134 prefill (-p 512, test_prompt) AND decode (-p 0, after the blk.1 conv-state ops; 76 optime rows captured pre-crash; crashing op carries no timing line - abort skips the guard dtor) | README Arms B/B2/D; raw/index.csv rows B (DEGRADED 22:31:23-22:36:25Z), B2 (MARGINAL 22:42:33-22:46:58Z), armD |
| PR-neutral isolation | prhead 19d9bfdf and prbase 467be7e230 crash IDENTICALLY; conv2d-dw.cpp = SAME git blob 8755a4c95f95 (170 lines, 0 BF16 occurrences) at both SHAs; PR touches ggml-sycl.cpp only (+100/-18) | README Arm B findings; blob identity re-verified [API] at draft time |
| recast isolation | tensor #42/882 blk.1.ple_conv1d.weight BF16->F16, 4-byte GGUF header edit at file offset 10951211 (both types 2 B/elem, no data motion) -> SAME build + model rc=0: pp512 535.78 +/- 112.89, tg128 21.81 +/- 3.82 t/s (MARGINAL, probes 8.63-11.76 s, 23:09:10-23:11:36Z) = SOLE E2E blocker | raw/armE_recast.log:1, raw/armE_val_prrecast.log, raw/index.csv row E; README Arm E |
| optime per-op | bf16 MUL_MAT ops present in the current graph = contiguous fast path: blk.1.ple_value [2048,2048] 98 us, blk.1.ple_key [2048,8192] 185 us; first-occurrence JIT-inflated (blk.0.ssm_beta_alpha 4.11 s) excluded; the 637 ms non-contiguous bf16 GEMV shape does NOT appear as MUL_MAT (conv op now) | README Arm D; raw/armD_optime_val.log |
| UT (GEMV fix context) | PR build 240/240 bf16 + 298/298 f16 PASS; base tree identical counts; pinned control 240/240 + 295/295 | README Arm A; raw/armA_ut_*.log |
| f16 parity (GEMV fix context) | prhead 26.14 +/- 2.72 vs prbase 26.45 +/- 3.54 tg128 -> PR delta -0.31 t/s within noise; pinned 29.93 +/- 2.83 (+3.5 = engine-patch tree drift, isolated by the base arm) | README Arms C/C2 + Verdict |
| window caveat | NO QUIET per-arm stamps (best MARGINAL; B arms DEGRADED; probes 7.4-14.7 s vs 5.2-6.2 s quiet band); acquisition DEADLINE_PROCEED (44 probes 16:14-18:16Z); residual elevation attributed to page-cache churn (26.7G/11.9G model loads, 9.4G-RAM guest); verified negatives sibling=no / vmstat st=0 / si-so=0; findings categorical, not absolute-dependent | README "Window-quality caveat"; raw/window_class.txt, raw/probes.log |
| stack | icx/icpx 2026.1.1 (20260724), GGML_SYCL_F16=ON + GGML_NATIVE=ON (build gate PASS in CMakeCache; UT header confirms DNNL/F16/SUPPORT_XMX/GRAPH at runtime), kernel 7.0.0-48-generic, compute-runtime 26.40.40196.15-1~26.04~ppa1, Level Zero 1.34.0-1~26.04~ppa1, GPU LZ 1.18.40196+15 / NEO 26.40.40196.15, KVM guest Ubuntu 26.04, 3 vCPU / 9.4 GB | README "Stack pin" + "Build phase outcome" |
| bench command | `llama-bench -m MODEL -ngl 99 -fa 1 -p 512 -n 128 -r 3` (all E2E arms) | README "Bench campaign" |
| model + tensor | Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3 (~26.7 GB GGUF); blk.1.ple_conv1d.weight BF16 [4,1,8192] non-contiguous | README "Mission" ground truth; #34322 |
| GEMV ground truth (context) | 637 ms/call bf16 non-contiguous GEMV vs 0.483 ms f16 twin (1319x); recast precedent 0.97 -> 6.82 t/s (7.0x) on 2026-12-08 | gate doc + README ground truth |
| #34322 thread | filed 2026-12-10; verification reply POSTED 2026-12-16T00:06:10Z = comment 7754113746 (previews this finding) | gate doc STATUS header |
| #34391 (the fix) [API] | merged 2026-12-14T17:09:28Z, merge commit 330962f16de2aa57a27a5a7ba391675f29841302; created 2026-12-11T10:02:21Z; head 34d601697196, base 7bc939427c7b, user oalterg; body names "ggml-org's Qwen4-35B-A3B GGUF, whose blk.1.ple_conv1d.weight is BF16"; B60+Q4_K_M: aborts without, runs with the fix; supports_op-rejection-alone would drop decode 42 -> 5.6 t/s | API pulls/34391 + files at draft time |
| fix content [API] | conv2d-dw.cpp @ 330962f1: BF16 case L170-L174 (`conv2d_dw_sycl_launch<sycl::ext::oneapi::bfloat16>` under GGML_SYCL_HAS_BF16), relaxed assert L135 (input/dst F32); ggml-sycl.cpp @ 330962f1: supports_op BF16 kernel acceptance + layout check L7703-L7708 | API contents at draft time |
| tested-tree timeline [API] | 467be7e230 committed 2026-12-14T08:09:00Z; 19d9bfdf committed 2026-12-14T16:27:05Z; #34391 merged 17:09:26Z = 42 min after head, ~9 h after base; master HEAD 96ffc6887ffc 2026-12-16T04:18:30Z carries the BF16 case | API commits + contents at draft time |
| graph-change attribution [API] | #34164 "qwen4exp: use ggml_conv_2d_dw_direct for the PLE conv" merged 2026-12-10T05:41:41Z (jeffbolznv) - the PLE conv became CONV_2D_DW; #33380 "simplify the PLE conv graph" merged 2026-12-01T07:26:04Z (ggerganov) | API pulls at draft time |
| sibling backends [API] | Vulkan bf16 conv_2d_dw #34476 merged 2026-12-13T13:46:33Z (dosermen); CUDA #34367 OPEN (Tunzta, created 2026-12-11T03:16:05Z) | API pulls at draft time |
| dup scan [API] | is:issue conv2d_dw bf16 = 0 total; ple_conv1d mentions = #34322/#33940/#33685/#32036/#34164/#33380/#33190 - NO issue reports the conv2d-dw bf16 crash | API search at draft time |
| HAS_BF16 liveness | GGML_SYCL_HAS_BF16 auto-defined under icx (common.hpp L37-42 @ 4f0f9685; no cmake definition anywhere) -> the #34391 bf16 conv path is LIVE by default in icx builds; without the define, supports_op rejects BF16 kernels -> CPU fallback (no abort) | gate doc "Buildability"; #34391 body |

SHA-pinned permanent links used in the issue body (all HTTP-200 + content-
verified at draft time):
- assert at the tested base:
  `https://github.com/ggml-org/llama.cpp/blob/467be7e230bcba3ba9464fd6b3e594b3c6ed1beb/ggml/src/ggml-sycl/conv2d-dw.cpp#L121-L123`
- byte-identity at the PR head (arthw fork):
  `https://github.com/arthw/llama.cpp/blob/19d9bfdf177cab1739980ed95861aeca998ca485/ggml/src/ggml-sycl/conv2d-dw.cpp`
- the fix at the merge commit:
  `https://github.com/ggml-org/llama.cpp/blob/330962f16de2aa57a27a5a7ba391675f29841302/ggml/src/ggml-sycl/conv2d-dw.cpp#L170-L174`
  (+ `#L135` relaxed assert; + `ggml-sycl.cpp#L7703-L7708` supports_op)

## 3. Proposed issue title

Template 011 title prefix is "Eval bug: " (template-enforced; the prefix is
part of the title text when filing via the API).

    Eval bug: [SYCL] conv2d-dw bf16 kernel-type assert aborts E2E (rc=134) in
    prefill AND decode - Qwen4-35B-A3B ple_conv1d isolated as sole E2E blocker;
    #34391 kernel fix merged 42 min after the tested PR head - post-fix E2E
    re-verification requested

Alternative (shorter, drops the #34391 status from the title):

    Eval bug: [SYCL] bf16 ple_conv1d weight aborts the conv2d-dw F32/F16-only
    kernel assert - E2E crash in prefill and decode on Qwen4-35B-A3B (rc=134)

## 4. Draft issue text (post exactly what sits between the markers)

(stub — markers + body, mirroring the 011-bug-results template field headings)

## 5. Draft compliance checklist (for the sign-off reviewer)

(stub)