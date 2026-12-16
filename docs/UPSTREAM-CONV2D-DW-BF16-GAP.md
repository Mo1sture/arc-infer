# Upstream issue draft — conv2d-dw bf16 E2E blocker (ggml-sycl) — lane B1

Status: **POSTED 2026-12-16 — issue #34941** (https://github.com/ggml-org/llama.cpp/issues/34941, created 2026-12-16T18:12:18Z).
User sign-off: "1 a" + "go with recs" delegation = option A + template 011-bug-results +
the §3 long title proposal (247 chars) + short footer as drafted; B2-lite DEFERRED per rec
(available later; would attach measured post-#34391 E2E evidence + complete the #34322/
#34671 E2E story). Verbatim between the §4 markers (12227 chars), ASCII asserted at
extraction, duplicate fingerprint pre-check clean, read-back exact-match verified.
DO-NOT-REPOST fingerprint: issue #34941 / title scan "conv2d-dw bf16".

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

Postable unit = everything between the markers below, VERBATIM (extraction-time
asserts: head-prefix + footer-suffix + ASCII-only; never hand-type the body
into the API call). Filing mechanics at sign-off: ONE issue create (no batch
submissions), title per §3 with the "Eval bug: " prefix included, body = the
extracted text, then read-back verification (GET the created issue, exact-match
the body) and flip this doc's STATUS + append the PLAN.md decision entry in the
same commit. Cross-references: #34322 (thread + comment 7754113746), #34671,
#34391, #34164, #34476, #34367 - the issue does NOT re-comment on #34322.

<<<DRAFT-BEGIN

bf16 weights of the ple_conv1d class ([4,1,8192], non-contiguous;
blk.1.ple_conv1d.weight of Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3) reach the SYCL
depthwise-conv path, whose kernel-type assert accepts F32/F16 only, and abort
GGML with rc=134 at that assert in BOTH prefill and decode - the model cannot
complete a single E2E run on the tested trees. The crash is the sole E2E
blocker for the #34322 issue model (PR #34671 and its base crash identically
at the same assert, while flipping only that tensor's type field bf16->f16
makes the same build complete E2E cleanly), and the kernel-side fix #34391
merged 42 minutes after the tested PR head - so no post-fix E2E run of this
model is on record yet, which is the ask at the bottom.

The assert is
[ggml/src/ggml-sycl/conv2d-dw.cpp#L121-L123](https://github.com/ggml-org/llama.cpp/blob/467be7e230bcba3ba9464fd6b3e594b3c6ed1beb/ggml/src/ggml-sycl/conv2d-dw.cpp#L121-L123)
at the tested base 467be7e230 (the runtime message cites line 123; the
statement spans lines 122-123): kernel type must be F32 or F16, input and dst
must be F32. A bf16 kernel weight trips it before any compute. In current
trees this weight is a CONV_2D_DW op (routed via ggml_conv_2d_dw_direct by
#34164), not a MUL_MAT - the 637 ms non-contiguous bf16 GEMV shape of the
original #34322 report no longer appears as MUL_MAT in the graph; per-op
instrumentation confirms the bf16 MUL_MAT ops that remain all run the
contiguous fast path (98-185 us), so the conv op is the blocker.

### Name and Version

- Built from source at two trees, both 2026-12-14: PR #34671 head
  19d9bfdf177cab1739980ed95861aeca998ca485 (committed 16:27:05Z) and PR #34671
  base 467be7e230bcba3ba9464fd6b3e594b3c6ed1beb (committed 08:09:00Z); both
  predate master 330962f16de2 (#34391, merged 17:09:26Z the same day)
- icx/icpx 2026.1.1 (20260724), CMAKE_BUILD_TYPE=Release, GGML_SYCL=ON,
  GGML_SYCL_F16=ON, GGML_NATIVE=ON (build gate verified in CMakeCache; the
  test-backend-ops header confirms GGML_SYCL_DNNL / F16 / SUPPORT_XMX / GRAPH
  = yes at runtime)
- GGML_SYCL_HAS_BF16 auto-defines under icx (common.hpp), so the SYCL bf16
  paths are live in these builds; conv2d-dw.cpp contains zero BF16 references
  at both tested SHAs (the same git blob at both - see isolation item 1)

### Operating systems

- Linux (Ubuntu 26.04, kernel 7.0.0-48-generic; KVM guest)

### GGML backends

- SYCL

### Hardware

- Intel Arc Pro B50 (16 GB), xe driver 1.18.40196+15 (Level Zero) /
  NEO 26.40.40196.15, compute-runtime 26.40.40196.15-1~26.04~ppa1,
  Level Zero 1.34.0-1~26.04~ppa1, oneAPI 2026.1; 3 vCPU / 9.4 GB guest at
  measurement time

### Models

- Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3 GGUF (~26.7 GB; available from the
  authors on request, as with #34322), carrying blk.1.ple_conv1d.weight as
  bf16 [4,1,8192] (tensor #42 of 882 in the file, non-contiguous)

### Problem description & steps to reproduce

Symptom: GGML_ASSERT at
[ggml/src/ggml-sycl/conv2d-dw.cpp#L121-L123](https://github.com/ggml-org/llama.cpp/blob/467be7e230bcba3ba9464fd6b3e594b3c6ed1beb/ggml/src/ggml-sycl/conv2d-dw.cpp#L121-L123)
(kernel type F32/F16 only; input and dst F32) aborts GGML with rc=134 when a
bf16 ple_conv1d-class weight reaches the depthwise-conv path. Both phases
abort on the tested trees:

- prefill: `llama-bench -m MODEL -ngl 99 -fa 1 -p 512 -n 128 -r 3` crashes
  during test_prompt compute (the pp512 phase, before any decode runs)
- decode: a `-p 0` run aborts at the same assert in the decode graph, right
  after the blk.1 conv-state ops (a per-op instrumented run captured 76 op
  timings before the crash; the crashing conv op carries no timing line
  because the abort skips the guard destructor)

Isolation evidence (one campaign, 2026-12-15, Intel Arc Pro B50):

1. PR-neutral / pre-existing: the PR-head 19d9bfdf and PR-base 467be7e230
   builds crash IDENTICALLY (rc=134, same assert). conv2d-dw.cpp is the same
   git blob at both SHAs (170 lines, zero BF16 references) -
   [the file at the PR head](https://github.com/arthw/llama.cpp/blob/19d9bfdf177cab1739980ed95861aeca998ca485/ggml/src/ggml-sycl/conv2d-dw.cpp)
   - and PR #34671 touches only ggml-sycl.cpp (+100/-18). The gap is
   pre-existing at the PR base and PR-neutral in both directions.
2. Sole-blocker proof: recasting only blk.1.ple_conv1d.weight's GGUF type
   field bf16->f16 (a 4-byte header edit at file offset 10951211; both types
   are 2 bytes/elem, so no data motion, no requantization) makes the SAME
   build + model complete E2E cleanly: rc=0, pp512 535.78 +/- 112.89 t/s,
   tg128 21.81 +/- 3.82 t/s. Same build, same model, only the tensor type
   differs: crash (bf16) vs clean run (f16). The conv2d-dw bf16 gap is the
   sole E2E blocker; the build is otherwise E2E-healthy on this model.
3. Per-op evidence: with drain-based per-op instrumentation
   (GGML_SYCL_OPTIME=1), the bf16 MUL_MAT ops present in the current graph
   all run the contiguous fast path (blk.1.ple_value [2048,2048] 98 us;
   blk.1.ple_key [2048,8192] 185 us; first-occurrence JIT-inflated ops
   excluded). The blocker is the conv op, not the GEMV/MUL_MAT surface - this
   gap is distinct from, and downstream of, the #34322 GEMV dispatch gap:
   after #34164 routed the PLE conv through CONV_2D_DW, the bf16 weight
   arrives at a kernel that is F32/F16-only.

Relation to #34322 / #34671: the #34671 GEMV fix was verified REAL+SAFE at op
level on this hardware (the author's UT claim reproduces: 240/240 MUL_MAT
type_a=bf16.* and 298/298 type_a=f16.* PASS on the PR build; the base tree
gives identical counts; the f16 regression surface is at parity: PR-head vs
PR-base tg128 delta -0.31 t/s, inside noise). The full measured verdict is in
the reply comment posted 2026-12-16T00:06:10Z on #34322 (comment 7754113746).
The E2E confirmation of that fix on the issue model is what this gap blocks -
this issue is the dedicated follow-up record.

Status note - the kernel-side fix landed after the tested trees: #34391
("sycl: fix CONV_2D_DW crash for BF16 on SYCL", merged 2026-12-14T17:09:28Z,
merge commit 330962f16de2) adds the bf16 kernel path
([conv2d-dw.cpp#L170-L174](https://github.com/ggml-org/llama.cpp/blob/330962f16de2aa57a27a5a7ba391675f29841302/ggml/src/ggml-sycl/conv2d-dw.cpp#L170-L174)),
relaxes the type assert to input/dst F32
([#L135](https://github.com/ggml-org/llama.cpp/blob/330962f16de2aa57a27a5a7ba391675f29841302/ggml/src/ggml-sycl/conv2d-dw.cpp#L135)),
and extends supports_op to accept a BF16 kernel with a layout-consistency
check ([ggml-sycl.cpp#L7703-L7708](https://github.com/ggml-org/llama.cpp/blob/330962f16de2aa57a27a5a7ba391675f29841302/ggml/src/ggml-sycl/ggml-sycl.cpp#L7703-L7708)).
Timeline: merged 42 minutes after the #34671 head commit (16:27:05Z) and
about 9 hours after its base (08:09:00Z); both tested trees predate it (the
identical conv2d-dw.cpp blob, zero BF16 references; current master carries the
bf16 case). #34391's own description names this model family ("ggml-org's
Qwen4-35B-A3B GGUF, whose blk.1.ple_conv1d.weight is BF16") and reports the
model running with the fix on an Arc Pro B60 (Q4_K_M), bf16 matching f16
within noise; without the kernel path, supports_op rejection alone would drop
decode from 42 to 5.6 t/s (im2col + bf16 mul_mat fallback).
GGML_SYCL_HAS_BF16 auto-defines under icx, so the bf16 conv path is live by
default in icx builds; without the define, supports_op rejects a bf16 kernel
and the op falls back to CPU (no abort).

The ask - E2E re-verification on a post-#34391 tree: no post-fix E2E run of
this model is on record yet (the fix merged 2026-12-14T17:09Z; our campaign
ran 2026-12-15 on the pre-fix trees). Given the recast proof (item 2) shows
the build otherwise E2E-healthy, a post-#34391 tree should complete E2E on the
bf16 model as-is; we would like that confirmed on record, and we can re-run on
B50 with the same harness (the -p 512 and -p 0 arms + the recast A/B) if a
maintainer wants the confirmation. Sibling-backend coverage for completeness:
Vulkan bf16 conv_2d_dw merged as #34476 (2026-12-13); the CUDA equivalent is
open as #34367.

Fix directions (direction, not prescription):

1. bf16 support in the conv2d-dw SYCL kernel path - landed as #34391 (this
   issue tracks its E2E confirmation, not the fix itself).
2. A graph-level conversion for the ple_conv1d weight class (load-time or
   graph-level bf16->f16 for this class) - the recast A/B proves an f16 weight
   class of the same shape completes E2E cleanly, so this remains a valid
   complement/alternative even with #34391 in tree.

### First Bad Commit

Not bisected - the mechanism is proven by the recast isolation + the
byte-identical kernel file at PR base/head. Attribution by change history: the
crash exposure for this model class began with #34164 ("qwen4exp: use
ggml_conv_2d_dw_direct for the PLE conv", merged 2026-12-10T05:41:41Z), which
routed the PLE conv through CONV_2D_DW while the SYCL kernel was F32/F16-only
- before that, the same bf16 weight ran as the (slow, non-crashing) MUL_MAT
GEMV path that #34322 originally reported. The F32/F16-only assert itself
predates #34164. The kernel-level gap was closed by #34391 (merged
2026-12-14T17:09:28Z).

### Relevant log output

<details>
<summary>Logs</summary>

```console
$ llama-bench -m Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3.gguf -ngl 99 -fa 1 -p 512 -n 128 -r 3
...
ggml/src/ggml-sycl/conv2d-dw.cpp:123: GGML_ASSERT((kernel->type == GGML_TYPE_F32 || kernel->type == GGML_TYPE_F16) && input->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) failed
... (rc=134; the IDENTICAL line from the PR-head 19d9bfdf and PR-base 467be7e230
 builds; the decode-only -p 0 run aborts at the same assert after the blk.1
 conv-state ops)

$ llama-bench -m <recast copy: only blk.1.ple_conv1d.weight type field BF16->F16> -ngl 99 -fa 1 -p 512 -n 128 -r 3
... pp512 535.78 +/- 112.89 t/s, tg128 21.81 +/- 3.82 t/s (rc=0)
```
</details>

<details>
<summary>Measurement setup, per-arm data, and caveats (click to expand)</summary>

- Host: KVM guest, Intel Arc Pro B50 (LZ 1.18.40196+15 / NEO 26.40.40196.15),
  kernel 7.0.0-48-generic, 3 vCPU / 9.4 GB; shared with a sibling workload
  during part of the campaign.
- Builds: PR head 19d9bfdf (build gate PASS: GGML_SYCL_F16=ON,
  GGML_NATIVE=ON, icx 2026.1) and PR base 467be7e230 (isolation); an older
  control tree served the f16 regression surface only.
- Bench command (all E2E arms): `llama-bench -m MODEL -ngl 99 -fa 1 -p 512
  -n 128 -r 3`; per-arm probe battery (3 pre + 2 post, sha256-1GB).
- Window classes per arm: crash arms DEGRADED (probes 10.5-14.7 s), recast and
  parity arms MARGINAL (7.4-11.8 s) vs the 5.2-6.2 s quiet band; no QUIET
  window was achievable (host contention + 26.7 GB model page-cache churn on a
  9.4 GB guest; verified negatives: no sibling processes, no host steal, no
  swap). The t/s absolutes are therefore depressed; the findings this issue
  rests on are categorical (crash-vs-clean isolation on one 4-byte type field,
  identical crash at base and head, UT correctness counts), not
  absolute-dependent.
- Recast arm detail: tensor #42/882 blk.1.ple_conv1d.weight, type field
  BF16->F16 at file offset 10951211; rc=0, pp512 535.78 +/- 112.89, tg128
  21.81 +/- 3.82 t/s (MARGINAL stamps, sibling=no).
- f16 regression surface (context for the #34671 verdict): PR-head 26.14 +/-
  2.72 vs PR-base 26.45 +/- 3.54 tg128 t/s (delta -0.31, inside noise); the
  older control tree read 29.93 +/- 2.83 (+3.5 = engine-patch tree drift,
  isolated by the base arm). pp512: PR-head 395.77 +/- 324.84 (high-variance
  prefill under this regime, recorded as-is), base 559.92 +/- 6.56.
- Optime caveats: first-occurrence ops are JIT-inflated (the first bf16
  MUL_MAT, blk.0.ssm_beta_alpha, reads 4.11 s - warmup, not steady state) and
  are excluded from claims; the instrument validated on 76 ops pre-crash.
- Full record (commands, per-arm stamps, raw logs, recast recipe): internal
  lane record, available on request.

</details>

Found during the #34322 fix-verification campaign (arc-infer, B50 engine
project); every number above is from real hardware runs on the stamped
environment, cited from the stamped lane record.

---

_Written with Hermes_

DRAFT-END>>>

## 5. Draft compliance checklist (for the sign-off reviewer)

UPSTREAM compliance rules (binding; recorded in the arc-infer skill + the
gate-doc precedent). Draft-time verification status:

- [x] template category determined + field headings mirrored: 011-bug-results
      ("Bug (model use)", title prefix "Eval bug: "); §4 uses the template's
      exact field headings (Name and Version / Operating systems / GGML
      backends / Hardware / Models / Problem description & steps to reproduce
      / First Bad Commit / Relevant log output) + the template's log
      convention (<details> + console fence); templates re-fetched at draft
      time (2026-12-16); labels applied by triage only. ALTERNATIVE on the
      table (presented, not guessed): 019-bug-misc - see §1.3.
- [x] ASCII-only prose between the markers (script-verified at draft time:
      zero non-ASCII chars; no em-dash / multiplication / arrow / ellipsis /
      plus-minus chars; "+/-", "->", "..." forms used). RE-VERIFY AT
      EXTRACTION TIME (the posting script must assert this again).
- [x] two-sentence what+why lead (first paragraph of the body; the mechanism
      paragraph follows, mirroring the #34322 filed precedent's structure)
- [x] SHA-pinned permanent code links, all HTTP-200 + content-verified at
      draft time: assert at 467be7e230...conv2d-dw.cpp#L121-L123; byte-identity
      at the arthw fork head 19d9bfdf...conv2d-dw.cpp; the fix at merge commit
      330962f1...conv2d-dw.cpp#L170-L174 + #L135 + ggml-sycl.cpp#L7703-L7708
- [x] long content in <details> blocks (logs field per template convention +
      measurement-setup/caveats block)
- [x] agent footer `_Written with Hermes_` as the LAST line (verified: last
      non-empty line between the markers). NOTE for the reviewer: the #34322
      issue used the extended variant "_Written with Hermes (AI agent;
      human-supervised; every number above is from real hardware runs on the
      stamped environment)_" (user-consolidated 2026-12-10); the posted #34322
      reply used the short form. The short form is drafted here per the
      mission's literal rule; swapping to the extended variant is a one-line
      edit if the reviewer prefers it.
- [x] every measured number cited EXACTLY from the committed records (§2
      evidence map; host-free lane - nothing re-measured); upstream-state
      facts verified live via the GitHub API at draft time ([API] marks)
- [x] window-class caveat carried honestly (no laundering: MARGINAL/DEGRADED
      stamps stated, absolutes flagged depressed, categorical findings
      separated from absolutes)
- [x] #34391 status cross-referenced (the issue is not stale at filing time:
      it asks for E2E re-verification on a post-fix tree, not for the fix)
- [x] no re-comment on #34322 (the issue cross-references the thread + comment
      7754113746; no batch submissions - ONE issue create, user-gated)
- [x] USER SIGN-OFF 2026-12-16 — answered ("1 a 2 whats rhe decision? go with recs? 3 rec"): (a) OPTION A FILE; (b) 011 (question asked in chat, executed at rec + explained); (c) long title; (d) short footer; B2-lite DEFER. POSTED as issue #34941.
      (a) filing option A/B/C (§1.2; recommendation: A - file the drafted
          issue with the post-#34391 framing);
      (b) template category 011 (recommended) vs 019 (§1.3);
      (c) title choice (§3: long status-carrying vs short);
      (d) footer variant (short as drafted vs extended as in #34322).
      On sign-off: extract the body verbatim between the markers (assert
      ASCII + footer-last at extraction), create ONE issue via the GitHub API
      (token: ~/.config/github_token, authenticated as Mo1sture), read-back
      verify (GET the created issue, exact-match body + title), flip this
      doc's STATUS to POSTED with the issue URL, and append the PLAN.md
      decision-log entry in the SAME commit (gate-doc posting-mechanics
      precedent).

Posting mechanics note (for whoever executes the sign-off): the postable unit
is ONLY the text between <<<DRAFT-BEGIN and DRAFT-END>>> - never hand-type or
re-wrap the body into the API call; the title carries the "Eval bug: " prefix
as literal text (template-enforced repos do not auto-prefix API filings).