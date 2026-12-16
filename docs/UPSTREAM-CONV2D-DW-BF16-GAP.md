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

(stub)

## 3. Proposed issue title

(stub)

## 4. Draft issue text (post exactly what sits between the markers)

(stub — markers + body, mirroring the 011-bug-results template field headings)

## 5. Draft compliance checklist (for the sign-off reviewer)

(stub)