# Upstream reply record - #34941 re-verification (B50, arthw's exact build)

Status: **POSTED 2026-12-18T06:23:37Z - comment 7832248039 <https://github.com/ggml-org/llama.cpp/issues/34941#issuecomment-7832248039>** - sign-off 'b' (posted WITHOUT the supplementary details block; block preserved in section 4). Read-back verified exact-match, author Mo1sture. (original posting gate:
explicit user confirmation on the final text before the comment posts; ONE
comment on the thread; extract VERBATIM between the DRAFT markers at posting
time with asserts - head-prefix check, footer-suffix check, ASCII-only -
never hand-type into the API call).

Lane: #34941 courtesy re-verification (user directive 2026-12-17/18: "the
upstream llama.cpp issue got another reply asking for a test. can we oblige?
feel free to bring down llama server."). Trigger: arthw comment 7796432443
(2026-12-17T05:40:20Z): "I test with latest master on B60. It's passed. Could
you try it?" + exact command + B60 table (pp512 580.66 +/- 3.45, tg128
63.85 +/- 0.20, build e2dd959de (13409), model 2-shard 25.11 GiB).

## 1. What was run (2026-12-18, host 5.45, all logs in ~/upstream-reverify/)

Run 1 (pipeline-upstream-reverify.sh, 03:58Z): cherry-pick of the fix
330962f16de2 onto serving tree 3fa2d131d (clean, = d388765dc); build failed
(cmake reconfigured WITHOUT setvars -> dnnl headers not found); EXIT-trap
restarted server (53s downtime).

Run 2 (pipeline-upstream-reverify-r2.sh, 04:16-04:21Z): setvars guard added.
- R1 (fix build d388765dc, arthw's EXACT command): rc=0,
  pp512 578.90 +/- 6.24, tg128 3.06 +/- 0.07 (R2-R1-exact-ngl99.log;
  "build: d388765dc (13017)").
- R2 ladder (-ngl 32/34/30/28 + -ot per_layer_token_embd=CPU): all rc=134,
  GGML_ASSERT(buf != NULL && "tensor buffer not set") in
  llama_model_loader::fill_composed_tensor at LOAD (R2-ngl*.log) - qwen4exp
  composed-tensor + -ot interaction on our Dec-era base; never reaches
  execution; NOT fix-related. Secondary observation.
- Restore: tree back to gate-up-merge @ 3fa2d131d; binaries byte-identical
  from orig-bin snapshot (Dec 16 05:01); server healthy.

Control (control-prefix-r1.sh, 04:25-04:31Z): PRE-FIX serving tree
(3fa2d131d), arthw's exact command: rc=0, pp512 508.25 +/- 31.24, tg128
3.05 +/- 0.13 ("build: 3fa2d131d (13016)", CONTROL-prefix-ngl99.log).
=> The conv2d-dw BF16 assert path is UNREACHABLE on our engine tree:
#34164 (ggml_conv_2d_dw_direct routing for the PLE conv) is ABSENT from the
branch history (only #33380 present); ggml_conv_2d_dw_direct exists as an
unused API declaration (ggml.h:2035); supports_op returns true
unconditionally for CONV_2D_DW (ggml-sycl.cpp:7659) - so no BF16-weighted
direct conv is ever built there. Consistent with the issue's First-Bad-Commit
attribution (exposure began with #34164, 2026-12-10). The cherry-picked fix
is DORMANT on our tree; the ~3 t/s decode there reflects the tree's own
PLE-conv fallback path (cf. #34391 body: rejection-alone fallback 42 -> 5.6
t/s on other hardware).

Run 3 - GOLD STANDARD (pipeline-e2dd.sh, 05:31-06:11Z): arthw's EXACT build,
our hardware.
- Worktree at e2dd959dea2a65f86019e6e99ad0c593d58eded1 (= his build; commit
  "sycl: bring scalar transpose to SYCL (#34236)", committer date
  2026-12-17T04:15:50Z; resolved on GitHub API at draft time).
- Configure: Release, -DGGML_SYCL=ON -DGGML_SYCL_F16=ON -DGGML_SYCL_DNN=ON
  -DGGML_SYCL_TARGET=INTEL -DGGML_NATIVE=ON -DGGML_CCACHE=ON (mirrors the
  serving build recipe, extracted from build-sycl/CMakeCache.txt), icx/icpx
  2026.1, configure_rc=0, "Using oneAPI Release SYCL compiler (icpx)".
- Build: llama-bench target only, nice -j3, 35.6 min WITH serving up
  (build_rc=0; e2dd-build.log).
- Exact command (06:07-06:10Z): rc=0, pp512 801.39 +/- 9.88, tg128
  32.53 +/- 0.65, stamp "build: e2dd959de (13409)" - IDENTICAL to arthw's
  stamp (E2DD-exact-ngl99.log).
- Decode arm -p 0 -n 128 -r 3: rc=0, tg128 32.05 +/- 1.75, same stamp
  (E2DD-decode-p0.log).
- Server auto-restarted: HEALTHY PID 240955 (06:11:28Z window).
- Windows: sibling stamps idle (qemu-ga + dockerd only) around every run;
  NO probe battery run tonight (pipeline gap - disclosed in the reply's
  details block; claims rest on rc + stamp match + tight sigma, not on
  absolute t/s).

Anomaly notes (for the record; the reply reports, does not explain away):
- pp512 801.39 (B50, e2dd build) > arthw's 580.66 (B60, same build):
  unexplained; absolute pp values are machine-context-dependent (his
  platform/2-shard copy vs our KVM guest/single-file copy). Reported as-is.
- tg128 32.53 (B50) vs 63.85 (B60): consistent with capacity - 24.89 GiB
  model > 17095M device memory (B50), while B60 (~25.4 GiB addressable for a
  "24GB" card; cf. our device table: 16GB -> 17095M = 2^30-byte reporting)
  holds the full 25.11 GiB copy; decode is host/device-traffic-bound when
  weights are partially host-resident, pp512 batch-amortizes it. Mechanism
  reading labeled as such in the reply.
- Engine-tree tg ~3.05 vs master tg 32.5 (same card/command): the engine
  tree's own PLE-conv fallback path (pre-#34164 graph form), NOT capacity.

## 2. The reply draft (post EXACTLY what sits between the markers)

<<<DRAFT-BEGIN
Tried it on an Intel Arc Pro B50 (16 GB) - it passes there too. Your exact
build ([e2dd959de](https://github.com/ggml-org/llama.cpp/commit/e2dd959dea2a65f86019e6e99ad0c593d58eded1),
our bench stamp matches yours to the digit: `build: e2dd959de (13409)`), your
exact command, same model: E2E completes with rc=0, and the decode-only arm
completes as well. The decode gap versus your B60 numbers is consistent with
a capacity effect of the 16 GB card rather than a fix-behavior difference.

| model                          |       size |     params | backend | ngl |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ------- | --: | --: | --------------: | -------------------: |
| qwen4exp 35B.A3B Q4_0          |  24.89 GiB |    55.52 B | SYCL    |  99 |   1 |           pp512 |        801.39 +/- 9.88 |
| qwen4exp 35B.A3B Q4_0          |  24.89 GiB |    55.52 B | SYCL    |  99 |   1 |           tg128 |         32.53 +/- 0.65 |

Decode-only arm (`-p 0 -n 128 -r 3`, same model/build): tg128 32.05 +/- 1.75
t/s, rc=0 - the decode-phase graph completes as well.

On capacity: the 24.89 GiB model exceeds the B50's device memory (17095M per
the bench device table), while a B60's larger memory can hold the full 25.11
GiB copy. Per-token decode becomes host/device traffic-bound when weights are
partially host-resident, while pp512 batches amortize that traffic - hence
tg128 reading about half of yours and pp512 unaffected. Our pp512 read is
higher than your B60 figure on the same build; absolute values are
machine-context-dependent, so both tables are reported as-is.

<details>
<summary>Setup and provenance</summary>

- Hardware: Intel Arc Pro B50 16 GB (device table: 17095M global, driver
  1.18.40196+15), xe/NEO 26.40.40196.15, Level Zero 1.34.0, oneAPI 2026.1,
  icx/icpx 2026.1; KVM guest, 3 vCPU / 15 GiB RAM, kernel 7.0.0-48-generic.
- Build: worktree at e2dd959dea2a65f86019e6e99ad0c593d58eded1 ("sycl: bring
  scalar transpose to SYCL (#34236)", committed 2026-12-17T04:15:50Z),
  CMAKE_BUILD_TYPE=Release, -DGGML_SYCL=ON -DGGML_SYCL_F16=ON
  -DGGML_SYCL_DNN=ON -DGGML_SYCL_TARGET=INTEL -DGGML_NATIVE=ON; built the
  llama-bench target only.
- Model: Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3, our single-file GGUF copy
  (24.89 GiB, Q4_0) versus your 2-shard copy (25.11 GiB) - same model
  family; both complete E2E.
- Command: exact replica of the one in your comment: `llama-bench -m MODEL
  -ngl 99 -fa 1 -p 512 -n 128 -r 3`, run 2026-12-18 06:07-06:10 UTC.
- Measurement hygiene: sibling-process stamps idle around every run (only
  qemu-ga + dockerd); no sha256 probe battery was run for this window, so
  the claims here rest on rc=0 + the matching build stamp + tight run
  sigmas, not on the absolute t/s values.

</details>

Thanks for the fix and the quick B60 re-test - this should serve as the
B50-side confirmation of the E2E re-verification the issue asked for, on a
second card. Happy to run additional arms on this hardware (the recast A/B,
other quants, longer decode) if useful.

---

_Written with Hermes_

DRAFT-END>>>

## 3. Compliance checklist (sign-off reviewer)

- [x] ASCII-only prose between markers (script-assert at posting; "+/-",
      "->" forms used; no em-dash/plus-minus/arrow/ellipsis chars)
- [x] two-sentence what+why lead (para 1: what was run + why the gap differs)
- [x] SHA-pinned links, verified at draft time (2026-12-18): commit
      e2dd959dea2a... resolved via API (200-equivalent: returned the commit);
      fix blob conv2d-dw.cpp@330962f16de2... = HTTP 200; issue #34941 open,
      1 comment (arthw's) at draft time
- [x] long content in <details> blocks (provenance + supplementary)
- [x] agent footer `_Written with Hermes_` as the LAST line
- [x] every measured number cited EXACTLY from ~/upstream-reverify/ logs
      (evidence map section 1; nothing paraphrased)
- [x] anomalies reported as-is, not explained away (pp512 > B60 noted;
      capacity mechanism labeled "consistent with", not proven)
- [x] window gap disclosed honestly (no probe battery; claims categorical)
- [x] ONE comment on the thread; no batch submissions; user sign-off gate
      honored (this doc's status flips only on explicit confirmation)
- [x] the issue's own First-Bad-Commit analysis cross-referenced rather
      than re-litigated; supplementary block is clearly scoped as context

Posting mechanics: extract the body verbatim between <<<DRAFT-BEGIN and
DRAFT-END>>> (assert: first line starts "Tried it on an Intel Arc Pro B50",
last non-empty line is "_Written with Hermes_", ASCII-only), POST via
GitHub API (token ~/.config/github_token, authenticated as Mo1sture) to
/repos/ggml-org/llama.cpp/issues/34941/comments, read-back verify (GET the
created comment, exact-match body), then: flip this doc's STATUS, append the
PLAN.md decision entry, and commit the lane record - same commit.
## 4. Appendix - supplementary block (removed at sign-off 'b', NOT posted)

<details>
<summary>Supplementary observation from our internal engine tree (context only)</summary>

Our serving engine tree (an upstream base predating the #34164 direct-conv
routing; the PLE conv is in its #33380-era form) runs the same command
cleanly BOTH pre-fix and post-fix ([330962f16de2](https://github.com/ggml-org/llama.cpp/commit/330962f16de2aa57a27a5a7ba391675f29841302)
cherry-picked cleanly onto it): pp512 508-579 t/s, tg128 ~3.05-3.06 t/s. On
that tree the conv2d-dw BF16 assert path is unreachable - #34164 is absent,
`ggml_conv_2d_dw_direct` is only an unused API declaration, and supports_op
accepts CONV_2D_DW unconditionally - and its ~3 t/s decode reflects that
tree's own PLE-conv fallback path, not the fix. This is consistent with the
issue's First-Bad-Commit attribution (crash exposure began with #34164,
merged 2026-12-10): trees without that routing never reach the assert,
trees with it needed the [bf16 kernel case](https://github.com/ggml-org/llama.cpp/blob/330962f16de2aa57a27a5a7ba391675f29841302/ggml/src/ggml-sycl/conv2d-dw.cpp#L170-L174).

</details>

