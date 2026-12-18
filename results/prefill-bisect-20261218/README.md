# results/prefill-bisect-20261218/ — upstream prefill-gain commit-bisect: the engine-ab follow-up lane

**Record**: quantifying the +42.05% upstream SYCL prefill gain measured by the
engine-ab lane (engine tree 727.10 +/- 22.40 vs master-era e2dd959de 1032.88
+/- 3.20, same QUIET window, UD serving model) down to specific upstream
commits, testing cherry-pickability onto the engine tree, and delivering the
upstream-sync lever report + plan the engine-ab record asked for ("a commit-
bisect lane over the SYCL prefill changes would quantify the lever and feed
the engine tree's upstream-sync plan"). MEASURE + RECOMMEND ONLY — the serving
build was NOT switched; the serving tree's binaries/build dir were NOT
modified (verified: bench sha256 0a58d1fe... unchanged across the lane).

STATUS: **COMPLETE 2026-12-18** — verdict: the T1 XMX/GEMM series
(e07f2c6cb+6e782a1e6+399702005+ef7927ca1) is the prefill LEVER (+45.70%
pp512, +6.66% tg128 in-window, QUIET, -b2-clean); T2 QSA/topk cluster is
LEVER-class alone (+18.43%) but subsumed by T1 (full-tree e2dd ≈ T1 alone);
T3 not needed. Upstream-sync plan: cherry-pick the T1 series (~0 adaptation).
Serving NOT switched (bench sha 0a58d1fe... unchanged; final PID 304837,
/health ok). Three windows run (W1, W1b2, W2), all QUIET, total serving
downtime ~11 min vs the 45-min budget.

## 1. The range this lane bisects (base resolution)

- **B = `0570c970176489f4e89d9168822e1b0516a349d0`** — "docs : add kernel
  routing guidance to the Loom kernel style guide (#33569)" — the first
  NON-local commit in `git log gate-up-merge` AND the merge-base of
  gate-up-merge and e2dd959de (verified `git merge-base`).
  `git describe` = `b12992-1-g0570c9701` — RESOLVES the engine-ab record's
  "b12992-era" label (the engine tree's upstream-base build era).
- Target = `e2dd959dea2a65f86019e6e99ad0c593d58eded1` =
  `tags/b13258-151-ge2dd959de` ("sycl: bring scalar transpose to SYCL
  (#34236)") — resolves the "b13258-151" label.
- Range **B..e2dd959de = 416 commits**; **26 touch ggml/src/ggml-sycl/**
  (the bisect population; ranked lists in raw/investigation/:
  sycl_commits.txt, sycl_commits_numstat.txt, suspect_ranking.txt,
  sycl_topo_order.txt).

## 2. Method (per PRE-REGISTRATION.md, committed pre-data at e7f65a4)

- Suspect ranking inputs: message keywords, hot-path diff size within
  ggml-sycl, engine-local overlap (conflict surface), and FIRING analysis
  (does the path activate for Qwen4-35B-A3B-UD-IQ2_XXS at the anchor geometry,
  zero-config?).
- Dependency-closed stacks tested as units where `git merge-base --is-ancestor`
  shows the commits cannot be picked individually out of chain order (recorded
  deviation, pre-registered §3).
- Cherry-pick -x onto scratch worktrees of gate-up-merge (3fa2d131d), own
  build dirs, engine-flag replication (F16=ON verified per build — the
  silent-FP32 trap), llama-bench target only, nice -n 10 -j3 with the server
  UP; builds serialized against measurement windows (the sha256 probe is
  CPU-bound).
- Every window: engine baseline arm re-benched IN-WINDOW (same-window rule),
  trivial-kernel preflight, 2-consecutive-QUIET acquisition, 3-pre + 2-post
  probes per arm, sibling ps-stamps, honest class stamps.
- Verdict classes: LEVER (pp512 >= +10% vs in-window engine baseline, QUIET
  grade, tg128 within -5%) / SUB-LEVER (+5..+10%) / NOT-LEVER (< +5%) / MIXED
  (pp up, tg down > 5%) / BLOCKED (conflict beyond the 45-min-per-fileset
  adaptation budget — conflict detail + estimate required).

## 3. Per-unit results

### T1 — the XMX/GEMM series (4 commits) — VERDICT: **LEVER**

| field | value |
|---|---|
| commits | `e07f2c6cb` (XMX 1/4, #32728) -> `6e782a1e6` (XMX 2/4 complete type support, #32730) -> `399702005` (per-dpas-width device image split) -> `ef7927ca1` (grouped_gemm_core) |
| apply | e07f2c6cb clean; 6e782a1e6 conflict in `tests/test-backend-ops.cpp` ONLY (both HEAD hunks empty -> stripped markers, kept theirs verbatim; measurement-neutral: GGML_BUILD_TESTS=OFF); 399702005 clean; ef7927ca1 clean (pick-log: raw/t1-gemm-series/pick-log.txt) |
| tree | worktree `~/llama-eng-ab/t1-gemm-series` detached at 3fa2d131d, stack HEAD `a8dad79f9`; bench sha256 `9b6bddbb...`, libggml-sycl `a290665e...`, F16=ON verified, icpx Release banner (raw/t1-gemm-series/) |
| W1 base run | pp512 675.27 +/- 550.31 (**rel-sd 81.49% — DRIFT VIOLATOR**: rep-1 first-use JIT compile of the new kernel image; the known rep-1 class at extreme magnitude), tg128 46.56 +/- 0.68 (clean, +7.36% vs in-window engine 43.37) |
| W1b2 -b2 re-run | pp512 **1065.02 +/- 4.66** (rel-sd 0.44% — clean; JIT now cached at driver level -> the contamination was one-time-per-kernel-image), tg128 **46.90 +/- 0.58** |
| in-window engine baseline | W1: 700.13 +/- 18.36 / 43.37 +/- 0.49; W1b2: 730.99 +/- 18.62 / 43.97 +/- 0.48 (both QUIET, rel-sd <= 2.62%) |
| window class | W1 + W1b2 both QUIET (acquisition probes 3.58-3.60s; all arm probes 3.37-3.69s; siblings = idle qemu-ga/dockerd only; post-battery 3.47-3.52s) |
| **verdict** | **LEVER**: pp512 +45.70% vs in-window engine baseline (>= +10% threshold), tg128 +6.66% (guard is within -5%; T1 IMPROVES decode), both drift gates pass |

Mechanism (raw/investigation/step11-iq2-coverage.txt): the base ESIMD grouped
GEMM (`fused-gemm-esimd.cpp`) had format specializations for
q8_0/iq4_nl/iq4_xs/iq3_s/q4_K/q5_K/q6_K/q2_K but NOT for the IQ2_XXS/IQ2_XS
routed-expert formats; `6e782a1e6` adds `block_iq2_xxs`/`block_iq2_xs`/
`block_iq2_s`/`block_q2_0` specializations + GROUPED_GEMM_ESIMD_INSTANCE
registrations. The UD model's routed experts ARE IQ2_XXS gate/up + IQ2_XS
down (docs/MODEL.md) => prefill expert matmuls move from fallback paths onto
the XMX ESIMD grouped GEMM. `399702005` splits the device image per dpas
width (B50 = Xe2 = 16-wide; "each device's first MoE prefill compiles half
the kernels").

### T2 — the QSA/top-k cluster (3 commits) — IN FLIGHT

| field | value |
|---|---|
| commits | `fd214da4e` (top-k mask op) -> `d521ac526` (qwen4exp QSA row lists) -> `7dcd1aff8` (top_k_rows SYCL) |
| apply | all three conflicted (engine-local parallel implementations); resolutions recorded in raw/t2-qsa-topk/pick-log.txt: supports_op engine-strict case kept + upstream kernel adopted (fd214da4e); ops.cpp function block + dispatch entry reconstructed, duplicate saxpy line removed, internal-ops.cu took theirs (CUDA dead in this build), cparams kept engine block (d521ac526); CUSTOM supports_op case appended after engine TOP_K_MASK case, enclosing functions verified bool-returning (7dcd1aff8) |
| tree | worktree `~/llama-eng-ab/t2-qsa-topk` detached at 3fa2d131d, stack HEAD `70b23e7f3`; bench sha256 `68f04da9...`, F16=ON verified, icpx Release banner, 31-min build with ZERO compile errors (raw/t2-qsa-topk/) |
| W2 window | QUIET (acquisition 3.61-4.04s; arm probes 3.42-3.66s; siblings idle; serving down-interval subset of the 3m23s window total; restored PID 304837, /health ok, smoke ok) |
| results | engine baseline in-window: pp512 734.68 +/- 10.24 (1.39%) / tg128 44.31 +/- 0.91; **t2-qsa-topk: pp512 870.09 +/- 4.08 (rel-sd 0.47% — CLEAN, no first-use-JIT contamination this time) / tg128 45.61 +/- 0.46** |
| **verdict** | **LEVER-class on its own**: pp512 **+18.43%** vs in-window engine baseline (>= +10%), tg128 +2.93% (guard passes), drift gates pass. SUBSUMED by T1 for the sync plan — see §4 overlap inference. |

### T3 — residual stack — NOT NEEDED

T1 alone recovers the full upstream gain (+45.70% >= e2dd's in-window +44.64%
reference), so no residual remains to attribute (pre-reg T3 clause: decided
after T1/T2, from eligible residuals only — none exist for the prefill
metric). T2 tests completeness of the lever report (does the QSA/top-k
cluster add anything on top), not gap-closing.

## 4. Aggregate: what fraction of the +42% the units recover

**Recovery ledger (all in-window, QUIET, same-night):**

| reference | pp512 | vs engine baseline |
|---|---|---|
| engine baseline W1 | 700.13 +/- 18.36 | — |
| e2dd (full upstream tree) W1 | 1012.68 +/- 47.67 | **+44.64%** (reproduces engine-ab's +42.05% within window drift) |
| engine baseline W1b2 | 730.99 +/- 18.62 | — |
| **T1 series (4 commits) W1b2** | **1065.02 +/- 4.66** | **+45.70%** |
| engine baseline W2 | 734.68 +/- 10.24 | — |
| **T2 cluster (3 commits) W2** | **870.09 +/- 4.08** | **+18.43%** |

The T1 GEMM/XMX series alone recovers **>= 100%** of the upstream prefill
gain: +45.70% vs the in-window engine baseline, at or above e2dd's in-window
+44.64% reference (cross-window engine-baseline drift W1->W1b2 = +4.3%, so
the honest statement is "T1 recovers the full gain, on par with the full
upstream tree within window drift" — NOT "T1 beats e2dd"). The entire
+42.05% engine-ab finding is attributable to these four commits' class of
change: IQ2 format coverage in the ESIMD grouped GEMM + per-width device
images. Decode: T1 +6.66% tg128 (improvement), e2dd -18.65% tg128 (the
engine-ab decode regression reproduces in-window) — the prefill lever does
NOT require accepting the decode regression; the regression lives in other
commits of the range, not in T1.

**Overlap inference (T2 subsumed by T1)**: T2 alone = +18.43%, T1 alone =
+45.70%, but the FULL upstream tree (e2dd = T1 + T2 + the other 19 sycl
commits) = +44.64% ≈ T1 alone. Normalized ratios: e2dd/engine = 1.446 vs
T1/engine = 1.457 — within 1% of each other (cross-window engine-baseline
drift is +4.3%, measurement resolution ~±5%). Conclusion: the full-tree
prefill gain is bottlenecked at ~+45%; T2's marginal contribution ON TOP of
T1 is ≈ 0 within measurement resolution for this model+geometry. A T1+T2
combined stack would test this directly but is a 4th build unit — over the
pre-registered stack cap (T1/T2/T3 = 3) — so it is recorded as the
decisive remaining test for a future lane, not run here. The sync plan
(§5) therefore recommends T1-only; T2 is an optional follow-up.

## 5. Upstream-sync plan (the deliverable)

**Recommendation: cherry-pick the T1 series onto the engine tree (MEASURE +
RECOMMEND ONLY — this lane did NOT switch the serving build).**

1. Cherry-pick order (dependency-closed, as tested): `e07f2c6cb` ->
   `6e782a1e6` -> `399702005` -> `ef7927ca1`. All four applied to 3fa2d131d
   with ONE conflict (tests/test-backend-ops.cpp, HEAD-side-empty, resolution
   measurement-neutral under GGML_BUILD_TESTS=OFF). Adaptation cost: ~0 —
   the engine tree never touched the fused-gemm/layout/esimd files since the
   base (verified: clean pick surface).
2. Expected effect (measured, in-window): pp512 +45.7% (727-731 -> 1065),
   tg128 +6.7% (43.4-44.0 -> 46.9). The engine tree's prefill deficit vs
   upstream is fully closed by this series; no other range commit is needed
   for the prefill metric.
3. Risks / watch-items:
   - **First-use JIT cost**: the new kernel image compiles at the first MoE
     prefill after a build/switch (observed: rep-1 of a fresh binary carries
     the compile; the driver caches it process-to-process — the -b2 re-run
     was clean at rel-sd 0.44%). A serving restart absorbs this once; the
     anchor instrument's aggregate mean is contaminated if measured on the
     first run (this lane hit exactly that: W1 base run rel-sd 81.49%).
   - Engine-local divergence: the engine's INT2 DPAS expert path + local
     qwen4exp graph rewrites did NOT conflict with the series (different
     files), but a real migration should re-verify the expert-path interplay
     (the series changes how IQ2 experts execute during prefill).
   - The series is upstream-tested (#32728/#32730 landed upstream), not
     engine-tested — the engine tree's local commits around the MoE expert
     path are the residual risk surface.
4. What a real migration would require: the four cherry-picks (as tested,
   ~0 adaptation), a serving-window switch with the standard restore
   contract, and a re-baseline of the engine arm's pp/tg anchors (the
   historical bands 34.87-36.98 / 42-45 tg are pre-series; post-series
   expect ~46-47 tg / ~1065 pp on this model+geometry).
5. T2 (QSA/top-k cluster): **LEVER-class alone (+18.43% pp512 / +2.93%
   tg128, W2 QUIET) but SUBSUMED by T1** — the full upstream tree (e2dd,
   which contains T1+T2+19 others) measures +44.64% ≈ T1 alone (+45.70%),
   so T2's marginal contribution on top of T1 is ≈ 0 within measurement
   resolution for this model+geometry (§4 overlap inference). Recommendation:
   T2 stays OUT of the sync plan's critical path; it is an optional
   follow-up (a T1+T2 combined stack is the decisive test, deferred as a
   future lane — over this lane's pre-registered stack cap). If a future
   geometry/model shows a residual QSA-path bottleneck, T2's picks
   (fd214da4e+d521ac526+7dcd1aff8, conflict resolutions already worked out
   in raw/t2-qsa-topk/pick-log.txt) are the ready-made unit.

## 6. Anomalies + honest closes

- **Serving-tree misfire (recovered, no damage)**: the first T1 cherry-pick
  ran in the SERVING tree because `git worktree add` failed on the
  already-checked-out branch and the script continued. Fixed immediately:
  `cherry-pick --abort` + `reset --hard 3fa2d131d`; verified HEAD + bench
  sha256 (0a58d1fe...) + /health restored; incident recorded in
  raw/t1-gemm-series/pick-log-incident.txt. Lesson: lane worktrees are
  always `--detach`.
- **T1 first-use JIT contamination (handled per pre-reg)**: the W1 base run
  of the T1 arm printed pp512 675.27 +/- 550.31 (rel-sd 81.49%) — rep-1
  carried the first-use JIT compile of the new kernel image. Pre-registered
  violator handling: ONE -b2 re-run (W1b2), which replaced the base in the
  final set and came back clean (rel-sd 0.44%) — proving the compile cost is
  one-time-per-kernel-image and cached at the driver level. The contaminated
  W1 reading is kept in the record, NOT laundered. Refinement: the class is
  MAGNITUDE-dependent — T2's fresh kernel image showed NO first-use
  contamination (W2 first-run rel-sd 0.47%); only T1's large ESIMD grouped-
  GEMM image compile is expensive enough to contaminate the -r 3 aggregate.
- **e2dd decode regression reproduces**: e2dd tg128 -18.65% in-window
  (matches engine-ab's -22.02%) — context for the sync plan: the full
  upstream tree's prefill gain ships with a decode cost; the T1 series does
  not carry it.
- **parse-arms v1 regex bug** (expected ASCII "+/-", file has UTF-8 U+00B1;
  wrong group index) — caught by the RAW-line-dump discipline, fixed, both
  windows re-parsed machine-verified (raw/w1/parsed-summary.txt,
  raw/w1b2/parsed-summary.txt).

## 7. Artifacts

- Host: ~/upstream-reverify/prefill-bisect/ (investigation/,
  per-unit pick-logs + build logs, window trees w1/w2/..., stack stamps).
- Repo: this directory (README.md, PRE-REGISTRATION.md, raw/) + the
  docs/PLAN.md OUTCOME entry at EOF.
