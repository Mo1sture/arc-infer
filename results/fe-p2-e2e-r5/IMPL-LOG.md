# F-EP2 E2E r5 — IMPL-LOG (lane-local)

D-numbering: continues the global D-series (fe-p2-design IMPL-LOG D1-D13;
F1-retry dispatch layers D14; r4 pre-registration/result D15/D16 in
results/fe-p2-e2e-r4/IMPL-LOG.md). This lane's log = this file.

## D17 — r5 PRE-REGISTRATION (committed BEFORE any r5 probe/arm data; 2026-12-11 ~18:3xZ)

### Mission (cite, never re-derive)

- PLAN.md USER INTERVIEW 2026-12-11 (14:5xZ, PR #83/master e39c8be) decision
  (2): **F-EP2 r4 RE-RUN with more control replicates** — resolve the ctrl-1
  sensitivity that made the +4.0% fragile; **flip the F-EP2 default ON ONLY
  on a robust >=+3% verdict-grade positive** (else it stays closed ~neutral,
  as §7 recorded).
- results/fe-p2-e2e-r4/ IMPL-LOG D15 (pre-registration form + gate deltas) +
  D16 (VERDICT-GRADE +4.0% result; ctrl-1 40.01 sensitivity note: sans
  ctrl-1 -> +1.5%).
- results/fe-p2-design/RESULTS.md §7 (ADOPTION HOLD) + PLAN.md §7-decision
  entry 07:0xZ (HOLD STANDS / ~neutral close; re-open condition (a) = this
  re-run).
- Sibling verdict-grade instrument (cite only; their record owns details):
  F1-r2 same-binary knob A/B -6.3% (PR #76, pair-3-carried; sans it ~-1.1%).
- r4's driver `scripts/fep2_e2e_r4.sh` (the merged tightened driver; gates +
  W0 anchor + per-arm probe pre/post + energy + re-run loop + rc semantics
  reused BYTE-IDENTICAL where marked) + wrapper model
  `scripts/r4_launch_when_clear.sh`.

### Why more control replicates (the crux, pre-stated)

r4's verdict-grade +3.96% was CARRIED by one low control arm (ctrl-1 40.01,
±2.62 dev, clean stamps, within gate — valid, not surgery-able). 3 control
replicates give each arm 1/3 leverage on ctrl_mean; dropping ctrl-1 moves the
ratio +3.96% -> +1.47%. r5 runs **5 control replicates** (1/5 leverage each)
AND pre-registers the one-at-a-time ctrl-exclusion sensitivity as the
direct anti-fragility check. A verdict that survives dropping ANY single
control is not single-arm-carried by construction.

### Instrument deltas vs scripts/fep2_e2e_r4.sh (pre-registered; `scripts/fep2_e2e_r5.sh`)

1. **Arm set 5+5 (11 arms)**: w0-ctrl anchor FIRST, then STRICT A-B
   alternation ctrl-1, treat-1, ctrl-2, treat-2, ctrl-3, treat-3, ctrl-4,
   treat-4, ctrl-5, treat-5 (ctrl leads each pair; alternation cancels
   time-drift across arms). r4 = 3+3 (7 arms). REPS=3 per arm unchanged.
2. **Flip gate + sensitivity (NEW; report-only — the lane reports the number,
   parent/user decides the flip)**:
   - primary ratio = mean(treat)/mean(ctrl) - 1 on the FINAL arm set (after
     -b2 replacements — replacement semantics identical to the main gate).
   - sensitivity table = ratio with EACH single ctrl arm excluded (one-at-a-
     time drop; 5 variants for r5) + treat-exclusion diagnostic.
   - **RECOMMEND-FLIP-ON iff: VERDICT-GRADE (r4 gates, unchanged) AND ratio
     >= +3.0% AND min one-at-a-time ctrl-exclusion ratio >= +3.0% (robust)**.
     Else **STAYS-OFF (~neutral/negative)** — a VALID outcome confirming §7.
   - w0 anchor < 34.9 t/s => window-SUSPECT caveat (r4 rule stands) AND the
     flip recommendation is capped at REPORT-ONLY (a suspect window cannot
     carry a product flip; user judgment, r2 precedent).
3. **Sibling mesh extended (dispatch mandate)**: sibling_check patterns now
   `[s]parse_fa_batch|[l]lama-server|[l]lama-bench|[k]nob_ab|[f]ep2|[i]matrix|
   [c]onvert|[q]uantize|[w]4|[r]un_t2r` with SELF-EXCLUSION (argv containing
   `e2e_r5`/`e2e-r5`/`r5_launch`/`r5_when` = this lane). archgate_check = D13
   form verbatim (kept as cheap empirical insurance). Per-arm stamps
   sibling_active + archgate_active pre/post UNCHANGED (arm_index.csv cols
   8-9; cols 1-7 gate-parsing byte-compatible — dry-run verified pre-launch).
   Overlap RECORDED, not auto-voiding; the 6.2 bar + class stamps decide.
4. **Treat-lib provenance: CLEAN REBUILD (task-sanctioned: "reuse r4's if
   still valid ... else rebuild")**:
   - r4's treat lib 78dd0353 (build-sycl/libggml-sycl.so.1) NO LONGER EXISTS
     on the host: the tree was rebuilt 2026-12-11 09:04Z (W4-era lane work)
     from a DIRTY working tree (fattn-sparse.cpp +363 / ggml-sycl.cpp +75
     uncommitted W4-impl changes; tree HEAD still b2f3b8b0d) — the current
     build-sycl/bin lib b8c25ded is NOT a clean F-EP2 product contrast (it
     carries W4-era kernel edits; the D11 attribution lesson forbids mixing).
   - Rebuild path: isolated `git worktree add --detach ~/arc-infer-fep2/r5-src
     b2f3b8b0d` (from ~/llama.cpp_mainline; the DIRTY mainline tree is NOT
     touched — the w4-adopt lane owns its state) + cmake build dir
     `~/arc-infer-fep2/r5-build`, flags mirrored 1:1 from
     build-sycl/CMakeCache.txt (Release; icx/icpx; GGML_SYCL=ON, DNN=ON,
     F16=ON, GRAPH=ON, HOST_MEM_FALLBACK=ON, SUPPORT_LEVEL_ZERO_API=ON,
     SUPPORT_XMX=ON, TARGET=INTEL; LLAMA_BUILD_UI=OFF, CONNECT=OFF,
     USE_PREBUILT_UI=ON, ALL_WARNINGS=ON, 3RD_PARTY=OFF, SERVER/TOOLS/TESTS/
     COMMON/APP/IS_DEV=ON, MTMD=OFF, USE_SYSTEM_GGML=OFF), target llama-bench
     only, `-j2` (polite: imatrix co-runs on the 3 dedicated vCPUs).
   - Compiled-default note (r4 D15 #6 carried): built lib = b2f3b8b0d form
     (compiled default 0 post-§7-amend); treat/w0 arms export
     **GGML_SYCL_FEP2=1 explicitly** (env DOMINATES the compiled default) =
     behaviorally identical to r4's treat arms. ctrl arm: pre-patch lib has
     NO knob reader (verified 0 hits, re-verified at record time) — env
     inert, left unset.
   - **Provenance verification gates (BEFORE any fire; mismatch => HALT, no
     campaign)**: (a) sha256 recorded for new llama-bench + new lib + ctrl
     bench + ctrl lib; (b) NEW llama-bench sha256 == 52d955d2... (r4's and
     control's — deterministic build expectation; the 09:04Z dirty-tree
     rebuild produced an identical bench sha, evidence the build is
     deterministic for unchanged TUs); (c) ctrl lib sha == 3d22ddd2...
     (unchanged control dir); (d) new lib contains >=1 `GGML_SYCL_FEP2`
     string, ctrl lib 0; (e) `ldd` of the new bench resolves
     libggml-sycl.so.1 INTO r5-build/bin (RUNPATH is absolute-baked at link
     time — verified on r4's binary) and the resolved lib's sha == the new
     build's lib sha.
5. **OUT**: `~/arc-infer-fep2/e2e-r5/` (fresh subdir; e2e/e2e-r1-void/
   e2e-r3/e2e-r4/f1-retry* never clobbered). Wrapper monitor
   `~/arc-infer-fep2/logs/e2e-r5-wrapper.log`.
6. **Self-scheduling wrapper** `scripts/r5_launch_when_clear.sh` (r4 wrapper
   model, NEUTRAL name): waits for sibling clear — **3 consecutive clear
   polls 60s apart** (stability requirement: the imatrix chain restarts
   segments on the spin pathology; a single clear reading must not fire the
   launch into a restart gap) — then execs the PRE-REGISTERED driver
   UNCHANGED. Bound `R5_WRAPPER_BOUND_MIN=720` (12h — generous per dispatch:
   imatrix ETA ~4-6h at ~6-7 min/window from at_42 toward the ~83-window
   total, restart risk included; the quality-axis tail watcher's own bound is
   16h). Pre-exec check: treat bench+lib must exist (else honest stamp +
   exit 2 — no mislabeled rc=4 from a missing build). Bound expiry => honest
   stamp file + exit 2 (NO r5 data; the watchdog re-dispatches).
7. **Driver hunt cap** `WAIT_MINUTES=180` (3h post-handoff — generous vs r4's
   90: the window is the bottleneck per dispatch; the cap bounds ONLY the
   no-opportunity case; acquisition fires at the FIRST clean pair). QUIET-
   ONLY acquisition, NO STABLE tier (r4 D15 delta #2 carried: a STABLE window
   can never satisfy all-arms-QUIET — r3 demonstrated the rc=3 pattern).

### Campaign parameters (pre-registered)

REPS=3, ARM_TIMEOUT=300 (r3/r4 precedent), QUIET_PROBE=6.2, GATE_TPS=15,
R3_TIGHT=1, POLL_S=60, WAIT_MINUTES=180, SIB_ARM_WAIT=300,
PREFLIGHT_SIB_WAIT=180, ARCHGATE_FRESH_MIN=10, FEP2_TREAT_ENV=1,
MODEL=~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf (verified
present 11.87 GB), TREE=~/llama.cpp_mainline (provenance source of truth;
HEAD b2f3b8b0d branch fep2-codebook-dot verified live 18:2xZ),
CTRL_DIR=~/arc-infer-fep2/control (lib 3d22ddd2 + bench 52d955d2 verified),
TREAT_DIR=~/arc-infer-fep2/r5-build/bin (clean rebuild — delta #4).

### Verdict rules (gates IDENTICAL to r4; flip gate new)

- **VERDICT-GRADE iff** EVERY arm (w0 + all ctrl/treat + any -b2
  replacements) probe-post <= 6.2s (ZERO MARGINAL tolerance) AND every
  control >= 15 t/s AND control-drift <= 10% AND window_class=QUIET.
- Violator handling (D12-carried budget): each violating arm re-run ONCE
  (label -b2; pre-registered replacement — the re-run REPLACES the base for
  gate computation; both samples on record; NOT arm surgery); budget max 2
  re-runs total; re-run also violating OR window lost => violation stands =>
  NOT-VERDICT-GRADE-ARM-BAND rc=3 (DEFER semantics).
- Smoke preflight (wedged-device history): trivial REAL kernel
  (`llama-bench -p 0 -n 8 -r 1 -ngl 99 -fa 1`, treat config +
  GGML_SYCL_FEP2=1, 240s cap) gated on sibling clear (bounded 180s; expiry =>
  rc=2 DEFER); fail => rc=4 DEVICE-SUSPECT. Enumeration alone is NOT
  sufficient.
- rc: 0 = campaign ran + gates evaluated (verdict either sign); 2 = DEFERRED
  (no clean opportunity within the cap — VALID outcome, retry open);
  3 = NOT-VERDICT-GRADE-ARM-BAND; 4 = DEVICE-SUSPECT.
- Window-class stamps: acquisition class in window_class.txt; PER-ARM
  class-post stamps are the campaign truth (acquisition stamps != campaign
  truth — the r1 lesson). Verdict is VOID when per-arm stamps show band
  excursions even though acquisition + arithmetic gates passed.
- **Honest DEFER semantics (dispatch)**: a dirty window NEVER fires — a
  degraded-window verdict is worthless (r2/r3 lessons). DEFER rc=2 is a VALID
  outcome; the watchdog re-dispatches.

### Pre-launch state observations (2026-12-11 18:19-18:27Z — recorded, NOT campaign data)

- **imatrix sibling ACTIVE**: llama-imatrix pid 385632 (chain_t2r resume from
  .at_41; .at_42 saved 18:25Z; quality-axis lane; tail watcher bounded 16h;
  load avg ~1.9-2.1 on 3 dedicated vCPUs). ETA ~4-6h (at_42 toward the ~83-
  window total at the observed ~6-7 min/window cadence; restart risk included).
- Window probes 18:27Z: 5.82 / 5.73 (QUIET-class readings WITH imatrix active
  — the 1-core imatrix load leaves the probe under the bar; recorded as
  state, NOT an acquisition: the sibling-clear rule (delta #3 + D15 form)
  requires the sibling CLEAR at both probe points, and imatrix is active).
- Host df: 50G free (90% used) — build dir ~0.6-2G expected; fine.
- Tree state: HEAD b2f3b8b0d (fep2-codebook-dot) + DIRTY fattn-sparse.cpp /
  ggml-sycl.cpp (W4-era uncommitted, +431/-7) + untracked out.txt — NOT
  touched by this lane (isolation via the r5-src worktree, delta #4).
- Provenance verified: bench 52d955d2 (both current locations), ctrl lib
  3d22ddd2; treat lib 78dd0353 GONE (superseded by the 09:04Z dirty-tree
  rebuild — b8c25ded current, contaminated) => rebuild path (delta #4).
- Gate-parser dry-run against r4's COMMITTED real logs: REQUIRED before
  launch (host-ops rule); reproduces r4's recorded +3.96% and the
  drop-ctrl-1 +1.47% sensitivity — committed as
  results/fe-p2-e2e-r5/evidence/dryrun-prelaunch.md BEFORE the wrapper fires.

### Sibling context (cite; their records own the details)

- imatrix quality-axis lane (branch quality-axis/imatrix-retry): the CURRENT
  window blocker; CPU-saturating; this lane waits it out (wrapper) — zero
  overlap intended; if overlap ever stamps an arm, it is recorded, and the
  6.2 bar + class stamps decide that arm's class.
- w4-adopt lane (branch sparse-fa/w4-adopt, host-free phase): no host procs
  expected; the [w]4 pattern covers it if it fires host work later.
- Zero-collision rule: this lane writes ONLY results/fe-p2-e2e-r5/ +
  scripts/{fep2_e2e_r5.sh,r5_launch_when_clear.sh,r5_build_treat.sh} + its
  own host scratch (~/arc-infer-fep2/{r5-src,r5-build,e2e-r5,logs/e2e-r5-*}).

### D17 addendum 1 — pre-launch mesh refinement + sibling state (2026-12-11 18:40Z)

- **Pattern refinement (both scripts, pre-data)**: bare `[c]onvert` REPLACED
  by `[r]un_convert`; `[l]lama-perplexity` ADDED; self-exclusion extended
  with `r5-build`/`r5_build`. WHY: the literal `[c]onvert` FALSE-POSITIVES on
  the imatrix lane's stuck launcher shells (pids 117932/123205 — argv carries
  the converter/t2r DIRECTORY path; children setsid-detached; demonstrated
  alive 18:40Z) — the wrapper would never see sibling clear => guaranteed
  DEFER (the skill's mesh-deadlock class; precedent: r4's bare-[fep2]
  directory-path false-positive). Intent preserved: run_convert workers match
  `[r]un_convert`; llama-imatrix matches `[i]matrix`; the orchestrator matches
  `[r]un_t2r`; quantize matches `[q]uantize`; the tail's post-marker eval
  matches `[l]lama-perplexity`. The `r5-build` self-exclusion: my own
  build/arm paths carry "arc-infer-fep2" => would self-match `[f]ep2`.
  (r5-src compile procs exist only DURING my build; the wrapper launches only
  after build verification by sequencing — no r5-src exclusion needed.)
- **Sibling state 18:40Z (patched logic)**: imatrix ACTIVE (orchestrator
  117933 persistent + segment llama-imatrix 394529 RESTARTED 18:37Z — the
  chain restarts segments frequently, which is exactly what the wrapper's
  3-consecutive-clear-polls stability gate is for; the persistent orchestrator
  anchors the clear condition — segment gaps never false-clear); w4-adopt lane
  HOST BUILD ACTIVE (395916 w4_adopt_build.sh + cmake --build
  llama.cpp_mainline/build-sycl, started 18:38Z — matches `[w]4`, a true
  sibling; the wrapper waits for it too — its verification arms would match
  `[l]lama-bench`/`[l]lama-server`); my r5 build IN PROGRESS (397944,
  ggml-base 4%, sharing ~/.ccache with the w4-adopt build — lock-safe).
  Wrapper clear condition = ALL of these done; probe gates arbitrate anything
  unpatterned (the 6.2 bar decides, overlap recorded).
- **Dry-run evidence COMMITTED (f655b11)**: the shipped gate+flip block
  (byte-identical extraction) reproduces r4's recorded verdict EXACTLY from
  r4's raw logs (+4.0% / drift 8.0% / drop-ctrl-1 +1.47% vs recorded +1.5%)
  AND the flip gate correctly REJECTS r4's fragile positive (robustness leg
  FAIL => STAYS-OFF) — the gate discriminates a robust ≥+3% from a
  single-arm-carried one, as designed. Regex validated against the "± dev"
  tail (leading-numeric second grep).

### D17 addendum 2 — transient self-match class (pre-launch, 18:47Z, observed live)

The patched mesh logic was tested against the LIVE host: the stuck-launcher
fix works (117932/123205 no longer match; my cmake 398912 excluded via
r5-build). Residual self-matches observed, all TRANSIENT (exist only DURING
my r5 build, which completes + verifies BEFORE the wrapper launches —
sequencing rule): (a) gmake procs carry the TARGET NAME in argv
(`gmake -f Makefile -j2 llama-bench`) => match [l]lama-bench (no path token
to exclude on); (b) icx/icpx compile procs carry r5-src SOURCE paths
(arc-infer-fep2/r5-src/...) => match [f]ep2 — now excluded via an added
`r5-src` self-exclusion token (belt-and-suspenders; (a) is accepted:
over-waiting is the safe direction, under-detection is the dangerous one,
and the wrapper is not running during my build by construction). At campaign
time the only self-matches possible are arm llama-bench procs (argv carries
r5-build/bin => excluded) and the driver/sampler (argv carries e2e_r5 =>
excluded) — r4 proved this class in production (all-arms no/no stamps).
Also observed: the w4-adopt lane's host build (395916 + cmake --build
build-sycl, started 18:38Z) COMPLETED within ~9 min (incremental; launcher
gone by 18:47Z) — its verification arms (if any) would match
[l]lama-server/[l]lama-bench and serialize the wrapper correctly. Current
sibling state: imatrix only (orchestrator 117933 + segment 394529).

### D17 addendum 3 — gate-(b) FAIL + pre-data instrument revision (2026-12-11 20:0xZ, BEFORE any arm fired)

- **Gate (b) FAILED as written**: the clean-rebuild llama-bench = **331c38ca**
  != 52d955d2 (r4's/control's). Pre-registered consequence honored: HALT —
  no campaign fired on the mismatch.
- **Diagnosis (read-only, recorded)**: identical codegen flags (both caches:
  CMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG, icpx/icx 2026.1 — the caches record
  the compiler differently, UNINITIALIZED=icpx vs absolute path, same binary);
  identical bench/common source TUs (untouched by the F-EP2 patch AND the W4
  edits — r4's bin_sha256 proved bench-TU invariance across the control and
  patched-tree builds: both 52d955d2); IDENTICAL SIZE (792584 bytes both);
  **357 differing bytes (0.045%)** = embedded build-path metadata + build-id
  class (each binary carries 1 embedded path string: its own build dir).
  Functional code identical; the sha delta is build-environment metadata from
  the isolated build dir — NOT a harness difference.
- **Instrument revision (pre-data — addendum-eligible; no arm/probe of r5
  taken yet)**: gate (b)'s INTENT is harness identity between the ctrl and
  treat arms — the property r4's proven A/B had (both arms 52d955d2, r4's
  bin_sha256.txt). Restore it STRICTLY: TREAT_DIR/llama-bench = a COPY of
  control/llama-bench (52d955d2, stable copy-source — not the sibling-owned
  build-sycl path); the new-build bench preserved as
  r5-build/bin/llama-bench.cleanbuild-331c38ca (provenance). Library side:
  the copied bench's baked RUNPATH points at the dirty tree's build-sycl/bin
  — so treat/w0/preflight arms PREPEND TREAT_DIR to LD_LIBRARY_PATH (env
  beats RUNPATH — the ctrl arm's production pattern) => the full CLEAN set
  in r5-build/bin resolves (ldd-verified: libggml-sycl/libggml-base/libllama
  all => r5-build/bin; resolved ggml-sycl sha == 6122ad92 == the clean
  build's). Driver patched at 3 sites (preflight, w0, treat); ctrl arm
  UNCHANGED (proven r2-r4 pattern).
- **Verification (all live, 20:0xZ)**: r5-build/bin/llama-bench sha ==
  52d955d2 ✓; r5-build/bin holds the FULL clean lib set (base/cpu/sycl/ggml/
  llama) ✓; ldd-with-env resolution ✓ (above); ctrl arm ldd-with-control-env
  resolves EVERY lib from control/ itself (control/ is a full self-consistent
  set — zero dirty-tree dependency; oneAPI runtime via the driver's ONEAPI_LD
  export) ✓; r5-src clean @ b2f3b8b0d ✓; knob strings: new lib FEP2=1 /
  SPARSE_FA_T=0 (no W4 contamination — the dirty tree's lib had SPARSE_FA_T=2)
  / ctrl lib FEP2=0 ✓.
- **Net A/B (cleaner than r4)**: byte-identical harness both arms; each arm's
  supporting set self-consistent (ctrl: control/ full set; treat: r5-build/bin
  full set); the contrast is EXACTLY libggml-sycl pre-patch (3d22ddd2) vs
  clean-patched b2f3b8b0d (6122ad92) + MTP-DV sync. r4 had cross-loaded
  supporting libs from the build tree; r5 does not.
- **Sibling note**: the w4-adopt lane's 18:38Z rebuild overwrote
  build-sycl/bin/libggml-sycl.so.1.2.0 => dcaecbee (W4-flipped build; its
  bench stays 52d955d2) — r5 uses NO artifact from build-sycl/bin (copy
  source = control/), so the overwrite is immaterial; recorded to head off
  provenance questions.
- Gates (a),(c),(d),(e) PASSED as pre-registered (sha records; ctrl lib
  3d22ddd2; knob strings; ldd/RUNPATH+resolved-lib-sha). Gate (b) satisfied
  by this revision's stronger form (identical bytes, not deterministic-
  expectation equality). CAMPAIGN CLEARS TO FIRE once the window does.
