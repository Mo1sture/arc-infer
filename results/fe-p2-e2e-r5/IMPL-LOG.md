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

### D17 addendum 4 — GPU device wedge 18:47Z: campaign READY, DEVICE-BLOCKED; wrapper GPU-gated + launched (2026-12-11 20:0x-20:1xZ)

- **Incident (cite: results/sparse-fa-w4-adopt/README.md §INCIDENT, sibling
  lane's branch sparse-fa/w4-adopt @ cab7cf4 — their record owns the forensics;
  zero-collision rule)**: 18:46:55Z first dmesg symptom (engine-class WARN) ->
  18:47:17Z `Xe has declared device 0000:01:00.0 as wedged` (timed-out job
  NOT STARTED, "in no process [-1]") during the w4-adopt P0 server's
  load_model — BEFORE any FA dispatch — after ~8.5h guest-GPU idle under
  heavy CPU contention (load 3-4/3 cores: imatrix + r5 build + their build).
  Their bounded attribution: driver/GuC-level GT0 stall class, NOT a
  user-kernel fault; the W4 flip mechanistically innocent. Server 402415
  entered D-state (dma_fence_default_wait) and never recovered.
- **Independent verification (this lane, 20:02-20:06Z)**: sycl-ls lists
  opencl:cpu ONLY (no Level Zero platform); /dev/dri = card0 only (NO
  renderD128; dir mtime 18:59Z = the unbind removing the render node);
  device 0000:01:00.0 UNBOUND (no driver symlink) with the removal stuck —
  zombie state. D-state chain verified by kernel stacks: 408113 tee-unbind
  (18:59:03; stack ttm_bo_evict_first <- xe_bo_pci_dev_remove_all <-
  xe_pci_remove — eviction waits on the fence-pinned BO), 408287 sh-echo
  (18:59:32; device_release_driver_internal — queued on the device mutex),
  410155 tee-bind (19:03:18; same mutex), 402415 llama-server (the fence
  waiter). CIRCULAR deadlock confirmed: unbind/DRM release waits on the
  open fd of the D-state server; the server waits on a fence only device
  recovery can signal; the recovery path is the stuck unbind. Guest-side
  levers EXHAUSTED (w4-adopt record + 2026-12-08 precedent): D-state
  unkillable, unbind/bind blocked, PCI FLR documented-insufficient for this
  wedge class, reboot -ff a coin-flip (documented wedge precedent).
  **Recovery = (A) host-side QEMU power cycle / VM restart — a user/parent
  action (their words: "above a child lane's pay grade"); their recommendation
  (A) + on-recovery discipline: rebind check + trivial-kernel preflight
  BEFORE any campaign relaunch.**
- **My lane's smoke test (20:05Z) hit the dead device**: "can not find
  preferred GPU platform" — and the r4-CONFIG control test failed IDENTICALLY
  (=> device state, not the r5 instrument). No campaign arm fired; the
  pre-registered rc=4 DEVICE-SUSPECT class exists for exactly this, but the
  lane never reached preflight (wrapper not yet launched at the time).
- **Attribution footnote (honest, no action impact)**: the w4-adopt record
  attributes the 18:59:03Z unbind to "the F-EP2-r5 lane's detached recovery
  script". This lane's provable timeline excludes it (build launched 18:39Z;
  NO r5 recovery script of this lane exists on the host — verified:
  ~/arc-infer-fep2/ holds only this lane's 18:39+ artifacts; sudo journal
  18:56-18:57 = dmesg reads only). Candidates: a prior r5 dispatch's one-shot
  command that left zero durable state (the child-death history class), or
  sibling-lane inference (r5 = the other GPU lane). Recorded, not laundered;
  the deadlock/recovery facts and decisions are identical either way. The
  D-state chain + server 402415 are unkillable from inside and die with any
  device recovery / VM restart (their stamp) — listed as a cleanup item for
  whoever executes recovery (A).
- **Instrument revision (pre-data, addendum-eligible)**: wrapper clear
  condition now ALSO requires /dev/dri/renderD128 PRESENT (GPU-health gate —
  prevents burning the exec on an obviously-dead device when siblings clear
  first; the AUTHORITATIVE device gate remains the driver's preflight trivial
  kernel per the wedged-device discipline). Both conditions stamped every
  poll; bound expiry records WHICH condition was unmet.
- **imatrix sibling state (20:06Z stamp)**: CHURNING — orchestrator 117933
  persistent; segment llama-imatrix 427771 (started 19:48Z, Rl, CPU 123%,
  4 threads momentarily D in folio_wait = memory pressure); NO new checkpoint
  since at_42 (18:25Z) — the w4-adopt record stamped imatrix STOPPED once
  (18:54-19:05Z, "not by this lane", attribution open: memory pressure
  plausible, resume lever --in-file at_42 recorded in the quality-axis
  record). Their ETA is the pacing item; the wrapper waits on the persistent
  orchestrator (segment restarts never false-clear).
- **Lane state: READY + DEVICE-BLOCKED. Verdict PENDING.** Ready = D17
  pre-registration + 4 addenda, clean-rebuild artifacts verified (addendum 3:
  harness-identical 52d955d2 bench both arms; clean lib 6122ad92 @ b2f3b8b0d;
  ldd-verified resolution; ctrl set 3d22ddd2 self-consistent), gate+flip
  parser dry-run-verified against r4's real logs, wrapper+driver deployed.
  Blocked = device wedge (recovery (A) pending user/parent) + imatrix churn.
  Wrapper launched detached 20:1xZ (12h bound): fires the driver when
  sibling-clear x3 AND renderD128 present; preflight re-verifies the device
  (honest rc=4 if still wedged at fire time); campaign ~15 min once fired.
- **Relaunch recipe after ANY VM restart/power cycle** (the wrapper dies with
  the VM; artifacts persist on disk): (1) rebind check —
  `ls /sys/bus/pci/drivers/xe/` shows 0000:01:00.0 + `ls /dev/dri/` shows
  renderD128; (2) relaunch — `cd ~/arc-infer-fep2 && timeout 25 ssh
  ubuntuai@gpu-host 'setsid nohup bash ./r5_launch_when_clear.sh
  >logs/e2e-r5-wrapper-launch.log 2>&1 </dev/null & echo PID=$!'` + verify in
  a separate ssh call; (3) the driver's preflight trivial-kernel is the
  device gate before any arm fires.

### D17 addendum 5 — host power cycle EXECUTED (recovery (A)); GPU recovered; imatrix lane RESUMED 20:17Z; wrapper WAITING (20:13:33Z launch)

- **Power cycle**: the host was power-cycled/VM-restarted between 20:06Z and
  20:11Z (kernel uptime ~37s at the 20:12:45Z check; /dev/dri recreated 20:11Z
  with card0+card1+renderD128; dmesg = fresh boot) — recovery option (A) from
  the w4-adopt incident record, executed above the lane (user/parent). The
  D-state deadlock chain (402415/408113/408287/410155) died with the VM as
  their record predicted (0 D-tasks at 20:12:45Z; the unbind-attribution
  footnote above is moot for recovery purposes).
- **Recovery verified (20:13:20Z)**: rebind check PASS (0000:01:00.0 bound in
  /sys/bus/pci/drivers/xe/); sycl-ls enumerates level_zero:gpu + Arc Pro B50
  (20.1.0) + opencl gpu; r5 artifacts intact across the restart (bench
  52d955d2 + clean lib 6122ad92 + scripts present — disk persists); df 49G;
  probe 5.29s QUIET-class at 20:13:20Z. The authoritative device gate remains
  the driver's preflight trivial kernel (wedged-device discipline) — it runs
  at fire time, not before.
- **Wrapper relaunch**: the 20:10Z detached launch attempt died in the ssh
  teardown race (0-byte launch log, never reached the first wlog — the
  foreground test at 20:12:12 proved the script itself healthy; host file
  sha 784e57b4 == local). Relaunched 20:13:33Z with `setsid --fork` (the
  robust detach variant) — pid 3024, verified alive + logging. Monitor log
  truncated first (the 20:12:12 foreground-diagnostic lines were not a
  launch record).
- **The window was briefly open, then the imatrix lane resumed**: first clear
  reading 20:13:33Z; a transient python3 sibling (3779) reset the count at
  20:14:33Z; the count re-accumulated (1/3 at 20:16:33Z) and was then reset
  by **pid 5060 = run_t2r_imatrix.py (started 20:17:17Z, ppid=1 — the
  quality-axis lane RESUMED post-reboot from the at_42 checkpoint, its
  recorded resume lever) + its segment llama-imatrix 5533**. The wrapper now
  waits on the persistent orchestrator (correct serialization: the task
  brief's original contention statement holds — imatrix was always the
  pacing sibling; the power cycle killed it mid-wait and its owner resumed
  it ~6 min after recovery).
- **Expected timeline**: imatrix resume ~41 windows from at_42 at the
  observed ~6-7 min/window cadence => completion ~00:30-01:00Z (churn risk
  noted — the pre-reboot run checkpointed at 18:25Z then stalled; the
  post-reboot cadence is the owner's to reconcile). Wrapper fires ~3 min
  after the orchestrator exits (3 consecutive clear polls + GPU gate + build
  artifacts) => preflight => hunt (QUIET-only, 2-consecutive <=6.2 + sibling
  clear at both points) => 11 arms ~12-18 min => verdict ~01:00-02:00Z —
  inside the wrapper's 12h bound (expiry ~08:13Z, honest stamp + watchdog
  re-dispatch if exceeded).
- **Contention note (cross-lane)**: the w4-adopt lane will also want its
  verification re-run post-recovery (their record: "re-runnable in one
  command"); if it fires while imatrix runs or while r5's campaign is in
  flight, the sibling mesh stamps the overlap and the 6.2 bar + class stamps
  decide each arm (co-scheduling doctrine — recorded, not auto-voiding). r5
  holds NO host claim beyond its own wrapper/driver processes.
- **Lane state: WAITING (wrapper armed, all artifacts verified, verdict
  PENDING the imatrix completion + a clean probe pair). PR opened in this
  state; verdict commits amend it before the parent's merge.**

### D17 addendum 6 — WAIT-STATE timeline + handoff state + the two scheduling options (2026-12-11 21:15Z)

- **Wait timeline (wrapper pid 3024, launched 20:13:33Z, bound expiry ~08:13Z)**:
  first clear reading 20:13:33Z (post-recovery); transient sibling 3779 reset
  the count 20:14:33Z; re-accumulated 1/3 at 20:16:33Z; **imatrix lane
  RESUMED 20:17:17Z** (orchestrator 5060 ppid=1 + segment rotation
  5533->17566-class churn, absorbed by design — the persistent orchestrator
  anchors the clear condition) => the wrapper waits on 5060 (stamped every
  poll; gpu_node=ok throughout).
- **imatrix checkpoint cadence since resume**: at_43 20:22:45, at_44
  20:42:45 (20m), at_45 20:49:24 (6.7m), at_46 21:06:20 (17m) — irregular
  6.7-20m/window (the pre-reboot run showed the same 6-18m irregularity).
  Rolling mean ~14.6m/window; ~36-37 windows remain (at_46 toward the ~83
  total) => **ETA range ~01:30Z (fast-patch phase) to ~09:30Z (slowest),
  median-class ~05:00-06:00Z**. The wrapper's 12h bound covers the slow case
  to ~08:13Z; beyond that => honest expiry stamp + watchdog re-dispatch (the
  task's pre-registered semantics; relaunch recipe = addendum 4).
- **Window probes during the wait**: 20:13:20Z 5.29 QUIET (post-recovery,
  pre-imatrix-resume); 20:40:16Z 9.69 DEGRADED-class and 20:48:55Z 9.67
  (imatrix active — its load phases push the floor above the bar; the
  18:27Z precedent of 5.73-5.82 QUIET-with-imatrix shows the floor oscillates
  around 6.2). Consequence: even after imatrix exits, the driver's QUIET-only
  hunt may need several clean pairs before acquisition (its 180-min cap
  covers; honest rc=2 DEFER if no clean pair ever — the r2/r3 lesson: never
  fire dirty).
- **Handoff state (this commit)**: lane state = WAITING, everything armed and
  durable: wrapper armed on the host; driver + clean-rebuild instrument
  verified (addendum 3); gate+flip parser dry-run-verified (evidence/); PR #85
  open in this state (verdict commits amend before the parent's merge); this
  IMPL-LOG is the complete instrument context for any continuation
  (pre-registration ceremony + evidence conventions + relaunch/cleanup
  recipes). No r5 campaign data exists yet — no arm fired, nothing to void.
- **The two scheduling options (parent/user decision — presented, not
  auto-fired, per the imatrix-vs-W4-impl sequencing precedent)**:
  (a) DEFAULT/armed — let the wrapper wait: imatrix continues and closes its
  own verdict (interview decision (4)); r5 fires ~3 min after the orchestrator
  exits (ETA-class ~06:00Z, inside the bound); zero coordination cost; the
  verdict lands late-night or the watchdog re-dispatches a continuation.
  (b) ACCELERATE — pause the imatrix lane now (its checkpoints are durable:
  resume lever --in-file at_46-class recorded in the quality-axis record; the
  chain is idempotent): the wrapper's next 3 clear polls (~3 min) fire r5,
  the campaign runs ~15-20 min => verdict TONIGHT (~22:00Z), then imatrix
  resumes. Cost: imatrix's own mission stalls for the campaign window + the
  pause/resume coordination. Note (b) does NOT violate any r5 pre-registration
  (the wrapper's wait is on sibling state, which the pause changes honestly).
  r5's recommendation: (a) unless the parent/user wants tonight's number —
  the instrument is identical either way and the gates are unchanged.
- **Cleanup recipe (post-verdict)**: copy the host evidence tree
  (~/arc-infer-fep2/e2e-r5/) into results/fe-p2-e2e-r5/evidence/host-tree/
  (the committed copy IS the record — r4 precedent); then deletable: the host
  e2e-r5 tree + wrapper logs (after the sha recording) and the r5-src worktree
  (`git -C ~/llama.cpp_mainline worktree remove ~/arc-infer-fep2/r5-src`);
  KEEP r5-build/ until the record's provenance shas are re-verified post-merge
  (then deletable — the libs are reproducible from b2f3b8b0d + the recorded
  flags). The wrapper (3024) must be gone or expired before any host cleanup;
  explicit-PID discipline applies (never pattern-kills on the host).

### D17 addendum 7 — wrapper bound revision 720->960 min (pre-data parameter fix) + HANDOFF state (21:24:46Z)

- **Restart record**: old wrapper 3024 (launched 20:13:33Z, 720-min bound =>
  expiry ~08:13Z) killed 21:24Z by EXPLICIT PID after identity verification
  (host-ops discipline; KILLED-OK confirmed); new wrapper **48625** launched
  21:24:46Z with `R5_WRAPPER_BOUND_MIN=960` (16h — parity with the
  quality-axis tail watcher's own bound; the dispatch's "generous hunt cap —
  the window is the bottleneck" endorsement). Expiry ~13:24Z Dec-12. Monitor
  log PRESERVED (appended — the wait timeline above stays honest history).
  First lines verified: "bound 960min" + "waiting: sibling=active(5060)
  gpu_node=ok".
- **WHY**: the slow-case imatrix ETA (~09:30Z at the observed 6.7-20m/window
  cadence) exceeded the 12h bound's 08:13Z expiry — verdict collection would
  have depended on a watchdog re-dispatch hop in that case. The 16h bound
  keeps the entire slow case inside ONE wrapper life (fires ~3 min after the
  orchestrator exits, whenever that is, up to 13:24Z). Pre-data parameter
  revision ONLY — gates, flip rule, arm set, provenance, and rc semantics
  unchanged (addendum 6's options (a)/(b) stand as presented; rec = (a)
  unless the parent/user wants tonight's number).
- **HANDOFF state (this commit)**: lane state = WAITING, session ends by
  design (the task's wait semantics + the watchdog backstop). Continuation
  context for any hop = this IMPL-LOG (D17 + addenda 1-7: instrument,
  provenance, incident cross-check, recovery, wait timeline, options,
  relaunch + cleanup recipes) + PR #85 (open, head = this branch) + the host
  state (wrapper 48625 armed; r5-build/r5-src/control artifacts verified;
  no orphans from this lane — the build exited rc=0 with its done-marker,
  the manual smoke test terminated, the old wrapper was killed explicitly).
  On wrapper fire: the driver runs preflight (device gate — post-wedge
  discipline) => QUIET-only hunt => 11 arms => gate+flip arithmetic =>
  e2e.done; the verdict commits amend PR #85 before the parent's merge
  (lane does not merge). If the wrapper ever expires or the driver DEFERs
  (rc=2/3/4): honest stamps on disk (deferred.txt / e2e.done / wrapper
  deferred file) + the relaunch recipe above — no data lost, nothing to
  launder. Final host-state verification 21:25:39Z: wrapper 48625 alive,
  orchestrator 5060 alive (1:08), e2e-r5 OUT empty (0 files — not fired,
  correct), r5-build bench sha 52d955d2 intact, r5-build.done=0.

### D17 addendum 8 — CAMPAIGN LANDED + verdict hop (2026-12-12 03:07Z; hop performed by the watchdog backstop — this lane's session ended by design 21:25Z, parent pre-authorized "either may, re-check state first")

- **Attempt-1 DEFERRED rc=3** 01:51:54Z: the wrapper fired 01:16:23Z into a
  genuine QUIET window, but the imatrix quantize restart 01:24:51Z overlapped
  treat-4/ctrl-5/treat-5 (honest DEGRADED/MARGINAL stamps, sibling=yes/yes) and
  both pre-registered violator re-runs (treat-4-b2/ctrl-5-b2) re-ran DEGRADED
  against the still-busy quantize -> budget exhausted -> rc=3 never-launder.
  Evidence archived on host ~/arc-infer-fep2/e2e-r5-attempt1-defer-rc3/
  (preserved not clobbered; cited in RESULTS.md §2 as campaign history).
- **Attempt-2** (parent relaunched 02:54:58Z per the addendum-4 recipe once the
  imatrix lane was COMPLETE; wrapper fired the driver 02:57:00Z; QUIET-only
  acquisition 02:58:35Z — probes 5.28/5.33s, dips=2/2, sibling clear) completed
  **rc=0 03:07:02Z**: all 11 arms rc=0 + QUIET (every probe 5.26-5.77s;
  sibling/archgate no/no on EVERY arm; no -b2 re-runs), W0 anchor 44.13 healthy,
  window_class=QUIET, e2e.done=0.
- **Verdict** (recomputed from the committed arm logs AND cross-checked against
  the driver's own gate print in evidence/wrapper-logs/e2e-r5-wrapper-launch.log
  — EXACT match): mean_control 43.342 / treat_mean 43.380 / **ratio +0.09%** /
  drift 4.50% => **VERDICT-GRADE**; one-at-a-time ctrl-exclusion sensitivity
  −0.49%..+0.64% (min −0.49%) => **FLIP-GATE STAYS-OFF**. F-EP2 remains OFF;
  the §7 close is CONFIRMED by this robust 5+5 instrument; r4's +4.0% is
  resolved as single-low-control-carried fragility (sans its ctrl-1: +1.5%).
  tok/J energy-neutral within scatter (ctrl 2.037 vs treat 1.999; class 1.89-2.10).
- **Hop contents (this commit)**: evidence/host-tree/ (30 files) +
  evidence/wrapper-logs/ (launch + monitor logs) + RESULTS.md (full record,
  plain-English summary, recomputed arithmetic) + README status/verdict update;
  amends PR #85 per the addendum-6 recipe (the lane does not merge — the parent
  protocol / watchdog backstop verifies+merges). The addendum-6 HOST cleanup
  recipe stands for post-merge (host tree kept small per the r4 precedent;
  r5-src worktree + r5-build removal after provenance re-verification).
- Host end-state at hop time: driver + wrapper exited cleanly (0 orphan procs
  verified 03:1xZ); df 62G free.
