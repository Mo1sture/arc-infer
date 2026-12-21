# results/t1-sync-20261220/ — T1 sync lane: the user-ratified upstream-sync execution

STATUS: **COMPLETE 2026-12-21** — verdict: **LEVER-CONFIRMED**. The T1 XMX/GEMM
series (e07f2c6cb + 6e782a1e6 + 399702005 + ef7927ca1) cherry-picked onto the
engine tree (branch t1-sync, stack HEAD cfba3269f, tree-IDENTICAL to the
bisect lane's tested stack a8dad79f9), built full serving-set (rc=0, F16=ON
verified), re-baselined in a QUIET window: **pp512 median 1056.07**
(+42.43% vs the 741.44+/-8.73 serving anchor; -0.84% vs the bisect T1 arm
1065.02+/-4.66) / **tg128 median 46.83** (+3.70% vs 45.16+/-0.08; -0.15% vs
the bisect T1 arm 46.90+/-0.58) — all pre-reg bars PASS, all 6 runs QUIET-
grade, all rc=0. **The serving build was SWITCHED** (build-sycl/bin contents
replaced; rollback snapshot taken + verified + kept; post-switch verification
smoke rc=0 on the switched set). **Serving STAYS DOWN** per the user
directive — confirmed at lane exit (no llama-server process, renderD128 free,
pidfile stale-by-directive documented).

## 0. What this lane did (the decision of record)

User decision 2026-12-20 ~22:0xZ: "GO - dispatch the lane from this session
now" for the §d-1 T1-sync — execute the prefill-bisect lane's SYNC PLAN
(results/prefill-bisect-20261218/README.md §5): cherry-pick the T1 XMX/GEMM
series onto the engine tree, re-baseline the serving anchor, and SWITCH the
serving build (rollback-preserving). Gate lane sequenced AFTER this one (not
run here — §7 scope note); T2 deferred; serving STAYS DOWN ("leave serving
down - I don't need serving for a while").

Mechanism (the bisect record): the base ESIMD grouped GEMM had format
specializations for q8_0/iq4_nl/iq4_xs/iq3_s/q4_K/q5_K/q6_K/q2_K but NOT
IQ2_XXS/IQ2_XS; 6e782a1e6 adds block_iq2_xxs/block_iq2_xs/block_iq2_s/
block_q2_0 specializations + GROUPED_GEMM_ESIMD_INSTANCE registrations => the
UD model's routed experts (IQ2_XXS gate/up + IQ2_XS down) move from fallback
paths onto the XMX ESIMD grouped GEMM; 399702005 splits the device image per
dpas width (B50 = Xe2 = 16-wide); ef7927ca1 shares the grouped_gemm_core k
loop. Bisect measurement (CITED, never re-measured): T1-alone in-window
pp512 1065.02 +/- 4.66 / tg128 46.90 +/- 0.58 vs engine baseline
730.99 +/- 18.62 / 43.97 +/- 0.48 (+45.70% pp / +6.66% tg, W1b2 QUIET).

## 1. The picks (order + resolutions, verbatim)

Branch `t1-sync` created from gate-up-merge (3fa2d131d), checked out in a NEW
worktree ~/llama-t1-sync (the serving tree stays on gate-up-merge — the
2026-12-18 misfire lesson). Cherry-pick -x in the record's order; full
verbatim log: raw/run-20261220/pick-log-final.txt (host:
~/upstream-reverify/t1-sync/pick-log.txt).

| # | upstream SHA | pick SHA | apply | diffstat |
|---|---|---|---|---|
| 1 | e07f2c6cb (XMX 1/4, #32728) | 581c2aa59 | clean (auto-merged common.hpp + ggml-sycl.cpp) | 10 files, +491/-101, created xmx-compat.hpp |
| 2 | 6e782a1e6 (XMX 2/4, #32730) | 865c4b7dd | **CONFLICT — the record's one**: tests/test-backend-ops.cpp ONLY, 2 hunks | 16 files, +2254/-460, created layout.hpp |
| 3 | 399702005 (per-dpas-width image, #34190) | 76efcc7fc | clean | 2 files, +24/-8, created fused-gemm-esimd-xe2.cpp |
| 4 | ef7927ca1 (grouped_gemm_core, #32733) | cfba3269f | clean | 2 files, +437/-309, created grouped-gemm-core.hpp |

**Conflict resolution (verbatim, pick 2)** — the class check ran FIRST: both
conflict hunks HEAD-side EMPTY (machine-verified: `HEAD-sides-empty(all
conflict hunks): True` — the recorded class exactly). Resolution per the
pre-reg §1: reproduce the bisect record's handling — "strip markers, keep
theirs verbatim". Rigor note: the lane additionally tested whether a wholesale
`git checkout --theirs` (stage-3) would be equivalent — it is NOT (stage3 vs
marker-strip diff = 574 lines; the engine file carries local state outside the
conflict hunks). The installed resolution is therefore the merge-faithful
marker-strip (0 conflict markers remain, verified), NOT stage-3 wholesale —
the bisect record's handling reproduced exactly. Measurement-neutral:
GGML_BUILD_TESTS=OFF / LLAMA_BUILD_TESTS=OFF in this lane's builds (the
resolved file is not compiled; flagged per the record: enabling tests later on
this adapted tree may need the intermediate upstream test commits).

**Provenance, strongest form**: `git diff --quiet a8dad79f9 cfba3269f` =>
**TREES-IDENTICAL** — this lane's stack tree is byte-identical to the bisect
lane's tested T1 stack (the bisect worktree's objects survived in the repo).
All 4 diffstats match the bisect record's picks exactly.

## 2. Build (flags, stamps, F16 gate)

- Pattern: the bisect build-unit.sh proven set (pre-reg §2), scope changed to
  FULL build (all default targets — the serving set needs llama-server + libs
  + tools). setvars nounset-guard around configure (mandatory).
- **rc=0**, 04:05:27Z -> 04:42:42Z (37m15s). Compiler: icx/icpx 2026.1
  ("Using oneAPI Release SYCL compiler (icpx)" banner in build.log).
- **F16=ON verified** (CMakeCache GGML_SYCL_F16:BOOL=ON — the silent-FP32 trap
  gate passed). Flags: Release, GGML_SYCL=ON F16=ON DNN=ON GRAPH=ON
  HOST_MEM_FALLBACK=ON SUPPORT_XMX=ON SUPPORT_LEVEL_ZERO_API=ON TARGET=INTEL
  CPU=ON NATIVE=ON OPENMP=ON, tests/examples OFF (GGML_ + LLAMA_).
- Stamps (raw/run-20261220/build-stamps.txt): worktree HEAD cfba3269f + the 4
  picks in history; **llama-server 896774fd107f...6418774, llama-bench
  33f71df65fe1...719938150, libggml-sycl.so af1ba343a14a...dae999aa**; runtime
  build stamp "build: cfba3269f (13020)" (the bench/preflight output line —
  the strings-grep form finds no embedded stamp, consistent with the bisect
  stack stamps).
- Bin-set delta (pre-reg §2, documented): new set 51 entries (37 files + 14
  relative symlinks) vs old 135 — the 84 old-only entries are 58 test-* + 26
  example/dev-tool class (the tests/examples-OFF flags), 0 new-only entries;
  serving-critical set complete (llama-server/llama-bench/all libs present).
  Rollback snapshot preserves the old full set.
- Disk: 24G free post-build (96% used); kept worktrees untouched; ccache
  1.0G/5G.

## 3. The measurement (re-baseline matrix) — verdict: LEVER-CONFIRMED

Windows (all as-run; full stamp inventory in raw/run-20261220/w-* trees):
- **W-smoke** 04:44:49-04:46:55Z (2m06s): QUIET acquired at probe 2 (3.56/
  3.57s); preflight tg8 37.70 rc=0 (build stamp cfba3269f — post-reboot
  kernel-execution confirmation); new-build server start (32-argv geometry) +
  /health {"status":"ok"} + n_ctx_slot=286720 + listening + 43-token
  generation; stop + renderD128-free. ALSO the pre-reg §4.4 first-use-JIT
  absorber (first MoE prefill on the new kernel image).
- **W-bench** 04:49:53-04:55:08Z (5m15s): QUIET acquired at probe 2 (3.55/
  3.53s); preflight rc=0; 6 arms, all rc=0, ALL 30 per-arm probes QUIET
  (3.48-4.25s, zero band excursions); siblings = idle qemu-ga/dockerd only at
  every boundary.
- **W-switch-verify** 04:56:10-04:57:24Z (1m14s): post-switch verification
  smoke on the SWITCHED set (§4).

Bench recipe (byte-identical shape to the bisect anchor):
`llama-bench -m <UD pair> -ngl 99 -fa 1 -p 512 -n 128 -r 3` (pp512+tg128
cells) + `-p 0 -n 128 -r 3` (tg-pure, REPORT-ONLY class), zero-config, one
setvars'd shell, RUNPATH-isolated (ldd-verified in each window's stack.txt).

**The matrix** (per pre-reg §4.2: n=3 independent invocations per cell;
verdict quantity = MEDIAN of the printed means; min/max/rel-sd reported):

| cell | run1 | run2 | run3 | median | min | max | within-run rel-sd |
|---|---|---|---|---|---|---|---|
| pp512 | 882.37 +/- 31.14 | 1065.47 +/- 3.68 | 1056.07 +/- 10.96 | **1056.07** | 882.37 | 1065.47 | 3.53 / 0.35 / 1.04 % |
| tg128 (anchor-comparable) | 44.90 +/- 1.38 | 46.83 +/- 0.55 | 46.99 +/- 0.49 | **46.83** | 44.90 | 46.99 | 3.07 / 1.17 / 1.04 % |
| tg128-pure (REPORT-ONLY) | 46.02 +/- 0.49 | 45.33 +/- 1.05 | 47.10 +/- 0.10 | 46.02 | 45.33 | 47.10 | 1.06 / 2.32 / 0.21 % |

Cross-run rel-sd (reported, not gated — the drift gate is the within-run
steady set per RELEASE-GATES §3.4): pp512 9.76% (run1-depressed, §6), tg128
2.48%, tg-pure 1.94%.

**Gates vs the pre-reg §4.5 bars** (machine-computed: raw/run-20261220/w-bench/
parsed-summary.txt + parsed-verdict.json):

| bar | value | state |
|---|---|---|
| pp512 LEVER (>= 815.584 = 1.10 x 741.44) | 1056.07 | **PASS** (+42.43% vs the serving anchor) |
| tg128 regression guard (>= 42.902 = 0.95 x 45.16) | 46.83 | **PASS** (+3.70% vs the anchor — T1 improves decode) |
| w0-class floor (tg128 >= 40, RELEASE-GATES §3.1) | 46.83 | **PASS** |
| drift gate (within-run rel-sd <= 10%) | max 3.53% | **PASS** |
| QUIET grade (all 5 probes/run <= 6.2s, zero excursions) | 30/30 QUIET | **PASS** |
| rc | 6/6 arms rc=0 | **PASS** |

**VERDICT: LEVER-CONFIRMED** — every bar passes at QUIET grade.

Reference cross-checks (cited, never re-measured; the §4.6 same-window caveat
applies — cross-window absolutes carry the bisect-measured drift class
(+4.3% engine-baseline drift, ~±5% resolution); a +42% margin is robust to
it):
- pp512 median 1056.07 vs bisect T1 arm 1065.02+/-4.66: **-0.84%** (reproduces
  within 1%); vs serving anchor 741.44+/-8.73: +42.43%; vs in-window engine
  reference 730.99+/-18.62 (W1b2): +44.47% (bisect's T1 delta was +45.70% —
  same class).
- tg128 median 46.83 vs bisect T1 arm 46.90+/-0.58: **-0.15%**; vs serving
  anchor 45.16+/-0.08: +3.70%; vs W1b2 engine 43.97+/-0.48: +6.51% (bisect's
  T1 tg delta +6.66% — same class).
- The bisect record's sync-plan projection ("post-series expect ~46-47 tg /
  ~1065 pp on this model+geometry") is reproduced digit-class-exact.

Contamination rule as-run (pre-reg §4.4): run1 pp512 882.37 was evaluated
against the pre-registered criteria — within-run rel-sd 3.53% <= 10% AND not
>25% below the runs-2-3 median 1060.77 (threshold 795.58) => NOT a
contamination-class violator; the ONE -b2 re-run remedy did NOT fire; the
reading is KEPT and reported (never laundered); the median verdict quantity is
robust to it. The depressed run1 is residual first-use warm-up (the smoke's
absorber prefill was only 27 tokens; the large grouped-GEMM device image
carried extra lazy-init cost into run1) — a milder instance of the bisect
W1 rep-1 class (81.49% rel-sd there; 3.53% here).

## 4. The switch + rollback documentation

- **Switch** (as-run: between the bench window close 04:55:08Z and the
  W-switch-verify launch 04:56:10Z, post-verdict): `rm -rf build-sycl/bin` +
  `cp -a ~/llama-t1-sync/build-sycl/bin build-sycl/bin` (the serving tree's
  build-sycl/ build system stays gate-up-merge-owned — a future
  `cmake --build build-sycl` from that tree regenerates the gate-up-merge set,
  status-quo-ante semantics; the t1-sync build is preserved at
  ~/llama-t1-sync/build-sycl). The switch was a build/config swap, NOT a
  service restart (serving was DOWN per directive and stayed down).
- **Switch verification**: switched-set manifest == worktree build output
  manifest (diff rc=0, byte-level — the §3 smoke result carries onto the
  switched set); 51 entries; serving-critical shas match the build stamps.
- **Post-switch verification smoke (W-switch-verify)**: the switched
  build-sycl/bin/llama-server started (32-argv geometry), /health 200 {"status":"ok"},
  n_ctx_slot=286720, 16 completion tokens, fingerprint **b13020-cfba3269f**
  (the NEW build — the switched target read back through its real consumer),
  stopped, renderD128 free, rc=0.
- **Config revalidation post-swap**: validate (host working-copy + repo frozen
  profile) 0 problems; self-check 18/18; test suite 151/151; geometry 11/11
  (raw/run-20261220/post-switch-verification.txt, incl. the disclosed
  command-artifact anomaly + correction).
- **Rollback snapshot**: ~/arc-infer-serving/rollback-t1sync-20261220/ — the
  ENTIRE old build-sycl/bin tree (121 files + 14 relative symlinks, 216M),
  manifest-verified 121/121 PASS pre-switch (the manifest self-entry exclusion
  disclosed; §6). KEPT until switch verified — and kept afterward (the
  rollback path stays valid until a future lane decides otherwise).
- **Exact rollback path (documented, execute-on-demand)**:
  `rm -rf ~/llama.cpp_mainline/build-sycl/bin &&
   cp -a ~/arc-infer-serving/rollback-t1sync-20261220
   ~/llama.cpp_mainline/build-sycl/bin` + sha256sum -c re-verify
  against the snapshot manifest (exclude the manifest self-entry).
- **Redeploy script**: NO invocation delta — launch-longctx-max.sh +
  redeploy-longctx-max-r2.sh reference build-sycl/bin/llama-server by path
  (bash -n OK; switched llama-server executable at that path OK; the 32-argv
  serving command unchanged; the user-owned restore path is functional).

## 5. Serving end-state (the user directive)

- **SERVING DOWN, confirmed**: `pgrep -x llama-server` clean at lane exit
  (the first check's match was the probe shell's own argv — self-match class,
  re-verified cleanly); no llama-bench strays; **renderD128 free** (fuser
  empty + the driver's gpu_free_check at every window close).
- **Pidfile**: ~/arc-infer-serving/server-longctx-max.pid holds stale 593719
  — retained with this documented-stale note (the redeploy script's kill -0
  check self-heals a dead pid; the user's restore path is unaffected).
- **Windows/downtime as-run**: 3 GPU windows, total ~8m35s (2m06s + 5m15s +
  1m14s), all QUIET-acquired within 33s of open, zero band excursions.
  Serving UP-intervals (smoke only): ~69s (W-smoke) + ~23s (W-switch-verify).
  Serving was DOWN before the lane (user-killed ~19:04Z 2026-12-20; host
  rebooted since) and stays DOWN after — the bisect lane's downtime budget
  does not apply; no serving downtime was incurred against the user's
  expectations. GPU clear at exit.
- Host post-lane: load 0.19 settling, dmesg clean of hung_task (the single
  boot-time xe PCODE line in §6), kernel 7.0.0-48-generic, xe bound, sycl-ls
  enumerates B50.

## 6. Anomalies + honest closes (verbatim)

1. **Smoke completion "reply:" empty — the 16-token reasoning-budget
   artifact** (NOT a failure): the completion returned
   finish_reason="length", completion_tokens=16, content="" with
   reasoning_content="The user wants me to reply with exactly \"pong\". So I
   should just say" (mid-thought at the cap) — the Qwen4 thinking-model
   consumed the whole max_tokens=16 budget on reasoning tokens before the
   answer. Mechanism proven: 43 tokens processed, prompt 1235.86 ms / eval
   916.54 ms, fingerprint b13020-cfba3269f, no errors in the 49-line server
   log. Same artifact class affects the redeploy script's smoke printout.
   Recorded as-is; the pre-reg's smoke criterion (bounded completion + health
   + geometry) is met by the mechanism evidence.
2. **Post-switch geometry first-pass command artifact**: a nested-ssh
   variable ($L) expanded locally, so the first geometry pass in
   post-switch-verification.txt grepped a nonexistent path and printed
   GEOMETRY-MISSING lines. Corrected re-run (explicit host path) passes 11/11;
   the launch script's sha256 (19a72d1c...) matches the raw/ copy byte-for-
   byte, proving the checked file is the one the pre-switch check passed.
   The artifact lines were replaced, not laundered (disclosed in-file).
3. **Boot-time dmesg xe line** (post-reboot host, recorded verbatim):
   `[    6.854166] xe 0000:01:00.0: [drm] *ERROR* PCODE Mailbox failed: -6
   Illegal Command` — boot-time only; kernel EXECUTION confirmed three ways
   (3x preflight rc=0, the full 6-arm bench window, the smoke generations);
   no recurrence during the lane; hung_task/blocked-for = 0 matches.
4. **run1 pp512 depression (882.37, -16.8% vs runs 2-3)**: residual first-use
   warm-up despite the smoke absorber; pre-reg criteria evaluated => not a
   violation (within-run rel-sd 3.53% <= 10%; not >25% below the runs-2-3
   median); -b2 did not fire; reading kept + reported; median verdict robust
   (1056.07, -0.84% vs the bisect T1 arm). The bisect W1 class at extreme
   magnitude (rel-sd 81.49%) did NOT reproduce — the absorber design worked
   to within one mild run.
5. **Manifest self-entry**: the snapshot manifest hashed itself (empty) at
   creation — `sha256sum -c` over the full file "fails" on that one row by
   construction; verified with the self-entry excluded (121/121 PASS, rc=0);
   disclosed in post-switch-verification.txt.
6. **pgrep self-match** in the lane's own end-state probe (the echo text
   contained the literal "llama-server") — re-verified with `pgrep -x`
   (clean); the self-match class is documented in host-ops.
7. **ssh-call timeouts after setsid detach** (3 occurrences): the documented
   class — each job verified alive via separate ps/log calls before any
   action; no double-launch.

## 7. Scope notes + what the follow-up lanes inherit

- **RELEASE-GATES scope decision (pre-reg §7, as-run)**: the gate ceremony
  (Gate A zero-config census / Gate B determinism / Gate C full rate campaign)
  is scoped by docs/RELEASE-GATES.md §0 to the PRODUCT-SURFACE release stamp
  (frozen profiles + operator-doc set + packaging recipe). This lane is a
  serving-BUILD switch — Gates A/B out of scope at switch time (recorded as a
  scope decision, not a laundered skip); Gate C's window discipline (§3:
  probe battery, per-arm stamps, w0-class floor, control gates, violator
  budget) + the §4.3 stamp inventory + the §4.4 sibling/honest-close rules WERE
  instantiated and executed here. The release-gate lane (user-sequenced AFTER
  this one) inherits this record + the switched build state (stack cfba3269f,
  stamps in §2) as its input.
- **T2 deferred** per the decision of record — the ready-made unit stays the
  bisect record's pick set (fd214da4e+d521ac526+7dcd1aff8, resolutions in
  raw/t2-qsa-topk/pick-log.txt).
- **Re-baseline discipline for future campaigns**: the historical serving
  bands are now PRE-SWITCH bands; post-series reference numbers for this
  model+geometry are measured here: pp512 ~1056-1065 / tg128 ~46.8-47.0
  (the bisect record's projection, confirmed). The serving anchor of record
  for anchor-comparison purposes remains the committed 741.44+/-8.73 /
  45.16+/-0.08 until a future lane re-anchors on the switched build.
- **Engine-local divergence watch-item** (bisect §5.3): the series changes how
  IQ2 experts execute during prefill; this lane verified the expert-path
  interplay functionally (model loads, generates, benchmarks at the bisect
  class on all 6 arms) — the INT2 DPAS expert path + local qwen4exp rewrites
  did not conflict (different files, tree-identical picks). A future engine
  release lane may re-verify expert-path numerics if desired.

## 8. Artifacts

- Host: ~/upstream-reverify/t1-sync/ (pick-log.txt verbatim, build.sh +
  build.log + build-stamps.txt + build.rc/done, w-driver.sh, w-smoke/ +
  w-bench/ + w-switch-verify/ window trees with the §4.3 stamp inventory:
  stack.txt, arm_index.csv, probes.log, sibling_stamps.log, window_class.txt,
  preflight logs, arm logs); rollback snapshot + manifests at
  ~/arc-infer-serving/rollback-t1sync-20261220/; the switched serving set at
  ~/llama.cpp_mainline/build-sycl/bin; the t1-sync tree + build preserved at
  ~/llama-t1-sync (branch t1-sync).
- Repo: this directory — PRE-REGISTRATION.md (first commit 6d4d21f, pre-data),
  README.md (this file), raw/run-20261220/ (pick-log-final.txt, build logs +
  stamps, revalidation.txt, post-switch-verification.txt, w-smoke/ w-bench/
  w-switch-verify/ trees, rollback manifests, launch/profile copies) + the
  docs/PLAN.md OUTCOME entry at EOF.
- Commit sequence: pre-reg FIRST (6d4d21f), work commits 1-3 (picks+snapshot+
  revalidation; build; W-smoke), measurement+switch commit, lane-close LAST.
  Pushed to origin (Gitea); PR opened (base master) for parent verify+merge —
  NOT self-merged.