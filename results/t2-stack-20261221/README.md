# results/t2-stack-20261221/ — T2 stack-test lane: does the T2 QSA/top-k series add ANYTHING on top of T1?

**Record**: the decisive T1+T2 combined-stack test the prefill-bisect record
deferred (results/prefill-bisect-20261218/§4: "a T1+T2 combined stack would
test this directly but is a 4th build unit — over the pre-registered stack cap
— so it is recorded as the decisive remaining test for a future lane"). The T2
QSA/top-k series (fd214da4e + d521ac526 + 7dcd1aff8) cherry-picked onto the
T1-synced shipping stack (cfba3269f), bench-only build, measured in a QUIET
window with serving stop->measure->restore, verdict vs the stamped reference.
MEASURE + RECOMMEND ONLY — the serving build was NOT switched; adoption is a
POST-RECORD USER decision.

STATUS: **COMPLETE 2026-12-21** — verdict: **REGRESSION-FLAGGED (no-adoption
per the pre-reg bands) on pp512, with an UNDERPOWERED-TO-RESOLVE caveat** —
the pp512 cell came back BIMODAL (m1 1068.52 vs m2/m3 884.48/873.75;
cross-run rel-sd 20.67%, 4x the ±5% band basis), so the pre-registered median
quantity (884.48) lands below the band floor (1012.36) and the REGRESSION
band fires as written — but this window's own resolution cannot distinguish a
true T1+T2 prefill regression from a window-local pp512 regime split. The
tg128 side is CLEAN and NEUTRAL (median 46.86; -1.08% vs the primary
reference, +0.06% vs the secondary — both well inside ±5%). Serving end state:
UP + healthy + pidfile==live (409s down-interval, budget 45 min). All 9 arms
rc=0, 45/45 probes QUIET (3.31-3.57s), zero band excursions, zero violators
fired under the pre-registered criteria (the -b2 remedy did NOT fire; the
readings are kept, never laundered). A confirmatory re-run is the named
follow-up (§7).

## 0. What this lane did (the decision of record)

Mandate: docs/PLAN.md decision-log entry "2026-12-21 19:54Z — T2 stack-test
lane DISPATCHED" (user decision interview #2 answer 4 + brief 2026-12-21 §h).
The bisect record measured T2 alone as LEVER-class (+18.43% pp512 vs the
in-window engine baseline) but SUBSUMED by T1 (+45.70%), with the full-tree
evidence (e2dd = T1+T2+19 others = +44.64% ≈ T1 alone) putting T2's marginal
on top of T1 at ≈0 within ~±5% measurement resolution (§4 overlap inference).
This lane ran the direct test: T1+T2 combined stack vs the stamped reference.

Expected landing per the dispatch: a NEUTRAL/SUBSUMED verdict would be a
valid, valuable close. The as-run landing is different and is recorded as
found: the pp512 verdict cell is bimodal, the pre-registered bands flag
REGRESSION on the median, and the campaign's own cross-run spread (20.67%)
exceeds the resolution the bands were calibrated for — so the honest verdict
is "REGRESSION-FLAGGED + underpowered-to-resolve", with the confirmatory
re-run named as the follow-up that would make it decisive (§7). The tg128
side answers the question cleanly: NEUTRAL (T2 adds no detectable decode
effect on top of T1 — consistent with the bisect inference).

## 1. The picks (landed 2026-12-21; worktree ~/llama-t2-stack on host)

Base: cfba3269f0cea14405044983b115c03d853418db (the T1-synced stack;
tree-IDENTICAL to the bisect's tested a8dad79f9 per the t1-sync lane).
Host worktree: `git worktree add --detach ~/llama-t2-stack cfba3269f` —
add rc=0 + `git rev-parse HEAD` == cfba3269f0cea... verified BEFORE the first
pick (the 2026-12-18 serving-tree misfire lesson). cherry-pick -x in order:

| # | upstream | pick SHA (this lane) | bisect pick SHA | diffstat (mine == bisect) |
|---|---|---|---|---|
| 1 | fd214da4e (top-k mask #33697) | e5e518b5f | f1426e045 | 3 files +176/-256 == |
| 2 | d521ac526 (QSA K/V row lists #33007) | b8f1255f0 | ef43a4c67 | 11 files +1300/-14 == |
| 3 | 7dcd1aff8 (ggml_internal_top_k_rows #34569) | ba6a8fac8 | 70b23e7f3 | 4 files +345/-1 == |

Stack HEAD: ba6a8fac886347fd7821b7656e9158a18c66396d. Zero conflict markers
tree-wide (git grep sweep). All three upstream originals + the bisect pick
objects were reachable on the host (git cat-file -t verified; the bisect's
~/llama-eng-ab worktree is gone but its objects survived in the mainline repo
— the bisect's resolved trees were inspectable via git show, used as the
equivalence cross-check below).

**Resolutions** reproduced the bisect pick-log's SEMANTIC handling verbatim
(full detail in raw/run-20261221/pick-log.txt):
1. fd214da4e: top-k-mask.cpp/hpp add/add -> THEIRS (upstream kernel = commit
   substance; engine-local kernel 848682f12 replaced; symbol
   ggml_sycl_op_top_k_mask(ctx,dst) identical both sides — dispatch links);
   ggml-sycl.cpp supports_op -> ENGINE strict case kept (F16/F32 + full shape
   validation + GGML_SYCL_TOP_K_MASK knob gating). Recorded deviation: the
   include lands 2x (engine's + upstream's auto-merged hunk) — the bisect's
   resolved tree has the SAME 2-include shape (f1426e045 lines 85+101);
   harmless (#pragma once), recorded verbatim.
2. d521ac526: ops.cpp reconstructed-on-engine-version (the +179-line delta =
   top_k_rows function block after ggml_compute_forward_top_k_mask + the
   dispatch entry after the saxpy entry, saxpy duplicate left for pick-3 per
   the bisect handling); internal-ops.cu THEIRS wholesale (CUDA dead; side
   effect recorded); cparams.h engine block kept + the fused_kv_rows comment
   change only. METHOD DEVIATION (recorded): the three conflicted files were
   installed from the bisect-verified ef43a4c67 blobs AFTER proving input
   identity (T1 touched NEITHER ops.cpp NOR cparams.h NOR internal-ops.cu —
   git diff --stat 3fa2d131d cfba3269f empty for all three), then verified
   marker-free + sentinel-present + delta-vs-base byte-identical to the bisect
   contribution (OPS-DELTA-IDENTICAL-TO-BISECT check).
3. 7dcd1aff8: ggml-sycl.cpp -> ENGINE strict TOP_K_MASK case kept + the NEW
   GGML_OP_CUSTOM supports_op case appended (top_k_rows internal-op support =
   the commit substance; upstream's simple case not duplicated); compute-
   forward CUSTOM dispatch hunk auto-merged; ops.cpp saxpy duplicate removed
   (folded into this commit, recorded) — final table TABLE-IDENTICAL to the
   bisect's 70b23e7f3. Enclosing functions verified bool-returning.

**Equivalence proofs** (the bisect-tested tree == this tree, in every top-k
region): top-k-mask.cpp/hpp sha256-identical to 70b23e7f3 (590a3771.../
3d9988bf...); ggml-sycl.cpp top-k/CUSTOM region ZERO divergence vs 70b23e7f3
(the remaining diff is exactly the T1 delta); ops.cpp table TABLE-IDENTICAL;
the 8 auto-merged pick-2 files 7/8 byte-identical to the bisect versions
(tests/test-backend-ops.cpp carries exactly the T1 delta — 53 lines, tests-OFF
measurement-neutral).

**Engine-local divergence watch** (bisect §5.3): d521ac526 touches
qwen4exp.cpp/llama-graph.cpp/llama-context.cpp where the engine has local
rewrites (INT2 DPAS expert path + qwen4exp graph rewrites). The bench arms'
functional verification IS the expert-path interplay check: model loads on all
9 arms (rc=0), tg-pure decode at the expected class (46.47-48.02 = the bisect
T1-sync class), prefill at the reference class on m1 — the expert path did not
break the T2 stack. (A numerics re-verification, if desired, is a future
engine-release-lane item — the t1-sync precedent.)

## 2. Build (flags, stamps, F16 gate)

- Pattern: ~/upstream-reverify/prefill-bisect/build-unit.sh (proven
  2026-12-18), scope = llama-bench target only (PRE-REGISTRATION §0; the
  serving set was NOT rebuilt — ~/llama.cpp_mainline/build-sycl/bin untouched).
- **rc=0**, 20:02:55Z -> 20:33:29Z (30m34s). Compiler banner: "Using oneAPI
  Release SYCL compiler (icpx)" (correct env; setvars nounset guard;
  ONEAPI_ROOT=/opt/intel/oneapi).
- **F16=ON verified** (CMakeCache GGML_SYCL_F16:BOOL=ON count=1 — the
  silent-FP32 trap gate) + runtime macro confirmation in every arm log
  ("GGML_SYCL_F16: yes" in the Build with Macros dump).
- Flags: Release, GGML_SYCL=ON F16=ON DNN=ON GRAPH=ON HOST_MEM_FALLBACK=ON
  SUPPORT_XMX=ON SUPPORT_LEVEL_ZERO_API=ON TARGET=INTEL CPU=ON NATIVE=ON
  OPENMP=ON, tests/examples OFF (GGML_ + LLAMA_).
- Stamps (raw/run-20261221/build-stamps.txt): worktree HEAD ba6a8fac8 + the 3
  picks in history; **llama-bench sha256 17646aebb0f149a4a0d47877ad2a2b4512e
  0fc9a76aa744d9d698b3abf8f5f46**; **libggml-sycl.so sha ffb4da3dd614ec04be
  6f94585d11b51e637f951595b74969c2f2d59b877b8f25** (tracked SEPARATELY — the
  split-brain lesson); embedded build stamp "(none)" (consistent with the
  bisect/t1-sync stacks); bin inventory 20 entries. Runtime build stamp in
  every arm log: "build: ba6a8fac8 (13023)" — the same binary on all 9 arms.
- Disk: 29G free pre-build, 29G free post-build, 29G free post-window (the df
  ledger: df-before-window.txt / df-after-window.txt). No pinch; no deletions
  (the JUDGMENT cleanup list stayed PARKED). ccache warm (the t1-sync units hit).

## 3. The measurement (W-main) — verdict: REGRESSION-FLAGGED + UNDERPOWERED

Window W-main 2026-12-21 20:35:23-20:42:41Z (7m18s total; serving-down
interval 409s). QUIET acquired 20:36:01Z (2 consec: 3.47/3.46s, ~32s after
stop). All 9 arms rc=0. **All 45 per-arm probes QUIET (3.31-3.57s, zero band
excursions)** — the per-arm stamps ARE the campaign truth (RELEASE-GATES §3.2).
Sibling stamps at every boundary: idle qemu-ga + dockerd only (the known
sibling runtime, not contention; no chunker activity at any stamp).

Bench recipe (byte-identical shape to the t1-sync re-baseline):
`llama-bench -m <UD pair> -ngl 99 -fa 1 -p 512 -n 128 -r 3` (pp512+tg128
cells) + `-p 0 -n 128 -r 3` (tg-pure, REPORT-ONLY), zero-config, one setvars'd
shell, RUNPATH-isolated (ldd-verified in w-main/stack.txt).

Arm sequence + readings (raw lines in w-main/arm-*.log; machine verdict in
w-main/verdict-t2stack.json):

| arm | role | pp512 (mean ± sd, rel-sd) | tg128 (mean ± sd, rel-sd) | probes |
|---|---|---|---|---|
| preflight | device-health (-p 0 -n 8 -r 1) | — | tg8 41.93 | rc=0 |
| warmup-absorber | first-use-JIT absorber (-p 512 -n 8 -r 1, LABELED not-verdict) | 905.40 ± 0.00 (1 rep) | tg8 40.64 | rc=0 |
| w0 | anchor (-p 512 -n 128 -r 3) | 953.99 ± 102.41 (10.74% — rep-1-slow class; see §6.2) | **46.95 ± 0.79 (1.68%)** | 3.31-3.45 QUIET |
| m1 | measured 1 | **1068.52 ± 2.60 (0.24%)** | 47.85 ± 0.98 (2.05%) | 3.33-3.51 QUIET |
| m2 | measured 2 | 884.48 ± 13.01 (1.47%) | 45.97 ± 2.21 (4.81%) | 3.40-3.48 QUIET |
| m3 | measured 3 | 873.75 ± 21.88 (2.50%) | 46.86 ± 0.22 (0.47%) | 3.33-3.54 QUIET |
| g1/g2/g3 | tg-pure (REPORT-ONLY) | — | 46.47±1.04 / 48.02±0.44 / 47.59±0.18 | QUIET |

Verdict cells (n=3 medians of printed means, the pre-reg quantity):

| cell | run1 | run2 | run3 | median | min | max | within-run rel-sd | cross-run rel-sd |
|---|---|---|---|---|---|---|---|---|
| pp512 | 1068.52 | 884.48 | 873.75 | **884.48** | 873.75 | 1068.52 | 0.24/1.47/2.50 % | **20.67 %** |
| tg128 | 47.85 | 45.97 | 46.86 | **46.86** | 45.97 | 47.85 | 2.05/4.81/0.47 % | 4.01 % |
| tg-pure (REPORT-ONLY) | 46.47 | 48.02 | 47.59 | 47.59 | 46.47 | 48.02 | 2.24/0.92/0.38 % | 1.62 % |

Gates (machine-computed: w-main/verdict-t2stack.json):

| gate | formula | value | state |
|---|---|---|---|
| w0 floor | tg128 >= 40 | 46.95 | **PASS** |
| drift gate | within-run rel-sd <= 10% (verdict cells) | max 2.50% | **PASS** |
| QUIET grade | all 5 stamps/arm <= 6.2s, zero excursions | 45/45 QUIET | **PASS** |
| rc | all arms rc=0 | 9/9 | **PASS** |
| contamination | within-run rel-sd > 10% OR >25% below other-runs median | NO violator | **-b2 did NOT fire** |
| raw re-derivation | csv columns vs RAW log lines (independent parse path) | 0 mismatches | **PASS** |

Deltas (primary reference = the stamped gate-C medians 1065.64/47.37, the
anchor of record ratified 2026-12-21; secondary = the sync medians
1056.07/46.83, reported alongside):

| quantity | T1+T2 median | vs primary | vs secondary |
|---|---|---|---|
| pp512 | 884.48 | **-17.00%** | -16.25% |
| tg128 | 46.86 | **-1.08%** | +0.06% |

## 4. Serving coordination (stop -> measure -> restore; END UP — met)

- **Stop** 20:35:23Z: pidfile PID 62926 verified live, SIGTERM, stopped ~2s,
  screen quit/wipe, renderD128 free after ~6s (the explicit-PID + settle +
  free-check discipline; no pkill anywhere in the lane).
- **Restore** 20:42:40Z: ~/arc-infer-serving/redeploy-longctx-max-r2.sh —
  exec bit verified -rwxrwxr-x at window start AND invoked as `bash <script>`
  so the exec bit cannot matter (the #125 rc=126 class — did not fire; the
  script ran clean first try, rc=0).
- **End-state verification** (restore.log + independent re-verify 20:44Z):
  /health 200 {"status":"ok"}; pidfile 78517 == live PID 78517 (match YES);
  port :8080 LISTEN 0.0.0.0; geometry n_ctx_slot=286720 + server_on_listen
  lines; renderD128 held by 78517 (serving owns the GPU while UP — expected).
  The redeploy smoke's empty "reply:" is the documented 16-token
  reasoning-budget artifact (sync README §6.1 class), not a failure.
- **Serving was NOT switched**: the restored server runs the stamped T1-sync
  set (~/llama.cpp_mainline/build-sycl/bin/llama-server — the shipping build);
  the T2 bench build lives only at ~/llama-t2-stack/build-sycl.
- **Downtime as-run: 409s (~6.8 min)** vs the 45-min pre-reg budget — the gate
  lane incurred ~9 min, the xunpack lane ~63 min; reported honestly either way.

## 5. Verdict (per PRE-REGISTRATION §3.1, machine-applied)

- **P = 884.48 < 1012.36** (the band floor, 1065.64 x 0.95) => the
  **REGRESSION band fires on pp512** as written (flag + no-adoption).
- **T = 46.86 >= 45.00** (the 0.95x47.37 decode guard) => decode guard PASS;
  the tg128 side is **NEUTRAL** (-1.08% vs primary / +0.06% vs secondary,
  both well inside ±5%).
- **The honest overlay (the part that matters)**: the campaign's cross-run
  rel-sd on pp512 is **20.67% — 4x the ±5% resolution the bands were
  calibrated for**. The pp512 cell is BIMODAL (m1 1068.52 = the reference
  class; m2/m3 884.48/873.75 = a stable slower class), with every within-run
  sd clean (0.24-2.50% — stable per-run states, not rep-level noise), every
  probe QUIET, the device clean (zero dmesg events), the same binary on every
  arm, and zero warnings. **This window cannot resolve a ±5% pp512 difference
  in EITHER direction** — the REGRESSION flag is what the pre-registered
  bands produce on these numbers (kept, never laundered), but it is
  underpowered-to-resolve, not verdict-grade-proof. The pre-reg's violator
  criteria did NOT fire (no arm >10% within-run rel-sd, none >25% below the
  other-runs median), so no pre-registered re-run was authorized in-window —
  the discipline is the contract; the readings stand.
- **What the lane CAN say verdict-grade**: (a) tg128 NEUTRAL on top of T1 —
  T2 adds no detectable decode effect (consistent with the bisect overlap
  inference); (b) the ~880 slow-class pp512 value RECURS across campaigns
  (bisect T2-alone W2 870.09±4.08; t1-sync run1 882.37; this window's m2/m3
  884.48/873.75 + warmup-absorber 905.40) — a known value class on this
  hardware, not a new physics; (c) m1's 1068.52 reproduces the reference
  class (+0.27% vs the primary reference) — the T1+T2 stack CAN read at the
  T1-synced class in this very window.
- **Recommendation (per band + honest resolution)**: NO-ADOPTION flag stands
  (T2 stays out of the shipping critical path — the bisect §5 recommendation
  is not disturbed), AND the pp512 side carries the underpowering finding: a
  confirmatory re-run (§7) would make the pp512 verdict decisive. The
  adoption decision itself remains the user's post-record call either way.

## 6. Anomalies + honest closes (verbatim class)

1. **pp512 bimodality (the headline finding)**: m1 1068.52 vs m2/m3
   884.48/873.75 within one QUIET window; cross-run rel-sd 20.67%. Evidence
   gathered: same build stamp on all arms (ba6a8fac8 (13023)), F16 runtime
   macro yes, zero warnings in all 9 logs, zero dmesg GPU events in the window
   interval, all 45 probes QUIET 3.31-3.57s (CPU healthy throughout — the
   host-throttle class is ruled out), tg128/tg-pure healthy throughout
   (45.97-48.02; g2's 48.02 is the window's HIGHEST tg read and ran AFTER
   m2/m3 — a global GPU slowdown is ruled out), within-run sds clean on every
   arm (stable per-run state, not rep noise). The pp512 read SEQUENCE oscillates
   (warmup 905.40 -> w0 953.99±102.41 rep-1-slow -> m1 1068.52 FAST -> m2
   884.48 -> m3 873.75 SLOW) — not a monotonic warmup curve. HYPOTHESES
   (recorded as hypotheses, not verdicts): (a) GPU-side thermal/power
   saturation under sustained XMX load with hysteresis — fits the pp-specific
   depression (pp512 is XMX-bound; tg is memory-bound) + the oscillation + the
   passively-cooled chassis, but is NOT directly measurable from the guest
   (no xpu-smi; no intel_gpu_frequency under xe — the recorded tooling gap);
   (b) per-process lazy device-image state (the 399702005 "first MoE prefill
   compiles half the kernels" class) — weakened by the documented process-to-
   process driver caching and by m1's fast read; (c) PLE/mmap page-cache state
   — weakened (the tg arms also touch PLE and were healthy). The pre-reg did
   not pre-register a cross-run-spread gate ("reported, not gated") — the
   spread is reported here at full magnitude, not laundered into the median.
2. **w0 pp512 953.99 ± 102.41 (rel-sd 10.74% > 10%)**: the first-use warmup
   class on the ANCHOR arm's pp cell (rep-1 slow; the anchor-class quantity —
   tg128 46.95 ± 0.79, rel-sd 1.68% — is clean and passes the floor). w0 is
   not a verdict cell; the pre-reg contamination rule applies to the verdict
   cells. Recorded as an observation, kept.
3. **The warmup absorber ran but did not prevent the bimodality** (as-run):
   the absorber (-p 512 -n 8 -r 1, pp512 905.40) executed before w0 as
   designed; the regime oscillated anyway across m1/m2/m3. The absorber's
   design (a small pp) does not cover whatever state splits m2/m3 — a design
   note for the confirmatory re-run (longer inter-arm idle = GPU cool-down,
   or host-side thermal observation via the user's console lever).
4. **No other anomalies**: restore clean first-try (no rc=126 class — exec
   bit intact at window start; invoked via bash regardless), no ssh-after-
   detach timeouts this lane, no double-launch, no device-suspect exits, no
   band excursions, no sibling load at any stamp, disk flat (29G before and
   after; zero deletions).

## 7. Scope notes + what the follow-up inherits

- **Bench-only scope honored**: the serving build was NOT switched; the
  serving set at ~/llama.cpp_mainline/build-sycl/bin is untouched (the restore
  used it — serving runs the stamped T1-sync build, PID 78517). No re-stamp
  (the release stamp remains the T1-sync one — results/release-gate-t1sync-
  20261221/release-stamp.txt). The t1-sync tree, the serving set, and the
  rollback snapshot are untouched.
- **Adoption = post-record user decision**: the T2 picks are measured, the
  band says no-adoption, and the underpowering finding is recorded. If the
  user wants the pp512 side decided, the named follow-up is:
  **a confirmatory QUIET window, same binary (~/llama-t2-stack build preserved
  at the recorded shas), same recipe, n=3** — if the bimodality reproduces
  (a stable m-class split), it is a real T1+T2 stack property and the
  REGRESSION flag stands as verdict-grade; if it collapses to a tight class
  (~1065 or ~880), the first window was a regime artifact and the verdict is
  re-adjudicated against the bands on the new window. Design options for the
  re-run: longer inter-arm idle (GPU cool-down between pp arms) and/or
  host-side GPU thermal observation (the user's Proxmox-console lever).
- **The bisect §5 recommendation is undisturbed**: T2 stays OUT of the sync
  plan's critical path; this lane's tg128-NEUTRAL + pp512-flagged result adds
  no evidence FOR adoption, and the overlap inference stands as the board's
  best current statement.
- **FORBIDDEN honored**: no self-merge (the parent verifies+merges), no
  censor_public.sh, no github-remote push, no host deletions (JUDGMENT list
  parked), no pkill -f (explicit PIDs only), no serving-build switch, no
  re-stamp, no host reboot, no GitHub posting.
- **Engine-local divergence**: the expert-path interplay check passed
  functionally (§1); a numerics re-verification stays a future engine-release
  lane item if desired (the t1-sync precedent).

## 8. Artifacts

- Host: ~/llama-t2-stack (the worktree, detached at ba6a8fac8 + the build at
  ~/llama-t2-stack/build-sycl — PRESERVED as the confirmatory-re-run input);
  ~/upstream-reverify/t2-stack/ (pick-log.txt, build.sh/build.log/build.rc/
  build.done/build-stamps.txt, df-before-window.txt/df-after-window.txt,
  t2-window.sh, w-main/ window tree, dryrun/ parser-validation scratch).
- Repo: this directory — PRE-REGISTRATION.md (first commit 2174150, pre-data),
  README.md (this record), raw/run-20261221/ (pick-log.txt, build.log +
  build-stamps.txt + build.rc + df ledger, t2-window.sh + parse-t2stack.py the
  instruments, w-main/ the COMPLETE verdict-parser input structure: stack.txt,
  arm_index.csv, probes.log, sibling_stamps.log, window_class.txt, w0_value.txt,
  preflight.log, warmup-absorber.log, per-arm RAW bench logs arm-w0/m1/m2/m3/
  g1/g2/g3.log, restore.log, verdict-t2stack.json) + the docs/PLAN.md OUTCOME
  entry at EOF.
- The committed raw tree IS the re-runnable instrument: the parent re-runs
  parse-t2stack.py OFFLINE on w-main/ and reproduces verdict-t2stack.json
  digit-exact (the parser's raw re-derivation path independently re-parses the
  RAW arm logs — 0 mismatches against the csv columns is itself part of the
  verification).
- Commit sequence: pre-reg FIRST (2174150), skeleton (a9311af), parser
  (8871c8f), window instrument (4a55e25), build-complete (94a30a0), window
  tree (02ca7a4), record + PLAN.md OUTCOME + lane-close (final). Pushed to
  origin (Gitea) at every step; PR opened for parent verify+merge — NOT
  self-merged.

---

## 9. Addendum 2026-12-21 (post-record): confirmatory re-run adjudication — PERSISTS (the flag stays as landed)

[BOUNDED DATED ADDENDUM — the AMEND precedent: annotate IN PLACE citing the
follow-up record + verdict; the record above (§3 verdict REGRESSION-FLAGGED +
underpowered-to-resolve, §7 named follow-up) is UNCHANGED, never rewritten.]

The §7-named confirmatory re-run ran 2026-12-21 21:12-21:19Z (window
w-confirm; record results/t2-confirm-20261221/, branch
results/t2-confirm-20261221, PR for parent verify+merge) on the preserved
build — shas re-verified intact at dispatch AND in-window (bench 17646aeb...
+ lib ffb4da3d... == this record's §2 stamps; no rebuild) — under the
IDENTICAL protocol, with the adjudication contract machine-fixed and committed
pre-data (that record's PRE-REGISTRATION.md §3, commit 76c29ef, before any
window opened).

Result: the pp512 cell came back MIXED AGAIN — m1 853.30±50.81 / m2
1039.89±20.55 / m3 985.84±79.11 (median 985.84; 1 fast + 2 slow class split;
cross-run rel-sd 19.44% ≈ this window's 20.67%; both pre-registered MIXED
triggers fired — class split AND spread > 10%). The ~880 slow class did NOT
reproduce as a stable class (the below-floor runs read 853/986 — outside this
window's 873-885 class), and the fast class did NOT collapse tight (1039.89,
-2.4% vs the reference median). NEITHER landing of the user's binary fired.
All gates green (40/40 probes QUIET 3.32-3.56; tg128 NEUTRAL again — median
47.01, -0.76% vs the primary reference, guard PASS; zero violators; raw
re-derivation 0 mismatches).

ADJUDICATION (machine-applied per the pre-registered contract): **PERSISTS** —
the underpowered-to-resolve status of this record PERSISTS; the REGRESSION
flag stays AS LANDED (never laundered). The recurrence pattern across the two
windows IS data (follow-up record §3.4): two consecutive identical-protocol
windows on this stack read pp512 bimodal-ish with ~19-21% cross-run spread,
oscillating (non-monotonic) sequences, position-unlocked fast runs (m1 in
this window, m2 in the follow-up), clean devices, and healthy tg128
throughout — strengthening the "stateful pp512 split" reading over a one-off
regime artifact; both §6.1 hypothesis families remain live. New mechanism
observations (pre-registered, observation-only, never gate inputs): per-arm
rail power FLAT across slow/fast cells within ~1 W / ~3% (no decisive
power-state separation at the 1 Hz energy-counter resolution; direction
weakly consistent with a lower-power slow state — not resolvable; rules out
only a LARGE power-cap state difference); dmesg clean (zero wedge/timeout
events; 1 benign fb-helper workqueue warning). The cooldown-idle variant was
pre-registered conditional on the slow class reproducing — it did NOT (m2
fast) — so it honestly skipped (its budget check passed at 385s <= 480s; the
class check was the blocker); the mechanism stays open and a future
cooldown-conditioned probe remains a named option.

What a decisive adjudication would need (options, not commitments): n>=5-6
invocations per window (the n=3 recipe has now shown 2/2 windows underpowered
on pp512 — the instrument itself is the resolution limit), and/or inter-arm
idle/hysteresis control, and/or host-side thermal observation (the user's
Proxmox-console lever — the only direct test of §6.1 hypothesis (a)). The
adoption posture is unchanged under all three adjudication outcomes: T2 stays
out of the shipping critical path (the §5 recommendation stands); serving
stays on the stamped T1-only build.