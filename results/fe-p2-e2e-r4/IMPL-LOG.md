# IMPL-LOG — F-EP2 E2E r4 (verdict-grade product number, tightened all-arms-QUIET)

Lane: E2E r4 (slot 3 of the 3-lane cap; dispatched PLAN.md 05:4xZ entry).
Worktree: ~/arc-infer-wt/fep2-e2e-r4, branch fe-p2/e2e-r4 (base master 02df4f5).
Record dir: results/fe-p2-e2e-r4/ (OWN dir — zero file collision with the in-flight
F1-retry-r2 lane on results/fe-p2-design/; cited, never edited).

**ERA BOUNDARY + FLOOR AMENDMENT (mandatory header stamp)**: machine state =
NEW ERA (2026-12-11 ~01:25:14Z host reboot + KVM affinity restructure — 3/4 host
cores pinned EXCLUSIVELY to this VM; absolute rates NOT comparable across the
boundary; same-window ratios are the claim; RESULTS.md §5 era note). FLOOR
AMENDED 05:4xZ: the user SUSPENDED the neighbor KVM VMs (~05:2xZ) — the
baseline's 6.5-8.5s "idle floor" was NEIGHBOR-VM TAX (suspendable), not
inherent KVM overhead (PLAN.md 05:4xZ entry; regime record
results/2026-12-11-new-era-baseline/). Parent probes 05:33-05:35Z: 5.37/5.39/5.80
= three consecutive ≤6.2 => the floor is now BELOW the QUIET bar; the user
commits to keeping the host quiet ~8-10h (to ~13:30-15:30Z). r4 is the
verdict-grade re-measure that secured window exists for (history: r1 VOID D10,
r2 −5.9% verdict-grade DOWNGRADED report-only by user window judgment D12,
r3 rc=3 NOT-VERDICT-GRADE double-gate failure D12).

---

## D15 — r4 PRE-REGISTRATION (BEFORE any data of this lane; 2026-12-11 ~06:0xZ)

D-numbering: continues the global D-series (fe-p2-design IMPL-LOG D1-D13;
F1-retry-r2's dispatch layers = D14). Lane-local log = this file. Committed
BEFORE any r4 probe/arm data (host-ops rule 9; the R1-R12 ceremony).

### Charter (cite, never re-derive)

- results/fe-p2-design/RESULTS.md §5 (r1/r2/r3 stamps + D10/D11 attribution)
  + §7 (ADOPTION HOLD: default flips ON only on a verdict-grade F1/E2E
  positive in a sustained quiet window) + §8 (F1-retry DEFER; hold STANDS).
- results/fe-p2-design/IMPL-LOG.md D12 (tightened all-arms-QUIET rule; r3
  re-run budget: violator re-run max-2 total with pre-registered -b2
  replacement, both samples on record) + D13 (archgate co-tenant watch form;
  hunt-lesson conventions).
- scripts/fep2_e2e_ab.sh (the merged tightened driver — gate logic reused
  BYTE-IDENTICAL where marked below) + scripts/fep1_perf_ab.sh (A-B-A
  pattern) + scripts/fep2_knob_ab_r2.sh (the sibling lane's D14 sibling-gated
  acquisition form — protocol template, cited).
- PLAN.md 05:4xZ entry (this lane's dispatch + floor amendment + three-lane
  sibling mesh mandate) + results/2026-12-11-new-era-baseline/README.md
  (era characterization; idle band 5.53-7.46s pre-amendment).
- Predecessor stamps: r1 VOID (drift 24.8% mid-campaign degradation, D10);
  r2 VERDICT-GRADE −5.9% RATIO but report-only (three MARGINAL arms 6.2-6.9s,
  user window judgment D12); r3 rc=3 (drift 15.7% > 10% AND all 7 final arms
  MARGINAL 6.4-7.5s — old regime, floor above bar); F1-retry DEFER rc=2
  (81 probes, 0 dips, floor 6.95-8.58s — no-dip regime, D13).

### Instrument (no rebuild — verified; deltas pre-registered)

Driver `scripts/fep2_e2e_r4.sh` = merged `scripts/fep2_e2e_ab.sh` (gates +
W0 anchor + per-arm probe pre/post + energy tok/J + re-run loop + rc
semantics BYTE-IDENTICAL) with these PRE-REGISTERED deltas:

1. **Sibling-gated acquisition (D14 form, extended)**: wait-phase probes at
   POLL_S=60; acquisition fires iff 2 consecutive probes ≤6.2s AND sibling
   clear at both points (a sibling interruption RESETS the consecutive count —
   a clean opportunity requires a clean pair) + a final sibling re-check gates
   the launch itself. Bounded hunt cap **WAIT_MINUTES=90** (rationale: window
   secured 8-10h by user commitment; 90 = top of the dispatch's defensible
   60-90 band and the D13 precedent; the cap bounds ONLY the no-opportunity
   case — acquisition fires at the FIRST clean opportunity; no window-shopping
   beyond this one campaign). Cap expiry => honest DEFER rc=2.
2. **QUIET-only acquisition** (DELTA from the merged driver's STABLE tier):
   no STABLE fallback at deadline — a STABLE-window campaign can never satisfy
   the all-arms-QUIET verdict discipline (r3 demonstrated the rc=3 pattern:
   every arm MARGINAL 6.4-7.5s), so the STABLE tier would burn the re-run
   budget for a guaranteed non-verdict. Deadline => DEFER rc=2 (the dispatch's
   honest-DEFER semantics). The sibling lane's D14 script made the same delta.
3. **Sibling mesh stamps (dispatch mandate)**: sibling_check = ps bracket
   patterns `[s]parse_fa_batch|[l]lama-server|[l]lama-bench` (W4/W5) AND
   `[k]nob_ab|[f]ep2` (F1-retry-r2), with SELF-EXCLUSION (argv containing
   `e2e_r4`/`e2e-r4` = this lane — the [f]ep2 pattern would otherwise
   self-match this lane's own launcher). archgate_check = D13 form verbatim
   (gate procs `[m]ake|[b]ash|[c]url .prot` + `~/.archgate/run.*` fresh-mtime
   ≤10 min; archgate quiet since 04:56:47Z per dispatch, watch KEPT as cheap
   empirical insurance). EVERY arm stamped `sibling_active=yes/no` +
   `archgate_active=yes/no` (pre/post; arm_index.csv cols 8-9 + probes.log —
   the 7-col gate parsers read cols 1-7 only; dry-run verified before launch).
   Overlap is RECORDED, NOT auto-voiding — the 6.2 bar + class stamps decide.
4. **Pre-arm sibling wait**: before EVERY arm launch, ps-check; if a sibling
   is active, wait-and-retry (poll 30s, bounded SIB_ARM_WAIT=300s); if still
   active at the bound, launch anyway + stamp sibling_active=yes (the overlap
   is recorded; the per-arm probe gates decide its class).
5. **Smoke preflight (wedged-device history; newera_baseline.sh pattern)**:
   BEFORE the wait phase — a trivial REAL kernel (`llama-bench -p 0 -n 8 -r 1
   -ngl 99 -fa 1`, treat config: TREAT_DIR binary + RUNPATH-resolved patched
   lib + GGML_SYCL_FEP2=*** 240s cap), gated on sibling clear (bounded
   180s wait; expiry => DEFER rc=2, stamp the reason). Enumeration alone is
   NOT sufficient. Preflight fail => **rc=4 DEVICE-SUSPECT** (a third honest
   class, distinct from rc=2 window-DEFER and rc=3 arm-band; pre-registered
   here, never observed in the r1-r3 history).
6. **Explicit knob state**: treat/w0 arms run with `GGML_SYCL_FEP2=***
   exported explicitly (env DOMINATES the compiled default per RESULTS.md §7 +
   the dispatch's instrument note; the built lib is the 5b2666507 form,
   compiled default 1 — explicit =1 is behaviorally identical to r2/r3's
   compiled-default runs and makes the product state unambiguous: F-EP2 ON).
   ctrl arms: pre-patch lib has NO knob reader (verified: knob-string count
   0 in control lib vs 1 in patched lib) — env inert there, left unset
   (matches r2/r3).
7. **OUT**: `~/arc-infer-fep2/e2e-r4/` (fresh subdir — e2e/e2e-r1-void/e2e-r3/
   f1-retry* evidence never clobbered; OUT-override convention).

### Campaign parameters (pre-registered)

REPS=3, MIRRORS=2 (7 arms: w0-ctrl anchor + ctrl-1/treat-1/ctrl-2/treat-2/
ctrl-3/treat-3 A-B-A), ARM_TIMEOUT=300 (r3 precedent; r3 wall_s 39-59s/arm),
R3_TIGHT=1, QUIET_PROBE=6.2, STABLE_PROBE n/a (QUIET-only), POLL_S=60,
WAIT_MINUTES=90, GATE_TPS=15, MODEL=Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002
(verified present, 11.87 GB), TREE=~/llama.cpp_mainline, CTRL_DIR=~/
arc-infer-fep2/control, TREAT_DIR=$TREE/build-sycl/bin.

### Verdict rules (D12-carried, unchanged)

- **VERDICT-GRADE iff** EVERY arm (W0 + all ctrl/treat + any -b2 replacements)
  probe-post ≤6.2s (ZERO MARGINAL tolerance) AND every control ≥15 t/s AND
  control-drift ≤10% (the conventional gates stand).
- Violator handling (r3-pre-registered budget): each violating arm re-run ONCE
  (label -b2; pre-registered replacement — the re-run REPLACES the base for
  gate computation; both samples on record; NOT arm surgery); budget **max 2
  re-runs total**; re-run also violating OR window lost => violation stands =>
  NOT-VERDICT-GRADE-ARM-BAND rc=3 (DEFER semantics).
- rc: 0 = campaign ran + gates evaluated (verdict either sign); 2 = DEFERRED
  (no clean opportunity within the cap — VALID outcome, retry open); 3 =
  NOT-VERDICT-GRADE-ARM-BAND; 4 = DEVICE-SUSPECT (preflight fail).
- Window-class stamps: acquisition class recorded in window_class.txt; the
  PER-ARM class-post stamps are the campaign truth (acquisition stamps ≠
  campaign truth — the r1 lesson). W0 anchor <34.9 t/s => window-SUSPECT
  caveat appended (the driver's warning stands; the sha-probe measures system
  load, not GPU contention).
- Verdict implications (REPORT, don't decide): a verdict-grade r4 (either
  sign) completes the F-EP2 product story and feeds the adoption decision
  (RESULTS.md §7 hold; the in-flight F1-retry-r2 lane is the other half of
  that evidence). Negative/unresolved/defer keeps the hold, recorded honestly.

### Provenance verification (DONE pre-launch, 2026-12-11 05:47-05:57Z — cited)

- Host tree: ~/llama.cpp_mainline @ **b2f3b8b0d** branch **fep2-codebook-dot**
  (verified live; patch = common.hpp +14 / mmvq.cpp +39; source default at
  common.hpp:843 = 0 — the §7 amendment; the BUILT artifacts pre-date the
  amend => gated 5b2666507 forms, compiled default 1, explicit env dominates).
- ctrl = ~/arc-infer-fep2/control (flat pre-patch snapshot, Dec 10 04:24-04:30):
  **SHA256SUMSKey verified 5/5 OK** 05:53Z — llama-bench 52d955d2…,
  libggml-sycl.so/.1/.1.2.0 3d22ddd2…, .so.1.1.1 a4bd589b…; knob string
  GGML_SYCL_FEP2 count **0** (pre-patch, as expected).
- treat = $TREE/build-sycl/bin (flat; RUNPATH = that dir — verified via
  readelf): llama-bench **52d955d2… BYTE-IDENTICAL to ctrl's bench** (the
  patch is lib-side; same mechanism as r2/r3 — their bin_sha256.txt records
  match the current shas = instrument continuity), patched
  libggml-sycl.so.1.2.0 **78dd0353…** (Dec 10 23:14 build; ≠ ctrl's
  3d22ddd2 = the F-EP2 patch); knob string count **1** (knob present).
  A/B resolution: ctrl arms prepend CTRL_DIR to LD_LIBRARY_PATH (beats
  RUNPATH => pre-patch lib); treat/w0 arms resolve the patched lib via
  RUNPATH. r3 arm wall_s 39-59s => ARM_TIMEOUT=300 ample.
- oneAPI setvars sourced wrapped in `set +u`/`set -u` (the driver does this).
- Disk: 108G free at 05:47Z (df checked; evidence trees are small).

### Host-ops discipline (standing rules)

Detached launch = timeout-25-wrapped ssh + setsid nohup + verify in a SEPARATE
ssh call; explicit PIDs only (bracket pgrep patterns, never pkill -f); env
knobs exported INSIDE the launcher + effective config verified post-launch
(stack.txt + progress.log head); leading-numeric regex for bench numbers +
parser/gate dry-run against REAL log lines before launch (r3's real tg128
lines + arm_index.csv = the dry-run corpus); leading-numeric extraction from
the arm CSVs; no orphaned procs at close (cleanup recipe recorded).

### Evidence conventions

Host tree ~/arc-infer-fep2/e2e-r4/ kept; committed evidence copy under
results/fe-p2-e2e-r4/evidence/ (progress/probes/arm_index/stack/window_class/
bin_sha256/arm logs/energy CSVs/gate output — all small); cleanup recipe
recorded at close (host tree + launch log; delete-after-sha-recording per the
quality-axis precedent).

### D15 addendum 2 — launch sequence + sibling context (2026-12-11 06:0x-06:1xZ)

- **F1-retry-r2 (sibling lane) LANDED: rc=0 VERDICT-GRADE at 05:52:03Z** —
  clean opportunity acquired 05:46:22Z (dips=2/2, sib_waits=0); arms k1
  43.67/43.47/36.32 vs k0 44.18/43.92(b2)/43.65 t/s; k0-p2 violator (MARGINAL
  7.73s; sibling proc 51868 present) replaced by k0-p2-b2 QUIET 5.49s 43.92;
  all final arms QUIET; their record owns the verdict details (citation only
  here — results/fe-p2-design/ is theirs, zero-collision rule). The
  adoption-hold evidence half (§7) has landed alongside this lane's E2E half.
- **W4/W5 (sibling lane) acquired the window 06:05:43Z** (hunt probes
  5.34/5.32 QUIET x2) — batch-serving cells C2→C3→C4→C1 (llama-server,
  ctx≤32768, n_predict=128), wrapper resident for the campaign, arms ~2-3 min
  each; ETA ~06:50-07:20Z. Their sibling check ([k]nob_ab|[f]ep2, script
  line 72) will stamp my driver on their arms once launched (overlap recorded,
  not auto-voiding — symmetric courtesy confirmed; their arms at 06:08Z still
  reading QUIET 5.35/5.47 under their own load = floor below bar holds).
- **My launch: self-scheduling wrapper** (scripts/r4_launch_when_clear.sh →
  host ~/arc-infer-fep2/r4_launch_when_clear.sh; launched detached 06:08:20Z,
  pid 59262 setsid-verified, monitor logs/e2e-r4-wrapper.log, bound 180min
  honest expiry): NEUTRAL name (matches no sibling pattern while waiting),
  waits for sibling clear (poll 60s), then execs the pre-registered driver
  UNCHANGED. Rationale: launching the driver directly while the W4/W5 wrapper
  is resident would trip the D15 preflight sibling gate (180s => rc=2 DEFER)
  before the hunt — the wrapper serializes behind the in-window sibling
  (co-scheduling: "physics serializes, no lockfile needed") with ZERO change
  to the driver's pre-registered rules; the window is secured for hours, so
  serialization costs nothing against the 90-min cap.
- **Expected timeline**: handoff ~06:50-07:20Z => preflight => acquisition
  ~2-4min (window live, floor below bar) => campaign 7 arms ~10-20min =>
  verdict ~07:10-07:50Z — inside the secured window (~13:30-15:30Z). Wrapper
  live-state verified 06:08:48Z: monitor "sibling active: 56732 — waiting";
  driver OUT not yet created (correct).

### D16 — R4 CAMPAIGN RESULT: VERDICT-GRADE, RATIO +4.0% (POSITIVE) — 2026-12-11 06:34-06:42Z

**THE F-EP2 E2E PRODUCT NUMBER AT VERDICT-GRADE: +4.0% tg128 (treat/post-patch
FASTER), on a genuine QUIET window, all-arms-QUIET (zero MARGINAL), zero
sibling/archgate overlap, no re-runs needed. rc=0.** First verdict-grade E2E
number of the F-EP2 campaign history (r1 VOID D10 / r2 −5.9% report-only D12 /
r3 rc=3 D12 — both prior "verdict-grade" attempts failed window discipline).

- **Launch**: wrapper waited out the W4/W5 sibling campaign (26 min: 26
  "sibling active" wait lines 06:08:20-06:33:21Z in wrapper-logs/
  e2e-r4-wrapper.log; their campaign completed 06:33:22Z probe-post-campaign
  5.62s QUIET), then "sibling CLEAR — execing r4 driver" 06:34:21Z. Preflight
  passed (smoke.log; trivial kernel rc=0 — the preflight's success criterion).
- **Acquisition 06:36:00Z: CLEAN OPPORTUNITY** — wait-probe 5.42s class=QUIET,
  dips=2/2 (BOTH wait-probes ≤6.2), sibling clear at both points + final
  re-check, sib_waits=0, archgate=no. Fired at the FIRST clean pair (window
  live; zero sibling waits in my wait phase — the serialization happened in
  the wrapper, by design).
- **Campaign 06:36:05-06:41:34Z (5.5 min), 7 arms all rc=0** (committed raw
  evidence/host-tree/; tg values re-extracted from the arm LOGS at record time
  — labels verified, not just arithmetic):

  | arm | tg128 | probe pre/post | class-post | sibling | archgate |
  |---|---|---|---|---|---|
  | w0-ctrl | **44.12** | 5.39/5.37 | QUIET | no/no | no/no |
  | ctrl-1 | 40.01 | 5.45/5.47 | QUIET | no/no | no/no |
  | treat-1 | 43.59 | 5.59/5.39 | QUIET | no/no | no/no |
  | ctrl-2 | 42.86 | 5.59/5.33 | QUIET | no/no | no/no |
  | treat-2 | 44.00 | 5.56/5.34 | QUIET | no/no | no/no |
  | ctrl-3 | 43.37 | 5.97/5.51 | QUIET | no/no | no/no |
  | treat-3 | 43.65 | 5.78/5.56 | QUIET | no/no | no/no |

  EVERY probe (pre AND post) ≤6.2s — the tightened D12 all-arms-QUIET
  discipline satisfied on the first pass; the re-run budget went UNUSED
  (band check OK, no -b2 rows). W0 anchor 44.12 = TOP of the healthy QUIET
  class 42-44 — window quality confirmed by the anchor, not just the sha
  probe (the r1 lesson's GPU-contention blind spot is covered).
- **Gate arithmetic (independently recomputed from committed raw logs —
  exact match)**: controls [40.01, 42.86, 43.37] mean_control=42.08,
  drift=7.98% ≤10% ✓, min control 40.01 ≥15 ✓; treats [43.59, 44.00, 43.65]
  treat_mean=43.75; **ratio=+3.96% → +4.0% => VERDICT-GRADE (positive)**.
- **tok/J (energy2 pkg rail, whole-window-mean convention)**: ctrl
  1.935/2.132/2.127, treat 2.137/2.163/2.086, w0 2.076 (W_pkg 20.1-21.3 W,
  W_card 30.9-32.9 W) — treat mean 2.129 vs ctrl mean 2.065 = +3.1% energy
  efficiency, consistent with +4.0% speed at comparable power (F-EP1
  precedent: tok/J moved with t/s).
- **Stamps**: window_class.txt=QUIET (acquisition; per-arm class-post stamps
  are the campaign truth — consistent: all QUIET). sibling=no/no +
  archgate=no/no on ALL 7 arms (the W4/W5 campaign ended BEFORE my
  acquisition — zero overlap; the three-lane mesh serialized cleanly via the
  wrapper). e2e.done=0.
- **ctrl-1 note (NO surgery — the r1 lesson)**: ctrl-1 (40.01) sits 2.85-3.36
  t/s below the other controls; its probes were QUIET (5.45/5.47), stamps
  clean, wall 38s normal. It is within the pre-registered gate (drift 8.0%
  ≤10%) — gates fire, no post-hoc arm surgery; the number stands as measured.
  Treat arms are tightly clustered (43.59-44.00, 0.93% spread); the ctrl
  spread (3.36 t/s) is what the drift gate measured and passed.
- **Sign history closure**: r2 −5.9% (report-only, three MARGINAL arms) and
  r3 +6.5% directional (rc=3, all-MARGINAL window) were opposite signs =
  noise-domination confirmation (D12 close). r4 is the FIRST verdict-grade
  measurement — positive, +4.0%, clean window, clean stamps.
- **Sibling context (cite; their records own the details)**: F1-retry-r2
  (same-binary knob A/B) landed VERDICT-GRADE rc=0 at 05:52:03Z, direction
  knob0-faster (clean pairs −0.51/−0.45 t/s ≈ −1%; pair-3 outlier −7.33 with
  k1-p3 MARGINAL probe-pre 6.98). The cross-binary E2E (+4.0%) vs same-binary
  knob (~−1% clean pairs) sign tension is D11's attribution caveat live
  (cross-binary carries rebuild effects within a few %); r4 is the product
  number, F1 the attribution instrument — BOTH halves now on record.
- **Verdict implications (REPORT, don't decide — §7)**: the adoption hold
  releases "only on a verdict-grade F1/E2E positive in a sustained quiet
  window". The E2E half is now a verdict-grade POSITIVE (+4.0%) in a
  sustained QUIET window (acquisition + all 7 arms QUIET over 5.5 min, W0 top
  class); the F1 half is verdict-grade NEGATIVE (knob0-faster). Mixed
  evidence — the adoption decision is the parent/user's with both records in
  hand. This lane reports; it does not decide.
- **Host end-state**: driver + wrapper exited cleanly (verified 06:46-06:47Z:
  no fep2_e2e_r4 / lane llama-bench procs; a transient -n 512 bench seen at
  06:46Z was another lane's, gone by 06:47Z). df 108G free (unchanged).
  Evidence: host tree ~/arc-infer-fep2/e2e-r4/ (22 files, kept) + committed
  copy evidence/host-tree/ + evidence/wrapper-logs/ (wrapper monitor +
  launch log — the gate/tok-J stdout lives in the launch log because the
  wrapper exec'd the driver). Cleanup recipe: delete the host tree +
  logs/e2e-r4-wrapper*.log after sha-recording (all small; the committed copy
  IS the record — quality-axis precedent).
