# F-EP2 E2E r4 — verdict-grade product number: **+4.0% tg128 (POSITIVE), VERDICT-GRADE**

**STATUS: LANDED (rc=0).** The contract is IMPL-LOG.md **D15** (pre-registered
BEFORE any data) + **D16** (the result); this file is the lane's record of
outcome. History context: r1 VOID (D10) / r2 −5.9% report-only (D12) / r3
rc=3 (D12) — r4 is the FIRST verdict-grade E2E measurement of the F-EP2
campaign, and it is positive.

**ERA BOUNDARY (stamped per the D12 era rule)**: NEW ERA — 2026-12-11
~01:25:14Z host reboot + KVM affinity restructure (3/4 host cores pinned
EXCLUSIVELY to this VM). Absolute rates (t/s, tok/J, W0 anchors) are NOT
comparable across the boundary; same-window RATIOS remain the claim.
**FLOOR AMENDMENT (05:4xZ, cited)**: the neighbor KVM VMs were suspended
~05:2xZ; the baseline's 6.5-8.5s "idle floor" was neighbor-VM tax
(suspendable), not inherent KVM overhead (PLAN.md 05:4xZ; regime record
results/2026-12-11-new-era-baseline/). Parent probes 05:33-05:35Z
5.37/5.39/5.80 = three consecutive ≤6.2 => the floor BELOW the QUIET bar;
the user commits to ~8-10h quiet (to ~13:30-15:30Z). r4 ran inside that
secured window.

## 0. Charter + history (cite, never re-derive)

results/fe-p2-design/RESULTS.md §5 (r1/r2/r3 stamps + D10/D11 attribution)
+ §7 (ADOPTION HOLD) + §8 (F1-retry DEFER); IMPL-LOG D12 (tightened
all-arms-QUIET + re-run budget max-2 with -b2 replacement) + D13 (archgate
watch) + D14 (sibling-gated acquisition — the sibling lane's form); PLAN.md
05:4xZ (dispatch + floor amendment + three-lane mesh); scripts/
fep2_e2e_ab.sh (merged driver — gates byte-identical in r4's
scripts/fep2_e2e_r4.sh) + scripts/fep1_perf_ab.sh (A-B-A pattern).

## 1. Campaign + acquisition

- **Driver**: scripts/fep2_e2e_r4.sh = the merged tightened driver (gates, W0
  anchor, per-arm probe pre/post, energy tok/J, re-run loop, rc semantics
  BYTE-IDENTICAL) + the seven D15 pre-registered deltas (sibling-gated
  QUIET-only acquisition; sibling/archgate stamps with self-exclusion;
  pre-arm sibling wait; smoke preflight w/ rc=4 class; explicit
  GGML_SYCL_FEP2=*** on treat/w0; stack.txt preserve+append; fresh OUT).
  Gate logic dry-run-verified against r3's REAL logs pre-launch (reproduced
  the recorded r3 verdict exactly — evidence/dryrun-prelaunch.md).
- **Co-scheduled launch**: the W4/W5 batch-serving sibling held the window
  (acquired 06:05:43Z, cells C2→C3→C4→C1). A neutral-named self-scheduling
  wrapper (scripts/r4_launch_when_clear.sh) waited it out — 26 wait cycles
  06:08:20-06:33:21Z — and exec'd the pre-registered driver UNCHANGED at
  06:34:21Z ("sibling CLEAR"). Their campaign completed 06:33:22Z
  (probe-post-campaign 5.62s QUIET). Preflight passed (smoke.log, rc=0).
- **Acquisition 06:36:00Z: CLEAN OPPORTUNITY** — 2-consecutive wait-probes
  ≤6.2s (dips=2/2, final 5.42s QUIET), sibling clear at BOTH points + final
  re-check, sib_waits=0, archgate=no. Fired at the FIRST clean pair; the 90-min
  cap went almost entirely unused (the serialization happened in the wrapper,
  by design — D15 addendum 2).
- **Campaign 06:36:05-06:41:34Z (5.5 min)**: W0 anchor + A-B-A
  (ctrl-1/treat-1/ctrl-2/treat-2/ctrl-3/treat-3), REPS=3, -ngl 99 -fa 1,
  ARM_TIMEOUT=300 (walls 35-38s), R3_TIGHT=1, MIRRORS=2. rc=0;
  e2e.done=0; window_class.txt=QUIET.

## 2. Per-arm table (committed raw evidence/host-tree/; tg re-extracted from
the arm LOGS at record time — labels verified, not just arithmetic)

| arm | which | tg128 (t/s) | probe pre/post (s) | class-post | sibling | archgate | rc | wall |
|---|---|---|---|---|---|---|---|---|
| w0-ctrl | w0 | **44.12** | 5.39/5.37 | QUIET | no/no | no/no | 0 | 38s |
| ctrl-1 | ctrl | 40.01 | 5.45/5.47 | QUIET | no/no | no/no | 0 | 38s |
| treat-1 | treat | 43.59 | 5.59/5.39 | QUIET | no/no | no/no | 0 | 37s |
| ctrl-2 | ctrl | 42.86 | 5.59/5.33 | QUIET | no/no | no/no | 0 | 35s |
| treat-2 | treat | 44.00 | 5.56/5.34 | QUIET | no/no | no/no | 0 | 36s |
| ctrl-3 | ctrl | 43.37 | 5.97/5.51 | QUIET | no/no | no/no | 0 | 35s |
| treat-3 | treat | 43.65 | 5.78/5.56 | QUIET | no/no | no/no | 0 | 35s |

EVERY probe (pre AND post) ≤6.2s — the tightened all-arms-QUIET discipline
satisfied on the FIRST pass; the re-run budget went UNUSED (band check OK, no
-b2 rows). **W0 anchor 44.12 = TOP of the healthy QUIET class 42-44** — window
quality confirmed by the anchor, not just the sha probe (covers the r1
lesson's GPU-contention blind spot; no w0_below_floor warning fired).
sibling=no/no + archgate=no/no on ALL arms: the W4/W5 campaign ended BEFORE
acquisition — zero overlap anywhere in the campaign; the three-lane mesh
serialized cleanly via the wrapper (overlap would have been stamped, not
auto-voided — D14/D15 rule; it never arose).

## 3. Gate arithmetic (independently recomputed from committed raw logs —
exact match with the driver's gate output)

- Controls [40.01, 42.86, 43.37] → mean_control=**42.08**, drift=(43.37−
  40.01)/42.08=**7.98% ≤10%** ✓, min control **40.01 ≥15** ✓.
- Treats [43.59, 44.00, 43.65] → treat_mean=**43.75**.
- **ratio = 43.75/42.08 − 1 = +3.96% → +4.0% => VERDICT-GRADE (POSITIVE)**.
- Band check (D12): OK — every final arm QUIET (no -b2 replacements existed).
- **ctrl-1 note (NO surgery — the r1 lesson)**: ctrl-1 (40.01) sits 2.85-3.36
  t/s below the other controls; probes QUIET, stamps clean, wall normal.
  Within the pre-registered gate (drift 8.0% ≤10%) — gates fire, no post-hoc
  arm surgery; the number stands as measured. Treat arms tightly clustered
  (0.93% spread); the ctrl spread is what the drift gate measured and passed.
- **tok/J (energy2 pkg rail, whole-window-mean convention; estimate)**: ctrl
  1.935/2.132/2.127, treat 2.137/2.163/2.086, w0 2.076 (W_pkg 20.1-21.3 W,
  W_card 30.9-32.9 W). Treat mean 2.129 vs ctrl mean 2.065 = **+3.1% energy
  efficiency** — consistent with +4.0% speed at comparable power (F-EP1
  precedent: tok/J moved with t/s). New-era absolutes; not cross-era
  comparable.

## 4. Provenance verification (05:47-05:57Z pre-launch; re-stamped in the
evidence tree's stack.txt at 06:34:23Z launch — full detail IMPL-LOG D15)

- Tree ~/llama.cpp_mainline @ **b2f3b8b0d** branch **fep2-codebook-dot**
  (stack stamp: tree-pin=b12992-11-gb2f3b8b0d); built artifacts = gated
  5b2666507 forms (pre-amend build; explicit env dominates the default per
  §7 — treat/w0 ran GGML_SYCL_FEP2=*** ctrl's pre-patch lib has no knob
  reader: verified knob-string count 0 vs 1).
- ctrl = ~/arc-infer-fep2/control (flat pre-patch snapshot): SHA256SUMSKey
  verified **5/5 OK** — bench 52d955d2…, libggml-sycl 3d22ddd2…/.1.1.1
  a4bd589b….
- treat = $TREE/build-sycl/bin (flat; RUNPATH-resolved): bench **52d955d2…
  byte-identical to ctrl's** (patch is lib-side; same mechanism + same shas as
  r2/r3 = instrument continuity), patched libggml-sycl.so.1 **78dd0353…**
  (≠ ctrl 3d22ddd2 = the F-EP2 patch). A/B resolution: ctrl arms prepend
  CTRL_DIR to LD_LIBRARY_PATH (beats RUNPATH); treat/w0 resolve the patched
  lib via RUNPATH.
- Model Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002 (11.87 GB); oneAPI setvars
  wrapped set +u/-u; trivial-kernel preflight passed (wedged-device history).

## 5. Verdict + implications (REPORT, don't decide)

**THE PRODUCT NUMBER: F-EP2 E2E = +4.0% tg128, VERDICT-GRADE, on a genuine
QUIET window** (acquisition + all 7 arms QUIET over 5.5 min, W0 top healthy
class, drift 8.0%, zero sibling/archgate overlap, no re-runs). Sign-history
closure: r2 −5.9% (report-only) and r3 +6.5% (directional) were opposite
signs = noise-domination confirmation (D12); r4 supersedes both as the first
verdict-grade measurement.

- **Sibling context (cite)**: F1-retry-r2 (same-binary knob A/B) landed
  VERDICT-GRADE rc=0 at 05:52:03Z, direction knob0-faster (clean pairs
  −0.51/−0.45 t/s ≈ −1%; pair-3 outlier −7.33 with a MARGINAL probe-pre) —
  their record owns the attribution details. The cross-binary E2E (+4.0%) vs
  same-binary knob (~−1% clean pairs) sign tension is D11's attribution
  caveat live (cross-binary carries rebuild effects within a few %): r4 is the
  PRODUCT number, F1 the ATTRIBUTION instrument — both halves on record.
- **Adoption (§7 hold)**: releases "only on a verdict-grade F1/E2E positive in
  a sustained quiet window". The E2E half is now a verdict-grade POSITIVE in a
  sustained QUIET window; the F1 half is verdict-grade NEGATIVE. Mixed
  evidence — the adoption decision is the parent/user's with both records in
  hand. This lane reports; it does not decide. The +3-8% design band
  (results/fe-p2-design/ honest conversion band) CONTAINS +4.0% — the
  measurement landed inside the predicted band.

## 6. Evidence + cleanup recipe

- Committed: results/fe-p2-e2e-r4/evidence/host-tree/ (22 files: progress/
  probes/arm_index/stack/window_class/bin_sha256/e2e.done/smoke.log + 7 arm
  logs + 8 energy CSVs) + evidence/wrapper-logs/ (wrapper monitor + launch
  log — the gate/tok-J stdout lives in the launch log: the wrapper exec'd the
  driver) + evidence/dryrun-prelaunch.md (+ the r3-corpus dry-run outputs).
- Host: ~/arc-infer-fep2/e2e-r4/ kept (small). **Cleanup recipe**: delete the
  host tree + ~/arc-infer-fep2/logs/e2e-r4-wrapper*.log after sha-recording
  (quality-axis precedent — the committed copy IS the record).
- Host end-state: no orphaned lane procs (driver+wrapper exited cleanly,
  verified 06:46-06:47Z); df 108G free (unchanged).
