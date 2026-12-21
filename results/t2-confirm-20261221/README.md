# results/t2-confirm-20261221/ — T2 CONFIRMATORY re-run lane: adjudicating the
# #126 pp512 REGRESSION flag on the preserved T1+T2 build

**Record**: the confirmatory re-run the #126 stack-test record named as its
follow-up (results/t2-stack-20261221/README.md §7: "a confirmatory QUIET
window, same binary (~/llama-t2-stack build preserved at the recorded shas),
same recipe, n=3 — if the bimodality reproduces ... it is a real T1+T2 stack
property and the REGRESSION flag stands as verdict-grade; if it collapses to
a tight class (~1065 or ~880), the first window was a regime artifact").
Mandate: docs/PLAN.md decision-log entry "2026-12-21 20:57Z" (master
685b9ca). User decision (2026-12-21 ~20:55Z, clarify interview, verbatim):
"Confirmatory re-run first — a lane on the preserved build (~/llama-t2-stack)
+ a fresh QUIET window: if the ~880 class reproduces it is a real stack
property (flag stands); if it collapses to ~1068 it was a regime artifact
(re-adjudicate NEUTRAL)".

STATUS: **COMPLETE 2026-12-21** — verdict: **PERSISTS** (the third landing of
the pre-registered contract, PRE-REGISTRATION.md §3, committed pre-data
76c29ef) — the #126 pp512 cell came back MIXED AGAIN: m1 853.30 / m2 1039.89
/ m3 985.84 (median 985.84; 1 fast + 2 slow class split; cross-run rel-sd
19.44% ≈ the #126 window's 20.67%; both pre-registered MIXED triggers fired —
class split AND spread > 10%). The ~880 slow class did NOT reproduce as a
stable class (the below-floor runs read 853/986 — outside the historical
873-885 class), and the fast class did NOT collapse tight (1039.89, -2.4% vs
the reference median). NEITHER landing of the user's binary fired; the
underpowered-to-resolve status PERSISTS and the #126 REGRESSION flag stays
AS LANDED (never laundered), carried by the bounded dated addendum on
results/t2-stack-20261221/README.md §9. The tg128 side is NEUTRAL again
(median 47.01; -0.76% vs the primary reference, guard PASS). All gates green
(40/40 probes QUIET 3.32-3.56, all arms rc=0, zero violators, raw
re-derivation 0 mismatches). Serving end state: UP + healthy + pidfile==live
(395s down-interval, budget ~10 min). The recurrence pattern across the two
windows IS data — it strengthens the "stateful pp512 split" reading over a
one-off regime artifact (§3.4, §6).

## 0. What this lane did (the decision of record)

The #126 window (2026-12-21 20:35-20:42Z) came back BIMODAL on pp512
(m1 1068.52 = reference class vs m2/m3 884.48/873.75 = a stable slower
class; cross-run range/mean 20.67% = 4x the ±5% band basis). The
pre-registered median (884.48) fired the REGRESSION band (< floor 1012.36)
but the window was UNDERPOWERED-TO-RESOLVE — the pre-reg bands were
calibrated for a ±5% resolution the window did not carry. The user's
decision: adjudicate it with a confirmatory re-run on the preserved build
under an identical protocol, BEFORE any adoption discussion. This lane ran
exactly that: the preserved #126 build (NO rebuild — shas re-verified intact
at dispatch AND in-window), the identical W-main protocol (n=3 verdict
invocations + w0 + preflight/warmup absorber + g-arms), a fresh QUIET window,
and the adjudication contract machine-fixed and committed BEFORE any data
(PRE-REGISTRATION.md, commit 76c29ef).

The adjudication rules (pre-reg §3, machine-fixed): pp512 median >= 1012.36
=> REGIME-ARTIFACT (flag re-adjudicated NEUTRAL via a bounded in-place dated
addendum); median < 1012.36 AND consistent with the slow class ([850, 950],
the historical 870-885 readings) => REAL-STACK-PROPERTY (flag stands
CONFIRMED); still bimodal/mixed (class split OR cross-run rel-sd > 10%) =>
PERSISTS (the underpowered status persists; the new evidence is recorded
honestly; the flag stays as landed). The MIXED test takes precedence (a
high-spread window is underpowered in BOTH directions — the #126 class; the
precedence is disclosed in the pre-reg because the task's rules 1 and 3 can
conflict on an all-fast high-spread window).

## 1. The instrument (preserved — NO rebuild)

- Host worktree ~/llama-t2-stack, detached at ba6a8fac886347fd7821b7656e9158a18c66396d
  (stack cfba3269f T1-synced + the 3 T2 picks e5e518b5f/b8f1255f0/ba6a8fac8;
  bench stamp "ba6a8fac8 (13023)"; F16=ON) + its build-sycl/bin. PRESERVED as
  the instrument — the #126 record cites it; this lane neither deleted nor
  rebuilt it.
- **Dispatch-time sha re-verification** (2026-12-21 ~21:0xZ, before any data):
  llama-bench sha256 17646aebb0f149a4a0d47877ad2a2b4512e0fc9a76aa744d9d698b3abf8f5f46
  == the #126 record's §2 stamp; libggml-sycl.so.1.2.0 sha256
  ffb4da3dd614ec04be6f94585d11b51e637f951595b74969c2f2d59b877b8f25 == the #126
  stamp; git HEAD == ba6a8fac8... BOTH MATCH — instrument intact, no rebuild
  (a rebuild would have been ~30 min + disk; the pre-reg's STOP-AND-REPORT
  path was not needed).
- **In-window re-verification** (w-confirm/stack.txt, window start 21:12:1xZ):
  both shas re-stamped identical (raw/run-20261221/w-confirm/stack.txt); the
  runtime build stamp "build: ba6a8fac8 (13023)" + "GGML_SYCL_F16: yes" in
  every arm log (the F16 silent-FP32 trap gate, green).
- Model: ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf (+ -00002);
  bench = plain -ngl 99 (no -ot) — byte-identical recipe to #126.
- Instruments: t2confirm-window.sh + parse-t2confirm.py — copied+adapted from
  the #126 committed set into the fresh host OUT dir ~/upstream-reverify/t2-confirm/
  (w-main never clobbered; both records cite their own). Adaptations D1-D6
  (PRE-REGISTRATION.md §2): all ADDITIONS, zero removals — the energy
  sampler, dmesg delta, conditional cooldown-idle phase, [n]vtop sibling
  pattern, window.rc marker, window label. The parsing layer is verbatim
  (#126's U+00B1 / leading-numeric / position-based-csv / raw-re-derivation
  machinery, dry-run digit-exact vs the #126 w-main tree INCLUDING the
  correct PERSISTS classification of the old bimodal window — the dry-run
  artifact was removed from the #126 dir after validation).

## 2. The measurement (window w-confirm)

Window 2026-12-21 21:12:20-21:19:25Z (7m05s total; serving-down interval
**395s** vs the ~10-min budget — the #126 original incurred 409s). QUIET
acquired 21:12:59Z (33s after acquisition start; 2 consec: 3.50/3.48 — the
same class as the #126 window's 32s/3.47/3.46). All 7 arms rc=0 + preflight
rc=0 + warmup rc=0. **All 40 probe readings QUIET (3.32-3.56s: 35 per-arm +
3 post-battery in probes.log, 2 acquisition in window_class.txt), zero band
excursions** — the per-arm stamps ARE the campaign truth (RELEASE-GATES §3.2).
Sibling stamps at every boundary: idle qemu-ga + dockerd only (the known
sibling runtime; the productize sibling was HOST-FREE as briefed — no chunker
activity at any stamp; the lane's own launch wrapper 81091 self-appears in
the stamps, honestly attributable, not sibling load).

Bench recipe (byte-identical shape to #126): `llama-bench -m <UD pair> -ngl 99
-fa 1 -p 512 -n 128 -r 3` (pp512+tg128 cells) + `-p 0 -n 128 -r 3` (tg-pure,
REPORT-ONLY), zero-config, one setvars'd shell, RUNPATH-isolated (ldd-verified
in w-confirm/stack.txt).

Arm sequence + readings (raw lines in w-confirm/arm-*.log; machine verdict in
w-confirm/verdict-t2confirm.json):

| arm | role | pp512 (mean ± sd, rel-sd) | tg128 (mean ± sd, rel-sd) | probes |
|---|---|---|---|---|
| preflight | device-health (-p 0 -n 8 -r 1) | — | tg8 36.34 | rc=0 |
| warmup-absorber | first-use-JIT absorber (-p 512 -n 8 -r 1, LABELED not-verdict) | 873.35 ± 0.00 (1 rep) | tg8 43.81 | rc=0 |
| w0 | anchor (-p 512 -n 128 -r 3) | 928.77 ± 94.39 (10.16% — rep-1-slow class; see §6.2) | **46.85 ± 0.59 (1.26%)** | 3.37-3.50 QUIET |
| m1 | measured 1 | **853.30 ± 50.81 (5.95%)** | 46.34 ± 0.33 (0.71%) | 3.41-3.55 QUIET |
| m2 | measured 2 | **1039.89 ± 20.55 (1.98%)** | 47.01 ± 1.31 (2.79%) | 3.38-3.56 QUIET |
| m3 | measured 3 | **985.84 ± 79.11 (8.02%)** | 47.16 ± 0.52 (1.10%) | 3.33-3.45 QUIET |
| g1/g2/g3 | tg-pure (REPORT-ONLY) | — | 46.48±0.25 / 47.38±0.10 / 46.74±1.30 | QUIET |

Verdict cells (n=3 medians of printed means, the pre-reg quantity):

| cell | run1 | run2 | run3 | median | min | max | within-run rel-sd | cross-run rel-sd |
|---|---|---|---|---|---|---|---|---|
| pp512 | 853.30 | 1039.89 | 985.84 | **985.84** | 853.30 | 1039.89 | 5.95/1.98/8.02 % | **19.44 %** |
| tg128 | 46.34 | 47.01 | 47.16 | **47.01** | 46.34 | 47.16 | 0.71/2.79/1.10 % | 1.75 % |
| tg-pure (REPORT-ONLY) | 46.48 | 47.38 | 46.74 | 46.74 | 46.48 | 47.38 | 0.54/0.21/2.78 % | 1.92 % |

Gates (machine-computed: w-confirm/verdict-t2confirm.json):

| gate | formula | value | state |
|---|---|---|---|
| w0 floor | tg128 >= 40 | 46.85 | **PASS** |
| drift gate | within-run rel-sd <= 10% (verdict cells) | max 8.02% | **PASS** |
| QUIET grade | all 5 stamps/arm <= 6.2s, zero excursions | 40/40 QUIET | **PASS** |
| rc | all arms rc=0 | 7/7 (+preflight+warmup) | **PASS** |
| contamination | within-run rel-sd > 10% OR >25% below the runs-2-3 median | NO violator | **-b2 did NOT fire** |
| raw re-derivation | csv columns vs RAW log lines (independent parse path) | 0 mismatches | **PASS** |

Deltas (primary reference = the stamped gate-C medians 1065.64/47.37, the
ratified anchor of record; secondary = the sync medians 1056.07/46.83,
reported alongside):

| quantity | T1+T2 median | vs primary | vs secondary |
|---|---|---|---|
| pp512 | 985.84 | **-7.49%** | -6.65% |
| tg128 | 47.01 | **-0.76%** | +0.38% |

## 3. Adjudication (per PRE-REGISTRATION §3, machine-applied)

### 3.1 The verdict

**PERSISTS** — both pre-registered MIXED triggers fired:
1. **Class split**: 1 fast (m2 1039.89 >= 1012.36) + 2 slow (m1 853.30,
   m3 985.84 < 1012.36).
2. **High spread**: cross-run rel-sd 19.44% > SPREAD_MAX 10.0% (≈ the #126
   window's 20.67% — the same underpowering class, 4x the ±5% band basis).

Per the contract: the underpowered status from #126 PERSISTS. The #126
REGRESSION flag stays AS LANDED (REGRESSION-FLAGGED + underpowered-to-resolve),
never laundered. The bounded dated addendum on results/t2-stack-20261221/
README.md §9 carries this adjudication (all three outcomes get one — future
readers of #126 must see the resolution).

### 3.2 What the window CAN and CANNOT say

- **Cannot say** (the honest core): neither of the user's binary landings
  fired. The ~880 slow class did NOT reproduce as a stable class — the
  below-floor runs read 853.30 (17 below the historical band's floor 870.09)
  and 985.84 (in the 950-1012 ambiguous gap, 2.65% below the band floor) —
  and the fast class did NOT collapse tight (m2 1039.89 is -2.4% vs the
  reference median 1065.64, inside the band but not the #126 m1's +0.27%
  tightness). The window is a second consecutive MIXED read: the pp512 cell
  on this stack is stateful in a way n=3 identical-protocol invocations
  cannot resolve in EITHER direction.
- **Can say** (verdict-grade on this window's own quality): (a) tg128 NEUTRAL
  on top of T1, again — median 47.01, -0.76% vs primary / +0.38% vs secondary,
  cross-window drift 46.86 -> 47.01 = +0.32% (tight); decode is stable and
  the split is pp-specific (compute-bound XMX path), consistent with #126;
  (b) the window itself is verdict-grade in QUALITY (40/40 QUIET, zero
  violators, clean device, same binary all arms, raw re-derivation exact) —
  the PERSISTS landing is due to the CELL's own spread, not window quality;
  (c) the recurrence pattern across windows is data (§3.4).

### 3.3 The slow-class value question (verbatim, never laundered)

The historical slow-class readings: 870.09±4.08 (bisect T2-alone W2),
873.75 (#126 m3), 882.37 (t1-sync run1), 884.48±13.01 (#126 m2), 905.40
(#126 warmup absorber, labeled). This window's below-floor runs: 853.30±50.81
(m1) and 985.84±79.11 (m3) — NEITHER is inside the historical [870, 885]
class (m1 is 17 below its floor; m3 is 100+ above its ceiling). The warmup
absorber's own read (873.35, r1) IS inside the historical class — recorded,
labeled, not a verdict cell. The honest statement: the slow-class VALUE is
not a stable constant across windows; what recurs is the SPLIT (some runs
read reference-class, some read below-floor), with the below-floor values
themselves varying (853/874/884/986 across the three campaigns' windows).

### 3.4 The recurrence pattern (the data that survives)

| window | date | m1 | m2 | m3 | median | spread | class shape |
|---|---|---|---|---|---|---|---|
| #126 W-main | 12-21 20:35Z | 1068.52 FAST | 884.48 slow | 873.75 slow | 884.48 | 20.67% | 1 fast + 2 slow |
| w-confirm | 12-21 21:12Z | 853.30 slow | 1039.89 FAST | 985.84 slow | 985.84 | 19.44% | 1 fast + 2 slow |

Both windows: QUIET throughout (45/45 and 40/40 probes), clean device (zero
dmesg GPU events), same-binary stamps on every arm, healthy tg128/tg-pure
throughout, within-run sds under the 10% gate, and an OSCILLATING (non-
monotonic) pp512 sequence (the #126 sequence warmup 905.40 -> w0 953.99 ->
m1 1068.52 -> m2 884.48 -> m3 873.75; this window's w0 928.77 -> m1 853.30
-> m2 1039.89 -> m3 985.84). The fast run is NOT position-locked (m1 in
#126, m2 here) — the split is stateful, not an ordering/warmup artifact.
Two consecutive identical-protocol windows reading this way strengthens the
"stateful pp512 split" reading (both #126 §6.1 hypothesis families remain
live: GPU-side thermal/power saturation with hysteresis — NOT guest-
confirmable; per-process lazy device-image state — weakened) over a one-off
regime artifact. It does NOT make the #126 flag verdict-grade-confirmed: a
decisive adjudication would need n>=5-6 invocations per window to characterize
the state distribution, and/or inter-arm idle/hysteresis control (the
cooldown probe — §5.3), and/or host-side thermal observation (the user's
Proxmox-console lever). Recorded as options, not commitments.

### 3.5 tg128 side (consistency evidence)

Median 47.01 (min 46.34, max 47.16), guard 45.0 PASS; -0.76% vs primary /
+0.38% vs secondary — NEUTRAL, the second consecutive verdict-grade NEUTRAL
read on top of T1 (#126: 46.86, -1.08%/+0.06%). tg-pure (REPORT-ONLY)
median 46.74 — consistent. The decode side is settled: T2 adds no detectable
decode effect on top of T1; the open question is pp512-only.

## 4. Serving coordination (stop -> measure -> restore; END UP — met)

- **Stop** 21:12:20Z: pidfile PID 78517 verified live, SIGTERM, stopped ~2s,
  screen quit/wipe, renderD128 free after ~6s (the explicit-PID + settle +
  free-check discipline; no pkill anywhere in the lane).
- **Restore** 21:19:25Z: ~/arc-infer-serving/redeploy-longctx-max-r2.sh —
  exec bit verified -rwxrwxr-x intact at window start AND invoked as `bash
  <script>` so the exec bit cannot matter (the #125 rc=126 class — did not
  fire; the script ran clean first try, rc=0 in 28s).
- **End-state verification** (restore.log + independent re-verify 21:20Z):
  /health 200; pidfile 85632 == live PID 85632 (match YES); port :8080
  LISTEN 0.0.0.0; geometry n_ctx_slot=286720 + server_on_listen lines;
  renderD128 held by 85632 (serving owns the GPU while UP — expected). The
  redeploy smoke's empty "reply:" is the documented 16-token
  reasoning-budget artifact (t1-sync README §6.1 class), not a failure.
- **Serving was NOT switched**: the restored server runs the stamped T1-sync
  set (~/llama.cpp_mainline/build-sycl/bin/llama-server — the shipping
  build); the T2 bench build lives only at ~/llama-t2-stack/build-sycl.
- **Downtime as-run: 395s (~6.6 min)** vs the ~10-min budget (the #126
  original 409s; the gate lane ~9 min; the xunpack lane ~63 min) — reported
  honestly; the cooldown phase (which would have added ~5.5 min) honestly
  skipped (§5.3).

## 5. Secondary mechanism evidence (pre-registered; observations, never gate inputs)

### 5.1 Energy-counter sampling (D1, always-on)

1 Hz samples of card1 hwmon0 energy1_input (label: card) + energy2_input
(label: pkg) — 387 samples spanning 21:12:20-21:18:55Z (w-confirm/energy-
samples.log; analysis in w-confirm/energy-analysis.txt). Per-arm rail power
(pre3->post1 bracket, µJ->W, wrap-guarded):

| arm | card W | pkg W | pp512 class |
|---|---|---|---|
| w0 | 37.47 | 24.63 | below-floor (928.77) |
| m1 | 37.35 | 24.68 | SLOW (853.30) |
| m2 | 38.34 | 25.55 | FAST (1039.89) |
| m3 | 38.17 | 25.58 | below-floor (985.84) |
| g1/g2/g3 | 35.31-35.69 | 23.73-23.96 | tg-only |
| idle context (stop+acquisition) | 22.43 | 11.58 | — |

**Observation**: per-arm rail power is FLAT across slow/fast cells within
~1 W / ~3% — NO decisive power-state separation at this methodology's
resolution. The fast arm drew slightly MORE power than the slow arms (m2
+0.99/+0.87 W over m1) — direction weakly consistent with a lower-power slow
state (a throttle-class reading), but ~1 W is inside the methodology's noise
and is recorded as weak-direction-only, NOT a verdict. What it DOES rule
out: a LARGE power-cap state difference (a hard power-limit state would show
a visible rail delta). The #126 hypothesis (a) — GPU-side thermal/power
saturation with hysteresis — is neither confirmed nor refuted guest-side
(the recorded tooling gap stands: no xpu-smi, no intel_gpu_frequency under
xe); host-side observation remains the user's console lever.

### 5.2 dmesg delta (D2, always-on)

Pre-stop vs post-restore capture (w-confirm/dmesg-{pre,post}.txt): 17 new
lines in post, of which 1 GPU-adjacent: "workqueue: drm_fb_helper_damage_work
hogged CPU for >40000us 4 times, consider switching to WQ_UNBOUND" — an
fb-helper workqueue warning, NOT a wedge/timeout/engine-class fault. ZERO
xe wedge / Timedout-job / hung-task events in the window interval (device
clean, consistent with #126). Ring-buffer note: the post capture holds 28
FEWER total lines than pre (audit-spam eviction between captures) — recorded,
benign.

### 5.3 Cooldown-idle variant (D3, conditional) — honestly SKIPPED

The pre-registered trigger: fires ONLY IF all three m-arm pp512 < 1012.36
AND elapsed <= 480s. As-run: the trigger check at 21:18:45Z read
"m-arm pp512 = 853.30 1039.89 985.84 (need all < 1012.36; elapsed 385s <=
480s)" — the CLASS CHECK failed (m2 fast), the budget was NOT the blocker.
The skip is logged in window_class.txt + progress.log (the reason strings
there are the script's generic "class-check or elapsed" — the progress.log
trigger-check line carries the exact values). The mechanism stays open
(§5.1); a future cooldown-conditioned probe (idle-recoverability = the
thermal-hysteresis signature) remains a NAMED OPTION for a follow-up lane,
conditioned on a window where the slow class reproduces. This lane's scope
is closed: primary adjudication first, and it landed PERSISTS.

## 6. Anomalies + honest closes (verbatim class)

1. **pp512 MIXED/bimodal recurrence (the headline finding)**: m1 853.30 /
   m2 1039.89 / m3 985.84 within one QUIET window; cross-run rel-sd 19.44%
   (the #126 window: 20.67%). Evidence gathered: same build stamp on all
   arms (ba6a8fac8 (13023)), F16 runtime macro yes, zero warnings, zero dmesg
   GPU events in the window interval, all 40 probes QUIET 3.32-3.56s (CPU
   healthy throughout — the host-throttle class is ruled out), tg128/tg-pure
   healthy throughout (46.34-47.38; g2's 47.38 ran AFTER m1/m3 — a global
   GPU slowdown is ruled out), per-arm rail power flat within ~1 W (§5.1).
   The read SEQUENCE oscillates (w0 928.77 -> m1 853.30 -> m2 1039.89 ->
   m3 985.84) — not a monotonic warmup curve; the fast run is not
   position-locked across windows (#126's was m1, here m2). HYPOTHESES
   unchanged from #126 §6.1 (recorded as hypotheses, not verdicts): (a)
   GPU-side thermal/power saturation under sustained XMX load with hysteresis
   — the energy data constrains it weakly (no large power-state difference;
   direction weakly consistent) but cannot resolve it guest-side; (b)
   per-process lazy device-image state — weakened (process-to-process driver
   caching documented; the warm start was expected and the absorber ran);
   (c) PLE/mmap page-cache state — weakened (the tg arms also touch PLE and
   were healthy). The recurrence pattern across windows IS data (§3.4): it
   strengthens the stateful-split reading over a one-off regime artifact, in
   BOTH hypothesis families. The pre-reg did not pre-register a cross-run-
   spread gate ("reported, not gated" — inherited from #126) — the spread is
   reported here at full magnitude (19.44%), not laundered into the median;
   the SPREAD_MAX 10.0% enters only through the pre-registered MIXED test.
2. **w0 pp512 928.77 ± 94.39 (rel-sd 10.16% > 10%)**: the first-use warmup
   class on the ANCHOR arm's pp cell (rep-1 slow; the anchor-class quantity —
   tg128 46.85 ± 0.59, rel-sd 1.26% — is clean and passes the floor). Same
   class as #126's w0 (953.99 ± 102.41, 10.74%) — the SECOND consecutive
   window with a warmup-depressed anchor pp cell despite the labeled absorber.
   w0 is not a verdict cell; the pre-reg contamination rule applies to the
   verdict cells. Recorded as an observation, kept. DESIGN NOTE for any
   future re-run: the absorber's small pp (-p 512 -n 8 -r 1) does not fully
   warm the pp path — a longer/larger absorber, or inter-arm idle, would be
   the design change to test (the #126 §6.3 note, now with a second data
   point).
3. **Within-run rep-level spread HIGHER than #126 on the below-floor arms**
   (m1 5.95%, m3 8.02% vs #126's slow runs 1.47/2.50%; m2 1.98% vs #126's
   fast m1 0.24%): still under the 10% drift gate (no violator fired), but
   the "stable per-run state" reading is WEAKER in this window — the rep-level
   noise inside each run is larger, so the split is not cleanly per-run-
   stable. Recorded honestly: this window's sds (50.81/20.55/79.11) are 2-4x
   #126's (2.60/13.01/21.88) at the same gate. It does not change the
   adjudication (the MIXED test fired on the class split regardless), but it
   is a real difference between the two windows and is kept.
4. **Warmup absorber read 873.35 (slow-class band, r1 sd 0.00)**: the
   absorber's own pp512 read landed inside the historical slow class — then
   m1 read 853.30 (also slow), m2 fast, m3 below-floor. Consistent with the
   stateful-split pattern (a small pp512 sample does not guarantee the warm
   state carries into the verdict arms). Labeled, not a verdict cell; kept.
5. **Preflight tg8 36.34 vs #126's 41.93**: the trivial-kernel health gate
   is rc-based (rc=0 = PASS, met); the tg8 RATE on an 8-token sample is not
   a gate quantity and 8-token samples carry large per-token variance.
   Recorded verbatim; decode arms (tg128 46.34-47.16) were healthy throughout,
   so no device-suspect reading exists.
6. **Launch-ssh detach timeout** (rc=124 after LAUNCHED-RC=0): the documented
   class — the job was verified alive via a SEPARATE ssh call before any
   action; no double-launch. The launch wrapper (PID 81091) lingered in the
   sibling stamps for the window duration — self-attributable lane process,
   honestly stamped, not sibling load.
7. **Nested-ssh tilde expansion in the lane's collect script** (`REMOTE=~/...`
   expanded LOCALLY at assignment — the first collect attempt read
   ~ paths on the host and aborted at the first check): fixed to
   absolute host paths; NO data impact (the trap hit only the collection
   step; the window itself was unaffected). Recorded for the ledger (the
   nested-ssh variable-expansion class is in host-ops).
8. **No other anomalies**: restore clean first-try (no rc=126 class — exec
   bit intact at window start; invoked via bash regardless), no ssh-after-
   detach timeouts beyond item 6, no double-launch, no device-suspect exits,
   no band excursions, no sibling load at any stamp (idle qemu-ga + dockerd
   only — the productize sibling was HOST-FREE as briefed), disk flat (29G
   before and after; zero deletions; the JUDGMENT cleanup list stayed PARKED).

## 7. Scope notes + what the follow-up inherits

- **Bench-only scope honored**: the serving build was NOT switched; the
  serving set at ~/llama.cpp_mainline/build-sycl/bin is untouched (the
  restore used it — serving runs the stamped T1-sync build, PID 85632). No
  re-stamp (the release stamp remains the T1-sync one — results/release-gate-
  t1sync-20261221/release-stamp.txt). The t1-sync tree, the serving set, and
  the rollback snapshot are untouched. ~/llama-t2-stack PRESERVED (the
  instrument — both records cite it).
- **Adoption posture unchanged under ALL three adjudication outcomes**: T2
  stays OUT of the shipping critical path (the bisect §5 recommendation is
  undisturbed; zero product impact either way); serving stays on the stamped
  T1-only build. The adoption decision itself remains the user's post-record
  call.
- **The #126 flag stays as landed** (REGRESSION-FLAGGED + underpowered-to-
  resolve) — carried by the bounded dated addendum on results/t2-stack-
  20261221/README.md §9 (in-place, never a rewrite). The PERSISTS landing
  means the confirmatory re-run did NOT resolve the flag in either direction;
  the recurrence evidence (§3.4) is the new data of record.
- **Named follow-up options** (recorded, NOT committed — each is a future
  lane decision): (a) an n>=5-6 invocation window to characterize the state
  distribution (the current instrument has now shown 2/2 windows underpowered
  on pp512 — the n=3 recipe itself is the resolution limit); (b) a
  cooldown-conditioned probe (idle-recoverability = the thermal-hysteresis
  signature; needs a window where the slow class reproduces to fire); (c)
  host-side GPU thermal observation (the user's Proxmox-console lever — the
  only path that directly tests hypothesis (a)); (d) the absorber design
  change (§6.2 note). The mechanism stays open under PERSISTS; the guest-side
  tooling gap (no xpu-smi, no intel_gpu_frequency under xe) is recorded.
- **FORBIDDEN honored**: no self-merge (the parent verifies+merges), no
  censor_public.sh, no github-remote push, no host deletions (JUDGMENT list
  parked), no pkill -f (explicit PIDs + bracket patterns), no serving-build
  switch, no re-stamp, no host reboot, no upstream posting.
- **Engine-local divergence**: unchanged from #126 (the expert-path interplay
  check passed functionally there; a numerics re-verification stays a future
  engine-release lane item if desired — the t1-sync precedent).

## 8. Artifacts

- Host: ~/llama-t2-stack (the worktree+build — PRESERVED, shas re-verified
  intact at dispatch AND in-window); ~/upstream-reverify/t2-confirm/
  (t2confirm-window.sh + parse-t2confirm.py the instruments, w-confirm/ the
  window tree, df-before-window.txt / df-after-window.txt, w-confirm-launch.log).
- Repo: this directory — PRE-REGISTRATION.md (first commit 76c29ef, pre-data),
  README.md (this record), raw/run-20261221/ (the COMPLETE verdict-parser
  input structure: arm_index.csv, per-arm RAW logs arm-w0/m1/m2/m3/g1/g2/g3.log,
  preflight.log, warmup-absorber.log, probes.log, sibling_stamps.log,
  window_class.txt, w0_value.txt, stack.txt, energy-samples.log +
  energy-analysis.txt, dmesg-pre.txt + dmesg-post.txt, restore.log,
  progress.log, window.rc, verdict-t2confirm.json, df ledgers, the instruments)
  + the bounded dated addendum on results/t2-stack-20261221/README.md §9 +
  the docs/PLAN.md OUTCOME entry at EOF.
- The committed raw tree IS the re-runnable instrument: the parent re-runs
  parse-t2confirm.py OFFLINE on w-confirm/ and reproduces verdict-t2confirm.json
  digit-exact (the parser's raw re-derivation path independently re-parses the
  RAW arm logs — 0 mismatches against the csv columns is itself part of the
  verification).
- Commit sequence: pre-reg FIRST (76c29ef), skeleton+instruments (7bde01e),
  window tree, record + addendum + PLAN.md OUTCOME + lane-close. Pushed to
  origin (Gitea) at every step; PR opened for parent verify+merge — NOT
  self-merged.