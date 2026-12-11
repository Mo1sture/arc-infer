# 2026-12-11 new-era baseline — host baseline after the ~01:25:14Z reboot + KVM affinity restructure

**Era boundary (stamped)**: the host REBOOTED at ~01:25:14Z 2026-12-11 with the
user's KVM-host affinity restructure applied — **3 of 4 host cores are now
affinity-pinned EXCLUSIVELY to this VM (the 5.45 guest); 1 core remains
assigned to other VMs** (the host is still shared). Machine state differs from
every prior era: **absolute rates (t/s, tok/J) are NOT comparable across the
boundary**; same-window ratios remain the claim. This record is an
**era-characterization baseline, NOT verdict-grade** — an honest window-class
stamp suffices (relaxed-window spec = user directive 2026-12-11 ~01:4xZ,
independent lane; co-scheduling addendum ~02:2xZ added the three-way
attribution protocol below).

**Lane identity**: independent new-era baseline lane, run alongside (not
piggybacked on) the sibling F-EP2 re-measure lane (F1 knob A/B 01:36-01:55Z,
E2E r3 01:59-02:11Z — r3 ended rc=3 NOT-VERDICT-GRADE-ARM-BAND, its own
honest DEFER). Sibling readings are cited as host-state context with
provenance, never mixed into this lane's arm tables.

**Driver**: `scripts/newera_baseline.sh` on this branch — adapted from the
inherited piggyback launcher (454b228) after verifying the sibling lane's
edits stable across two branch-tip checks ~4 min apart (rewrite landed
161f7d1). `scripts/run_baseline.sh` v3 per-arm (ICD pin, preflight, 1 Hz
sysfs energy2 pkg-rail sampling => tok/J on every arm). Adaptations vs the
inherited draft: own host scratch OUT (out of the sibling's evidence tree),
sibling/chunker/other-workstream stamps on EVERY probe, tiered acquisition
(QUIET / STABLE / CO / DEFER — relaxed honest-stamp criteria kept), smoke
preflight (trivial real kernel), suite trimmed to the deliverable anchors
(SYCL fa_on + energy_tg_only, Vulkan fa_on) with per-arm gating.

**Acquisition outcome (honest stamp)**: **STABLE tier at deadline** — 23 wait
probes 02:00:55-02:46:00Z never produced 2 consecutive overlap-free ≤6.2s
readings with the sibling lane absent; the deadline probe (02:46:00Z, 7.39s,
lane absent) satisfied the ≤12.0s STABLE bar, so the suite ran 02:46:46-
02:50:50Z under the MARGINAL idle floor with every arm probe stamped
(7.01-7.46s MARGINAL, sibling lane absent, work=no/no on all six arm
probes). Smoke preflight passed 02:46:39Z (rc=0). Window class file:
`STABLE`.

---

## 1. Era-quietness probe series (the core deliverable)

Methodology identical across eras: `head -c 1G /dev/urandom | sha256sum`
timed with `/usr/bin/time %e`; bands QUIET ≤6.2s (2 consecutive = window),
MARGINAL ≤8.7s, DEGRADED ≤13.0s, CONTENDED above (`scripts/sparse_fa_w2_amend.sh:49,67-68`).

### 1.1 Old-era reference series (pre-reboot; cited, never mixed with new era)

| series | window (UTC) | n | min | med | max | %≤6.2 | character |
|---|---|---|---|---|---|---|---|
| w2e2e-amend (`results/kernel-sparsefa-impl/raw/w2e2e-amend/probes.log`) | 12-10 05:29-07:00 | 50 | 5.31 | 9.09 | 13.85 | 20% | 84-min DEGRADED plateau 7.7-13.9s, then 7-min QUIET window 5.31-5.62 (campaign ran) |
| F-EP2 e2e-r1-void (host `~/arc-infer-fep2/e2e-r1-void/probes.log`, copied `raw/sibling-cited/`) | 12-10 23:53-12-11 00:08 | 19 | 5.62 | — | 11.05 | — | high-swing wait phase 5.62-11.05 |
| F-EP2 e2e-r2 (host `~/arc-infer-fep2/e2e/probes.log`) | 12-11 00:12-00:46 | 28 | 5.58 | 6.26 | 6.86 | 40% | MARGINAL-floor period (archgate runs overlapping — §1.4) |
| **old-era combined** | 12-10 05:29 → 12-11 00:46 | 97 | 5.31 | 6.73 | 13.85 | 29% | p75 9.34 — multimodal, unpredictable |

Old-era records also document 16.15s probes (`results/2026-12-08-postreboot-
baseline/README.md:13`) and tg128 6.51±0.41 t/s in the fully-contended window
(same README:4,45,57 = 18% of healthy). User-era summary: probe times
swinging 5.3-16s, no predictable quiet windows, absolute rates depressed
2-4x in contended windows.

### 1.2 New-era series (post-reboot; this lane's stamped series + sibling citations)

This lane's series (`raw/host-new-era-20261211/probes.csv`, 30 readings
02:00:55-02:50:50Z) carries the addendum stamps: `sibling_lane` (F-EP2
driver alive), `sibling_work` pre/post each probe (llama-bench/server/
sha256sum/head), overlap flag = either yes.

| bucket | n | min | med | max | %≤6.2 | %≤8.7 |
|---|---|---|---|---|---|---|
| MY all readings | 30 | 5.53 | 7.08 | 14.56 | 10% | 90% |
| MY wait-phase (idle cadence) | 23 | 5.53 | 6.98 | 14.56 | 13% | 87% |
| MY overlap-free (idle host state) | 26 | 5.53 | 7.03 | **7.46** | 12% | **100%** |
| MY **sibling-overlap** (sibling-caused) | 4 | 8.52 | 12.64 | 14.56 | 0% | 25% |
| MY **lane-absent + overlap-free** (true host state) | 25 | 5.95 | 7.04 | **7.46** | 8% | **100%** |
| sibling knob-ab-r3 wait (cited) | 13 | 5.53 | 6.93 | 7.14 | 15% | 100% |
| sibling e2e-r3 arm (cited) | 18 | 5.77 | 6.95 | 7.68 | 6% | 100% |
| **new-era idle band combined** (my lane-absent + sibling wait) | 40 | 5.53 | 6.98 | **7.46** | 15% | **100%** |

Class counts (my series): QUIET 3, MARGINAL 24, DEGRADED 1, CONTENDED 2 —
**the DEGRADED and CONTENDED readings are exactly the four sibling-overlap
readings** (02:02:59-02:09:25Z, all stamped work=yes/yes while the sibling's
r3 arms ran). Every overlap-free reading in 50 minutes of observation was
≤7.46s.

### 1.3 The quietness verdict — how it changed

1. **Variance collapse (the headline change)**: old era swung 5.3-16.15s
   with hours-long DEGRADED/CONTENDED plateaus (84 min of 7.7-13.9s in the
   w2e2e window; p75 9.34s). New era: idle band bounded **5.53-7.46s** over
   75 min of observation (01:36-02:51Z), p75 7.12s, **zero plateaus**, and
   the only above-8.5s excursions coincide 1:1 with the visible sibling
   lane's arms (stamped). The affinity restructure removed the random
   multi-hour contention plateaus; what remains is bounded and predictable.
2. **Floor shift (the honest cost)**: the new idle floor (med 6.98s, 88% of
   readings 6.4-7.5s) sits **above the old QUIET ceiling (6.2s)** — the new
   default idle state is old-era MARGINAL, ~+0.5-1.2s slower than old-era
   lucky-quiet windows (5.3-6.2s). Old-era MARGINAL periods (r2: med 6.26s)
   are the closest old analogue; the new floor is slightly higher still
   (+0.7s med), consistent with residual KVM-host sharing (1 shared core +
   host cycles) taxing the CPU-bound probe persistently rather than
   episodically.
3. **QUIET is still reachable — and still delivers old-era class**: sporadic
   dips to 5.53-6.18s (15% of new-era idle readings, both lanes). Critically,
   the sibling's F1 arms measured in those dips read **tg128 39.46-43.70 t/s**
   (§3.2) — the old-era W0 healthy class 42-44 t/s survives the boundary as
   dip-conditional capability.
4. **Contention is now attributable**: a visible co-tenant alone reproduces
   the old CONTENDED band on my probes (8.52-14.56s, med 12.64 vs idle med
   7.03 => **sibling-caused elevation +1.5 to +7.5s, med +5.6s**). Old-era
   had no such attribution possible (invisible neighbor); the three-way
   stamps (sibling / chunker+archgate / host-neighbor) are new-era protocol.
5. **t/s fingerprint at the new floor**: decode-depressed, prefill intact —
   SYCL tg128 27.79 (-20-25% vs old quiet 34.87-36.98), tg512 25.54
   (-23-25% vs 33.3-34.2), Vulkan tg128 34.64 (-14% vs incumbent 40.15),
   while **pp512 710.53 is ABOVE old quiet 684-688.73** (+3%, newer tree).
   This is the mild form of the old bad-window signature (decode ≫ prefill
   depression = the ~1,900-dispatch/token host loop starving on scarce
   vCPU-cycles) — the mechanism is the same, the degree is far milder.

### 1.4 Other-workstream attribution (chunker / archgate / host-neighbor)

Per the ~02:2xZ addendum. Detection protocol: (a) persistent evidence —
`~/.archgate/run.<pid>` dir mtimes survive reboots; (b) live watcher
(`other_watcher.sh`, 20s cycles, native-toolchain bracket patterns
`[c]c1plus/[g]++/[c]argo/[m]ake/[w]ine/[r]edis` + archgate run-dir poll,
02:50:29Z onward, bounded 90 cycles); (c) user directive: chunker workstream
STOPPED on 5.45 as of ~02:2xZ.

**Archgate correlation table** (dir mtimes = run times, persistent evidence
in `raw/sibling-logs-and-forensics.txt`):

| archgate run (Dec) | mtime (UTC) | overlaps |
|---|---|---|
| run.3575167 | 12-10 23:34:55 | — |
| run.3598119 | 12-10 23:53:10 | **F-EP2 r1-void start (23:53:15Z)** |
| run.3624397 | 12-11 00:17:11 | **r2 wait phase (00:12-00:37Z)** |
| run.3632823 | 12-11 00:25:55 | **r2 wait phase** |
| run.3656700 | 12-11 00:44:40 | **r2 arms (00:39-00:46Z) — the parent-audit candidate cause, CONFIRMED by dir mtime** |
| run.3675558 | 12-11 00:57:32 | post-r2, pre-reboot |
| run.3705891 | 12-11 01:21:59 | **last run — ends ~3 min before the 01:25:14Z reboot** |
| (none) | after 01:21:59 | **zero post-reboot run dirs** — `~/.archgate/` dir mtime 01:21:40Z is persistent proof; watcher cycles 1-19+ (02:50-02:58Z) confirm live |

Also: no systemd unit for archgate/chunker (`systemctl list-unit-files`
grep: none), no resident redis/wine services (checked 02:50:29Z). The
third machine (aux-host) was active Dec 7-9 only, not tonight (parent
audit). Chunker: no persistent traces, zero native-toolchain process hits
in the watcher window, stopped by user directive — **no evidence of chunker
activity on 5.45 tonight** (for the campaign hours 01:36-02:51Z this is
absence-of-evidence, not process-level proof; the watcher covers
post-campaign only).

**Attribution verdict (the addendum's deliverable)**: the new-era
6.4-7.5s MARGINAL oscillation (F1/r3 arms 01:50-02:11Z and my lane-absent
readings 02:11-02:51Z alike) is attributable to **neither archgate** (zero
run dirs post-reboot, dir-mtime proof), **nor chunker** (stopped; zero
process evidence), **nor boot-settling** (the floor is FLAT 6.5-7.5s for 85
min post-reboot with no decay trend, and QUIET dips interleave from the
start), **nor the sibling lane** (the floor persists through lane-absent
windows). Residual class = **host-neighbor / KVM-host cycles** (the shared
core + host-side overhead, invisible from inside the guest): bounded,
stable, predictable — max 7.46s across 75 min vs old-era unattributable
contention reaching 13.85-16.15s in hours-long plateaus. The pre-reboot
r1/r2 campaigns' elevated readings, by contrast, DID carry archgate
co-tenancy (§1.4 table) — meaning **the new era is quieter than the F-EP2
r1/r2/r3 campaigns suggested**: r3's ARM-BAND violations (6.8-7.5s arms)
were measured against the old 6.2s QUIET bar on a host whose honest idle
floor is now ~6.5-7.5s; F1-retry feasibility improves if the retry bar
acknowledges the new floor (or waits for a dip — dips deliver 5.6-5.7s and
tg128 39.5-43.7).

---

## 2. Results — new-era suite arms (this lane, STABLE/MARGINAL window)

Window stamps: every arm bracketed by pre/post probes, all MARGINAL
7.01-7.46s, sibling lane absent, work=no/no (see `progress.log` +
`probes.csv` arm-pre/arm-post rows). Stack (auto-stamped): llama.cpp
`b12992-11-g5b2666507`, compute-runtime `26.40.40196.15-1~26.04~ppa1`,
level-zero `1.34.0-1~26.04~ppa1`, kernel `7.0.0-48-generic`, Vulkan ICD
pinned `/usr/share/vulkan/icd.d/intel_icd.json` (stack stamp field).
Model: Qwen4-35B-A3B UD-IQ2_XXS part 1 (21.78 GiB full-split accounting),
REPS=3 (v3 default), ARM_TIMEOUT=600s, all rc=0.

| arm | backend | test | t/s ± dev | avg pkg W | tok/J | wall |
|---|---|---|---|---|---|---|
| fa_on (`-p 512 -n 128`) | SYCL | pp512 | **710.53 ± 17.05** | — | — | 54 s |
| fa_on | SYCL | tg128 | **27.79 ± 1.42** | 20.16 | **1.378** | |
| energy_tg_only (`-p 0 -n 512`) | SYCL | tg512 | **25.54 ± 1.65** | 28.73 | **0.889** | 96 s |
| fa_on | Vulkan | pp512 | **619.28 ± 10.87** | — | — | 47 s |
| fa_on | Vulkan | tg128 | **34.64 ± 3.79** | 23.66 | **1.464** | |

tok/J convention = `collect_results.py`: tg t/s ÷ avg pkg W, avg W =
Δenergy2(pkg rail)/Δt over the full arm window (1 Hz sysfs sampler).
**Convention validated by exact old-era reproduction**: quiet1208 SYCL fa_on
recomputes to 21.12 W / 1.651 tok/J and postreboot Vulkan fa_on to 24.6 W /
1.632 tok/J — both match the recorded values exactly (citations §4).
Raw: `raw/host-new-era-20261211/newera_{sycl,vulkan}_*.log/.energy.csv`.

Note: new-era arm package power is LOWER than old-era (20.16/23.66/28.73 W
vs 21.12/24.6/30.82 W) — the GPU does less work per wall-second because
decode is dispatch-starved — but tokens/sec fell more than watts, so tok/J
dropped anyway. The D-1-class tok/J era-inversion signal (MTP-posture memo
open item) reproduces here at the host level.

## 3. Cross-lane new-era context (sibling F-EP2 readings, cited)

### 3.1 Probe classes of the sibling's arms

F1 knob arms (01:50-01:55Z): MARGINAL-floor arms k1-p1 33.82 t/s @
post-probe 6.94s, k0-p1 35.07 @ 6.51, k1-p2 32.55 @ 6.59; **QUIET-dip arms
k0-p2 40.17 @ 5.62s, k1-p3 43.70 @ 5.70s, k0-p3 42.32 @ 5.68s, k1-p1-b2
39.46 @ 5.64s**. E2E r3 arms (02:01-02:11Z, `-p 0 -n 128` protocol):
w0-ctrl 36.56 @ 6.41, ctrl-1 30.11 @ 7.34, treat-1 30.09 @ 7.12, ctrl-2
26.43 @ 7.48, w0-ctrl-b2 29.15 @ 6.96 — all MARGINAL, triggering r3's
pre-registered ARM-BAND re-run/re-DEFER path (rc=3). Provenance: host
`~/arc-infer-fep2/logs/f1-launch.log` + `e2e-r3-launch.log` (verbatim
copies in `raw/sibling-logs-and-forensics.txt`); protocol differs from this
lane's fa_on (`-p 0` vs `-p 512` prefill, control/treat binaries), so these
are class context, not same-window A/B against my arms.

### 3.2 What the sibling's numbers add to the verdict

The dip-vs-floor split is consistent across lanes and protocols: **new-era
QUIET dips (5.6-5.7s probes) => tg128 39.5-43.7 t/s (old W0 class);
MARGINAL floor (6.4-7.5s) => tg128 26.4-36.6 t/s; this lane's own STABLE-
window arms land in the same depressed band (27.79 SYCL / 34.64 Vulkan)**.
The machine's new-era decode capability is window-conditional in exactly
the old-era way (QUIET vs contended), except the contended state is now
bounded (≤7.5s idle, ~14.6s max under visible sibling load) instead of
unbounded plateaus (16.15s, hours-long).

---

## 4. Comparison vs old-era anchors (per-era rows — never mixed)

Old-era anchors (cited from master records): W0 healthy class 42-44 tg128
(control anchors 43.76 `results/kernel-sparsefa-impl/README.md:401`, 42.09
:560, 42.44±2.10 `results/2026-12-09-quiet-campaign/README.md:419`); anchor
floor ≥34.9 (`results/campaign-allover/README.md:77`); operational baseline
SYCL tg128 34.87-36.98, pp512 684-688.73, pp2048 789.4-795.6, tg512
33.3-34.2 (energy_tg_only arm 34.17±1.49)
(`results/2026-12-08-quiet-window-baseline/README.md:18,53-56` + host log);
machine-best 42.41±0.16 @ 2.019 tok/J
(`results/2026-12-09-quiet-campaign/README.md:19,104`); Vulkan incumbent
40.15±0.11 @ 1.632 tok/J / 24.6 W (`results/2026-12-08-quiet-window-
baseline/README.md:17,53`, `results/2026-12-08-postreboot-baseline/
postreboot_finish_summary_20261208.md:89`); tok/J campaign class 1.89-2.10
(`results/campaign-allover/README.md:22` stock 1.89-1.92 / all-on 2.01-2.09;
`results/kernel-fep1/README.md:340-341` ctrl 2.052 / treat 2.100); fully-
contended 6.51±0.41 @ 0.384 (`results/2026-12-08-postreboot-baseline/
README.md:4,45,57`).

| metric | OLD-era QUIET-window class (cited) | NEW-era measured (this record, MARGINAL floor) | NEW-era dip-conditional class (sibling-cited) | delta floor vs old |
|---|---|---|---|---|
| sha256 probe | 5.3-6.2s QUIET; 7.7-13.9 plateaus; 16.15 max | **5.53-7.46s bounded, med 6.98** | 5.6-5.7s dips | floor +0.8-1.2s above old QUIET ceiling; plateaus GONE |
| SYCL tg128 | 34.87-36.98 (W0 42-44; best 42.41) | **27.79 ± 1.42** | 39.46-43.70 | -20-25% at floor; dip class ≈ old W0 |
| SYCL tg512 | 33.3-34.2 | **25.54 ± 1.65** | — | -23-25% |
| SYCL pp512 | 684-688.73 | **710.53 ± 17.05** | — | **+3% (no depression)** |
| Vulkan tg128 | 40.15 ± 0.11 (incumbent) | **34.64 ± 3.79** | — | -14% |
| Vulkan pp512 | 600-612 | **619.28 ± 10.87** | — | +1-3% (no depression) |
| tok/J SYCL fa_on | 1.651 | **1.378** | — | -16.5% |
| tok/J Vulkan fa_on | 1.632 | **1.464** | — | -10.3% |
| tok/J tg512 arm | ~1.109 (34.17/30.82 derived) | **0.889** | — | -19.8% |
| tok/J campaign class | 1.89-2.10 | **0.889-1.464** | — | class unreachable at floor |
| contended tg128 | 6.51 ± 0.41 @ 16.15s probe | **not reached idle** (max 7.46 idle; 14.56 only under sibling load) | — | old contended state eliminated when idle |

## 5. Re-baselining verdict

**Yes — the old absolute bands need re-baselining, but as a two-tier
structure, not an invalidation**:

1. **Old QUIET-window bands survive as DIP-CONDITIONAL class**: the sibling's
   dip arms (39.46-43.70 t/s tg128 @ 5.6-5.7s probes) land inside the old W0
   healthy class 42-44 / above the ≥34.9 floor. The old bands were never
   wrong — the new era simply makes them episodic (dips) instead of
   window-schedulable, and the default idle state now sits a band-class
   higher (MARGINAL floor).
2. **New operational baseline (MARGINAL floor, this record's STABLE window —
   era-characterization grade, n=1 window)**: SYCL tg128 ~27.8±1.4, tg512
   ~25.5±1.7, pp512 ~710±17; Vulkan tg128 ~34.6±3.8, pp512 ~619±11; tok/J
   0.89-1.46. Future campaign gates anchored to absolute t/s should either
   adopt these floor-class bands with honest window stamps, or keep the old
   QUIET bands and gate on dip acquisition (2 consecutive ≤6.2s) — the
   latter preserves verdict-grade comparability with old-era records.
3. **tok/J class 1.89-2.10 is old-era-quiet-window-only**: unreachable at
   the new floor (0.889-1.464 measured; power is lower but decode slower).
   Any tok/J anchor (incl. the MTP memo's D-1 bracketed re-measure gate)
   needs a new-era re-anchor after a dip-class suite.
4. **Recommended completion step (not this record)**: one suite run acquired
   inside a QUIET dip would put this lane's own dip-class numbers on record
   (dips occur ~15% of readings; acquisition needs 2 consecutive overlap-free
   ≤6.2s — attainable but not guaranteed on a deadline). Until then, quote
   all new-era absolutes WITH window-class stamps, and remember same-window
   ratios remain the only cross-era-valid claim.
5. **Exit-anchor note** (parent/user decision, out of scope here): the
   "≥2x incumbent" anchor class (~70-85 t/s) was built on old-era numbers;
   the new-era floor class shifts every absolute reference point — the
   anchor re-decision should consume this record's stamps.

## 6. Cross-lane contamination note (honesty ledger)

- **My probes during sibling arms** (02:02:59-02:09:25Z): overlap readings
  8.52-14.56s — my CPU-bound sha256 probes collided with the sibling's
  r3 arms (dispatch-loop CPU hunger). Direction of harm: BOTH readings
  inflated. The sibling's r3 ARM-BAND violations (post-probes 6.8-7.5s
  triggering pre-registered re-runs) partially overlap my probe collisions
  in the same minutes — their protocol absorbed it honestly (re-run +
  final rc=3 DEFER with the band stamps in their record).
- **Arm-vs-arm**: none — sibling ended 02:11Z, my suite ran 02:46-02:51Z.
- **My suite windows**: sibling absent (lane=no) and work=no/no on all six
  arm probes — the suite numbers are uncontaminated by the visible sibling;
  the residual MARGINAL floor elevation is the host-neighbor class (§1.4).
- **Chunker/archgate during my campaign**: no persistent evidence, no
  process-level coverage for the campaign hours (watcher started 02:50:29Z,
  post-campaign) — stated as absence-of-evidence, per §1.4.

## 7. Host end-state (02:58Z)

df: 501G total, **108G free (78% used)** — unchanged by this lane (~200 KB
of logs). Load 0.18. No orphaned arc-infer processes (launcher exited rc=0
after final probe; the bounded 90-cycle watcher was explicitly killed at
~03:03Z after its log was pulled for the record — final ps count 0).
Scratch: `~/arc-infer-baseline/new-era-20261211/`
(this record's raw tree) + `~/arc-infer-baseline/other_watcher.sh`.

## 8. Raw evidence

- `raw/host-new-era-20261211/` — this lane's full host OUT tree: progress.log
  (era-boundary header + tier stamps), probes.csv (30 stamped readings),
  probes.log, window_class.txt (STABLE), baseline.done (0), baseline_index.csv,
  smoke.log, suite-*.log, newera_{sycl,vulkan}_{fa_on,energy_tg_only}.log +
  .energy.csv + _stack.txt, newera_vulkan_devices.txt, other-lane-watcher.log
  (pulled 02:58Z mid-run — cycles 1-19+ shown; watcher bounded to 03:20:29Z,
  explicitly killed ~03:03Z after the pull for a clean host end-state).
- `raw/sibling-cited/` — sibling lane probe/arm logs (read-only copies from
  `~/arc-infer-fep2/{knob-ab-r3,e2e-r3,e2e-r1-void,e2e}/`, both eras).
- `raw/sibling-logs-and-forensics.txt` — verbatim f1-launch.log +
  e2e-r3-launch.log (tg= verdict lines) + full archgate dir listing + full
  watcher log at pull time.
- `raw/old-era/` — w2e2e-amend probes.log (repo copy source:
  `results/kernel-sparsefa-impl/raw/w2e2e-amend/probes.log`) + the three
  old-era energy CSVs used for the tok/J convention reproduction.
- `raw/analysis/` — analyze.py (distribution + tok/J + attribution
  computations) + analyze-output.txt (its full output; every number in this
  README recomputes from it).

## 9. Comparison pointers (old-era records on master)

- `results/2026-12-07-baseline/` (+ `.md`) — first baseline (pre-quiet-era).
- `results/2026-12-08-quiet-window-baseline/` — operational baseline + the
  Vulkan incumbent anchor (40.15±0.11 @ 1.632).
- `results/2026-12-08-postreboot-baseline/` — old-era "postreboot" (distinct
  from THIS 12-11 reboot); two-window truth + AMENDMENT; contended 6.51±0.41.
- `results/2026-12-09-quiet-campaign/` — machine-best 42.41±0.16 @ 2.019.
- `results/campaign-allover/` — composite anchor era (40.19/40.72 anchor
  arms, tok/J 1.89-2.10 class, floor ≥34.9 gate text).
- `results/kernel-sparsefa-impl/` — W2 amendment: quiet-window discipline
  precedent + control anchors 43.76/42.09 + the old-era probe series.
- `results/kernel-fep1/` — tok/J 2.05->2.10 first-measurement.
- `results/fe-p2-design/README.md` — F-EP2 design of record (the sibling
  lane's evidence lives host-side at `~/arc-infer-fep2/`, copied into
  `raw/sibling-cited/` here; the skeleton's earlier `results/fe-p2-design/
  evidence/` pointers were never committed to the repo — corrected in this
  record).
- `results/mtp-posture-memo/` — D-1 tok/J era-inversion open item (this
  record's §2/§5 reproduce it at host level).
