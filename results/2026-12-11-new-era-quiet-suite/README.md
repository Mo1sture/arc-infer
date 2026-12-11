# 2026-12-11 new-era QUIET-band baseline suite — TRUE-QUIET acquisition (two-tier re-baseline COMPLETION)

**Status: IN PROGRESS** (skeleton — record grows in small commits; pre-registration in §0).

**Mission**: complete the two-tier re-baseline the original new-era baseline lane
recommended (`results/2026-12-11-new-era-baseline/README.md` §5.4) by upgrading
dip-acquisition to a **TRUE-QUIET acquisition**: the user suspended the neighbor
KVM VMs (~05:2xZ) and committed ~8-10h quiet (to ~13:30-15:30Z); the idle floor is
now BELOW the 6.2s QUIET bar (parent probes 5.37/5.39/5.80 @ 05:33-05:35Z; the
F1-retry-r2 lane's arm probes 5.29-5.58s independently confirmed — verdict-grade
records exist: `results/fe-p2-design/IMPL-LOG.md` D14 + `RESULTS.md` §9, merged
PR #76/f4aa83f). This suite produces the **NEW-ERA QUIET BAND**: what the STOCK
stack does at true quiet — the reference every future verdict-grade measurement
anchors against (W0-class anchors, old-band comparisons, exit-bar math).

**Product shape (report, don't over-claim)**: the stamped QUIET-band table —
new-era operational bands + old-band validation deltas + the incumbent re-measure.
It FEEDS future verdicts (W0 anchor classes, exit-bar math, the F-EP2 reversal
question); it does not decide anything itself. If the old bands are confirmed /
refuted at true quiet, say so with the arithmetic. If acquisition never fires
cleanly: honest DEFER (rc=2) with the hunt evidence as the record.

---

## 0. PRE-REGISTRATION (D-numbered, committed BEFORE any data)

### D1 — new-era QUIET-band suite: rules pre-registered before any probe/arm data (2026-12-11 ~06:20Z)

Lane: `baseline/new-era-quiet-suite` (worktree `~/arc-infer-wt/new-era-quiet-suite`),
record `results/2026-12-11-new-era-quiet-suite/`. D-numbers are LANE-LOCAL (this record).
Instrument: `scripts/newera_quiet_suite.sh` — EXTENDS `scripts/newera_baseline.sh`
(the original lane's tool) into TRUE-QUIET acquisition mode per the mission; the
sibling-gated dip-hunt form follows `scripts/fep2_knob_ab.sh` (D14) and the
per-arm stamping follows the F1-r2 lane's verdict-grade instrument (PR #76).

**D1.1 Acquisition (TRUE-QUIET, the upgrade over the original lane's dip-acquisition)**
- QUIET window = THIS lane's own 2-consecutive `head -c 1G /dev/urandom | sha256sum`
  probes (timed `/usr/bin/time %e`) each ≤ **6.2s** (the kept bar), WITH **sibling-clear
  at both points** of the pair. A sibling interruption (any sibling pattern active at
  either probe, or between them) **RESETS the consecutive count** — a clean opportunity
  requires a clean pair (D14 rule, verbatim discipline).
- Final sibling re-check gates the launch itself (the window may have moved between
  the pair and the launch); blocked → reset, hunt again.
- NO relaxed-tier fallback (the original lane's STABLE/CO deadline tiers produced the
  dip-acquisition-era record this suite COMPLETES; this lane is QUIET-or-DEFER).
- Probe cadence 60s (F1-r2-proven). Bands for stamps: QUIET ≤6.2 / MARGINAL ≤8.7 /
  DEGRADED ≤13.0 / CONTENDED above (the standard classify()).

**D1.2 Three-lane sibling mesh (two siblings ACTIVE at dispatch — stamped, not auto-voiding)**
- Before EVERY acquisition attempt (probe pair) and EVERY arm launch:
  `ps` check `[s]parse_fa_batch|[l]lama-server|[l]lama-bench` AND `[f]ep2|[k]nob_ab`
  (bracketed patterns — never bare `pgrep -f`, self-match trap). If active → wait and
  retry (D14 form: while a sibling is active the hunt logs a wait-cycle and does NOT
  spend a probe — courtesy against mutual probe inflation, per the original lane's §6
  contamination note); the consecutive count resets.
- Stamp EVERY probe + EVERY arm `sibling_active=yes/no` + evidence (pid/argv fragment).
- Overlap is RECORDED, not auto-voiding — the 6.2 bar + class stamps decide (the F1-r2
  lane proved the mesh works: it stamped co-tenancy on 3 arms and the verdict survived
  honestly). Known mesh actors at dispatch: W4/W5 batch-serving lane (driver resident
  for its campaign; cells C2/C3/C4/C1; its own arms currently stamping QUIET @ 5.3-5.6s
  probes — the floor is confirmed below the bar by the SIBLING'S stamps too) and the
  E2E-r4 lane (neutral-named wrapper `r4_launch_when_clear.sh` waits without matching
  sibling patterns, then execs `fep2_e2e_r4.sh` which DOES match `[f]ep2` — so r4
  becomes a visible sibling once fired; its wrapper's own bound is 180 min from 06:08Z).
- This lane was queued by the parent as slot 3 behind the two verdict-grade lanes
  (PLAN.md 05:4xZ entry) — see D1.4 launch-timing.

**D1.2-ADDENDUM — sibling-pattern refinement (found + fixed pre-launch, 06:2xZ)**
Live host verification of the mesh-detection functions surfaced a false-positive: the
mission's bare `[f]ep2` pattern matched the **idle r4 launcher** (pid 59260,
`bash -c cd ~/arc-infer-fep2 && setsid nohup bash ./r4_launch_when_clear.sh …`, state
**S / 0.0% CPU / ppid=1 / resident 11+ min**) via its *directory path* `arc-infer-fep2`,
not via any GPU work. The actual r4 wrapper (pid 59262, `bash ./r4_launch_when_clear.sh`)
is correctly neutral (its script name carries no sibling substring) — but the resident
launcher would have made the mesh-wait **never clear**, forcing a guaranteed DEFER.
**Refinement**: `[f]ep2` → `[f]ep2_e2e|[f]ep2_knob` (keep `[k]nob_ab`), so the pattern
matches the fep2/e2e lane **driver script names** (`fep2_e2e_r4.sh` / `fep2_e2e_ab.sh` /
`fep2_knob_ab.sh`) rather than any argv containing the substring "fep2". Verified live:
the refined pattern returns **no match** for the idle r4 launcher+wrapper, while
`[s]parse_fa_batch|[l]lama-server|[l]lama-bench` still detects the active W4/W5 lane, and
the r4 driver (fired via `exec bash …/fep2_e2e_r4.sh` once W4/W5 clears) is caught by
`[f]ep2_e2e` — plus the GPU-workload patterns catch any bench/server arm regardless of
driver name. Intent preserved (detect the lanes when ACTIVE), false-positive removed.
Recorded here (pre-launch) so the refinement is part of the pre-registered rules.

**D1.3 Archgate co-tenant watch (D13 form, standard)**
- Gate procs (`make/bash/curl .prot` bracket patterns + `archgate`) AND
  `~/.archgate/run.*` dir mtimes fresh <10 min; stamp EVERY probe + EVERY arm
  `archgate_active=yes/no` + evidence. Quiet since Dec-8 dirs (last run.974456
  12-08 07:11Z) — stays checked per the mission (the 03:45/04:10Z runs were the
  chunker harness; owner off 5.45 by directive ~02:2xZ).

**D1.4 Bounded caps + launch-timing (pre-registered; window secured ~8-10h to ~13:30-15:30Z)**
- Phase M (mesh-wait): bounded **90 min** from script start, 60s ps-polls, NO sha256
  probes (the hunt phase owns probing; no mutual inflation while siblings occupy).
  Exits early the moment the mesh is clear (all sibling patterns + no fresh archgate).
  If the bound expires with the mesh occupied → proceed to phase H anyway (honest log).
  Rationale: the mission's mesh rule is "if active, wait and retry"; the parent queued
  this lane as the NEXT FREE SLOT behind slots 1-2; the floor is confirmed quiet by the
  siblings' own arm stamps, so the binding constraint is sibling OCCUPANCY, not the
  floor. Launching a probe-hunt into a resident multi-cell campaign would burn the hunt
  cap in wait-cycles and produce a near-certain DEFER despite a secured window.
- Phase H (hunt): bounded **90 min** from hunt start (the defensible 45-90 range,
  generous end — "acquisition-first with a generous-but-bounded cap"; the cap bounds
  the LANE, the secured window bounds nothing here; dips are stochastic + time-clustered
  per the F1-retry record, so a bounded hunt with honest stamps is the discipline).
  D14-form sibling-gated dip-hunt inside; cap expiry → DEFER rc=2.
- Worst-case lane time ≈ 180 min from launch (≤ ~09:25Z if launched ~06:25Z) — inside
  the secured window with hours of margin. No window-shopping: ONE pre-registered
  campaign (phase M + phase H); if acquisition never fires → honest DEFER with the
  hunt evidence as the record; NO re-hunt/re-dispatch inside this lane.

**D1.5 Arm set (the old quiet-band anchor set — reproduced from the records, nothing invented)**
From `results/2026-12-08-quiet-window-baseline/README.md` (the old quiet bands) +
`results/2026-12-11-new-era-baseline/README.md` §2 (the trimmed-suite lineage) +
`scripts/run_baseline.sh` v3 arm vocabulary. REPS=3 (v3 default = old-era form),
ARM_TIMEOUT=600s/arm, `-ngl 99 -fa 1` throughout, model
`~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` (plain -ngl 99; no -ot — the
full-split benches without overrides per the skill's recorded fact):
| # | arm (label) | backend | llama-bench args | yields | old-band anchor validated |
|---|---|---|---|---|---|
| 1 | `fa_on` (= **W0-class control**, run FIRST) | SYCL | `-p 512 -n 128` | pp512 + tg128 | tg128 34.87-36.98; pp512 684-688.73; W0 healthy class 42-44, floor ≥34.9 |
| 2 | `ctx2k` | SYCL | `-p 2048 -n 512` | pp2048 + tg512@2k | pp2048 795.59±1.59; tg512@2k 33.34±1.43 |
| 3 | `energy_tg_only` | SYCL | `-p 0 -n 512` | tg512 clean decode + tok/J | tg512 34.17±1.49 @ 1.109 tok/J |
| 4 | `fa_on` | Vulkan | `-p 512 -n 128` | tg128 incumbent + pp512 | incumbent tg128 40.15±0.11 @ 1.632 tok/J / 24.6 W |
- The **W0-class control arm is fulfilled by arm 1** (identical shape `-p 512 -n 128
  -r 3` to the F1/e2e discipline's w0 anchor; run FIRST; its tg128 stamps window
  quality: healthy 42-44, floor ≥34.9 — a W0 read <34.9 stamps a window-SUSPECT
  caveat even when probe classes pass, the sha-probe measures system load not GPU
  contention). No separate duplicate w0 arm is run — that would invent a redundant arm.
- Dropped vs the old quiet1208 set: `fa_off`, `energy_pp_only` (not in the mission's
  enumerated anchor classes; pp512 is covered by arm 1/arm 4). NOT invented: every arm
  above is cited to the old record or the new-era baseline lineage.

**D1.6 Binary provenance (verified BEFORE first use; no rebuild)**
- SYCL arms: `~/llama.cpp_mainline/build-sycl/bin` (tree `b12992-11-gb2f3b8b0d`,
  fep2-codebook-dot) with **explicit `GGML_SYCL_FEP2=0`** exported inside the launcher
  (mission-sanctioned stock-class form; knob default is OFF at this tree = stock-class
  behavior, explicit env removes ambiguity). Provenance: `libggml-sycl.so.1.2.0` sha
  `78dd0353…` (current tree build); llama-bench sha `52d955d2…`; the knob string IS
  present in the lib (grep-verified 06:1xZ). The F1-r2 lane's verdict-grade k0 arms
  (43.65-44.18 tg128, true-quiet, W0 healthy class) used THIS instrument with FEP2=0 —
  governance-accepted stock-class reference (PR #76). Cross-check recorded: the ctrl
  snapshot `~/arc-infer-fep2/control` carries the SAME llama-bench sha (`52d955d2…`)
  but a PRE-PATCH lib (`3d22ddd2…`) — the snapshot is the pre-patch flat instrument
  r2/r3 used; behaviorally FEP2=0 on the current lib reproduces the legacy-dot (stock)
  path per the F1-r2 verdict. Choice: current build + explicit knob (clean stack stamp
  — `run_baseline.sh` stamps the tree the binary was built from; the ctrl snapshot
  would stamp b2f3b8b0d over a pre-patch lib = a stamp/binary mismatch wart).
- Vulkan arm: `~/llama.cpp_mainline/build-vulkan/bin` (llama-bench sha `361a6579…`,
  built Dec-7 19:49Z — the OLD-ERA incumbent instrument, pre-FEP2 and FEP2 is
  SYCL-only anyway; the original baseline lineage ran it; ICD pinned by run_baseline.sh
  v3 = the 9-ICD llvmpipe-fallthrough trap guard). Same-binary comparability with the
  40.15±0.11 incumbent anchor.
- REBUILD NOT needed (provenance verified). If a sha mismatches at preflight → the
  campaign aborts with the mismatch logged (rc=3 form), no silent substitution.

**D1.7 Per-arm discipline (three-column standard, D12/D14 convention)**
- EVERY arm: sibling+archgate check → sha256 probe PRE → arm → probe POST →
  sibling+archgate re-check → `arm_index.csv` row (D14 form + metric columns):
  `label,backend,ts,probe_pre,probe_post,class_post,tg128,pp512,pp2048,tg512,archgate,sibling,rc`.
- **POST class decides** band membership (D12/D14 convention); acquisition stamps ≠
  campaign truth (a window that passes 2-consecutive can die within minutes — the
  per-arm class-post stamps ARE the campaign truth).
- Violator re-run budget: max **1 PER violator** (D13 form; `-b2` replacement label,
  both samples on record, the replacement's POST class decides final membership, no
  chaining). A re-violator is recorded as a BAND-EXCURSION arm (excluded from the
  QUIET band, reported with its class stamps — NOT laundered, NOT suite-voiding: this
  is a baseline suite, its product is the stamped table, arm-level excursions are
  findings).
- Wedge protection: arm rc=124/137 → abort remaining arms (possible wedge; don't
  cascade) + the remaining arms are stamped skipped.
- Bench-number parsing: leading-numeric regex (`sed 's/[^0-9.].*//'` class) — the
  "± dev" tail breaks naive float(); dry-run parsers against real log lines BEFORE
  launch (the v1 gate-parser bug class that burned a quiet window on 2026-12-08).

**D1.8 Energy/tok-J convention (the recorded one)**
1 Hz sysfs sampling of `energy1_input` (card rail, context) + `energy2_input` (pkg
rail, attribution) over each arm window (run_baseline.sh v3 built-in sampler);
avg pkg W = Δenergy2/Δt over the arm window; **tok/J = tg t/s ÷ avg pkg W**
(`scripts/collect_results.py` convention — validated by exact old-era reproduction in
the original lane's README §2: quiet1208 SYCL fa_on → 21.12 W / 1.651 tok/J and
postreboot Vulkan fa_on → 24.6 W / 1.632 tok/J both reproduce exactly). Per-arm tok/J
on every arm per the mission's convention statement.

**D1.9 Stamping + rc semantics + honesty ledger**
- Stack stamping: `scripts/run_baseline.sh` per arm invocation (automatic: tree pin,
  compute-runtime, level-zero, kernel, host, date, ICD) — every number stamped.
- Header stamp: era boundary (2026-12-11 ~01:25:14Z reboot + affinity restructure;
  absolutes NOT comparable across it; the 05:2xZ neighbor-suspension regime note),
  mission, provenance shas, rules summary, mesh state at start, df.
- rc: **0** = suite complete (acquisition fired, arms ran — band membership per
  per-arm POST stamps; violators recorded, not suite-voiding) · **2** = DEFER (no
  clean opportunity within the caps; hunt evidence IS the record) · **3** = smoke
  preflight fail / provenance mismatch (device suspect).
- Same-window discipline throughout: all arms inside the acquired window, per-arm
  probes bracketing each arm, mid-campaign degradation stamped per-arm not laundered.
- Honesty ledger: every co-tenancy (sibling or archgate) overlapping any arm is
  stamped in `arm_index.csv` + progress.log; nothing auto-voided, nothing laundered.

**D1.10 Preflight + effective-config verification**
- Trivial REAL kernel smoke (`llama-bench -p 0 -n 8 -r 1`, 240s cap) AFTER acquisition,
  BEFORE any suite arm (wedged-device history — enumeration alone insufficient);
  fail → rc=3, device suspect. GPU visibility preflight per run_baseline.sh v3
  (sycl-ls / vulkaninfo discrete-GPU match) on every arm invocation (built-in).
- Effective config verified post-launch (separate ssh): launcher PID alive,
  progress.log header carries the effective env (GGML_SYCL_FEP2=0, BIN paths, binary
  shas, caps, arm list), OUT tree being written — the env-knob-scoping trap guard
  (knobs exported INSIDE the detached launcher, verified from its stamp not intent).
- Host ops: detached launch = `timeout 25` ssh + `setsid nohup … >log 2>&1 </dev/null &`
  + verify in a SEPARATE ssh call; explicit PIDs only, bracket pgrep patterns; NEW host
  scratch `~/arc-infer-baseline/new-era-quiet-20261211/` (the original lane's
  `new-era-20261211/` evidence tree never touched); df before launch; no orphaned procs
  at exit + cleanup recipe recorded in §7.

---

## 1. Arm set (the old quiet-band anchor set — reproduced, not invented)

<!-- the EXACT arm list from the original baseline record + W0 control -->

## 2. Binary provenance (verified before first use)

<!-- stack stamp / sha vs records; no rebuild -->

## 3. Acquisition + hunt log

### 3.0 Launch + effective-config verification (2026-12-11 06:21:55Z)

- **Launched** detached (host-ops recipe: `timeout 25` ssh + `setsid nohup … >launch.log
  2>&1 </dev/null &`; the ssh client hit its 25s timeout = the documented "hangs after
  detach" pattern, `LAUNCHED pid=66302` echoed = launch sequence ran). Verified in a
  SEPARATE ssh call: script pid **66303** (`bash ./newera_quiet_suite.sh`, ppid 66302 →
  ppid 1 = detached session leader, state Ss). Host scratch
  `~/arc-infer-baseline/new-era-quiet-20261211/` (NEW tree — the original lane's
  `new-era-20261211/` evidence untouched). bash 5.3, df 108G free.
- **Provenance preflight PASSED** (D1.6, no rebuild): sycl llama-bench `52d955d2…` ✓,
  sycl libggml-sycl.so.1.2.0 `78dd0353…` ✓, vulkan llama-bench `361a6579…` ✓ — all match
  the recorded prefixes; the campaign proceeded (no rc=3 abort).
- **Effective config verified post-launch** from `progress.log` stamps (D1.10 — the
  env-knob-scoping trap guard: verified from the stamp, not intent):
  `GGML_SYCL_FEP2=0` (stock-class, exported inside launcher) · BIN_SYCL=build-sycl/bin ·
  BIN_VK=build-vulkan/bin · caps Phase M ≤90min + Phase H ≤90min · arm list
  `w0_fa_on/ctx2k/energy_tg/vk_fa_on` REPS=3 ARM_TIMEOUT=600s · refined mesh pattern.
- **Mesh state at start**: sibling=**yes** (W4/W5 batch-serving ACTIVE — pids 56732/
  56733/63872 driver + 63874 llama-server + 64066 client, cells C2/C3 done, C4/C1
  running), archgate=**no** (quiet since Dec-8; ARCHGATE_FRESH_COUNT=0). r4 lane idle-
  waiting (neutral wrapper 59262 + launcher 59260 — both correctly ignored by the
  refined sibling pattern; the r4 driver will be caught by `[f]ep2_e2e` once W4/W5
  clears and the wrapper execs it).
- **Phase M (mesh-wait) started 06:21:56Z** (bound 90min → 07:51:56Z, 60s ps-polls, NO
  sha256 probe — the hunt phase owns probing). It waits for the mesh to clear (W4/W5 +
  r4 both finished, no fresh archgate) before Phase H hunts; if the bound expires with
  the mesh occupied it proceeds to Phase H anyway (honest log, D1.4).
- Monitoring: the suite is self-managing + bounded; this lane polls `progress.log` +
  `quiet_suite.done` and collects on completion (acquisition+arms → rc=0, or DEFER →
  rc=2 with the hunt evidence as the record). No orphaned procs at exit (cleanup recipe
  §7).

## 4. Stamped arm table (the QUIET-band deliverable)

<!-- rate, probe pre/post, class, sibling/archgate stamps per arm -->

## 5. Old-band validation deltas

<!-- old quiet classes vs true-quiet re-measure, with arithmetic -->

## 6. tok/J table

<!-- 1 Hz sysfs energy{1,2}_input, pkg rail, tok/J = tokens/Δpkg_J -->

## 7. Host end-state + cleanup recipe

<!-- no orphaned procs, df, cleanup recipe -->

## 8. Raw evidence

<!-- evidence/ tree pointers -->