# PRE-REGISTRATION — T2 confirmatory re-run lane (results/t2-confirm-20261221)

Committed BEFORE any measurement data (pre-reg-first discipline; the #126
lane's pre-reg was committed 2174150 pre-data and is the model). Mandate:
docs/PLAN.md decision-log entry "2026-12-21 20:57Z — post-#126 user
dispositions" (committed on master 685b9ca; grep '20:57Z' docs/PLAN.md
carried on this branch, verified at worktree creation).

Question: does the ~880 slow pp512 class from the #126 W-main window
(results/t2-stack-20261221/) REPRODUCE on the preserved T1+T2 build under an
identical-protocol fresh QUIET window? User decision (2026-12-21 ~20:55Z,
clarify interview, verbatim): "Confirmatory re-run first — a lane on the
preserved build (~/llama-t2-stack) + a fresh QUIET window: if the ~880 class
reproduces it is a real stack property (flag stands); if it collapses to
~1068 it was a regime artifact (re-adjudicate NEUTRAL)". All three outcomes
(REPRODUCE / COLLAPSE / MIXED) are valid landings; §3 is the contract.

## 0. Scope (fixed at dispatch)

- NO REBUILD. The instrument is the PRESERVED #126 build: host worktree
  ~/llama-t2-stack (detached at ba6a8fac8 = stack cfba3269f T1-synced + the
  3 T2 picks e5e518b5f/b8f1255f0/ba6a8fac8; bench stamp "ba6a8fac8 (13023)";
  F16=ON) + its build-sycl/bin. PRESERVED — never deleted, never rebuilt
  (a rebuild is ~30 min + disk; prefer reporting over a silent rebuild).
- Dispatch-time sha re-verification (2026-12-21 ~21:0xZ, recorded before any
  data): llama-bench sha256
  17646aebb0f149a4a0d47877ad2a2b4512e0fc9a76aa744d9d698b3abf8f5f46 == the
  #126 record's stamp; libggml-sycl.so.1.2.0 sha256
  ffb4da3dd614ec04be6f94585d11b51e637f951595b74969c2f2d59b877b8f25 == the
  #126 record's stamp; git HEAD == ba6a8fac886347fd7821b7656e9158a18c66396d.
  BOTH MATCH — instrument intact, no rebuild. The window script re-stamps
  both shas in its own stack.txt at window start (the in-window re-verification).
  A mismatch at any point => record + report (STOP-AND-REPORT, not silent rebuild).
- MEASURE + ADJUDICATE ONLY: no serving-build switch under any adjudication;
  adoption stays NO either way (the bisect §5 recommendation is undisturbed);
  no re-stamp (the release stamp remains the T1-sync one).
- Model: ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf (+ -00002-of-00002);
  bench = plain -ngl 99 (no -ot) — byte-identical recipe to the #126 window.
- Disk: 29G free / 95% used at dispatch (live-verified; the #126 record says
  94% — churn recorded honestly). No rebuild => minimal footprint. df ledger
  before/after; NO deletions (the JUDGMENT cleanup list is PARKED — a user
  word is required for any deletion; a pinch => record + report).

## 1. Protocol identity (adjudication validity requires it)

The window is IDENTICAL to the #126 W-main window — same arm sequence, same
commands, same stamps, same bands, same gates:

1. preflight-trivial — `-p 0 -n 8 -r 1` (device-health gate; rc!=0 => rc=4,
   trap restores serving).
2. warmup-absorber — `-p 512 -n 8 -r 1` (LABELED, NOT verdict: the
   first-use-JIT absorber. A warm start is EXPECTED here — the preserved
   build's kernel images were JIT-compilated during the original window and
   the driver caches compiles process-to-process, one-time-per-kernel-image —
   but the absorber still runs for protocol identity; a first-run violator
   would itself be evidence against the lazy-device-image hypothesis).
3. w0 — the anchor `-p 512 -n 128 -r 3` (the anchor-class quantity is its
   tg128; floor >= 40; committed as w0_value.txt).
4. m1, m2, m3 — three INDEPENDENT invocations of the measured-cell command
   `llama-bench -m <UD pair> -ngl 99 -fa 1 -p 512 -n 128 -r 3` (the verdict
   recipe; prints pp512+tg128 cells).
5. g1, g2, g3 — three invocations of `-p 0 -n 128 -r 3` (tg-pure, REPORT-ONLY).

n=3 independent invocations per verdict cell; verdict quantity = MEDIAN of
the printed means; min/max/within-run rel-sd/cross-run rel-sd all reported.
Zero-config, one setvars'd shell, RUNPATH-isolated (ldd-verified in the
window's stack.txt; setvars sourced with the nounset guard before invoking
the bench binary). ARM_TIMEOUT 1200s per arm.

## 2. Instruments (copied + adapted from the #126 committed set)

Copied from results/t2-stack-20261221/raw/run-20261221/ into the fresh host
OUT dir ~/upstream-reverify/t2-confirm/ (NEVER clobber the original w-main
evidence — both records cite their own):

- t2confirm-window.sh  (adapted from t2-window.sh)
- parse-t2confirm.py   (adapted from parse-t2stack.py)

ADAPTED-VERBATIM layer (both instruments): the parsing rules of record —
U+00B1 (not ASCII +/-) split; leading-numeric regex extraction;
arm_index.csv POSITION-based parse (sibling column may be comma-joined —
trailing fields via NEGATIVE indices); the raw re-derivation path (the
parser independently re-parses the RAW arm logs and cross-checks the csv —
0 mismatches is itself a gate); the band constants = the pre-reg §3.1 values
(primary reference 1065.64/47.37; ±5% band [1012.36, 1118.92]; tg128 guard
45.0) — dry-run-validated digit-exact vs the gate-lane data at #126, reused
as-is.

DISCLOSED DEVIATIONS (all ADDITIONS; zero removals; all observation-only or
conditional — none touches the verdict cells or the gates):

D1. Energy-counter sampler (pre-registered secondary evidence (a), §5): a
    1 Hz background loop reading
    /sys/class/drm/card1/device/hwmon/hwmon0/energy{1,2}_input (card1 = the
    B50, verified via the PCI path 0000:01:00.0; energy1_label/energy2_label
    read + recorded at start — the project's power methodology, µJ counters),
    started after the stack stamp and killed by explicit PID before the
    restore phase. Observations, never gate inputs. Zero downtime impact
    (parallel to the arms; ~600 lines × ~60 B).
D2. dmesg delta (secondary evidence (c)): `sudo dmesg` captured pre-stop and
    post-restore; the GPU-relevant diff recorded verbatim. Observations only.
D3. Cooldown-idle variant (secondary evidence (b)): a CONDITIONAL phase
    after g3 — fires ONLY IF (i) all three m-arm pp512 means < 1012.36 AND
    (ii) the elapsed serving-down interval at phase start <= 480s; then a
    300s labeled idle + ONE extra arm cd1 with the EXACT measured-cell
    recipe, fully stamped, recorded as arm "cd1" — an OBSERVATION arm, never
    a verdict input, never in the n=3 set. Skipped => the reason is logged.
    Idle-recoverability is the thermal-hysteresis signature (interpretation
    in §5; never a gate input under any adjudication).
D4. [n]vtop added to the sibling ps-check pattern list (coverage-INCREASING
    disclosure: nvtop observed on the host at dispatch — PID 79344, ~19% of
    one core; a monitoring tool, not lane work; stamped honestly like any
    other sibling presence — overlap is recorded, not auto-voiding).
D5. window.rc marker file written by the EXIT trap (recovery aid for the
    child-death discipline: the exit code is readable after the fact without
    parsing progress.log).
D6. Window label/OUT: WLABEL=w-confirm, OUT=~/upstream-reverify/t2-confirm/w-confirm
    (fresh dir; verified absent at dispatch).

## 3. Adjudication rules (machine-fixed; the contract)

Let P1, P2, P3 = the pp512 printed means of m1/m2/m3 (the -b2 replacement
set if any violator re-run fired — §4), Pmed = median(P1..P3), and
spread = cross-run rel-sd = 100×(max−min)/mean.

Constants (fixed pre-data):
- FAST_FLOOR = 1012.36 (= 1065.64 × 0.95, the ±5% band floor of the primary
  reference of record).
- NEUTRAL band = [1012.36, 1118.92] (= 1065.64 × [0.95, 1.05]).
- SLOW_BAND = [850.00, 950.00] — the historical slow-class band: every
  observed slow-class verdict reading lies inside it (870.09±4.08 bisect
  T2-alone W2; 873.75 #126 m3; 882.37 t1-sync run1; 884.48±13.01 #126 m2;
  the 905.40 warmup-absorber reading is labeled non-verdict), and it
  excludes the fast/reference class (>= 1012.36) with margin on both sides.
- SPREAD_MAX = 10.0% — the cross-run rel-sd above which a window counts as
  high-spread. Basis: the #126 window's 20.67% (4× the ±5% band basis) is
  the recorded underpowering class; 10% = 2× the band basis; historically
  tight windows show 1–4% cross-run spread.

PRECEDENCE (fixed; the task's rules 1 and 3 can conflict on an all-fast
high-spread window — the MIXED test wins, because a high-spread window is
underpowered in BOTH directions, the #126 class):

1. MIXED := (at least one run >= FAST_FLOOR AND at least one < FAST_FLOOR)
   OR (spread > SPREAD_MAX).
   - 1 fast + 2 slow, or 2 fast + 1 slow => MIXED.
   - all three fast but spread > 10% => MIXED (high-spread; disclosed).
   - any verdict value unparsable/None => INCOMPLETE (record + report; never
     fabricate a verdict from missing data).
   => verdict PERSISTS: the underpowered status from #126 PERSISTS. The new
   evidence is recorded honestly — the recurrence pattern across windows IS
   data (it strengthens either the regime-artifact reading or a genuine
   bistable-state reading); the #126 flag stays as landed, never laundered.
   The bounded dated addendum on results/t2-stack-20261221/README.md still
   lands (all three outcomes get one — future readers of #126 must see the
   resolution), carrying the PERSISTS adjudication + the new evidence.
2. NOT mixed AND all three runs >= FAST_FLOOR (=> Pmed >= FAST_FLOOR):
   => verdict REGIME-ARTIFACT: the ~880 class did NOT reproduce; the #126
   window was a regime artifact. The #126 REGRESSION flag is re-adjudicated
   NEUTRAL/SUBSUMED and landed as a BOUNDED IN-PLACE DATED ADDENDUM on
   results/t2-stack-20261221/README.md (the AMEND precedent: annotate IN
   PLACE citing this record + the verdict — never rewrite history). The T1+T2
   stack reads at the reference class on this window.
3. NOT mixed AND all three runs < FAST_FLOOR:
   => verdict REAL-STACK-PROPERTY: the slow class REPRODUCES; the #126
   REGRESSION flag stands CONFIRMED (adoption stays NO — zero product impact
   either way; serving stays on the stamped T1-only build under any
   adjudication). Sub-reading (fixed): slow_class_consistent = all three
   within SLOW_BAND. If NOT all within SLOW_BAND (e.g. a run at 830 or 990),
   the flag STILL stands (median below floor, tight window = verdict-grade
   reproduction of a below-floor state) but the value class is NEW — recorded
   verbatim, never laundered into the historical class.

Gate overlay (unchanged from #126 — controls the verdict-GRADE claim, not
the adjudication enum):
- w0 floor: tg128 >= 40 (anchor-class quantity, same metric class). w0 < 40
  => the whole campaign caps at REPORT-ONLY (stamped, never laundered).
- QUIET grade: every measured arm QUIET-class (all 5 stamps <= 6.2s, zero
  band excursions; per-arm stamps ARE the campaign truth — acquisition alone
  never claims verdict-grade). MARGINAL-class arms cap the claim at
  REPORT-ONLY per leg.
- rc: all arms rc=0.
- Contamination rule (verbatim #126 pre-reg §3.2): a run with within-run
  rel-sd > 10% OR > 25% below the runs-2-3 median => DRIFT VIOLATOR; the
  pre-registered -b2 re-run REPLACES it in the final set (max 2 re-runs per
  campaign), the original KEPT + labeled, never laundered. A huge-rel-sd
  FIRST run is treated as a drift violator. The warmup absorber (§1 item 2)
  is the first line of defense; the rule is the backstop. NOTE: a warm start
  is expected (§1) — a first-run violator here would be anomalous and is
  itself evidence against the lazy-device-image hypothesis; it is recorded,
  not assumed.
- tg128: same recipe (expected NEUTRAL again — the original 46.86 was
  verdict-grade; a same-window read adds consistency evidence). Guard
  T >= 45.0 (0.95 × 47.37). The tg128 side is reported + gated but does NOT
  change the pp512 adjudication enum (the task's adjudication rules are
  pp512-median-centric); T < 45.0 is recorded as a new fact + anomaly.

Deltas: vs the PRIMARY reference (stamped gate-C medians 1065.64/47.37, the
ratified anchor of record) and the SECONDARY (t1-sync medians 1056.07/46.83,
reported alongside — the cross-day drift class).

## 4. Violator re-run mechanics (if the contamination rule fires)

- ONE pre-registered replacement per violator arm (-b2 suffix; replaces its
  base in the final set; the original KEPT + labeled in arm_index.csv + the
  record); max 2 re-runs per campaign; standing violation => rc=2 DEFER
  exit, never laundered.
- The -b2 re-run happens INSIDE the window (serving still down), before the
  post battery/restore — the window script does NOT auto-run it (the #126
  shape: the rule is pre-registered; the replacement is a live decision).
- The parser resolves the verdict set as: for each base in (m1,m2,m3), use
  m{base}-b2 if that row exists, else the base row. Both rows are committed.
- If a violator fires and the window completes unattended (no -b2 run), the
  violator arm is kept + labeled and the campaign is downgraded per the
  standing rules (the adjudication is still computed + recorded; the
  verdict-grade claim caps at REPORT-ONLY).

## 5. Secondary mechanism evidence (pre-registered; observations, never gate inputs)

The #126 record's hypotheses (results/t2-stack-20261221/README.md §6.1):
(a) GPU-side thermal/power saturation under sustained XMX load with
    hysteresis (passively-cooled chassis; NOT guest-confirmable — no
    xpu-smi, no intel_gpu_frequency under xe); (b) per-process lazy
    device-image state (weakened by the documented process-to-process driver
    caching); (c) PLE/mmap page-cache state (weakened — the tg arms also
    touch PLE and were healthy). The mechanism stays OPEN after the primary
    adjudication under every outcome; the guest-measurable additions below
    are pre-registered now, run only within the downtime budget, and are
    observations under ANY verdict:

(a) ENERGY-COUNTER SAMPLING (always-on, D1): 1 Hz samples of
    energy1_input/energy2_input from card1's hwmon (labels recorded at
    start). Post-hoc: per-arm power = Δenergy/Δt over each arm's interval
    (arm timestamps from arm_index.csv + progress.log); correlate the
    slow/fast cells against the pkg-rail power state. Counter-wrap guard:
    a negative delta marks the interval invalid (recorded, never guessed).
(b) COOLDOWN-IDLE VARIANT (conditional, D3): fires ONLY if the slow class
    reproduces (all three m-arm pp512 < 1012.36) AND the downtime budget
    allows (elapsed <= 480s at phase start); then 300s idle + arm cd1
    (exact measured-cell recipe). Interpretation (pre-fixed, observation-
    only): cd1 reading FAST-class after a slow window => idle-recoverability
    = a thermal-hysteresis signature (supports the regime-artifact reading
    even where the in-window class was slow); cd1 reading SLOW => a stable
    slow state under idle (supports the saturation/real-stack reading).
    Never a gate input; never part of the n=3 verdict set.
(c) DMESG DELTA (always-on, D2): pre-stop vs post-restore capture; the
    GPU-relevant diff (xe/drm/wedge/timeout patterns) recorded verbatim.

## 6. Window discipline (identical to the original)

- Probe command (canonical, band-comparable): `/usr/bin/time -f "%e" bash -c
  "head -c 1G /dev/urandom | sha256sum >/dev/null"` (elapsed seconds).
- Bands: QUIET <= 6.2s, MARGINAL <= 12s, else DEGRADED.
- Acquisition: poll at ~25-30s cadence until 2 CONSECUTIVE readings <= 6.2s
  with sibling clear. Deadline 30 min from window open. On deadline: best
  stable window <= 12s class => PROCEED with the honest MARGINAL/DEGRADED
  class stamp (REPORT-ONLY cap); no <= 12s window => rc=2 DEFER exit (a
  VALID stamped outcome; the EXIT trap restores serving either way).
- Per-arm stamps = CAMPAIGN TRUTH: every arm carries 3 pre + 2 post probes
  (RELEASE-GATES §3.2). window_class.txt records ACQUISITION only — a window
  that passes acquisition can die within minutes; per-arm band excursions
  void the verdict-grade claim (user judgment can downgrade a gate-passing
  campaign to REPORT-ONLY — amend in place, never a rewrite).
- Sibling ps-checks BEFORE EVERY arm + probe burst: bracket patterns covering
  the arc-infer signatures ([l]lama-server, [l]lama-bench, [s]ha256sum,
  [n]inja, cc1plus, icpx, dpct, cmake, make) AND the sibling chunker
  workstream's signatures (docker/wine/qemu/chunk/quantize/imatrix/nohup
  probe loops — dockerd idle is the known sibling runtime, NOT contention by
  itself) AND [n]vtop (D4). The productize sibling is RPi-local (HOST-FREE
  this session — Lane A owns the host), so expect idle qemu-ga/dockerd only;
  stamp honestly — overlap is recorded per-arm (sibling_stamps.log), NOT
  auto-voiding (the band bar decides).
- Streak watcher: NOT armed for this lane (my own probes would count as
  sibling work in the overlap-free acquisition gate; the acquisition loop
  lives inside the window script itself). No watcher of any kind is armed
  unless stopped before acquisition.
- Regime attribution: sustained above-band load is three-way-classified
  (chunker-native vs host-neighbor vs clean) BEFORE declaring a regime —
  read the live process argv (bracketed pgrep) + guest free/swap. A degraded
  probe caused by my own process is expected — patience + evidence-logging.
- The original window acquired in 32s (3.47/3.46); evening windows have been
  healthy. The 45/45-probe QUIET precedent (3.31-3.57s) is the target class.

## 7. Serving coordination (stop -> measure -> restore; END UP)

Serving is UP at dispatch (PID 78517 verified live at ~21:0xZ; port :8080 —
PORT FACT, NOT 8128; pidfile ~/arc-infer-serving/server-longctx-max.pid ==
live; /health 200). The window:

1. Stop explicitly INSIDE the window: read the pidfile PID, verify live,
   SIGTERM + bounded wait (30s) + explicit-PID escalation; screen
   quit/wipe (serve-longctx); VRAM settle (sleep 5); renderD128-free check
   (sudo fuser, bounded 60s wait; still-held => rc=4 device-busy abort,
   server restored by the trap).
2. Measure (the §1 matrix).
3. Restore via ~/arc-infer-serving/redeploy-longctx-max-r2.sh — EXEC-BIT
   CHECK FIRST (ls -l; chmod 775 if stripped — the #125 rc=126 "Permission
   denied" class; verified -rwxrwxr-x intact at dispatch, re-checked at
   window start); invoke as `bash <script>` so the exec bit cannot matter
   (the #126 lane's working pattern). The script is self-verifying (kill-old,
   abort-if-present, launch in screen, bounded wait-for-APPEARANCE, health
   poll with double-negative liveness rule, pidfile write, smoke).
4. Verify end state: /health 200 + pidfile == live PID + port :8080 LISTEN +
   geometry (n_ctx_slot / listening log lines). END STATE: UP + healthy +
   pidfile==live.
5. EXIT trap: any exit path with serving stopped => restore + verify (the
   gate-lane pattern); the trap log is committed.

Downtime budget: ~10 min expected as-run (the #126 original was 409s; the
gate lane ~9 min; the xunpack lane ~63 min — the as-run actual is reported
honestly either way). The cooldown-idle phase (D3), if it fires, adds ~5.5
min (300s idle + arm) — worst case ~15 min total; the phase's own budget
check (elapsed <= 480s at start) bounds it, and the as-run actual is reported
honestly.

## 8. Parsing rules (committed before the parser runs)

- llama-bench prints UTF-8 U+00B1 (±), NOT ASCII "+/-" — match BOTH forms;
  the proven extraction: split the table row on '|', field 9, strip spaces,
  split on U+00B1.
- Number extraction uses a leading-numeric regex (sed 's/[^0-9.].*//') — the
  "± dev" tail breaks float()/shell arithmetic.
- Dry-run the gate logic against a real log line before launch (the #126
  parser was dry-run digit-exact vs the gate-lane C0_w0 record: pp512
  866.64/18.89, tg128 45.93/0.54 — the adapted parser is re-validated the
  same way against the #126 w-main tree before this window opens).
- arm_index.csv sibling column may be UNQUOTED with comma-joined pids —
  parse by POSITION (front fields arm..rc stable; trailing fields via
  NEGATIVE indices).
- DUMP the output schema before writing any parser against a JSON whose
  schema hasn't been seen.

## 9. Record + landing plan

- results/t2-confirm-20261221/: PRE-REGISTRATION.md (this file, FIRST
  commit, pre-data); README.md (verdict + adjudication + anomalies verbatim);
  raw/run-20261221/ with the COMPLETE verdict-parser input structure
  (arm_index.csv, per-arm RAW logs, probes.log, sibling_stamps.log,
  window_class.txt, w0_value.txt, stack.txt, df ledgers, energy samples,
  dmesg delta, restore.log, verdict-t2confirm.json) + the instruments
  (t2confirm-window.sh, parse-t2confirm.py).
- PLUS the bounded dated addendum on results/t2-stack-20261221/README.md
  carrying the adjudication (ALL THREE outcomes get one — in-place, never a
  rewrite; future readers of #126 must see the resolution).
- PLUS the PLAN.md OUTCOME entry at EOF (chronological after the 20:57Z
  entry; if the productize sibling's entry landed first, rebase keep-both —
  never pick one side).
- Gitea PR via POST http://gitea-host:3000/api/v1/repos/admin/arc-infer/pulls
  (the /admin/... web path 405s on POST; token: T=$(cat
  ~/.config/gitea/token) in the CURRENT shell + curl -H
  "Authorization: bearer $T" with an EXPLICIT space; auth headers by
  concatenation; confirm via GET, never by the POST alone). NO self-merge
  (the parent verifies+merges). No censor_public.sh, no github-remote push,
  no host deletions, no pkill -f (explicit PIDs + bracket patterns), no
  serving-build switch, no host reboot, no upstream posting.
- Commit sequence: pre-reg FIRST (this file), skeleton, instruments,
  window-open, window tree, record + addendum + PLAN.md OUTCOME + lane-close
  LAST. Push EVERY commit to origin (Gitea).

## 10. Recovery + child-death notes

Host-side detached jobs SURVIVE this lane's death: on any resume, check host
state FIRST (bracket-pattern ps for the window/bench procs + marker files
window.rc/progress.log + transcript tail + worktree HEAD + committed
artifacts) before relaunching — NEVER double-launch. ssh-after-setsid-detach
timeouts are a documented class (wrap the launch ssh in timeout 25; verify in
a SEPARATE ssh call). If this lane's final message is lost, the branch + PR +
committed record ARE the source of truth. Work style: skeleton commit first,
the record grows in MANY small commits, push every commit, checkpoint-and-exit
if a response degenerates.