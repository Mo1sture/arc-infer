# PRE-REGISTRATION — T2 stack-test lane (results/t2-stack-20261221)

Committed BEFORE any measurement data (pre-reg-first discipline). Mandate:
docs/PLAN.md decision-log entry "2026-12-21 19:54Z — T2 stack-test lane
DISPATCHED". Question: does the T2 QSA/top-k series (fd214da4e + d521ac526 +
7dcd1aff8) add ANYTHING measurable on top of the T1-synced shipping stack
(cfba3269f)? Expected marginal value is SMALL (bisect §4 overlap inference:
T2 alone +18.43% pp512 but full-tree e2dd = T1+T2+19 others ≈ T1 alone, so
T2's marginal on top of T1 is ≈ 0 within ~±5% resolution). A NEUTRAL/SUBSUMED
verdict is a VALID, valuable landing — it closes the item honestly.

## 0. Scope (fixed at dispatch)

- BENCH-ONLY build: llama-bench target + libs in a dedicated worktree build
  dir (~/llama-t2-stack/build-sycl). The serving build is NOT switched;
  ~/llama.cpp_mainline/build-sycl/bin is NOT touched. No full serving set
  (disk/time justification: 29G free at dispatch; bench-only build is the
  bisect-proven shape, ~31 min on this host; a full set would cost ~2-3x for
  no verdict-relevant benefit — functional verification comes from the bench
  arms themselves, rc=0 + sane numbers + preflight, the bisect T2-alone
  pattern). No server smoke added (the serving restore IS the smoke path).
- MEASURE + RECOMMEND ONLY: adoption of the T2 picks is a POST-RECORD USER
  decision. This lane never switches serving, never re-stamps.
- Host worktree: git worktree add --detach ~/llama-t2-stack cfba3269f, with
  add-rc + `git rev-parse HEAD` == cfba3269f0cea14405044983b115c03d853418db
  verified BEFORE the first pick (the 2026-12-18 serving-tree misfire lesson:
  never continue past a failed worktree-add).

## 1. The picks (order matters, dependency-closed as tested)

Base: cfba3269f0cea14405044983b115c03d853418db (T1-synced stack; tree-IDENTICAL
to the bisect's tested a8dad79f9 per the t1-sync lane's git diff --quiet).

| # | upstream SHA | subject | bisect pick SHA (on 3fa2d131d) | bisect diffstat |
|---|---|---|---|---|
| 1 | fd214da4e | sycl : Implement top_k mask (#33697) | f1426e045 | 3 files +176/-256 |
| 2 | d521ac526 | qwen4exp : attend to the QSA selection through K/V row lists (#33007) | ef43a4c67 | 11 files +1300/-14 |
| 3 | 7dcd1aff8 | sycl: support ggml_internal_top_k_rows (#34569) | 70b23e7f3 | 4 files +345/-1 |

All three upstream originals are reachable on the host (verified live:
git cat-file -t in ~/llama.cpp_mainline — all commit objects present; the
bisect cherry-picked them on this host, origin = github.com/ggml-org/llama.cpp).
The bisect pick objects f1426e045/ef43a4c67/70b23e7f3 are ALSO reachable —
the bisect worktree (~/llama-eng-ab) is gone but the objects survived in the
mainline repo, so the bisect's resolved TREES can be inspected directly
(git show 70b23e7f3:<path>) as a cross-check on my resolutions.

cherry-pick -x in the order above. ALL THREE conflicted in the bisect run
(engine-local parallel implementations); the recorded resolutions are VERBATIM
in results/prefill-bisect-20261218/raw/run-20261218/t2-qsa-topk/pick-log.txt —
reproduce the same SEMANTIC handling:

1. **fd214da4e**: top-k-mask.cpp/hpp add/add -> take THEIRS (upstream kernel =
   the commit substance under test; engine local kernel 848682f12 replaced;
   symbol signature identical ggml_sycl_op_top_k_mask(ctx,dst) so dispatch
   links). ggml-sycl.cpp supports_op conflict -> keep the ENGINE strict case
   (F16/F32 acceptance + full shape validation + GGML_SYCL_TOP_K_MASK knob
   gating default-1); upstream minimal case semantically subsumed. Verify
   dispatch-case/include counts (no duplicates introduced).
2. **d521ac526**: ggml-cpu/ops.cpp reconstructed on the engine version (the
   pick's 2 hunks re-inserted at semantic anchors: top_k_rows function block
   after ggml_compute_forward_top_k_mask end; dispatch entry after the saxpy
   internal-op entry; engine local rt_indexer/router_fused/moe_persistent
   blocks preserved verbatim). ggml-cuda/internal-ops.cu -> THEIRS wholesale
   (CUDA dead in this build — side effect recorded: imports intermediate
   upstream MoE-cache CUDA content into the dead file). src/llama-cparams.h ->
   keep the ENGINE local block (fused_router/moe_persistent/fused_shexp_gate/
   fused_indexer_qk/rt_indexer*/fused_top_k_mask) + apply the pick's only
   semantic change there (fused_kv_rows comment -> upstream row-lists wording;
   upstream fused_conv_2d_dw/auto_fcdw fields NOT imported — they belong to
   intermediate unpicked commits). qwen4exp.cpp/llama-graph.cpp/
   llama-context.cpp/models.h/ggml-backend-meta.cpp merged clean in the bisect
   run.
3. **7dcd1aff8**: ggml-sycl.cpp -> keep the ENGINE strict TOP_K_MASK case
   (from the fd214da4e resolution) + append the pick's NEW GGML_OP_CUSTOM case
   (top_k_rows internal-op support = the commit substance; upstream's simple
   TOP_K_MASK case not duplicated). ops.cpp: remove the 1 saxpy table
   duplicate created by the d521ac526 reconstruction (folded into this commit,
   recorded). Enclosing functions verified bool-returning.

CAUTION: those resolutions were produced on base 3fa2d131d; base cfba3269f
additionally carries the 4 T1 picks (which touched ggml-sycl.cpp + common.hpp
+ the fused-gemm/layout/esimd files). Conflict shapes MAY differ — resolve per
the same PRINCIPLES and record every deviation verbatim in MY OWN pick-log
(raw/run-20261221/pick-log.txt). Bisect diffstats are reference points;
differences on shared files are expected where T1 overlaps — explain each.

Semantic verification per pick: grep the sentinel symbols (ggml_sycl_op_top_k_mask,
GGML_OP_TOP_K_MASK engine-strict case, ggml_internal_top_k_rows / top_k_rows
function + dispatch entries, fused_kv_rows upstream wording); zero conflict
markers remain; record pick SHAs + diffstats.

Engine-local divergence watch (bisect §5.3): d521ac526 touches qwen4exp.cpp /
llama-graph.cpp / llama-context.cpp where the engine has local rewrites (INT2
DPAS expert path + qwen4exp graph rewrites). The bench arms' functional
verification — model loads + every arm rc=0 + numbers at the expected class —
IS the expert-path interplay check; recorded in the README.

## 2. Build (flags of record + stamps)

- Pattern: ~/upstream-reverify/prefill-bisect/build-unit.sh (proven 2026-12-18,
  bench-only target, nice -n 10 -j3, server stays UP during the build).
- Flags: Release, GGML_SYCL=ON, GGML_SYCL_F16=ON, GGML_SYCL_DNN=ON,
  GGML_SYCL_GRAPH=ON, GGML_SYCL_HOST_MEM_FALLBACK=ON, GGML_SYCL_SUPPORT_XMX=ON,
  GGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON, GGML_SYCL_TARGET=INTEL, GGML_CPU=ON,
  GGML_NATIVE=ON, GGML_OPENMP=ON, tests/examples OFF (GGML_ + LLAMA_).
- setvars.sh sourced with the nounset guard (set +u/-u) BEFORE any cmake step
  (the ONEAPI_ROOT configure trap); correct-env signal = "Using oneAPI Release
  SYCL compiler (icpx)" banner; a build dying in SECONDS = read the log TOP.
- GGML_SYCL_F16:BOOL=ON verified in CMakeCache (the silent-FP32 trap costs
  ~39% on prefill and would masquerade as a T2 verdict).
- Stamps: worktree HEAD + pick SHAs; llama-bench sha256; libggml-sycl.so sha
  tracked SEPARATELY (the split-brain lesson); build rc + log head/tail;
  df before/after (disk guard: abort build rc=3 below 6G free, the bisect
  pattern — a pinch is recorded + reported, NEVER resolved by deletion; the
  JUDGMENT-class cleanup items are PARKED user-gated).

## 3. Verdict bars vs the stamped reference

**Reference of record (PRIMARY)** — the release-gate lane's stamped Gate C
medians (results/release-gate-t1sync-20261221/, ratified 2026-12-21, the
anchor of record): **pp512 1065.64 / tg128 47.37** (n=3 medians of printed
means on the T1-synced build cfba3269f, W-C QUIET window 06:41-06:45Z).
**Secondary reference (reported, not gated)** — the t1-sync lane's medians
(results/t1-sync-20261220/): pp512 1056.07 / tg128 46.83.

Every delta in this record is computed against the PRIMARY reference unless a
line says otherwise; the secondary reference is reported alongside every
primary delta (the two references agree within +0.91%/+1.15% — the cross-day
drift class).

**Verdict quantity**: MEDIAN of the n=3 printed means per cell (the t1-sync
§3 matrix convention). Min/max, within-run rel-sd (each run's printed +/- sd
as % of its mean), and cross-run rel-sd are all reported; cross-run rel-sd is
NOT gated (the drift gate = the within-run steady set, RELEASE-GATES §3.4).

**Band basis**: the bisect's ~±5% measurement resolution (cross-window
engine-baseline drift +4.3%, W1->W1b2; record §4) + the cross-day drift class
(gate-C vs sync medians differ +0.91%/+1.15% same-build same-day).

### 3.1 The bands (EXACT numbers, fixed pre-data)

Let P = T1+T2 pp512 median, T = T1+T2 tg128 median (anchor-comparable cell,
the -p 512 -n 128 -r 3 arms), both n=3 medians.

- **NEUTRAL / SUBSUMED** (the expected landing):
  P within [1012.36, 1118.92]  (= 1065.64 x [0.95, 1.05], the ±5% resolution
  band around the primary reference)  AND  T >= 45.00  (= 0.95 x 47.37, the
  decode guard).
  => verdict NEUTRAL/SUBSUMED: T2's marginal on top of T1 is indistinguishable
  from zero at this instrument's resolution; the bisect §4 overlap inference
  is CONFIRMED by direct measurement. Recommendation: T2 stays out of the
  shipping critical path (the bisect §5 recommendation stands); the item is
  CLOSED honestly. Adoption remains a user decision either way.
- **POSITIVE-RESIDUAL**: P > 1118.92 (beyond resolution UPWARD) with ALL
  control gates green (w0 >= 40, every measured arm QUIET-class, within-run
  drift gates pass, all rc=0).
  => ADOPTION RECOMMENDATION (the T2 series adds a detectable residual on top
  of T1; user decides post-record whether to cherry-pick onto the serving
  tree + run a serving-switch window).
- **REGRESSION**: T < 45.00 (the 0.95x-anchor decode guard, the t1-sync
  0.95x pattern) OR P < 1012.36 (beyond resolution DOWNWARD).
  => flag + NO-ADOPTION recommendation (the T2 stack costs more than it adds
  at this model+geometry; record the regression class + magnitude).

The tg128 guard is evaluated on T (the anchor-comparable tg128 cell from the
-p 512 -n 128 -r 3 arms — the SAME metric class as the reference anchor). The
tg-pure cell (-p 0 -n 128 -r 3) is REPORT-ONLY context, never a gate input.

### 3.2 Control gates (all legs)

- w0 anchor floor: tg128 >= 40 t/s (RELEASE-GATES §3.1 W0_FLOOR; quiet
  control class 42-45, gate-C observed 45.93). w0 < 40 => the whole campaign
  caps at REPORT-ONLY (stamped, never laundered).
- Drift gate: within-run rel-sd <= 10% per arm (the steady-set rule).
- Contamination rule (first-use JIT): a run with within-run rel-sd > 10% OR
  > 25% below the runs-2-3 median => DRIFT VIOLATOR; the pre-registered -b2
  re-run REPLACES it in the final set (max 2 re-runs per campaign), the
  original is KEPT + labeled, never laundered. A huge-rel-sd FIRST run is
  treated as a drift violator (the bisect W1 rep-1 class, rel-sd 81.49%).
  The preflight absorber (§4) is the first line of defense; the rule is the
  backstop.
- QUIET grade for verdict claims: every measured arm QUIET-class (all 5
  stamps <= 6.2s, zero band excursions) + w0 PASS + control gates PASS.
  MARGINAL-class arms cap the claim at REPORT-ONLY per leg.

## 4. The measurement matrix

Per-arm command shape (byte-identical to the t1-sync re-baseline recipe;
zero-config, one setvars'd shell, RUNPATH-isolated — ldd-verified in the
window's stack.txt):

- measured cells: `llama-bench -m ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
  -ngl 99 -fa 1 -p 512 -n 128 -r 3` — emits BOTH the pp512 and the tg128
  (anchor-comparable) cells. Plain -ngl 99: body VRAM-resident, PLE rows
  lazy-read from host mmap; NO -ot override for bench (serving-style -ot is
  NOT needed for the bench recipe).
- tg-pure cells (REPORT-ONLY): `-p 0 -n 128 -r 3`.

Arm sequence (all inside ONE window, serving stopped):

1. `preflight-trivial` — `-p 0 -n 8 -r 1` (device-health gate; rc!=0 => rc=4
   exit, server restored by the EXIT trap).
2. `warmup-absorber` — `-p 512 -n 8 -r 1` (LABELED warm-up, NOT part of the
   verdict set: the first-use-JIT absorber — new kernel images compile at the
   first MoE prefill in a fresh build; the bisect W1 base run hit rel-sd
   81.49% exactly this way; the T1 grouped-GEMM image in a NEW build dir may
   be cold even though the driver cached it for the t1-sync build — process-
   to-process caching is per-kernel-image, magnitude-dependent).
3. `w0` — the w0 control anchor, `-p 512 -n 128 -r 3` (the tg128 number is
   the anchor-class quantity — a pp-class anchor silently shifts the gate).
   Stamped alongside every arm; committed as w0_value.txt.
4. `m1`, `m2`, `m3` — three INDEPENDENT invocations of the measured-cell
   command (n=3 per cell class; the pp512 + tg128 verdict cells).
5. `g1`, `g2`, `g3` — three invocations of the tg-pure command (REPORT-ONLY).

n=3 independent invocations per cell; verdict quantity = median of the three
printed means per cell. ARM_TIMEOUT 1200s per arm (the t1-sync arms ran
24-28s wall). No env knobs for the bench arms (zero-config); the setvars
source lives INSIDE the window script (nounset guard) — no external knob
scoping needed; the effective config is confirmed from each arm's output
(the "build:" stamp line) right after launch.

## 5. Window discipline (probe battery + stamps + sibling checks)

- Probe command (canonical, band-comparable): `/usr/bin/time -f "%e" bash -c
  "head -c 1G /dev/urandom | sha256sum >/dev/null"` (elapsed seconds).
- Bands: **QUIET <= 6.2s, MARGINAL <= 12s, else DEGRADED**.
- Acquisition: poll at ~25-30s cadence until **2 CONSECUTIVE** readings
  <= 6.2s with sibling clear. Deadline: 30 min from window open. On deadline:
  if the best stable window achieved is <= 12s class => PROCEED with the
  honest MARGINAL/DEGRADED class stamp (claim caps REPORT-ONLY per leg); if
  no <= 12s window exists => **rc=3 DEFER exit** (valid stamped outcome; the
  EXIT trap restores serving either way).
- Per-arm stamps = CAMPAIGN TRUTH: every arm carries 3 pre + 2 post probes
  (RELEASE-GATES §3.2). window_class.txt records ACQUISITION only — a window
  that passes acquisition can die within minutes (the mid-campaign-degradation
  rule); per-arm band excursions void the verdict-grade claim (user judgment
  can downgrade a gate-passing campaign to REPORT-ONLY — amend in place, never
  a rewrite).
- Sibling ps-checks BEFORE EVERY arm + probe burst, bracket patterns covering
  arc-infer signatures ([l]lama-server, [l]lama-bench, [s]ha256sum, [n]inja,
  cc1plus, icpx, dpct, cmake, make) AND the sibling chunker workstream's
  signatures (docker/wine/qemu/chunk/quantize/imatrix/nohup probe loops —
  dockerd idle is the known sibling runtime, NOT contention by itself).
  Overlap is RECORDED per-arm (sibling_stamps.log), NOT auto-voiding — the
  band bar decides.
- Violator re-run budget: ONE pre-registered replacement per violator arm
  (-b2 suffix; replaces its base in the final set; original KEPT + labeled);
  max 2 re-runs per campaign; standing violation => rc=3 DEFER, never
  laundered.
- Streak watcher: NOT armed for this lane (my own watcher would count as
  sibling work in the overlap-free acquisition gate; the acquisition loop
  lives inside the window script itself).
- Regime attribution: sustained above-band load is three-way-classified
  (chunker-native vs host-neighbor vs clean) BEFORE declaring a regime —
  read the live process argv (bracketed pgrep) + guest free/swap (a
  CPU-heavy job can push the guest into swap and depress probes
  independently of host state). A degraded probe caused by MY OWN build job
  is expected — patience + evidence-logging (the build finishes before the
  window opens, so this should not fire; recorded if it does).

## 6. Serving coordination (stop -> measure -> restore; END UP)

Serving is UP at dispatch (PID 62926 at dispatch time, port :8080 — PORT
FACT: 8080, NOT 8128; verified live at window open). The window:

1. **Stop explicitly INSIDE the window**: read the pidfile PID
   (~/arc-infer-serving/server-longctx-max.pid), verify it live, SIGTERM +
   bounded wait (30s) + explicit-PID escalation; screen quit/wipe
   (serve-longctx); VRAM settle (sleep 5); renderD128-free check
   (sudo fuser, bounded 60s wait; still-held => rc=4 device-busy abort,
   server restored by the trap).
2. **Measure** (the matrix above).
3. **Restore** via ~/arc-infer-serving/redeploy-longctx-max-r2.sh — EXEC-BIT
   CHECK FIRST (ls -l; chmod 775 if stripped — the #125 rc=126 "Permission
   denied" class: the exec bit was stripped once mid-window); invoke as
   `bash <script>` so the exec bit cannot matter. The script is self-verifying
   (kill-old, abort-if-present, launch in screen, bounded wait-for-APPEARANCE,
   health poll with double-negative liveness rule, pidfile write, smoke).
4. **Verify end state**: /health 200 + pidfile == live PID + port :8080
   listening + geometry (n_ctx_slot / listening log lines). END STATE: UP +
   healthy + pidfile==live.
5. EXIT trap: any exit path with serving stopped => restore + verify (the
   gate-lane pattern); the trap log is committed.

Downtime budget (pre-registered expectation): the window's serving-down
interval = stop -> restore-complete. Expected ~10-20 min as-run (acquisition
~1 min typical + ~5 min arms + ~2 min restore incl the ~25-30s health wait +
smoke); budget cap 45 min (the bisect lane's budget class). The gate lane
incurred ~9 min; the xunpack lane ~63 min (its restore incident) — the
as-run actual is reported honestly either way.

## 7. Parsing rules (committed before the parser is written)

- llama-bench prints UTF-8 U+00B1 (±), NOT ASCII "+/-" — an ASCII-form regex
  silently matches nothing (the bisect parse-arms v1 bug class). Dump RAW
  lines first; match BOTH forms. The gate lane's proven extraction:
  `awk -F'|' '{gsub(/ /,"",$9); print $9}' | cut -d'±' -f1/-f2` on the
  pp/tg table rows.
- Number extraction uses a leading-numeric regex (sed 's/[^0-9.].*//') — the
  "± dev" tail breaks float()/shell arithmetic.
- Dry-run the gate logic against a real log line before launch.
- arm_index.csv sibling column may be UNQUOTED with comma-joined pids — parse
  by POSITION (front fields arm..rc stable; trailing fields via NEGATIVE
  indices).
- DUMP the output schema before writing any parser against a JSON whose
  schema hasn't been seen.

## 8. Verdict rules + what follows each band

| band | condition (primary reference) | recommendation |
|---|---|---|
| NEUTRAL/SUBSUMED | P in [1012.36, 1118.92] AND T >= 45.00 | T2 stays OUT of the critical path; item CLOSED; bisect §5 recommendation stands; adoption = user decision |
| POSITIVE-RESIDUAL | P > 1118.92 AND all control gates green | ADOPTION RECOMMENDATION (cherry-pick T2 series onto serving tree + switch window — user decides) |
| REGRESSION | T < 45.00 OR P < 1012.36 | NO-ADOPTION + flag (record class + magnitude) |

Plus the standing rules: rc=3 DEFERRED is a VALID stamped outcome (committed
with report-only numbers, never dropped); readings kept never laundered;
DEFERRED records state exactly what a re-run needs.

## 9. Recovery + child-death notes

Host-side detached jobs (the build) SURVIVE this lane's death: on any resume,
check host state FIRST (bracket-pattern ps for build/bench procs + marker
files build.rc/build.done + transcript tail + worktree HEAD + committed
artifacts) before relaunching — NEVER double-launch. ssh-after-setsid-detach
timeouts are a documented class (wrap launch ssh in timeout 25; verify in a
SEPARATE ssh call). If this lane's final message is lost, the branch + PR +
committed record ARE the source of truth. Commit sequence: pre-reg FIRST
(this file), skeleton commit early, work commits in MANY small commits,
lane-close LAST; push EVERY commit to origin (Gitea).

## 10. Disk ledger (pre-data)

df at dispatch: 29G free / 94% used (host live-verified 2026-12-21 19:58Z).
Build projection: the bisect T2 bench-only build cost is not separately
stamped, but the t1-sync FULL build left 24G free post-build from a 29G-class
start (its own record §2); a bench-only build is smaller (no server/example
objects beyond the shared libs). Guard: build aborts rc=3 below 6G free
(the bisect pattern). A pinch => record + report, NOT deletion (the 235-item
JUDGMENT cleanup list is PARKED user-gated). df is recorded before/after the
build and at every window (the df ledger in raw/).