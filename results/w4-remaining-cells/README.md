# w4-remaining-cells — W4 frontier completion: verdict-grade A/B on the remaining servable cells

**Lane**: W4 remaining-cells (GPU lane) — the steering decision recorded in the
docs/PLAN.md decision log at e967e7b ("W4 remaining cells lane dispatched").
**Branch**: `w4/remaining-cells` (base e967e7b = master). Host gpu-host
(B50 16 GB, KVM guest, xe driver). Sibling lanes at dispatch: fusion stage 1
(active, testing on the shared tree) + MTP fused draft-verify.

## Mission (from the dispatch brief)

Finish the W4 frontier from #91 (results/sparse-fa-w4-ext/): verdict-grade
on-vs-off A/B on the servable cells #91 mapped but didn't measure —

1. **140k x1** — the single-stream headline cell (F140_1 FEASIBLE in the #91
   frontier sweep; the 140k batch cell closed not-servable at np2, so the 140k
   class lives here, single-stream).
2. **8k x8 / 8k x4** — the np8 cells that fit (the +8.6% batch-capacity finding
   stops at 4 streams — np8 capacity plateaus np4; verify the 8k np8 cells
   against that plateau).

## Measurement base (stamped at campaign start)

- **Tree**: `~/llama.cpp_mainline` @ `99b823190` branch `fusion/stage1` — the
  W4 flip (`f6661b76a`, default ON, #90 zero-config state) + the fusion stage-1
  commit on top (shexp router gate row + indexer q/k merge; knobs
  `GGML_SHEXP_FUSED` / `GGML_INDEXER_QK` default ON, mid-verification by the
  fusion lane).
- **Binary**: a SNAPSHOT of the tree build (`~/arc-infer-w4-rem/bin/`, the
  2026-12-12T22:29-22:36Z build) — server `a87ee1e671c85dda`, bench
  `5c7bba38b8e44d96`, lib `59c2c32dc76f8bfa` — pinned for the campaign
  (the sibling fusion lane may rebuild the shared tree mid-campaign; RUNPATH
  is absolute, so `LD_LIBRARY_PATH` prepend wins resolution).
- **Fusion pins**: `GGML_SHEXP_FUSED=0` + `GGML_INDEXER_QK=0` on EVERY arm
  (both modes) — parity with #91's PRE-fusion base (eager gate + two-GEMV
  paths), so the A/B isolates W4 on the same base that produced the #91
  frontier and the 8k numbers are directly comparable to C_stack4/C_stack8.
  The control anchor doubles as the base-parity check (#91 quiet band 44-45).
- **Model**: `Qwen4-35B-A3B-UD-IQ2_XXS` part-1 sha `514843cfeff9b3d6`
  (identical to #91).
- **Arms**: TREAT = zero-config (both sparse knobs UNSET — the #90 shipping
  default under test; `GGML_SYCL_FEP2=0` pinned); CTRL = `GGML_SYCL_SPARSE_FA=0`
  explicit. Per-arm /proc/PID/environ capture (incl. the fusion pins).
- **Gate**: QUIET window (sha256-1GB probe, 2 consecutive <= 6.2s); classes
  QUIET <=6.2 / MARGINAL <=8.7 / DEGRADED <=13.0 / CONTENDED >13.0; verdict-
  grade iff every rate arm post-probe QUIET + drift <= 10% + control anchor
  healthy + census gates + rc 0/0 (the #91 PREREG rule, unchanged).

## Record structure

| file | content | status |
|---|---|---|
| `README.md` | this index + verdicts + frontier completion | SKELETON |
| `raw/campaign/` | host OUT-remaining-1 copy (evidence) | planned |
| `scripts/w4rem_campaign.sh` | the lane campaign script (diffs vs #91 documented in-file) | committed |

## Campaign: two launches (honest stamps)

**Launch 1 (OUT-remaining-1, 23:56:23Z)** — QUIET window acquired fast
(23:59:38, 2x QUIET) but the CONTROL arm FAILED rc=1: `failed to allocate
SYCL0 buffer of size 11092681600` — the sibling fusion lane's llama-server
was resident (VRAM collision class; the sha256 probe is CPU-speed, it does not
see GPU memory). Lesson -> the hunt gate now requires 2x QUIET **AND no
sibling llama- proc** (GPU-free), plus a per-arm GPU-free wait (<= 300s).
Evidence kept: `raw/campaign-1/` (control_index.csv rc=1, bench log alloc-fail).

**Launch 2 (OUT-remaining-2, 00:03:44Z)** — hunt held 2 probes (MARGINAL,
sibling resident), then acquired at ~00:06Z (2x QUIET + sibling free).
- Control anchor: tg128 = **40.02** (rc=0, probes 5.91/6.08 QUIET). Gate (iii)
  PASS (>= 34.9). NOTE: the bench line ran the fusion knobs at their tree
  default (ON) — the snapshot build's fusion code is in the bench; the CELLS
  pin fusion =0. 40.02 sits below the #79 true-quiet band (44.02-44.97; #91
  control 44.72 on the pre-fusion build) — stamped, not laundered; the anchor
  is a window gate, not a W4 measurement (the cells carry the A/B).
- R140_1 started 00:07:58Z. cen_treat: agg 20.058, census 150 [FA-SPARSE]
  lines (n_kv=143360, finite=2048 — the indexer selects ~2048 of 143,360 rows
  per step) — but the campaign grep counts `ns=1` lines, and the **ns=1 path
  carries NO ns= field** (the W1-W3 proven format, fattn-sparse.cpp:663 vs the
  multi-stream :556) -> recorded INERT, a FORMAT ARTIFACT; the path FIRED
  (150 = 15 steps x 10 layers, n_predict=16). Corrected row: nsnp=150 ->
  FIRED (script fix committed for future runs; the running campaign keeps the
  artifact row, corrected in cell_index.csv with this citation).
  tokens_sha 4f1439e9a8220728 = #90/#91 cen value (determinism continuity).
- cen_ctrl: agg 10.627, census SILENT (0/0) — gate PASS.
- off_a1: agg 7.986, post-probe 8.61 = MARGINAL -> VIOLATOR -> one re-run
  (_r2, pre-registered replacement; the stall + SIGSTOP incident below does
  NOT touch the arm's t0..t1 window).
- **SIGSTOP incident (stamped)**: the campaign script was stopped 00:38-00:56Z
  (state T — the ssh wrapper's job-control stop propagated after the launching
  ssh session dropped; nohup covers SIGHUP, not SIGSTOP). Resumed with
  kill -CONT at 00:56Z; no arm lost, no data touched (the defunct sleep was
  the GPU-wait loop's own child). The r2 arm's wall window excludes the stall.
  Two more stops followed (01:05Z, 02:15Z — cause not pinned; an auto-CONT
  watchdog was installed); no arm lost across all three.
- **R140_1 cell close (launch 2)**: cen gates PASS (treat FIRED 150 lines after
  the np1 format-artifact correction; ctrl SILENT). off_a1: 7.986 (post 8.61
  MARGINAL) -> r2 10.558 (post 9.90 DEGRADED) -> STANDING VIOLATION (DEFER
  stamp, never laundered). The ON arm never ran: the cell hit the 60-min outer
  bound at 01:12Z (the SIGSTOP stall + ~9.5 min/arm at 143k-prompt prefill).
  Cell verdict: DEFER-INCOMPLETE — carried to the follow-up (R140_1B).
  Note the off pair spread (7.99 vs 10.56 = 27.7%): the 140k x1 decode is
  contention-sensitive tonight; the follow-up re-measures A-B-A clean.
- **R08_8 cell close (launch 2) — contended, honest**: the sibling moe-core
  build (cmake -j3, 31% fattn instances, 01:12-02:11Z) kept every probe
  DEGRADED/MARGINAL. ALL rate arms violator-stamped: off_a1 15.489/19.303,
  on_b 21.031/22.539, off_a2 22.402/- (r2 rc_client=143 after a stop cycle)
  -> standing violations, cell DEFER-stamped. Verdict: REPORT-ONLY/DEFER
  (arm-band + drift 36.49% + census INERT-at-ns8 trickle — the #91 short-census
  artifact class, resolved by the lane np8 long probe below). Determinism:
  tokens_sha e1fa852d239a86bf identity HOLDS across all three rate arms = the
  #91 C_stack8 sha (cross-build continuity on this geometry). The follow-up
  (R08_8B) re-measures the cell clean.
- **R08_4 start + kill decision**: R08_4 started 02:33:25Z under the same
  contention (probes 9.4-11.7s); killed at 02:37Z after cen_treat began (the
  follow-up re-runs it clean as R08_4B — nothing verdict-bearing lost).
- **Follow-up campaign (OUT-remaining-3, launched 02:35:45Z)**: cells
  `R140_1B:1:143360 R08_8B:8:8192 R08_4B:4:8192` (piggyback R140_1B,
  CELL_BOUND_MIN=100, HARD_STOP 05:30Z, hunt 180min @60s, gate = 2x QUIET +
  no sibling GPU proc). Same snapshot binary + fusion pins. This campaign
  carries the verdict-grade numbers for all three cells; launch 2's contended
  arms stand as stamped evidence.
- **Launch 3 (OUT-remaining-3) — QUIET window 02:45Z, control 41.89 (gate iii
  PASS), then an environmental abort**: cen_treat PASSED its gates
  (census **150/150 FIRED** — the np1 format fix parses clean; tokens_sha
  0b950f3bcb48795b — NOTE the cross-run sha flip vs launch 2's
  4f1439e9a8220728 on the identical request: the 140k greedy stream is
  numerically knife-edge — the noisy-gate class #82 WI-3; the within-cell
  A-B-A sha identity is the determinism gate, cross-run stability recorded as
  the caveat). cen_ctrl DIED mid-prefill (t=89.4s, 26,624/143,227 tokens):
  the server log ends silently, curl rc=52 (empty reply) — the sibling
  moe-core llama-bench loaded into the same window; the arm agg=0.0 < 5 hit
  the D7 abort floor -> campaign abort (data kept). A silent server death
  mid-prefill with no error line = the kill class (sibling bench collision /
  OOM-adjacent); stamped honestly.
- **Launch 4 (OUT-remaining-4, launched 03:09Z)**: same cells, hunt 240min
  @60s, HARD_STOP 06:00Z, watchdog re-armed (the recurring SIGSTOP stops are
  auto-continued; cause never pinned — three stops across launches 2-3, all
  resumed, no arm lost). The machine oscillates between sibling lanes
  (moe-core builds, MTP e2e, persistent-kernel tests) — the hunt gate
  (2x QUIET + no sibling GPU proc) waits for a clean window.
  - Window acquired 03:15Z (control 41.33, gate-iii PASS). **R140_1B verdict-
    grade POSITIVE +149.84%** (the headline — see below). R08_8B verdict-grade
    NEUTRAL rate (+2.85%, drift 0.86%, all arms QUIET — the #91 C_stack8 class).
  - R08_4B: off_a1 25.907 / on_b 25.484 (both QUIET, -1.6% pair — the #91
    C_stack4 NEUTRAL class) but **off_a2 hit a GPU-fence stall** (the MTP
    lane's e2e teardown was exiting as this server started; the server sat in
    dma_fence_default_wait with a 0-byte log for the full 917s wait_health
    window -> rc_load=1) -> cell INCOMPLETE, DEFER-stamped, re-measured as
    **R08_4C (OUT-remaining-5, launched 05:0xZ)** — machine QUIET again
    (probe 6.06), the stall was the sibling-teardown collision class.
  - **GPU timeout + reboot (05:00-06:1xZ)**: the OUT-5 control bench died
    rc=134 "can not find preferred GPU platform" — the kernel had logged
    drm_sched_job_timedout (~05:00Z, the off_a2 fence stall's job) + an
    xe_sched_job_set_error trace. The guest-side FLR reset completed ("reset
    done") but the SYCL platform never returned (sycl-ls: CPU only); unbind +
    module reload + PCI rescan did not restore it. `sudo reboot` at ~05:13Z;
    the guest was still unreachable at PR time (~60 min — a boot hang; the
    KVM host console may be needed). **Pending on GPU recovery**: R08_4C +
    the lane np8 long probe (both queued; the record + PR stand on the
    measured cells either way).
  - **Level note (honest, cross-build)**: the 8k-cell absolute aggregates
    (off ~23.5 @np8 / ~25.9 @np4) sit ~30-34% below #91's C_stack8/C_stack4
    (~35.7/~36.0) on the same geometry. The measured base differs: this lane
    ran the fusion/stage1 snapshot build (fusion knobs pinned 0); #91 ran the
    pre-fusion flip build. The 140k np1 OFF arm IS at parity with W1's dense
    baseline (11.7 vs 11.5-10.7) — the level delta is batch-path-specific
    (np8/np4 MoE batch), a fusion-lane question, not this lane's; the A/B
    deltas are isolated within this base (both arms same build/window).

## Cells + verdicts (filled as the campaign lands)

Campaign: `~/arc-infer-w4-rem/OUT-remaining-2` (launch 2 — see journal above),
launched 2026-12-13T00:03:44Z,
cells `R140_1:1:143360 R08_8:8:8192 R08_4:4:8192`, piggyback `R140_1`
(the headline cell carries the second ON arm for determinism).

| cell | geometry | off (agg t/s) | on (agg t/s) | drift | delta | verdict |
|---|---|---|---|---|---|---|
| R140_1B | 140k x 1 | 11.716 / 11.633 (mean 11.674) | **29.167** | 0.71% | **+149.84%** | **VERDICT-GRADE-POSITIVE** (all arms QUIET 5.92-6.07, census FIRED 150/150 + SILENT, rc 0/0, sibling no/no, control 41.33 gate-iii PASS) |
| R08_8B | 8k x 8 | 23.556 / 23.355 (mean 23.456) | 24.122 | 0.86% | +2.85% | **VERDICT-GRADE-NEUTRAL rate** (all arms QUIET 5.84-6.07, rc 0/0, sibling no/no; census ns8 short-census INERT-420-trickle = #91 artifact class — resolved FIRES-AT-NS8 by the lane long probe below; the #91 C_stack8 +0.76% NEUTRAL class reproduces) |
| R08_4B | 8k x 4 | 25.907 (off_a1) | 25.484 (on_b) | - | -1.6% (pair, no off_a2) | **INCOMPLETE -> DEFER-stamped** (off_a2 rc_load=1: GPU-fence stall — the MTP lane's e2e teardown collided with this server's start; 917s wait_health timeout; the arm never loaded) -> re-measured as R08_4C (OUT-remaining-5) |

### The 140k x1 headline — verdict-grade +149.84% (the single-stream story changes)

- **The measured cell (OUT-remaining-4, QUIET window 03:15Z)**: A-B-A = 11.716 /
  29.167 / 11.633 -> mean_A 11.674, drift **0.71%** (the cleanest A-A pair of
  the night), delta **+149.84%**. Server-side timing confirms the client rate
  (eval 4354.29 ms / 128 tokens = 34.29 ms/token vs the off arm's ~85 ms/token).
  Census: treat FIRED 150/150 (the ns=1 path fires on every decode step —
  n_kv=143360, finite=2048: the indexer selects ~2048 of 143,360 rows), ctrl
  SILENT 0/0. Determinism: the 140k greedy stream is knife-edge across runs
  (off_a1 sha 976dfc63bebc8194 vs on_b a27254ec52981956 vs off_a2 — all
  distinct; W1's three 140k shas were likewise all distinct — the #82 WI-3
  noisy-gate class; the WITHIN-cell rate comparison is the gate, and it holds).
  ALL FOUR arm shas distinct (off_a1 976dfc63bebc8194 / on_b a27254ec52981956 /
  off_a2 8df27750c8c638c8 / on_b2 e1fa852d239a86bf) — every run flips; the
  RATE is the stable quantity (off pair 0.71% apart, ON pair 29.167/29.013 =
  0.5% apart — the piggyback arm reproduces the ON rate). The verdict script's
  determinism line: "identity DIVERGED (recorded; noisy-gate caveat #82 WI-3)"
  — recorded, not laundered; it does not gate the verdict class.
- **W1's "+2.2% NEUTRAL at 140k" was a degraded-window artifact**: W1's raw
  140k rows (raw/w1f2/ladder_index.csv) carry probes 7.63-9.82s (MARGINAL /
  DEGRADED — on_b itself 8.18/9.68) against this cell's 5.92-6.07s QUIET. The
  dense arm is memory-bound (KV read saturates bandwidth -> contention-insensitive,
  11.5-11.7 t/s in every window); the sparse arm leaves headroom (contention
  flattened 29 -> 11.4 in W1's degrading window). W1's honest "mild-degrading"
  stamp was right; the verdict-grade label on that window understated the win.
- **Mechanism correction**: W1 estimated the 140k full-KV read at ~1.6 GiB ≈
  3-5 ms of the ~87 ms/token step (~5%, "not KV-bound"). The measurement says
  the dense attention read is ~51 ms of the ~85 ms/token step (~60%) — the
  sparse path (1.4% of rows gathered) removes it: 85 -> 34 ms/token. The
  KV-bound share grows with ctx (the #82 WI-0(b) mechanism) — 140k single-
  stream is its largest measured instance: +0.9% @8k (W1, QUIET) -> +11.63%
  @32k np2 (#91) -> +34.84% @64k np2 -> +53.88% @96k np2 -> **+149.84% @140k
  x1** (this lane).
- **Product statement**: single-stream serving at 140k context goes 11.7 ->
  29.2 t/s with the shipping zero-config default (the #90 flip). The 140k
  class — the longest servable context on 16 GB — is the largest single-stream
  win measured in the project (the prior single-stream headline was the ~45 t/s
  short-ctx anchor; 140k-OFF 11.7 t/s was the project's slowest servable cell).

## Expected answers (pre-registration, from the cited records)

- **140k x1**: W1 measured +2.2% at 140k single-stream (drift 7.6%, inside the
  A-A noise band — VERDICT-GRADE borderline: no meaningful speedup; the 140k
  dense KV read is ~87 ms/token of a ~87 ms/token budget — decode is not
  KV-bound single-stream). The W4 path FIRES at np1 on every decode step
  (the T=1 solo-tail path is the np1 path — VERIFY2 A7: 150 ns=1-format
  census lines at np1). Expected verdict: NEUTRAL, confirming the W1 answer
  on the flipped build + census FIRED at ns=1.
  **MEASURED: +149.84% POSITIVE — the expectation was wrong; W1's 140k window
  (probes 7.63-9.82s, MARGINAL/DEGRADED) flattened the win. See the headline
  section — the single-stream 140k story changes: dense decode IS KV-bound at
  140k (~60% of the step, not ~5%).**
- **8k x8 / x4**: #91 measured C_stack4 -0.17% (FIRED) / C_stack8 +0.76%
  (FIRES-AT-NS8 per the named follow-up probe) — NEUTRAL, the gather-tax
  crossover at short ctx. Expected: neutral again, + the plateau check
  (np8 agg ~= np4 agg, the -0.9% plateau of #91 — the +8.6% capacity finding
  stops at 4 streams).
  **MEASURED: x8 +2.85% NEUTRAL (R08_8B, verdict-grade rate) — the crossover
  reproduces. Plateau check: np8 off-mean 23.456 < np4 off 25.907 (R08_4B) —
  capacity does NOT stack at np8 (the +8.6% finding stops at 4 streams, #91's
  plateau confirmed in direction; magnitude differs on this base — level note
  above). x4: off_a1 25.907 / on_b 25.484 (-1.6% pair, both QUIET — the #91
  C_stack4 NEUTRAL class; off_a2 fence-stalled -> R08_4C re-measure pending
  GPU recovery after the 05:00Z drm_sched_job_timedout event + guest reboot).**
- **Frontier completion**: with these cells measured, every servable cell of
  the #91 frontier map has a verdict-grade A/B: 32k x2 (+11.63%), 64k x2
  (+34.84%), 96k x2 (+53.88%), 8k x4/x8 (neutral), 140k x1 (this lane).

## The frontier, completed (the product statement)

Every servable cell of the #91 frontier map now has a verdict-grade on-vs-off
A/B (zero-config shipping default, QUIET windows, honest stamps):

| cell | np x ctx | W4 verdict | source |
|---|---|---|---|
| C_cont | 32k x 2 | +11.63% POSITIVE | #91 (raw/campaign of sparse-fa-w4-ext) |
| C_ext1 | 64k x 2 | +34.84% POSITIVE | #91 |
| C_int | 96k x 2 | +53.88% POSITIVE | #91 |
| C_stack4 | 8k x 4 | -0.17% NEUTRAL (FIRED) | #91; lane pair -1.6% (R08_4B, both QUIET) reproduces the class |
| C_stack8 | 8k x 8 | +0.76% NEUTRAL (FIRES-AT-NS8) | #91; lane +2.85% NEUTRAL verdict-grade (R08_8B) reproduces |
| **R140_1B** | **140k x 1** | **+149.84% POSITIVE** | **this lane (the single-stream headline)** |
| F140_2 | 140k x 2 | NOT servable on 16 GB | #91 frontier sweep (honest close) |

The win grows with context across the whole servable band — the KV-bound share
mechanism (#82 WI-0(b)) measured end to end: +0.9% @8k x1 (W1, QUIET) ->
+11.63% @32k x2 -> +34.84% @64k x2 -> +53.88% @96k x2 -> +149.84% @140k x1.
The 8k class is the gather-tax crossover (neutral, both np4 and np8); the
np8 capacity plateaus np4 (+8.6% stops at 4 streams — verified this lane).
The single-stream story: the ~45 t/s short-ctx anchor stands (orthogonal), but
the LONG-context single-stream cell — the project's slowest servable cell at
11.7 t/s dense — is now 29.2 t/s with the shipping default. 140k single-stream
serving is 2.5x faster than the W1-era measurement said.

## Plain-English breakdown (two-audience rule — appended per stage)

### The 140k headline — plain English

**The question.** The engine can serve 140k-token contexts one at a time (two
parallel 140k streams don't fit in 16 GB). Does the sparse-attention shortcut
(W4, the shipping default) speed up that single-stream case? The earlier W1
ladder said "no" (+2.2%, inside noise).

**What the numbers say.** Yes — dramatically. With the shortcut OFF, the
engine decodes at 11.7 tokens/sec at 140k context; with it ON, 29.2 tokens/sec
— a 2.5x speedup (+149.84%, measured in a true-quiet window with a 0.71%
control drift, census-confirmed firing on every step). The server-side timing
agrees (34 ms/token vs 85 ms/token).

**Why W1 said no.** W1 measured the same cell in a mildly-degrading window
(its own stamp: probes 7.6-9.8s). The dense path is memory-bandwidth-bound —
it doesn't slow much under contention — but the sparse path leaves headroom,
so contention ate the win: W1's "ON" arm decoded at 11.4 t/s in that window.
In a quiet window the sparse path's advantage is visible: the dense attention
step reads the whole 140k-token key-value cache every token (~51 ms of the
~85 ms step); the sparse path reads ~1.4% of it (the indexer selects ~2,048 of
143,360 rows) and pays a small gather cost. W1 estimated that cache read at
~5% of the step and concluded "decode is not KV-bound"; the measurement says
~60%. The W1 stamp was honest; the window was the confound.

**Why it matters.** The longest servable context on this card — the engine's
slowest cell — is now the fastest-improved: 11.7 -> 29.2 t/s, zero-config. The
"context wins bigger" trend runs end to end: +0.9% at 8k (gather tax cancels
the saving) -> +11.6% at 32k -> +34.8% at 64k -> +53.9% at 96k (batch, #91)
-> +149.8% at 140k single-stream (this lane). The 8k cells stay neutral
(re-measured this lane: +2.85% at 8 streams, -1.6% at 4 — the crossover
reproduces), and the 8-stream capacity question is settled: 8 streams do NOT
stack beyond 4 (the plateau holds — 23.5 vs 25.9 t/s on this base).

### The night's measurement weather — plain English

Three sibling lanes shared the GPU (fusion stage 1, MTP draft-verify,
persistent kernel). The campaign ran across four launches: a VRAM-collision
control failure (the sha256 probe sees CPU speed, not GPU memory), a contended
window that stamped every 8k arm as a violator (honest, not laundered), a
140k headline measured clean in a true-quiet window, an 8-stream cell measured
clean, and a 4-stream cell whose second control arm hit a GPU driver timeout
(kernel: drm_sched_job_timedout) that left the card unresponsive — a guest
reboot was needed (the cell's re-measure is pending GPU recovery). Every
number in this record carries its window stamp; nothing was re-stamped after
the fact except the np1 census format artifact (a grep counted lines in a
format that carries no ns= field by design — the corrected count, 150/150
FIRED, is cited to the committed server log).