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
| `README.md` | this index + verdicts + frontier completion | complete |
| `raw/campaign-1/` … `raw/campaign-4/` | host OUT-remaining-1..4 copies (launches 1-4 evidence) | committed |
| `raw/campaign-5/` | OUT-remaining-5 — R08_4C first attempt (control rc=134, the drm_sched_job_timedout event) | committed |
| `raw/campaign-6/` | OUT-remaining-6 — R08_4C clean re-measure (REPORT-ONLY control-cap, era artifact) | committed |
| `raw/campaign-7/` | OUT-remaining-7 — R08_4D verdict-grade re-measure (shipping base) | committed |
| `raw/np8probe-1/` | OUT-np8probe-1 — np8 long probe, snapshot base (FIRES-AT-NS8) | committed |
| `raw/np8probe-2/` | OUT-np8probe-2 — np8 long probe, shipping base (confirmation) | committed |
| `scripts/w4rem_campaign.sh` | the lane campaign script (diffs vs #91 documented in-file; QUIET_RUNS knob added for the follow-ups, commit f520ebc) | committed |
| `scripts/w4rem_np8probe.sh` | the np8 long probe script (probe-gated hunt loop added for the follow-ups, commit f520ebc) | committed |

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

## Follow-ups (2026-12-13, GPU recovery) — R08_4C/4D + the np8 long probe

Both follow-ups queued on the 05:00Z GPU timeout + guest reboot ran on
recovery. The machine came back healthy (post power-cycle; the guest CPU
moved to `-cpu host` — N100 passthrough, AVX2/FMA/BMI2 exposed) and the tree
was rebuilt (`653ee8573` + `GGML_SYCL_F16=ON`; fresh quiet-window baseline
tg128 **45.16** / pp512 **741.44** — the shipping-base reference). Both
follow-ups carry the verdict-grade quiet rule (**QUIET_RUNS=12** — 12
consecutive sha256-1GB probes <= 6.2s, no sibling GPU proc; the knob landed
in `scripts/w4rem_campaign.sh` + `w4rem_np8probe.sh`, commit f520ebc — the
default-2 behavior of #91/#100 is preserved).

### np8 long probe — FIRES-AT-NS8 (the #91 short-census artifact, resolved)

**OUT-np8probe-1** (snapshot base, 06:49-06:52Z): 12x QUIET hunt (probes
3.56-4.43s, zero violators) -> n_predict=64 np8@8k, DEBUG=1 census,
zero-config TREAT (fusion pins =0, snapshot bin lib 59c2c32dc76f8bfa).
Result: **FIRES-AT-NS8 — ns8=430 >= 50** (fa_total=900; hist ns=2:40 /
ns=3-6:80 each / ns=7:70 / ns=8:430). The batch ramps 2->8 slots and ns=8
dominates the decode window (48% of census lines): the n_predict=16 short
census simply ended before slots 7-8 overlapped — the **slot-trickle
artifact (#91 class), NOT an inert path**. The R08_8B census note
("INERT-420-trickle") is resolved: the W4 path FIRES at np8. The #91
C_stack8 "+0.76% NEUTRAL (FIRES-AT-NS8)" label stands.
**OUT-np8probe-2** (shipping base, F16+AVX2 build lib 8196c955062dcb): see
the confirmation row below.

### R08_4C — clean re-measure: cell COMPLETE, NEUTRAL confirmed (-0.61%)

**OUT-remaining-6** (snapshot base, 06:53-07:07Z): 12x QUIET hunt (probes
3.57-6.17s) -> window 06:53:11Z. The fence-stalled off_a2 arm **ran clean**
this time (143s wall, rc 0/0) — the MTP-teardown collision class did not
recur; the cell's DEFER is lifted.
- Census gates PASS: treat FIRED (100 ns=4 lines >= 50), ctrl SILENT (0/0).
- Rate arms A-B-A: off_a1 **17.078** / on_b **16.987** / off_a2 **17.105**
  -> mean_A 17.091, drift **0.16%**, delta **-0.61%**. ALL rate arms QUIET
  (probes 4.44-6.18s), rc 0/0, sibling no/no. Per-slot spread is wide
  (1.80-7.62 — the 4-slot scheduler distributes unevenly) but the aggregate
  is the gate and it is the cleanest A-A pair of the follow-ups.
- Determinism: tokens_sha **e1fa852d239a86bf** identity HOLDS across all
  three rate arms — and matches the #91 C_stack8 / R08_8B sha (cross-build
  continuity on this geometry; the rate arms are the stable quantity).
- **Label: REPORT-ONLY (control cap) — NEUTRAL class confirmed.** The
  control anchor read 26.40 (< 34.9 floor) -> the verdict script capped
  REPORT-ONLY. The cap is an **era/build artifact, not a window defect**:
  the window itself was 12x QUIET and every rate arm QUIET; the control ran
  the snapshot F32 build 16 min after the guest came back, before the
  AVX2/F16 rebuild that lifted the machine to tg128 45.16. The whole
  post-boot F32 era sat below the old-era 34.9 floor (the 06:36Z post-boot
  baseline read 36.16 +/- 5.80 on the F32 tree build; the snapshot control
  26.40 +/- 1.92) — the 34.9 floor is old-era calibration and was NOT
  re-stamped (never laundered). The cell's verdict reproduces the NEUTRAL
  class: R08_4B -1.6% pair, #91 C_stack4 -0.17%, this cell -0.61%.
- **Level note (era)**: the R08_4C aggregates (~17.1 @np4) sit ~34% below
  R08_4B's 25.9 on the same snapshot build — the post-boot F32 era
  (control 26.40 vs the old-era 40-44 on the same build family); the A/B
  delta is isolated within the run (both arms same build/window), and the
  shipping-base re-measure (R08_4D below) carries the product-level number.

### R08_4D — verdict-grade re-measure on the shipping base

**OUT-remaining-7** (launched 17:13Z; tree build `653ee8573` +
`GGML_SYCL_F16=ON` + AVX2 host passthrough — the fresh-baseline build, lib
8196c955062dcb; control ~45 expected): cell R08_4D:4:8192, QUIET_RUNS=12.
Window acquired 17:29:27Z — 15 consecutive QUIET probes (3.20-4.02s; the
hunt held 4 probes while the np8 probe-2 sibling held the GPU — honest
serialization, the gate decided). Control **44.80** (rc=0, probes 3.20/3.16)
— gate-iii PASS (healthy new-era; no cap).
- Census gates PASS: treat FIRED (100 ns=4 lines >= 50), ctrl SILENT (0/0).
- Rate arms A-B-A: off_a1 **35.983** / on_b **36.162** / off_a2 **35.117**
  -> mean_A 35.550, drift **2.44%**, delta **+1.72%**. ALL rate arms QUIET
  (probes 3.21-3.26s), rc 0/0, sibling no/no.
- Determinism: tokens_sha **e1fa852d239a86bf** identity HOLDS — and matches
  the snapshot-base sha of #91 C_stack8 / R08_8B / R08_4C: the greedy stream
  is argmax-stable across the F32->F16 precision change on this geometry
  (the tokens themselves are stable, not just the rates).
- **Verdict: VERDICT-GRADE-NEUTRAL (+1.72%, inside the +/-5.0% band).** The
  8k x4 NEUTRAL class is confirmed at verdict grade on the shipping base.
- **Sign scatter IS the finding**: three clean x4 measurements — R08_4B -1.6%
  (pair), R08_4C -0.61% (drift 0.16%), R08_4D +1.72% (drift 2.44%) — the
  sign flips inside the noise band; the CLASS (NEUTRAL, the gather-tax
  crossover at short ctx) is the robust quantity, reproducing #91 C_stack4
  -0.17%. No clean run disagrees with NEUTRAL.
- **Level note (shipping base)**: the aggregates (~35.6-36.2 @np4) are at
  parity with #91's C_stack4 (~36.0) — the F16+AVX2 shipping build restores
  the np4 batch level (the snapshot-base 25.9 and the post-boot F32-era 17.1
  both sat below; the #100 level note resolves at the build level). tok/J
  ~0.19 (report-only) = ~2x the R08_4C snapshot-era reading (0.098).

### np8 probe-2 — shipping-base mechanism confirmation

**OUT-np8probe-2** (shipping base, 17:24-17:28Z): 12x QUIET hunt (probes
3.20-3.27s, zero violators; probe pre/post 3.30/3.22 QUIET) -> same protocol
(n_predict=64, np8@8k, DEBUG=1, zero-config TREAT, lib 8196c955062dcb).
Result: **FIRES-AT-NS8 — ns8=430 >= 50, fa_total=900, histogram IDENTICAL to
probe-1** (ns=2:40 / 3-6:80 each / 7:70 / 8:430). The census structure is
build-invariant (slot-schedule-driven, not precision-driven): the mechanism
holds on the shipping base too. Both probes verdict-grade QUIET; the #91
artifact resolution stands on both bases.

## Cells + verdicts (filled as the campaign lands)

Campaign: `~/arc-infer-w4-rem/OUT-remaining-2` (launch 2 — see journal above),
launched 2026-12-13T00:03:44Z,
cells `R140_1:1:143360 R08_8:8:8192 R08_4:4:8192`, piggyback `R140_1`
(the headline cell carries the second ON arm for determinism).
Follow-up campaigns (GPU recovery): OUT-remaining-6 (R08_4C, snapshot base)
+ OUT-remaining-7 (R08_4D, shipping base) + OUT-np8probe-1/2 (the np8 long
probe) — see the Follow-ups section.

| cell | geometry | off (agg t/s) | on (agg t/s) | drift | delta | verdict |
|---|---|---|---|---|---|---|
| R140_1B | 140k x 1 | 11.716 / 11.633 (mean 11.674) | **29.167** | 0.71% | **+149.84%** | **VERDICT-GRADE-POSITIVE** (all arms QUIET 5.92-6.07, census FIRED 150/150 + SILENT, rc 0/0, sibling no/no, control 41.33 gate-iii PASS) |
| R08_8B | 8k x 8 | 23.556 / 23.355 (mean 23.456) | 24.122 | 0.86% | +2.85% | **VERDICT-GRADE-NEUTRAL rate** (all arms QUIET 5.84-6.07, rc 0/0, sibling no/no; census ns8 short-census INERT-420-trickle = #91 artifact class — **resolved FIRES-AT-NS8 by the np8 long probe (raw/np8probe-1: ns8=430, 12x QUIET)**; the #91 C_stack8 +0.76% NEUTRAL class reproduces) |
| R08_4B | 8k x 4 | 25.907 (off_a1) | 25.484 (on_b) | - | -1.6% (pair, no off_a2) | **INCOMPLETE -> DEFER-stamped** (off_a2 rc_load=1: GPU-fence stall — the MTP lane's e2e teardown collided with this server's start; 917s wait_health timeout; the arm never loaded) -> re-measured as R08_4C/R08_4D (follow-ups) |
| R08_4C | 8k x 4 | 17.078 / 17.105 (mean 17.091) | 16.987 | 0.16% | -0.61% | **REPORT-ONLY (control cap 26.40 < 34.9 — era/build artifact) — NEUTRAL class confirmed** (12x QUIET window, all rate arms QUIET 4.44-6.18, census FIRED 100 + SILENT, rc 0/0, sha identity e1fa852d239a86bf; the fence-stalled off_a2 arm ran clean; DEFER lifted) |
| R08_4D | 8k x 4 | 35.983 / 35.117 (mean 35.550) | 36.162 | 2.44% | +1.72% | **VERDICT-GRADE-NEUTRAL** (all arms QUIET 3.21-3.26, control 44.80 gate-iii PASS, census FIRED+SILENT, rc 0/0, sha identity e1fa852d239a86bf; level at parity with #91 C_stack4 ~36.0; sign scatter vs R08_4B/4C = the noise floor, the class is robust) |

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
  C_stack4 NEUTRAL class; off_a2 fence-stalled -> re-measured in the follow-ups:
  R08_4C clean A-B-A 17.078/16.987/17.105, drift 0.16%, delta -0.61% — NEUTRAL
  class confirmed, REPORT-ONLY label on the era-artifact control cap; R08_4D
  shipping-base verdict-grade re-measure: **+1.72% NEUTRAL (drift 2.44%, all
  gates PASS)** — the sign scatter -1.6 / -0.61 / +1.72 across the three
  clean runs IS the noise floor; the NEUTRAL class is the robust quantity.**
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
| C_stack4 | 8k x 4 | -0.17% NEUTRAL (FIRED) | #91; lane pair -1.6% (R08_4B, both QUIET) + follow-up clean -0.61% (R08_4C, drift 0.16%, REPORT-ONLY control-cap) + shipping-base **+1.72% NEUTRAL verdict-grade (R08_4D)** all reproduce the class |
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

### The follow-ups — plain English

**The question.** Two re-measurements were queued while the GPU recovered
from its driver timeout: a clean 4-stream 8k re-measure (the first attempt's
second control arm hit a GPU fence stall and never loaded), and a longer
8-stream census probe (a short census had made the sparse path look inert at
8 streams — was that real, or an artifact?).

**What the numbers say.** Both confirmed the verdicts; nothing changed.
The 4-stream cell is neutral — at 8k context the sparse shortcut's gather
cost cancels its saving, exactly where the win/loss crossover sits. Three
clean measurements: -1.6%, -0.61%, and +1.72% (the shipping-base verdict-grade
run) — the sign flips inside the noise band, and "neutral" is the robust
answer; no clean run disagrees with it. The 8-stream census probe settles the
inert question: with a longer decode window the batch visibly ramps up to all
8 slots and the sparse path fires on the full 8-slot batch (430 census lines
at ns=8 — identical on both builds, so it's a scheduling fact, not a build
accident). The earlier "inert" reading was a too-short census that ended
before slots 7-8 overlapped.

**Why it matters.** The follow-ups complete the record: the 4-stream cell's
DEFER is lifted (its clean A-B-A exists now), the 8-stream mechanism question
is closed on both builds, and the frontier's neutral 8k class is confirmed at
verdict grade on the current shipping build — where the absolute levels also
return to the #91-era class (~36 t/s aggregate at 4 streams), confirming the
lower numbers of the night were build/era artifacts, not the engine's.