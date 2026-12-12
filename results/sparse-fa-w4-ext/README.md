# sparse-fa-w4-ext — W4 EXTENSION lane: 64k-140k batch frontier + verdict-grade on-vs-off A/B

**Lane**: W4 extension (GPU lane) — the steering decision recorded in the
docs/PLAN.md decision log at e9362af (2026-12-12 07:5xZ entry, OPTION 1).
**Branch**: `sparse-fa/w4-ext` (base e9362af = master). **Sole host-GPU lane**
at dispatch (cap 3, 1 lane dispatched); host gpu-host (B50 16 GB, KVM
guest, xe driver).
**Measurement base**: host `~/llama.cpp_mainline/build-sycl` — the flipped
build (#90): server `ee3cc12620d96091`, bench `52d955d26c0418`, lib
`f38354fdd13ecff1` (verified at lane start 2026-12-12T08:1xZ). Tree
`b2f3b8b0d` branch `fep2-codebook-dot` + W4/T-flip/master-flip working stack
(shared state — NOT disturbed; tree used as-is per dispatch brief).

## Mission (from the dispatch brief)

ONE verdict-grade measurement campaign extending the W4 sparse-FA batch win
beyond 32k:

- (a) MAP THE FEASIBLE (ctx, np) FRONTIER FIRST — KV-memory math for ctx
  {32k anchor, 64k, 96k, 140k} x np {2,4,8} (np16 only if it fits) on 16 GB
  with the ~11 GiB model body resident. Commit the frontier map BEFORE
  measurement; infeasible cells recorded honestly (the product question is
  what the engine can actually serve).
- (b) VERDICT-GRADE on-vs-off A/B on feasible cells, focus 64k-140k (the
  kernel FIRES at 140k per the W1 ladder — results/kernel-sparsefa-impl/;
  KV-bound share grows with ctx -> the win may exceed the +13-18% @32k band
  of #82) + np8+/higher-concurrency stacking on the +8.6% batch-capacity
  finding.
- (c) PRODUCT METRICS: AGGREGATE batch throughput (total tok/s across slots)
  + per-slot rates + tokens_sha determinism across arms (W3 identity) +
  tok/J if power-rail watchers run (1 Hz sysfs energy counters).

## Knob state (as of dispatch)

BOTH defaults ON — master `GGML_SYCL_SPARSE_FA` (#90 flip, lib
f38354fdd13ecff1) + T-knob `GGML_SYCL_SPARSE_FA_T` (#84).

- **TREAT arm = ZERO-CONFIG**: both knobs UNSET; `GGML_SYCL_FEP2=0` pinned
  (F-EP2 default-off parity). Env exported INSIDE the detached launcher
  (the missing-export trap). Per-arm /proc/PID/environ capture proves the
  effective knob state.
- **CTRL arm = `GGML_SYCL_SPARSE_FA=0` explicit** (T left at its flipped
  default — inert when the master is off; #90 Z2 pattern).

## Record structure (grows in small commits)

| file | content | status |
|---|---|---|
| `README.md` | this index + verdicts + conversion band + stacking ledger | SKELETON |
| `FRONTIER-MATH.md` | KV-memory frontier math, committed BEFORE measurement | planned |
| `PREREG.md` | pre-registered decision rules (gates, thresholds, DEFER, hard-stops) | planned |
| `IMPL-LOG.md` | lane journal (stage-by-stage, small entries) | D0 |
| `raw/frontier/` | frontier sweep evidence (host OUT tree copy) | planned |
| `raw/campaign/` | A/B campaign evidence | planned |
| `raw/verdict/` | gate arithmetic recomputation inputs | planned |

Lane scripts: `scripts/w4ext_frontier.sh` (sweep) + `scripts/w4ext_campaign.sh`
(A/B campaign) + `scripts/w4ext_verdict.py` (position-based gate parser —
the #89/#90 CSV schema quirk). Host working dir: `~/arc-infer-w4-ext/`
(own tree — never a sibling's evidence tree).

## Verdicts (filled as stages land)

### Frontier map (COMPLETE — sweep 08:19:53-08:33Z, rc=0)

Measured map of record: `FRONTIER-MAP.md` (+ `raw/frontier/`, `raw/frontier-2/`).
Prediction committed pre-measurement: `FRONTIER-MATH.md` (14/15 class-correct;
the one UNCERTAIN cell F96_2 measured FEASIBLE).

- **Servable total-KV budget: > 196,608 and <= 262,144 tokens** (measured
  bracket; KV budget in [3.75, 5.00) GiB above the ~11 GiB body).
- **Servable**: 32k x 2, 32k x 4, 64k x 2, 96k x 2, 140k x 1, 8k x 8, 8k x 4.
- **NOT servable (honest closes)**: 140k x 2 (the mission's headline batch
  cell — closes as not-servable on 16 GB at np2; 140k remains single-stream-
  servable, F140_1 FEASIBLE), every np4+ at 64k+, ALL np8 at grid ctx,
  ALL np16 ("only if it fits": it does not fit).
- The np8+ stacking question relocated to the 8k class (where the +8.6%
  batch-capacity finding lives) — stamped addendum, sweep-2 FEASIBLE.

### Campaign (IN FLIGHT — cells complete as stamped below)

Window: QUIET acquisition 08:36:56Z (hunt probes 5.31/5.35); control anchor
tg128 **44.72** (quiet-band 44.02-44.97, #79 — gate (iii) PASS). Per-arm
class-POST stamps are the campaign truth; stamps in `raw/campaign/`.

| cell | geometry | arms (agg t/s) | drift | delta | verdict |
|---|---|---|---|---|---|
| C_cont | 32k x 2 | off 19.613/19.635, on 21.907/22.418 | 0.11% | +11.63% (+14.24% piggyback) | **VERDICT-GRADE-POSITIVE** (PIT-CHECK 2 PASS — reproduces #82 C3 +13.44% band; sha e1fa852d239a86bf 4/4 = #82 continuity) |
| C_ext1 | 64k x 2 | off 15.386/15.344, on 20.718 | 0.27% | **+34.84%** | **VERDICT-GRADE-POSITIVE** (census FIRED ns2=150/300 + SILENT; ALL arms QUIET 5.28-5.35; sha e1fa852d239a86bf 3/3) — the win EXCEEDS #82's +13-18% @32k band, confirming the KV-share-grows-with-ctx hypothesis |
| C_stack8 | 8k x 8 | off 35.683/35.581, on 35.902 | 0.29% | +0.76% | **NEUTRAL rate + MECHANISM-INERT-at-ns8** (census: 0 ns=8 lines — partial batches ns=2..6 fired 380 lines; no ns cap at source; firing-at-full-np8 OPEN pending the named follow-up probe; capacity plateaus np4->np8) |
| C_stack4 | 8k x 4 | pending | — | — | pending |
| C_int | 96k x 2 | pending | — | — | pending |

Gate arithmetic: recomputable from `raw/campaign/cell_index.csv` +
`control_index.csv` via `scripts/w4ext_verdict.py` (position-based parser;
dry-run-validated against #82's committed C3 numbers pre-launch).

- Gate arithmetic: TBD (recomputable from committed raw logs)

## Plain-English breakdown (two-audience rule — appended per stage)

### Frontier map — plain English

**The question.** The W4 sparse-FA win was measured at 32k context with 2-4
parallel streams. The extension question: how much further can the engine go
— can it serve 64k, 96k, or 140k contexts in parallel, and can it push from
4 to 8 parallel streams? Every one of those combinations needs memory for
the key-value cache: ~20-22 KiB per token per context, on a 16 GB card that
already holds an ~11 GiB model body.

**What the numbers say.** The engine CAN serve 2 parallel streams at 64k or
96k context, 4 streams at 32k, and a single stream at 140k. It CANNOT serve
2 streams at 140k (the mission's headline cell), 4+ streams at 64k+, 8
streams at any of the grid contexts, or 16 streams anywhere — the KV cache
no longer fits next to the model. The boundary sits between 196,608 and
262,144 total cached tokens (a measured bracket, not an extrapolation).

**Why it matters.** This is the product answer to "what can the engine
actually serve" — the frontier is now measured, and the campaign measures
the W4 win on exactly the cells that survive it. The 140k batch cell closes
honestly as "not servable at np2 on 16 GB" (the kernel does fire at 140k —
W1 proved that — but the device cannot hold two 140k caches); the 140k class
remains single-stream-servable. The np8 question moved to 8k context, where
the earlier +8.6% batch-capacity finding lives — that measurement is in
flight.

### C_cont (32k continuity) — plain English

**The question.** The extension campaign runs the sparse-FA knob in its
SHIPPING zero-config state (both knobs unset — the #90 default). Before
trusting it at new contexts, verify the plumbing reproduces the known 32k
answer (+13.44%, measured in #82 with the knob set explicitly).

**What the numbers say.** It does: +11.63% (first ON arm) / +14.24%
(piggyback) against #82's +13.44%/+14.7% — inside the noise band, with a
0.11% control drift and the identical token hash #82 recorded (the output
stream did not change; the speedup is not a different-token artifact). The
census confirms the fast path fires on every batched step at this geometry
(150 multi-stream firings — the #89 pattern) and the OFF arm is silent
(the #90 pattern).

**Why it matters.** This is the instrument-validation gate: everything
measured at 64k/96k/8k-x8 in this campaign rides on the same plumbing, and
it now provably reproduces the pre-flip measurement.
