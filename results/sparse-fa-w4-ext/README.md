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

### Campaign — COMPLETE rc=0 (QUIET acquisition 08:36:56Z; all arms QUIET 5.26-5.71; zero violators/re-runs; sibling=no/no every arm; control 44.72 quiet-band)

Evidence: `raw/campaign/` (host OUT-campaign-1, 23M). Gate arithmetic:
`scripts/w4ext_verdict.py raw/campaign/` (position-based parser; dry-run-
validated against #82's committed C3 numbers PRE-LAUNCH — it reproduces
+13.44% exactly from their raw values; its C_cont/C_ext1/C_int outputs
match this record's hand arithmetic to the printed digit).

| cell | geometry | arms (agg t/s) | drift | delta | verdict |
|---|---|---|---|---|---|
| C_cont | 32k x 2 | off 19.613/19.635, on 21.907/22.418 | 0.11% | +11.63% (+14.24% piggyback) | **VERDICT-GRADE-POSITIVE** (PIT-CHECK 2 PASS — reproduces #82 C3 +13.44% band; sha e1fa852d239a86bf 4/4 = #82 continuity) |
| C_ext1 | 64k x 2 | off 15.386/15.344, on 20.718 | 0.27% | **+34.84%** | **VERDICT-GRADE-POSITIVE** (census FIRED ns2=150/300 + SILENT; sha 3/3) — the win EXCEEDS #82's +13-18% @32k band |
| C_stack4 | 8k x 4 | off 36.007/35.904, on 35.896 | 0.29% | -0.17% | **VERDICT-GRADE-NEUTRAL** (ns=4 FIRES 100 lines; #82 C2 -0.74% continuity — the 8k gather-tax crossover reproduces) |
| C_stack8 | 8k x 8 | off 35.683/35.581, on 35.902 | 0.29% | +0.76% | **NEUTRAL rate + MECHANISM-INERT-at-ns8** (0 ns=8 census lines in the SHORT census; partial batches ns=2..6 fire 380 lines; no source cap; parser class REPORT-ONLY/DEFER(census) = the PREREG PIT-CHECK 3 cap. **RESOLVED by the named follow-up probe: FIRES-AT-NS8 (430 lines, raw/np8probe/) — the short-census INERT was a slot-trickle artifact; at 8k np8 the path fires and +0.76% is the gather-tax crossover, not a firing failure**) |
| C_int | 96k x 2 | off 13.225/13.171, on 20.309 | 0.41% | **+53.88%** | **VERDICT-GRADE-POSITIVE** (census FIRED+SILENT; sha 3/3) — the counter-hypothesis (indexer cost growth) did NOT cancel the win in the batch regime at 96k |

**The win grows with context, verdict-grade, zero-config**: +11.63% @32k ->
+34.84% @64k -> +53.88% @96k (np2). Determinism: tokens_sha identity holds
in EVERY cell (e1fa852d239a86bf on all rate arms — W3 identity + the #82
cross-build sha continuity for this geometry); cen sha 4f1439e9a8220728 =
#90's Z1/Z2 value on every cell's cen_treat.

### Gate arithmetic (recomputable from committed evidence)

Formula (pre-registered, PREREG §5): mean_A = (off_a1+off_a2)/2; drift =
|off_a1-off_a2|/mean_A x 100; delta = (on_b-mean_A)/mean_A x 100. Inputs =
`raw/campaign/cell_index.csv` fields (arm label = field 2, agg_tps = field
11, post_class = field 16, sha = field 19, census = fields 23-25).

| cell | off_a1 | on_b | off_a2 | mean_A | drift% | delta% | class (band +/-5%) |
|---|---|---|---|---|---|---|---|
| C_cont | 19.613 | 21.907 | 19.635 | 19.624 | 0.11 | +11.63 | POSITIVE |
| C_ext1 | 15.386 | 20.718 | 15.344 | 15.365 | 0.27 | +34.84 | POSITIVE |
| C_int | 13.225 | 20.309 | 13.171 | 13.198 | 0.41 | +53.88 | POSITIVE |
| C_stack4 | 36.007 | 35.896 | 35.904 | 35.956 | 0.29 | -0.17 | NEUTRAL |
| C_stack8 | 35.683 | 35.902 | 35.581 | 35.632 | 0.29 | +0.76 | NEUTRAL (+census cap) |

Recompute: `python3 scripts/w4ext_verdict.py results/sparse-fa-w4-ext/raw/campaign`
-> the SUMMARY block (C_cont/C_ext1/C_int POSITIVE, C_stack4 NEUTRAL,
C_stack8 REPORT-ONLY/DEFER(census); partial=False). Control anchor:
`raw/campaign/control_index.csv` (tg128 44.72, rc 0, probes 5.38/5.31 —
quiet-band 44.02-44.97 per #79 => gate (iii) PASS, no cap).

### Conversion band + stacking ledger (the honest statement)

- **The extension hypothesis CONFIRMS, strongly**: the KV-bound-share
  mechanism (#82 WI-0(b): FA_KV 4.00->6.50->12.19% growing with ns x C)
  predicted the win grows with ctx; measured +11.63 -> +34.84 -> +53.88%
  across 32k/64k/96k np2. The 96k number lands far above #82's +13-18%
  @32k band the mission flagged as the possible upside. The counter-
  hypothesis (W1: the indexer's full-cache scoring pass is not removed by
  sparse FA) did NOT cancel the batch-regime win through 96k — at 96k the
  KV saving still dominates (the batch regime multiplies the dense-FA
  traffic the gather removes; W1's single-stream neutrality stands
  unchanged and orthogonal).
- **Product statements (same-window, np2)**: 64k-ON (20.718) > 32k-OFF
  (19.624) by +5.6%; 96k-ON (20.309) > 32k-OFF by +3.5% — with W4 ON,
  serving 64k/96k delivers MORE aggregate throughput than serving 32k
  without it. Context-scaling penalty: OFF 32k->96k = -32.7%
  (19.624->13.198); ON = -8.4% (22.16 on-mean -> 20.309) — W4 cuts the
  ctx-scaling penalty ~3.9x.
- **8k class**: neutral (np4 -0.17% FIRED / np8 +0.76%) — the gather-tax
  crossover #82 predicted at short ctx, reproduced on the flipped build.
  Firing is NOT the discriminator (np4 FIRES and is neutral; np8 partial-
  fires and is neutral) — the KV-bound class is (32k+ wins, 8k neutral).
- **np8+ stacking**: capacity PLATEAUS np4->np8 (same-window OFF 35.956 ->
  35.632, -0.9%); the +8.6% batch-capacity finding (single->4 streams,
  #77-era) does NOT extend to 8 streams. np8 is servable ONLY at 8k ctx
  (frontier); at 8k it is rate-neutral (+0.76%) — and the firing question
  is CLOSED by the named follow-up probe (OUT-np8probe-1 / raw/np8probe/):
  a longer census (n_predict=64) shows **FIRES-AT-NS8 (430 lines = 43 full
  8-stream steps)** — the campaign's short-census INERT-at-ns8 was a
  slot-trickle artifact (hypothesis (a); the ramp 2->6 confirmed it, the
  long census ramps 2->8). No implementation ns cap at source. The 8k
  neutrality is the gather-tax crossover, not a firing failure.
- **140k batch**: NOT servable at np2 on 16 GB (frontier close — honest
  negative; the kernel fires at 140k per W1, the device cannot hold two
  140k caches). 140k remains single-stream-servable (F140_1 FEASIBLE);
  the 140k-class rate question stays W1's answer (+2.2% single-stream,
  inside drift — orthogonal lever).
- **Exit anchor**: UNCHANGED (~45 t/s single-stream — W1: decode is not
  KV-bound single-stream; this lane is orthogonal). The ledger this lane
  ADDS to the anchor: the W4 batch-win component the anchor already
  includes is now measured +11.63/+34.84/+53.88% at 32k/64k/96k np2
  (zero-config shipping state) + the batch-capacity plateaus-np4 finding.
  This lane cannot cross any exit bar alone (it extends a batch component;
  single-stream is untouched) — stated per the conversion-band rule.
- **No extrapolation beyond the frontier**: every number above is a
  measured cell; the 96k->140k batch trend is NOT extrapolated (140k x 2
  is not servable — the measured band ENDS at 96k).

### What this lane cannot achieve alone

- Single-stream rates (the ~45 t/s anchor) — orthogonal (W1 closed that
  class: decode is not KV-bound single-stream).
- Contexts beyond 96k in batch — the 16 GB frontier ends the servable
  batch band at 96k x 2 (196,608 tokens); 140k batch needs more device
  memory (or KV compression — an unmeasured option class, not this lane).
- ~~The np8 firing mechanism at full ns=8~~ — CLOSED by the named follow-up
  probe (FIRES-AT-NS8, 430 lines; the short-census INERT was a slot-trickle
  artifact — raw/np8probe/).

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

### The extension campaign (64k/96k batch + np8 stacking) — plain English

**The question.** Two follow-ups to #82's 32k win: (1) does the win grow
or shrink at longer contexts (64k-140k) in batch serving? (2) can the
batch-capacity trick (4 parallel streams beating one by +8.6%) be pushed
to 8 streams?

**What was ruled out.** Window contamination (QUIET acquisition 08:36:56Z;
EVERY arm's post-probe QUIET 5.26-5.71s — zero MARGINAL, zero violators,
zero re-runs; the control anchor 44.72 sat in the true-quiet band, so the
machine was genuinely idle). Run-to-run drift (A-arm pairs 0.11-0.41% apart
— the bar is 10%). A determinism fluke (the token hash is byte-identical
across every arm of every cell — the speedup never changes the output
stream). A knob-plumbing accident (the 32k continuity cell reproduced #82's
answer first, before any new cell was trusted).

**What the numbers say.** The win GROWS with context: +11.63% at 32k,
+34.84% at 64k, +53.88% at 96k (2 parallel streams, aggregate tokens/sec).
This confirms the mechanism #82's census predicted — the attention-KV
reading share of a batched step grows with context, and the gather shortcut
removes more of it the longer the context gets. A practical way to see it:
with the shortcut ON, serving 96k contexts delivers MORE throughput
(20.3 t/s) than serving 32k contexts WITHOUT it (19.6 t/s) — the shortcut
more than pays for the longer contexts. Turning it on also cuts the
throughput penalty of scaling context 3x from -32.7% to -8.4%.

At 8k contexts the shortcut is neutral (-0.17% at 4 streams, +0.76% at 8)
— the gather overhead eats the saving when contexts are short, exactly the
crossover #82 predicted. And 8-stream serving does NOT stack further:
throughput plateaus (actually -0.9%) from 4 to 8 streams, so the +8.6%
batch-capacity finding stops at 4.

**The honest closes.** The mission's headline cell — 2 parallel 140k
streams — turned out NOT servable on the 16 GB card: the frontier sweep
(measured, not extrapolated) puts the servable budget between 196,608 and
262,144 cached tokens, and 2x140k needs 286,720. The engine can serve 96k
x 2, 64k x 2, 32k x 4, and 140k single-stream — that IS the product
answer. One mechanism question opened and CLOSED within the lane: at 8
streams the short census logged no full 8-stream steps, so a follow-up
probe ran a longer census — and the fast path DOES fire at 8 streams (430
full 8-stream steps logged); the short window had simply ended before all
8 streams overlapped. Either way the 8-stream rate answer (neutral) stands.

**Why it matters.** This is the largest measured win in the project's
history (+53.88% batch aggregate at 96k), it ships zero-config (the #90
default), and it converts the earlier "long-context batch prize" from a
32k-class hypothesis into a measured 32k-96k band with a hard 16 GB
boundary. The single-stream story is untouched (orthogonal — W1 closed
that class), so the exit anchor stands; what grew is the serving-regime
component the anchor already includes.
