# BATCH-FIRST-DESIGN-20261216 - batch-first serving phase design of record

Status: DRAFT design memo (DESIGN artifact - it proposes; implementation +
measurement lanes follow user/parent ratification). Lane C of
docs/ROADMAP-20261216.md §C ("batch-first serving phase - the next major
phase"), dispatched 2026-12-16 13:5xZ (docs/PLAN.md decision log, "LANE C
DISPATCHED" entry). Off-host design lane (zero ssh/GPU/host commands); every
quantitative claim cites its committed record (file + section). Not
implementation: no profile/script/doc edits ship from this lane - the
ratification items gate them.

Companion records read for this memo (the citation base):
docs/ROADMAP-20261216.md, docs/PRODUCT-CONSOLIDATION-20261216.md,
docs/SERVING.md, docs/ARCHITECTURAL-RETHINK-20261212.md,
results/ngram-product/ (README + serving-profile-design.md + PRE-REGISTRATION
+ index.csv), results/persistent-kernel-proto/, results/persistent-engine-core/,
engine-patches-moecore/, results/sparse-fa-w4-ext/ (+ FRONTIER-MAP/MATH),
results/w4-remaining-cells/, results/kv-quant/, results/kv-q4/,
results/campaign-allover/, results/2026-12-12-host-tuning-baseline/,
results/ngram-spec/, docs/PLAN.md decision log 2026-12-13..16.

## 0. Purpose, citation discipline, governing law

**Purpose.** This memo is the design of record for the batch-first serving
phase (docs/ROADMAP-20261216.md §C, "batch-first serving phase - the next
major phase"). It combines the demonstrated-converting levers into one
coherent throughput-serving product config: the serve-batch profile family on
top of the FROZEN knob matrix of docs/PRODUCT-CONSOLIDATION-20261216.md §1,
the parked persistent MoE op's role at B>1, the geometry grid against the
measured capacity map, the stacking ledger against the redefined ~45 t/s
single-stream exit anchor, the honest conversion band, and the measurement
plan for the follow-up verdict-grade lane. It is a DESIGN artifact: nothing
here ships without ratification (§5); implementation + measurement lanes
follow. Lane A's verify-batch machinery (results/ngram-product/) is the
phase's input, per the dispatch (docs/PLAN.md decision log 2026-12-16 13:5xZ
entry: "A's verify-batch machinery is the input" per roadmap §C; the N
stacking answer is on master).

**Citation discipline.** Every quantitative claim below cites its committed
record (file + section). No numbers from memory; no extrapolation beyond a
measured cell. Where a number carries a window class or an era caveat, the
citation carries it too (the PRODUCT-CONSOLIDATION §0 discipline, applied
here verbatim). Two extra rules this memo adds:

- **Same-window rule** (results/ngram-product/PRE-REGISTRATION.md §5): the
  phase's verdict quantities are same-window A/B ratios; cross-era absolutes
  are never mixed. Where two eras disagree, the disagreement is recorded, not
  averaged.
- **Evidence-level stamps** (the roadmap §C rule: "band honestly unknown
  until then"): every component below is labeled MEASURED (verdict-grade
  cell), MEASURED (report-only / capped), or DESIGN-STAGE (proto-level,
  conversion unproven). The persistent-MoE-op-at-B>1 component is
  DESIGN-STAGE and is never quoted as a product number (§1.3, §4).

**The governing law (docs/ROADMAP-20261216.md §"The governing law",
conversion-wall synthesis 2026-12-13).** The engine is dispatch-bound at B=1
(~1,900 dispatches/tok ~= the whole token period) and memory-bound elsewhere.
Individual op/kernel wins consistently DON'T convert to E2E; dispatch-count
reduction converts only partially (~50-75% of modeled - the serial submit
loop overlaps device work; the measured instance: the dispatch-ceiling
lane's gate+up merge converted ~50-75% of its modeled ~4.5%, results/
dispatch-ceiling/ via docs/PLAN.md 2026-12-13 23:5xZ entry). The levers that
DO convert are dispatch-AMORTIZERS: the batch regime (B>1) and verify-batch
speculation (ngram proved the class). Every design brief must carry an honest
E2E conversion band, not a lab ceiling - **a lab ceiling is NOT a product
t/s gain**. The three demonstrated non-conversions calibrate the band:
INT2 DPAS kernel +123-151% -> +0.73% E2E (results/int2-e2e/README.md,
roadmap ledger); RT-indexer kernel 2.3-2.45x -> tg128 -0.5% (results/
rt-sparse-attn-engine/ via docs/PLAN.md 2026-12-13 20:5xZ entry); the
persistent-kernel proto's 1.81x in-graph -> the production engine core's
-6% at B=1 (results/persistent-engine-core/README.md verdict). The batch-
first phase is the only regime where dispatch elimination has shown it can
convert (roadmap §C: "proto 1.81x in-graph vs engine-core -6% at B=1").

**The phase's selection rule.** Only components that are (a) measured
verdict-grade dispatch-amortizers, or (b) explicitly design-stage with their
evidence level stamped, enter the config. The frozen knob matrix is inherited
unchanged (docs/PRODUCT-CONSOLIDATION-20261216.md §1 - the knob values are
frozen there, not here); this memo freezes the serve-batch GEOMETRY family +
the measurement plan on top of it.

## 1. Batch-first config design

### 1.1 The serve-batch profile family on the frozen knob matrix

The knob values are FROZEN by docs/PRODUCT-CONSOLIDATION-20261216.md §1 (its
profile-shape item 5 reserved `serve-batch` as "DEFERRED - lane C input ...
this memo freezes only the knob values, not the phase"). This section supplies
the phase: which geometries, which spec postures, which KV tiers, on top of
the unchanged matrix. The matrix rows the batch family inherits (each row's
basis cited in PRODUCT-CONSOLIDATION §1):

| knob | frozen state (inherited) | batch-class reading |
|---|---|---|
| W4 sparse-FA `GGML_SYCL_SPARSE_FA` + `_T` | default ON, zero-config (PR #90; master = FIRING gate fattn-sparse.cpp:472, T = VARIANT; results/sparse-fa-w4-master-flip/README.md §1-2) | LOAD-BEARING in batch: the W4 win is a batch-regime win (+11.63/+34.84/+53.88% @32k/64k/96k np2, results/sparse-fa-w4-ext/README.md campaign table); single-stream neutrality is orthogonal (W1 class close, same record exit-anchor note) |
| MTP `--spec-type draft-mtp` | OFF default; opt-in latency mode (results/mtp-posture-memo H-1/H-2; serving legs legB1 -4.7% / legB2 -11.5% verdict-grade both eras, results/campaign-allover/README.md §2.3) | batch-first does NOT resurrect MTP-on: the phase's verify-batch driver is ngram (the governing law's demonstrated converting class), NOT MTP. MTP-on stays the opt-in latency mode only |
| `GGML_SYCL_ENABLE_GRAPH` | KEEP-OFF, refuted (docs/SERVING.md §7 UPDATE 2026-12-09: serving +1.29% / VAL -0.3% / UD -1.1% NEUTRAL) | unchanged at B>1; graph replay keeps the host loop (docs/ARCHITECTURAL-RETHINK-20261212.md §3) - batch amortization is the converting mechanism, not capture |
| `GGML_SYCL_FEP2` / `GGML_SYCL_INT2` / `GGML_SYCL_FP16M` | OFF (adoption holds / kernel-negative) | unchanged; the INT2 kernel-win -> +0.73% E2E non-conversion is the band calibration (§0) |
| ngram `--spec-type ngram-mod` / `--spec-default` preset | per-workload-class guidance: RECOMMEND-ON code/structured + style-following; OFF prose-first-request/JSON; DEFER agentic-long-ctx (results/ngram-product/README.md preset matrix) | the phase's verify-batch lever; per-class posture carried per profile (§1.4) |
| KV `-ctk`/`-ctv` | f16 shipped baseline; q8_0 RECOMMEND-ON as KV default; q4_0 = very-long-context capacity option (results/kv-quant/README.md Recommendation; results/kv-q4/README.md §Verdict) | the capacity axis of the geometry grid (§1.3) |
| determinism-sensitive serving | MTP-OFF = the contract of record (docs/SERVING.md §6.1) | batch profiles keep the MTP-OFF contract; spec-on cells carry the tokens_sha identity checks (§3.4) |
| PLE placement `-ot per_layer_token_embd=CPU` + `--ple` | required in serving (docs/MODEL.md; docs/ENGINE-SLICE.md §3.4 via PRODUCT-CONSOLIDATION §2.1) | unchanged at any np |

**The batch driver question, answered from the measured record.** The
architectural-rethink named MTP draft-verify as the natural batch-first driver
("the draft-verify step IS the batch"; fused multi-token expert reads
amortize 4.3-4.7x/token at B=8, 2.6x at B=4, measured kernel-lab on IQ2_XS
down; gate/up B=8 hits a local-mem wall - docs/ARCHITECTURAL-RETHINK-
20261212.md §3). The measurement record then closed that route as a SERVING
posture: MTP acceptance decays with n_max (0.592 -> 0.415 -> 0.312 for
n_max 2 -> 3 -> 4), realized expert overlap is only 1.44x at B=3 - the lab's
4.3-4.7x band needs B=4-8, which acceptance decay blocks - and the draft-side
fixed cost dominates on a dispatch-bound machine (results/mtp-fused-dv/ via
docs/PLAN.md 2026-12-13 02:5xZ entry; campaign-allover legs B on the composite
build). So the phase's batch amortizers are the two MEASURED converting
classes: (1) the np-slot batch serving regime (concurrent streams share the
decode dispatch stream; W4 batch wins + batch capacity +8.6% single->4 streams
plateau np4, results/sparse-fa-w4-ext/README.md stacking section), and (2)
ngram verify-batch speculation (proved the class, roadmap §"The governing
law"; stacks with batch mode at bounded ctx, +133.7% aggregate,
results/ngram-product/README.md campaign N). MTP stays parked as the opt-in
latency mode; its draft-verify SHAPE remains the named structural driver
candidate for the persistent op's B>1 re-evaluation (§1.2) - as a kernel
experiment, not as a serving posture.

### 1.2 The parked persistent MoE op's role at B>1

**What it is.** `GGML_OP_MOE_PERSISTENT` - one resident work-group-loop kernel
per MoE layer replacing the router op + 3x MUL_MAT_ID (gate/up/down) + SWIGLU
+ MUL + add-chain (~13 dispatches/layer -> 1; ~533 -> 41 dispatches/token for
the MoE portion); device-side atomic work queue + monotonic epoch counters +
finisher pattern; expert arithmetic = the production F-EP2 int8 codebook dot
on q8_1 activations (results/persistent-engine-core/README.md "What was
built"). Series: engine-patches-moecore/ 0001-0005 (base 99b823190 = fusion
stage 1; branch persistent/moe-core @ 653ee8573; knob `GGML_MOE_PERSISTENT`
default OFF =0; emission gated to decode B=1 + w_scale in {0,1} + the
fused-router contract minus the router op - engine-patches-moecore/README.md
patch contents item 4).

**The evidence ledger (both sides, honestly stamped).**

- PROTO (results/persistent-kernel-proto/README.md, GO): combined in-graph
  wall **1.81x / 1.83x** (two mirrored passes) vs the pre-registered >= 1.5x
  bar; router role **7.13x / 6.61x** (30.0 -> 195.8 GB/s = 87% of the
  224 GB/s roofline); expert role **1.49x / 1.49x** (78.2 -> 115.9 GB/s,
  occupancy recovery 32 -> 128 WGs); persistent router **2.9x** vs the
  fusion-only path (0.431 vs 1.255 ms/tok). Caveats the record itself stamps:
  DEGRADED window (probes 7.82/7.42/6.76/6.82/6.91 s vs the 6.2 s bar; five
  re-stamp attempts floored 8.0-10.9 s); the ratio-is-the-claim basis is
  device-driven (dev ratio == wall ratio; control drift gates PASS); the
  re-stamp condition (QUIET re-run) was NEVER executed; and the record's own
  scope stamp: "Production scale-up (lab-level, conversion pending): ... E2E
  t/s conversion is the next gate (not claimed here)".
- PRODUCTION CORE AT B=1 (results/persistent-engine-core/README.md, NO-GO):
  tg128 **-5.7% ... -6.7%** (QUIET-window A-B-A-B; shipped config 40.55 ctrl vs
  38.25 persistent; variants: G=4*cu -9.9%, 16-lane MMVQ mapping -14%);
  op-level correctness PASS both backends (SYCL: ids 0 mismatches, gate max
  1.192e-07, dst max_abs 6.491 < 8.0 floor; CPU: bit-exact); E2E output
  identical in the deterministic zone. The F-EP2 inversion lesson, round 2:
  the proto's 1.81x was measured against the LAB's weaker per-call baseline
  (split_emul router + f32-dequant expert, ~30-78 GB/s class); the production
  per-call anchor is the F-EP2-optimized MMVQ path, already efficient - the
  persistent kernel's dispatch elimination (~6 ms/token host saving) is eaten
  by its device-time overhead (phase serialization, spin gaps, item-queue
  atomics, per-item finishers).
- THE B>1 RE-EVALUATION CLAUSE (same record, "Key findings" item 5): "the MTP
  batch-first lane can re-evaluate: at B>1 (draft-verify) the expert gather
  amortizes across draft tokens - the persistent core's work-queue shape may
  convert there; the op + knob stay in the tree." Roadmap §C + off-roadmap
  carry the same framing: "only meaningful at B>1, folded into C"
  (docs/ROADMAP-20261216.md).

**Design role for this phase.** The op + knob ship DEFAULT-OFF (inherited
frozen state); the phase neither assumes the proto number nor buries the op:

1. The follow-up measurement lane (§3) carries a B>1 re-evaluation cell:
   `GGML_MOE_PERSISTENT=1` vs `=0` at the np2 decode geometry, same-window
   A/B, verdict-grade QUIET window, the §3 gate discipline. The op's B>1
   conversion band is DESIGN-STAGE until that cell reports - the roadmap §C
   rule ("band honestly unknown until then") applies verbatim.
2. FIRING VERIFICATION FIRST: the op's emission gate is decode B=1 +
   w_scale in {0,1} (engine-patches-moecore/README.md item 4) - whether
   `GGML_OP_MOE_PERSISTENT` emits under a multi-sequence batch decode is an
   implementation-lane verification item (census / SCHED_DEBUG class, the
   N-campaign's honest-stamp pattern), NOT an assumption. A B>1 A/B without a
   firing stamp repeats the N-campaign's -0.62% isolate ambiguity class
   (results/ngram-product/README.md campaign N structural finding 4).
3. The two candidate B>1 drivers are named with their evidence levels:
   (a) np-slot batch - the engine's own batch scheduler (MEASURED class: the
   W4 batch wins live here); (b) MTP draft-verify - the shape the records
   name (DESIGN-STAGE as a serving posture: MTP-on is measured net-negative,
   §1.1). The re-evaluation cell reads the op against the no-MTP batch
   baseline; it does NOT resurrect MTP-on.
4. Honest ceiling note carried from the B=1 record: the dequant/arithmetic tax
   remains the ceiling (raw-load ceiling 217 GB/s vs the ~30-40 GB/s expert
   path - results/persistent-engine-core/README.md finding 4, citing
   results/kernel-expert-path); even a converting B>1 persistent core needs
   int8/XMX-class arithmetic for the bigger prize, not dispatch alone.

### 1.3 The geometry grid against the measured capacity map

The batch-first phase serves a GEOMETRY GRID (np x per-slot ctx x KV tier x
spec on/off). The grid is bounded by the MEASURED capacity map (server
load-success cells; honest INFEASIBLE rows included) - docs/PRODUCT-
CONSOLIDATION-20261216.md §2.3 + results/sparse-fa-w4-ext/FRONTIER-MAP.md +
results/kv-quant/README.md frontier table + results/kv-q4/README.md §(a).

**Measured capacity map (servable total-KV; the ceiling, not a projection).**

| KV tier | servable total-KV frontier | vs f16 | reopened batch cells | record |
|---|---|---|---|---|
| f16 | > 196,608 and <= 262,144 tokens (measured bracket; KV budget [3.75, 5.00) GiB above the ~11 GiB body) | 1.0x | - (the base map) | results/sparse-fa-w4-ext/FRONTIER-MAP.md + README frontier section; 286,720 re-stamped INFEASIBLE (results/kv-quant/README.md frontier table) |
| q8_0 | measured max 286,720; bracket (286,720, 393,216] | up to ~1.09x measured max | **140k x2 reopens** (286,720 FEASIBLE, mini 40.4 t/s np2) + **32k x8** (262,144 FEASIBLE, mini 63.4 t/s np8); 96k x4 (393,216) INFEASIBLE | results/kv-quant/README.md frontier + Recommendation (RECOMMEND-ON drop-in default, +50% servable KV) |
| q4_0 | **measured ceiling 393,216 single-stream = 1.5x f16**; bracket (393,216, 458,752]; 524,288 INFEASIBLE in THREE slot configs (np1/np2/np8) - the 2.0x/524,288 claim is refuted; the wall is total-KV memory, not per-slot SSM overhead | 1.5x | **96k x4 reopens** (393,216 FEASIBLE, mini 74.9 t/s np4) + **140k x2** (286,720 FEASIBLE, mini 18.6 t/s np2) | results/kv-q4/README.md §(a) capacity ladder (the wall is total-KV memory; the modelled q4_0 6.19 KiB/token understates the effective load wall - the measured bracket, not the per-token math, is the answer) |

**Caveat carried on every KV-tier rate:** the q8_0/q4_0 frontier mini-gen
rates (40.4 / 63.4 / 74.9 / 18.6 t/s) are SHORT-SAMPLE load-success sanity
rates (n_predict 8), NOT verdict-grade throughput cells (results/kv-quant/
README.md frontier note: "mini-gen tps ... short sample (n_predict 8)"). They
prove servability, not product t/s. The KV tiers convert to CAPACITY, not
speed: q8_0 decode-neutral -0.53% (44.31 vs 44.55 f16, 5 rounds QUIET),
PPL-lossless -0.01%; q4_0 decode-neutral at 64k AND 140k (clean-subset ratios
-0.09%/-0.48% at 64k, +0.76%/+0.82% at 140k - the A100 55%-of-f16@64K
per-step-dequant penalty does NOT reproduce on Xe2, FA_DPAS reads quantized KV
directly, fattn.cpp:257 source-verified; results/kv-q4/README.md §(b) +
results/kv-quant/README.md depth section). Capacity tiers cost capacity math,
not decode rate.

**The geometry grid (the phase's design surface).** Cells are marked with
their evidence level. W4 bands are the verdict-grade np2/np1 f16 cells
(results/sparse-fa-w4-ext/README.md campaign table + results/w4-remaining-
cells/README.md); spec bands are lane A's verdict-grade cells
(results/ngram-product/README.md). "TARGET" = servable but throughput-
UNMEASURED at that intersection - the follow-up measurement lane's job (§3).

| geometry (np x per-slot ctx) | total KV | f16 | q8_0 | q4_0 | W4 batch band (measured) | ngram spec band (measured) |
|---|---|---|---|---|---|---|
| np1 x 140k | 143,360 | servable | servable | servable (S140_1) | **+149.84%** (11.674 -> 29.167 t/s; R140_1B, results/w4-remaining-cells/README.md) | DEFER class (L-proxy 140k treo -9.8% NEGATIVE, acceptance collapse; results/ngram-product/README.md campaign L) |
| np1 x 8k-96k | <= 98,304 | servable | servable | servable | +0.9% @8k x1 (W1 ladder) ... +53.88% @96k | P2 code +251.57%/+311.1% acc 1.000; P4 +30.53%; prose/JSON neutral (results/ngram-product/README.md matrix) |
| np2 x 4k | 8,192 | servable | servable | servable | below W4 firing class (8k gather-tax crossover; np2@4k W4 not the lever) | **STACKS +133.7% aggregate / +135.9% per-slot, acc 0.952** (the decode-bound-class win; results/ngram-product/README.md campaign N) |
| np2 x 32k | 65,536 | servable | servable | servable | **+11.63%** (C_cont) | aggregate NEUTRAL -1.18% (prefill-bound wall ~104s/rep; fast-slot +28% decode signal; acc 0.454; results/ngram-product/README.md campaign N) - KPI must separate prefill/decode |
| np2 x 64k | 131,072 | servable | servable | servable | **+34.84%** (C_ext1) | TARGET (unmeasured np2 x 64k spec interaction) |
| np2 x 96k | 196,608 | servable (frontier edge) | servable | servable | **+53.88%** (C_int) | TARGET (unmeasured np2 x 96k spec interaction) |
| np2 x 140k | 286,720 | NOT servable | **reopens** (mini 40.4 t/s) | reopens (mini 18.6 t/s) | TARGET (the q8_0/q4_0-reopened batch cell) | TARGET |
| np4 x 32k | 131,072 | servable | servable | servable | batch capacity +8.6% single->4 streams (plateau np4; results/sparse-fa-w4-ext/README.md stacking section) | TARGET |
| np4 x 96k | 393,216 | NOT servable | NOT servable (Q96_4 INFEASIBLE) | **reopens** (mini 74.9 t/s) | TARGET (the q4_0 ceiling cell) | TARGET |
| np8 x 8k | 65,536 | servable | servable | servable | rate-neutral +0.76% (gather-tax crossover; FIRES-AT-NS8 closed, results/sparse-fa-w4-ext/README.md C_stack8 + np8probe) | TARGET |
| np8 x 32k | 262,144 | NOT servable (ALL np8 at grid ctx) | **reopens** (mini 63.4 t/s) | - | TARGET (the q8_0-reopened np8 cell) | TARGET |
| any np16 | - | NOT servable | NOT servable | NOT servable | honest close (frontier) | honest close |

**The honest closes the grid states (measured product limits, not defects):**
140k x2 NOT servable on f16 (needs 286,720 > the 262,144 bracket); every np4+
at 64k+ NOT servable on f16; ALL np8 at grid ctx NOT servable on f16; ALL np16
NOT servable. The q8_0 tier reopens 140k x2 + 32k x8; the q4_0 tier reopens
96k x4 + 140k x2 and reaches the 393,216 single-stream ceiling. These are the
same closes docs/PRODUCT-CONSOLIDATION-20261216.md §3 known-issue #7 records;
the grid is the batch-phase view of them.

**ctx-split semantics arithmetic (MEASURED - the load-bearing profile rule).**
This tree's server SPLITS `--ctx-size` across `-np` slots: per-slot available
context = ctx_size / np (results/ngram-product/README.md campaign N
attempt-1 finding; serving-profile-design.md §3.2). Evidence: the n32 legs at
`--ctx-size 32768 -np 2` 400'd with "request (31801 tokens) exceeds the
available context size (16384 tokens)" (server log + gen bodies archived). The
capacity map's "32k x2" notation is PER-SLOT ctx x np, so the `--ctx-size`
flag a multi-slot profile emits MUST carry the np factor: 32k-per-slot at np2
= `--ctx-size 65536`; 4k-per-slot at np2 = `--ctx-size 8192` (the N-campaign's
corrected geometry). Product consequence (serving-profile-design.md §3.2):
the profile schema should make per-slot ctx an EXPLICIT field (or validate the
np x per-slot product at build time) rather than leaving the split implicit  
a profile that states `--ctx-size 32768 -np 2` silently serves 16k-per-slot.
The `spec/long-ctx-budget` rule's arithmetic citation must include the np
factor. This is the single highest-value schema addition the batch family
carries (§5).

### 1.4 The serve-batch profile family (the product surface)

Profiles are the only launch surface (docs/SERVING.md §3-4 config-as-data:
`scripts/data/serving_profiles/*.yaml` + `scripts/serving_config.py` +
`scripts/serving_dev.sh`; the profile is data, the build is deterministic,
policy rules carry citations). The batch family adds profile files on the
frozen matrix; the knob VALUES are frozen (§1.1), the GEOMETRY is what this
section proposes. Each profile carries the env allowlist with per-knob status
fields (docs/SERVING.md §7) and the ctx-split-explicit field (§1.3).

| profile | geometry | spec posture | KV tier | basis (measured cell) |
|---|---|---|---|---|
| `serve-batch-echo` | np2 x 4k-per-slot (`--ctx-size 8192`) | ngram `--spec-default` ON (def 24/48/64) | f16 | the decode-bound-class stacking cell: np2@4k +133.7% aggregate, acc 0.952 (results/ngram-product/README.md campaign N) |
| `serve-batch-long` | np2 x 32k/64k/96k-per-slot (`--ctx-size` x2) | per-workload-class (code/structured ON with the prefill/decode KPI caveat; prose/JSON OFF) | f16 | the W4 batch-win class: +11.63/+34.84/+53.88% (results/sparse-fa-w4-ext/README.md campaign table) |
| `serve-batch-140k` | np1 x 140k (`--ctx-size 143360`) | ngram DEFER (acceptance-gated; the L-proxy class) | f16 (or q8_0 for 140k x2) | the W4 long-context cell: +149.84% @140k x1 (results/w4-remaining-cells/README.md R140_1B) |
| `serve-batch-deep` | np2 x 140k-per-slot (`--ctx-size 286720`) OR np4 x 96k-per-slot (`--ctx-size 393216`) | per-class | q8_0 / q4_0 | the q8_0/q4_0-reopened cells (results/kv-quant/ + results/kv-q4/README.md §(a)); throughput TARGET (§3) |
| `serve-batch-wide` | np4-8 x 8k-per-slot | per-class | f16 | the batch-capacity class: +8.6% single->4 streams, plateau np4 (results/sparse-fa-w4-ext/README.md stacking section) |

Profile-shape notes (the implementation lane's worklist, design here):

- **Port allocation**: the serving-layer port range is 8120 serving-dev /
  8100 slice / 8081 user / 8099 probes; lane A proposed 8121/8122 for the
  ngram profiles (results/ngram-product/serving-profile-design.md §2). The
  batch family takes the next free ports (8123+) - the implementation lane
  assigns, the map stays readable.
- **ctx-split-explicit field**: the profile schema gains an explicit per-slot
  ctx field (or a build-time validation of the np x per-slot product) per
  §1.3 - the highest-value schema addition.
- **KPI prefill/decode separation** (the lane A lesson, serving-profile-design
  .md §5): at long ctx the wall-based aggregate is PREFILL-bound (~104s/rep at
  2x31.8k) and slot rates are BIMODAL (a ~2.7 t/s floor slot dominates the
  wall) - a decode-side lever (spec) reads NEUTRAL on the aggregate regardless
  of its real effect (measured: fast-slot +28% from spec while the aggregate
  stayed -1.18%). The batch profiles' KPI design MUST separate prefill from
  decode and report per-slot rates (§3.3).
- **Warm-map disclosure** (lane A guardrail): spec-enabled profiles on
  persistent instances disclose the first-request vs steady-state split (the
  ngram map persists across requests; `spec/warm-map-disclosure` WARN,
  results/ngram-product/serving-profile-design.md §4). Cold first-request is
  NEGATIVE at every long-ctx size (results/ngram-product/README.md campaign L
  finding 2) - never quote a spec win as a first-request win.
- **One instance per workload class**: the ngram map is per-instance state  
  mixing classes in one instance cross-contaminates the map (serving-profile-
  design.md §3.4). The batch family is per-class, like lane A's.
- **MTP-OFF contract**: every batch profile keeps MTP-OFF (the determinism
  contract of record, docs/SERVING.md §6.1); the opt-in latency mode
  (`serve-latency`) is orthogonal and not part of the batch family.
- **No mtp_lead warmup**: the ngram path needs no `warmup.mtp_lead` (that is
  MTP-collapse policy, not ngram policy - serving-profile-design.md §3.1
  "noted so nobody copies it"); the batch profiles' warmup block stays
  server_warmup-only.

## 2. Stacking ledger vs the redefined exit anchor

(THIS SECTION - every measured component + band; what stacks additively per
lane A's N answer; what collides; the honest conversion band the design must
carry; what the phase cannot achieve alone.)

## 3. Measurement plan for the follow-up verdict-grade lane

(THIS SECTION - arm matrix; pre-registered gate discipline; KPI design with
prefill/decode separation; determinism identity checks; sibling ps-checks;
probe-battery + stack-stamp conventions; honest DEFER path.)

## 4. Open risks + unknowns

(THIS SECTION - stated honestly.)

## 5. What ships if ratified

(THIS SECTION - implementation surface: profile YAMLs, operator-doc rows,
measurement-lane brief skeleton.)

## Citation map (record -> what it owns in this memo)

| record | section(s) it owns |
|---|---|
| docs/ROADMAP-20261216.md §"The governing law" + §C + off-roadmap | §0 governing law; §1 persistent-op role; §2 conversion band |
| docs/PRODUCT-CONSOLIDATION-20261216.md §1 (frozen knob matrix) + §2.1 + §2.3 (capacity map) + §2.4 (performance map) | §1 config design; §2 ledger; §5 doc rows |
| results/ngram-product/README.md (campaign N + L + matrix) + serving-profile-design.md + PRE-REGISTRATION.md + index.csv | §1 ctx-split; §2 stacking answer; §3 gate/KPI/window discipline |
| results/persistent-kernel-proto/README.md | §1 proto 1.81x evidence + caveats |
| results/persistent-engine-core/README.md + engine-patches-moecore/ | §1 parked op at B>1; §2 B=1 NO-GO; §4 risk |
| results/sparse-fa-w4-ext/README.md + FRONTIER-MAP.md | §1 geometry grid; §2 W4 ladder + batch capacity |
| results/w4-remaining-cells/README.md | §2 140k x1 +149.84%; §1 np8 plateau |
| results/kv-quant/README.md + results/kv-q4/README.md | §1 KV tiers; §2 capacity-not-speed |
| results/campaign-allover/README.md | §2 composite +8.7% + MTP-off; §3 window discipline precedent |
| results/2026-12-12-host-tuning-baseline/README.md addendum | §2 the 45.16 anchor cell |
| docs/SERVING.md §3-4 (config-as-data) + §6 (determinism) + §7 (env allowlist) | §5 ship surface; §3 determinism |
| docs/ARCHITECTURAL-RETHINK-20261212.md §3-5 | §1 batch-first driver context |
| docs/PLAN.md decision log 2026-12-13..16 | verdict context (MTP fused DV, persistent-core NO-GO, dispatch-ceiling, kv-q4, lane A) |

---

Memo status: DRAFT of record, lane C. Landing = this PR + the PLAN.md OUTCOME
entry; the ratification items in §5 gate every implementation lane above.