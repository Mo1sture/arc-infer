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

### 2.1 The anchor (what the ledger is measured against)

The redefined exit anchor (docs/PRODUCT-CONSOLIDATION-20261216.md §4;
docs/PLAN.md decision log 2026-12-11 14:5xZ USER INTERVIEW decision (3)
"EXIT ANCHOR REDEFINED"): **~45 t/s single-stream + the W4 batch-serving
wins + batch capacity**. The anchor cell: tg128 **45.16 +/- 0.08** / pp512
**741.44 +/- 8.73**, QUIET verdict-grade, tuned-host era, build 653ee8573,
tag f16-avx2-baseline (results/2026-12-12-host-tuning-baseline/README.md
addendum 2026-12-13). True-quiet operational band 44.02-44.97 (#79 lineage  
the quiet-band reference cited in the W4 records' gate arithmetic). The
retired >=2x / ~85 t/s single-stream criterion stays recorded as
retired-and-unmet (the composite of landed levers measured 44.43 t/s = the
BELOW-50-60-CLASS band, results/campaign-allover/README.md §2.4).

The batch-first phase is measured against THIS anchor with one structural
fact carried first: **single-stream is orthogonal to the batch phase** (W1
closed the single-stream KV class - decode is not KV-bound single-stream,
results/sparse-fa-w4-ext/README.md exit-anchor note; the ngram class does not
lift generic single-stream t/s, docs/ROADMAP-20261216.md §A honest band). The
phase's product surface is AGGREGATE serving throughput + capacity, not the
single-stream anchor rate.

### 2.2 What stacks additively (the measured converting components)

**The lane A N answer (the phase's input - verdict-grade).** verify-batch x
batch-mode STACKS in the decode-bound class: np2@4k (2 concurrent streams,
4k-per-slot) aggregate **+133.7%** (ctrl agg 43.6 -> treat agg 101.8 t/s),
per-slot **+135.9%** vs the np1 reference ctrl 37.2 t/s, acceptance 0.952  
the two levers are additive where both apply (results/ngram-product/README.md
campaign N attempt-3; QUIET window w0 42.26 PASS, all 7 arms QUIET-stamped,
zero violators, sibling clear; the pre-registered stacking rule fired:
agg >= +3% AND per-slot >= 0.8x np1-ctrl, no collapse). The np1 win class
re-anchors in the same window: np1@4k def 144.9 t/s (acc 1.000, 362/362) vs
ctrl 37.2 all-rep.

**The W4 batch ladder (orthogonal component, verdict-grade, zero-config
shipping state).** The win grows with context across the whole servable band
(results/sparse-fa-w4-ext/README.md campaign table + results/w4-remaining-
cells/README.md):

| cell | delta | record |
|---|---|---|
| 8k x1 | +0.9% (W1 ladder) | results/w4-remaining-cells/README.md (quoted ladder) |
| 32k x2 (np2) | +11.63% (19.624 -> 21.907/22.418; drift 0.11%) | C_cont, results/sparse-fa-w4-ext/README.md campaign table |
| 64k x2 (np2) | +34.84% (15.365 -> 20.718; drift 0.27%) | C_ext1, same record - exceeds the #82 +13-18% @32k band |
| 96k x2 (np2) | +53.88% (13.198 -> 20.309; drift 0.41%) | C_int, same record |
| 140k x1 | **+149.84% (11.674 -> 29.167 t/s; drift 0.71%)** | R140_1B, results/w4-remaining-cells/README.md (VERDICT-GRADE-POSITIVE, all arms QUIET 5.92-6.07, census FIRED 150/150) |

Determinism: tokens_sha identity holds in EVERY measured W4 cell (e1fa852d
239a86bf on all rate arms + cen 4f1439e9a8220728 = the #90 Z1/Z2 value;
results/sparse-fa-w4-ext/README.md campaign section). Product statements from
the same record: with W4 ON, serving 64k (20.718) or 96k (20.309) delivers
MORE aggregate throughput than serving 32k WITHOUT it (+5.6% / +3.5%); W4 cuts
the ctx-scaling penalty ~3.9x (OFF 32k->96k = -32.7% -> ON = -8.4%).

**Batch capacity (the np-scaling component).** +8.6% single->4 streams,
plateaus np4->np8 (-0.9%) - the finding stops at 4 streams
(results/sparse-fa-w4-ext/README.md stacking section, citing the #77-era
finding; verified in results/w4-remaining-cells/README.md). np8 is servable
ONLY at 8k ctx (frontier) and is rate-neutral there (gather-tax crossover).

**The ngram workload-class bands (np1 reference; the verify-batch lever).**
Code/verbatim-echo (P2) def preset +251.57% all-rep / +311.1% steady, acc
1.000 (the product preset; reproduces the merged record's +253.22%/+310.9%
within 1.7pp on the same tree commit); treo +347.26%/+466.0% ON-PATTERN reps
only (BIMODAL on short prompts - the warm-map trajectory-divergence class);
style-following (P4, NEW class) +30.53% acc 0.649 (def > treo); prose (P1)
warm-cache-only +13.54% (cold first-request +4.1%); JSON (P3) +2.33% neutral
(acc 0.500 - collapse class) (results/ngram-product/README.md campaign S +
preset matrix; QUIET verdict-grade, w0 44.37). Draft-length guidance (MoE,
dispatch-bound): LONGER drafts win - n_max 64 (+251.6%) > 48-k4v (+177%) > 7
(+62.5%); bigger verify batch = more dispatch amortization per forward
(same record, draft-length guidance section).

**The KV capacity component (capacity, not speed).** q8_0: decode-neutral
-0.53%, PPL-lossless -0.01%, +50% servable KV, reopens 140k x2 (results/
kv-quant/README.md Verdict + Recommendation); q4_0: 393,216-token ceiling =
1.5x f16, decode-neutral at 64k AND 140k, 2.0x refuted (results/kv-q4/README
.md §Verdict). The batch phase uses these as the CAPACITY axis of the geometry
grid (§1.3) - they do not move t/s.

### 2.3 What collides (the measured collision classes)

1. **The prefill-bound aggregate (the phase's headline collision).** np2@32k
   aggregate is NEUTRAL **-1.18%** because that cell is PREFILL-bound:
   ~103-106s per rep is 2x31.8k-token prompt processing, so a decode-side
   lever (spec) CANNOT show a win on the wall-based aggregate regardless of
   its effect (results/ngram-product/README.md campaign N structural finding
   1). The wall is prefill, not decode. The fast slot gained +28% from spec
   (ctrl fast-slot mean 22.7 vs def 29.0) but could not lift the slow slot's
   floor => the aggregate stayed put.
2. **The bimodal slot-floor (an np2 concurrency artifact).** At 32k np2 one
   slot pins at ~2.7 t/s (369ms/token - the dense-FA/scheduling floor),
   spec-INDEPENDENT (ctrl 2.7/2.7/2.7, def 2.6/2.7/2.8), while the other runs
   18-39 t/s. The 4k class has no such floor (both slots 25-27 ctrl / 51-130
   def). Stamped as an np2 CONCURRENCY artifact: np1 at 32k decodes 33-37 t/s
   (results/ngram-product/README.md campaign N finding 2 + campaign L finding
   4). Consequence: per-slot KPIs must not read the floor slot as a decode
   regression.
3. **Acceptance decays with context length.** 0.952 (4k verbatim-echo) ->
   0.454 (32k semi-repetitive transcript); the L-proxy pooled 0.25-0.47 vs
   the 4k echo class's 1.000 - the win tracks the workload's repetitiveness
   STRUCTURE (results/ngram-product/README.md campaign N finding 3 + campaign
   L finding 1). The verify-batch lever does NOT auto-transfer to long
   context.
4. **Cold first-request is negative at every size.** -6.0% / -8.2% / -8.5% /
   -19.4% at 32k/96k/140k/4k-cold (the cold map drafts at 1-10% acceptance =
   pure verify overhead; the map learns by rep 2 - 96k rep2 acceptance 0.69 ->
   +29% warm) (results/ngram-product/README.md campaign L finding 2). Spec
   profiles need warm-map disclosure; never quote a cold win.
5. **The 140k overhead flip.** treo at 140k is -9.8% NEGATIVE: verify batches
   at 140k context cost more (attention reads scale with ctx) than ~47%-
   acceptance drafts save; the 96k rep2 pattern does not reproduce (results/
   ngram-product/README.md campaign L finding 3). The agentic class is DEFER,
   not a win.
6. **The W4 isolate at 32k np2 is -0.62% (noise).** Consistent with BOTH
   readings: (a) W4 below its firing trigger in this geometry, (b) W4 firing
   but its decode-side benefit absorbed by the slot-floor dominance on a
   prefill-bound aggregate. Runtime firing NOT verified (gate chain
   SOURCE-verified at ggml-sycl.cpp:164/:166/:503; the SCHED_DEBUG=2 census
   re-run is the named follow-up instrument) (results/ngram-product/README.md
   campaign N structural finding 4). The W4-ext +11-53% verdict-grade band
   stands on its own record; this leg neither extends nor contradicts it.
7. **The 8k class is the gather-tax crossover (neutral).** np4 -0.17% FIRED /
   np8 +0.76% (campaign); re-measures +1.72% / +2.85% verdict-grade-NEUTRAL
   (results/sparse-fa-w4-ext/README.md C_stack4/C_stack8 + results/w4-
   remaining-cells/README.md R08_4D/R08_8B). Firing is NOT the discriminator
   (np4 FIRES and is neutral) - the KV-bound class is (32k+ wins, 8k neutral).
8. **MTP-on collides with the batch posture.** MTP is net-negative on the
   composite build (legB1 fusion prize -4.7% / legB2 MTP-value -11.5%,
   verdict-grade both eras, results/campaign-allover/README.md §2.3) and the
   fused draft-verify lane measured -19.0% vs no-MTP (results/mtp-fused-dv/
   via docs/PLAN.md 2026-12-13 02:5xZ). The batch phase keeps MTP-OFF (§1.1).

### 2.4 The honest conversion band (the design must carry this)

**The rule (docs/ROADMAP-20261216.md §"The governing law" + the design-lane
brief):** every proposal states its honest E2E conversion band, not a lab
ceiling - **a lab ceiling is NOT a product t/s gain; lab->E2E translation is
typically a small fraction of the ceiling.** The measured non-conversions
calibrate the fraction: INT2 DPAS kernel +123-151% -> +0.73% E2E
(results/int2-e2e/README.md); RT-indexer kernel 2.3-2.45x -> tg128 -0.5%
(results/rt-sparse-attn-engine/); the persistent-kernel proto's 1.81x/1.83x
in-graph -> the production engine core's -5.7%...-6.7% at B=1
(results/persistent-engine-core/README.md); graph capture's +10-15% bench
claim REFUTED to +1.29% NEUTRAL (docs/SERVING.md §7 UPDATE 2026-12-09).
Dispatch-count reduction converts only ~50-75% of modeled (the dispatch-
ceiling gate+up merge: modeled ~4.5% -> +2.91% combined, docs/PLAN.md
2026-12-13 23:5xZ entry).

**The E2E expectation this design carries.** The phase's measured wins ARE
E2E-class quantities (aggregate serving throughput, verdict-grade, same-window
A/B) - that is precisely why they are in the config (§2.2). The E2E
expectation is therefore the measured stacking ledger itself, NOT an
extrapolated compound:

- **Decode-bound class (the converting class):** np2@4k verify-batch x
  batch-mode +133.7% aggregate / +135.9% per-slot (acc 0.952); the np1 class
  bands (+251.57%/+311.1% code/echo; +30.53% style-following) as the
  single-stream reference. This is the phase's headline product claim, and it
  is workload-class-bounded (repetitiveness structure, §2.3 item 3).
- **W4 batch class:** +11.63/+34.84/+53.88% @32k/64k/96k np2 + 140k x1
  +149.84% + batch capacity +8.6% single->4 (plateau np4). Verdict-grade,
  zero-config, determinism-identity-verified.
- **Capacity class:** q8_0 reopens 140k x2 + 32k x8; q4_0 reopens 96k x4 +
  140k x2 and reaches 393,216 (1.5x f16). Capacity, not t/s (§2.2).
- **The persistent-MoE-op B>1 component:** DESIGN-STAGE - the band is
  honestly UNKNOWN until the §3 measurement cell reports (roadmap §C: "band
  honestly unknown until then"). Its proto ceiling (1.81x in-graph) is a lab
  number against the lab's WEAKER per-call baseline; the production anchor is
  the F-EP2-optimized MMVQ path (§1.2). It is never quoted as a product t/s
  gain before that cell.

**What the phase CANNOT achieve alone (the honesty statement):**

1. **Single-stream lift.** The ~45 t/s anchor is orthogonal (W1 class close;
   the ngram class does not lift generic single-stream, roadmap §A). The batch
   phase does not move the anchor cell.
2. **The retired >=2x / ~85 t/s class.** The landed-lever composite measured
   44.43 t/s = BELOW-50-60-CLASS (results/campaign-allover/README.md §2.4);
   reaching 85 needs different-arithmetic work (the ~124 t/s roofline is a
   MODELLED ceiling from measured role rates, never a measured build  
   docs/QUANT-CO-DESIGN.md §7 via PRODUCT-CONSOLIDATION §2.4 headroom note).
3. **Prefill-bound aggregates.** At 32k np2 the wall is prefill (~104s/rep);
   decode-side levers cannot win there (§2.3 item 1). Prefill-side levers
   (chunked prefill, pp-side batching) are NOT in the phase's measured
   inventory - the collision class is recorded, not fixed, by this design.
4. **Batch beyond the f16 frontier.** 140k x2 / np4+ at 64k+ / np8 at grid
   ctx / np16 are NOT servable on f16 (§1.3 honest closes); the q8_0/q4_0
   tiers reopen specific cells but the 16 GB wall is the measured boundary.
5. **np8+ capacity beyond np4.** The +8.6% finding plateaus at np4 (-0.9%
   np4->np8) (§2.2).
6. **The agentic long-context 3-7x class.** DEFER: acceptance collapses on
   the proxy (0.25-0.47), cold overhead is negative at every size, and the
   140k overhead flips negative (§2.3 items 3-5); the real-trace measurement
   is the named follow-up instrument (results/ngram-product/README.md campaign
   L finding 5). The proxy UNDER-estimates the real class (label stamped)  
   the honest statement is "DEFER pending real-trace measurement", not "no
   win".

**The stacking ledger against the anchor, one table.** (Every row carries its
evidence level; the anchor row is the reference, the rest are the phase's
components.)

| component | band | evidence level | record |
|---|---|---|---|
| single-stream anchor (tg128) | 45.16 +/- 0.08 | MEASURED verdict-grade (QUIET) | results/2026-12-12-host-tuning-baseline/README.md addendum |
| verify-batch x batch np2@4k | +133.7% agg / +135.9% per-slot, acc 0.952 | MEASURED verdict-grade (QUIET) | results/ngram-product/README.md campaign N |
| W4 @32k/64k/96k np2 | +11.63 / +34.84 / +53.88% | MEASURED verdict-grade (QUIET) | results/sparse-fa-w4-ext/README.md campaign table |
| W4 @140k x1 | +149.84% | MEASURED verdict-grade (QUIET) | results/w4-remaining-cells/README.md R140_1B |
| batch capacity single->4 | +8.6% (plateau np4) | MEASURED (#77-era, cited) | results/sparse-fa-w4-ext/README.md stacking section |
| ngram code/echo (np1) | +251.57%/+311.1%, acc 1.000 | MEASURED verdict-grade (QUIET) | results/ngram-product/README.md campaign S |
| ngram style-following (np1) | +30.53%, acc 0.649 | MEASURED verdict-grade (QUIET) | same (P4 class) |
| KV q8_0 / q4_0 | capacity +50% / 1.5x ceiling; decode-neutral | MEASURED verdict-grade (QUIET) | results/kv-quant/ + results/kv-q4/README.md |
| np2@32k spec aggregate | -1.18% NEUTRAL (prefill-bound) | MEASURED verdict-grade (QUIET) | results/ngram-product/README.md campaign N |
| agentic long-ctx (L proxy) | 32k -0.3%/+4.8%; 96k +11.1%; 140k -9.8% | MEASURED REPORT-ONLY (w0 39.70 < 40) | results/ngram-product/README.md campaign L |
| persistent MoE op at B>1 | UNKNOWN (proto 1.81x in-graph, DEGRADED window) | DESIGN-STAGE | results/persistent-kernel-proto/ + results/persistent-engine-core/ |
| composite stock->all-on (single-stream) | +8.7% (44.43 t/s, BELOW-50) | MEASURED verdict-grade (QUIET) | results/campaign-allover/README.md §2.3-2.4 |

## 3. Measurement plan for the follow-up verdict-grade lane

The follow-up lane is a HOST GPU measurement lane (this design lane is
off-host). This section is its brief skeleton: the arm matrix, the
pre-registered gate discipline, the KPI design, the determinism checks, the
host-sharing ps-checks, and the probe/stack conventions. It is written as a
PRE-REGISTRATION-shaped plan (the lane commits its own PRE-REGISTRATION.md
BEFORE any data, per the recorded ceremony - results/ngram-product/
PRE-REGISTRATION.md header). Every gate below cites the record that owns it.

### 3.1 Arm matrix (A/B cells: spec on/off x np x ctx tier x KV tier)

The matrix is the §1.3 geometry grid restricted to SERVICABLE cells, with the
A/B axis = spec {off, on} and the knob axes = np x ctx x KV. Each servable
geometry carries a ctrl arm (the batch baseline) and the treat arms; the
measured-prior column is the REFERENCE band (same-window rule §3.2 - the
verdict is computed from THIS campaign's own ctrl arms, not the prior).
"P" = measured prior exists (re-verify + cross-era check); "T" = TARGET
(new cell, the phase's measurement job).

| geometry (np x per-slot ctx, KV) | ctrl (batch baseline) | spec-on treat | persistent-op treat | W4-isolate | prior / status |
|---|---|---|---|---|---|
| np1 x 4k-8k, f16 | np1 no-spec | def preset (the +251% class re-anchor) | - | - | P (results/ngram-product/README.md campaign S np1 cells) |
| np2 x 4k, f16 | np2 no-spec | def preset (the +133.7% stacking cell) | - | - | P (campaign N np2@4k) - re-verify cross-era |
| np2 x 32k, f16 | np2 no-spec | def preset (the prefill-bound collision cell) | - | GGML_SYCL_SPARSE_FA=0 (the -0.62% isolate + SCHED_DEBUG=2 census) | P (campaign N np2@32k) - re-verify + census |
| np2 x 64k, f16 | np2 no-spec | def preset | - | - | T (the W4 +34.84% cell's spec interaction) |
| np2 x 96k, f16 | np2 no-spec | def preset | - | - | T (the W4 +53.88% cell's spec interaction) |
| np2 x 140k, q8_0 | np2 no-spec | per-class (DEFER default) | - | - | T (the q8_0-reopened 140k x2 cell) |
| np4 x 32k, f16 | np4 no-spec | per-class | - | - | T (the +8.6% batch-capacity cell's spec interaction) |
| np4 x 96k, q4_0 | np4 no-spec | per-class | - | - | T (the q4_0 ceiling cell 393,216) |
| np8 x 32k, q8_0 | np8 no-spec | per-class | - | - | T (the q8_0-reopened np8 cell 262,144) |
| np8 x 8k, f16 | np8 no-spec | per-class | - | - | T (the 8k gather-tax class at np8) |
| np1 x 140k, f16 | np1 no-spec | DEFER (acceptance-gated) | - | - | P (the W4 +149.84% cell; spec DEFER per campaign L) |
| np2 decode geometry (any servable ctx) | GGML_MOE_PERSISTENT=0 | - | GGML_MOE_PERSISTENT=1 (the §1.2 B>1 re-evaluation) | - | T (the persistent-op B>1 cell; DESIGN-STAGE band) |

Matrix rules:

- **A/B discipline**: every treat arm is read against its OWN geometry's ctrl
  arm in the SAME window (the same-window rule, §3.2). Cross-geometry
  extrapolation is forbidden (the no-extrapolation-beyond-the-frontier rule,
  results/sparse-fa-w4-ext/README.md conversion-band section).
- **The persistent-op cell is gated on firing verification** (§1.2 item 2):
  a census / SCHED_DEBUG stamp proving `GGML_OP_MOE_PERSISTENT` emits under
  the multi-sequence batch decode BEFORE the A/B ratio is trusted. Without
  the firing stamp the cell is REPORT-ONLY (the N-campaign's -0.62% isolate
  ambiguity class).
- **The W4-isolate cell carries the census instrument**: the SCHED_DEBUG=2
  census re-run (the named follow-up from campaign N structural finding 4),
  long-census (n_predict=64) or stamp the class REPORT-ONLY (the short-census
  artifact class, docs/PRODUCT-CONSOLIDATION-20261216.md §3 known-issue #8).
- **Scope-reduction ladder** (pre-registered, drop from the top if the
  time-box bites - the ngram precedent): drop T cells in priority order
  (np8 first, then np4 x 96k q4_0, then np2 x 140k q8_0), NEVER the re-anchor
  cells (np1 4k-8k spec, np2@4k stacking, np2@32k W4/census) or the
  persistent-op cell (the phase's headline new measurement). Every dropped
  cell gets an honest close.

### 3.2 Pre-registered gate discipline

The lane commits a PRE-REGISTRATION.md BEFORE any data (the recorded
ceremony; any post-data rule change is a NEW commit citing the reason, never
an edit - results/ngram-product/PRE-REGISTRATION.md header). The gates:

- **Flip gate** (results/ngram-product/PRE-REGISTRATION.md §4): RECOMMEND-ON
  iff **all-rep ratio >= +3% AND min-excl >= +3% AND verdict-grade** (QUIET
  per-arm stamps, w0 gate PASS, control gates PASS). Below bar => NEUTRAL
  (report the band); negative or collapse => OFF guidance. min-excl = the
  one-at-a-time ctrl-exclusion leg. Verdict quantity = all-rep mean across
  mirrored passes; the steady set (reps 2-3) is reported separately as the
  warm number (rep 1 carries the JIT dip in BOTH arms).
- **The w0 control anchor** (results/ngram-product/PRE-REGISTRATION.md §3;
  results/campaign-allover/README.md §2 bench convention): a w0-class control
  arm per window, `llama-bench -ngl 99 -fa 1 -p 512 -n 128 -r 3`, **tg-class
  - the SAME metric class as the campaign anchor** (the anchor is tg128 rate;
  a pp-class anchor silently shifts the gate, the recorded rule). Floor:
  **tg128 >= 40 t/s** (the W0_FLOOR; quiet control class 42-45; cross-check
  vs the 45.16+/-0.08 f16-avx2 baseline). **w0 < 40 => REPORT-ONLY cap** (the
  L-campaign precedent: w0 39.70 < 40 fired the rule as written, no launder  
  results/ngram-product/README.md campaign L).
- **Window classes** (results/ngram-product/PRE-REGISTRATION.md §1; the
  bf16-gemv pattern): probe command
  `/usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum
  >/dev/null"` (elapsed seconds). Bands: **QUIET <=6.2s, MARGINAL <=12s, else
  DEGRADED**. Verdict-grade product claims require QUIET per-arm stamps with
  ZERO band excursions; MARGINAL/DEGRADED arms are reported with their honest
  class and cap the claim at REPORT-ONLY for that leg.
- **Per-arm class stamps = CAMPAIGN TRUTH** (results/ngram-product/
  PRE-REGISTRATION.md §1): every arm carries 3 pre + 2 post probes; QUIET arm
  = all 5 readings <=6.2s; MARGINAL = all <=12s; else DEGRADED. Acquisition
  stamps (window_class.txt) are NOT campaign truth - per-arm stamps are (the
  recorded mid-campaign-degradation rule).
- **Window acquisition + deadline** (results/ngram-product/
  PRE-REGISTRATION.md §2): poll the probe at ~30s cadence until **2
  CONSECUTIVE** readings <=6.2s with sibling clear (the W2-amend pattern; the
  12-consecutive is the stricter precedent). Deadline: acquisition start +
  **180 min**; on deadline PROCEED with the best available window (lowest
  probe class achieved) and stamp its class HONESTLY (never launder, never
  hide); if the best available is DEGRADED the campaign still runs (ratio-
  class evidence) but every product claim caps at REPORT-ONLY until a QUIET
  window exists.
- **Control gates per leg** (results/ngram-product/PRE-REGISTRATION.md §3):
  ctrl arm t/s >= 15 (GATE_TPS) AND rep-to-rep drift <= 10% (the rep-1 JIT/
  warmup dip spread class).
- **Violator re-run budget** (results/ngram-product/PRE-REGISTRATION.md §3):
  ONE pre-registered re-run per violator arm (suffix -b2, replaces its base in
  the final set), max 2 re-runs per campaign; a standing violation => **rc=3,
  never laundered**.
- **Honest DEFER path** (exit codes, results/ngram-product/
  PRE-REGISTRATION.md §2): **0 = ran; 2 = DEFERRED; 3 = band violation
  (standing, after the pre-registered re-run); 4 = device-suspect**. A DEFER
  is a VALID stamped outcome - DEFERRED runs are committed as valid records
  with their report-only numbers, never dropped (the campaign-allover §4
  precedent: the two DEFERRED runs are committed as valid records).
- **Same-window rule** (results/ngram-product/PRE-REGISTRATION.md §5):
  same-window A/B ratios ONLY; the merged records' numbers are the REFERENCE
  band; cross-era absolutes are never mixed; where two eras disagree, the
  disagreement is recorded, not averaged.
- **Verdict-grade vs REPORT-ONLY** (results/ngram-product/PRE-REGISTRATION.md
  §1): verdict-grade product claims require QUIET per-arm stamps with ZERO
  band excursions + w0 gate PASS + control gates PASS; anything less caps the
  leg at REPORT-ONLY (the L-campaign class). The cap is stamped per leg, not
  per campaign.

### 3.3 KPI design (prefill/decode SEPARATION - the lane A lesson)

The single most important measurement-design carryover from lane A
(results/ngram-product/serving-profile-design.md §5 KPI design + README
campaign N structural finding 1): **at long ctx the wall-based aggregate is
PREFILL-bound (~104s/rep at 2x31.8k) and slot rates are BIMODAL (a ~2.7 t/s
floor slot dominates the wall) - a decode-side lever (spec) reads NEUTRAL on
the aggregate regardless of its real effect** (measured: fast-slot +28% from
spec while the aggregate stayed -1.18%). The batch phase's KPI design MUST
therefore:

- **Separate prefill from decode** in every reported quantity: pp-class rate
  (prompt processing) and tg-class rate (decode) are reported SEPARATELY,
  never folded into one wall-based aggregate that masks the decode signal.
- **Report per-slot rates**, not just the aggregate: the bimodal slot-floor
  (~2.7 t/s at 32k np2, an np2 concurrency artifact - np1@32k decodes 33-37
  t/s) must not be read as a decode regression; the fast-slot decode signal
  (+28% from spec) is the decode-side truth the aggregate hides.
- **Stamp the prefill/decode split per arm** (the cold/warm + prefill/decode
  stamping discipline - the wall-file + gen-JSON convention of the ngram
  campaign scripts, results/ngram-product/serving-profile-design.md §5).
- **The aggregate is a SECONDARY quantity** at long ctx (prefill-bound there);
  the PRIMARY verdict quantity at long ctx is the decode-side (tg-class) rate +
  acceptance, with the aggregate reported as the serving-throughput context.
  At bounded ctx (4k class) the aggregate IS the decode-bound verdict (the
  +133.7% stacking cell).

### 3.4 Determinism identity checks (tokens_sha across knob states)

- **The identity contract**: tokens_sha identity across knob states is the W3
  identity the W4 records hold in EVERY measured cell (e1fa852d239a86bf on all
  rate arms + cen 4f1439e9a8220728 = the #90 Z1/Z2 value; #89 ADOPT-VERIFIED
  7/7 hard gates incl. determinism identity A4=A5=A6 + on-vs-off 100% token
  match, results/sparse-fa-w4-ext/README.md campaign section +
  results/sparse-fa-w4-adopt/). The batch phase re-runs this: tokens_sha across
  spec on/off, W4 on/off, KV tier, and persistent-op on/off at each geometry.
- **The knife-edge caveat (stamped, not laundered)**: the 140k greedy stream is
  knife-edge across runs - all 4 arm shas distinct at R140_1B (noisy-gate class
  #82 WI-3; "the RATE is the stable quantity", results/w4-remaining-cells/
  README.md R140_1B row). So: tokens_sha identity is the gate where the
  geometry is deterministic (the <=96k class); the 140k-class arms carry the
  noisy-gate caveat - the RATE comparison is the gate, the sha is recorded not
  gated. The lane stamps which class each cell is in.
- **The determinism-probe discipline**: determinism probes are lottery tickets
  on this stack - never close a causal verdict on a single run;
  intermittent-class claims need n>=2-3 repeated sessions per build state
  (docs/SERVING.md §6.1). The MTP-OFF contract is the determinism-sensitive
  serving cell (docs/SERVING.md §6.1); the batch profiles keep it.

### 3.5 Host-sharing sibling ps-checks (the chunker workstream)

The host is SHARED with the chunker workstream since 2026-12-15 (user
directive; docs/ROADMAP-20261216.md §F; docs/PRODUCT-CONSOLIDATION-
20261216.md §3 known-issue #4). The sibling ps-check discipline MUST cover
the OTHER project's runtime signatures:

- **docker/wine/qemu bracket patterns**: the ps-check must bracket BOTH the
  arc-infer patterns AND the chunker workstream's runtime signatures (docker/
  wine/qemu) - guest-visible load gets misattributed to host-neighbor when
  only arc-infer patterns are checked (PRODUCT-CONSOLIDATION §3 known-issue
  #4). The live example: the campaign-allover run-2 blips were the chunker
  workstream's host activity, absorbed as DEFERRED by the gate
  (results/campaign-allover/README.md §1 window timeline).
- **Three-way probe attribution** (chunker-native-toolchain / host-neighbor /
  clean) per the bf16-gemv lane protocol (PRODUCT-CONSOLIDATION §3 known-
  issue #4; results/bf16-gemv-pr34671/README.md host-state section).
- **Sibling stamps per arm, not auto-voiding**: the kv-q4 lane's sibling mesh
  (kernel-lab fp16/fp16m lanes + arch-gate) was stamped per arm, overlap
  recorded, not auto-voiding (results/kv-q4/README.md window section) - the
  batch lane stamps sibling state per arm and takes ratios within-sibling where
  contention compresses absolutes.
- **SIGSTOP/window-securing pauses** are a recorded tool (the kv-q4 lane's two
  SIGSTOP events, CONT'd manually - results/kv-q4/README.md window section);
  the batch lane may use them but stamps them.

### 3.6 Probe-battery + stack-stamp conventions

- **Probe battery**: the canonical sha256-1GB probe (results/ngram-product/
  PRE-REGISTRATION.md §1): `/usr/bin/time -f "%e" bash -c "head -c 1G
  /dev/urandom | sha256sum >/dev/null"` (elapsed seconds). The probe-gated
  window-acquisition pattern the records stamp (the sha256-1GB probe
  discipline; scripts/run_baseline.sh + the campaign drivers).
- **Stack stamp automatic**: scripts/run_baseline.sh stamps automatically
  (the STAMP line: backend / llama.cpp pin / compute-runtime / level-zero /
  kernel / host / date / icd - scripts/run_baseline.sh + docs/BASELINE.md).
  The batch lane's per-campaign stack.txt carries the full inventory: tree
  head/branch, binary + LIB shas, model sha, request body, prompt/config
  inventory, gates, RAM event, power-cap state, preflight result (the
  ngram-campaign stack.txt convention, results/ngram-product/README.md stack
  pin section).
- **Trivial-kernel preflight (the wedge-class trap)**: after the build
  resolves, RUN a trivial kernel (real model, short generation) before any
  measurement - binding + enumeration prove the device ALIVE, not that kernels
  EXECUTE (the recorded wedge-class trap; post-reboot + post-idle is exactly
  the TIMEOUT-wedge risk class; results/ngram-product/PRE-REGISTRATION.md §0).
  The preflight is the ladder's last rung.
- **Device-suspect path (rc=4)**: the GPU wedge class (PCI config 0xFF /
  "unknown header type 7f", Level Zero abort, MMIO reads 0xffffffff = device
  unresponsive; the kv-q4 lane's ~10:17Z wedge required a Proxmox host-side
  QEMU power cycle - results/kv-q4/README.md window section). The batch lane
  stamps device-suspect honestly (rc=4) and does not launder a wedged arm as
  a verdict; wedge recovery is a host-ops lever (user-owned).
- **Fresh OUT= per run + fresh-run guard**: the campaign-allover §7 Phase 4
  pattern (fresh OUT= per run protects the evidence trees; the deferred
  records are committed, never overwritten - results/campaign-allover/README.md
  §7).

### 3.7 Verdict classes + report structure

- **Verdict quantity** = all-rep mean across mirrored passes; the steady set
  (reps 2-3) is the warm number; cold = rep 1 (the warm-map stamping
  discipline, results/ngram-product/PRE-REGISTRATION.md §4).
- **Verdict classes**: VERDICT-GRADE-POSITIVE / -NEUTRAL / -NEGATIVE (QUIET
  per-arm stamps + w0 PASS + control gates PASS); REPORT-ONLY (capped - w0 <
  40, or MARGINAL/DEGRADED arms, or missing firing/census stamps); DEFERRED
  (rc=2/3 - a valid stamped outcome, committed with report-only numbers).
- **Report structure** (the record convention): README (verdicts + conversion
  band + stacking ledger) + PRE-REGISTRATION.md (decision rules, committed
  BEFORE data) + index.csv (per-arm aggregate) + raw/{campaign}/ (one file per
  arm: server logs, gen JSONs with draft_n/draft_n_accepted, wall files, prompt
  files + tokcounts, probes, progress, stack, window class, w0) - the
  results/ngram-product/ record structure, which the batch lane mirrors.
- **The honest-close rule**: every unmeasured or dropped cell gets an honest
  close (the recorded discipline - no extrapolation beyond the frontier; the
  scope-reduction ladder's dropped cells are closed honestly, §3.1).

## 4. Open risks + unknowns

Stated honestly (the design-lane brief rule: the band is honestly unknown
until measured; the evidence levels are stamped, not laundered).

1. **The conversion band is honestly unknown until measured** (roadmap §C:
   "band honestly unknown until then"). The phase's E2E expectation is the
   MEASURED stacking ledger (§2.4) - but the TARGET cells (§3.1: np2@64k/96k
   spec interactions, np4/np8 batch cells, the deep-KV cells) have NO band
   yet. Their measurement is the follow-up lane's job; until then the design
   states the ledger, not a projection.
2. **The persistent-MoE-op-at-B>1 evidence is DESIGN-STAGE / proto-level
   only** (§1.2). Concretely: the proto's 1.81x/1.83x was a DEGRADED-window
   lab measurement (probes 7.82/7.42/6.76/6.82/6.91 s vs the 6.2 s bar) against
   the LAB's WEAKER per-call baseline (split_emul router + f32-dequant expert,
   ~30-78 GB/s class); the QUIET re-stamp condition was never executed; the
   production core's B=1 NO-GO (-5.7%...-6.7%) showed dispatch elimination eaten
   by device-time overhead against the F-EP2-optimized anchor; and whether the
   op EMITS under a multi-sequence batch decode is unverified (emission gate =
   decode B=1 + w_scale in {0,1}). The B>1 amortization argument is structural
   reasoning, not measurement. The dequant/arithmetic tax remains the ceiling
   (raw-load 217 GB/s vs the ~30-40 GB/s expert path). The op ships default-OFF
   and its B>1 band is measured (or honestly closed) by the §3 cell.
3. **Prefill-bound geometry is the measured collision class.** At 32k np2 the
   aggregate is prefill-bound (~104s/rep - 2x31.8k prompt processing); a
   decode-side lever cannot win there regardless of effect (§2.3 item 1).
   Prefill-side levers (chunked prefill, pp-side batching) are NOT in the
   phase's measured inventory - this design RECORDS the collision, it does not
   fix it. Fixing it is a separate (unmeasured) lever class.
4. **Acceptance decays with context length** (0.952 @4k -> 0.454 @32k; the
   L-proxy pooled 0.25-0.47) - the verify-batch win tracks the workload's
   repetitiveness STRUCTURE and does NOT auto-transfer to long context
   (§2.3 item 3). The real-trace agentic measurement (~100k-token session) is
   the named follow-up instrument; the proxy UNDER-estimates the real class
   (label stamped). Until it runs, the agentic class is DEFER, not a win.
5. **Cold first-request is negative at every size** (-6.0%/-8.2%/-8.5%/
   -19.4%; the cold map drafts at 1-10% acceptance = pure verify overhead  
   §2.3 item 4). Spec profiles need warm-map disclosure; the first-request
   serving rate is the honest number, never the warm-rep rate.
6. **The 140k overhead flip** (treo -9.8% NEGATIVE - verify batches at 140k
   cost more than ~47%-acceptance drafts save; §2.3 item 5). The long-ctx spec
   class has a measured negative ceiling at 140k.
7. **The W4 runtime-firing verification gap at np2@32k** (source-verified gate
   chain, runtime firing NOT verified; the -0.62% isolate is ambiguous between
   "below firing trigger" and "absorbed by the slot-floor dominance" - §2.3
   item 6). The SCHED_DEBUG=2 census re-run is the named follow-up instrument;
   until it runs, the W4 isolate at that geometry is stamped honestly.
8. **q4_0 long-ctx PPL is unmeasured** (RAM-bound; the 140k-context KV needs
   tens of GB; PPL32K rc=124 timeouts / PPL140K rc=134 bad_alloc on the 9.4G
   guest - results/kv-q4/README.md §(c)). The early greedy divergence at 22k
   ctx (char 1269) is recorded (expected class for quantized KV at depth; PPL
   below quantifies it). The q4_0 capacity tier ships with this caveat; the
   long-ctx PPL pass needs a bigger-RAM machine.
9. **The slot-floor KPI risk.** If the measurement lane hits the ~2.7 t/s
   concurrency artifact at a batch geometry, per-slot KPIs must separate it
   from a decode regression (the np1 reference arm is required - §3.3). A
   KPI-design miss here would misread a concurrency artifact as a throughput
   loss.
10. **Determinism is a probe discipline, not a guarantee.** MTP-OFF is the
    determinism-sensitive serving cell; the stock intermittent class (fp/race  
    PASS 3/3 then DIVERGED 3/3 ten minutes later under the same protocol)
    means determinism probes are lottery tickets (n>=2-3 repeated sessions per
    build state - docs/SERVING.md §6.1). The 140k greedy stream is knife-edge
    (rate is the gate, sha recorded not gated - §3.4).
11. **Host-sharing with the chunker workstream** (since 2026-12-15; sibling
    ps-checks must cover docker/wine/qemu patterns - §3.5). Guest-visible load
    gets misattributed to host-neighbor when only arc-infer patterns are
    checked; the gate absorbs blips as DEFERRED (the campaign-allover run-2
    precedent).
12. **Guest-RAM wall (partial).** The 2026-12-16 event (9.4G -> 16G) RELAXED
    the page-cache-churn blocker, but 26.7G-class loads still exceed 16G guest
    RAM; long-ctx PPL + full-split passes remain RAM-bound (docs/PRODUCT-
    CONSOLIDATION-20261216.md §3 known-issue #2). The batch geometries fit
    (the KV budget is device-side), but the measurement lane's PPL/quality
    arms at long ctx stay RAM-bound.
13. **BIOS PL1 persistence verify-pending** (the 03:50Z guest reboot may have
    reverted the 15W runtime value; BIOS is 12W/128s until the user sets it  
    docs/ROADMAP-20261216.md §F). Host-lever, user-owned; the phase does not
    act on it, but a reverted PL1 would depress absolute rates (the w0 gate
    catches it: w0 < 40 => REPORT-ONLY cap).
14. **Era / window drift.** Absolutes are era-dependent (the campaign-allover
    §2.4 era note: tonight's stock absolutes sit ABOVE the 12-08 quiet-band);
    the verdict-grade quantities are the same-window A/B RATIOS. Cross-era
    comparisons are recorded, not averaged (§3.2 same-window rule).
15. **The disk / HF-archive decision is parked** (43G free, 92% used; the
    113.6G HF source is the archive candidate - docs/ROADMAP-20261216.md §F).
    Not a batch-phase blocker, but a host-state risk the phase inherits.

## 5. What ships if ratified

This lane is DESIGN ONLY (the memo is the deliverable - no profile YAMLs, no
script edits, no engine changes ship from it). The ratification items below
gate the implementation + measurement lanes. What ships AFTER ratification:

1. **Profile YAMLs** per the docs/SERVING.md §3-4 config-as-data pattern (the
   profile is the only launch surface; `scripts/data/serving_profiles/*.yaml`
   + `scripts/serving_config.py` strict schema + policy rules with citations +
   `scripts/serving_dev.sh`): the serve-batch family of §1.4 as new profile
   files  
   - `serve-batch-echo` (np2 x 4k-per-slot, spec def ON, f16) - the
     decode-bound stacking class;
   - `serve-batch-long` (np2 x 32k/64k/96k-per-slot, spec per-class, f16)  
     the W4 batch-win class;
   - `serve-batch-140k` (np1 x 140k, spec DEFER, f16 or q8_0) - the W4
     long-context class;
   - `serve-batch-deep` (np2 x 140k q8_0 / np4 x 96k q4_0) - the capacity
     tier;
   - `serve-batch-wide` (np4-8 x 8k, f16) - the batch-capacity class.
   Each carries the env allowlist with per-knob status fields (docs/SERVING.md
   §7) + the **ctx-split-explicit field** (§1.3 - the highest-value schema
   addition: per-slot ctx explicit or the np x per-slot product validated at
   build time) + ports 8123+ (the implementation lane assigns).
2. **Operator-doc rows** (the §2 outline of docs/PRODUCT-CONSOLIDATION-
   20261216.md): knob-semantics table additions (the `GGML_MOE_PERSISTENT`
   opt-in status row + the batch-family geometry rows); the capacity map
   (the §1.3 geometry grid, honest closes included); the performance map (the
   §2 stacking ledger against the anchor); the known-issues ledger (the batch-
   phase view of the §1.3 closes + the §4 risks).
3. **The measurement-lane brief skeleton** = §3 of this memo (arm matrix +
   gate discipline + KPI design + determinism checks + sibling ps-checks +
   probe/stack conventions + verdict classes). The follow-up verdict-grade
   lane commits its OWN PRE-REGISTRATION.md BEFORE any data (the recorded
   ceremony) against this brief.
4. **Guardrail-rule additions** (the serving-profile-design.md §4 rule-table
   additions, lane A's): `spec/warm-map-disclosure` (WARN),
   `spec/json-collapse-note` (WARN), `spec/first-request-stamp` (WARN),
   `spec/long-ctx-budget` (ERROR beyond frontier - with the np factor),
   `spec/moe-draft-length` (INFO); PLUS the batch-family rules this memo
   adds: the KPI prefill/decode-separation rule (§3.3) and the ctx-split-
   explicit validation rule (§1.3).
5. **The ratification items for the user** (numbered; answer in terse codes,
   the decision-ask convention - docs/PRODUCT-CONSOLIDATION-20261216.md §7.2
   style):
   - (1) Ratify the serve-batch profile family + geometry grid (§1.3-1.4)?
   - (2) Adopt q8_0 as the KV default for the batch profiles (the kv-quant
     RECOMMEND-ON; decode-neutral, PPL-lossless, +50% servable KV, reopens
     140k x2)? **Rec: yes** (results/kv-quant/README.md Recommendation).
   - (3) Dispatch the §3 measurement lane after ratification (the verdict-
     grade lane that fills the TARGET cells + the persistent-op B>1 cell)?
   - (4) Include the persistent-MoE-op B>1 re-evaluation in the measurement
     lane, or defer it (the op ships default-OFF either way)?
   - (5) The ngram default-flip decision (lane A's gate output is per-class
     RECOMMEND-ON/OFF/DEFER guidance; the default-flip is parent/user-owned  
     results/ngram-product/README.md provenance: "the parent/user decides any
     default-flip").
6. **What does NOT ship from this lane** (the design-lane boundary): no
   profile YAMLs, no script/YAML edits, no engine patches, no host commands
   (this is an off-host design lane - zero ssh/GPU). The memo + the PLAN.md
   OUTCOME entry + the PR are the deliverable; implementation rides the
   ratification lanes.

**The ratification chain.** This memo (lane C design of record) -> user/
parent ratifies §5.5 -> (a) the implementation lane writes the serve-batch
profile YAMLs + the ctx-split-explicit schema field + the guardrail rules,
(b) the measurement lane runs the §3 brief against a fresh PRE-REGISTRATION,
(c) the verdict-grade record lands, and (d) the phase's honest band becomes
the MEASURED ledger (replacing §2.4's "unknown until measured" for the TARGET
cells). The governing law is carried throughout: every shipped claim is a
measured same-window A/B ratio, never a lab ceiling.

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