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