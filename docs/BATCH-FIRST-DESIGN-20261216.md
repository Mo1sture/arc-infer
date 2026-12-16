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

(THIS SECTION - the serve-batch profile family on the frozen knob matrix;
the parked persistent MoE op's role at B>1; the geometry grid against the
measured capacity map; ctx-split semantics arithmetic.)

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