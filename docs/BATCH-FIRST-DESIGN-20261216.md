# BATCH-FIRST-DESIGN-20261216 — batch-first serving phase design of record

Status: DRAFT design memo (DESIGN artifact — it proposes; implementation +
measurement lanes follow user/parent ratification). Lane C of
docs/ROADMAP-20261216.md §C ("batch-first serving phase — the next major
phase"), dispatched 2026-12-16 13:5xZ (docs/PLAN.md decision log, "LANE C
DISPATCHED" entry). Off-host design lane (zero ssh/GPU/host commands); every
quantitative claim cites its committed record (file + section). Not
implementation: no profile/script/doc edits ship from this lane — the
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

(THIS SECTION — purpose of the memo; citation discipline; the governing law
restated as the phase's selection rule; the honest-band rule.)

## 1. Batch-first config design

(THIS SECTION — the serve-batch profile family on the frozen knob matrix;
the parked persistent MoE op's role at B>1; the geometry grid against the
measured capacity map; ctx-split semantics arithmetic.)

## 2. Stacking ledger vs the redefined exit anchor

(THIS SECTION — every measured component + band; what stacks additively per
lane A's N answer; what collides; the honest conversion band the design must
carry; what the phase cannot achieve alone.)

## 3. Measurement plan for the follow-up verdict-grade lane

(THIS SECTION — arm matrix; pre-registered gate discipline; KPI design with
prefill/decode separation; determinism identity checks; sibling ps-checks;
probe-battery + stack-stamp conventions; honest DEFER path.)

## 4. Open risks + unknowns

(THIS SECTION — stated honestly.)

## 5. What ships if ratified

(THIS SECTION — implementation surface: profile YAMLs, operator-doc rows,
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