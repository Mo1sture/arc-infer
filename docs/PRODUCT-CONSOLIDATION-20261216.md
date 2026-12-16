# PRODUCT-CONSOLIDATION-20261216 — productization/release design of record

Status: DRAFT design memo (DESIGN artifact — it proposes; implementation lanes
follow user ratification). Lane D of docs/ROADMAP-20261216.md §D, dispatched
2026-12-16 03:5xZ (docs/PLAN.md decision log, "ROADMAP STEERING DECISIONS"
entry, item 4). Off-host lane; every quantitative claim cites its committed
record (file + section). Not implementation: no profile/script/doc edits ship
from this lane — the ratification items in §7 gate them.

Companion records read for this memo (the citation base):
docs/ROADMAP-20261216.md, docs/SERVING.md, docs/ENGINE-SLICE.md, docs/MODEL.md,
docs/QUANT-CO-DESIGN.md, docs/UPSTREAM-BF16-GEMV-GATE.md, docs/BASELINE.md,
results/2026-12-12-host-tuning-baseline/, results/sparse-fa-w4-ext/,
results/sparse-fa-w4-master-flip/, results/w4-remaining-cells/,
results/ngram-spec/, results/campaign-allover/, results/mtp-posture-memo/,
results/kv-quant/, results/kv-q4/, results/bf16-gemv-pr34671/,
results/int2-e2e/, results/fe-p2-e2e-r5/, results/fp16-packed-2bit/,
results/converter-quality-axis/.

## 0. Purpose, citation discipline, governing law

## 1. Frozen serving-profile proposal (knob matrix)

## 2. Operator-doc outline

### 2.1 Knob semantics table (what fires vs what selects a variant)

### 2.2 Determinism contract

### 2.3 Capacity map (servable KV frontier + memory walls)

### 2.4 Performance map (baseline + win bands + tok/J)

## 3. Known-issues ledger

## 4. Exit-anchor achievement statement

## 5. Install/packaging proposal

## 6. Public-narrative proposal

## 7. Release checklist + open decisions for the user
