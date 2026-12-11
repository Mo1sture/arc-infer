# sparse-fa-serving — batch-serving regime measurement of sparse FA (W4/W5 lane)

**Lane**: batch-serving sparse FA (the "unmeasured long-context prize") — PLAN.md
continuation-queue item (7): "W4/W5 batch-serving sparse FA (design results/
sparse-fa-design/)". Slot 1 of cap-2 re-dispatch (previous attempt died to a
model repetition loop after read-only exploration; this worktree was verified
untouched at master 8ef0dcb before re-dispatch).

**Date opened**: 2026-12-10 (branch `sparse-fa/batch-serving` off master `8ef0dcb`).
**Owner**: sole host-GPU owner (F1-retry lane closed DEFERRED rc=2, PR #74;
chunker suspended off gpu-host by user directive ~02:2xZ 2026-12-11 —
co-tenancy WATCH still stamped per arm, not auto-voiding).

## Deliverables (from the dispatch brief)

- (a) **Batch-serving measurement**: does sparse FA win where concurrent KV
  reads contend? At whatever window grade is honestly earned.
- (b) **W4 re-open gate verdict**: does the mask path matter in the
  batch-serving regime after W1-W3? (docs/SPARSE-FA.md:292-301 — "re-open
  only if long-ctx serving shows the mask path matters after W1-W3".)
- (c) **W5 coordination assessment**: indexer bf16 GEMV dispatch gap
  (SPARSE-FA.md:303-317, R11) — cite + upstream state; NO upstream actions.
- (d) **Measurement plan + pre-registration** (deliverable even if no window
  ever arrives): serving-mode regime, ctx ladder w/ per-arm ctx stamps (R9:
  sparse path INERT below n_kv 5120), same-window knob A/B
  (GGML_SYCL_SPARSE_FA states), variance-aware thresholds, abort/re-run
  rules, save points, pit-check, outer-bound timestamps, honest DEFER.

## Cited design-of-record (never re-derived)

- `docs/SPARSE-FA.md` — architecture, W1-W5 definitions, parity contract,
  risks R1-R12, §9 plain-English, §10 implementation status.
- `results/sparse-fa-design/README.md` — gap-census record.
- `results/kernel-sparsefa-impl/README.md` — W1-W3 landed results:
  - W1 ctx-ladder **NEUTRAL** (single-stream decode is NOT KV-bandwidth-bound;
    0-2%; batch-serving win explicitly left UNMEASURED = this lane).
  - W2 SYCL TOP_K_MASK **+4.66% tg128 VERDICT-GRADE** (quiet-window
    amendment; census −220 nodes/token verified; the +15.7% degraded quote
    is void as a product number).
  - W3 determinism compaction **6/6 token-sha + 91/91 contract**.
- `results/2026-12-11-new-era-baseline/` + `results/fe-p2-design/IMPL-LOG.md`
  D12/D13 — window/era discipline; host rebooted 2026-12-11 ~01:25:14Z with
  CPU-affinity restructure = ERA BOUNDARY (bands/rules unchanged, absolute
  rates not comparable across it; stamp it).
- `docs/SERVING.md` + `scripts/eval_harness.py` + `scripts/serving_dev.sh` —
  serving-mode regime, slot-state contract (action = QUERY param).

## Record structure (grows in small commits)

| file | content | status |
|---|---|---|
| `README.md` | this index + final verdict summary | SKELETON |
| `IMPL-LOG.md` | D-numbered decision log (pre-registration first) | D0+D1 landed |
| `PLAN.md` | measurement plan + pre-registered decision rules | **D1 PRE-REGISTERED (frozen)** |
| `W5-ASSESSMENT.md` | W5 coordination assessment (deliverable c) | LANDED (citations verified live) |
| `raw/` | raw evidence per arm/run (OUT-dir discipline) | EMPTY (pitcheck running) |

Instruments (this branch, `scripts/`): `sparse_fa_batch_serving.sh`
(phases pitcheck/census/campaign/verdict) + `sparse_fa_batch_client.py`
(N concurrent clients + concurrency_ratio) + `sparse_fa_batch_verdict.py`
(frozen D1 verdict rules + W4 gate table + fixture dry-run; dry-run PASS
pre-launch per the pit-check rule).

## Era stamp (applies to every number this lane produces)

Post-2026-12-11T01:25:14Z reboot + CPU-affinity restructure = **ERA B**.
New-era idle floor 6.5-8.5s (sha256-1GB); QUIET bar ≤6.2s (2 consecutive);
MARGINAL ≤8.7; dips stochastic + time-clustering (one lane 3 dips/46min,
another 0 dips/90min). F1-retry precedent: 81 probes / 90-min horizon / 0
dips is a real outcome (rc=2 DEFER honest close).