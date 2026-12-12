# W4-EXT frontier math — feasible (ctx, np) map PREDICTION (committed BEFORE measurement)

Pre-registration artifact: the KV-memory math below is committed BEFORE any
sweep data arrives (mission clause (a): "Commit the frontier map BEFORE
measurement"). The empirical sweep (`scripts/w4ext_frontier.sh`) decides;
this document is the prediction it tests. Infeasible/uncertain cells are
recorded honestly either way — the product question is what the engine can
actually serve.

## 1. Per-token KV cost (band, two independent anchors)

- **Architecture estimate** (docs/MODEL.md): 11 full-attention layers
  (full_attention_interval=4 over 41 blocks), GQA 16 q / **2 kv heads**,
  head_dim 256 (key_length = value_length = 256), f16 KV (no -ctk/-ctv in
  the server pattern):
  11 layers x 2 (K,V) x 2 heads x 256 dim x 2 B = **22,528 B = 22.0 KiB/token**.
- **Measured anchor** (results/kernel-sparsefa-impl/ README §1, W1 ladder):
  140k-context dense KV read ~2.7 GiB per token-step ->
  2.7 x 2^30 / 143,360 = **20.25 KiB/token**.
- **Band used: 20.0-22.0 KiB/token** (the ~8% gap is dtype/indexer-cache
  detail not resolved in docs; the band, not a point, is the honest input).
- NOT in the per-token term (recorded as budget consumers): SSM/GDN recurrent
  state (30 layers, per-slot fixed), hyper-connections, indexer cache detail
  (compress_ratios=4 — whether indexer keys are stored compressed 4:1 is
  unresolved in the docs), compute/graph buffers (~0.5-1.5 GiB class, scales
  with np), fragmentation.

## 2. Device budget

- B50 **16 GB**; Level Zero reports 17.1 GB gmem, NEO 16.2 GB for the same
  card (the recorded over-report class) — usable class ~15.5-16.5 GiB.
- Model body **11.06 GiB** resident (-ngl 99; PLE part-2 host-streamed, NOT
  VRAM — the split-accounting correction of 2026-12-07).
- **Proven-fit points on this build lineage**: np4@32k = 131,072 KV tokens
  (~2.5-2.8 GiB) loaded rc 0/0 (#82 C4, wall 231-235s); np1@140k = 143,360
  tokens (~2.7-3.0 GiB) ran the W1 ladder (older tree — re-stamped by sweep
  cell F140_1 on the flipped build).
- Implied KV budget: 16.0 - 11.06 - ~1.0 (compute+overhead) ~ **3.9 GiB**
  (16 GB view) ~ **5.0 GiB** (17.1 GB LZ view) -> ceiling ~**180-195k tokens**
  (conservative view) to ~230-255k (optimistic view).
- **The predicted boundary (196k-262k tokens) sits exactly at the mission's
  headline cells** — whether 140k x 2 (287k tokens) is servable on this
  device is the open question the sweep answers, not a math conclusion.

## 3. Cell table (convention: ctx_slot = multiples of 1024; -c = ctx_slot x np; total = KV tokens)

| cell | np | ctx/slot | -c (ctxarg) | total KV tokens | KV GiB @20-22KiB | PREDICTION (pre-data) |
|---|---|---|---|---|---|---|
| P0 | 1 | 8,192 | 8,192 | 8,192 | 0.16-0.18 | FEASIBLE (preflight/device-health) |
| F32_2 | 2 | 32,768 | 65,536 | 65,536 | 1.25-1.38 | FEASIBLE (proven #82 C3 / #90 Z1) |
| F64_2 | 2 | 65,536 | 131,072 | 131,072 | 2.50-2.75 | FEASIBLE (same total as proven #82 C4) |
| F32_4 | 4 | 32,768 | 131,072 | 131,072 | 2.50-2.75 | FEASIBLE (proven #82 C4) |
| F140_1 | 1 | 143,360 | 143,360 | 143,360 | 2.73-3.00 | FEASIBLE (W1 proved on older tree; re-stamp) |
| F96_2 | 2 | 98,304 | 196,608 | 196,608 | 3.75-4.12 | **UNCERTAIN** (boundary; above conservative ceiling) |
| F32_8 | 8 | 32,768 | 262,144 | 262,144 | 5.00-5.50 | likely INFEASIBLE |
| F64_4 | 4 | 65,536 | 262,144 | 262,144 | 5.00-5.50 | likely INFEASIBLE |
| F140_2 | 2 | 143,360 | 286,720 | 286,720 | 5.46-6.01 | likely INFEASIBLE (the headline question) |
| F96_4 | 4 | 98,304 | 393,216 | 393,216 | 7.50-8.24 | INFEASIBLE |
| F32_16 | 16 | 32,768 | 524,288 | 524,288 | 10.0-11.0 | INFEASIBLE (the brief's np16 probe — "only if it fits") |
| F64_8 | 8 | 65,536 | 524,288 | 524,288 | 10.0-11.0 | INFEASIBLE |
| F140_4 | 4 | 143,360 | 573,440 | 573,440 | 10.9-12.0 | INFEASIBLE |
| F96_8 | 8 | 98,304 | 786,432 | 786,432 | 15.0-16.5 | INFEASIBLE |
| F140_8 | 8 | 143,360 | 1,146,880 | 1,146,880 | 21.9-24.1 | INFEASIBLE (+ -c > 1,048,576 model metadata ctx — rope/limit class, recorded separately) |

Sweep order = ascending total-KV tokens (boundary discovery; load-fail is
fast — KV alloc happens at load, so INFEASIBLE cells cost seconds, not
minutes). Every cell is tested regardless of prediction (the map is measured,
not extrapolated); UNTESTED cells (deadline) are stamped honestly.

## 4. What the frontier decides for the campaign

- Feasible cells feed the A/B campaign cell selection (PREREG.md §3 priority).
- The 32k anchor cells (F32_2/F32_4) re-stamp #82's proven geometries on the
  FLIPPED build (continuity).
- 64k x 2 is predicted-feasible at a proven total — the primary extension cell.
- If F140_2 is INFEASIBLE, the 140k batch question closes honestly as
  "not servable on 16 GB at np2" — a product answer, not a failure (the
  single-stream 140k cell F140_1 remains the 140k-class evidence).
- np8+ stacking: F32_8/F64_8 feasibility decides whether the +8.6%
  batch-capacity finding can be pushed to np8 on this device.
