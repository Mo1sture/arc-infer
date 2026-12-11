# sparse-fa-w4-design — W4-class T>1-capable index-direct selection+gather: design of record

**Lane**: W4 design (host-free) — PLAN.md continuation-queue item (7) "batch-serving
sparse FA"; the W4 gate RE-OPEN (revised scope) verdict of results/sparse-fa-serving/
(PR #77, merged 587b972, quadruple-backed).
**Date opened**: 2026-12-11 · **Branch**: `sparse-fa/w4-design` (off master `587b972`)
**Status**: SKELETON — sections land in small commits (work-style mandate); this
index is the resume anchor. Every number below is cited to a stamped record or a
pinned source re-verified THIS session (tree `~/llama.cpp_mainline` @ `b2f3b8b0d`,
read-only ssh) or marked *(est.)* with basis.

## The finding this design answers (cited, never re-derived)

- **H1-BULK-INERT** (results/sparse-fa-serving/IMPL-LOG.md D4 + README verdict):
  the upstream sparse-gather FA is gated to single-token decode
  (`fattn-sparse.cpp:214`, `Q->ne[1] != 1 ⇒ return false`); concurrent batch decode
  runs T = n_slots tokens/ubatch, so the path fires on only **6.25% (np2) / 3.12%
  (np4)** of concurrent decode steps (control np1 fires 310 [FA-SPARSE] lines vs
  np2/np4 40, while walls truly overlap — ratios 1.97/3.91; log-position proof:
  the cluster sits AFTER a slot `release` line = solo-tail T=1 firing only).
- All 4 batch cells verdict-grade **NEUTRAL** (C1 −3.12 / C2 −1.11 / C3 +0.67 /
  C4 +0.77%, drift <0.6%, ONE quiet window 5.27-5.83s probes); C0 single-stream
  **RESOLVABLE-LOSS −6.2%**; tokens_sha identical across every arm (W3 determinism
  holds in batch). The batch prize is **structurally inert**, not refuted-as-small.
- Orthogonal batch-capacity finding: 4 concurrent streams agg ~36.5 > single 33.6
  (+8.6% from batching — the aggregate prize is real; it just doesn't involve the
  sparse path today). 140k×≥2 slots = VRAM-INFEASIBLE f16 (≥17.7 GiB vs 16 GB).
- W4 gate: **RE-OPEN (revised scope)** — a T>1-capable index-direct selection +
  gather is the ONLY route into the batch regime (quadruple-backed: census
  mechanism + 4 verdict-grade cells).

## The F-EP2 lesson this design is built around (cited)

results/fe-p2-design/ (RESULTS.md §7-§9 + IMPL-LOG D14): the F-EP2 kernel measured
**+42-49% in the isolated lab** and then **inverted to −6.3% VERDICT-GRADE inside
the production decode graph** (different occupancy/scheduling; direction-consistent
across all 3 pairs). Consequences baked into this design:
1. **Honest conversion band** (§4): the lab per-role ceiling is NOT a product t/s
   gain — end-to-end expectation + stacking ledger vs the exit anchor (≥2×
   incumbent ≈ 85 t/s class; current composite all-on = +8.7% verdict-grade) +
   what this lever cannot achieve alone.
2. **Graph-context validation is a MANDATORY implementation phase** (§5 WI-3): a
   census/microbench proving the new op actually fires + helps in the REAL decode
   graph, not just isolated. Lab→E2E translation is unproven for this op class;
   F-EP2 is the recorded inversion precedent.
3. **Verification gates pre-registered BEFORE implementation** (§5): WI-0-style
   census go/no-go gates designed before any kernel work.

## Record structure (grows in small commits)

| file / section | content | status |
|---|---|---|
| `README.md` | this index + the design of record | SKELETON |
| `IMPL-LOG.md` | D-numbered lane decision log | D0 landed |
| §1 finding (cited) | the H1-BULK-INERT record + the design questions | SKELETON |
| §2 source RE (this session) | the gate structure, verified at b2f3b8b0d | SKELETON |
| §3 design | op strategy; where selection/gather live; how it fires at T>1 | SKELETON |
| §4 conversion band + stacking ledger | honest E2E expectation vs the exit anchor | SKELETON |
| §5 verification plan | pre-registered go/no-go gates WI-0..WI-4 | SKELETON |
| §6 implementation brief | host-validation handoff protocol + sibling ps-check mesh | SKELETON |
| §7 risks + what-would-change-your-mind | R-W1.. + close conditions | SKELETON |
| §8 plain-English | the user reads this first | SKELETON |

## Cited records (never re-derived; cite, don't edit)

- `results/sparse-fa-serving/` — README verdict + plain-English, IMPL-LOG D0-D10,
  PLAN.md pre-registration (D1 frozen + D4a/D7 amendments), W5-ASSESSMENT.md,
  raw/ census + campaign evidence. (PR #77 / 587b972.)
- `docs/SPARSE-FA.md` — the original design of record (W1-W5 definitions, the
  W4 sketch at :292-301, risks R1-R12, parity contract §5).
- `results/kernel-sparsefa-impl/` — W1 ctx-ladder (NEUTRAL; decode not
  KV-bandwidth-bound single-stream), W2 TOP_K_MASK (bit-exact 74/74, +4.66%
  verdict-grade amendment; census −220 nodes), W3 determinism compaction (6/6
  token-sha, 91/91 contract).
- `results/fe-p2-design/` — F-EP2 design+impl: the CONVERSION-BAND precedent
  (RESULTS.md §7-§9 + IMPL-LOG D14: lab +42-49% → in-graph −6.3%).
- `results/sparse-fa-design/` — the gap-census record + the original
  implementation brief (house-style precedent for this record).
