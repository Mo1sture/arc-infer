# results/batch-first/ — batch-first serving phase: profile implementation + verdict-grade measurement record

Lane C of docs/ROADMAP-20261216.md §C (batch-first serving phase), dispatched
2026-12-16 18:5xZ (docs/PLAN.md decision log). Executes the ship-if-ratified
package of the design of record docs/BATCH-FIRST-DESIGN-20261216.md (§5 items
1+3+4: the serve-batch profile family + the §3 pre-built verdict-grade
measurement plan + the guardrail-rule additions).

STATUS: IN PROGRESS — campaign run-20261216 executing on host (priority-1 +
part of priority-2 complete at the time of this commit; record grows in small
commits). PRE-REGISTRATION.md is the committed decision contract (BEFORE data,
per the ceremony). The verdict parser is scripts/batch_first_verdict.py (same
window A/B ratios, KPI prefill/decode separation, per-slot rates, honest
closes); the campaign driver is scripts/batch_first_campaign.sh.

## Contents (as they land)

- PRE-REGISTRATION.md — the decision rules (arm matrix instantiation, gate
  discipline, KPI design, determinism, persistent-op census, scope ladder).
- README.md — this record: verdicts + the honest conversion band + the stacking
  ledger vs the §2 anchor (filled from the campaign verdicts).
- index.csv — per-arm aggregate rows (campaign truth: per-arm class stamps).
- raw/<campaign>/ — one raw file per arm (server logs, gen JSONs, wall files,
  prompts + tokcounts, probes, progress, stack.txt, window_class.txt, w0).
- verdict JSONs — the parser's stamped verdict output per cell.

## Window + gate state (campaign run-20261216)

- w0 control anchor (llama-bench -p 512 -n 128 tg128, -r 3): **42.94 t/s** —
  PASS (floor 40). Verdict-grade eligible (NOT capped to REPORT-ONLY by w0).
  (Lane A's w0 was 39.70 < 40; this window clears the floor.)
- All completed arms stamped **QUIET** (pre/post probes 3.3-3.7 s, class
  QUIET <= 6.2 s). Sibling ps-check: no chunker/qemu/docker/wine signatures on
  any arm. Drift gates PASS on the completed cells.
- Post-reboot stack pins re-collected LIVE via scripts/batch_first_preflight.sh
  (kernel drifts with apt; stamped from the live host, never from docs).

## Verdict summary (PARTIAL — priority-1 + b2-64k complete; rest pending)

Same-window A/B ratios (ctrl -> treat), per the §3.2 gate discipline. Verdict
classes: VERDICT-GRADE-POSITIVE / -NEGATIVE / -NEUTRAL (gates tps+drift PASS +
QUIET window), else REPORT-ONLY / MEASURED-NO-RATE / UNRATABLE.

| cell | geo | ctrl agg t/s | treat | ratio | verdict class | reference (design §2) |
|------|-----|-------------|-------|-------|---------------|------------------------|
| b1-4k | np1 4k P2-echo | 40.82 | def 148.09 | **+262.8%** | VERDICT-GRADE-POSITIVE | lane A +251.57% np1 (reproduced, ~11pp) |
| b2-4k | np2 4k P2-echo | 51.57 | def 192.40 | **+273.1%** | VERDICT-GRADE-POSITIVE | merged ref +133.7% (disagreement recorded, see below) |
| b2-32k | np2 32k L | 27.83 | def 27.38 | **-1.62%** | VERDICT-GRADE-NEUTRAL | lane A -1.18% prefill-bound collision (reproduced) |
| b2-32k W4 | np2 32k L | 27.83 (ctrl) | w4off 24.01 | **+14.0%** decode | contribution note | W4-ext +11.63% @32k np2 (consistent) |
| b2-64k | np2 64k L | 24.03 | def 21.38 | **-11.01%** | VERDICT-GRADE-NEGATIVE | (low-acceptance L prompt; see band) |
| b2-pers | np2 4k | 54.55 (off) | on 54.92 | **+0.68%** | REPORT-ONLY | persistent-op inert under batch (source gate) |

### The honest conversion band (the phase's core finding)

The ngram verify-batch / dispatch-elimination lever's win is
**acceptance-dependent**, measured across two workload classes this campaign:

- **High-acceptance repetitive class** (P2 fib-echo, measured acceptance
  **1.000**): converts big — **+262.8%** (np1) / **+273.1%** (np2 aggregate) at
  4k. This is the code/echo/stacking-win class; the batch regime AMPLIFIES it
  (np2 aggregate 192.40 t/s > np1 148.09 t/s — batch amortization on top).
- **Low-acceptance long-ctx class** (L workload prompt, measured acceptance
  **0.09-0.34**): the spec lever adds draft overhead without acceptance benefit
  — neutral **-1.62%** @32k (prefill-bound wall masks it) to **negative
  -11.01%** @64k. It does NOT convert here.

This is the measured shape of the design's §4 "band honestly unknown until
measured": the dispatch-elimination conversion band is **workload-dependent** —
it converts on high-acceptance repetitive workloads and is neutral-to-negative
on low-acceptance long-ctx workloads. It **validates the ratified decision to
ship ngram as a per-class opt-in** (design §7.2(2a), no global flip): a global
flip would tax the low-acceptance long-ctx class.

### Stacking-ledger position vs the anchor (45.16 single-stream)

- The b2-4k def aggregate (192.40 t/s across 2 slots) sits far above the 45.16
  single-stream anchor — but that is the spec-amplified **repetitive-echo**
  case, quoted as a same-window A/B verdict, NOT as a general product decode
  rate. The honest product position: on the echo/code class the batch-first
  regime delivers ~3.7x the single-stream aggregate at np2@4k; on general /
  long-ctx workloads the spec lever is neutral-to-negative and the regime's
  value is capacity (np scaling) + W4 decode, not spec.
- W4 sparse-FA is the one lever that contributes a **clean decode-side win on
  the long-ctx class too**: +14.0% (32k np2, def-vs-w4off isolate), consistent
  with the W4-ext ledger (+11.63/+34.84/+53.88% @32k/64k/96k). It is recorded
  as a contribution note (lane A §11 convention), not a verdict of its own.
- Cross-era disagreements are **recorded, not averaged** (same-window rule):
  the b2-4k +273.1% vs the merged +133.7% reference differs on acceptance
  (1.000 vs 0.952) + window quality; both are reported, neither is blended.

### Persistent-op cell (b2-pers) — honest close

The persistent MoE op is **inert under batch decode**: the A/B is +0.68%
(noise), stamped **REPORT-ONLY**. Two independent bases, neither overclaimed:

1. **Source-verified emission gate**: `n_tokens == 1` (src/llama-graph.cpp:2481)
   — the op fires only on single-token decode, so it cannot fire under np2
   batch decode. This is the load-bearing evidence.
2. **Census — inconclusive by instrument, NOT a clean NOT-FIRED**: the
   census ran against llama-server, which does not emit GGML_SCHED_DEBUG graph
   dumps (llama-bench does — the W2/W4 census precedent). So the census's
   "0 op lines" reflects the instrument not capturing dumps, not a proven
   absence. The census stamp is therefore recorded as inconclusive; a
   llama-bench-based census would be the instrument fix if a verdict-grade
   firing stamp is ever required (follow-up, not this lane's deliverable).

The consistent MTP B=1 NO-GO precedent (-6.7%, knob kept at src/llama-context
.cpp:347 for the B>1 lane) closes the loop: the persistent op is a B=1 lever,
not a batch-regime lever. The batch-first thesis does NOT rest on it.

## Pending (campaign in progress — honest-close candidates)

- Priority-2 in flight / queued: b2-96k-ctrl/def, b4-32k-ctrl/def, b1-140k-ctrl.
- Priority-3 capacity cells (scope-ladder DROP candidates, rc=2/3 honest closes
  if they fail to load): b2-140kq8 (286720 q8_0), b4-96kq4 (393216 q4_0),
  b8-32kq8 (np8 262142 q8_0), b8-8k (np8 65536 f16).
- Final assembly (this commit's successor): scp the complete raw tree, regenerate
  the verdict JSON, emit index.csv, complete the ledger/band sections, open the
  PR (serve/batch-first -> master, parent-verified, NOT self-merged), append the
  docs/PLAN.md OUTCOME entry.