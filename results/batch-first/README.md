# results/batch-first/ — batch-first serving phase: profile implementation + verdict-grade measurement record

Lane C of docs/ROADMAP-20261216.md §C (batch-first serving phase), dispatched
2026-12-16 18:5xZ (docs/PLAN.md decision log). Executes the ship-if-ratified
package of the design of record docs/BATCH-FIRST-DESIGN-20261216.md (§5 items
1+3+4: the serve-batch profile family + the §3 pre-built verdict-grade
measurement plan + the guardrail-rule additions).

STATUS: priority-1 + priority-2 arms + the q8_0/q4_0 compressed-KV frontier cells
MEASURED verdict-grade (18 arms + w0 anchor, campaign run-20261216, QUIET window);
the 2 np8 capacity cells (32kq8/8k) were IN PROGRESS at PR time and are honest-closed
below. The raw campaign tree is in
raw/run-20261216/; the parser's stamped output is VERDICTS.json; the per-arm
index is index.csv. PRE-REGISTRATION.md is the committed decision contract
(BEFORE any data, per the ceremony). The campaign driver
(scripts/batch_first_campaign.sh) + the verdict parser
(scripts/batch_first_verdict.py) are committed + re-runnable.

## Contents

- PRE-REGISTRATION.md — the decision rules (arm-matrix instantiation, gate
  discipline, KPI design, determinism, persistent-op census, scope ladder).
- README.md — this record.
- index.csv — per-arm aggregate rows (campaign truth: geometry, rc, class stamps,
  verdict ratio/class; the not-run priority-3 rows are marked, never laundered).
- raw/run-20261216/ — the campaign tree: gen JSONs, wall files, probes.log,
  prompts + tokcounts, server logs, progress.log, arm_index.csv, w0_value.txt,
  w0_gate.txt, window_class.txt, stack.txt, census-*.txt, preflight-bench.log.
- VERDICTS.json — the parser's stamped verdict output (cells + stacking_vs_ledger
  + anchor_ledger_reference + honest_closes + gate_discipline).

## Window + gate state (campaign run-20261216)

- w0 control anchor (llama-bench -p512 -n128 tg128, -r3): **42.94 t/s** — PASS
  (floor 40.0). Verdict-grade eligible (NOT capped to REPORT-ONLY by w0).
  [raw/run-20261216/w0_value.txt, w0_gate.txt]
- Window class: **QUIET** (2026-12-16T20:18:01Z, consec=2, probe=3.67 s).
  [raw/run-20261216/window_class.txt]
- Gate discipline (PRE-REGISTRATION): flip_gate 3.0%, gate_tps 15.0, drift_gate
  0.1, QUIET probe <= 6.2 s, MARGINAL <= 12.0 s. [VERDICTS.json gate_discipline]
- All completed arms stamped **QUIET** (pre/post probes 3.3-3.9 s). Sibling ps-check
  (the 5.45 shared-host chunker signatures: qemu-aarch64 / docker / wine) negative
  on every arm. Drift gates PASS on every verdict-grade cell.
- Stack stamp (campaign-time, LIVE-collected — never pinned from docs): tree
  3fa2d131d (gate-up-merge, carries GGML_OP_MOE_PERSISTENT + the W4 sparse-FA
  default), model 514843c…, kernel 7.0.0-48-generic, compute-runtime
  26.40.40196.15, LZ 1.34.0, acquisition_class QUIET.
  [raw/run-20261216/stack.txt] Post-reboot trivial-kernel GPU preflight passed
  before measuring (scripts/batch_first_preflight.sh; raw/…/preflight-bench.log).

## Verdict summary (same-window A/B ratios, §3.2 gate discipline)

Verdict classes: VERDICT-GRADE-POSITIVE/-NEGATIVE/-NEUTRAL (gates tps+drift PASS +
QUIET window), else REPORT-ONLY / MEASURED-NO-RATE / UNRATABLE. Aggregates are
sum-of-per-slot tg (decode-side); KPI prefill/decode separation per §3.3.

| cell | geo | ctrl agg t/s | treat | ratio | verdict | reference (design §2) |
|------|-----|-------------|-------|-------|---------|------------------------|
| b1-4k | np1 4k P2-echo | 40.82 | def 148.09 | **+262.82%** | VERDICT-GRADE-POSITIVE | lane A +251.57% np1 code/echo (reproduced, ~11pp) |
| b2-4k | np2 4k P2-echo | 51.57 | def 192.40 | **+273.05%** | VERDICT-GRADE-POSITIVE | merged ref +133.7% np2 stack (disagreement recorded) |
| b2-32k | np2 32k L | 27.83 | def 27.38 | **-1.62%** | VERDICT-GRADE-NEUTRAL | lane A -1.18% prefill-bound collision (reproduced) |
| b2-32k W4 | np2 32k L | 27.83 ctrl | w4off 24.01 | **+14.02%** decode | W4 contribution note | W4-ext +11.63% @32k np2 (consistent) |
| b2-64k | np2 64k L | 24.03 | def 21.38 | **-11.01%** | VERDICT-GRADE-NEGATIVE | low-acceptance L prompt (see band) |
| b2-96k | np2 96k L | 19.62 | def OOM | n/a | MEASURED-NO-RATE | device-memory frontier (see below) |
| b4-32k | np4 32k L | 24.43 | def 24.42 | **-0.05%** | VERDICT-GRADE-NEUTRAL | np4 spec interaction neutral |
| b2-pers | np2 4k | 54.55 (off) | on 54.92 | **+0.68%** | REPORT-ONLY | persistent-op inert under batch (source gate) |
| b1-140k | np1 140k L | 28.58 | (ctrl-only) | n/a | capacity cell | 140k servability (spec DEFER/per-class) |
| b2-140kq8 | np2 140k q8_0 | 20.44 | (ctrl-only) | n/a | capacity cell | compressed-KV frontier FITS (286720 q8_0) |
| b4-96kq4 | np4 96k q4_0 | 17.69 | (ctrl-only) | n/a | capacity cell | compressed-KV frontier FITS (393216 q4_0) |

The W4 isolate (b2-32k): the clean W4 contribution is def-vs-w4off = 27.376/24.010
= **+14.02%** decode-side (both spec-ON, differing only in GGML_SYCL_SPARSE_FA),
consistent with the W4-ext ledger's +11.63% @32k np2. (The parser also reports
w4off-vs-ctrl = -13.72%, which conflates the spec + W4 axes; the clean isolate is
the def-vs-w4off pair. Recorded as a contribution note per the lane-A §11
convention.)

## The conversion band (the phase's core finding)

The ngram verify-batch / dispatch-elimination lever's win is
**acceptance-dependent**, measured across two workload classes this campaign:

- **High-acceptance repetitive class** (P2 fib-echo, measured acceptance **1.000**):
  converts big — **+262.82%** (np1) / **+273.05%** (np2 aggregate) at 4k. The batch
  regime AMPLIFIES it (np2 aggregate 192.40 > np1 148.09 t/s — batch amortization on
  top of the spec win).
- **Low-acceptance long-ctx class** (L agentic-transcript prompt, measured acceptance
  **0.09-0.34**): the spec lever adds draft overhead without acceptance benefit —
  neutral **-1.62%** @32k (prefill-bound wall) / **-0.05%** @np4-32k / negative
  **-11.01%** @64k / OOM @96k-f16. It does NOT convert here.

This is the measured shape of the design's §4 "band honestly unknown until
measured": the dispatch-elimination conversion band is **workload-dependent** — it
converts on high-acceptance repetitive workloads and is neutral-to-negative on
low-acceptance long-ctx workloads. It **validates the ratified decision to ship
ngram as a per-class opt-in** (design §7.2(2a), no global flip): a global flip would
tax the low-acceptance long-ctx class.

## Stacking-ledger position vs the anchor (45.16 single-stream)

Reference ledger (design §2; results/ngram-product, results/sparse-fa-w4-ext,
results/w4-remaining-cells): anchor 45.16 single-stream; W4 np2 +11.63/+34.84/
+53.88% @32k/64k/96k; 140k x1 +149.84%; ngram np2@4k stack +133.7% agg / np1
code-echo +251.57%; batch-capacity single→4 +8.6%. [VERDICTS.json
anchor_ledger_reference]

- Same-window rule (design §3.2): the verdict quantities are same-window A/B ratios;
  cross-era absolutes never mixed; disagreements recorded, not averaged. The b2-4k
  +273.05% vs the merged +133.7% reference differs on acceptance (1.000 vs 0.952) +
  window quality; both are reported, neither blended.
- The batch regime's product surface is **aggregate serving throughput + capacity**,
  NOT the single-stream anchor rate (design §2.1: single-stream is orthogonal to the
  batch phase). The b2-4k def aggregate (192.40 t/s across 2 slots) is the echo-class
  same-window verdict, quoted as an A/B ratio, not as a general product decode rate.
- W4 sparse-FA is the one lever contributing a clean decode-side win on the long-ctx
  class too (+14.02% @32k np2 isolate, consistent with the ledger).
- b1-140k capacity cell: 28.58 t/s single-stream servability at 140k f16 (the 140k x1
  W4 +149.84% reference is lane-A's W4-on-vs-off; this campaign's 140k arm is the
  ctrl-only servability cell, spec DEFER/per-class).

## Persistent-op cell (b2-pers) + census limitation — honest close

The persistent MoE op is **inert under batch decode**: A/B +0.68% (noise), stamped
**REPORT-ONLY** (firing stamp NOT-FIRED). Two bases, neither overclaimed:

1. **Source-verified emission gate** (load-bearing): `n_tokens == 1`
   (src/llama-graph.cpp:2481) — fires only on single-token decode, so it cannot fire
   under np2 batch decode.
2. **Census — inconclusive by instrument, NOT a clean NOT-FIRED**: the census ran
   against llama-server, which does not emit GGML_SCHED_DEBUG graph dumps (llama-bench
   does — the W2/W4 census precedent). So "0 op lines" reflects the instrument not
   capturing dumps, not proven absence. A llama-bench-based census is the instrument
   fix if a verdict-grade firing stamp is ever required (follow-up, not this lane).

The consistent MTP B=1 NO-GO precedent (-6.7%; knob kept at src/llama-context.cpp:347
for the B>1 lane) closes the loop: the persistent op is a B=1 lever, not a
batch-regime lever. The batch-first thesis does NOT rest on it.
[raw/…/census-pers-firing.txt]

## The 96k device-memory frontier (honest close, MEASURED-NO-RATE)

The b2-96k-def arm (np2, 96k/slot, f16, spec ON) **crashed the server**: SYCL VMM-pool
allocation failure (ggml_sycl_pool_vmm::alloc → ggml_sycl_error → ggml_abort) + the
startup `common_fit_params: failed to fit` warning. The 96k×2 f16 KV + the spec
working memory exceeds the 16 GB card; the ctrl (no spec) fits (19.62 t/s), the def
tips it over. Deterministic capacity limit (not transient). The ctrl cell is valid;
the def cell is MEASURED-NO-RATE. This is the f16-KV+spec frontier at 96k np2 —
exactly what the q8_0/q4_0 priority-3 capacity cells exist to probe.
[raw/…/server-b2-96k-def.log, arm_index rc=7]

**The compressed-KV frontier IS extended** (measured this campaign): the q8_0/q4_0
capacity cells FIT where the f16 96k-def OOM'd — b2-140kq8-ctl (286720 q8_0, np2)
serves at **20.44 t/s** + b4-96kq4-ctl (393216 q4_0, np4) at **17.69 t/s**, both QUIET.
The KV compression extends the servable context well past the f16 limit, up to the
design's ceilings (q8_0 286720 / q4_0 393216) — validating the serve-batch-deep
profile's q8_0/q4_0 geometries. The f16+spec 96k OOM is the wall; the compressed KV is
the way past it. [raw/…/arm_index.csv rc=0 q8_0/q4_0 rows]

## Honest closes (rule-8 style, never laundered; PRE-REG §14)

- **b2-96k-def**: MEASURED-NO-RATE — device-memory OOM (above). Explicit reason, not
  laundered into a neutral.
- **b8-32kq8-ctl, b8-8k-ctrl** (the 2 np8 cells): NOT-RUN at PR time — the campaign
  was still executing them (scope-ladder drop candidates; np8 dropped first per the
  ladder). Listed in index.csv with status + VERDICTS.json honest_closes.missing_arms.
  The q8_0/q4_0 frontier cells (b2-140kq8-ctl 286720-q8_0 = 20.44 t/s, b4-96kq4-ctl
  393216-q4_0 = 17.69 t/s) MEASURED before PR time and FIT — the compressed-KV frontier
  IS extended past the 96k-f16 OOM (see the frontier note). Only the 2 np8 cells remain
  outstanding. [VERDICTS.json honest_closes]

## Profile implementation (§5 item 1) — DONE

Five serve-batch profiles committed (scripts/data/serving_profiles/), validated
0 ERRORs, smoke-verified on host (ctx-split = ctx/np confirmed via the server's own
n_ctx_slot startup line):

- serve-batch-echo (np2×4k, ngram-def opt-in, port 8123) — the high-acceptance echo class.
- serve-batch-long (np2×32k canonical, spec-off + pre-populated opt-in, 8124).
- serve-batch-140k (np1×140k, spec DEFER, 8125).
- serve-batch-deep (np2×140k q8_0 + q4_0 np4×96k alternative, 8126).
- serve-batch-wide (np4×8k + np8@8k neutral variant, 8127).

Config-manager additions (scripts/serving_config.py): ctx_per_slot field +
server/ctx-split ERROR; class-scoped DRAFT/NGRAM speculative rules; spec/long-ctx-budget
ERROR at the KV frontier (f16 262144 / q8_0 286720 / q4_0 393216). Suite 105/105,
self-check 18/18. docs/SERVING.md §4.2 rule table extended (+9 rules).

## Reproduction

- Campaign driver: scripts/batch_first_campaign.sh (20-arm matrix + w0 + censuses +
  scope ladder + honest closes). Runs detached on the host; OUT=run-<date>.
- Verdict parser: scripts/batch_first_verdict.py --out <OUT> --json <VERDICTS.json>.
  Parses arm_index.csv BY POSITION (sibling-comma robust); same-window A/B ratios;
  KPI prefill/decode separation; per-slot rates; acceptance; persistent-op cell gated
  on the firing stamp; honest closes for absent cells.
- Re-running the parser on a completed run-<date> regenerates VERDICTS.json + index.csv.

## Pending / follow-ups (not this lane's blocking scope)

- Priority-3 np8 capacity cells (b8-32kq8-ctl, b8-8k-ctrl): the q8_0/q4_0 frontier
  cells already MEASURED (the compressed-KV frontier IS extended — see above); the 2
  np8 cells were in progress at PR time. Complete them on the host, then re-run the
  parser + re-pull + a follow-up commit closes the matrix at 20/20.
- Census instrument fix (llama-bench-based persistent-op census) if a verdict-grade
  firing stamp is ever required.
- The operator-docs lane + B2-lite remain DEFERRED (user decision; no siblings armed).