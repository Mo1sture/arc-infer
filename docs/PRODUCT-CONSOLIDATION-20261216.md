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

**Purpose.** This memo is the design of record for the release phase
(docs/ROADMAP-20261216.md §D, "productization / release consolidation"). It
proposes the frozen serving-profile matrix, the operator-doc outline, the
capacity/performance maps, the known-issues ledger, the exit-anchor achievement
statement, the install/packaging story, the public-narrative scope, and the
release checklist with the open decisions the user must answer. It is a DESIGN
artifact: nothing here ships without the §7 ratifications; implementation
lanes follow.

**Citation discipline.** Every quantitative claim below cites its committed
record (file + section). No numbers from memory; no extrapolation beyond a
measured cell. Where a number carries a window class or an era caveat, the
citation carries it too.

**The governing law (docs/ROADMAP-20261216.md §"The governing law",
conversion-wall synthesis 2026-12-13).** The engine is dispatch-bound at B=1
(~1,900 dispatches/tok ~= the whole token period) and memory-bound elsewhere.
Individual op/kernel wins consistently DON'T convert to E2E; dispatch-count
reduction converts only partially (~50-75% of modeled). The levers that DO
convert are dispatch-AMORTIZERS: the batch regime (B>1) and verify-batch
speculation (ngram proved the class). Every proposal in this memo states its
honest E2E conversion band, not a lab ceiling — lab ceilings are not product
t/s.

**The adoption-hold governance this memo applies.** Component-proven kernels
with undemonstrated or verdict-grade-NEUTRAL E2E effects stay behind opt-in
knobs with default OFF (the merge-before-adoption pattern): INT2
(results/int2-e2e/README.md "Results — VERDICT: NEUTRAL, STAYS-OFF": +0.73%
steady vs the +3.0% flip gate), F-EP2 (results/fe-p2-e2e-r5/RESULTS.md:
+0.09% verdict-grade NEUTRAL, FLIP-GATE STAYS-OFF), fp16-packed-2bit
(results/fp16-packed-2bit/README.md: both fp16 routes LOSE at kernel level,
-29.7% to -41.8% vs control). Their knobs ship available for re-measurement,
never defaulted on.

## 1. Frozen serving-profile proposal (knob matrix)

The product ships as serving profiles over the pinned engine tree (the
config-as-data launch surface: docs/SERVING.md §3-4 — profiles are the only
launch surface; `scripts/serving_dev.sh` + `scripts/data/serving_profiles/`).
The proposed frozen matrix below; every cell cites the record that froze it.

| knob / flag | frozen state | basis (record + section) |
|---|---|---|
| W4 sparse-FA master `GGML_SYCL_SPARSE_FA` | **default ON (zero-config, unset = on)** | PR #90 flip, results/sparse-fa-w4-master-flip/README.md §1-2 (gate-chain traced: master = FIRING gate, fattn-sparse.cpp:472; zero-config verified with UNSET arms) |
| W4 variant knob `GGML_SYCL_SPARSE_FA_T` | **default ON (variant selector)** | PR #84; results/sparse-fa-w4-master-flip/README.md §2 (VARIANT selector; no third default-off knob gates the path) |
| MTP (`--spec-type draft-mtp`) | **OFF default; opt-in latency mode** | results/mtp-posture-memo/README.md H-1/H-2 (verdict-grade serving-leg negatives -4.7%/-11.5% two eras, results/campaign-allover/README.md §2.3 legs legB1/legB2; latency envelope 47.1-47.3 t/s @ 0.775-0.788 acceptance, §2.3); user-ratified posture (PLAN.md 2026-12-10 16:1xZ interview decision (2)) |
| `GGML_SYCL_FEP2` (F-EP2 codebook dot) | **OFF (adoption hold)** | results/fe-p2-e2e-r5/RESULTS.md (verdict-grade +0.09% NEUTRAL, STAYS-OFF); roadmap ledger (docs/ROADMAP-20261216.md "Where the project stands": F-EP2 ~neutral) |
| `GGML_SYCL_INT2` (native INT2 DPAS expert) | **OFF (adoption hold)** | results/int2-e2e/README.md (steady-set +0.73% < +3.0% gate => STAYS-OFF; kernel +123-151% lab win does not convert — the dispatch-bound lesson) |
| `GGML_SYCL_FP16M` (fp16-packed 2-bit) | **OFF (kernel-level negative)** | results/fp16-packed-2bit/README.md (ESIMD-bound routes -29.7% to -41.8% vs v1b control, all shapes both passes) |
| `GGML_SYCL_ENABLE_GRAPH` (graph capture) | **KEEP-OFF (refuted)** | docs/SERVING.md §7 UPDATE 2026-12-09: +10-15% bench claim REFUTED — verdict-grade re-measure serving +1.29% / VAL -0.3% / UD -1.1% NEUTRAL; graph capture default-OFF on every measured surface (results/2026-12-09-quiet-campaign/ §6.8) |
| ngram / prompt-lookup spec (`--spec-type ngram-mod`, tree `--spec-default` preset 24/48/64) | **per-workload-class**: RECOMMEND-ON guidance for code/structured; guardrails for prose/JSON | results/ngram-spec/README.md "Recommendation": P2 code +253.22% all-rep / +310.9% steady @ 100% acceptance (RECOMMEND-ON, all four spec configs); P1 prose def/short/k4v below the +3% bar, treo +15.03% warm-map-dependent (first-request ~ neutral); P3 JSON +0.74% neutral (leave off or on) |
| KV cache type (`-ctk`/`-ctv`) | **f16 default for the shipped baseline profiles; q8_0 RECOMMEND-ON as the KV default; q4_0 = documented very-long-context capacity option** | results/kv-quant/README.md "Recommendation" (q8_0: decode-neutral -0.53%, PPL-lossless -0.01%, +50% servable KV, reopens 140k x2) + results/kv-q4/README.md §Verdict (q4_0 = capacity option, 393,216 tok = 1.5x f16 ceiling, decode-neutral at 64k AND 140k; the 2.0x/524,288 bracket refuted in 3 slot configs) |
| determinism-sensitive serving | **MTP-OFF = the contract of record** | docs/SERVING.md §6.1 (product contract 2026-12-09: determinism-sensitive serving = MTP-OFF, the only stable cell; MTP-on = best-effort; the stock intermittent class) |

Profile shapes proposed on top of this matrix (implementation lanes follow
ratification; the knob values are frozen here):

1. **`serve-product` (generic single-stream, the anchor profile)** — W4
   zero-config ON, MTP OFF, graphs OFF, KV f16, ngram OFF. The measured
   product cell: tg128 45.16 +/- 0.08 / pp512 741.44 +/- 8.73
   (results/2026-12-12-host-tuning-baseline/README.md addendum 2026-12-13,
   QUIET verdict-grade, build 653ee8573, tag f16-avx2-baseline).
2. **`serve-latency` (opt-in MTP mode)** — profile 1 + `--spec-type
   draft-mtp` with the SERVING.md §6 policy pieces (sampling pins
   temp0/seed1234, `warmup.mtp_lead`, tail-risk note). Advertises best-effort
   determinism only; measured envelope 47.1-47.3 t/s @ 0.775-0.788 acceptance
   (results/mtp-posture-memo/README.md §2.3).
3. **`serve-code` (code/structured workload class)** — profile 1 + ngram
   `--spec-default` preset ON (the tree's 24/48/64 ngram-mod preset). The
   workload-class band: +253.22% all-rep / +310.9% steady on verbatim-echo
   code, 100% acceptance, mean draft length 56.5-63.5 (results/ngram-spec/
   README.md results table). Does NOT lift generic single-stream t/s
   (roadmap §A honest band).
4. **`serve-longctx` (very-long-context class)** — profile 1 with KV tier
   q8_0 (default-capacity: 286,720-token frontier, reopens 140k x2) or q4_0
   (393,216-token ceiling = 1.5x f16) per the capacity map §2.3; W4 ON is
   load-bearing here (the 140k x1 cell is 11.7 -> 29.2 t/s with W4,
   +149.84%, results/w4-remaining-cells/README.md R140_1B row).
5. **`serve-batch` (DEFERRED — lane C input)** — np2 stacking cells
   (32k/64k/96k x2 measured +11.63/+34.84/+53.88%; np8 capacity plateaus np4
   -0.9%, results/sparse-fa-w4-ext/README.md campaign + stacking sections).
   The batch-first phase is deferred until lane A lands
   (docs/ROADMAP-20261216.md §C); this memo freezes only the knob values,
   not the phase.

Guardrail rows (prose/JSON ngram posture; MTP tail-risk; warm-map artifact):
the ngram map persists across requests in a server instance — first-request
serving rate for the treo config is ~neutral even though reps 2-3 read +15%
(results/ngram-spec/README.md finding 5); operator docs must stamp per-request
map warmth as an experimental variable and never quote treo as a
first-request win.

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
