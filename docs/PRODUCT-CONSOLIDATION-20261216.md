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

The operator-doc set the release ships (outline of record; implementation lane
writes the docs against this outline after §7 ratification). Every section
below names the record it is built from.

### 2.1 Knob semantics table (what fires vs what selects a variant)

The operator doc's central table: for every knob, whether it gates FIRING
(whether the path runs at all), selects the VARIANT (which kernel/config runs
when it fires), or is tuning/diagnostic-only. The W4 chain is the worked
example, source-verified at the #90 landing (results/sparse-fa-w4-master-flip/
README.md §2 — the complete eligibility-gate chain trace):

| knob / flag | role | default (frozen) | citation |
|---|---|---|---|
| `GGML_SYCL_SPARSE_FA` | **FIRING gate (master)** — `sparse_fa_enabled()` returns it ONLY; caller gate fattn-sparse.cpp:472 | ON (unset = on) | master-flip record §2 (static-init ggml-sycl.cpp:163 + env-fallback :502, both flipped by PR #90) |
| `GGML_SYCL_SPARSE_FA_T` | **VARIANT selector** (T-knob) — selects the variant once the master fires | ON | master-flip record §2 (#84 flip; sites :165/:504) |
| `GGML_SYCL_SPARSE_FA_MARGIN` | tuning parameter (256) | 256 | master-flip record §2 (:166/:505) |
| `GGML_SYCL_SPARSE_FA_DEBUG` | **DIAGNOSTIC-ONLY** — log-emission guards (:529/:651), never eligibility gates | 0 | master-flip record §2 (census: exactly 4 knobs, no third default-off knob gates the path) |
| shape/physics gates (`sparse_fa_applicable`: T-gate :214, stream-gate :218-220, MIN_RATIO/MARGIN) | NOT knobs — eligibility conditions, unchanged by flips | n/a | master-flip record §2 |
| `GGML_SYCL_FEP2` | variant gate (F-EP2 codebook dot) | OFF | results/int2-e2e/README.md (common.hpp:856 default); fe-p2-e2e-r5 STAYS-OFF |
| `GGML_SYCL_INT2` | variant gate (native INT2 DPAS expert) | OFF | results/int2-e2e/README.md §Implementation (same-binary knob A/B pattern) |
| `GGML_SYCL_FP16M` | variant gate (fp16-packed 2-bit) | OFF | results/fp16-packed-2bit/README.md §Design |
| `GGML_SYCL_ENABLE_GRAPH` | build/runtime graph-capture gate | OFF (refuted) | docs/SERVING.md §7 UPDATE 2026-12-09 |
| `GGML_RT_INDEXER` | opt-in RT-indexer path | OFF (E2E neutral) | results/rt-sparse-attn-engine/ (roadmap ledger) |
| `--spec-type draft-mtp` / `--spec-draft-n-max` | MTP drafting (server flags) | OFF | docs/SERVING.md §2 table (speculative.cpp:73-85; arg.cpp:854, 4223-4231) |
| `--spec-type ngram-mod` / `--spec-default` preset | ngram/prompt-lookup speculation (server flags) | OFF (per-class guidance) | results/ngram-spec/README.md (the tree's 24/48/64 default preset) |
| `-ctk` / `-ctv` | KV cache type (f16 / q8_0 / q4_0) | f16 shipped; q8_0 recommended | results/kv-quant/README.md; results/kv-q4/README.md |
| `-ot per_layer_token_embd=CPU` + `--ple` | PLE table placement (host-resident part-2) | required in serving | docs/MODEL.md (model identity table); docs/ENGINE-SLICE.md §3.4 |

Operator rules the doc must carry (the governance the records encode):

- **Env allowlist + status field**: only measured/documented knobs may appear
  in a profile; unknown knob = ERROR; each knob carries
  `pending|validated|rejected` status (docs/SERVING.md §7). Apply-with-
  override: caller-set env wins over the plan, reported never silent
  (docs/SERVING.md §7, `export_env_policy`).
- **FIRING vs VARIANT discipline**: a default-flip must trace the COMPLETE
  eligibility-gate chain in source and record which knob gates FIRING vs
  selects the VARIANT; a variant-knob flip can leave the path gated behind
  another default-off knob (the #84 residual-dependency class, resolved by
  #90). Zero-config verification needs an explicit UNSET arm mode (the #90
  verifier's sp=unset arm — adoption instruments that pass every knob
  explicitly never test the flipped default).
- **Build flags are not runtime knobs**: `GGML_SYCL_F16` etc. are compile-time
  (CMakeCache); the silent-FP32 trap is a build-flag trap, not a knob (§5).
- **Request body = experimental variable**: determinism/measurement runs pin
  temperature=0 / seed / cache_prompt=false / n_predict per request and stamp
  them with the record (docs/SERVING.md §6 policy table; results/ngram-spec/
  README.md protocol section).

### 2.2 Determinism contract

The contract of record (docs/SERVING.md §6.1, product contract 2026-12-09):

- **MTP-OFF = bit-exact greedy serving** — the only stable cell; keeps the
  greedy-determinism contract recorded in docs/ENGINE-SLICE.md §5.1. W4 does
  not touch it: tokens_sha identity holds in EVERY measured cell
  (e1fa852d239a86bf on all W4 rate arms + cen 4f1439e9a8220728 = the #90 Z1/Z2
  value, results/sparse-fa-w4-ext/README.md campaign section; #89 ADOPT-VERIFIED
  7/7 hard gates incl. determinism identity A4=A5=A6 + on-vs-off 100% token
  match, results/sparse-fa-w4-adopt/).
- **MTP-ON = best-effort only** — pinning sampling cannot make MTP-on
  bit-exact; healthy-mode acceptance 0.775-0.788 @ ~47 t/s serving decode
  (docs/SERVING.md §6.1; results/mtp-posture-memo/README.md §2.3).
- **The stock intermittent class** — the patched tree diverged 3/3 in BOTH
  configs (quiet campaign 2026-12-09, record §6.5-6.7), while stock 0570c9701
  proved INTERMITTENT: PASS 3/3 identical, then DIVERGED 3/3 ten minutes later
  under the same protocol/window -> fp/race class; build axis directional-not-
  decisive (docs/SERVING.md §6.1). Per-patch bisect was SKIPPED by user
  decision 2026-12-09 — the product answer IS the contract; a revisit stays
  cheap via the host stock worktree + warm ccache.
- **Probe discipline** — determinism probes are lottery tickets on this stack:
  never close a causal verdict on a single run; intermittent-class claims need
  n>=2-3 repeated sessions per build state (docs/SERVING.md §6.1; the skill's
  measured lesson). Measurement posture = cache_prompt=false + explicit
  temp0/seed per request (docs/SERVING.md §6 policy table).

### 2.3 Capacity map (servable KV frontier + memory walls)

The capacity table the operator doc ships (all cells measured, server
load-success cells; honest INFEASIBLE rows included):

| KV tier | servable total-KV frontier | vs f16 ceiling | record |
|---|---|---|---|
| f16 | > 196,608 and <= 262,144 tokens (measured bracket) | 1.0x | results/sparse-fa-w4-ext/FRONTIER-MAP.md + README frontier section; 286,720 re-stamped INFEASIBLE (results/kv-quant/README.md frontier table) |
| q8_0 | measured max 286,720 (Q140_2 FEASIBLE — reopens the W4-closed 140k x2 cell); bracket (286,720, 393,216] | up to ~1.09x measured max | results/kv-quant/README.md (frontier + Recommendation: RECOMMEND-ON drop-in default, +50% servable KV) |
| q4_0 | **measured ceiling 393,216 tokens single-stream = 1.5x the f16 ceiling**; bracket (393,216, 458,752]; 524,288 INFEASIBLE in three slot configs (np1/np2/np8) — the 2.0x bracket claim does NOT survive measurement | 1.5x | results/kv-q4/README.md §(a) capacity ladder (PR #107 follow-up; the wall is total-KV memory, not per-slot SSM-state overhead) |

Servable batch geometries on 16 GB (f16 KV, W4 zero-config — results/sparse-
fa-w4-ext/README.md frontier section): 32k x2, 32k x4, 64k x2, 96k x2, 140k x1,
8k x8, 8k x4. Honest closes: 140k x2 NOT servable (needs 286,720 > the 262,144
bracket), every np4+ at 64k+, ALL np8 at grid ctx, ALL np16. The q8_0 tier
reopens 140k x2 (286,720 FEASIBLE, mini 40.4 t/s np2 — results/kv-quant/
README.md); the q4_0 tier reaches 393,216 single-stream.

Memory walls (the three distinct walls the doc must separate):

- **16 GB VRAM wall (the card)**: ~11 GiB model body resident (part-1 UD-IQ2_XXS)
  leaves a KV budget in [3.75, 5.00) GiB — the measured servable-KV bracket
  (results/sparse-fa-w4-ext/FRONTIER-MATH.md + FRONTIER-MAP.md). Tier note:
  Q3_K part-1 15.18 GiB is borderline vs B50 usable 15.09-15.93 GiB
  (results/converter-quality-axis/tiers-extra/README.md VRAM-fit rows) —
  the VRAM-fit product pick is T2R IQ2_XXS (+12.55% PPL delta) —
  docs/QUANT-CO-DESIGN.md Recommendations #7 (quality-axis CLOSED 2026-12-12).
- **Guest-RAM wall (the 9.4G -> 16G event)**: on the 9.4G guest, oversized
  model loads (26.7G VAL / 11.9G UD) drove page-cache reclaim churn that
  blocked QUIET stamps (results/bf16-gemv-pr34671/README.md window-quality
  caveat) and the long-ctx PPL ladder died on RAM (PPL32K rc=124 timeouts,
  PPL140K rc=134 bad_alloc — "the 140k-context KV alone needs tens of GB";
  results/kv-q4/README.md §(c)). The 2026-12-16 event (guest RAM 9.4G -> 16G,
  MemTotal 15778504 kB verified live; docs/ROADMAP-20261216.md §F +
  docs/PLAN.md decision log 03:5xZ entry item (6)) RELAXED the page-cache-
  churn blocker — verdict-grade QUIET windows are more attainable. What is
  STILL blocked: 26.7G-class loads still exceed 16G guest RAM, so full-split
  / oversized-artifact PPL passes and long-ctx KV PPL remain RAM-bound;
  per-tier PPL + the imatrix checkpoint-retry stay PARKED pre-approved
  options per the 2026-12-16 decision (docs/ROADMAP-20261216.md §E: "relieves
  the wall that blocked them; they stay parked, not dead").
- **Decode-at-depth is NOT capacity-bound on Xe2**: q4_0/q8_0 decode is
  neutral at 64k AND 140k (clean-subset ratios -0.09%/-0.48% at 64k,
  +0.76%/+0.82% at 140k; the A100 55%-of-f16@64K penalty does NOT reproduce —
  FA_DPAS reads quantized KV directly on Xe2 XMX, fattn.cpp:257
  source-verified; results/kv-q4/README.md §(b) + results/kv-quant/README.md
  depth section). Capacity tiers cost capacity math, not decode rate.

KV/token modelled values for the doc's math section: f16 22.0 KiB (arch) /
20.25 (measured anchor); q8_0 ~11.7 KiB; q4_0 ~6.2 KiB (results/kv-quant/
README.md frontier note) — with the kv-q4 caveat that the MEASURED bracket,
not the per-token math, is the answer (the modelled q4_0 footprint understates
the effective load wall; results/kv-q4/README.md §(a) per-token math note).

### 2.4 Performance map (baseline + win bands + tok/J)

The performance table the operator doc ships. Every row carries its window
class + era; numbers are only comparable same-window (docs/ENGINE-SLICE.md §8
host-state-volatility rule).

**Baseline (the anchor cell)** — results/2026-12-12-host-tuning-baseline/
README.md addendum 2026-12-13: tg128 **45.16 +/- 0.08** / pp512 **741.44 +/-
8.73**, QUIET verdict-grade, build 653ee8573, tag f16-avx2-baseline (-cpu host
passthrough + GGML_NATIVE=ON + GGML_SYCL_F16=ON). Prior era in the same
record: 40.85 +/- 0.41 / 705.29 +/- 9.83 (host-tuning main table); Vulkan
incumbent 38.25 +/- 0.50 (the SYCL-flip note). True-quiet operational band
**44.02-44.97** (#79 lineage — cited as the quiet-band reference in
results/sparse-fa-w4-ext/README.md gate arithmetic + results/w4-remaining-
cells/README.md measurement base + docs/ARCHITECTURAL-RETHINK-20261212.md
exit-anchor line).

**W4 win ladder (all verdict-grade, zero-config shipping state)** — the win
grows with context across the whole servable band (results/w4-remaining-cells/
README.md frontier-completion section):

| cell | delta | record |
|---|---|---|
| 8k x1 | +0.9% (W1 ladder) | results/w4-remaining-cells/README.md (quoted ladder) |
| 32k x2 | +11.63% (agg 19.624 -> 21.907/22.418; drift 0.11%) | results/sparse-fa-w4-ext/README.md campaign table C_cont |
| 64k x2 | +34.84% (15.365 -> 20.718; drift 0.27%) | same, C_ext1 — exceeds the #82 +13-18% @32k band |
| 96k x2 | +53.88% (13.198 -> 20.309; drift 0.41%) | same, C_int |
| 140k x1 | **+149.84% (11.674 -> 29.167 t/s; drift 0.71%)** | results/w4-remaining-cells/README.md R140_1B row (VERDICT-GRADE-POSITIVE, all arms QUIET 5.92-6.07, census FIRED 150/150) |
| 8k x4 / 8k x8 | neutral (gather-tax crossover): -0.17% / +0.76% (#91); +1.72% / +2.85% verdict-grade re-measures | results/sparse-fa-w4-ext/README.md C_stack4/C_stack8; results/w4-remaining-cells/README.md R08_4D/R08_8B |

Context-scaling penalty cut by W4: OFF 32k->96k = -32.7% (19.624 -> 13.198);
ON = -8.4% (~3.9x cut) (results/sparse-fa-w4-ext/README.md conversion-band
section). Product statement from the same record: with W4 ON, serving 64k
(20.718) or 96k (20.309) delivers MORE aggregate throughput than serving 32k
WITHOUT it (+5.6% / +3.5%). Batch-capacity component: +8.6% single->4 streams,
plateaus np4->np8 (-0.9%) — the finding stops at 4 streams (same record
stacking section; verified in results/w4-remaining-cells/README.md).

**ngram workload-class bands** — results/ngram-spec/README.md results table:
code/structured (verbatim-echo P2) +253.22% all-rep (144.38 vs 40.88 t/s) /
+310.9% steady (180.06 vs 43.82) @ 100.0% acceptance, mean draft length
56.5-63.5; prose P1 def/short/k4v +1.74% to +3.47% (below the +3% flip bar),
treo +15.03% warm-map-dependent (first-request ~ neutral — finding 5); JSON
P3 +0.74% neutral (collapse class). Verdict grade: QUIET, 22/22 arms, w0
anchor 45.09 (-0.16% vs the 45.16 baseline).

**Composite (stock -> all-on)** — results/campaign-allover/README.md §2.3:
legA1 40.89 -> 44.43 t/s = **+8.7%** (drift 3.0%); legA3 same-binary runtime
knobs +11.3% (the entire composite); legA2 tree-delta+F-EP1 -2.3% flat;
additivity EXACT. Decision band (§2.4): all_on_mean_tg128 = 44.43 ->
BELOW-50-60-CLASS (further kernel work needed) — the composite did NOT reach
the retired 2x/~85 class. MTP serving legs: legB1 -4.7% / legB2 -11.5%
(verdict-grade, both eras — results/mtp-posture-memo/README.md §2.1).

**tok/J (rail-stamped — the doc must quote the rail with every number)**:
baseline decode ~0.85 tok/J on the **pkg** rail (tg512 40.44 t/s at 47.8W pkg
over the decode window; avg card rail 68.7W near the 70W TBP, pkg 47.2W —
results/2026-12-12-host-tuning-baseline/README.md Results + Comparison
sections); the old 1.378 tok/J was the THROTTLED state (20.16W pkg masking
efficiency — same record caveat); healthy decode trades ~2.4x package power
for ~2x throughput. Composite era: all-on bench arms 2.01-2.09 tok/J vs
stock 1.89-1.92 (+~8%, proportional to the t/s gain at similar pkg W);
serving arms 1.48-1.85 (results/campaign-allover/README.md plain-English
summary; §2.1-2.2 arm tables). Rail methodology: energy2_input = pkg rail
(tok/J attribution), energy1_input = card rail (context); µJ counters
(docs/BASELINE.md power measurement methodology).

**Headroom context (for the doc's "what's left" section)**: the ~124 t/s
roofline class = 3.7x stock is a MODELLED ceiling from measured role rates,
NOT a measured build (docs/QUANT-CO-DESIGN.md §7); the conversion-wall law
(§0) governs what reaches product t/s.

## 3. Known-issues ledger

The release's honest-issues register. Every row cites the record that owns it;
the operator doc ships a distilled version of this table.

| # | issue | state | record |
|---|---|---|---|
| 1 | **bf16 conv2d-dw gap** — the issue model's bf16 ple_conv1d weight reaches conv2d-dw (F32/F16-only assert) and crashes E2E on master-era trees in BOTH phases (prefill: prhead+prbase byte-identical = PRE-EXISTING, PR-neutral; decode: Arm D same assert). PR #34671 verified FIX-PARTIAL (op-level real+safe: bf16 nc kernel live ggml-sycl.cpp:2474 @19d9bfdf, branch-2 gate L4213, UT 240/240 bf16 + 298/298 f16 PASS; f16 PARITY: PR delta -0.31 t/s within noise) but the issue model's E2E is UNMEASURABLE until the conv gap closes. Arm E isolation proof: recast the issue tensor bf16->f16 -> E2E clean rc=0 (tg128 21.81 +/- 3.82, MARGINAL) = the conv gap is the SOLE E2E blocker. **B1 upstream filing IN FLIGHT — sibling lane** (worktree arc-infer-wt/upstream-conv-gap, branch docs/upstream-conv2d-dw-gap; DRAFT only until user sign-off per the UPSTREAM compliance rules — docs/ROADMAP-20261216.md §B). B2 engine-side patch DEFERRED behind B1 + design-stage band validation (ESIMD unpack/mingle tax killed fp16-mingled -30-42%; value = model-class enablement, not a t/s win). | open, tracked | results/bf16-gemv-pr34671/README.md Verdict §1-6; docs/UPSTREAM-BF16-GEMV-GATE.md (issue #34322 filed + reply posted comment 7754113746 2026-12-16T00:06:10Z) |
| 2 | **PPL/RAM walls** — the 2026-12-16 RAM event (9.4G -> 16G, MemTotal 15778504 kB verified) RELAXED the page-cache-churn blocker that kept per-arm probes at 7.4-14.7s during the bf16-gemv lane (26.7G VAL / 11.9G UD loads on the 9.4G guest) — verdict-grade QUIET windows are more attainable. STILL blocked: 26.7G-class oversized loads exceed 16G guest RAM; long-ctx PPL (32k rc=124 timeouts / 140k rc=134 bad_alloc on 9.4G; "needs a bigger-RAM machine") remains RAM-bound; per-tier PPL + imatrix checkpoint-retry stay PARKED pre-approved per the 2026-12-16 decision (quality axis CLOSED as an active workstream on the TYPE-PARITY FLOOR findings). | mitigated + parked | results/kv-q4/README.md §(c); results/bf16-gemv-pr34671/README.md window-quality caveat; docs/ROADMAP-20261216.md §E/§F; docs/PLAN.md 03:5xZ entry item (6) |
| 3 | **Determinism intermittent (stock tree)** — stock 0570c9701 PASS 3/3 then DIVERGED 3/3 ten minutes later, same protocol/window (fp/race class); patched tree systematic in BOTH configs; per-patch bisect SKIPPED by user decision — the product answer (MTP-OFF contract) IS the deliverable. | contract in force | docs/SERVING.md §6.1; results/2026-12-09-quiet-campaign/ §6.5-6.7 |
| 4 | **Host-sharing coordination (chunker workstream)** — 5.45 shared again since 2026-12-15 (user directive); sibling ps-check discipline must cover the OTHER project's runtime signatures (docker/wine/qemu patterns — guest-visible load gets misattributed to host-neighbor when only arc-infer patterns are checked); three-way probe attribution (chunker-native-toolchain / host-neighbor / clean) per the bf16-gemv lane protocol; a live example: the campaign-allover run-2 blips were the chunker workstream's host activity, absorbed as DEFERRED by the gate (results/campaign-allover/README.md §1 window timeline). | standing protocol | docs/ROADMAP-20261216.md §F; results/bf16-gemv-pr34671/README.md host-state section |
| 5 | **BIOS PL1 persistence pending** — the 15W runtime value (powercap-set -p intel-rapl) may have reverted at the 03:50Z guest reboot; BIOS is still 12W/128s until the user sets OC Tweaker -> Long Duration Power Limit = 15W (TAU 128s). Recorded as **'verify at next host touch'** — host levers are user-owned; the memo does not act on them. | verify-pending | docs/ROADMAP-20261216.md §F; results/2026-12-12-host-tuning-baseline/README.md host state section |
| 6 | **Disk hygiene** — 43G free (92% used); the 113.6G HF source (~/models/hf/, SHARD-KEEP policy, multi-tier re-quant enabler) is the obvious archive candidate — decision PARKED with the quality axis (revisit only if tier selection becomes a product requirement). | parked | docs/ROADMAP-20261216.md §F; docs/PLAN.md 03:5xZ entry |
| 7 | **W4 frontier closes** — 140k x2 not servable on 16 GB; np8 capacity plateaus np4 (-0.9%); all np16 not servable; the 8k class is the gather-tax crossover (neutral). These are measured product limits, not defects — the doc states them as the honest closes. | closed-negative | results/sparse-fa-w4-ext/README.md frontier + stacking sections; results/w4-remaining-cells/README.md |
| 8 | **W4 short-census artifact class** — the np8 short-census INERT reading was a slot-trickle artifact (resolved: FIRES-AT-NS8, 430 lines, raw/np8probe/); future census instruments must use long-census (n_predict=64) or stamp the class REPORT-ONLY. | closed (instrument lesson) | results/sparse-fa-w4-ext/README.md C_stack8 row + np8probe resolution |

## 4. Exit-anchor achievement statement

**The anchor, as redefined (the achievement is measured against THIS, not the
retired criterion).** The >=2x / ~85 t/s single-stream criterion was retired
as exhausted with the current kernel set by user decision — docs/PLAN.md
decision log 2026-12-11 (14:5xZ) USER INTERVIEW decision (3) "EXIT ANCHOR
REDEFINED": "THE PRODUCT IS: ~45 t/s single-stream + the W4 batch-serving
wins... 85 t/s single-stream would need a fundamentally different approach,
not more kernel tweaks" (the true-quiet operational band 44.02-44.97 is the
#79 lineage — cited as the quiet-band reference in results/sparse-fa-w4-ext/
README.md gate arithmetic + docs/ARCHITECTURAL-RETHINK-20261212.md
exit-anchor line). The redefined product anchor = ~45 t/s single-stream + the
W4 batch component + batch capacity.

**Achieved (exact record numbers):**

- **Single-stream**: tg128 **45.16 +/- 0.08** / pp512 **741.44 +/- 8.73** —
  QUIET, verdict-grade, tuned-host era (results/2026-12-12-host-tuning-baseline/
  README.md addendum 2026-12-13, build 653ee8573, tag f16-avx2-baseline).
  45.16 sits at/above the ~45 t/s criterion and above the true-quiet band
  ceiling 44.97 (#79 lineage) — the anchor cell is measured, not projected.
- **W4 batch component (zero-config shipping state)**: +11.63% @32k x2 /
  +34.84% @64k x2 / +53.88% @96k x2 (results/sparse-fa-w4-ext/README.md
  campaign table) + **+149.84% @140k x1** (11.674 -> 29.167 t/s,
  results/w4-remaining-cells/README.md R140_1B) — the win grows with context
  end to end (+0.9% @8k x1 -> +149.8% @140k x1; same record ladder quote);
  the 8k class is the neutral crossover; determinism identity holds in every
  cell.
- **Batch capacity**: +8.6% single->4 streams, plateau at np4 (results/sparse-
  fa-w4-ext/README.md stacking section).
- **Capacity findings**: servable total-KV frontier measured (>196,608 <=
  262,144 f16); q8_0 reopens 140k x2 (286,720); q4_0 ceiling 393,216 = 1.5x
  f16 (results/kv-quant/ + results/kv-q4/README.md §(a)).
- **Workload-class component**: ngram spec +253.22%/+310.9% on the code/
  structured class @ 100% acceptance (results/ngram-spec/README.md) — a
  dispatch-amortizer win (the governing law's converting class), workload-
  class-bounded, not a generic t/s lift.

**What the achievement is NOT (the honesty statement).** The retired 2x/~85 t/s
criterion would have required, per the conversion-wall synthesis (docs/
ROADMAP-20261216.md §"The governing law"): (a) the ~124 t/s roofline class —
dispatch elimination to 250 GB/s-class kernels across roles, a MODELLED 3.7x
ceiling from measured role rates, never a measured build (docs/QUANT-CO-DESIGN.
md §7); and/or (b) dispatch amortization at B>1 — the batch regime and
verify-batch speculation are the only demonstrated converting levers, and the
persistent-engine-core route at B=1 measured NO-GO (-6%; stage-3 verdict on
record — docs/ROADMAP-20261216.md off-roadmap + §C: "only meaningful at B>1,
folded into C"). The landed-lever composite measured 44.43 t/s = the BELOW-50
decision band (results/campaign-allover/README.md §2.4) — the original class
was never reached by the landed levers, which is precisely why the anchor was
redefined. The achievement above is against the REDEFINED anchor; the retired
criterion stays recorded as unmet. No victory-lap: single-stream is orthogonal
to W4 (decode is not KV-bound single-stream — W1 class close, results/sparse-
fa-w4-ext/README.md exit-anchor note), and the ngram class does not lift
generic single-stream t/s (docs/ROADMAP-20261216.md §A honest band).

## 5. Install/packaging proposal

**What ships (the product surface):**

1. **Serving profiles** — `scripts/data/serving_profiles/*.yaml` (the only
   launch surface, docs/SERVING.md §3-4): the existing `serving-dev.yaml`
   (productized single-stream, port 8120) + `slice-parity.yaml` (the
   regression anchor) plus the §1 frozen profile set (serve-product /
   serve-latency / serve-code / serve-longctx) as new profile files once
   ratified. Profiles carry the env allowlist with per-knob status fields
   (docs/SERVING.md §7) — validation state is versioned data.
2. **Operator docs** — the §2 outline set: knob-semantics table, determinism
   contract, capacity map, performance map, known-issues ledger. Built on
   docs/SERVING.md + docs/ENGINE-SLICE.md + docs/MODEL.md + docs/BASELINE.md
   (the stack pin of record) + this memo's maps.
3. **Campaign/verification scripts** — the measurement + verification toolkit:
   scripts/run_baseline.sh (the stamped-baseline convention), scripts/
   eval_harness.py (ppl/determinism/compare/smoke/mtp-sample verdicts),
   scripts/serving_dev.sh (validate/serve/smoke/handoff), scripts/
   engine_slice.sh, the campaign drivers (campaign_allover_launch.sh +
   parse, w4ext_*, ngram_spec_ab.sh, kv_q4_*), and the probe-gated window
   acquisition pattern (the sha256-1GB probe discipline the records stamp).
4. **The pinned-tree recipe** — engine-patches*/ series + the build-flag
   recipe below + the model artifact recipe (docs/MODEL.md; converter
   toolchain: scripts/convert_s1_validate.py / convert_s2_select.py /
   emit_split_gguf.py + validators gguf_validate.py /
   vet_dispatch_coverage.py — the artifact-side gates).

**What does NOT ship (internal):**

- `kernel-lab/` — the internal lab harness (exact-GGML-dequant microbench +
  runner scripts): validation tooling, not product surface.
- Internal campaign scratch — guest `~/arc-infer-*` OUT trees, `scripts_tmp/`;
  the committed `results/*/raw/` evidence trees stay repo records (committed)
  but are not part of the install surface.
- Orchestration state (PLAN.md decision log mechanics, worktree layout,
  watchdog/heartbeat machinery) — project state, not product.

**Tree-pin / versioning story (the engine = a patched llama.cpp tree):**

- **Stock pin of record**: `0570c9701` = b12992-1-g0570c9701 (docs/BASELINE.md
  pinned-stack table; the determinism-bisect stock reference).
- **Production lineage stamps** (each record stamps tree + branch + build):
  `b2f3b8b0d` (branch fep2-codebook-dot + the W4/T-flip/master-flip working
  stack — #90/#91 records), `3fa2d131d` (branch gate-up-merge — kv-quant/
  kv-q4/ngram-spec records), `99b823190` (branch fusion/stage1 —
  w4-remaining-cells), `ec56d6506` = b12992-27 (branch fp16/packed-2bit —
  the bf16-gemv pinned control: 27 engine-patch commits on the b12992 base).
- **Patch series** (repo-committed, format-patch form, each with README
  provenance): engine-patches/ (0001-0005 router-fused op + 0006-0008 fusion
  stage1-3), engine-patches-sparsefa/, engine-patches-mtpdv/,
  engine-patches-fep1/, engine-patches-fep2/, engine-patches-int2/,
  engine-patches-fp16m/, engine-patches-moecore/, engine-patches-rtindexer/.
  The release recipe = base pin + the series subset matching the frozen knob
  matrix (sparsefa + moecore-for-fused-router + the fusion stages; the
  held-off knobs' series ship as patches but stay default-off).
- **Build-flag recipe** (the stamped production config — results/bf16-gemv-
  pr34671/README.md stack pin mirrors the control CMakeCache): icx/icpx
  2026.1.1 (20260724), cmake 4.2.3, `GGML_SYCL=ON GGML_SYCL_F16=ON
  GGML_NATIVE=ON GGML_SYCL_SUPPORT_XMX=ON` (+ GGML_SYCL_GRAPH=ON,
  GGML_SYCL_DNN=ON, GGML_SYCL_TARGET=INTEL, GGML_SYCL_HOST_MEM_FALLBACK=ON,
  GGML_CCACHE=ON, GGML_LLAMAFILE=ON, GGML_CPU=ON; LLAMA_BUILD_SERVER/TOOLS=ON).
- **The silent-FP32 trap (must be in the install doc)**: `GGML_SYCL_F16=ON`
  is REQUIRED for prefill — cmake's default FP32 costs ~39% on pp512
  (705 -> 432) while tg128 looks fine, so a build that silently drops the
  flag regresses prefill invisibly in a decode-only check (results/2026-12-12-
  host-tuning-baseline/README.md addendum; the skill pitfall of record).
  Verify `GGML_SYCL_F16:BOOL=ON` in CMakeCache before trusting any number;
  pair with `-cpu host` passthrough for the AVX2/faster-dispatch path
  (libggml-cpu 0 -> 46,260 AVX2 instrs, same addendum). Operational traps:
  oneAPI setvars.sh must be sourced (set +u/-u wrap — the unbound-variable
  silent-death class); the Vulkan ICD pin applies only to the Vulkan path.
- **Model artifact recipe**: UD-IQ2_XXS split GGUF — part 00001-of-00002 =
  the ~11 GiB body (bench + serving), part 2 = the PLE n-gram table
  (~11.5 GB IQ4_NL, host-resident in serving via
  `-ot per_layer_token_embd=CPU` + `--ple`) (docs/MODEL.md model identity
  table; docs/ENGINE-SLICE.md §3.4). Split-topology converter requirements
  (proven): PLE-only part-2 + exact `split.*` KV types —
  docs/QUANT-CO-DESIGN.md Recommendations #4 (the loader-contract traps:
  skill reference gguf-split-surgery.md; scripts/val_split_ple.py).
- **Versioning proposal**: a release stamp = (tree pin + patch-series subset +
  build flags + model sha256 + stack stamp) — the discipline every record
  already uses (stack.txt; scripts/run_baseline.sh stamps automatically,
  docs/BASELINE.md). No new versioning machinery needed; formalize the stamp
  as the release identifier.

## 6. Public-narrative proposal

**The censored-public mechanics (already in place).** The GitHub mirror
(Mo1sture/arc-infer, branch `public` as default) is a REGENERATED view:
scripts/censor_public.sh runs git filter-repo whole-history censoring from
master (gpu-host -> gpu-host, gitea-host -> gitea-host, kvm-host -> kvm-host,
/home/* -> ~), re-attributes authors, and verifies no full auth tokens leaked
(skill dual-remote hygiene convention). Run after EVERY push to master — it
drifts silently otherwise. The release must re-run it post-merge.

**What the public branch can honestly claim (the measured ledger, censored
form — every number below is committed + public-safe once the censor maps the
host identifiers):**

- The product anchor: ~45 t/s single-stream decode (tg128 45.16 +/- 0.08 /
  pp512 741.44 +/- 8.73, QUIET verdict-grade) on a 16 GB Arc-class GPU in a
  KVM guest — the redefined exit-anchor achievement (§4), with the retired
  2x/~85 t/s criterion stated as retired-and-unmet (the honesty signal).
- The W4 batch ladder: +11.63/+34.84/+53.88% @32k/64k/96k np2 + 140k x1
  +149.84%, zero-config, verdict-grade, determinism-identity-verified.
- The capacity findings: servable KV frontier (f16 <=262,144; q8_0 286,720;
  q4_0 393,216 = 1.5x with the 2.0x refutation stated) + the decode-neutral-
  at-depth result (the A100 penalty does not reproduce on Xe2).
- The workload-class spec-decoding result: +253%/+311% on verbatim-echo code
  @ 100% acceptance, with the prose/JSON neutrality stated (workload-class
  honesty).
- The composite +8.7% over the pinned stock baseline + the MTP-off product
  answer (net-negative serving legs) + the determinism contract.
- The closed-negative ledger AS an honesty feature: INT2/F-EP2/persistent-core/
  graph-capture/MTP-on-for-throughput/fp16-packed-2bit all measured and
  recorded — the conversion-wall synthesis is a publishable methodology story.
- The upstream engagement: issue #34322 filed, PR #34671 verified on real
  hardware (FIX-PARTIAL + f16 PARITY), reply posted (comment 7754113746) —
  public by nature; the conv2d-dw finding carried in it is public-safe.

**What stays internal:**

- LAN IPs / guest paths / hostnames (the censor handles the mechanics; the
  narrative must not DEPEND on them — no "ssh to X" claims, no host-topology
  dependencies in public text).
- Orchestration state: cap history, watchdog/heartbeat, worktree layout,
  lane dispatch mechanics, user-interview decision provenance.
- Host-ops detail: BIOS/IRQ/powercap procedures, disk hygiene, the 5.45
  sharing coordination with the chunker workstream.
- Guest scratch paths + raw per-arm CSVs carrying host paths (the committed
  raw trees are internal-repo content; the public view is the regenerated
  censored history, not a curated subset).
- The morning-brief/steering history (internal planning artifacts).

**Proposal**: a public README narrative section (the ledger above, censored
form) + re-run scripts/censor_public.sh after the release merge; the memo
itself lives in internal docs/ (master) — the public copy is the regenerated
view, never a hand-edited fork.

## 7. Release checklist + open decisions for the user

**What this memo does NOT decide** (sequencing unchanged, docs/ROADMAP-
20261216.md §Sequencing): the batch-first serving phase (lane C — design memo
after lane A lands), the engine-side conv2d-dw bf16 patch (B2 — behind B1 +
design-stage band validation), quality-axis reopening (parked per the
2026-12-16 decision).

### 7.1 Release checklist (proposed; each item gated)

1. **Ratify the §1 frozen knob matrix + profile set** -> implementation lane
   writes the profile YAMLs (serve-product / serve-latency / serve-code /
   serve-longctx) against the SERVING.md §4 config-as-data pattern (profile =
   only launch surface; parity-anchor tests; env allowlist + status fields).
2. **User answers the §7.2 open decisions** (terse codes; recommended defaults
   per item — the decision-ask convention).
3. **Operator-doc lane** writes the §2 doc set against this outline (knob
   semantics, determinism contract, capacity map, performance map,
   known-issues ledger distilled from §3).
4. **Packaging lane** publishes the tree-pin recipe (§5): base pin + patch-
   series subset + build-flag recipe incl. the silent-FP32 trap + model
   artifact recipe; formalizes the release stamp (tree pin + series + flags +
   model sha + stack stamp) as the release identifier.
5. **Verification gates before the release stamp**: zero-config UNSET-arm
   verification of the frozen defaults (the #90 instrument class — an arm mode
   that leaves the knob UNSET; explicit-every-arm instruments never test the
   flipped default) + determinism probes under the §2.2 contract (n>=2-3
   sessions; MTP-off cell) + a same-day campaign anchor per the window
   discipline.
6. **Host-touch items (user-owned, recorded not acted)**: BIOS PL1 15W
   persistence — verify at next host touch (the 03:50Z guest reboot may have
   reverted the 15W runtime value; docs/ROADMAP-20261216.md §F); disk/HF-
   archive decision (§7.2 item 7).
7. **Post-merge public sync**: re-run scripts/censor_public.sh after the
   release merge (public drifts silently otherwise); public README narrative
   per §6 scope.
8. **This lane's OUTCOME entry** appended to docs/PLAN.md decision log at EOF
   (chronological after the 03:5xZ dispatch entry) at landing.

### 7.2 Open decisions for the user (numbered; answer in terse codes, e.g. "1 c 2 a ...")

> **RATIFIED 2026-12-16 (~18:12Z)** — the user answered the laid-out packages: B1 =
> option A + 011 + long title + short footer + B2-lite defer (issue #34941 posted,
> read-back verified); **all 8 items below at their stated recs** (1c 2a 3a 4a 5a 6a
> 7a 8a) via the "go with recs" delegation; lane C dispatch+merge ratified ("3 rec").
> The implementation/measurement lanes these ratifications gate are dispatchable on
> user steer (PLAN.md decision entry of the same date).

1. **KV default tier for the shipped profiles**: (a) keep f16 (the 45.16
   baseline cell is f16-KV); (b) adopt q8_0 as the KV default per the
   kv-quant RECOMMEND-ON (decode-neutral -0.53%, PPL-lossless -0.01%, +50%
   servable KV, reopens 140k x2); (c) q8_0 default + q4_0 as the documented
   very-long-context capacity option (393,216 tok = 1.5x). **Rec: (c)** —
   results/kv-quant/README.md Recommendation + results/kv-q4/README.md §Verdict.
2. **ngram default posture**: (a) per-workload-class guidance only (profile-
   level opt-in; serve-code carries the preset ON; generic serving stays OFF);
   (b) global tree-default flip for code workloads. **Rec: (a)** — the record
   leaves the default-flip to parent/user (results/ngram-spec/README.md
   Recommendation); lane A (ngram productization) is in flight and its preset/
   guardrail work is the input; no global flip before it lands.
3. **MTP latency-mode exposure**: (a) opt-in profile only (serve-latency);
   (b) additionally expose the spec flag for operator ad-hoc use. **Rec: (a)**
   — results/mtp-posture-memo/README.md H-2 (opt-in, not deleted, not default).
4. **Packaging form**: (a) repo + scripts + docs + formalized release stamp
   (current shape); (b) a packaged binary release artifact. **Rec: (a)** —
   the tree-pin recipe is the versioning story; no binary packaging demand
   recorded.
5. **Public-narrative scope**: (a) publish the censored measured ledger at
   release (§6 list + README narrative); (b) hold the public narrative until
   lanes A/C land. **Rec: (a)** — the ledger is committed and public-safe in
   censored form; the honesty signals (retired anchor, closed negatives) are
   the story.
6. **BIOS PL1 15W persistence**: (a) user sets BIOS OC Tweaker -> Long
   Duration Power Limit 15W at next host touch (verify the runtime value
   first — the 03:50Z reboot may have reverted it); (b) keep runtime-only 15W
   (reverts at every boot). **Rec: (a)** — docs/ROADMAP-20261216.md §F;
   host levers are user-owned.
7. **HF source archive (113.6G, SHARD-KEEP policy; 43G disk free)**: (a) keep
   until the quality axis reopens (multi-tier re-quant enabler); (b) archive/
   delete now for disk headroom. **Rec: (a)** — decision parked with the
   quality axis per docs/ROADMAP-20261216.md §F/§E.
8. **Quality-axis parked options (imatrix checkpoint-retry, per-tier PPL)**:
   (a) stay parked per the 2026-12-16 decision (the 16G RAM event relieves
   the wall but changes no decision); (b) reopen now that guest RAM is 16G.
   **Rec: (a)** — docs/ROADMAP-20261216.md §E ("parked, not dead").

---

Memo status: DRAFT of record, lane D. Landing = this PR + the PLAN.md OUTCOME
entry; the §7 ratifications gate every implementation lane above.
