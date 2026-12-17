# OPERATOR — the release operator doc set (knob semantics, determinism contract, capacity map, performance map, known-issues ledger)

STATUS: SKELETON (operator-docs + packaging lane, 2026-12-17; docs/PLAN.md
decision log 13:5xZ dispatch entry). Grows in follow-up commits; every
quantitative claim will cite its committed record (file + section), with
evidence-level stamps (MEASURED verdict-grade / REPORT-ONLY / SPEC) and
window-class/era caveats carried.

Built from the memo §2 outline (docs/PRODUCT-CONSOLIDATION-20261216.md §2,
lines 114-318 — each section below names the record it is built from) + the
§3 known-issues ledger (memo §3, lines 319-334) + the lane findings since
(lane A ngram productization PR #115, lane C batch-first PR #117).

Companions: docs/SERVING.md (the serving-layer design of record),
docs/PACKAGING.md (the install/packaging recipe + release stamp),
docs/RELEASE-GATES.md (the verification-gate spec),
scripts/data/serving_profiles/*.yaml (the frozen profile set — the launch
surface).

## 0. The frozen profile set (the launch surface)

The profile is the ONLY launch surface (docs/SERVING.md §3-4 — config-as-data:
`scripts/data/serving_profiles/*.yaml` + `scripts/serving_config.py` validate/
build + `scripts/serving_dev.sh` serve/smoke/stop). Strict schema (unknown
keys are ERRORs), policy rules carry pin citations, env knobs carry
`pending|validated|rejected` status fields (docs/SERVING.md §7), and the
suite is the regression anchor (scripts/test_serving_config.py — 151/151
with the frozen product set's `t_product_profiles` coverage; self-check
18/18). The frozen product set (the 4 profiles this lane adds) implements
memo §1's shapes on the §7.2-ratified knob matrix; the batch family (5
profiles, ports 8123-8127) implements the lane-C batch-first phase
(results/batch-first/README.md §"Profile implementation").

### 0.1 Profile inventory

| profile | port | class | spec | KV | geometry | basis cell (record) |
|---|---|---|---|---|---|---|
| slice-parity | 8100 | regression anchor (verified engine-slice config; NOT a serving recommendation) | draft-mtp n_max 2 | f16 | np1 x 8192 | docs/ENGINE-SLICE.md §4 + results/2026-12-08-engine-slice/README.md |
| serving-dev | 8120 | productized single-stream DEV increment | draft-mtp n_max 2 (env graph knob status=pending) | f16 | np1 x 8192 | scripts/data/serving_profiles/serving-dev.yaml (dev-increment posture; the frozen generic anchor is serve-product) |
| serve-batch-echo | 8123 | batch-first, decode-bound stacking (echo class) | ngram def preset ON | f16 | np2 x 4k (ctx 8192) | +133.7% agg / +135.9% per-slot @ acc 0.952 (results/ngram-product/README.md campaign N attempt-3); +273.05% @ acc 1.000 (results/batch-first/README.md b2-4k) |
| serve-batch-long | 8124 | batch-first, W4 batch-win class | OFF (pre-populated one-flag opt-in) | f16 | np2 x 32k (ctx 65536) | W4 ladder +11.63/+34.84/+53.88% @32k/64k/96k np2 (results/sparse-fa-w4-ext/README.md campaign table) |
| serve-batch-140k | 8125 | batch-first, W4 long-context class | DEFER (acceptance-gated) | f16 | np1 x 140k (ctx 143360) | +149.84% @140k x1 (results/w4-remaining-cells/README.md R140_1B); 28.58 t/s servability (results/batch-first/README.md b1-140k) |
| serve-batch-deep | 8126 | batch-first, capacity tier | OFF (pre-populated) | q8_0 (q4_0 np4 x 96k variant documented) | np2 x 140k (ctx 286720) | q8_0 286,720 FEASIBLE mini 40.4 t/s np2 (results/kv-quant/README.md Q140_2); 20.44 t/s (results/batch-first/README.md b2-140kq8); q4_0 393,216 = 17.69 t/s np4 (results/batch-first/README.md b4-96kq4) |
| serve-batch-wide | 8127 | batch-first, batch-capacity class | OFF (pre-populated) | f16 | np4 x 8k (ctx 32768) | +8.6% single->4 streams, plateau np4 -0.9% (results/sparse-fa-w4-ext/README.md stacking section); b8 cells 22.14/48.10 t/s (results/batch-first/README.md) |
| **serve-product** | **8128** | FROZEN generic single-stream anchor | OFF (MTP/ngram/graphs) | q8_0 | np1 x 8192 | anchor cell tg128 45.16±0.08 / pp512 741.44±8.73 (results/2026-12-12-host-tuning-baseline/README.md addendum 2026-12-13; f16-KV measurement basis — §0.3) |
| **serve-latency** | **8129** | FROZEN opt-in MTP latency mode (§7.2 3a) | draft-mtp n_max 2 | q8_0 | np1 x 8192 | envelope 47.1-47.3 t/s @ 0.775-0.788 acceptance (results/mtp-posture-memo/README.md §2.3 E9/E10; f16-KV basis — §0.3); best-effort determinism ONLY (§2) |
| **serve-code** | **8133** | FROZEN code/structured class (§7.2 2a) | ngram def preset ON (24/48/64 via --spec-default) | q8_0 | np1 x 4096 | +253.22% all-rep / +310.9% steady @ 100.0% acceptance (results/ngram-spec/README.md results table); reproduced +251.57%/+311.1% (results/ngram-product/README.md campaign S) |
| **serve-longctx** | **8134** | FROZEN very-long-context class (§7.2 1c) | DEFER (acceptance-gated) | q8_0 (q4_0 393,216 option documented) | np1 x 140k (ctx 143360) | W4 +149.84% @140k x1 load-bearing (results/w4-remaining-cells/README.md R140_1B); q8_0 286,720 / q4_0 393,216 frontier (§3) |

### 0.2 Port map of record

8081 user service / 8097-8099 campaign + probe ports (batch_first_campaign
8097; campaign_allover + probes 8099) / 8100 slice-parity (engine_slice
default) / 8120 serving-dev / 8121-8122 RESERVED for a future ngram-class
profile (lane A proposal — docs/BATCH-FIRST-DESIGN-20261216.md §"Port
allocation") / 8123-8127 the serve-batch family / **8128 serve-product /
8129 serve-latency / 8133 serve-code / 8134 serve-longctx** (the frozen
product set — this lane) / 8130-8132 scripts/mtp_dv_validate.sh dry-run
defaults. Campaign-time transient ports (8202-8209, 8215-8217 class) belong
to the w4/kv campaign OUT trees and are not profile reservations. The
dispatch's "8128-8131 free" was CORRECTED on verification: 8130-8132 are
claimed by mtp_dv_validate.sh, so the frozen set takes 8128/8129 + 8133/8134
(test-asserted no-collision: t_product_profiles).

### 0.3 KV-tier reconciliation (the §1 matrix row vs the §7.2 1c ratification)

Both sources, explicitly:

- docs/PRODUCT-CONSOLIDATION-20261216.md §1 frozen-matrix row (line 73,
  written PRE-ratification): "f16 default for the shipped baseline profiles;
  q8_0 RECOMMEND-ON as the KV default; q4_0 = documented very-long-context
  capacity option".
- docs/PRODUCT-CONSOLIDATION-20261216.md §7.2 item 1c (RATIFIED 2026-12-16
  ~18:12Z, "go with recs" delegation — PLAN.md 18:12Z decision-log entry):
  "(c) q8_0 default + q4_0 as the documented very-long-context capacity
  option" (393,216 tok = 1.5x f16).

IMPLEMENTED POSTURE (this lane): **q8_0 = the shipped KV default** for the
frozen product set (all 4 new profiles carry `-ctk q8_0 -ctv q8_0`);
**q4_0 = the documented very-long-context capacity option** (serve-longctx's
documented variant at the 393,216-token ceiling; §3 capacity map); **f16
remains the MEASUREMENT BASIS of the anchor cell** — the anchor tg128
45.16±0.08 / pp512 741.44±8.73 was measured with f16 KV
(results/2026-12-12-host-tuning-baseline/README.md addendum 2026-12-13, QUIET
verdict-grade, build 653ee8573, tag f16-avx2-baseline), and the batch
family's basis cells are f16-measured likewise (serve-batch-echo/long/140k/
wide ship f16 to match their basis cells — lane C's honest-basis posture).
The q8_0 default is carry-safe because it is MEASURED decode-neutral:
-0.53% (44.31 vs 44.55 f16, 5 rounds QUIET), PPL-lossless -0.01%, +50%
servable KV (results/kv-quant/README.md Recommendation + Decode-effect
verdict set; results/kv-q4/README.md §Verdict). Every band/anchor citation
in this doc set that was f16-measured carries the basis note with it (the
profile YAMLs do the same) — the anchor interpretation carries to the q8_0
tier within the measured noise band, and no citation claims a q8_0-tier
measurement that was not run.

### 0.4 Guardrail rows (memo §1 lines 107-112 — carried in full)

1. **The ngram map persists across requests in a server instance** — it is
   per-instance state; one instance per workload class (mixing classes
   cross-contaminates the map — results/ngram-product/serving-profile-design.md
   §3.4). The config manager surfaces this as the spec/warm-map-disclosure
   WARN on every ngram-spec profile.
2. **First-request serving rate for the treo config is ~neutral** even though
   reps 2-3 read +15% (the warm-map artifact — results/ngram-spec/README.md
   finding 5; the cold first-request is NEGATIVE at every measured long-ctx
   size: -6.0%/-8.2%/-8.5%/-19.4% — results/ngram-product/README.md campaign
   L finding 2).
3. **Never quote treo as a first-request win** — the treo band is a serving-
   cache posture, not a first-request win (results/ngram-spec/README.md
   Recommendation; the ngram-product preset matrix carries the corrected
   robustness ranking: def is the robust 100%-acceptance preset in BOTH
   eras, treo is bimodal on short prompts).
4. **Stamp per-request map warmth as an experimental variable** (cold rep-1
   vs warm rep-2+ — the spec/first-request-stamp WARN; measurement runs stamp
   the request body AND the map-warmth state with every logged generation).

These four rows bind serve-code (the preset's product home) and every ngram
opt-in flip on any profile; the docs/OPERATOR.md §1 knob table and the
validate-time WARN rules are the enforcement surface.

## 1. Knob-semantics table (what FIRES vs what SELECTS a variant)

[STUB — built from memo §2.1 (lines 120-164). Content: the #90 gate-chain
lesson (master GGML_SYCL_SPARSE_FA = FIRING gate fattn-sparse.cpp:472;
T-knob = VARIANT selector; cites results/sparse-fa-w4-master-flip/README.md
§2); the full knob table (every frozen knob row from memo §1's matrix with
its citation: SPARSE_FA / SPARSE_FA_T / MARGIN / DEBUG / FEP2 / INT2 / FP16M /
ENABLE_GRAPH / RT_INDEXER / GGML_MOE_PERSISTENT / --spec-type draft-mtp /
--spec-type ngram-mod + --spec-default / -ctk/-ctv / -ot per_layer_token_embd
+ --ple); the operator rules (env allowlist + status field docs/SERVING.md §7;
FIRING-vs-VARIANT discipline + the UNSET-arm rule; build flags are not
runtime knobs; request body = experimental variable).]

## 2. Determinism contract

[STUB — built from memo §2.2 (lines 166-191). Content: MTP-OFF = the contract
of record (docs/SERVING.md §6.1); the stock intermittent class (stock
0570c9701 PASS 3/3 then DIVERGED 3/3 ten minutes later — results/
2026-12-09-quiet-campaign/ §6.5-6.7); the n>=2-3 sessions rule (the
lottery-ticket lesson); W4 determinism identity (tokens_sha holds in every
measured cell — results/sparse-fa-w4-ext/ + results/sparse-fa-w4-adopt/ 7/7
gates); probe discipline (cache_prompt=false + explicit temp0/seed per
request).]

## 3. Capacity map (servable KV frontier + memory walls)

[STUB — built from memo §2.3 (lines 193-245) + the batch-first frontier
extension. Content: the frontier table (f16 >196,608 <=262,144 / q8_0 286,720
= 20.44 t/s / q4_0 393,216 = 17.69 t/s — results/batch-first/README.md +
results/sparse-fa-w4-ext/FRONTIER-MAP.md + results/kv-quant/ +
results/kv-q4/README.md §(a)); the servable batch geometries + honest closes
(140k x2 not servable on f16; the b2-96k-def f16+spec VMM OOM MEASURED-NO-RATE
honest close — results/batch-first/README.md); the three memory walls (16 GB
VRAM wall; guest-RAM wall incl. the 9.4G->16G event; decode-neutral-at-depth
— the A100 55%-penalty non-reproduction); KV/token modelled values + the
measured-bracket caveat.]

## 4. Performance map (baseline + win bands + tok/J)

[STUB — built from memo §2.4 (lines 247-317) + results/batch-first/ +
results/ngram-product/. Content: the anchor (tg128 45.16±0.08 / pp512
741.44±8.73 QUIET verdict-grade — results/2026-12-12-host-tuning-baseline/
README.md addendum 2026-12-13; prior-era rows + the true-quiet band
44.02-44.97 #79 lineage); the W4 win ladder (+11.63/+34.84/+53.88% @32k/64k/
96k np2 + 140k x1 +149.84% — results/sparse-fa-w4-ext/ +
results/w4-remaining-cells/README.md R140_1B); the ngram workload-class bands
(+253.22%/+310.9% echo class; the batch-first acceptance-dependent verdict
+262.82%/+273.05% vs -1.62/-0.05/-11.01% low-acceptance —
results/ngram-spec/ + results/ngram-product/ + results/batch-first/README.md);
the composite (+8.7%, BELOW-50 band — results/campaign-allover/README.md §2.3-
2.4); tok/J ~0.85 pkg-rail rule (the rail must be quoted with every number);
the headroom context (~124 t/s roofline = MODELLED).]

## 5. Known-issues ledger

[STUB — built from memo §3 (lines 319-334) distilled + the lane findings.
Content: the 8 memo rows (bf16 conv2d-dw gap / PPL-RAM walls / determinism
intermittent / host-sharing coordination / BIOS PL1 persistence / disk
hygiene / W4 frontier closes / W4 short-census artifact class) + the lane
additions: the batch-first honest-close list (b2-96k-def MEASURED-NO-RATE —
never laundered), the persistent-MoE-op NOT-FIRED note (n_tokens==1 emission
gate src/llama-graph.cpp:2481 — a B=1 lever; census inconclusive-by-instrument),
the determinism caveats. Every row cites the record that owns it.]