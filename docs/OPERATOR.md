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

[STUB — grows next. Content: the profile inventory table (the 7 existing +
the 4 new frozen profiles: name / port / workload class / spec posture / KV
tier / basis-cell citation); the port map (8081 user / 8097-8100 probes+slice
/ 8120 serving-dev / 8121-8122 reserved ngram-class / 8123-8127 batch family /
8130-8132 mtp_dv_validate dry-runs / 8128+8129+8133+8134 the frozen product
set); the KV-tier reconciliation note (memo §1 matrix row vs §7.2 1c
ratification — cites BOTH sources + the anchor-honesty citation:
results/2026-12-12-host-tuning-baseline/README.md addendum;
results/kv-quant/README.md Recommendation; results/kv-q4/README.md §Verdict);
the guardrail rows from memo §1 lines 107-112 (ngram map persists across
requests in a server instance; first-request treo rate ~neutral; never quote
treo as a first-request win; stamp per-request map warmth as an experimental
variable).]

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