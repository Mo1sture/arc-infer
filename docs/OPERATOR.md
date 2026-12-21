# OPERATOR — the release operator doc set (knob semantics, determinism contract, capacity map, performance map, known-issues ledger)

STATUS: IMPLEMENTED (operator-docs + packaging lane, 2026-12-17; docs/PLAN.md
decision log 13:5xZ dispatch entry; memo §7 checklist items 1/3 — the §2
operator-doc set + the §3 known-issues ledger). Every quantitative claim
cites its committed record (file + section), with evidence-level stamps
(MEASURED verdict-grade / REPORT-ONLY / MODELLED / SPEC) and window-class/
era caveats carried. Companion deliverables of the same lane: the frozen
profile YAMLs (scripts/data/serving_profiles/serve-{product,latency,code,
longctx}.yaml), docs/PACKAGING.md (the §5 packaging recipe + the formalized
release stamp), docs/RELEASE-GATES.md (the §7.1 item-5 verification-gate
spec — SPEC-ONLY, for the follow-up host measurement lane).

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
| **serve-product** | **8128** | FROZEN generic single-stream anchor | OFF (MTP/ngram/graphs) | q8_0 | np1 x 8192 | anchor cell tg128 45.16±0.08 / pp512 741.44±8.73 (results/2026-12-12-host-tuning-baseline/README.md addendum 2026-12-13; f16-KV measurement basis — §0.3) — the frozen geometry's PROVENANCE cell; the anchor of record moved post-T1-sync to the stamped reference 1065.64/47.37 (§4.1, ratified 2026-12-21) |
| **serve-latency** | **8129** | FROZEN opt-in MTP latency mode (§7.2 3a) | draft-mtp n_max 2 | q8_0 | np1 x 8192 | envelope 47.1-47.3 t/s @ 0.775-0.788 acceptance (results/mtp-posture-memo/README.md §2.3 E9/E10; f16-KV basis — §0.3); best-effort determinism ONLY (§2) |
| **serve-code** | **8133** | FROZEN code/structured class (§7.2 2a) | ngram def preset ON (24/48/64 via --spec-default) | q8_0 | np1 x 4096 | +253.22% all-rep / +310.9% steady @ 100.0% acceptance (results/ngram-spec/README.md results table); reproduced +251.57%/+311.1% (results/ngram-product/README.md campaign S) |
| **serve-longctx** | **8134** | FROZEN very-long-context class (§7.2 1c) | DEFER (acceptance-gated) | q8_0 (q4_0 393,216 option documented) | np1 x 140k (ctx 143360) | W4 +149.84% @140k x1 load-bearing (results/w4-remaining-cells/README.md R140_1B); q8_0 286,720 / q4_0 393,216 frontier (§3) |

### 0.2 Port map of record

**8080 = the DEPLOYED user-facing serving instance** (the :8080 longctx
serving — see the reconciliation below) / 8081 user service (the
docs/SERVING.md-era allocation — see the reconcile note) / 8097-8099
campaign + probe ports (batch_first_campaign 8097; campaign_allover + probes
8099) / 8100 slice-parity (engine_slice default) / 8120 serving-dev /
8121-8122 RESERVED for a future ngram-class profile (lane A proposal —
docs/BATCH-FIRST-DESIGN-20261216.md §"Port allocation") / 8123-8127 the
serve-batch family / **8128 serve-product / 8129 serve-latency / 8133
serve-code / 8134 serve-longctx** (the frozen product set — the product
launch surface) / 8130-8132 scripts/mtp_dv_validate.sh dry-run defaults.
Campaign-time transient ports (8202-8209, 8215-8217 class) belong to the
w4/kv campaign OUT trees and are not profile reservations. The dispatch's
"8128-8131 free" was CORRECTED on verification: 8130-8132 are claimed by
mtp_dv_validate.sh, so the frozen set takes 8128/8129 + 8133/8134
(test-asserted no-collision: t_product_profiles).

**RECONCILIATION (added 2026-12-21, productize/release-cut lane final pass):
the frozen profile set vs the DEPLOYED user-facing instance.** Two distinct
surfaces exist in the records; operators must not conflate them:

1. **The frozen profile set (8128/8129/8133/8134)** = the product launch
   surface of the release: the documented per-class launches via
   scripts/serving_config.py + scripts/serving_dev.sh (the §0.1 inventory;
   validate 0 ERROR each at release time —
   results/release-gate-t1sync-20261221/release-stamp.txt profiles field).
2. **The deployed user-facing serving instance (:8080)** = the operator's
   operational longctx serving: bind 0.0.0.0:8080 per the USER DIRECTIVE
   (LAN-exposed — the deviation is recorded in the deploy copy
   results/t1-sync-20261220/raw/run-20261220/serve-longctx-max.yaml:2, whose
   header note reads "8080 is unclaimed in the port map of record; 8081 =
   user service"), launched via the redeploy-longctx-max-r2.sh script with
   PID-file discipline (~/arc-infer-serving/server-longctx-max.pid; the
   restore verification = /health 200 + pidfile==live PID + geometry lines —
   results/release-gate-t1sync-20261221/README.md §8;
   results/t2-stack-20261221/README.md §4). Geometry: n_ctx_slot=286720 +
   q8_0 KV (the q8_0 capacity-class geometry — §3), running the STAMPED
   T1-sync build. It is a host-side user deployment OUTSIDE the frozen
   profile system (NOT a profile launch): the profile set ships as the
   documented per-class launch surface; the :8080 instance is what the user
   actually serves on, on the same stamped build. The PORT FACT of record
   for every host-facing lane: ":8080, NOT 8128" (docs/PLAN.md 2026-12-21
   entries; results/morning-brief-2026-12-21.md §f).
3. **The 8081 entry** = the docs/SERVING.md-era user-service allocation
   (docs/SERVING.md:174). The deployed LLM serving listens on :8080 in
   EVERY current record (the gate/t2/brief records above). What (if
   anything) occupies 8081 today is host-side state — NOT verifiable
   desk-side (the host was owned by the sibling measurement lane at
   release-cut time). **USER-DECISION/VERIFY item (recorded, never silently
   rewritten):** at the next host touch, confirm whether 8081 still carries
   a service; until then the deploy copy's recorded note ("8081 = user
   service") stands as the entry's provenance, and the :8080 deploy stands
   as the user-facing instance of record.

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

The central operator table: for every knob, whether it gates FIRING (whether
the path runs at all), selects the VARIANT (which kernel/config runs when it
fires), or is tuning/diagnostic-only. The governance lesson is the #90
gate-chain trace (results/sparse-fa-w4-master-flip/README.md §2 — the complete
eligibility-gate chain traced in source before the master flip landed):

- **`GGML_SYCL_SPARSE_FA` (master) = the FIRING gate.** `sparse_fa_enabled()`
  returns it ONLY (fattn-sparse.cpp:17-19); the caller gate is
  `fattn-sparse.cpp:472` (`if (!sparse_fa_enabled() || !sparse_fa_applicable(...))
  return false;`). Default-ON (unset = on) since PR #90 — the flip touched
  BOTH default sites (static-init ggml-sycl.cpp:163 + env-fallback :502).
- **`GGML_SYCL_SPARSE_FA_T` = the VARIANT selector** — it selects the variant
  once the master fires (default-ON since PR #84; sites :165/:504).
- The census found EXACTLY 4 sparse knobs (master / T / MARGIN / DEBUG) —
  **no third default-off knob gates the path**; the shape/physics gates
  (`sparse_fa_applicable`: T-gate :214, stream-gate :218-220, MIN_RATIO/
  MARGIN) are eligibility CONDITIONS, not knobs, and are unchanged by flips.
- The #84 residual-dependency class is the cautionary tale: flipping ONLY the
  T-knob (a VARIANT selector) left the path gated behind the still-default-off
  master — a variant flip that never fires. A default-flip must therefore
  trace the COMPLETE chain and record which knob gates FIRING vs selects the
  VARIANT (docs/RELEASE-GATES.md Gate A makes this a pre-release gate).

### 1.1 The frozen knob table (every memo §1 matrix row, with citations)

| knob / flag | role | frozen default | citation |
|---|---|---|---|
| `GGML_SYCL_SPARSE_FA` | **FIRING gate (master)** — `sparse_fa_enabled()` returns it ONLY; caller gate fattn-sparse.cpp:472 | ON (unset = on) | results/sparse-fa-w4-master-flip/README.md §2 (static-init ggml-sycl.cpp:163 + env-fallback :502, both flipped by PR #90); memo §1 matrix line 65 |
| `GGML_SYCL_SPARSE_FA_T` | **VARIANT selector** (T-knob) — selects the variant once the master fires | ON | results/sparse-fa-w4-master-flip/README.md §2 (#84 flip; sites :165/:504); memo §1 line 66 |
| `GGML_SYCL_SPARSE_FA_MARGIN` | tuning parameter (256) | 256 | results/sparse-fa-w4-master-flip/README.md §2 (:166/:505); memo §1 line 67 class |
| `GGML_SYCL_SPARSE_FA_DEBUG` | **DIAGNOSTIC-ONLY** — log-emission guards (:529/:651), never eligibility gates | 0 | results/sparse-fa-w4-master-flip/README.md §2 (census: exactly 4 knobs); memo §1 line 68 class |
| shape/physics gates (`sparse_fa_applicable`: T-gate :214, stream-gate :218-220, MIN_RATIO/MARGIN) | NOT knobs — eligibility conditions, unchanged by flips | n/a | results/sparse-fa-w4-master-flip/README.md §2 |
| `GGML_SYCL_FEP2` (F-EP2 codebook dot) | variant gate | OFF (adoption hold) | results/fe-p2-e2e-r5/RESULTS.md (verdict-grade +0.09% NEUTRAL, FLIP-GATE STAYS-OFF); results/int2-e2e/README.md (common.hpp:856 default); memo §1 line 68 |
| `GGML_SYCL_INT2` (native INT2 DPAS expert) | variant gate | OFF (adoption hold) | results/int2-e2e/README.md (steady-set +0.73% < +3.0% gate => STAYS-OFF; kernel +123-151% lab win does not convert — the dispatch-bound lesson); memo §1 line 69 |
| `GGML_SYCL_FP16M` (fp16-packed 2-bit) | variant gate | OFF (kernel-level negative) | results/fp16-packed-2bit/README.md (ESIMD-bound routes -29.7% to -41.8% vs v1b control, all shapes both passes); memo §1 line 70 |
| `GGML_SYCL_ENABLE_GRAPH` (graph capture) | build/runtime graph-capture gate | OFF (refuted — KEEP-OFF) | docs/SERVING.md §7 UPDATE 2026-12-09 (+10-15% bench claim REFUTED: serving +1.29% / VAL -0.3% / UD -1.1% verdict-grade); results/2026-12-09-quiet-campaign/ §6.8; memo §1 line 71 |
| `GGML_RT_INDEXER` (RT-indexer path) | opt-in RT-indexer path gate | OFF (E2E neutral) | results/rt-sparse-attn-engine/ (NEUTRAL -0.5% @ tg128, QUIET 12/12 verdict-grade); memo §1 line 72 class |
| `GGML_MOE_PERSISTENT` (persistent MoE decode core) | variant gate — ships available, NEVER defaulted on | OFF | scripts/serving_config.py ENV_KNOBS (env read src/llama-context.cpp:347, emission gated src/llama-graph.cpp:2464-2490, decode n_tokens==1); results/persistent-engine-core/ (B=1 NO-GO -6.7%); results/batch-first/README.md (NOT-FIRED under batch decode, +0.68% REPORT-ONLY — a B=1 lever; the census is inconclusive-by-instrument: llama-server emits no SCHED_DEBUG dumps) |
| `--spec-type draft-mtp` / `--spec-draft-n-max` | MTP drafting (server flags; the model's own head auto-loads) | OFF (opt-in via serve-latency only — §7.2 3a) | docs/SERVING.md §2 table (common/speculative.cpp:73-85; common/arg.cpp:854, 4223-4231); results/mtp-posture-memo/README.md H-1/H-2; memo §1 line 73 class |
| `--spec-type ngram-mod` / `--spec-default` preset (24/48/64) | ngram/prompt-lookup speculation (server flags; --spec-default is self-contained) | OFF (per-workload-class guidance — §7.2 2a; serve-code carries the preset ON) | results/ngram-spec/README.md (the tree's 24/48/64 default preset; Recommendation); results/ngram-product/README.md (preset matrix); common/arg.cpp:4847-4856 (--spec-default); memo §1 line 74 class |
| `-ctk` / `-ctv` (KV cache type) | KV cache type selector (f16 / q8_0 / q4_0 among the pin's 10 types) | **q8_0 shipped default (§7.2 1c ratified); f16 = the measurement basis of the anchor cell; q4_0 = documented very-long-context option (393,216)** | results/kv-quant/README.md Recommendation (q8_0: decode-neutral -0.53%, PPL-lossless -0.01%, +50% servable KV, reopens 140k x2) + results/kv-q4/README.md §Verdict (q4_0 capacity option; the 2.0x/524,288 bracket refuted in 3 slot configs); memo §1 line 75 row (pre-ratification text) reconciled per §0.3 |
| `-ot per_layer_token_embd=CPU` + `--ple` | PLE table placement (host-resident part-2) | REQUIRED in serving (the split-topology convention) | docs/MODEL.md (model identity table); docs/ENGINE-SLICE.md §3.4; common/arg.cpp:2740-2744; memo §1 line 76 class |

### 1.2 Operator rules (the governance the records encode)

- **Env allowlist + status field** (docs/SERVING.md §7): only measured/
  documented knobs may appear in a profile (`ENV_KNOBS` in
  scripts/serving_config.py — unknown knob = ERROR `env/unknown-knob`); each
  knob carries `pending|validated|rejected` status, and enabling a `pending`
  knob at `1` WARNs (`env/pending-enable`) — validation state is versioned
  data (a flip is a one-line profile edit + commit). Apply-with-override:
  caller-set env WINS over the plan's values, reported never silent
  (`serving_dev.sh export_env_policy`) — that is how A/B control arms run.
- **FIRING vs VARIANT discipline**: a default-flip must trace the COMPLETE
  eligibility-gate chain in source and record which knob gates FIRING vs
  selects the VARIANT; a variant-knob flip can leave the path gated behind
  another default-off knob (the #84 residual-dependency class, resolved by
  #90). Zero-config verification needs an explicit UNSET arm mode — adoption
  instruments that pass every knob explicitly never test the flipped default
  (the #90 verifier's sp=unset arm; docs/RELEASE-GATES.md Gate A). Env-knob
  defaults typically live at TWO sites (static initializer + env-fallback
  read) — flip BOTH and re-trace the chain at both.
- **Build flags are not runtime knobs**: `GGML_SYCL_F16` and friends are
  compile-time (CMakeCache); the silent-FP32 trap is a build-flag trap, not a
  knob (docs/PACKAGING.md §4 — GGML_SYCL_F16=ON is REQUIRED; the FP32 default
  costs ~39% pp512, 705 -> 432, invisible in decode-only checks).
- **Request body = experimental variable**: determinism/measurement runs pin
  temperature=0 / seed / cache_prompt=false / n_predict per request and stamp
  them with the record (docs/SERVING.md §6 policy table;
  results/2026-12-08-mtp-attribution/README.md §Implications 4 — E2 showed
  sampling params change the economics; results/ngram-spec/README.md
  protocol section). The ngram map-warmth state is stamped too (§0.4 row 4).

## 2. Determinism contract

The contract of record (docs/SERVING.md §6.1, product contract 2026-12-09):

- **MTP-OFF = bit-exact greedy serving — the only stable cell.** It keeps the
  greedy-determinism contract recorded in docs/ENGINE-SLICE.md §5.1. The
  frozen product set honors it: serve-product / serve-code / serve-longctx
  are MTP-OFF (the contract cell); serve-latency is the opt-in best-effort
  exception (§7.2 3a). **W4 does not touch the contract**: tokens_sha
  identity holds in EVERY measured cell — e1fa852d239a86bf on all W4 rate
  arms (cross-build sha continuity for the geometry) + cen sha
  4f1439e9a8220728 = the #90 Z1/Z2 value (results/sparse-fa-w4-ext/README.md
  campaign section; results/sparse-fa-w4-master-flip/README.md §5 — the Z1
  master-UNSET and Z2 master=0-explicit arms produce the IDENTICAL sha =
  on-vs-off token match). #89 ADOPT-VERIFIED 7/7 hard gates include the
  determinism identity A4=A5=A6 + on-vs-off 100% token match
  (results/sparse-fa-w4-adopt/README.md).
- **MTP-ON = best-effort only.** Pinning sampling cannot make MTP-on
  bit-exact; the measured healthy-mode envelope is acceptance 0.775-0.788 @
  ~47 t/s serving decode (docs/SERVING.md §6.1;
  results/mtp-posture-memo/README.md §2.3 E9/E10 — 47.3 @ 0.788 + 47.1 @
  0.775, two agreeing samples). serve-latency advertises best-effort
  determinism ONLY and carries the §6 policy pieces (sampling pins, warmup
  lead, tail-risk note).
- **The stock intermittent class.** The patched tree diverged 3/3 in BOTH
  configs (slice-parity + serving-dev, quiet window — results/
  2026-12-09-quiet-campaign/ §6.5-6.7), while stock 0570c9701 proved
  INTERMITTENT: PASS 3/3 identical, then DIVERGED 3/3 ten minutes later under
  the same protocol/window -> fp/race class; the build axis is
  directional-not-decisive (docs/SERVING.md §6.1). Per-patch bisect was
  SKIPPED by user decision 2026-12-09 — the product answer IS the contract;
  a revisit stays cheap via the host stock worktree + warm ccache.
- **Probe discipline (the lottery-ticket lesson).** Determinism probes are
  lottery tickets on this stack: NEVER close a causal verdict on a single
  run — intermittent-class claims need n>=2-3 repeated sessions per build
  state (docs/SERVING.md §6.1; the recorded lesson: stock PASS 3/3 then
  DIVERGED 3/3 ten minutes later, same protocol/window). The measurement
  posture = cache_prompt=false + explicit temp0/seed per request
  (docs/SERVING.md §6 policy table; scripts/eval_harness.py run_greedy).
  The pre-release gate spec carries this as Gate B
  (docs/RELEASE-GATES.md §2 — n>=2-3 sessions per build state, the MTP-off
  cell, per-session build-state stamping).
- **The Gate B execution (2026-12-21, the release-gate lane —
  results/release-gate-t1sync-20261221/README.md §4): the identity class is
  CERTIFIED deterministic; the knife-edge is prompt-regime-dependent (a
  shipping caveat, documented not laundered).** The class-boundary control
  (build_prompt identity-class fixture @ 4k np1, n=3 fresh sessions,
  n_predict=64, temp0/seed1234/cache_prompt=false) came back **9/9
  token-identical (sha deeed9481c86d0ea)** — the contract HOLDS for the
  serving identity class on the shipping build. The pre-registered
  ppl_sample fixture cells (B1 4k / B2 286k) DIVERGED with the recorded
  lottery-ticket signature (single-token branch cascade at idx 10-40;
  recurring attractor streams; sometimes runs agree) — RECLASSIFIED
  knife-edge (record-not-gate, RELEASE-GATES.md §2.4) via a DISCLOSED
  rules-change (the pre-reg's "the bounded cells are the deterministic
  class" assumption was falsified FOR THAT FIXTURE; the control + the W-A
  build_prompt arms carry the deterministic class). **The operator-facing
  caveat: greedy determinism on this thinking-model stack is
  prompt-regime-dependent** — any bit-exactness claim on arbitrary prompts
  must re-prove its own regime (the n>=2-3-sessions rule above); the
  serving profiles use serving-representative prompts, not the adversarial
  PPL fixture.
- **The ngram map-warmth caveat is a determinism-adjacent experimental
  variable**: on ngram-spec profiles the map persists across requests (§0.4),
  so cold/warm reps are distinct experimental conditions — stamp map state
  with every logged generation (the spec/first-request-stamp rule).

## 3. Capacity map (servable KV frontier + memory walls)

The capacity table the operator doc ships. Every cell is a MEASURED server
load-success cell (FEASIBLE = load rc 0 + /health + mini-gen rc 0; INFEASIBLE
= load fail — the honest memory class); honest INFEASIBLE rows are included,
never dropped. The governing statement (results/kv-quant/README.md Verdict):
**the KV tiers convert to CAPACITY, not speed** — on Xe2 the "cut bytes"
insight buys servable KV (1.5x), not decode throughput (FA_DPAS reads
quantized KV natively, fattn.cpp:257 source-verified, so the byte cut does
not move tg128 either).

### 3.1 The servable-KV frontier (the tightened map of record)

| KV tier | servable total-KV frontier | vs f16 ceiling | record |
|---|---|---|---|
| f16 | > 196,608 and <= 262,144 tokens (measured bracket); 286,720 re-stamped INFEASIBLE | 1.0x | results/sparse-fa-w4-ext/FRONTIER-MAP.md + README frontier section; 286,720 re-stamp: results/kv-quant/README.md frontier table (F140_2) |
| q8_0 | measured max 286,720 (Q140_2 FEASIBLE — reopens the W4-closed 140k x2 cell, mini 40.4 t/s np2); bracket (286,720, 393,216] (Q96_4 INFEASIBLE) | up to ~1.09x measured max | results/kv-quant/README.md (frontier + Recommendation: RECOMMEND-ON drop-in default, decode-neutral -0.53%, PPL-lossless -0.01%, +50% servable KV); bracket tightening: results/kv-q4/README.md §(a) Reference brackets |
| q4_0 | **measured ceiling 393,216 tokens single-stream = 1.5x the f16 ceiling** (S393_1 np1 FEASIBLE, mini 8.76 t/s); bracket (393,216, 458,752] (S458_1 INFEASIBLE); 524,288 INFEASIBLE in THREE slot configs (np1/np2/np8) — the 2.0x bracket claim does NOT survive measurement | 1.5x | results/kv-q4/README.md §(a) capacity ladder (PR #107 follow-up; the wall is total-KV memory, not per-slot SSM-state overhead — the slot-count separation at 524,288 is decisive) |

The tightening story (why this table, not the earlier one): results/kv-quant/
README.md's frontier first bracketed q4_0 "up to 2.0x (524,288)"; the
results/kv-q4/README.md §(a) binary search refuted it — 458,752 INFEASIBLE
(np1), 524,288 INFEASIBLE in np1/np2/np8 alike -> the ceiling is 393,216
(1.5x), and the "~400k tokens" model claim holds. The per-token math note
below (§3.5) carries the same lesson: the MEASURED bracket, not the per-token
math, is the answer.

### 3.2 The batch-first frontier extension (results/batch-first/README.md)

The lane-C campaign (run-20261216, QUIET, w0 42.94 PASS floor 40) EXTENDED
the measured frontier past the f16 wall — the compressed-KV capacity cells
all FIT where the f16+spec cell OOM'd:

- **b2-140kq8** (np2 x 140k, q8_0, total-KV 286,720): **20.44 t/s** — the
  q8_0 tier measured FIT at the 286,720 ceiling (validates serve-batch-deep's
  canonical geometry + serve-longctx's tier).
- **b4-96kq4** (np4 x 96k, q4_0, total-KV 393,216): **17.69 t/s** — the q4_0
  tier measured FIT at the 393,216 ceiling (validates serve-longctx's
  documented q4_0 option).
- **b1-140k** (np1 x 140k, f16): 28.58 t/s single-stream servability at the
  f16 frontier cell.
- **np8 capacity cells**: b8-32kq8 (np8 x 32k q8_0, 262,144) = 22.14 t/s +
  b8-8k (np8 x 8k f16, 65,536) = 48.10 t/s — the np8 capacity verdicts
  (measured after PR open, folded into the record).
- **The honest close (MEASURED-NO-RATE, never laundered)**: b2-96k-def
  (np2 x 96k f16 + spec ON) CRASHED the server — SYCL VMM-pool allocation
  failure (ggml_sycl_pool_vmm::alloc -> ggml_sycl_error -> ggml_abort) + the
  startup `common_fit_params: failed to fit` warning. The 96k x2 f16 KV + the
  spec working memory exceeds the 16 GB card; the ctrl (no spec) fits
  (19.62 t/s), the def tips it over — a DETERMINISTIC capacity limit, not
  transient. This is the f16-KV+spec frontier at 96k np2; the compressed-KV
  cells above are the way past it (raw evidence: server-b2-96k-def.log,
  arm_index rc=7).

### 3.3 Servable batch geometries on 16 GB (f16 KV, W4 zero-config)

Servable (results/sparse-fa-w4-ext/README.md frontier section): **32k x2,
32k x4, 64k x2, 96k x2, 140k x1, 8k x8, 8k x4**. Honest closes (measured
product limits, not defects — the doc states them as the honest closes):
**140k x2 NOT servable on f16** (needs 286,720 > the 262,144 bracket), every
np4+ at 64k+, ALL np8 at grid ctx (32k+), ALL np16 (results/sparse-fa-w4-ext/
README.md frontier + stacking sections; results/w4-remaining-cells/README.md).
The q8_0 tier REOPENS 140k x2 (286,720 FEASIBLE, mini 40.4 t/s np2 —
results/kv-quant/README.md) and 32k x8 (262,144, mini 63.4 t/s np8); the q4_0
tier reaches 393,216 single-stream (results/kv-q4/README.md §(a)). The batch
capacity component stops at 4 streams: +8.6% single->np4, PLATEAU np4->np8
(-0.9%) — the finding is closed at np4 on f16 (results/sparse-fa-w4-ext/
README.md stacking section; verified results/w4-remaining-cells/README.md).

### 3.4 The three memory walls (the doc must separate them)

1. **16 GB VRAM wall (the card)**: the ~11 GiB model body (part-1 UD-IQ2_XXS)
   resident leaves a KV budget in [3.75, 5.00) GiB — the measured servable-KV
   bracket (results/sparse-fa-w4-ext/FRONTIER-MATH.md + FRONTIER-MAP.md).
   Tier note: Q3_K part-1 15.18 GiB is borderline vs B50 usable 15.09-15.93
   GiB (results/converter-quality-axis/tiers-extra/README.md VRAM-fit rows) —
   the VRAM-fit product pick is T2R IQ2_XXS (+12.55% PPL delta)
   (docs/QUANT-CO-DESIGN.md Recommendations #7; quality axis CLOSED
   2026-12-12 on the TYPE-PARITY FLOOR findings).
2. **Guest-RAM wall (the 9.4G -> 16G event)**: on the 9.4G guest, oversized
   model loads (26.7G VAL / 11.9G UD) drove page-cache reclaim churn that
   blocked QUIET stamps (results/bf16-gemv-pr34671/README.md window-quality
   caveat), and the long-ctx PPL ladder died on RAM (PPL32K rc=124 timeouts,
   PPL140K rc=134 bad_alloc — "the 140k-context KV alone needs tens of GB";
   results/kv-q4/README.md §(c)). The 2026-12-16 event (guest RAM 9.4G -> 16G,
   MemTotal 15778504 kB verified live; docs/ROADMAP-20261216.md §F +
   docs/PLAN.md 03:5xZ entry) RELAXED the page-cache-churn blocker —
   verdict-grade QUIET windows are more attainable (lane A hit the project's
   best probes 3.4-4.0s post-event; lane C hit 3.67s). What is STILL blocked:
   26.7G-class loads still exceed 16G guest RAM, so full-split / oversized-
   artifact PPL passes and long-ctx KV PPL remain RAM-bound; per-tier PPL +
   the imatrix checkpoint-retry stay PARKED pre-approved ("parked, not dead"
   — docs/ROADMAP-20261216.md §E; §7.2 item 8a ratified keep-parked).
3. **Decode-at-depth is NOT capacity-bound on Xe2**: q8_0/q4_0 decode is
   neutral at 64k AND 140k — clean-subset ratios -0.41% (q8_0) / -0.09%
   (q4_0) at 64k and -0.18% / +0.76% at 140k (results/kv-q4/README.md §(b)
   + Verdict; the clean-round within-round means -0.37%/-0.48% at 64k and
   -0.13%/+0.82% at 140k tell the same story). The A100's 55%-of-f16@64K
   per-step-dequant penalty does NOT reproduce — FA_DPAS reads quantized KV
   directly on Xe2 XMX (fattn.cpp:257 source-verified; the kernel census
   confirms the DPAS path: 90x DPAS decode on q8_0/q4_0 vs 90x VEC on f16 —
   results/kv-quant/README.md Mechanism). Capacity tiers cost capacity math,
   not decode rate. Worst-case min depth ratio across all measured cells:
   q8_0 -3.49% / q4_0 -2.08% (96k contention triple — contention-compressed,
   stamped) — both far inside the -15%/-20% gates.

### 3.5 KV/token math + the measured-bracket rule

Modelled values for the math section (results/kv-quant/README.md frontier
note): f16 22.0 KiB (arch) / 20.25 (measured anchor); q8_0 ~11.7 KiB; q4_0
~6.2 KiB. THE CAVEAT (results/kv-q4/README.md §(a) per-token math note): the
modelled q4_0 6.19 KiB/token footprint UNDERSTATES the effective load wall —
at 393,216 tokens the cache is ~2.4 GiB by the model, but the load wall lands
between 393,216 and 458,752 across types (f16 262,144 / q8_0 286,720 measured
maxima). **The measured bracket, not the per-token math, is the answer** —
the config manager's KV_CTX_CEILING (scripts/serving_config.py: f16 262144 /
q8_0 286720 / q4_0 393216) encodes exactly these measured ceilings, and the
spec/long-ctx-budget rule ERRORs any profile ctx beyond its tier's ceiling
(no extrapolation beyond the measured frontier).

## 4. Performance map (baseline + win bands + tok/J)

The performance table the operator doc ships. **Same-window rule**: numbers
are only comparable same-window (docs/ENGINE-SLICE.md §8 host-state-
volatility rule) — every row carries its window class + era, and cross-era
absolutes are never mixed (disagreements are recorded, not averaged —
results/batch-first/PRE-REGISTRATION.md §5). Evidence-level stamps:
MEASURED verdict-grade / REPORT-ONLY / MODELLED.

### 4.1 Baseline (the anchor cells — the stamped anchor of record + the historical lineage)

| metric | value | class/era | record |
|---|---|---|---|
| **pp512 (THE ANCHOR OF RECORD)** | **1065.64** (Gate-C re-anchor n=3 median; min 1063.79 max 1068.01) | QUIET verdict-grade, T1-synced era (the stamped build) | results/release-gate-t1sync-20261221/README.md §5 + release-stamp.txt verification field (ratified 2026-12-21 — the anchor of record) |
| **tg128 (THE ANCHOR OF RECORD)** | **47.37** (median; min 45.34 max 47.56) | same | same |
| T1-sync medians (the sync-lane basis) | 1056.07 / 46.83 | QUIET verdict-grade, T1-sync era | results/t1-sync-20261220/README.md §3 (the gate re-anchor reproduces them within +0.91%/+1.15%) |
| tg128 (the RETIRED pre-T1 anchor — HISTORICAL) | 45.16 ± 0.08 | QUIET verdict-grade, tuned-host era | results/2026-12-12-host-tuning-baseline/README.md addendum 2026-12-13 (build 653ee8573, tag f16-avx2-baseline: -cpu host passthrough + GGML_NATIVE=ON + GGML_SYCL_F16=ON; f16-KV measurement basis — §0.3) |
| pp512 (the RETIRED pre-T1 anchor — HISTORICAL) | 741.44 ± 8.73 | same | same addendum |
| prior era tg128/pp512 | 40.85 ± 0.41 / 705.29 ± 9.83 | QUIET, pre-passthrough era | same record's main table (build b2f3b8b0d) |
| Vulkan incumbent tg128 | 38.25 ± 0.50 | same era | same record (the SYCL-flip note: the tuned host favors the CPU-dispatch-heavy SYCL path) |
| true-quiet operational band | 44.02-44.97 | #79 lineage | cited as the quiet-band reference in results/sparse-fa-w4-ext/README.md gate arithmetic + results/w4-remaining-cells/README.md measurement base + docs/ARCHITECTURAL-RETHINK-20261212.md exit-anchor line |

**The lineage, stated BOTH ways (never laundered — the stale-snapshot
discipline; updated 2026-12-21, productize/release-cut lane — this table
previously carried the pre-T1 anchor as "the anchor", stale post-T1 +
post-ratification):** the RETIRED pre-T1 anchor (45.16±0.08 / 741.44±8.73,
build 653ee8573, tag f16-avx2-baseline) -> the T1 XMX/GEMM lever (the
4-commit upstream sync; the IQ2 formats move onto the XMX ESIMD grouped
GEMM — results/t1-sync-20261220/README.md) -> the STAMPED anchor of record
(1065.64 / 47.37, ratified 2026-12-21). Deltas: **+42.43% pp512 / +3.70%
tg128** on the sync-median basis (1056.07/46.83); +43.73%/+4.89% on the
Gate-C re-anchor basis — the prefill lever landed with NO decode regression
(the bisect record's sync-plan projection ~46-47 tg / ~1065 pp reproduced
digit-class-exact). The w0-class control on the stamped build: tg128 45.93
(>= 40 floor; results/release-gate-t1sync-20261221/README.md §5).

The retired pre-T1 anchor stays recorded as the historical cell of the
tuned-host era — its f16-KV measurement basis is the §0.3 anchor-honesty
reconciliation (the q8_0 shipped default carries within the measured noise
band, and no citation claims a q8_0-tier measurement that was not run);
the stamped build's tg128 47.37 sits ABOVE the ~45 t/s single-stream
product criterion (the exit anchor's decode component — met on the stamped
build; the phase-steering consequence is user-owned;
results/morning-brief-2026-12-21.md §b/§d). The >=2x / ~85 t/s
single-stream criterion was RETIRED as exhausted with the current kernel
set by user decision (2026-12-11 interview; memo §4) and stays recorded as
retired-and-unmet (the honesty signal).

### 4.2 The W4 win ladder (all verdict-grade, zero-config shipping state)

The win grows with context across the whole servable band (+0.9% @8k x1 ->
+149.8% @140k x1):

| cell | delta | record |
|---|---|---|
| 8k x1 | +0.9% (W1 ladder) | results/w4-remaining-cells/README.md (quoted ladder) |
| 32k x2 | +11.63% (agg 19.624 -> 21.907/22.418; drift 0.11%) | results/sparse-fa-w4-ext/README.md campaign table C_cont (PIT-CHECK 2 reproduces the #82 +13.44% band) |
| 64k x2 | +34.84% (15.365 -> 20.718; drift 0.27%) — EXCEEDS the #82 +13-18% @32k band | same, C_ext1 (census FIRED ns2=150/300) |
| 96k x2 | +53.88% (13.198 -> 20.309; drift 0.41%) | same, C_int |
| 140k x1 | **+149.84% (11.674 -> 29.167 t/s; drift 0.71%)** | results/w4-remaining-cells/README.md R140_1B (VERDICT-GRADE-POSITIVE, all arms QUIET 5.92-6.07, census FIRED 150/150) |
| 8k x4 / 8k x8 | neutral (gather-tax crossover): -0.17% / +0.76% (#91); +1.72% / +2.85% verdict-grade re-measures | results/sparse-fa-w4-ext/README.md C_stack4/C_stack8; results/w4-remaining-cells/README.md R08_4D (+1.72%, drift 2.44%, sha identity e1fa852d239a86bf) / R08_8B (+2.85%, drift 0.86%) |

- Context-scaling penalty cut by W4: OFF 32k->96k = -32.7% (19.624 ->
  13.198); ON = -8.4% (~3.9x cut) (results/sparse-fa-w4-ext/README.md
  conversion-band section). Product statement from the same record: with W4
  ON, serving 64k (20.718) or 96k (20.309) delivers MORE aggregate
  throughput than serving 32k WITHOUT it (+5.6% / +3.5%).
- Batch-capacity component: +8.6% single->4 streams, plateaus np4->np8
  (-0.9%) — the finding stops at 4 streams (same record stacking section;
  verified results/w4-remaining-cells/README.md).
- W4 isolate contribution (batch-first campaign): +14.02% decode @32k np2
  (def-vs-w4off clean isolate; consistent with the +11.63% ledger cell —
  results/batch-first/README.md verdict table).
- Determinism identity holds in EVERY cell (§2 — tokens_sha).

### 4.3 ngram workload-class bands (the acceptance-dependent conversion)

**The phase's core finding (results/batch-first/README.md "The conversion
band")**: the ngram verify-batch / dispatch-amortization lever's win is
**acceptance-dependent** — measured across two workload classes in one
campaign:

- **High-acceptance repetitive class** (P2 fib-echo, measured acceptance
  1.000): converts big — **+262.82% np1** (40.82 -> 148.09 t/s) /
  **+273.05% np2 aggregate** (51.57 -> 192.40 t/s) @ 4k; the batch regime
  AMPLIFIES it (results/batch-first/README.md b1-4k/b2-4k, VERDICT-GRADE-
  POSITIVE, QUIET w0 42.94). Reproduced on the np1 class: +253.22% all-rep /
  +310.9% steady (144.38 vs 40.88 / 180.06 vs 43.82) @ 100.0% acceptance,
  mean draft length 56.5-63.5 (results/ngram-spec/README.md results table,
  QUIET 22/22 arms, w0 45.09 = -0.16% vs the 45.16 baseline) + cross-era
  +251.57%/+311.1% (results/ngram-product/README.md campaign S, w0 44.37).
- **Low-acceptance long-ctx class** (L agentic-transcript proxy prompt,
  measured acceptance 0.09-0.34): does NOT convert — **-1.62% @32k** /
  **-0.05% @np4-32k** / **-11.01% @64k** (draft overhead without acceptance
  benefit; the 96k-f16+spec cell OOM'd — §3.2 honest close)
  (results/batch-first/README.md).

This validates the ratified per-class opt-in (§7.2 2a): a global flip would
tax the low-acceptance long-ctx class. The workload-class matrix of record
(results/ngram-product/README.md preset matrix):

| class | config | band | guidance |
|---|---|---|---|
| code/verbatim-echo (P2) | def (24/48/64) | +251.57%/+311.1% @ 1.000 (verdict-grade) | **RECOMMEND-ON — THE product preset** (robust: 100% acceptance in BOTH eras) — serve-code carries it |
| code/verbatim-echo (P2) | treo (48/2/128) | +347.26%/+466.0% on-pattern reps only — BIMODAL on short prompts (warm-map trajectory divergence; the merged era's +19.43% was mixed-mode dilution) | RECOMMEND-ON with the divergence caveat — def is the robust default, treo the max-lever option |
| style-following/formulaic (P4 — NEW class) | def | +30.53% (acc 0.649), steady +41.9% (verdict-grade) | RECOMMEND-ON — a real win class (map rides strong syntax, content diverges); def > treo (+5.28% below-bar) |
| prose/diverse (P1) | treo (warm cache only) | +13.54% all-rep; cold first-request +4.1% (warm-map artifact) | OFF for first-request serving; ON only with warm-cache disclosure (§0.4) |
| prose/diverse (P1) | def/short/k4v | below bar (+1.74-3.47% merged era) | OFF (neutral class) |
| JSON tool-calls (P3) | def | +2.33% (acc 0.500 — collapse class; min-excl -4.86%) | OFF (neutral; the escape-token class-break #33299 = the follow-up lever) |
| agentic-long-context (L proxy) | treo/def | 32k -0.3% NEUTRAL / 96k +11.1% (cold -8.2%, warm rep2 +29%) / 140k -9.8% NEGATIVE — acceptance collapses on the proxy (0.25-0.47); cold first-request negative at EVERY size; REPORT-ONLY cap (w0 39.70 < 40, rule fired as written) | **DEFER** pending a real-trace ~100k measurement (the named follow-up instrument); the PR #22168 author's real 3-7x class claim stays attributed to him (the proxy UNDER-estimates it — label stamped) |
| batch serving np2 bounded ctx (N@4k) | def | STACKS +133.7% aggregate (per-slot +135.9%, acc 0.952) | ON with batch mode — verify-batch x batch-mode additive in the decode-bound class (serve-batch-echo) |

Framing: this is the governing law's demonstrated CONVERTING class (verify-
batch speculation = a dispatch-amortizer) — workload-class-bounded, NOT a
generic single-stream t/s lift (docs/ROADMAP-20261216.md §A honest band;
memo §4). Draft-length guidance (MoE, dispatch-bound): LONGER drafts win —
measured n_max 64 (+251.6%) > 48-k4v (+177%) > 7 (+62.5%); the def preset is
the robust product choice.

### 4.4 Composite (stock -> all-on) + the MTP serving legs

(results/campaign-allover/README.md §2.3, verdict-grade QUIET, drift 3.0%):

- legA1 (composite headline): 40.89 -> 44.43 t/s = **+8.7%**.
- legA3 (same-binary runtime knobs): +11.3% — carries the entire composite;
  legA2 (tree-delta + F-EP1): -2.3% flat; additivity check EXACT:
  (1-0.023) x (1+0.113) = +8.7% = legA1.
- Decision band (§2.4): all_on_mean_tg128 = 44.43 -> **BELOW-50-60-CLASS
  (further kernel work needed)** — the composite did NOT reach the retired
  2x/~85 class (the anchor was redefined for exactly this reason — §4.1).
- MTP serving legs: legB1 (fusion prize on all-on) **-4.7%** / legB2 (MTP
  value on all-on) **-11.5%** — verdict-grade, both eras (prior eras -4.4%/
  -4.7%): MTP-on is net-NEGATIVE for serving throughput; MTP-OFF is the
  throughput product answer (§7.2 3a; results/mtp-posture-memo/README.md
  H-1/H-2 + E3/E4).

### 4.5 tok/J (rail-stamped — the rule: quote the rail with every number)

- Baseline decode: **~0.85 tok/J on the PKG rail** (tg512 40.44 t/s at 47.8W
  package over the decode window; avg card rail 68.7W near the 70W TBP, pkg
  47.2W — results/2026-12-12-host-tuning-baseline/README.md Results +
  Comparison sections).
- The old 1.378 tok/J was the THROTTLED state (20.16W pkg masking
  efficiency — same record caveat): healthy decode trades ~2.4x package
  power for ~2x throughput — absolute performance is much higher; per-token
  efficiency is lower because the GPU is working harder.
- Composite era: all-on bench arms 2.01-2.09 tok/J vs stock 1.89-1.92
  (+~8%, proportional to the t/s gain at similar pkg W); serving arms
  1.48-1.85 (results/campaign-allover/README.md plain-English summary +
  §2.1-2.2 arm tables).
- Rail methodology: energy2_input = pkg rail (tok/J attribution), energy1_
  input = card rail (context); µJ counters (docs/BASELINE.md power
  measurement methodology). **Every tok/J number carries its rail.**

### 4.6 Headroom context ("what's left")

- The ~124 t/s roofline class = 3.7x stock is a MODELLED ceiling from
  measured role rates, NOT a measured build (docs/QUANT-CO-DESIGN.md §7).
- The conversion-wall law (docs/ROADMAP-20261216.md §"The governing law";
  memo §0): the engine is dispatch-bound at B=1 (~1,900 dispatches/tok ~=
  the whole token period) and memory-bound elsewhere; individual op/kernel
  wins consistently DON'T convert to E2E; dispatch-count reduction converts
  only partially (~50-75% of modeled). The levers that DO convert are
  dispatch-AMORTIZERS: the batch regime (B>1) and verify-batch speculation
  (ngram proved the class — §4.3).
- The persistent-engine-core route at B=1 measured NO-GO (-6%; stage-3
  verdict on record — docs/ROADMAP-20261216.md off-roadmap + §C); the
  batch-first thesis rests on the acceptance-dependent spec band + the
  W4/compressed-KV capacity wins, NOT on the persistent op (§3.2/§5).
- The adoption-hold governance: component-proven kernels with undemonstrated
  or verdict-grade-NEUTRAL E2E effects stay behind opt-in knobs with default
  OFF (INT2 / F-EP2 / fp16-packed-2bit — §1.1 table rows; memo §0).

## 5. Known-issues ledger

The release's honest-issues register — a distilled version of memo §3 (lines
319-334) + the lane findings landed since (lane A #115, lane C #117). Every
row cites the record that owns it; the state column is the issue's live state
as of this writing.

| # | issue | state | record |
|---|---|---|---|
| 1 | **bf16 conv2d-dw gap** — the issue model's bf16 ple_conv1d weight reaches conv2d-dw (F32/F16-only assert) and crashes E2E on master-era trees in BOTH phases (prefill: prhead+prbase byte-identical = PRE-EXISTING, PR-neutral; decode: Arm D same assert). PR #34671 verified FIX-PARTIAL (op-level real+safe: bf16 nc kernel live ggml-sycl.cpp:2474 @19d9bfdf, branch-2 gate L4213, UT 240/240 bf16 + 298/298 f16 PASS; f16 PARITY: PR delta -0.31 t/s within noise) but the issue model's E2E is UNMEASURABLE until the conv gap closes. Arm E isolation proof: recast the issue tensor bf16->f16 -> E2E clean rc=0 (tg128 21.81±3.82, MARGINAL) = the conv gap is the SOLE E2E blocker. **B1 upstream filing DONE**: issue ggml-org/llama.cpp#34941 filed 2026-12-16T18:12:18Z (verification/status issue for the conv2d-dw bf16 gap post-#34391; read-back verified 12227 chars; DO-NOT-REPOST fingerprint recorded). The #34322 thread is CLOSED end-to-end (filed -> fixed -> verified FIX-PARTIAL+PARITY -> reply comment 7754113746 -> follow-up #34941). B2 engine-side patch DEFERRED behind B1 + design-stage band validation (the ESIMD unpack/mingle tax killed fp16-mingled -30-42%; value = model-class enablement, not a t/s win). | open, tracked (B1 filed; B2 deferred) | results/bf16-gemv-pr34671/README.md Verdict §1-6; docs/UPSTREAM-BF16-GEMV-GATE.md; docs/UPSTREAM-CONV2D-DW-BF16-GAP.md; PLAN.md 18:12Z entry |
| 2 | **PPL/RAM walls** — the 2026-12-16 RAM event (9.4G -> 16G, MemTotal 15778504 kB verified) RELAXED the page-cache-churn blocker that kept per-arm probes at 7.4-14.7s during the bf16-gemv lane — verdict-grade QUIET windows are more attainable (lane A 3.4-4.0s, lane C 3.67s stamps). STILL blocked: 26.7G-class oversized loads exceed 16G guest RAM; long-ctx PPL (32k rc=124 timeouts / 140k rc=134 bad_alloc on 9.4G; "needs a bigger-RAM machine") remains RAM-bound; per-tier PPL + imatrix checkpoint-retry stay PARKED pre-approved (§7.2 8a ratified keep-parked; "parked, not dead"). The q4_0 long-ctx PPL is UNMEASURED with it — the capacity tier ships with that caveat (the PR #107 gates q4_0 <= +1.5% / q8_0 <= +0.5% remain the acceptance bar for a bigger-RAM re-run). | mitigated + parked | §3.4 wall 2; results/kv-q4/README.md §(c); results/bf16-gemv-pr34671/README.md window-quality caveat; docs/ROADMAP-20261216.md §E/§F |
| 3 | **Determinism intermittent (stock tree)** — stock 0570c9701 PASS 3/3 then DIVERGED 3/3 ten minutes later, same protocol/window (fp/race class); patched tree systematic in BOTH configs; per-patch bisect SKIPPED by user decision — the product answer (the MTP-OFF contract, §2) IS the deliverable. Intermittent-class claims need n>=2-3 repeated sessions per build state (the lottery-ticket lesson; Gate B). | contract in force | docs/SERVING.md §6.1; results/2026-12-09-quiet-campaign/ §6.5-6.7; docs/RELEASE-GATES.md §2 |
| 4 | **Host-sharing coordination (chunker workstream)** — 5.45 shared again since 2026-12-15 (user directive); sibling ps-check discipline must cover the OTHER project's runtime signatures (docker/wine/qemu patterns — guest-visible load gets misattributed to host-neighbor when only arc-infer patterns are checked); three-way probe attribution (chunker-native-toolchain / host-neighbor / clean) per the bf16-gemv lane protocol; a live example: the campaign-allover run-2 blips were the chunker workstream's host activity, absorbed as DEFERRED by the gate. | standing protocol | docs/ROADMAP-20261216.md §F; results/bf16-gemv-pr34671/README.md host-state section; results/campaign-allover/README.md §1 window timeline |
| 5 | **BIOS PL1 persistence pending** — the 15W runtime value (powercap-set -p intel-rapl) may have reverted at the 03:50Z guest reboot; BIOS is still 12W/128s until the user sets OC Tweaker -> Long Duration Power Limit = 15W (TAU 128s). Guest powercap is EMPTY (intel_rapl loaded, no device node — the host PL1 is not guest-visible), so a guest reboot does not revert the host runtime value unless the host rebooted independently; a reverted PL1 would depress absolute rates — the w0 gate catches it (w0 < 40 => REPORT-ONLY cap), it is not laundered. Recorded as 'verify at next host touch' — host levers are user-owned (§7.2 6a ratified). | verify-pending | docs/ROADMAP-20261216.md §F; results/2026-12-12-host-tuning-baseline/README.md host state section; results/ngram-product/README.md power-cap-state note |
| 6 | **Disk hygiene** — 43G free (92% used); the 113.6G HF source (~/models/hf/, SHARD-KEEP policy, multi-tier re-quant enabler) is the obvious archive candidate — decision PARKED with the quality axis (§7.2 7a ratified keep-until-reopen). | parked | docs/ROADMAP-20261216.md §F; docs/PLAN.md 03:5xZ entry |
| 7 | **W4 frontier closes** — 140k x2 not servable on 16 GB (f16); np8 capacity plateaus np4 (-0.9%); all np16 not servable; the 8k class is the gather-tax crossover (neutral). These are measured product limits, not defects — the doc states them as the honest closes (§3.3). | closed-negative | results/sparse-fa-w4-ext/README.md frontier + stacking sections; results/w4-remaining-cells/README.md |
| 8 | **W4 short-census artifact class** — the np8 short-census INERT reading was a slot-trickle artifact (resolved: FIRES-AT-NS8, 430 lines, raw/np8probe/); future census instruments must use long-census (n_predict=64) or stamp the class REPORT-ONLY. | closed (instrument lesson) | results/sparse-fa-w4-ext/README.md C_stack8 row + np8probe resolution; docs/RELEASE-GATES.md §1 (the census rule) |

### 5.1 Lane findings added since the memo (lane A #115 + lane C #117)

| # | finding | state | record |
|---|---|---|---|
| 9 | **The batch-first honest-close list** — b2-96k-def MEASURED-NO-RATE (the np2 x 96k f16+spec device-memory OOM: SYCL VMM-pool alloc failure + `common_fit_params: failed to fit`; deterministic capacity limit; the ctrl cell is valid at 19.62 t/s). Explicit reason, never laundered into a neutral (§3.2). The campaign otherwise COMPLETED 20/20 (honest_closes.missing_arms empty; the np8 + frontier cells measured after PR open and folded in). | recorded (rule-8 style) | results/batch-first/README.md "The 96k device-memory frontier" + "Honest closes"; VERDICTS.json honest_closes |
| 10 | **The persistent-MoE-op NOT-FIRED note** — the persistent MoE op is INERT under batch decode: A/B +0.68% (noise), stamped REPORT-ONLY (firing stamp NOT-FIRED). Two bases, neither overclaimed: (1) source-verified emission gate `n_tokens == 1` (src/llama-graph.cpp:2481) — fires only on single-token decode, so it cannot fire under np2 batch decode; (2) the census is INCONCLUSIVE-BY-INSTRUMENT, not a clean NOT-FIRED — llama-server emits no GGML_SCHED_DEBUG graph dumps (llama-bench does — the W2/W4 census precedent), so "0 op lines" reflects the instrument not capturing dumps. A llama-bench-based census is the named follow-up instrument if a verdict-grade firing stamp is ever required. The consistent MTP B=1 NO-GO precedent (-6.7%) closes the loop: the persistent op is a B=1 lever, not a batch-regime lever — the batch-first thesis does NOT rest on it. | recorded (REPORT-ONLY) | results/batch-first/README.md "Persistent-op cell" + raw census-pers-firing.txt; scripts/serving_config.py ENV_KNOBS (GGML_MOE_PERSISTENT) |
| 11 | **The long-ctx treo bands are REPORT-ONLY** — campaign L's w0 gate fired as written (w0 39.70 < 40 floor): the 32k/96k/140k treo bands (+4.8%/+11.1%/-9.8%, the acceptance-collapse mechanism, the cold-first-request negatives) are directionally robust but capped at report grade — NO verdict-grade product claim rides on the L legs. The agentic-class DEFER guidance (§4.3) carries the cap. | recorded (grade cap) | results/ngram-product/README.md campaign L + PRE-REGISTRATION.md §3 (the w0-floor rule) |
| 12 | **The determinism caveats** — carried in full by §2 (the contract of record): MTP-off = the only stable cell; the stock intermittent class; the n>=2-3-sessions rule; the per-patch bisect skip. The release-stamp verification re-runs the MTP-off-cell probes as Gate B (docs/RELEASE-GATES.md §2) — a determinism regression at release time is caught there, not discovered in the field. **Gate B EXECUTED 2026-12-21** (the release-gate lane): PASS for the deterministic class (the identity-class control 9/9 token-identical, sha deeed9481c86d0ea) + the ppl_sample knife-edge finding (documented not laundered; the rules-change disclosed) — greedy determinism is prompt-regime-dependent (the operator-facing caveat, §2). | contract in force + Gate B executed (2026-12-21) | §2; docs/RELEASE-GATES.md §2; results/release-gate-t1sync-20261221/README.md §4 |
| 13 | **T2 stack-test status (STATUS-TOLERANT; adjudication pending)** — the T1+T2 combined-stack test (results/t2-stack-20261221/, #126) came back REGRESSION-FLAGGED on pp512 (bimodal window: m1 1068.52 vs m2/m3 884.48/873.75; cross-run rel-sd 20.67% = 4x the ±5% band basis — UNDERPOWERED-TO-RESOLVE) + NEUTRAL on tg128 (verdict-grade; -1.08% vs the primary reference). A confirmatory re-run is IN FLIGHT (the sibling lane, on the preserved build) — adjudication per results/t2-confirm-20261221/ when landed (the ~880 class reproduces -> the flag stands CONFIRMED; collapses to ~1068 -> re-adjudicated NEUTRAL via a bounded in-place dated addendum; still bimodal -> the underpowered status PERSISTS). **Adoption is NO under either resolution** — T2 stays out of the shipping critical path (the bisect §5 recommendation undisturbed); serving stays on the T1-only stamped build. Zero product impact either way; the ~880 slow pp512 class recurs across campaigns (a known value class on this hardware, not new physics). | flagged + adjudication pending (status-tolerant) | results/t2-stack-20261221/README.md §5-§7; docs/PLAN.md 2026-12-21 20:57Z entry; results/t2-confirm-20261221/ (when landed) |

### 5.2 What the ledger is NOT

The ledger carries no open DEFECTS against the shipped product surface: every
row is either (a) an upstream/model-class gap tracked outside the engine
(row 1), (b) a measured product limit stated as an honest close (rows 7-8),
(c) a parked user-owned decision (rows 2/5/6), (d) a standing operating
protocol (row 4), (e) a contract in force with its verification gate
(rows 3/11/12), or (f) an UNADOPTED candidate series with a
flagged-and-adjudication-pending stack test (row 13 — the shipped surface,
the T1-only stamped build, is unaffected under either adjudication
resolution). The engine-side surface ships with its known-issues register
attached — the honesty signal is the point (memo §6: the closed-negative
ledger is a publishable methodology story).