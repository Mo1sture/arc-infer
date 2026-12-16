# Serving-profile design additions for ngram/spec (Lane A design-of-record)

**Status**: DESIGN (implementation rides a later PR per the dispatch — this lane
produces design + measurements + docs). Pattern level: the `serving_dev.sh` /
`serving_config.py` config-as-data layer (docs/SERVING.md §3-§4). Measurement
slots marked _pending_ fill from results/ngram-product/ campaign data.

## 1. What already exists (the base the design extends)

- `serving_config.py` SPEC_TYPES already carries the ngram family
  (serving_config.py:62-65: ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod,
  ngram-cache — the pin's speculative.cpp:73-85 domain) — the validation layer
  knows the types.
- The build step currently emits `--spec-type` + `--spec-draft-n-max` only
  (serving_config.py:615-619) — the MTP-era shape. The ngram-mod parameter
  flags exist in the tree (arg.cpp:4367-4387: --spec-ngram-mod-n-match /
  -n-min / -n-max; --spec-default at :4847) but are NOT yet profile-reachable.
- The serving-dev profile's speculative block is draft-mtp shaped
  (scripts/data/serving_profiles/serving-dev.yaml).

## 2. Schema/build additions (the implementation PR's worklist)

1. **spec block parameter fields**: `n_match`, `n_min`, `n_max` (ints, the
   ngram-mod triple) + optional `spec_preset: default` sugar mapping to the
   tree's `--spec-default` (the def preset = ngram-mod 24/48/64 — the merged
   record's product preset). Build maps them to the arg.cpp:4367-4387 flags;
   `spec_preset: default` emits `--spec-default` instead (single-source the
   preset — never re-state 24/48/64 in two places).
2. **Flag-lint provenance**: VERIFIED 2026-12-16 — the ngram-mod flags ARE
   present in scripts/data/pinned_server_args.json (15 spec-ngram* matches incl
   --spec-ngram-mod-n-match/-n-min/-n-max and --spec-default; the table covers
   the 3fa2d131d-era tree). No re-extraction needed for this pin; the
   re-extract-per-engine-pin clause still applies to any FUTURE pin drift.
3. **Value-domain rules**: `spec/ngram-params` ERROR rule — n_min <= n_max,
   n_match >= 1 (the tree's own sanity class); `spec/preset-conflict` ERROR —
   spec_preset + explicit params in one profile.
4. **Port allocation**: new profiles take the serving-layer port range
   (8120 serving-dev; 8100 slice; 8081 user service; 8099 probes) — propose
   8121 (ngram-code), 8122 (ngram-agentic) to keep the map readable.

## 3. Profile sketches (the product surface = workload-class presets)

### 3.1 serving-ngram-code (code/structured/verbatim-echo endpoints) — RECOMMEND-ON class
- spec: `type: ngram-mod`, `spec_preset: default` (the --spec-default preset;
  the merged record's +253%/+311% class at 100% acceptance).
- Server geometry: slice base + -fa on + f16 KV + --jinja + sampling pins
  (temp0/seed1234) + warmup as serving-dev (the ngram path needs no mtp_lead —
  that is MTP-collapse policy, not ngram policy; noted so nobody copies it).
- ctx: 8192-32768 (the measured win class is prompt-length-robust up to the
  W4-firing tier; _pending_ fill: this campaign's p2 band at ctx 4096 + the
  L32 legs).
- Env: W4 sparse-FA default-ON (zero-config since PR #90) — NO knob needed;
  the profile documents the dependency (master=FIRING gate, T-knob=VARIANT;
  the #90 gate-chain record).
- Guardrails carried: spec/warm-map-disclosure (below), spec/moe-draft-length
  (INFO: long drafts are the MoE win — n_max 64 preset > 48 > 7 measured).

### 3.2 serving-ngram-agentic (long-context agentic endpoints) — the treo class
- spec: ngram-mod with long-key params (_pending_ fill: the L-campaign band
  decides treo-48/2/128 vs def-24/48/64 at 32k-96k ctx).
- ctx tier: 32768-98304 single-stream (the measured servable frontier; the
  KV arithmetic citation chain = PRE-REGISTRATION §9 + results/sparse-fa-w4-ext/;
  140k x1 only with the load-check; np2 at 96k = the frontier edge).
- **ctx-split semantics (MEASURED 2026-12-16, N-attempt-1 finding): this
  tree's server SPLITS --ctx-size across -np slots (per-slot = ctx/np — the
  400 evidence in results/ngram-product/README.md §N).** A multi-slot profile
  MUST carry the np factor in its ctx field (e.g., 32k-per-slot at np2 =
  --ctx-size 65536); the `spec/long-ctx-budget` rule's arithmetic must include
  the factor, and the profile schema should make per-slot ctx an explicit
  field (or validate the product) rather than leaving the split implicit.
- W4-on documented (the 32k+ class is where W4 FIRES — the verify-batch x
  W4 stacking band _pending_ fill from the N-campaign).
- Slot-state tier ON (agentic sessions = the SSD checkpoint use case,
  docs/SERVING.md §5.1); prefix reuse: exact ON, kv_shift 0 (the §5.3 gate).

### 3.3 prose/JSON endpoints — spec OFF (or treo-with-disclosure)
- The merged record's classes: diverse prose neutral (+1.7-3.5% below bar),
  JSON tool-calls neutral (+0.74%, the collapse class; acceptance 0.500).
- Profile: spec disabled (the slice/serving-dev base) OR ngram-mod treo with
  the warm-map disclosure rule — the treo prose +15.03% is a SERVING-CACHE
  posture (first-request ≈ neutral; reps 2-3 ride the rep-1-learned map).
- _pending_ fill: this campaign's p1/p3/p4 bands (incl. the P4 style-following
  class — the new measurement).

### 3.4 Mixed deployments (the matrix IS the product)
- Per-endpoint profile selection by workload class — the preset matrix
  (results/ngram-product/README.md §matrix) is the operator surface; one
  server instance per class (the ngram map is per-instance state — mixing
  classes in one instance cross-contaminates the map: the warm-map artifact
  class generalized).

## 4. Guardrail policy rules (the rule-table additions, §4.2 style)

| rule | severity | basis |
|---|---|---|
| `spec/warm-map-disclosure` | WARN | A spec-enabled profile on a persistent instance MUST disclose the first-request vs steady-state split (the ngram map persists across requests in a server instance; merged record finding 5: P1-treo +15.03% is warm-map-driven, first-request ≈ neutral; this campaign re-stamps it under §10 discipline). |
| `spec/json-collapse-note` | WARN | JSON-tool-call-heavy endpoint + spec-on: disclose the collapse class (merged record P3: +0.74%, acceptance 0.500, no speedup; the escape-token class-break #33299 = the follow-up lever: JSON-escape-aware lookup). Detection heuristic _pending_ data (acceptance < 0.6 OR mean draft < 8 tok with no speedup — HEURISTIC label per PRE-REG §12). |
| `spec/first-request-stamp` | WARN | Measurement/harness runs on spec profiles must stamp map state per request (cold rep-1 vs warm rep-2+; the request body is the experimental variable — the attribution record's lesson extended to map warmth). |
| `spec/long-ctx-budget` | ERROR beyond frontier | ctx beyond the measured servable total-KV frontier requires the KV-arithmetic citation (PRE-REG §9 chain: SERVING.md §5.1 25 KiB/token + the W4-ext frontier record); unmeasured ctx = the honest-wall rule. |
| `spec/moe-draft-length` | INFO | Draft-length guidance for MoE (dispatch-bound): LONGER drafts win — measured n_max 64 (+253%) > 48 (+177%) > 7 (+62.5%) on the verbatim-echo class (merged record finding 2: bigger verify batch = more dispatch amortization); the short preset's MTP_DV fused-kernel firing is real but the win is smaller — both expert paths exercised, neither bails (finding 4). |

## 5. serving_dev.sh pattern-level integration (design, not implemented here)

- Profile selection: the existing PROFILE env mechanism (the positional-silent-
  default trap was fixed — PR #42/834234b; keep the PROFILE-env discipline).
- `serving_dev.sh serve` flow unchanged (preflight, explicit-PID launch,
  /health gate, warmup-lead fire) — the ngram profiles fire NO mtp_lead (that
  warmup is MTP-collapse policy; the profile's warmup block stays
  server_warmup-only, and the rule table says so).
- Handoff protocol extension (§9 pattern): a spec-profile handoff adds
  (a) an acceptance-stats check (server-log draft-acceptance lines present +
  pooled rate in the class band), (b) a first-request/warm stamping step (two
  identical requests; rep-2+ acceptance >= rep-1 = the map-warmth signature),
  (c) the W4 census line check at ctx >= 32k (the firing-class confirmation).
- Stop discipline: explicit-PID (never pkill) — unchanged.
- **KPI design (N-campaign lesson, 2026-12-16)**: at long ctx the wall-based
  aggregate is PREFILL-bound (~104s/rep at 2x31.8k) and slot rates are
  BIMODAL (a ~2.7 t/s floor slot dominates the wall) — serving KPIs must
  separate prefill from decode and report per-slot rates, or a decode-side
  lever (spec) reads NEUTRAL on the aggregate regardless of its real effect
  (measured: fast-slot +28% from spec while the aggregate stayed -1.18%).

## 6. Measurement inputs (fill-after-campaign index)

- p2 re-anchor band (this window): **MEASURED +251.57% all-rep / +311.1%
  steady, acc 1.000 (raw/S/)** — reproduces the merged record (1.7pp delta).
- p1/p3 re-verification + warm-map re-stamp: **MEASURED** (p1-treo +13.54%
  warm-map-driven, cold +4.1%; p3-def +2.33% NEUTRAL acc 0.500 — raw/S/).
- p4 style-following (NEW class) band: **MEASURED +30.53% def (acc 0.649) /
  +5.28% treo below-bar — a real win class; def > treo (raw/S/).** Profile
  3.1's scope extends to style-following/formulaic endpoints.
- L32/L96/L140 treo-class bands + the wall documentation: **MEASURED**
  (raw/L/, REPORT-ONLY cap — w0 39.70 < 40): 32k def -0.3% / treo +4.8%;
  96k treo +11.1% (cold -8.2%, warm +29%, acc rep2 0.69); 140k treo -9.8%
  NEGATIVE; acceptance collapses on the proxy (0.25-0.47); cold first-request
  negative at every size; 140k x1 SERVES with spec ON (frontier confirmed);
  prefill not the wall (665/470/390 t/s at 32k/96k/140k); the np2 2.7 t/s
  floor = concurrency artifact (np1 32k decodes 33-37). Profile consequence:
  the agentic profile's spec is acceptance-gated (DEFER default; the
  spec/long-ctx-budget rule + the collapse-detection heuristic gate it).
- N-campaign stacking verdicts (np2 aggregate + per-slot + W4 isolate):
  **MEASURED** (raw/N/, attempt-3 verdict-grade): np2@4k **STACKS +133.7%
  aggregate** (per-slot +135.9% vs np1, acc 0.952); np2@32k aggregate NEUTRAL
  (-1.18%) with the structural findings (prefill-bound wall ~104s/rep;
  bimodal slot-floor 2.7 t/s spec-independent; fast-slot +28% from spec;
  acceptance 0.454 at 32k; W4 isolate -0.62% with the verification-level
  stamp). KPI lesson carried: long-ctx serving KPIs must separate prefill
  from decode; the ctx tier is per-slot (np factor).
- Verdict bands feed the README matrix + the PR summary; the parent/user
  decides any default-flip (this record's gate output is RECOMMEND-ON/OFF
  guidance per class, not a flip decision).
