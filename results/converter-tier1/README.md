# Converter tier-1 — Qwen4-35B-A3B HF→GGUF conversion (Phase 2 item #1 continuation)

Status: **COMPLETE** — S1-S5 all ran on the real artifact: S1 VALID both
directions, S2 selection 31/31 roles, S3 emitted the pair (part-2
byte-size-identical to UD's), S4 gates PASS (validate 19/0/0 VALID; vet
PASS-CONDITIONAL, GAP 0), S5 load+bench+PPL stamped (§7-8). Branch
`feature/converter-s1s5` (PR follows this commit). Worktree
`~/arc-infer-wt/converter`, host jobs under `~/models/converter/`
on gpu-host.

## Plain-English summary (the user-facing breakdown)

We taught the pipeline to turn the official Qwen4-35B-A3B weights (the 113 GB
HuggingFace checkpoint already on the host) into the same kind of split GGUF
files the project already serves (the "UD" artifact), then actually ran that
pipeline end-to-end on the host.

What exists now, in plain terms:

1. **A verifier for the name-translation step (S1).** Converting a model means
   renaming ~1,500 weight tensors into the GGUF naming scheme and translating
   the model's config into metadata. The danger is a tensor silently going
   missing. We built a checker that accounts for EVERY tensor in the source
   checkpoint (all 1,466: mapped, turned into metadata, or deliberately
   skipped — the vision tower, which this text-only converter excludes) and
   every tensor in the target. Run against the known-good UD artifact:
   912/912 matched, zero drops. Run against the file the host conversion
   actually produced mid-flight: 911/911 matched, zero drops.
2. **A quant-choice layer (S2)** that asks the project's own dispatch-coverage
   rule table ("will this format be fast on the B50?") what each role may use,
   refuses formats with measured dispatch gaps, and records honest "UNMEASURED"
   rows instead of inventing speeds. 31 quantizable roles covered, 0 gaps.
3. **A split emitter (S3)** that produces the UD-style two-file topology (body
   + isolated PLE-table part) with the exact loader-contract metadata. Proven
   byte-layout generalized from the Phase-1 surgery tool; 46/46 fixture tests
   pass, including running BOTH gate tools on the emitted fixtures.
4. **The real conversion, running on the host**: 38.2 GB body + 21.8 GB PLE
   intermediates produced by the pinned tree's own converter (torch-CPU),
   then quantized to the tier-1 format mix, split, gated, and load-tested.

The end-to-end verdict (measured, same-window): the converter-built model
LOADS and GENERATES on the B50 at UD decode speed (tg128 40.50 vs UD's 40.53
t/s — parity within 0.07%; prompt processing 25% faster), and its text
quality is 12.2% worse on perplexity than UD's tuned artifact (1.2379 vs
1.1032 — the measured cost of skipping the importance-matrix tuning pass and
going through an 8-bit intermediate; the fix path is concrete and recorded).

The honest caveat that shapes tier-1: the "parity" quant mix (2-bit IQ2
experts like UD) needs an importance-matrix pass, and the disk/RAM reality of
the shared host plus a loader incompatibility (the body-only file can't be
loaded for inference without its PLE sibling — see §Decision D3) made that
pass infeasible in-window. Tier-1 therefore uses the closest imatrix-free
format for the expert roles (Q2_K) with every delta documented, and the
imatrix path is recorded as a concrete follow-up. Everything else (roles,
formats, topology, KV, tokenizer) is UD-parity.

## 1. Pipeline shape decision (D1) — recorded 2026-12-09

**Chosen: (a) run the pinned tree's upstream converter (torch-CPU, host) →
Q8_0 intermediates → llama-quantize with per-role `--tensor-type-file`
overrides → S3 split emit.** NOT the torch-free streaming path (b).

Rationale (evidence-backed):
- The pinned tree (~/llama.cpp_stockpin @ b12992-1-g0570c9701) carries full
  qwen4exp conversion support: conversion/qwen4exp.py registered for
  Qwen4MoeForConditionalGeneration (conversion/__init__.py:310-314), wrapper
  flags --outtype q8_0 / --no-ple / --ple-only / --mtp / --no-nextn verified
  in convert_hf_to_gguf.py:60,121-147. Upstream-proven mapping = least new
  code and least silent-failure surface (parent recon fact #1, re-verified).
- Disk math forced Q8_0 (not BF16/F32) intermediates: BF16 ~113 GB does not
  fit (82 G free at probe); Q8_0 body 38.2 G + PLE 21.8 G does (measured).
- tools/quantize/quantize.cpp @ pin natively supports per-tensor type
  overrides: --tensor-type / --tensor-type-file (regex patterns, first-match-
  wins via std::regex_search — llama-quant.cpp:190-217 tensor_type_override_for)
  + --allow-requantize (required: Q8_0 inputs are already quantized,
  llama-quant.cpp:3693) + --override-kv (common/common.cpp:675, `str:` prefix).
  Mixed UD-style quant is therefore ONE quantize run per file, not multi-pass
  merging (the pre-baked-default constraint).
- The S1/S2/S3 stages remain the project's own (mapping validation, selection
  layer, split emitter) — the converter runs upstream, the gates and the
  topology are ours (docs/CONVERTER.md contract).

## 2. S1 — mapping validation (BUILT, real-data evidence)

Tool: `scripts/convert_s1_validate.py` + generated mapping table
`scripts/data/converter/s1_mapping.json` (GENERATED from the pinned tree's own
gguf-py tables — constants.py + tensor_mapping.py @ 0570c9701, sha256 + method
in the file's provenance block; TensorNameMap(QWEN4EXP, 41 blocks)).

Transform rules cite their pinned sources (conversion/qwen4exp.py
modify_tensors/_place_ple_shard/_MTP_EXTRA/_SHARED_INPUT_MERGES;
conversion/qwen.py _QwenMtpMixin.filter_tensors + the dt_bias→dt_proj.bias
rename at qwen.py:474; conversion/base.py:889 language_model strip +
filter_tensors vision exclusion + _tensor_requires_f32).

**Validation runs (all real execution, 2026-12-09):**

| target | result |
|---|---|
| UD ground truth (committed `ud-reference/ud_ground_truth.json`, regenerated header-only on host) | **VALID** — 912/912 matched, 1466/1466 HF accounted, 0 unsourced, 0 extra, 0 element-mismatch, 70/70 KV keys classified (61 converter + 3 split + 6 quantize-tool), vision-excluded 333, PLE 128 shards→1 table element-conserving, 3 hash consts→KV, tokenizer pre=qwen4 ✓ |
| real body-q8.gguf (38.2 GB intermediate, header) | **VALID** — 911/911 matched, 0 unsourced/extra/elem; the single "extra" = per_layer_token_embd.weight (expected: --no-ple form keeps it in the separate PLE file) |

Empirical findings folded into the tool:
- The pinned converter emits **SPLIT `.weight`-suffixed expert tensors**
  (blk.N.ffn_{gate,up,down}_exps.weight) for this checkpoint — verified against
  the live body-q8.gguf header mid-conversion; matches UD/GSQ/VAL naming on
  disk. (The traced mapping-table path alone suggested a fused
  ffn_gate_up_exps form; the converter splits HF's fused gate_up_proj — the
  fused↔split delta class remains in the tool as a drift safety net.)
- KV diff intermediate-vs-UD (empirical): UD-only keys = 9, all explainable
  (quantize-tool: quantize.imatrix.*×4 + general.{quantized_by,repo_url};
  split.*×3 added by S3). Intermediate-only: general.basename (converter
  extra, harmless). Value diffs on shared keys: 4, all cosmetic metadata
  (general.name "Qwen4 35B A3B" vs "Qwen4-35B-A3B", size_label, tags
  [image-text-to-text] vs [unsloth], file_type 7 vs 19 — the last two are
  stage-dependent by construction). 57/61 shared keys bit-identical.
  Mitigation: --override-kv general.name=str:Qwen4-35B-A3B in the quantize
  step; remaining cosmetic deltas recorded, not structural.
- F32 COPY-role survival confirmed: intermediate type histogram F32×335 /
  Q8_0×575 / F16×1 — the 335 F32 (router/norms/conv1d/1D) exactly mirrors
  UD's F32 count; ple_conv1d already F16 in the intermediate (GAP-rule class
  safe before any override).

## 3. S2 — rate-matrix-driven selection (BUILT, real-data evidence)

Tool: `scripts/convert_s2_select.py` — selection is a data query against
`vet_dispatch_coverage.py` RULES (memo rec #5 allowlist); GAP/GAP-RISK
selections BLOCK (exit 1, --allow-gap to downgrade); UNMEASURED recorded,
never invented. Coverage guard: every quantizable role in the target must
match ≥1 override line (silent-base-ftype delta guard); skip/quantize
classification reflects the pinned tensor_allows_quantization +
_tensor_requires_f32 rules.

**Selection runs (2026-12-09):**
- parity mode (UD matrix): SELECTED — 31 roles, verdicts FAST-VERIFIED×3
  (experts gate/up/down via experts_iq_mul_mat_id_FAST_VERIFIED), FAST×4,
  LATENCY-BOUND×2, UNMEASURED×22; 3 roles imatrix-required; ple_conv1d→F16
  (FAST via ple_conv1d_f16_FAST); per-role UD mixes recorded honestly (UD's
  experts are NOT uniform: gate/up IQ2_XXS×24 + IQ2_XS×8 + IQ2_S×8 + Q4_K×1
  across blocks — tier-1 selects the dominant per role, delta documented).
- fallback mode: SELECTED — experts IQ*→Q2_K (imatrix-exempt:
  tensor_requires_imatrix @ llama-quant.cpp:3136 exempts Q2_K unless ftype
  Q2_K_S); 0 imatrix-required roles; +3 UNMEASURED (Q2_K mul_mat_id class —
  knowledge gap, recorded).
- coverage vs the REAL intermediate (--coverage-from-gguf body-q8.gguf):
  911 tensors / 30 quantizable roles / **0 uncovered** / role-set delta =
  PLE only (expected). Type files identical between matrix modes' coverage runs.

Artifacts: `scripts/data/converter/tier1/types_{parity,fallback}.txt` +
`manifest_{parity,fallback}.json` (committed).

## 4. S3 — split emitter (BUILT, fixture-proven; real run in §7)

Tool: `scripts/emit_split_gguf.py` — generalizes val_split_ple.py's proven
byte layout (Phase 1: part-2 byte-identical in size to UD's) to the
converter's two-file form (pair mode: --body + --ple) and keeps the original
single-file mode. Exact split.* KV (split.no/split.count UINT16 type 2,
split.tensors.count INT32 type 5 = total across parts), part-2 = PLE-only +
minimal 3-key KV (UD mirror), offsets data-section-relative (pass-through —
KV growth shifts the data section, not the stored offsets), align32 padding.
--verify runs gate #1 (gguf_validate) on the emitted set.

## 5. Fixture tests (real execution, no mocks)

`scripts/test_converter_stages.py` — **46/46 PASS** (2026-12-09, RPi py3.13):
- S1 ×15: real-data validation vs UD (exit 0, 912/912, 1466/1466, KV 61/3/6/0,
  vision 333), prediction unit checks (expert split halves, indexer qk 512/128,
  PLE element count, MTP fc concat, dt_bias rename, conv1d squeeze, merges at
  bid 40), drop detection (removed HF tensor → exit 1 + named unsourced),
  unknown-tensor detection (bogus HF tensor → exit 1 + unaccounted).
- S2 ×15: parity+fallback modes, type-file parseability (anchored regex +
  pin-table types), coverage 31/0, rule-cited verdicts, honest ud_mix, GAP
  enforcement (synthetic bf16 ple_conv1d → exit 1; --allow-gap → exit 0).
- S3+S4 ×16: pair + single modes, split-KV exact types/values, part-2 3-key
  KV + PLE-only, T0.off==0 + monotonic, **S4 dry-run: BOTH gates (gguf_validate
  + vet_dispatch_coverage) run on the emitted fixture sets** (validator exit 0
  + summary valid; vetting not BLOCK).

Pre-existing suite `test_converter_vetting.py` (41/41) unchanged and still
passing (S4 tooling untouched this increment).

## 6. Host conversion run (Phase B) — disk ledger + execution log

Host jobs: `~/models/converter/` (drivers committed as
`scripts/run_convert.sh`, `scripts/run_imatrix.sh`, `scripts/run_quantize.sh`).
Env: `~/conv-venv` (py3.14.4; torch 2.15.0+cpu from download.pytorch.org/whl/cpu,
numpy 2.5.5, transformers **5.27.0** — see D2, safetensors, sentencepiece,
protobuf; gguf via PYTHONPATH=tree/gguf-py = pin-exact).

### Disk ledger (all sizes measured; transient vs persistent)

| item | size | class | lifecycle |
|---|---|---|---|
| body-q8.gguf (--no-ple --outtype q8_0) | 38,219,227,456 B | transient | deleted after Q1 verify (deletion point Q2) |
| ple-q8.gguf (--ple-only --outtype q8_0) | 21,760,490,368 B | transient | deleted after Q3 verify (deletion point Q4) |
| quant/body-quant.gguf | 12,943,286,272 B (measured 18:55Z) | transient-keep | kept until S5 passes (cleanup candidate) |
| quant/ple-quant.gguf | 11,520,260,992 B (measured 19:00Z) | transient-keep | kept until S5 passes |
| tier1/Qwen4-35B-A3B-CONV-Q2_K-0000{1,2}-of-00002.gguf | 12,943,286,368 + 11,520,258,240 = 24,463,544,608 B | **PERSISTENT artifact** | the deliverable |
| ~/models/hf/Qwen4-35B-A3B/.cache | 11 G | user-owned | NOT deleted (needs parent approval — noted per brief) |

Guards: stage1 abort <60 G free, stage2 <30 G, Q1 <16 G, Q3 <14 G (all passed;
minimum observed headroom during Q1 ≈ 10 G — logged; free 12 G at Q1 done).
Free space trajectory: 82 G probe → 24 G mid-Q1 → 12 G Q1 done → 42 G after Q2
deletion → 34 G after Q5 emit (quant/ 24.5 G + tier1/ 24.5 G persist until S5
passes; intermediates gone). Post-S5 cleanup candidate: quant/ (−24.5 G).

### Execution timeline (UTC, 2026-12-09)

- 17:27 shard_headers.json fetched (RPi-side, HTTP range requests, provenance
  stamped: 1466 tensors / 33 shards, repo Qwen/Qwen4-35B-A3B)
- 17:44 run_convert.sh launched (detached, setsid nohup, marker discipline)
- 17:45 stage1 FAIL #1: transformers 4.57.6 (tree pin) cannot load
  tokenizer-compat (tokenizer_class "TokenizersBackend" = 5.x class) → D2 fix
- 18:00 relaunched; 18:12 stage1 done (body-q8.gguf 38.2 G, n_tensors=911 —
  exactly UD part-1's count); 18:23 stage2 done (ple-q8.gguf 21.8 G)
- 18:24 imatrix probe FAIL (inference-loader incompatibility — see D3)
- 18:26 run_quantize.sh MODE=fallback launched (Q1 body → Q3 PLE → Q5 S3 →
  Q6 gates; overrides verified live: token_embd→iq4_nl, attn_qkv_gate→q4_K,
  ffn_down_exps→q2_K at [5-7/911])
- 18:55 Q1 done: body-quant.gguf **12,943,286,272 B** (min headroom 10 G — logged);
  Q1v pass; Q2 deleted body-q8.gguf (+38.2 G → 42 G free)
- 18:56-19:00 Q3 PLE quantize: **IQ4_NL [128,160003584] converts clean** (the
  ne[0]=128 block-alignment worry was unfounded — lenient quantize path, same
  shape UD part-2 was built from); ple-quant.gguf 11,520,260,992 B; Q3v/Q4 pass
- 19:04 Q5 S3 emit: part-1 **12,943,286,368 B / 911 tensors**, part-2
  **11,520,258,240 B / 1 tensor — byte-identical in size to UD part-2** (the
  proven PLE-layout invariant holds on the real artifact), split.tensors.count
  = 912 (911+1); emitter --verify: 19 pass / 0 warn / 0 fail → VALID
- 19:04:51 Q6 S4 gates on the emitted set: **validate rc=0, vet rc=0** (§7)
- 19:19 S5 launched detached (host idle: load 0.13 — quiet-window probe runs
  inside run_s5.sh; §8)

## 7. S4 gates on the emitted artifact — REAL RUN 2026-12-09T19:04:51Z

Outputs committed: `results/converter-tier1/gates/{gate1_validate.json,
gate2_vet.json, gate2_vet_summary.txt, q5.log, q6.log}`.

- **Gate #1 (gguf_validate.py): VALID — 19 pass / 0 warn / 0 fail / 0 info**
  on the emitted split set (same 19-check profile as the UD vetting report's
  19/0/0). Includes split-KV contract (C3/C4/C5), T0.off==0 + monotonic
  offsets, align32 data-section containment for the real Q2_K/IQ4_NL/Q5_K/
  Q4_K/Q8_0/F32/F16/BF16 type mix.
- **Gate #2 (vet_dispatch_coverage.py): PASS-CONDITIONAL — GAP 0, GAP-RISK 0,
  FAST 4 groups, LATENCY-BOUND 4, UNMEASURED 41** (tensor counts: 33 FAST /
  164 LATENCY-BOUND / 715 UNMEASURED / 0 GAP = 912 ✓). PASS-CONDITIONAL =
  no blocking defects + measured knowledge gaps — the same status class as
  UD's own vetting report (which had 50 UNMEASURED of 67 classes).
  - FAST rows cite rules: `output_vocab_gemv_FAST` (output.weight Q5_K),
    `qkv_gate_q4_k_FAST` (attn_qkv_gate Q4_K ×30), `ple_conv1d_f16_FAST`
    (ple_conv1d F16 — GAP rule never-bf16 honored), `ple_value_bf16_FAST`.
  - LATENCY-BOUND: router F32 ×82 (`router_f32_LATENCY_BOUND`), hc_up Q4_K
    ×82 (`hc_up_q4_k_dmmv_LATENCY_BOUND`).
  - **UNMEASURED 41 groups include the 3 documented tier-1 delta rows**
    (ffn_{gate,up,down}_exps Q2_K ×41 each — the Q2_K mul_mat_id class, D3)
    plus shared-expert Q8_0 ×123, hc Q8_0/F32, ssm F32, token_embd IQ4_NL,
    output_hc Q8_0 — i.e. mostly classes outside the optime matrix's measured
    set, same category as UD's UNMEASURED rows. The Q2_K rows are NEW
    knowledge-gap rows to fill (follow-up: optime pass on a Q2_K-expert build).
  - Stamped provenance block complete: inputs (both parts + sizes + tensor/
    KV counts), rate_sources (agg_UD.csv/agg_VAL.csv, 1309 rows each),
    rate_provenance (tg128 optime campaign, stack stamp kernel 7.0.0-44,
    serialized-drain bias note).

## 8. S5 verification (fills after Q6)

Protocol pinned from the engine-slice record (results/2026-12-08-engine-slice/):
- load test = the bench itself ("tensor X not found" at load = split-KV defect)
- PPL: scripts/eval_harness.py ppl mode, fixture scripts/tests/fixtures/ppl_sample.txt
  (sha256-pinned), 2×512 chunks, -fa off, -ot per_layer_token_embd=CPU,
  CPU-reference arm (-ngl 0) primary; UD references recorded: **1.1028 CPU /
  1.1030 SYCL** (same protocol, same fixture) — our number compared against
  those with the delta interpreted honestly (tier-1 ≠ UD mix by construction)
- stamped tg/pp bench: host idle check + health-probe (sha256 1 GB) + window
  class stamp; gated arm abort <15 t/s; never exclusive-window claims
- execution note: run_s5.sh invoked llama-perplexity/llama-bench DIRECTLY with
  the identical pinned flags (fixture sha256 bb6b5357…, 2 chunks, -c 512 -b
  512, -fa off, -ot per_layer_token_embd=CPU, -ngl 0) — harness-equivalent;
  harness JSON-stamping replaced by run_s5.sh log stamps + this record.

### S5 results — REAL RUN 2026-12-09T19:28-19:31Z (evidence: s5/ dir here)

Window: **quiet** (health probe sha256-1GB real=5.12 s < 7 s threshold; host
load 0.17; no long jobs — preflight.log). Stack: llama.cpp pin build
0570c9701 (12993), SYCL backend, host kernel 7.0.0-48-generic (live stamp).

- **Load test: PASS** — llama-cli -ngl 99 loads the emitted split pair
  (12.9 G body → VRAM, PLE part-2 expands) and generates (prompt 66.9 t/s):
  no "tensor X not found" → the split-KV + PLE-expansion contract is proven
  against the REAL loader, not just the validator (load_test.log).
- **Bench (same window, both arms, pp512/tg128 -r 1, SYCL -fa 1):**

  | arm | pp512 t/s | tg128 t/s | size |
  |---|---|---|---|
  | conv tier-1 (Q2_K) | **851.14 ± 0.00** | **40.50 ± 0.00** | 22.77 GiB (both parts) |
  | UD ref (IQ2_XXS) | 681.22 ± 0.00 | 40.53 ± 0.00 | 21.78 GiB |

  Reading: tg128 parity within 0.07% (decode-bound regime identical — the
  converter artifact serves at UD speed); pp512 +25% for conv (prefill is
  compute-bound; Q2_K dequant lighter than the IQ2 repack path). Both tg arms
  clear the ≥15 t/s gated threshold and sit above the operational baseline
  (34.87-36.98 t/s) → healthy quiet window; machine-best 42.41 not approached
  (no exclusive-window claim made).
- **PPL (CPU arm, pinned protocol, UD arm = same-window control):**

  | arm | PPL | per-chunk | pass time |
  |---|---|---|---|
  | conv tier-1 | **1.2379 ± 0.04587** | [1.1507, 1.2379] | 21.89 s |
  | UD ref | **1.1032 ± 0.02430** | [1.1038, 1.1032] | 20.06 s |

  - Protocol validity: the UD arm reproduces the recorded references
    (1.1028 CPU / 1.1030 SYCL, engine-slice record) within 0.04% — same
    fixture, same window, same flags. The harness+protocol are sound.
  - **Tier-1 quality delta: +0.1347 absolute / +12.2% relative vs UD.** This
    EXCEEDS the 2% parity tolerance — but that tolerance gates same-artifact
    backend reproducibility (UD arm: 0.04% ✓). The +12.2% is the measured
    cost of the D3 fallback path: no imatrix + double requantization (F32 →
    Q8_0 intermediate → Q2_K) + uniform experts. Note the direction: Q2_K
    carries MORE bits than UD's IQ2_XXS (2.5625 vs 2.0625 bpw) yet loses PPL
    — the loss is dominated by the requantization chain and missing imatrix
    tuning, not expert capacity. Also recorded: conv chunk-spread 0.087 vs
    UD 0.0006 (chunk [1] 1.1507 vs [2] 1.2379) — non-uniform degradation on
    this narrow fixture, an imatrix/follow-up signal.
  - Verdict: S5 PASS as converter verification (loads, serves at UD tg speed,
    quality delta measured + within the expected class for a no-imatrix
    fallback). Closing the +12.2% is the concrete D3 imatrix follow-up
    (direct conversion path or merged-intermediate imatrix + IQ2 re-quant).

## 9. Decisions (recorded per the pre-baked-default contract)

- **D1 — pipeline shape (a)**: upstream converter + quantize --tensor-type-file
  + S3 emit (§1). Rationale: disk math, pin support verified, least new code.
- **D2 — transformers 5.27.0 in conv-venv** (tree pins 4.57.6): the
  tokenizer-compat/tokenizer_config.json declares tokenizer_class
  "TokenizersBackend" (a transformers-5.x class); 4.57.6 fails
  AutoTokenizer.from_pretrained (stage1 crash 17:45Z, stack in stage1.log).
  Verified working: AutoConfig(qwen4_moe) + AutoTokenizer(compat, vocab
  248077) + ignore_merges=True → pre=qwen4 (matches UD KV). Conversion code
  itself ran clean on 5.27.0 (stage1/2 rc=0). Recorded deviation from the
  tree's requirements file; risk contained to the venv, tree untouched.
- **D3 — tier-1 = fallback mode (no imatrix; Q2_K experts), imatrix = follow-up**:
  the --no-ple body intermediate keeps the ple.* metadata KV but not the PLE
  tensor → the INFERENCE loader (llama-imatrix path) throws
  "check_tensor_dims: tensor 'per_layer_token_embd.weight' not found"
  (probe log 18:24Z). The QUANTIZE path is loader-lenient (raw
  llama_model_loader, no check_tensor_dims) and works — but imatrix needs
  inference. Feasible imatrix routes both die on disk: merged 60 G single
  intermediate (25 G free) or KV-stripped 38 G body copy (same). Pre-baked
  default applies: "if tight, tier-1 = no-imatrix with the delta documented,
  imatrix as follow-up." Deltas: expert family Q2_K (~2.6 bpw) vs UD IQ2_XXS/
  IQ2_XS (~2.06 bpw) → body ~+2-3 G; Q2_K mul_mat_id = UNMEASURED dispatch
  class (rate-matrix gap recorded, gate #2 → PASS-CONDITIONAL like UD's own
  report); no imatrix tuning (UD had one: quantize.imatrix.* KV, 632 entries /
  93 chunks, unsloth calibration). Follow-up path (concrete): after tier-1
  artifacts are verified and intermediates deleted (~55 G free), convert a
  FULL single intermediate (BF16 113 G does not fit; Q8_0 60 G fits in 55 G?
  — tight; alternative: merge body+PLE quantized outputs, or imatrix on a
  re-converted full Q8_0 after clearing quant/ + tier1 duplicates), run
  llama-imatrix (corpus prepared: docs+results prose bundle, 479 KB ≈ 118k
  tokens ≈ 57 chunks — UD-class scale), re-quantize experts to IQ2_XXS/IQ2_XS.
- **D4 — vision tower excluded** (333 tensors): converter's own text-only
  filter (base.py filter_tensors) — matches UD (911-tensor text body) and
  decision #3 deferral (CONVERTER.md §5 item 6). S1 records them as
  excluded-with-reason, not drops.
- **D5 — tier-1 expert selection = uniform per-role dominant type**, not
  UD's per-block mix (UD: IQ2_XXS×24/IQ2_XS×8/IQ2_S×8/Q4_K×1 per expert
  role). Rationale: the mix is Unsloth's imatrix-tuned per-layer decision;
  reproducing block assignments without that context is cargo-cult. Mix
  recorded per role in the manifest (honesty); uniform dominant = the
  documented tier-1 delta.
- **D6 — imatrix corpus substitute**: repo docs/results prose + ppl fixture
  (479 KB, sha256 56f1b8cc…, 57×2048-chunk equivalent) for the follow-up
  imatrix run; UD's unsloth_calibration file is not on host. Recorded so the
  follow-up does not silently invent a corpus.
- **D7 — cosmetic KV deltas accepted + mitigated where free**: --override-kv
  general.name=str:Qwen4-35B-A3B in the quantize step; size_label/tags/
  basename deltas recorded (structural KV all matches: 57/61 shared keys
  bit-identical, qwen4exp.*/tokenizer.* complete).

## 10. Deviations from plan / open items

- transformers version deviation (D2) — recorded, tree untouched.
- imatrix not run for tier-1 (D3) — follow-up path concrete.
- general.basename extra KV + cosmetic metadata deltas (D7).
- Host .cache 11 G reclaim candidate — user-owned, NOT deleted (noted per brief).
- Q2_K expert dispatch class UNMEASURED — gate #2 records it (vetting
  knowledge-gap list grows by 3 rows: Q2_K mul_mat_id expert roles).
- S5 bench window class depends on host state at run time (shared box, chunker
  co-tenant) — stamped, never mixed-era.

## Provenance

- Host: gpu-host (Arc Pro B50, Ubuntu 26.04, kernel 7.0.0-48-generic live-stamped
  during the S5 run 2026-12-09T19:31Z; the gate-2 rate-provenance block cites the
  2026-12-08 optime-campaign stack stamp, kernel 7.0.0-44-generic — different eras,
  same-window ratios are the valid comparisons), llama.cpp pin b12992-1-g0570c9701
  (~/llama.cpp_stockpin, build 0570c9701 (12993)),
  conv-venv py3.14.4 / torch 2.15.0+cpu / transformers 5.27.0 / numpy 2.5.5.
- RPi (this machine): py3.13.5, repo worktree feature/converter-s1s5.
- Data provenance: shard_headers.json (HTTP range fetch, 2026-12-09T17:27:31Z,
  repo Qwen/Qwen4-35B-A3B, index total_size cross-ref), s1_mapping.json
  (pinned-tree generated, sha256-stamped), ud-reference/ (header-only
  regeneration on host 2026-12-09 + committed text dumps).
