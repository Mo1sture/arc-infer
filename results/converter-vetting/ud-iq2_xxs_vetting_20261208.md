# UD-IQ2_XXS converter vetting report — first real-artifact gate run

**Stamp**
- Date: 2026-12-08 (UTC; tool runs stamped inside the raw outputs below)
- Artifact: `~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`
  (11,876,524,128 B, GGUF v3, 911 tensors, 70 KV) +
  `~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf`
  (11,520,258,240 B, GGUF v3, 1 tensor [PLE], 3 KV) — host gpu-host
- Execution: both tools ran ON host gpu-host (CPU-only, header-only
  reads ~11 MB/part, no GPU workloads, no data-section I/O); report analysis
  on the RPi dev box
- Tools: `scripts/gguf_validate.py` @ ccffb42 ·
  `scripts/vet_dispatch_coverage.py` @ ab9a202 · test suite @ 09f75cc
  (41/41 pass, `scripts/test_converter_vetting.py`)
- Rate-matrix source: `optime/agg_UD.csv` + `agg_VAL.csv` (GGML_SYCL_OPTIME
  per-op device timing campaign, llama.cpp b12992-1-g0570c9701, host
  gpu-host, 2026-12-08; method + bias notes carried in the report body:
  serialized-drain floor ~20-80 us/op, ratios robust, absolutes inflate
  ~1.2-2x, host-state anomaly depresses absolutes 2-4x)
- Type-size table: `scripts/data/ggml_type_sizes.json` — derived from the
  pinned build's `libggml-base.so.1.2.0` via C probe (pin 0570c9701), NOT
  from a hardcoded map (type IDs drift across llama.cpp versions)

## Result

| gate | verdict | detail |
|---|---|---|
| #1 loader contract (`gguf_validate.py`) | **VALID** | 19 pass / 0 warn / 0 fail — split KV exact types, set completeness, declared totals (912 == 911+1), offset base/monotonicity, align32 data-section base, EXACT data containment both parts, PLE isolated in PLE-only part-2 |
| #2 dispatch coverage (`vet_dispatch_coverage.py`) | **PASS-CONDITIONAL** | 67 role classes / 912 tensors: **FAST 4** (33 tensors), **FAST-VERIFIED 9** (120), **LATENCY-BOUND 4** (164), **GAP 0**, **GAP-RISK 0**, **UNMEASURED 50** (595) |

**Reading.** UD-IQ2_XXS is the healthy control: zero measured dispatch gaps.
Its `ple_conv1d` is the F16 twin of the VAL bf16 pathology (FAST, 0.48 ms/tok
— the bf16 GAP class is caught by the same rule table on fixtures: test
suite asserts GAP for bf16 [4,8192] and FAST for the f16 twin). The four
LATENCY-BOUND classes (router f32 x2 roles, hc q4_K-DMMV x2) are the memo's
measured fusion targets, not gaps. The 50 UNMEASURED classes are a KNOWLEDGE
gap, not a defect: the production-kernel-rate matrix currently carries memo
verdicts for ~17 role classes; blk.40/MTP-head tensors, norm vectors, gather
roles (token_embd / PLE table), shared experts, ssm_out/attn q/k/v etc. are
un-vetted — per memo rec #5 they need a rate-matrix row before adoption as
NEW formats; the existing artifact serves under the stock stopgap policy.
Rows where a measurement exists but no rule promotes it are cited
"measured, not promoted" so the knowledge gap is visible, and the tool never
invents a rate.

## Repro (exact commands, as run)

```sh
# on host gpu-host (tools + rates + type table scp'd to /tmp/converter-vetting/)
cd /tmp/converter-vetting
python3 gguf_validate.py ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
python3 vet_dispatch_coverage.py ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
    --rates /tmp/converter-vetting/agg_UD.csv /tmp/converter-vetting/agg_VAL.csv \
    --out /tmp/converter-vetting/ud_vetting_report.md
# local: fixture + synthetic-rate-matrix tests (41 cases)
python3 scripts/test_converter_vetting.py
```

## Gate #1 raw output — `scripts/gguf_validate.py`

```text
== set: Qwen4-35B-A3B-UD-IQ2_XXS-*-of-00002 (split, 2 part(s): Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf, Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf) ==
  [PASS] C1 Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf: magic=GGUF version=3
  [PASS] C1 Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf: magic=GGUF version=3
  [PASS] C3 Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf: split.count type=UINT16(2) value=2
  [PASS] C3 Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf: split.no type=UINT16(2) value=0
  [PASS] C3 Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf: split.tensors.count type=INT32(5) value=912
  [PASS] C3 Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf: split.count type=UINT16(2) value=2
  [PASS] C3 Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf: split.no type=UINT16(2) value=1
  [PASS] C3 Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf: split.tensors.count type=INT32(5) value=912
  [PASS] C4 Qwen4-35B-A3B-UD-IQ2_XXS-*-of-00002: split set complete: 2 parts, split.no=[0, 1], filenames aligned
  [PASS] C5 Qwen4-35B-A3B-UD-IQ2_XXS-*-of-00002: split.tensors.count=912 == sum of parts (912)
  [PASS] C6 Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf: first offset == 0 (911 tensors)
  [PASS] C6 Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf: offsets monotonic (file order == offset order)
  [PASS] C7 Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf: info_end=11006548 data_start(align32)=11006560 (padding 12 B < 32)
  [PASS] C8 Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf: tensor data contained in data section (last end 11865517568 <= 11865517568)
  [PASS] C6 Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf: first offset == 0 (1 tensors)
  [PASS] C6 Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf: offsets monotonic (file order == offset order)
  [PASS] C7 Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf: info_end=173 data_start(align32)=192 (padding 19 B < 32)
  [PASS] C8 Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf: tensor data contained in data section (last end 11520258048 <= 11520258048)
  [PASS] C11 Qwen4-35B-A3B-UD-IQ2_XXS-*-of-00002: PLE isolated: exactly one per_layer_token_embd.weight in PLE-only part Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf (is_ple_only path eligible)

SUMMARY: 19 pass, 0 warn, 0 fail, 0 info -> VALID (exit 0)
```

## Gate #2 raw output — `scripts/vet_dispatch_coverage.py`

## Dispatch-coverage vetting report — Qwen4-35B-A3B-UD-IQ2_XXS-*-of-00002

Generated: 2026-12-08T08:31:43Z · host ubuntuai · vet_dispatch_coverage.py v1.0 (2026-12-08)
Gate (memo rec #5): **PASS-CONDITIONAL** — no measured dispatch gaps; UNMEASURED role classes need a rate-matrix row before adoption as NEW formats (existing artifacts serve under the stock stopgap policy)

### Inputs
- `~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` (11,876,524,128 B, GGUF v3, 911 tensors, 70 KV)
- `~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf` (11,520,258,240 B, GGUF v3, 1 tensors, 3 KV)

### Verdict summary

| verdict | role classes | tensors |
|---|---|---|
| GAP | 0 | 0 |
| GAP-RISK | 0 | 0 |
| LATENCY-BOUND | 4 | 164 |
| FAST | 4 | 33 |
| FAST-VERIFIED | 9 | 120 |
| UNMEASURED | 50 | 595 |
| **total** | **67** | **912** |

### Role-class rate matrix

One row per (role pattern x type). `measured` cites the production-kernel-rate matrix (optime campaign) where a row exists — citation, not verdict derivation. Verdicts come from the rule table only.

| role pattern | n | type | shape-class | op (static) | prod op | verdict | measured ms/tok · GB/s | rule |
|---|---|---|---|---|---|---|---|---|
| `blk.N.ffn_gate_inp.weight` | 41 | F32 [2048x256] | gemv_small_n | gemv | MUL_MAT | **LATENCY-BOUND** | UD 15.05 ms/tok · 40.31 c/tok; VAL 11.93 ms/tok · 40.31 c/tok | router_f32_LATENCY_BOUND |
| `blk.N.ffn_gate_inp_shexp.weight` | 41 | F32 [2048] | vector_1d | vector | MUL_MAT | **LATENCY-BOUND** | UD 4.835 ms/tok · 40.31 c/tok; VAL 3.963 ms/tok · 40.31 c/tok | router_f32_LATENCY_BOUND |
| `blk.N.hc_attn_up.weight` | 41 | Q4_K [256x8192] | gemv_small_k | gemv | MUL_MAT | **LATENCY-BOUND** | UD 4.544 ms/tok · 9.335 GB/s · 40.31 c/tok | hc_up_q4_k_dmmv_LATENCY_BOUND |
| `blk.N.hc_ffn_up.weight` | 41 | Q4_K [256x8192] | gemv_small_k | gemv | MUL_MAT | **LATENCY-BOUND** | UD 4.536 ms/tok · 10.7 GB/s · 40.31 c/tok | hc_up_q4_k_dmmv_LATENCY_BOUND |
| `blk.N.attn_qkv_gate.weight` | 30 | Q4_K [2048x12288] | gemv_large | gemv | MUL_MAT | **FAST** | UD 4.532 ms/tok · 83.15 GB/s · 30.23 c/tok; VAL 5.003 ms/tok · 70.52 GB/s · 30.23 c/tok | qkv_gate_q4_k_FAST |
| `blk.N.ple_conv1d.weight` | 1 | F16 [4x8192] | gemv_tiny_k | conv | MUL_MAT | **FAST** | UD 0.484 ms/tok · 1.008 c/tok | ple_conv1d_f16_FAST |
| `blk.N.ple_value.weight` | 1 | BF16 [2048x2048] | gemv_large | gemv | MUL_MAT | **FAST** | UD 0.141 ms/tok · 1.008 c/tok; VAL 0.131 ms/tok · 1.008 c/tok | ple_value_bf16_FAST |
| `output.weight` | 1 | Q5_K [2048x248320] | gemv_vocab | gemv | MUL_MAT | **FAST** | UD 1.702 ms/tok · 150.1 GB/s · 1.008 c/tok | output_vocab_gemv_FAST |
| `blk.N.ffn_down_exps.weight` | 24 | IQ2_XS [512x2048x256] | moe_expert | mul_mat_id | MUL_MAT_ID | **FAST-VERIFIED** | UD 4.422 ms/tok · 40.31 c/tok | experts_iq_mul_mat_id_FAST_VERIFIED |
| `blk.N.ffn_gate_exps.weight` | 24 | IQ2_XXS [2048x512x256] | moe_expert | mul_mat_id | MUL_MAT_ID | **FAST-VERIFIED** | UD 6.669 ms/tok · 40.31 c/tok | experts_iq_mul_mat_id_FAST_VERIFIED |
| `blk.N.ffn_up_exps.weight` | 24 | IQ2_XXS [2048x512x256] | moe_expert | mul_mat_id | MUL_MAT_ID | **FAST-VERIFIED** | UD 4.361 ms/tok · 40.31 c/tok | experts_iq_mul_mat_id_FAST_VERIFIED |
| `blk.N.ffn_down_exps.weight` | 8 | IQ2_S [512x2048x256] | moe_expert | mul_mat_id | MUL_MAT_ID | **FAST-VERIFIED** | UD 4.422 ms/tok · 40.31 c/tok | experts_iq_mul_mat_id_FAST_VERIFIED |
| `blk.N.ffn_down_exps.weight` | 8 | IQ3_XXS [512x2048x256] | moe_expert | mul_mat_id | MUL_MAT_ID | **FAST-VERIFIED** | UD 4.422 ms/tok · 40.31 c/tok; VAL 5.967 ms/tok · 22.71 GB/s · 40.31 c/tok | experts_iq_mul_mat_id_FAST_VERIFIED |
| `blk.N.ffn_gate_exps.weight` | 8 | IQ2_XS [2048x512x256] | moe_expert | mul_mat_id | MUL_MAT_ID | **FAST-VERIFIED** | UD 6.669 ms/tok · 40.31 c/tok | experts_iq_mul_mat_id_FAST_VERIFIED |
| `blk.N.ffn_gate_exps.weight` | 8 | IQ2_S [2048x512x256] | moe_expert | mul_mat_id | MUL_MAT_ID | **FAST-VERIFIED** | UD 6.669 ms/tok · 40.31 c/tok | experts_iq_mul_mat_id_FAST_VERIFIED |
| `blk.N.ffn_up_exps.weight` | 8 | IQ2_XS [2048x512x256] | moe_expert | mul_mat_id | MUL_MAT_ID | **FAST-VERIFIED** | UD 4.361 ms/tok · 40.31 c/tok | experts_iq_mul_mat_id_FAST_VERIFIED |
| `blk.N.ffn_up_exps.weight` | 8 | IQ2_S [2048x512x256] | moe_expert | mul_mat_id | MUL_MAT_ID | **FAST-VERIFIED** | UD 4.361 ms/tok · 40.31 c/tok | experts_iq_mul_mat_id_FAST_VERIFIED |
| `blk.N.hc_attn_norm.weight` | 41 | F32 [8192] | vector_1d | vector | - | **UNMEASURED** | - | - |
| `blk.N.hc_ffn_norm.weight` | 41 | F32 [8192] | vector_1d | vector | - | **UNMEASURED** | - | - |
| `blk.N.ffn_down_shexp.weight` | 40 | Q8_0 [512x2048] | gemv_small_k | gemv | MUL_MAT | **UNMEASURED** | UD 3.193 ms/tok · 17.99 GB/s · 40.31 c/tok | - |
| `blk.N.ffn_gate_shexp.weight` | 40 | Q8_0 [2048x512] | gemv_small_n | gemv | MUL_MAT | **UNMEASURED** | UD 3.636 ms/tok · 15.5 GB/s · 40.31 c/tok | - |
| `blk.N.ffn_up_shexp.weight` | 40 | Q8_0 [2048x512] | gemv_small_n | gemv | - | **UNMEASURED** | - | - |
| `blk.N.hc_attn_down_inject.weight` | 40 | Q8_0 [8192x260] | gemv_small_n | gemv | MUL_MAT | **UNMEASURED** | UD 3.706 ms/tok · 40.31 c/tok; VAL 3.387 ms/tok · 40.31 c/tok | - |
| `blk.N.hc_ffn_down_inject.weight` | 40 | Q8_0 [8192x260] | gemv_small_n | gemv | MUL_MAT | **UNMEASURED** | UD 3.28 ms/tok · 40.31 c/tok; VAL 3.087 ms/tok · 40.31 c/tok | - |
| `blk.N.ssm_a` | 30 | F32 [32] | vector_1d | vector | - | **UNMEASURED** | - | - |
| `blk.N.ssm_beta_alpha.weight` | 30 | Q8_0 [2048x64] | gemv_small_n | gemv | MUL_MAT | **UNMEASURED** | UD 2.252 ms/tok · 0.946 GB/s · 30.23 c/tok | - |
| `blk.N.ssm_conv1d.weight` | 30 | F32 [4x8192] | gemv_tiny_k | conv | - | **UNMEASURED** | - | - |
| `blk.N.ssm_dt.bias` | 30 | F32 [32] | vector_1d | vector | - | **UNMEASURED** | - | - |
| `blk.N.ssm_norm.weight` | 30 | F32 [128] | vector_1d | vector | - | **UNMEASURED** | - | - |
| `blk.N.ssm_out.weight` | 30 | Q6_K [4096x2048] | gemv_large | gemv | MUL_MAT | **UNMEASURED** | UD 3.135 ms/tok · 30.23 c/tok | - |
| `blk.N.attn_k_norm.weight` | 11 | F32 [256] | vector_1d | vector | - | **UNMEASURED** | - | - |
| `blk.N.attn_q_norm.weight` | 11 | F32 [256] | vector_1d | vector | - | **UNMEASURED** | - | - |
| `blk.N.indexer.k_norm.weight` | 11 | F32 [128] | vector_1d | vector | - | **UNMEASURED** | - | - |
| `blk.N.indexer.k_proj.weight` | 11 | BF16 [2048x128] | gemv_small_n | gemv | MUL_MAT | **UNMEASURED** | UD 1.085 ms/tok · 10.08 c/tok; VAL 0.932 ms/tok · 10.08 c/tok | - |
| `blk.N.indexer.q_norm.weight` | 11 | F32 [128] | vector_1d | vector | - | **UNMEASURED** | - | - |
| `blk.N.indexer.q_proj.weight` | 11 | BF16 [2048x512] | gemv_small_n | gemv | MUL_MAT | **UNMEASURED** | UD 1.215 ms/tok · 10.08 c/tok; VAL 1.086 ms/tok · 10.08 c/tok | - |
| `blk.N.attn_k.weight` | 10 | Q6_K [2048x512] | gemv_small_n | gemv | MUL_MAT | **UNMEASURED** | UD 0.508 ms/tok · 48.62 GB/s · 10.08 c/tok | - |
| `blk.N.attn_output.weight` | 10 | Q6_K [4096x2048] | gemv_large | gemv | MUL_MAT | **UNMEASURED** | UD 1.239 ms/tok · 10.08 c/tok; VAL 1.143 ms/tok · 10.08 c/tok | - |
| `blk.N.attn_q.weight` | 10 | Q6_K [2048x8192] | gemv_large | gemv | MUL_MAT | **UNMEASURED** | UD 1.469 ms/tok · 19.47 GB/s · 10.08 c/tok | - |
| `blk.N.attn_v.weight` | 10 | Q6_K [2048x512] | gemv_small_n | gemv | MUL_MAT | **UNMEASURED** | UD 0.694 ms/tok · 34.34 GB/s · 10.08 c/tok | - |
| `blk.N.attn_k.weight` | 1 | Q4_K [2048x512] | gemv_small_n | gemv | - | **UNMEASURED** | - | - |
| `blk.N.attn_output.weight` | 1 | Q4_K [4096x2048] | gemv_large | gemv | - | **UNMEASURED** | - | - |
| `blk.N.attn_q.weight` | 1 | Q4_K [2048x8192] | gemv_large | gemv | - | **UNMEASURED** | - | - |
| `blk.N.attn_v.weight` | 1 | Q4_K [2048x512] | gemv_small_n | gemv | - | **UNMEASURED** | - | - |
| `blk.N.ffn_down_exps.weight` | 1 | Q4_K [512x2048x256] | moe_expert | mul_mat_id | - | **UNMEASURED** | - | - |
| `blk.N.ffn_down_shexp.weight` | 1 | Q4_K [512x2048] | gemv_small_k | gemv | - | **UNMEASURED** | - | - |
| `blk.N.ffn_gate_exps.weight` | 1 | Q4_K [2048x512x256] | moe_expert | mul_mat_id | - | **UNMEASURED** | - | - |
| `blk.N.ffn_gate_shexp.weight` | 1 | Q4_K [2048x512] | gemv_small_n | gemv | - | **UNMEASURED** | - | - |
| `blk.N.ffn_up_exps.weight` | 1 | Q4_K [2048x512x256] | moe_expert | mul_mat_id | - | **UNMEASURED** | - | - |
| `blk.N.ffn_up_shexp.weight` | 1 | Q4_K [2048x512] | gemv_small_n | gemv | - | **UNMEASURED** | - | - |
| `blk.N.hc_attn_down_inject.weight` | 1 | Q4_K [8192x260] | gemv_small_n | gemv | - | **UNMEASURED** | - | - |
| `blk.N.hc_ffn_down_inject.weight` | 1 | Q4_K [8192x260] | gemv_small_n | gemv | - | **UNMEASURED** | - | - |
| `blk.N.nextn.eh_proj.weight` | 1 | Q4_K [4096x2048] | gemv_large | gemv | - | **UNMEASURED** | - | - |
| `blk.N.nextn.enorm.weight` | 1 | F32 [2048] | vector_1d | vector | - | **UNMEASURED** | - | - |
| `blk.N.nextn.hc_head_down.weight` | 1 | Q4_K [8192x256] | gemv_small_n | gemv | - | **UNMEASURED** | - | - |
| `blk.N.nextn.hc_head_norm.weight` | 1 | F32 [8192] | vector_1d | vector | - | **UNMEASURED** | - | - |
| `blk.N.nextn.hc_head_up.weight` | 1 | Q4_K [256x8192] | gemv_small_k | gemv | - | **UNMEASURED** | - | - |
| `blk.N.nextn.hnorm.weight` | 1 | F32 [8192] | vector_1d | vector | - | **UNMEASURED** | - | - |
| `blk.N.ple_key.weight` | 1 | BF16 [2048x8192] | gemv_large | gemv | MUL_MAT | **UNMEASURED** | UD 0.227 ms/tok · 1.008 c/tok; VAL 0.23 ms/tok · 1.008 c/tok | - |
| `blk.N.ple_norm_conv.weight` | 1 | F32 [8192] | vector_1d | vector | - | **UNMEASURED** | - | - |
| `blk.N.ple_norm_key.weight` | 1 | F32 [8192] | vector_1d | vector | - | **UNMEASURED** | - | - |
| `blk.N.ple_norm_query.weight` | 1 | F32 [8192] | vector_1d | vector | - | **UNMEASURED** | - | - |
| `output_hc_down.weight` | 1 | Q8_0 [8192x256] | gemv_small_n | gemv | MUL_MAT | **UNMEASURED** | UD 0.073 ms/tok · 1.008 c/tok; VAL 0.066 ms/tok · 1.008 c/tok | - |
| `output_hc_norm.weight` | 1 | F32 [8192] | vector_1d | vector | - | **UNMEASURED** | - | - |
| `output_hc_up.weight` | 1 | Q8_0 [256x8192] | gemv_small_k | gemv | MUL_MAT | **UNMEASURED** | UD 0.065 ms/tok · 1.008 c/tok; VAL 0.056 ms/tok · 1.008 c/tok | - |
| `per_layer_token_embd.weight` | 1 | IQ4_NL [128x160003584] | gather | gather | - | **UNMEASURED** | - | - |
| `token_embd.weight` | 1 | IQ4_NL [2048x248320] | gather | gather | - | **UNMEASURED** | - | - |

### Evidence & annotations
#### `blk.N.ffn_gate_inp.weight` [F32] — LATENCY-BOUND (rule `router_f32_LATENCY_BOUND`)
- evidence: router f32 small GEMVs (~5 GB/s effective, 40.3+40.3 calls/tok, 15.9-22.0 ms/tok combined): the largest steady NON-pathology cost in BOTH models — latency/call-count bound (100-350 us per call), fusion target. Flagged SLOW-LATENCY, NOT GAP (memo §5 reading).
- source: QUANT-CO-DESIGN.md §5 row router + §5 reading; FINDINGS.md secondary findings #2
#### `blk.N.ffn_gate_inp_shexp.weight` [F32] — LATENCY-BOUND (rule `router_f32_LATENCY_BOUND`)
- evidence: router f32 small GEMVs (~5 GB/s effective, 40.3+40.3 calls/tok, 15.9-22.0 ms/tok combined): the largest steady NON-pathology cost in BOTH models — latency/call-count bound (100-350 us per call), fusion target. Flagged SLOW-LATENCY, NOT GAP (memo §5 reading).
- source: QUANT-CO-DESIGN.md §5 row router + §5 reading; FINDINGS.md secondary findings #2
#### `blk.N.hc_attn_up.weight` [Q4_K] — LATENCY-BOUND (rule `hc_up_q4_k_dmmv_LATENCY_BOUND`)
- evidence: hc_up q4_K via quantize_row_q8_1 DMMV subpath (UD): 9.1-10.5 ms/tok, ~10 GB/s, 80.6 calls/tok vs q8_0-plain 5.4-6.2 ms/tok / 31.8 GB/s at similar shapes — the DMMV subpath is NOT paying off (inversion flagged 'investigate'); latency/call-count bound class.
- source: QUANT-CO-DESIGN.md §5 row hc_up; FINDINGS.md secondary #4; VAL-DECODE-PATHOLOGY.md Round 3 diff
#### `blk.N.hc_ffn_up.weight` [Q4_K] — LATENCY-BOUND (rule `hc_up_q4_k_dmmv_LATENCY_BOUND`)
- evidence: hc_up q4_K via quantize_row_q8_1 DMMV subpath (UD): 9.1-10.5 ms/tok, ~10 GB/s, 80.6 calls/tok vs q8_0-plain 5.4-6.2 ms/tok / 31.8 GB/s at similar shapes — the DMMV subpath is NOT paying off (inversion flagged 'investigate'); latency/call-count bound class.
- source: QUANT-CO-DESIGN.md §5 row hc_up; FINDINGS.md secondary #4; VAL-DECODE-PATHOLOGY.md Round 3 diff
#### `blk.N.attn_qkv_gate.weight` [Q4_K] — FAST (rule `qkv_gate_q4_k_FAST`)
- evidence: q4_K qkv_gate [2048,12288] x30.2 calls/tok: 83.1 GB/s (UD) / 70.5 (VAL); identical-role control passes within 1.1x across models (4.5 vs 5.0 ms/tok) — measurement variance only.
- source: QUANT-CO-DESIGN.md §5 row qkv_gate; optime/agg_{UD,VAL}.csv
#### `blk.N.ple_conv1d.weight` [F16] — FAST (rule `ple_conv1d_f16_FAST`)
- evidence: f16 twin of the identical [4,1,8192] GEMV shape: 483 us median (UD optime row; steady-state 0.24-0.48 ms/tok). The GAP is the bf16 dispatch, not the shape.
- source: optime/agg_UD.csv row blk.*.ple_conv1d.weight (f16); FINDINGS.md
#### `blk.N.ple_value.weight` [BF16] — FAST (rule `ple_value_bf16_FAST`)
- evidence: bf16 fine at [2048,2048]: 141 us UD / 117 us VAL median (0.14 / 0.117 ms/tok). Control proving the bf16 GAP is shape-class-specific, not format-wide.
- source: QUANT-CO-DESIGN.md §5 row ple_value; FINDINGS.md ple evidence
#### `output.weight` [Q5_K] — FAST (rule `output_vocab_gemv_FAST`)
- evidence: vocab GEMV output.weight [2048,248320]: 150.1 GB/s (q5_K UD) / 148.3 (q6_K VAL) — 'healthy' both, 1.7-2.0 ms/tok.
- source: QUANT-CO-DESIGN.md §5 row output.weight; optime/agg_{UD,VAL}.csv
#### `blk.N.ffn_down_exps.weight` [IQ2_XS] — FAST-VERIFIED (rule `experts_iq_mul_mat_id_FAST_VERIFIED`)
- evidence: iq2 mul_mat_id experts 15.5 ms/tok (UD) vs iq3 19.0 (VAL) = 1.23x = byte-traffic delta, 19-24 GB/s implied, 2.5% of device time — HEALTHY. The ranked suspect #1 was REFUTED by direct per-op measurement; verdict cross-verified by the byte-proportionality of the UD/VAL ratio.
- source: FINDINGS.md expert-refutation; QUANT-CO-DESIGN.md §3/§5; VAL-DECODE-PATHOLOGY.md Round 5
#### `blk.N.ffn_down_exps.weight` [IQ2_S] — FAST-VERIFIED (rule `experts_iq_mul_mat_id_FAST_VERIFIED`)
- evidence: iq2 mul_mat_id experts 15.5 ms/tok (UD) vs iq3 19.0 (VAL) = 1.23x = byte-traffic delta, 19-24 GB/s implied, 2.5% of device time — HEALTHY. The ranked suspect #1 was REFUTED by direct per-op measurement; verdict cross-verified by the byte-proportionality of the UD/VAL ratio.
- source: FINDINGS.md expert-refutation; QUANT-CO-DESIGN.md §3/§5; VAL-DECODE-PATHOLOGY.md Round 5
#### `blk.N.ffn_down_exps.weight` [IQ3_XXS] — FAST-VERIFIED (rule `experts_iq_mul_mat_id_FAST_VERIFIED`)
- evidence: iq2 mul_mat_id experts 15.5 ms/tok (UD) vs iq3 19.0 (VAL) = 1.23x = byte-traffic delta, 19-24 GB/s implied, 2.5% of device time — HEALTHY. The ranked suspect #1 was REFUTED by direct per-op measurement; verdict cross-verified by the byte-proportionality of the UD/VAL ratio.
- source: FINDINGS.md expert-refutation; QUANT-CO-DESIGN.md §3/§5; VAL-DECODE-PATHOLOGY.md Round 5
#### `blk.N.ffn_gate_exps.weight` [IQ2_XXS] — FAST-VERIFIED (rule `experts_iq_mul_mat_id_FAST_VERIFIED`)
- evidence: iq2 mul_mat_id experts 15.5 ms/tok (UD) vs iq3 19.0 (VAL) = 1.23x = byte-traffic delta, 19-24 GB/s implied, 2.5% of device time — HEALTHY. The ranked suspect #1 was REFUTED by direct per-op measurement; verdict cross-verified by the byte-proportionality of the UD/VAL ratio.
- source: FINDINGS.md expert-refutation; QUANT-CO-DESIGN.md §3/§5; VAL-DECODE-PATHOLOGY.md Round 5
#### `blk.N.ffn_gate_exps.weight` [IQ2_XS] — FAST-VERIFIED (rule `experts_iq_mul_mat_id_FAST_VERIFIED`)
- evidence: iq2 mul_mat_id experts 15.5 ms/tok (UD) vs iq3 19.0 (VAL) = 1.23x = byte-traffic delta, 19-24 GB/s implied, 2.5% of device time — HEALTHY. The ranked suspect #1 was REFUTED by direct per-op measurement; verdict cross-verified by the byte-proportionality of the UD/VAL ratio.
- source: FINDINGS.md expert-refutation; QUANT-CO-DESIGN.md §3/§5; VAL-DECODE-PATHOLOGY.md Round 5
#### `blk.N.ffn_gate_exps.weight` [IQ2_S] — FAST-VERIFIED (rule `experts_iq_mul_mat_id_FAST_VERIFIED`)
- evidence: iq2 mul_mat_id experts 15.5 ms/tok (UD) vs iq3 19.0 (VAL) = 1.23x = byte-traffic delta, 19-24 GB/s implied, 2.5% of device time — HEALTHY. The ranked suspect #1 was REFUTED by direct per-op measurement; verdict cross-verified by the byte-proportionality of the UD/VAL ratio.
- source: FINDINGS.md expert-refutation; QUANT-CO-DESIGN.md §3/§5; VAL-DECODE-PATHOLOGY.md Round 5
#### `blk.N.ffn_up_exps.weight` [IQ2_XXS] — FAST-VERIFIED (rule `experts_iq_mul_mat_id_FAST_VERIFIED`)
- evidence: iq2 mul_mat_id experts 15.5 ms/tok (UD) vs iq3 19.0 (VAL) = 1.23x = byte-traffic delta, 19-24 GB/s implied, 2.5% of device time — HEALTHY. The ranked suspect #1 was REFUTED by direct per-op measurement; verdict cross-verified by the byte-proportionality of the UD/VAL ratio.
- source: FINDINGS.md expert-refutation; QUANT-CO-DESIGN.md §3/§5; VAL-DECODE-PATHOLOGY.md Round 5
#### `blk.N.ffn_up_exps.weight` [IQ2_XS] — FAST-VERIFIED (rule `experts_iq_mul_mat_id_FAST_VERIFIED`)
- evidence: iq2 mul_mat_id experts 15.5 ms/tok (UD) vs iq3 19.0 (VAL) = 1.23x = byte-traffic delta, 19-24 GB/s implied, 2.5% of device time — HEALTHY. The ranked suspect #1 was REFUTED by direct per-op measurement; verdict cross-verified by the byte-proportionality of the UD/VAL ratio.
- source: FINDINGS.md expert-refutation; QUANT-CO-DESIGN.md §3/§5; VAL-DECODE-PATHOLOGY.md Round 5
#### `blk.N.ffn_up_exps.weight` [IQ2_S] — FAST-VERIFIED (rule `experts_iq_mul_mat_id_FAST_VERIFIED`)
- evidence: iq2 mul_mat_id experts 15.5 ms/tok (UD) vs iq3 19.0 (VAL) = 1.23x = byte-traffic delta, 19-24 GB/s implied, 2.5% of device time — HEALTHY. The ranked suspect #1 was REFUTED by direct per-op measurement; verdict cross-verified by the byte-proportionality of the UD/VAL ratio.
- source: FINDINGS.md expert-refutation; QUANT-CO-DESIGN.md §3/§5; VAL-DECODE-PATHOLOGY.md Round 5
#### `blk.N.attn_k.weight` [Q6_K] — UNMEASURED
- note: rate-matrix row EXISTS but no promoting rule — measured not promoted (cite-before-adopt, rec #5): UD blk.*.attn_k.weight MUL_MAT q6_K: 0.508 ms/tok / 48.62 GB/s
#### `blk.N.attn_k.weight` [Q4_K] — UNMEASURED
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.attn_k_norm.weight` [F32] — UNMEASURED
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.attn_output.weight` [Q6_K] — UNMEASURED
- note: rate-matrix row EXISTS but no promoting rule — measured not promoted (cite-before-adopt, rec #5): UD blk.*.attn_output.weight MUL_MAT q6_K: 1.239 ms/tok; VAL blk.*.attn_output.weight MUL_MAT q6_K: 1.143 ms/tok
#### `blk.N.attn_output.weight` [Q4_K] — UNMEASURED
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.attn_q.weight` [Q6_K] — UNMEASURED
- note: rate-matrix row EXISTS but no promoting rule — measured not promoted (cite-before-adopt, rec #5): UD blk.*.attn_q.weight MUL_MAT q6_K: 1.469 ms/tok / 19.47 GB/s
#### `blk.N.attn_q.weight` [Q4_K] — UNMEASURED
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.attn_q_norm.weight` [F32] — UNMEASURED
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.attn_v.weight` [Q6_K] — UNMEASURED
- note: rate-matrix row EXISTS but no promoting rule — measured not promoted (cite-before-adopt, rec #5): UD blk.*.attn_v.weight MUL_MAT q6_K: 0.694 ms/tok / 34.34 GB/s
#### `blk.N.attn_v.weight` [Q4_K] — UNMEASURED
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.ffn_down_exps.weight` [Q4_K] — UNMEASURED
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.ffn_down_shexp.weight` [Q8_0] — UNMEASURED
- note: rate-matrix row EXISTS but no promoting rule — measured not promoted (cite-before-adopt, rec #5): UD blk.*.ffn_down_shexp.weight MUL_MAT q8_0: 3.193 ms/tok / 17.99 GB/s
#### `blk.N.ffn_down_shexp.weight` [Q4_K] — UNMEASURED
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.ffn_gate_exps.weight` [Q4_K] — UNMEASURED
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.ffn_gate_shexp.weight` [Q8_0] — UNMEASURED
- note: rate-matrix row EXISTS but no promoting rule — measured not promoted (cite-before-adopt, rec #5): UD blk.*.ffn_gate_shexp.weight MUL_MAT q8_0: 3.636 ms/tok / 15.5 GB/s
#### `blk.N.ffn_gate_shexp.weight` [Q4_K] — UNMEASURED
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.ffn_up_exps.weight` [Q4_K] — UNMEASURED
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.ffn_up_shexp.weight` [Q8_0] — UNMEASURED
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.ffn_up_shexp.weight` [Q4_K] — UNMEASURED
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.hc_attn_down_inject.weight` [Q8_0] — UNMEASURED
- note: rate-matrix row EXISTS but no promoting rule — measured not promoted (cite-before-adopt, rec #5): UD blk.*.hc_attn_down_inject.weight MUL_MAT q8_0: 3.706 ms/tok; VAL blk.*.hc_attn_down_inject.weight MUL_MAT q8_0: 3.387 ms/tok
#### `blk.N.hc_attn_down_inject.weight` [Q4_K] — UNMEASURED
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.hc_attn_norm.weight` [F32] — UNMEASURED
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.hc_ffn_down_inject.weight` [Q8_0] — UNMEASURED
- note: rate-matrix row EXISTS but no promoting rule — measured not promoted (cite-before-adopt, rec #5): UD blk.*.hc_ffn_down_inject.weight MUL_MAT q8_0: 3.28 ms/tok; VAL blk.*.hc_ffn_down_inject.weight MUL_MAT q8_0: 3.087 ms/tok
#### `blk.N.hc_ffn_down_inject.weight` [Q4_K] — UNMEASURED
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.hc_ffn_norm.weight` [F32] — UNMEASURED
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.indexer.k_norm.weight` [F32] — UNMEASURED
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.indexer.k_proj.weight` [BF16] — UNMEASURED
- note: rate-matrix row EXISTS but no promoting rule — measured not promoted (cite-before-adopt, rec #5): UD blk.*.indexer.k_proj.weight MUL_MAT bf16: 1.085 ms/tok; VAL blk.*.indexer.k_proj.weight MUL_MAT bf16: 0.932 ms/tok
#### `blk.N.indexer.q_norm.weight` [F32] — UNMEASURED
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.indexer.q_proj.weight` [BF16] — UNMEASURED
- note: rate-matrix row EXISTS but no promoting rule — measured not promoted (cite-before-adopt, rec #5): UD blk.*.indexer.q_proj.weight MUL_MAT bf16: 1.215 ms/tok; VAL blk.*.indexer.q_proj.weight MUL_MAT bf16: 1.086 ms/tok
#### `blk.N.nextn.eh_proj.weight` [Q4_K] — UNMEASURED
- note: MTP head block — idle in the production census (stock MTP measured net-negative 12.7 vs 28.8 t/s; fused draft-verify is a Phase 2 engine kernel item, 4.3-4.7x/token amortization measured in kernel-lab).
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.nextn.enorm.weight` [F32] — UNMEASURED
- note: MTP head block — idle in the production census (stock MTP measured net-negative 12.7 vs 28.8 t/s; fused draft-verify is a Phase 2 engine kernel item, 4.3-4.7x/token amortization measured in kernel-lab).
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.nextn.hc_head_down.weight` [Q4_K] — UNMEASURED
- note: MTP head block — idle in the production census (stock MTP measured net-negative 12.7 vs 28.8 t/s; fused draft-verify is a Phase 2 engine kernel item, 4.3-4.7x/token amortization measured in kernel-lab).
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.nextn.hc_head_norm.weight` [F32] — UNMEASURED
- note: MTP head block — idle in the production census (stock MTP measured net-negative 12.7 vs 28.8 t/s; fused draft-verify is a Phase 2 engine kernel item, 4.3-4.7x/token amortization measured in kernel-lab).
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.nextn.hc_head_up.weight` [Q4_K] — UNMEASURED
- note: MTP head block — idle in the production census (stock MTP measured net-negative 12.7 vs 28.8 t/s; fused draft-verify is a Phase 2 engine kernel item, 4.3-4.7x/token amortization measured in kernel-lab).
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.nextn.hnorm.weight` [F32] — UNMEASURED
- note: MTP head block — idle in the production census (stock MTP measured net-negative 12.7 vs 28.8 t/s; fused draft-verify is a Phase 2 engine kernel item, 4.3-4.7x/token amortization measured in kernel-lab).
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.ple_key.weight` [BF16] — UNMEASURED
- note: rate-matrix row EXISTS but no promoting rule — measured not promoted (cite-before-adopt, rec #5): UD blk.*.ple_key.weight MUL_MAT bf16: 0.227 ms/tok; VAL blk.*.ple_key.weight MUL_MAT bf16: 0.23 ms/tok
#### `blk.N.ple_norm_conv.weight` [F32] — UNMEASURED
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.ple_norm_key.weight` [F32] — UNMEASURED
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.ple_norm_query.weight` [F32] — UNMEASURED
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.ssm_a` [F32] — UNMEASURED
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.ssm_beta_alpha.weight` [Q8_0] — UNMEASURED
- note: rate-matrix row EXISTS but no promoting rule — measured not promoted (cite-before-adopt, rec #5): UD blk.*.ssm_beta_alpha.weight MUL_MAT q8_0: 2.252 ms/tok / 0.946 GB/s
#### `blk.N.ssm_conv1d.weight` [F32] — UNMEASURED
- note: GDN conv weight [4,8192] f32 — same shape class as the ple_conv1d GAP class, but production dispatches it inside the fused SSM_CONV op (optime node_35, f32, 53 us median — healthy), not as a GEMV. GEMV-class dispatch for this type/shape is unmeasured.
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.ssm_dt.bias` [F32] — UNMEASURED
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.ssm_norm.weight` [F32] — UNMEASURED
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `blk.N.ssm_out.weight` [Q6_K] — UNMEASURED
- note: rate-matrix row EXISTS but no promoting rule — measured not promoted (cite-before-adopt, rec #5): UD blk.*.ssm_out.weight MUL_MAT q6_K: 3.135 ms/tok
#### `output_hc_down.weight` [Q8_0] — UNMEASURED
- note: rate-matrix row EXISTS but no promoting rule — measured not promoted (cite-before-adopt, rec #5): UD output_hc_down.weight MUL_MAT q8_0: 0.073 ms/tok; VAL output_hc_down.weight MUL_MAT q8_0: 0.066 ms/tok
#### `output_hc_norm.weight` [F32] — UNMEASURED
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `output_hc_up.weight` [Q8_0] — UNMEASURED
- note: rate-matrix row EXISTS but no promoting rule — measured not promoted (cite-before-adopt, rec #5): UD output_hc_up.weight MUL_MAT q8_0: 0.065 ms/tok; VAL output_hc_up.weight MUL_MAT q8_0: 0.056 ms/tok
#### `per_layer_token_embd.weight` [IQ4_NL] — UNMEASURED
- note: GET_ROWS gather role (embedding / PLE table), not a matmul dispatch. PLE tensor is TENSOR_READ_LAZY -> CPU_Mapped in ANY topology (host-lazy row gathers ~1152 B/token, kernel-lab 2026-12-07 — negligible traffic).
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates
#### `token_embd.weight` [IQ4_NL] — UNMEASURED
- note: GET_ROWS gather role (embedding / PLE table), not a matmul dispatch. PLE tensor is TENSOR_READ_LAZY -> CPU_Mapped in ANY topology (host-lazy row gathers ~1152 B/token, kernel-lab 2026-12-07 — negligible traffic).
- note: no production-kernel measurement and no rule for this role class — UNMEASURED is first-class; the tool does not invent rates

### Rate-matrix provenance & method
- dataset: GGML_SYCL_OPTIME per-op device timing, tg128 (-p 0 -n 128 -r 1 -ngl 99 -fa 1)
- campaign: results/2026-12-08-tier-envelope/pathology-investigation/optime/ (agg_matrix.txt, agg_{UD,VAL}.{txt,csv}, FINDINGS.md)
- stack stamp: host gpu-host (Arc Pro B50, xe driver, oneAPI 2026.1, compute-runtime 26.40.40196.15, Level Zero 1.34.0, llama.cpp b12992-1-g0570c9701, kernel 7.0.0-44-generic)
- bias: serialized-drain timing adds ~20-80 us/op common-mode floor; ratios robust, absolutes inflate ~1.2-2x; 2026-12-08 host-state anomaly (806 MHz vCPU cap + PLE mmap refaults) depressed absolutes 2-4x — same-window ratios are the valid comparisons (FINDINGS.md).
- UNMEASURED is a first-class verdict: promotion requires a rule citing a measurement (rule table is data — extend via code PR or --rules JSON).
- 'format support != format speed': dispatch coverage is shape-class-aware and per-role (memo §5 reading).

