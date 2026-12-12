# Dispatch-coverage vetting report — Qwen4-35B-A3B-UD-IQ2_XXS-*-of-00002

Generated: 2026-12-12T16:58:53Z · host ubuntuai · vet_dispatch_coverage.py v1.1 (2026-12-12)
Gate (memo rec #5): **PASS** — fully covered, no gaps

## Inputs
- `~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` (11,876,524,128 B, GGUF v3, 911 tensors, 70 KV)
- `~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf` (11,520,258,240 B, GGUF v3, 1 tensors, 3 KV)

## Verdict summary

| verdict | role classes | tensors |
|---|---|---|
| GAP | 0 | 0 |
| GAP-RISK | 0 | 0 |
| LATENCY-BOUND | 7 | 216 |
| FAST | 51 | 576 |
| FAST-VERIFIED | 9 | 120 |
| **total** | **67** | **912** |

## Role-class rate matrix

One row per (role pattern x type). `measured` cites the production-kernel-rate matrix (optime campaign) where a row exists — citation, not verdict derivation. Verdicts come from the rule table only.

| role pattern | n | type | shape-class | op (static) | prod op | verdict | measured ms/tok · GB/s | rule |
|---|---|---|---|---|---|---|---|---|
| `blk.N.ffn_gate_inp.weight` | 41 | F32 [2048x256] | gemv_small_n | gemv | MUL_MAT,MUL_MAT,ROUTER_FUSED,ROUTER_FUSED | **LATENCY-BOUND** | agg_UD_old.csv 15.05 ms/tok · 40.31 c/tok; VAL 11.93 ms/tok · 40.31 c/tok | router_f32_LATENCY_BOUND |
| `blk.N.ffn_gate_inp_shexp.weight` | 41 | F32 [2048] | vector_1d | vector | MUL_MAT | **LATENCY-BOUND** | agg_UD_old.csv 4.835 ms/tok · 40.31 c/tok; VAL 3.963 ms/tok · 40.31 c/tok | router_f32_LATENCY_BOUND |
| `blk.N.hc_attn_up.weight` | 41 | Q4_K [256x8192] | gemv_small_k | gemv | MUL_MAT | **LATENCY-BOUND** | agg_UD_old.csv 4.544 ms/tok · 9.335 GB/s · 40.31 c/tok; UD2 1.82 ms/tok · 47.86 GB/s · 40.31 c/tok | hc_up_q4_k_dmmv_LATENCY_BOUND |
| `blk.N.hc_ffn_up.weight` | 41 | Q4_K [256x8192] | gemv_small_k | gemv | MUL_MAT | **LATENCY-BOUND** | agg_UD_old.csv 4.536 ms/tok · 10.7 GB/s · 40.31 c/tok; UD2 1.85 ms/tok · 54.53 GB/s · 40.31 c/tok | hc_up_q4_k_dmmv_LATENCY_BOUND |
| `blk.N.ssm_beta_alpha.weight` | 30 | Q8_0 [2048x64] | gemv_small_n | gemv | MUL_MAT | **LATENCY-BOUND** | agg_UD_old.csv 2.252 ms/tok · 0.946 GB/s · 30.23 c/tok; UD2 0.738 ms/tok · 3.343 GB/s · 30.23 c/tok | ssm_beta_alpha_q8_LATENCY_BOUND |
| `blk.N.indexer.k_proj.weight` | 11 | BF16 [2048x128] | gemv_small_n | gemv | MUL_MAT | **LATENCY-BOUND** | agg_UD_old.csv 1.085 ms/tok · 10.08 c/tok; VAL 0.932 ms/tok · 10.08 c/tok | indexer_bf16_smalln_LATENCY_BOUND |
| `blk.N.indexer.q_proj.weight` | 11 | BF16 [2048x512] | gemv_small_n | gemv | MUL_MAT | **LATENCY-BOUND** | agg_UD_old.csv 1.215 ms/tok · 10.08 c/tok; VAL 1.086 ms/tok · 10.08 c/tok | indexer_bf16_smalln_LATENCY_BOUND |
| `blk.N.hc_attn_norm.weight` | 41 | F32 [8192] | vector_1d | vector | - | **FAST** | - | norm_f32_HOST_SIDE_FAST |
| `blk.N.hc_ffn_norm.weight` | 41 | F32 [8192] | vector_1d | vector | - | **FAST** | - | norm_f32_HOST_SIDE_FAST |
| `blk.N.ffn_down_shexp.weight` | 40 | Q8_0 [512x2048] | gemv_small_k | gemv | MUL_MAT | **FAST** | agg_UD_old.csv 3.193 ms/tok · 17.99 GB/s · 40.31 c/tok; UD2 1.243 ms/tok · 99.12 GB/s · 40.31 c/tok | shexp_q8_FAST |
| `blk.N.ffn_gate_shexp.weight` | 40 | Q8_0 [2048x512] | gemv_small_n | gemv | MUL_MAT | **FAST** | agg_UD_old.csv 3.636 ms/tok · 15.5 GB/s · 40.31 c/tok; UD2 1.573 ms/tok · 72.5 GB/s · 40.31 c/tok | shexp_q8_FAST |
| `blk.N.ffn_up_shexp.weight` | 40 | Q8_0 [2048x512] | gemv_small_n | gemv | - | **FAST** | - | ffn_up_shexp_NOT_INDEPENDENTLY_DISPATCHED |
| `blk.N.hc_attn_down_inject.weight` | 40 | Q8_0 [8192x260] | gemv_small_n | gemv | MUL_MAT | **FAST** | agg_UD_old.csv 3.706 ms/tok · 40.31 c/tok; VAL 3.387 ms/tok · 40.31 c/tok | hc_inject_q8_FAST |
| `blk.N.hc_ffn_down_inject.weight` | 40 | Q8_0 [8192x260] | gemv_small_n | gemv | MUL_MAT | **FAST** | agg_UD_old.csv 3.28 ms/tok · 40.31 c/tok; VAL 3.087 ms/tok · 40.31 c/tok | hc_inject_q8_FAST |
| `blk.N.attn_qkv_gate.weight` | 30 | Q4_K [2048x12288] | gemv_large | gemv | MUL_MAT | **FAST** | agg_UD_old.csv 4.532 ms/tok · 83.15 GB/s · 30.23 c/tok; VAL 5.003 ms/tok · 70.52 GB/s · 30.23 c/tok | qkv_gate_q4_k_FAST |
| `blk.N.ssm_a` | 30 | F32 [32] | vector_1d | vector | MUL | **FAST** | MTP nan ms/tok · 12.42 c/tok | norm_f32_HOST_SIDE_FAST |
| `blk.N.ssm_conv1d.weight` | 30 | F32 [4x8192] | gemv_tiny_k | conv | SSM_CONV | **FAST** | UD2 0.641 ms/tok · 30.23 c/tok; MTP nan ms/tok · 12.66 c/tok | ssm_conv1d_f32_SSM_CONV_FAST |
| `blk.N.ssm_dt.bias` | 30 | F32 [32] | vector_1d | vector | ADD | **FAST** | UD2 0.601 ms/tok · 30.23 c/tok; MTP nan ms/tok · 12.66 c/tok | ssm_dt_bias_f32_FAST |
| `blk.N.ssm_norm.weight` | 30 | F32 [128] | vector_1d | vector | - | **FAST** | - | norm_f32_HOST_SIDE_FAST |
| `blk.N.ssm_out.weight` | 30 | Q6_K [4096x2048] | gemv_large | gemv | MUL_MAT | **FAST** | agg_UD_old.csv 3.135 ms/tok · 30.23 c/tok; UD2 1.821 ms/tok · 30.23 c/tok | ssm_out_q6_k_FAST |
| `blk.N.attn_k_norm.weight` | 11 | F32 [256] | vector_1d | vector | - | **FAST** | - | norm_f32_HOST_SIDE_FAST |
| `blk.N.attn_q_norm.weight` | 11 | F32 [256] | vector_1d | vector | - | **FAST** | - | norm_f32_HOST_SIDE_FAST |
| `blk.N.indexer.k_norm.weight` | 11 | F32 [128] | vector_1d | vector | - | **FAST** | - | norm_f32_HOST_SIDE_FAST |
| `blk.N.indexer.q_norm.weight` | 11 | F32 [128] | vector_1d | vector | - | **FAST** | - | norm_f32_HOST_SIDE_FAST |
| `blk.N.attn_k.weight` | 10 | Q6_K [2048x512] | gemv_small_n | gemv | MUL_MAT | **FAST** | agg_UD_old.csv 0.508 ms/tok · 48.62 GB/s · 10.08 c/tok; UD2 0.262 ms/tok · 342.5 GB/s · 10.08 c/tok | attn_qkv_q6_k_FAST |
| `blk.N.attn_output.weight` | 10 | Q6_K [4096x2048] | gemv_large | gemv | MUL_MAT | **FAST** | agg_UD_old.csv 1.239 ms/tok · 10.08 c/tok; VAL 1.143 ms/tok · 10.08 c/tok | attn_qkv_q6_k_FAST |
| `blk.N.attn_q.weight` | 10 | Q6_K [2048x8192] | gemv_large | gemv | MUL_MAT | **FAST** | agg_UD_old.csv 1.469 ms/tok · 19.47 GB/s · 10.08 c/tok; UD2 0.972 ms/tok · 94.44 GB/s · 10.08 c/tok | attn_qkv_q6_k_FAST |
| `blk.N.attn_v.weight` | 10 | Q6_K [2048x512] | gemv_small_n | gemv | MUL_MAT | **FAST** | agg_UD_old.csv 0.694 ms/tok · 34.34 GB/s · 10.08 c/tok; UD2 0.282 ms/tok · 324.4 GB/s · 10.08 c/tok | attn_qkv_q6_k_FAST |
| `blk.N.attn_k.weight` | 1 | Q4_K [2048x512] | gemv_small_n | gemv | MUL_MAT | **FAST** | MTP nan ms/tok · 306.3 GB/s · 5.438 c/tok | mtp_attn_q4_k_FAST |
| `blk.N.attn_output.weight` | 1 | Q4_K [4096x2048] | gemv_large | gemv | MUL_MAT | **FAST** | MTP nan ms/tok · 5.438 c/tok | mtp_attn_q4_k_FAST |
| `blk.N.attn_q.weight` | 1 | Q4_K [2048x8192] | gemv_large | gemv | MUL_MAT | **FAST** | MTP nan ms/tok · 97.56 GB/s · 5.438 c/tok | mtp_attn_q4_k_FAST |
| `blk.N.attn_v.weight` | 1 | Q4_K [2048x512] | gemv_small_n | gemv | MUL_MAT | **FAST** | MTP nan ms/tok · 237.6 GB/s · 5.438 c/tok | mtp_attn_q4_k_FAST |
| `blk.N.ffn_down_exps.weight` | 1 | Q4_K [512x2048x256] | moe_expert | mul_mat_id | MUL_MAT_ID | **FAST** | MTP nan ms/tok · 18.09 c/tok | mtp_experts_q4_k_FAST |
| `blk.N.ffn_down_shexp.weight` | 1 | Q4_K [512x2048] | gemv_small_k | gemv | MUL_MAT | **FAST** | MTP nan ms/tok · 80.31 GB/s · 18.09 c/tok | mtp_shexp_q4_k_FAST |
| `blk.N.ffn_gate_exps.weight` | 1 | Q4_K [2048x512x256] | moe_expert | mul_mat_id | MUL_MAT_ID | **FAST** | MTP nan ms/tok · 18.09 c/tok | mtp_experts_q4_k_FAST |
| `blk.N.ffn_gate_shexp.weight` | 1 | Q4_K [2048x512] | gemv_small_n | gemv | MUL_MAT | **FAST** | MTP nan ms/tok · 39.26 GB/s · 18.09 c/tok | mtp_shexp_q4_k_FAST |
| `blk.N.ffn_up_exps.weight` | 1 | Q4_K [2048x512x256] | moe_expert | mul_mat_id | MUL_MAT_ID | **FAST** | MTP nan ms/tok · 18.09 c/tok | mtp_experts_q4_k_FAST |
| `blk.N.ffn_up_shexp.weight` | 1 | Q4_K [2048x512] | gemv_small_n | gemv | - | **FAST** | - | ffn_up_shexp_NOT_INDEPENDENTLY_DISPATCHED |
| `blk.N.hc_attn_down_inject.weight` | 1 | Q4_K [8192x260] | gemv_small_n | gemv | MUL_MAT | **FAST** | MTP nan ms/tok · 18.09 c/tok | mtp_hc_inject_q4_k_FAST |
| `blk.N.hc_ffn_down_inject.weight` | 1 | Q4_K [8192x260] | gemv_small_n | gemv | MUL_MAT | **FAST** | MTP nan ms/tok · 18.09 c/tok | mtp_hc_inject_q4_k_FAST |
| `blk.N.nextn.eh_proj.weight` | 1 | Q4_K [4096x2048] | gemv_large | gemv | MUL_MAT | **FAST** | MTP nan ms/tok · 1.219 c/tok | nextn_q4_k_FAST |
| `blk.N.nextn.enorm.weight` | 1 | F32 [2048] | vector_1d | vector | - | **FAST** | - | norm_f32_HOST_SIDE_FAST |
| `blk.N.nextn.hc_head_down.weight` | 1 | Q4_K [8192x256] | gemv_small_n | gemv | MUL_MAT | **FAST** | MTP nan ms/tok · 0.8047 c/tok | nextn_q4_k_FAST |
| `blk.N.nextn.hc_head_norm.weight` | 1 | F32 [8192] | vector_1d | vector | - | **FAST** | - | norm_f32_HOST_SIDE_FAST |
| `blk.N.nextn.hc_head_up.weight` | 1 | Q4_K [256x8192] | gemv_small_k | gemv | MUL_MAT | **FAST** | MTP nan ms/tok · 0.8047 c/tok | nextn_q4_k_FAST |
| `blk.N.nextn.hnorm.weight` | 1 | F32 [8192] | vector_1d | vector | - | **FAST** | - | norm_f32_HOST_SIDE_FAST |
| `blk.N.ple_conv1d.weight` | 1 | F16 [4x8192] | gemv_tiny_k | conv | MUL_MAT | **FAST** | agg_UD_old.csv 0.484 ms/tok · 1.008 c/tok; UD2 0.186 ms/tok · 1.008 c/tok | ple_conv1d_f16_FAST |
| `blk.N.ple_key.weight` | 1 | BF16 [2048x8192] | gemv_large | gemv | MUL_MAT | **FAST** | agg_UD_old.csv 0.227 ms/tok · 1.008 c/tok; VAL 0.23 ms/tok · 1.008 c/tok | ple_key_bf16_FAST |
| `blk.N.ple_norm_conv.weight` | 1 | F32 [8192] | vector_1d | vector | - | **FAST** | - | norm_f32_HOST_SIDE_FAST |
| `blk.N.ple_norm_key.weight` | 1 | F32 [8192] | vector_1d | vector | - | **FAST** | - | norm_f32_HOST_SIDE_FAST |
| `blk.N.ple_norm_query.weight` | 1 | F32 [8192] | vector_1d | vector | - | **FAST** | - | norm_f32_HOST_SIDE_FAST |
| `blk.N.ple_value.weight` | 1 | BF16 [2048x2048] | gemv_large | gemv | MUL_MAT | **FAST** | agg_UD_old.csv 0.141 ms/tok · 1.008 c/tok; VAL 0.131 ms/tok · 1.008 c/tok | ple_value_bf16_FAST |
| `output.weight` | 1 | Q5_K [2048x248320] | gemv_vocab | gemv | MUL_MAT | **FAST** | agg_UD_old.csv 1.702 ms/tok · 150.1 GB/s · 1.008 c/tok; UD2 1.633 ms/tok · 160.8 GB/s · 1.008 c/tok | output_vocab_gemv_FAST |
| `output_hc_down.weight` | 1 | Q8_0 [8192x256] | gemv_small_n | gemv | MUL_MAT | **FAST** | agg_UD_old.csv 0.073 ms/tok · 1.008 c/tok; VAL 0.066 ms/tok · 1.008 c/tok | output_hc_q8_FAST |
| `output_hc_norm.weight` | 1 | F32 [8192] | vector_1d | vector | - | **FAST** | - | norm_f32_HOST_SIDE_FAST |
| `output_hc_up.weight` | 1 | Q8_0 [256x8192] | gemv_small_k | gemv | MUL_MAT | **FAST** | agg_UD_old.csv 0.065 ms/tok · 1.008 c/tok; VAL 0.056 ms/tok · 1.008 c/tok | output_hc_q8_FAST |
| `per_layer_token_embd.weight` | 1 | IQ4_NL [128x160003584] | gather | gather | - | **FAST** | - | gather_iq4_HOST_SIDE_FAST |
| `token_embd.weight` | 1 | IQ4_NL [2048x248320] | gather | gather | - | **FAST** | - | gather_iq4_HOST_SIDE_FAST |
| `blk.N.ffn_down_exps.weight` | 24 | IQ2_XS [512x2048x256] | moe_expert | mul_mat_id | MUL_MAT_ID | **FAST-VERIFIED** | agg_UD_old.csv 4.422 ms/tok · 40.31 c/tok; UD2 2.899 ms/tok · 40.31 c/tok | experts_iq_mul_mat_id_FAST_VERIFIED |
| `blk.N.ffn_gate_exps.weight` | 24 | IQ2_XXS [2048x512x256] | moe_expert | mul_mat_id | MUL_MAT_ID | **FAST-VERIFIED** | agg_UD_old.csv 6.669 ms/tok · 40.31 c/tok; UD2 2.993 ms/tok · 40.31 c/tok | experts_iq_mul_mat_id_FAST_VERIFIED |
| `blk.N.ffn_up_exps.weight` | 24 | IQ2_XXS [2048x512x256] | moe_expert | mul_mat_id | MUL_MAT_ID | **FAST-VERIFIED** | agg_UD_old.csv 4.361 ms/tok · 40.31 c/tok; UD2 2.472 ms/tok · 40.31 c/tok | experts_iq_mul_mat_id_FAST_VERIFIED |
| `blk.N.ffn_down_exps.weight` | 8 | IQ2_S [512x2048x256] | moe_expert | mul_mat_id | MUL_MAT_ID | **FAST-VERIFIED** | agg_UD_old.csv 4.422 ms/tok · 40.31 c/tok; UD2 2.899 ms/tok · 40.31 c/tok | experts_iq_mul_mat_id_FAST_VERIFIED |
| `blk.N.ffn_down_exps.weight` | 8 | IQ3_XXS [512x2048x256] | moe_expert | mul_mat_id | MUL_MAT_ID | **FAST-VERIFIED** | agg_UD_old.csv 4.422 ms/tok · 40.31 c/tok; VAL 5.967 ms/tok · 22.71 GB/s · 40.31 c/tok | experts_iq_mul_mat_id_FAST_VERIFIED |
| `blk.N.ffn_gate_exps.weight` | 8 | IQ2_XS [2048x512x256] | moe_expert | mul_mat_id | MUL_MAT_ID | **FAST-VERIFIED** | agg_UD_old.csv 6.669 ms/tok · 40.31 c/tok; UD2 2.993 ms/tok · 40.31 c/tok | experts_iq_mul_mat_id_FAST_VERIFIED |
| `blk.N.ffn_gate_exps.weight` | 8 | IQ2_S [2048x512x256] | moe_expert | mul_mat_id | MUL_MAT_ID | **FAST-VERIFIED** | agg_UD_old.csv 6.669 ms/tok · 40.31 c/tok; UD2 2.993 ms/tok · 40.31 c/tok | experts_iq_mul_mat_id_FAST_VERIFIED |
| `blk.N.ffn_up_exps.weight` | 8 | IQ2_XS [2048x512x256] | moe_expert | mul_mat_id | MUL_MAT_ID | **FAST-VERIFIED** | agg_UD_old.csv 4.361 ms/tok · 40.31 c/tok; UD2 2.472 ms/tok · 40.31 c/tok | experts_iq_mul_mat_id_FAST_VERIFIED |
| `blk.N.ffn_up_exps.weight` | 8 | IQ2_S [2048x512x256] | moe_expert | mul_mat_id | MUL_MAT_ID | **FAST-VERIFIED** | agg_UD_old.csv 4.361 ms/tok · 40.31 c/tok; UD2 2.472 ms/tok · 40.31 c/tok | experts_iq_mul_mat_id_FAST_VERIFIED |

## Evidence & annotations
### `blk.N.ffn_gate_inp.weight` [F32] — LATENCY-BOUND (rule `router_f32_LATENCY_BOUND`)
- evidence: router f32 small GEMVs (~5 GB/s effective, 40.3+40.3 calls/tok, 15.9-22.0 ms/tok combined): the largest steady NON-pathology cost in BOTH models — latency/call-count bound (100-350 us per call), fusion target. Flagged SLOW-LATENCY, NOT GAP (memo §5 reading).
- source: QUANT-CO-DESIGN.md §5 row router + §5 reading; FINDINGS.md secondary findings #2
- note: 2026-12-12: the MAIN router now dispatches as ROUTER_FUSED (engine fused-router op) — per-block hc_mixed rows ~77 us/call x 40.3 = ~3.1 ms/tok combined, no standalone ffn_gate_inp F32 GEMV in the production graph; the shexp router STILL dispatches standalone (37 us/call x 40.3 = 1.43 ms/tok). The LATENCY-BOUND class reading is mitigated by fusion for the main router.
### `blk.N.ffn_gate_inp_shexp.weight` [F32] — LATENCY-BOUND (rule `router_f32_LATENCY_BOUND`)
- evidence: router f32 small GEMVs (~5 GB/s effective, 40.3+40.3 calls/tok, 15.9-22.0 ms/tok combined): the largest steady NON-pathology cost in BOTH models — latency/call-count bound (100-350 us per call), fusion target. Flagged SLOW-LATENCY, NOT GAP (memo §5 reading).
- source: QUANT-CO-DESIGN.md §5 row router + §5 reading; FINDINGS.md secondary findings #2
- note: 2026-12-12: the MAIN router now dispatches as ROUTER_FUSED (engine fused-router op) — per-block hc_mixed rows ~77 us/call x 40.3 = ~3.1 ms/tok combined, no standalone ffn_gate_inp F32 GEMV in the production graph; the shexp router STILL dispatches standalone (37 us/call x 40.3 = 1.43 ms/tok). The LATENCY-BOUND class reading is mitigated by fusion for the main router.
### `blk.N.hc_attn_up.weight` [Q4_K] — LATENCY-BOUND (rule `hc_up_q4_k_dmmv_LATENCY_BOUND`)
- evidence: hc_up q4_K via quantize_row_q8_1 DMMV subpath (UD): 9.1-10.5 ms/tok, ~10 GB/s, 80.6 calls/tok vs q8_0-plain 5.4-6.2 ms/tok / 31.8 GB/s at similar shapes — the DMMV subpath is NOT paying off (inversion flagged 'investigate'); latency/call-count bound class.
- source: QUANT-CO-DESIGN.md §5 row hc_up; FINDINGS.md secondary #4; VAL-DECODE-PATHOLOGY.md Round 3 diff
- note: 2026-12-12 re-stamp (optime-discovery, P1 DEGRADED/MARGINAL window): hc q4_K now 1.815/1.819 ms/tok (26.2/26.1 GB/s exact bytes, 45 us/call x 80.6) vs the 2026-12-08 anomaly-era 9.1-10.5 ms/tok — the DMMV inversion vs q8_0-plain narrowed to ~1.1-1.4x; LATENCY-BOUND class holds (per-call latency/call-count bound).
### `blk.N.hc_ffn_up.weight` [Q4_K] — LATENCY-BOUND (rule `hc_up_q4_k_dmmv_LATENCY_BOUND`)
- evidence: hc_up q4_K via quantize_row_q8_1 DMMV subpath (UD): 9.1-10.5 ms/tok, ~10 GB/s, 80.6 calls/tok vs q8_0-plain 5.4-6.2 ms/tok / 31.8 GB/s at similar shapes — the DMMV subpath is NOT paying off (inversion flagged 'investigate'); latency/call-count bound class.
- source: QUANT-CO-DESIGN.md §5 row hc_up; FINDINGS.md secondary #4; VAL-DECODE-PATHOLOGY.md Round 3 diff
- note: 2026-12-12 re-stamp (optime-discovery, P1 DEGRADED/MARGINAL window): hc q4_K now 1.815/1.819 ms/tok (26.2/26.1 GB/s exact bytes, 45 us/call x 80.6) vs the 2026-12-08 anomaly-era 9.1-10.5 ms/tok — the DMMV inversion vs q8_0-plain narrowed to ~1.1-1.4x; LATENCY-BOUND class holds (per-call latency/call-count bound).
### `blk.N.indexer.k_proj.weight` [BF16] — LATENCY-BOUND (rule `indexer_bf16_smalln_LATENCY_BOUND`)
- evidence: UD indexer bf16 projections: q_proj [2048x512] 43.4 GB/s (48 us/call) vs k_proj [2048x128] 11.0 GB/s (48 us) — FLAT per-call latency across N=128->512 = pure latency/call-count bound, NOT a format gap (bf16 is healthy at large shape: ple_key [2048x8192] = 173.8 GB/s).
- source: results/optime-discovery/ raw/agg_UD_pass1_s0.csv (P1 window)
### `blk.N.indexer.q_proj.weight` [BF16] — LATENCY-BOUND (rule `indexer_bf16_smalln_LATENCY_BOUND`)
- evidence: UD indexer bf16 projections: q_proj [2048x512] 43.4 GB/s (48 us/call) vs k_proj [2048x128] 11.0 GB/s (48 us) — FLAT per-call latency across N=128->512 = pure latency/call-count bound, NOT a format gap (bf16 is healthy at large shape: ple_key [2048x8192] = 173.8 GB/s).
- source: results/optime-discovery/ raw/agg_UD_pass1_s0.csv (P1 window)
### `blk.N.ssm_beta_alpha.weight` [Q8_0] — LATENCY-BOUND (rule `ssm_beta_alpha_q8_LATENCY_BOUND`)
- evidence: UD ssm_beta_alpha q8_0 [2048x64] small-N: 5.9 GB/s exact bytes (24 us/call x 30.23 = 0.719 ms/tok) — call-count/latency bound; the 2026-12-08 bf16 spike-tail class is q8_0 in UD now, and the q8_0 form is latency-bound rather than spike-tailed.
- source: results/optime-discovery/ raw/agg_UD_pass1_s0.csv (P1 window); FINDINGS.md secondary #1 (bf16 era)
### `blk.N.attn_k.weight` [Q6_K] — FAST (rule `attn_qkv_q6_k_FAST`)
- evidence: UD q6_K attn projections, exact-byte rates (pass-1, 2026-12-12): attn_q [2048x8192] 144.8 GB/s (96 us/call x 10.08), attn_output [4096x2048] 115.2 GB/s (59 us), attn_k [2048x512] 32.5 GB/s (26 us), attn_v [2048x512] 29.6 GB/s (27 us) — the small-N k/v sit at the drain floor (healthy, floor-bound); no dispatch gap.
- source: results/optime-discovery/ raw/agg_UD_pass1_s0.csv (P1 window); scripts/data/ggml_type_sizes.json exact bytes
### `blk.N.attn_k.weight` [Q4_K] — FAST (rule `mtp_attn_q4_k_FAST`)
- evidence: MTP-head (blk.40) q4_K attn projections, draft-mtp server run (2026-12-12, n=156 steps): attn_q [2048x8192] 115 us/call (82.1 GB/s exact), attn_output [4096x2048] 88 us (53.6), attn_k [2048x512] 44 us (13.4, floor-bound), attn_v 53 us (11.1, floor-bound) — healthy, no dispatch gap.
- source: results/optime-discovery/ raw/agg_MTP.csv (MTP window)
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
### `blk.N.attn_k_norm.weight` [F32] — FAST (rule `norm_f32_HOST_SIDE_FAST`)
- evidence: F32 norm/bias weights (0.1-32 KB) are applied via CPU-assigned small MULs OUTSIDE the SYCL graph: the weight tensors never appear as a src of any SYCL node in the plain decode graph (pass-3 log, 0 hits; build_norm = weightless ggml_rms_norm + weight mul, scheduler keeps the small f32 weights host-side). The SYCL-visible part is the weightless RMS_NORM (floor-bound, ~44-73 us first-call / steady floor). Exception measured: ssm_a runs as a SYCL MUL (28 us/call, floor-bound) in the MTP server graph. No device dispatch gap for the weight itself.
- source: results/optime-discovery/ (pass-3 + MTP logs, s2-s9 src census); llama-graph.h build_norm (rms_norm + weight mul)
### `blk.N.attn_output.weight` [Q6_K] — FAST (rule `attn_qkv_q6_k_FAST`)
- evidence: UD q6_K attn projections, exact-byte rates (pass-1, 2026-12-12): attn_q [2048x8192] 144.8 GB/s (96 us/call x 10.08), attn_output [4096x2048] 115.2 GB/s (59 us), attn_k [2048x512] 32.5 GB/s (26 us), attn_v [2048x512] 29.6 GB/s (27 us) — the small-N k/v sit at the drain floor (healthy, floor-bound); no dispatch gap.
- source: results/optime-discovery/ raw/agg_UD_pass1_s0.csv (P1 window); scripts/data/ggml_type_sizes.json exact bytes
### `blk.N.attn_output.weight` [Q4_K] — FAST (rule `mtp_attn_q4_k_FAST`)
- evidence: MTP-head (blk.40) q4_K attn projections, draft-mtp server run (2026-12-12, n=156 steps): attn_q [2048x8192] 115 us/call (82.1 GB/s exact), attn_output [4096x2048] 88 us (53.6), attn_k [2048x512] 44 us (13.4, floor-bound), attn_v 53 us (11.1, floor-bound) — healthy, no dispatch gap.
- source: results/optime-discovery/ raw/agg_MTP.csv (MTP window)
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
### `blk.N.attn_q.weight` [Q6_K] — FAST (rule `attn_qkv_q6_k_FAST`)
- evidence: UD q6_K attn projections, exact-byte rates (pass-1, 2026-12-12): attn_q [2048x8192] 144.8 GB/s (96 us/call x 10.08), attn_output [4096x2048] 115.2 GB/s (59 us), attn_k [2048x512] 32.5 GB/s (26 us), attn_v [2048x512] 29.6 GB/s (27 us) — the small-N k/v sit at the drain floor (healthy, floor-bound); no dispatch gap.
- source: results/optime-discovery/ raw/agg_UD_pass1_s0.csv (P1 window); scripts/data/ggml_type_sizes.json exact bytes
### `blk.N.attn_q.weight` [Q4_K] — FAST (rule `mtp_attn_q4_k_FAST`)
- evidence: MTP-head (blk.40) q4_K attn projections, draft-mtp server run (2026-12-12, n=156 steps): attn_q [2048x8192] 115 us/call (82.1 GB/s exact), attn_output [4096x2048] 88 us (53.6), attn_k [2048x512] 44 us (13.4, floor-bound), attn_v 53 us (11.1, floor-bound) — healthy, no dispatch gap.
- source: results/optime-discovery/ raw/agg_MTP.csv (MTP window)
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
### `blk.N.attn_q_norm.weight` [F32] — FAST (rule `norm_f32_HOST_SIDE_FAST`)
- evidence: F32 norm/bias weights (0.1-32 KB) are applied via CPU-assigned small MULs OUTSIDE the SYCL graph: the weight tensors never appear as a src of any SYCL node in the plain decode graph (pass-3 log, 0 hits; build_norm = weightless ggml_rms_norm + weight mul, scheduler keeps the small f32 weights host-side). The SYCL-visible part is the weightless RMS_NORM (floor-bound, ~44-73 us first-call / steady floor). Exception measured: ssm_a runs as a SYCL MUL (28 us/call, floor-bound) in the MTP server graph. No device dispatch gap for the weight itself.
- source: results/optime-discovery/ (pass-3 + MTP logs, s2-s9 src census); llama-graph.h build_norm (rms_norm + weight mul)
### `blk.N.attn_qkv_gate.weight` [Q4_K] — FAST (rule `qkv_gate_q4_k_FAST`)
- evidence: q4_K qkv_gate [2048,12288] x30.2 calls/tok: 83.1 GB/s (UD) / 70.5 (VAL); identical-role control passes within 1.1x across models (4.5 vs 5.0 ms/tok) — measurement variance only.
- source: QUANT-CO-DESIGN.md §5 row qkv_gate; optime/agg_{UD,VAL}.csv
### `blk.N.attn_v.weight` [Q6_K] — FAST (rule `attn_qkv_q6_k_FAST`)
- evidence: UD q6_K attn projections, exact-byte rates (pass-1, 2026-12-12): attn_q [2048x8192] 144.8 GB/s (96 us/call x 10.08), attn_output [4096x2048] 115.2 GB/s (59 us), attn_k [2048x512] 32.5 GB/s (26 us), attn_v [2048x512] 29.6 GB/s (27 us) — the small-N k/v sit at the drain floor (healthy, floor-bound); no dispatch gap.
- source: results/optime-discovery/ raw/agg_UD_pass1_s0.csv (P1 window); scripts/data/ggml_type_sizes.json exact bytes
### `blk.N.attn_v.weight` [Q4_K] — FAST (rule `mtp_attn_q4_k_FAST`)
- evidence: MTP-head (blk.40) q4_K attn projections, draft-mtp server run (2026-12-12, n=156 steps): attn_q [2048x8192] 115 us/call (82.1 GB/s exact), attn_output [4096x2048] 88 us (53.6), attn_k [2048x512] 44 us (13.4, floor-bound), attn_v 53 us (11.1, floor-bound) — healthy, no dispatch gap.
- source: results/optime-discovery/ raw/agg_MTP.csv (MTP window)
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
### `blk.N.ffn_down_exps.weight` [Q4_K] — FAST (rule `mtp_experts_q4_k_FAST`)
- evidence: MTP-head q4_K routed experts (top-8 of 256, MUL_MAT_ID), draft-mtp run: gate [2048x512x256] 110 us/call (43.0 GB/s top-8 bytes), up 86 us (52.3), down [512x2048x256] 78 us (57.7) — healthy.
- source: results/optime-discovery/ raw/agg_MTP.csv (MTP window)
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
- note: 2026-12-12 re-stamp (host recovered vs the 2026-12-08 anomaly): expert group gate 2.91 / up 2.52 / down 2.92 ms/tok (old 6.67/4.36/4.42); type sets iq2_s/iq2_xs/iq2_xxs (gate/up) + iq2_s/iq2_xs/iq3_xxs (down); byte-proportional, FAST-VERIFIED class unchanged.
### `blk.N.ffn_down_shexp.weight` [Q8_0] — FAST (rule `shexp_q8_FAST`)
- evidence: UD shared-expert q8_0 GEMVs, exact-byte rates: ffn_down_shexp [512x2048] 36.7 GB/s (30 us/call), ffn_gate_shexp [2048x512] 29.3 GB/s (38 us) x 40.31 calls/tok each — per-call at the drain floor, healthy; no dispatch gap. (ffn_up_shexp Q8_0: not independently dispatched in the production graph — fused path; see record.)
- source: results/optime-discovery/ raw/agg_UD_pass1_s0.csv (P1 window)
### `blk.N.ffn_down_shexp.weight` [Q4_K] — FAST (rule `mtp_shexp_q4_k_FAST`)
- evidence: MTP-head q4_K shared experts: gate [2048x512] 65 us/call (9.1 GB/s, small-N floor-bound), down [512x2048] 63 us (75.0 GB/s) — healthy. (up_shexp Q4_K: not independently dispatched — see ffn_up_shexp rule.)
- source: results/optime-discovery/ raw/agg_MTP.csv (MTP window)
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
### `blk.N.ffn_gate_exps.weight` [Q4_K] — FAST (rule `mtp_experts_q4_k_FAST`)
- evidence: MTP-head q4_K routed experts (top-8 of 256, MUL_MAT_ID), draft-mtp run: gate [2048x512x256] 110 us/call (43.0 GB/s top-8 bytes), up 86 us (52.3), down [512x2048x256] 78 us (57.7) — healthy.
- source: results/optime-discovery/ raw/agg_MTP.csv (MTP window)
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
- note: 2026-12-12 re-stamp (host recovered vs the 2026-12-08 anomaly): expert group gate 2.91 / up 2.52 / down 2.92 ms/tok (old 6.67/4.36/4.42); type sets iq2_s/iq2_xs/iq2_xxs (gate/up) + iq2_s/iq2_xs/iq3_xxs (down); byte-proportional, FAST-VERIFIED class unchanged.
### `blk.N.ffn_gate_shexp.weight` [Q8_0] — FAST (rule `shexp_q8_FAST`)
- evidence: UD shared-expert q8_0 GEMVs, exact-byte rates: ffn_down_shexp [512x2048] 36.7 GB/s (30 us/call), ffn_gate_shexp [2048x512] 29.3 GB/s (38 us) x 40.31 calls/tok each — per-call at the drain floor, healthy; no dispatch gap. (ffn_up_shexp Q8_0: not independently dispatched in the production graph — fused path; see record.)
- source: results/optime-discovery/ raw/agg_UD_pass1_s0.csv (P1 window)
### `blk.N.ffn_gate_shexp.weight` [Q4_K] — FAST (rule `mtp_shexp_q4_k_FAST`)
- evidence: MTP-head q4_K shared experts: gate [2048x512] 65 us/call (9.1 GB/s, small-N floor-bound), down [512x2048] 63 us (75.0 GB/s) — healthy. (up_shexp Q4_K: not independently dispatched — see ffn_up_shexp rule.)
- source: results/optime-discovery/ raw/agg_MTP.csv (MTP window)
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
### `blk.N.ffn_up_exps.weight` [Q4_K] — FAST (rule `mtp_experts_q4_k_FAST`)
- evidence: MTP-head q4_K routed experts (top-8 of 256, MUL_MAT_ID), draft-mtp run: gate [2048x512x256] 110 us/call (43.0 GB/s top-8 bytes), up 86 us (52.3), down [512x2048x256] 78 us (57.7) — healthy.
- source: results/optime-discovery/ raw/agg_MTP.csv (MTP window)
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
- note: 2026-12-12 re-stamp (host recovered vs the 2026-12-08 anomaly): expert group gate 2.91 / up 2.52 / down 2.92 ms/tok (old 6.67/4.36/4.42); type sets iq2_s/iq2_xs/iq2_xxs (gate/up) + iq2_s/iq2_xs/iq3_xxs (down); byte-proportional, FAST-VERIFIED class unchanged.
### `blk.N.ffn_up_shexp.weight` [Q8_0] — FAST (rule `ffn_up_shexp_NOT_INDEPENDENTLY_DISPATCHED`)
- evidence: ffn_up_shexp is NEVER referenced as a src of any SYCL node in either graph (plain pass-3: 0 hits; draft-mtp: 0 hits) — the shared-expert up path is fused into the shexp FFN chain (build_ffn LLM_FFN_PAR; gate_shexp + down_shexp dispatch standalone and measure healthy 29.3/36.7 GB/s Q8_0, 9.1/75.0 Q4_K). No standalone GEMV dispatch, no gap.
- source: results/optime-discovery/ (src census, both logs); qwen4exp.cpp build_ffn shared-expert path
### `blk.N.ffn_up_shexp.weight` [Q4_K] — FAST (rule `ffn_up_shexp_NOT_INDEPENDENTLY_DISPATCHED`)
- evidence: ffn_up_shexp is NEVER referenced as a src of any SYCL node in either graph (plain pass-3: 0 hits; draft-mtp: 0 hits) — the shared-expert up path is fused into the shexp FFN chain (build_ffn LLM_FFN_PAR; gate_shexp + down_shexp dispatch standalone and measure healthy 29.3/36.7 GB/s Q8_0, 9.1/75.0 Q4_K). No standalone GEMV dispatch, no gap.
- source: results/optime-discovery/ (src census, both logs); qwen4exp.cpp build_ffn shared-expert path
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
### `blk.N.hc_attn_down_inject.weight` [Q8_0] — FAST (rule `hc_inject_q8_FAST`)
- evidence: UD hc down-inject q8_0 [8192x260] x 40.31 calls/tok: 59.5 / 60.4 GB/s exact bytes (38 us/call, 1.53/1.51 ms/tok) — healthy.
- source: results/optime-discovery/ raw/agg_UD_pass1_s0.csv (P1 window)
### `blk.N.hc_attn_down_inject.weight` [Q4_K] — FAST (rule `mtp_hc_inject_q4_k_FAST`)
- evidence: MTP-head q4_K hc down-inject [8192x260]: attn 61 us/call (154.8 GB/s exact), ffn 61 us (154.8) — healthy.
- source: results/optime-discovery/ raw/agg_MTP.csv (MTP window)
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
### `blk.N.hc_attn_norm.weight` [F32] — FAST (rule `norm_f32_HOST_SIDE_FAST`)
- evidence: F32 norm/bias weights (0.1-32 KB) are applied via CPU-assigned small MULs OUTSIDE the SYCL graph: the weight tensors never appear as a src of any SYCL node in the plain decode graph (pass-3 log, 0 hits; build_norm = weightless ggml_rms_norm + weight mul, scheduler keeps the small f32 weights host-side). The SYCL-visible part is the weightless RMS_NORM (floor-bound, ~44-73 us first-call / steady floor). Exception measured: ssm_a runs as a SYCL MUL (28 us/call, floor-bound) in the MTP server graph. No device dispatch gap for the weight itself.
- source: results/optime-discovery/ (pass-3 + MTP logs, s2-s9 src census); llama-graph.h build_norm (rms_norm + weight mul)
### `blk.N.hc_ffn_down_inject.weight` [Q8_0] — FAST (rule `hc_inject_q8_FAST`)
- evidence: UD hc down-inject q8_0 [8192x260] x 40.31 calls/tok: 59.5 / 60.4 GB/s exact bytes (38 us/call, 1.53/1.51 ms/tok) — healthy.
- source: results/optime-discovery/ raw/agg_UD_pass1_s0.csv (P1 window)
### `blk.N.hc_ffn_down_inject.weight` [Q4_K] — FAST (rule `mtp_hc_inject_q4_k_FAST`)
- evidence: MTP-head q4_K hc down-inject [8192x260]: attn 61 us/call (154.8 GB/s exact), ffn 61 us (154.8) — healthy.
- source: results/optime-discovery/ raw/agg_MTP.csv (MTP window)
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
### `blk.N.hc_ffn_norm.weight` [F32] — FAST (rule `norm_f32_HOST_SIDE_FAST`)
- evidence: F32 norm/bias weights (0.1-32 KB) are applied via CPU-assigned small MULs OUTSIDE the SYCL graph: the weight tensors never appear as a src of any SYCL node in the plain decode graph (pass-3 log, 0 hits; build_norm = weightless ggml_rms_norm + weight mul, scheduler keeps the small f32 weights host-side). The SYCL-visible part is the weightless RMS_NORM (floor-bound, ~44-73 us first-call / steady floor). Exception measured: ssm_a runs as a SYCL MUL (28 us/call, floor-bound) in the MTP server graph. No device dispatch gap for the weight itself.
- source: results/optime-discovery/ (pass-3 + MTP logs, s2-s9 src census); llama-graph.h build_norm (rms_norm + weight mul)
### `blk.N.indexer.k_norm.weight` [F32] — FAST (rule `norm_f32_HOST_SIDE_FAST`)
- evidence: F32 norm/bias weights (0.1-32 KB) are applied via CPU-assigned small MULs OUTSIDE the SYCL graph: the weight tensors never appear as a src of any SYCL node in the plain decode graph (pass-3 log, 0 hits; build_norm = weightless ggml_rms_norm + weight mul, scheduler keeps the small f32 weights host-side). The SYCL-visible part is the weightless RMS_NORM (floor-bound, ~44-73 us first-call / steady floor). Exception measured: ssm_a runs as a SYCL MUL (28 us/call, floor-bound) in the MTP server graph. No device dispatch gap for the weight itself.
- source: results/optime-discovery/ (pass-3 + MTP logs, s2-s9 src census); llama-graph.h build_norm (rms_norm + weight mul)
### `blk.N.indexer.q_norm.weight` [F32] — FAST (rule `norm_f32_HOST_SIDE_FAST`)
- evidence: F32 norm/bias weights (0.1-32 KB) are applied via CPU-assigned small MULs OUTSIDE the SYCL graph: the weight tensors never appear as a src of any SYCL node in the plain decode graph (pass-3 log, 0 hits; build_norm = weightless ggml_rms_norm + weight mul, scheduler keeps the small f32 weights host-side). The SYCL-visible part is the weightless RMS_NORM (floor-bound, ~44-73 us first-call / steady floor). Exception measured: ssm_a runs as a SYCL MUL (28 us/call, floor-bound) in the MTP server graph. No device dispatch gap for the weight itself.
- source: results/optime-discovery/ (pass-3 + MTP logs, s2-s9 src census); llama-graph.h build_norm (rms_norm + weight mul)
### `blk.N.nextn.eh_proj.weight` [Q4_K] — FAST (rule `nextn_q4_k_FAST`)
- evidence: MTP-head nextn projections, draft-mtp run: eh_proj [4096x2048] 104 us/call (362.7 GB/s exact — large-K GEMV at efficiency), hc_head_up [256x8192] 54 us (175.0), hc_head_down [8192x256] 76 us (124.2) — healthy; n=156/103 steps.
- source: results/optime-discovery/ raw/agg_MTP.csv (MTP window)
- note: MTP head block — idle in the production census (stock MTP measured net-negative 12.7 vs 28.8 t/s; fused draft-verify is a Phase 2 engine kernel item, 4.3-4.7x/token amortization measured in kernel-lab).
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
### `blk.N.nextn.enorm.weight` [F32] — FAST (rule `norm_f32_HOST_SIDE_FAST`)
- evidence: F32 norm/bias weights (0.1-32 KB) are applied via CPU-assigned small MULs OUTSIDE the SYCL graph: the weight tensors never appear as a src of any SYCL node in the plain decode graph (pass-3 log, 0 hits; build_norm = weightless ggml_rms_norm + weight mul, scheduler keeps the small f32 weights host-side). The SYCL-visible part is the weightless RMS_NORM (floor-bound, ~44-73 us first-call / steady floor). Exception measured: ssm_a runs as a SYCL MUL (28 us/call, floor-bound) in the MTP server graph. No device dispatch gap for the weight itself.
- source: results/optime-discovery/ (pass-3 + MTP logs, s2-s9 src census); llama-graph.h build_norm (rms_norm + weight mul)
- note: MTP head block — idle in the production census (stock MTP measured net-negative 12.7 vs 28.8 t/s; fused draft-verify is a Phase 2 engine kernel item, 4.3-4.7x/token amortization measured in kernel-lab).
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
### `blk.N.nextn.hc_head_down.weight` [Q4_K] — FAST (rule `nextn_q4_k_FAST`)
- evidence: MTP-head nextn projections, draft-mtp run: eh_proj [4096x2048] 104 us/call (362.7 GB/s exact — large-K GEMV at efficiency), hc_head_up [256x8192] 54 us (175.0), hc_head_down [8192x256] 76 us (124.2) — healthy; n=156/103 steps.
- source: results/optime-discovery/ raw/agg_MTP.csv (MTP window)
- note: MTP head block — idle in the production census (stock MTP measured net-negative 12.7 vs 28.8 t/s; fused draft-verify is a Phase 2 engine kernel item, 4.3-4.7x/token amortization measured in kernel-lab).
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
### `blk.N.nextn.hc_head_norm.weight` [F32] — FAST (rule `norm_f32_HOST_SIDE_FAST`)
- evidence: F32 norm/bias weights (0.1-32 KB) are applied via CPU-assigned small MULs OUTSIDE the SYCL graph: the weight tensors never appear as a src of any SYCL node in the plain decode graph (pass-3 log, 0 hits; build_norm = weightless ggml_rms_norm + weight mul, scheduler keeps the small f32 weights host-side). The SYCL-visible part is the weightless RMS_NORM (floor-bound, ~44-73 us first-call / steady floor). Exception measured: ssm_a runs as a SYCL MUL (28 us/call, floor-bound) in the MTP server graph. No device dispatch gap for the weight itself.
- source: results/optime-discovery/ (pass-3 + MTP logs, s2-s9 src census); llama-graph.h build_norm (rms_norm + weight mul)
- note: MTP head block — idle in the production census (stock MTP measured net-negative 12.7 vs 28.8 t/s; fused draft-verify is a Phase 2 engine kernel item, 4.3-4.7x/token amortization measured in kernel-lab).
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
### `blk.N.nextn.hc_head_up.weight` [Q4_K] — FAST (rule `nextn_q4_k_FAST`)
- evidence: MTP-head nextn projections, draft-mtp run: eh_proj [4096x2048] 104 us/call (362.7 GB/s exact — large-K GEMV at efficiency), hc_head_up [256x8192] 54 us (175.0), hc_head_down [8192x256] 76 us (124.2) — healthy; n=156/103 steps.
- source: results/optime-discovery/ raw/agg_MTP.csv (MTP window)
- note: MTP head block — idle in the production census (stock MTP measured net-negative 12.7 vs 28.8 t/s; fused draft-verify is a Phase 2 engine kernel item, 4.3-4.7x/token amortization measured in kernel-lab).
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
### `blk.N.nextn.hnorm.weight` [F32] — FAST (rule `norm_f32_HOST_SIDE_FAST`)
- evidence: F32 norm/bias weights (0.1-32 KB) are applied via CPU-assigned small MULs OUTSIDE the SYCL graph: the weight tensors never appear as a src of any SYCL node in the plain decode graph (pass-3 log, 0 hits; build_norm = weightless ggml_rms_norm + weight mul, scheduler keeps the small f32 weights host-side). The SYCL-visible part is the weightless RMS_NORM (floor-bound, ~44-73 us first-call / steady floor). Exception measured: ssm_a runs as a SYCL MUL (28 us/call, floor-bound) in the MTP server graph. No device dispatch gap for the weight itself.
- source: results/optime-discovery/ (pass-3 + MTP logs, s2-s9 src census); llama-graph.h build_norm (rms_norm + weight mul)
- note: MTP head block — idle in the production census (stock MTP measured net-negative 12.7 vs 28.8 t/s; fused draft-verify is a Phase 2 engine kernel item, 4.3-4.7x/token amortization measured in kernel-lab).
- note: blk.40 = 41st block = idle MTP head block in UD (block_count=41, nextn_predict_layers=1); absent from steady-state production timing.
### `blk.N.ple_conv1d.weight` [F16] — FAST (rule `ple_conv1d_f16_FAST`)
- evidence: f16 twin of the identical [4,1,8192] GEMV shape: 483 us median (UD optime row; steady-state 0.24-0.48 ms/tok). The GAP is the bf16 dispatch, not the shape.
- source: optime/agg_UD.csv row blk.*.ple_conv1d.weight (f16); FINDINGS.md
### `blk.N.ple_key.weight` [BF16] — FAST (rule `ple_key_bf16_FAST`)
- evidence: UD ple_key bf16 [2048x8192] x 1.01 calls/tok: 173.8 GB/s exact bytes (195 us/call) — bf16 healthy at large shape, consistent with the ple_value [2048,2048] bf16 control (the GAP class is the tiny-K [4,1,8192] shape, not bf16).
- source: results/optime-discovery/ raw/agg_UD_pass1_s0.csv (P1 window); FINDINGS.md ple evidence
### `blk.N.ple_norm_conv.weight` [F32] — FAST (rule `norm_f32_HOST_SIDE_FAST`)
- evidence: F32 norm/bias weights (0.1-32 KB) are applied via CPU-assigned small MULs OUTSIDE the SYCL graph: the weight tensors never appear as a src of any SYCL node in the plain decode graph (pass-3 log, 0 hits; build_norm = weightless ggml_rms_norm + weight mul, scheduler keeps the small f32 weights host-side). The SYCL-visible part is the weightless RMS_NORM (floor-bound, ~44-73 us first-call / steady floor). Exception measured: ssm_a runs as a SYCL MUL (28 us/call, floor-bound) in the MTP server graph. No device dispatch gap for the weight itself.
- source: results/optime-discovery/ (pass-3 + MTP logs, s2-s9 src census); llama-graph.h build_norm (rms_norm + weight mul)
### `blk.N.ple_norm_key.weight` [F32] — FAST (rule `norm_f32_HOST_SIDE_FAST`)
- evidence: F32 norm/bias weights (0.1-32 KB) are applied via CPU-assigned small MULs OUTSIDE the SYCL graph: the weight tensors never appear as a src of any SYCL node in the plain decode graph (pass-3 log, 0 hits; build_norm = weightless ggml_rms_norm + weight mul, scheduler keeps the small f32 weights host-side). The SYCL-visible part is the weightless RMS_NORM (floor-bound, ~44-73 us first-call / steady floor). Exception measured: ssm_a runs as a SYCL MUL (28 us/call, floor-bound) in the MTP server graph. No device dispatch gap for the weight itself.
- source: results/optime-discovery/ (pass-3 + MTP logs, s2-s9 src census); llama-graph.h build_norm (rms_norm + weight mul)
### `blk.N.ple_norm_query.weight` [F32] — FAST (rule `norm_f32_HOST_SIDE_FAST`)
- evidence: F32 norm/bias weights (0.1-32 KB) are applied via CPU-assigned small MULs OUTSIDE the SYCL graph: the weight tensors never appear as a src of any SYCL node in the plain decode graph (pass-3 log, 0 hits; build_norm = weightless ggml_rms_norm + weight mul, scheduler keeps the small f32 weights host-side). The SYCL-visible part is the weightless RMS_NORM (floor-bound, ~44-73 us first-call / steady floor). Exception measured: ssm_a runs as a SYCL MUL (28 us/call, floor-bound) in the MTP server graph. No device dispatch gap for the weight itself.
- source: results/optime-discovery/ (pass-3 + MTP logs, s2-s9 src census); llama-graph.h build_norm (rms_norm + weight mul)
### `blk.N.ple_value.weight` [BF16] — FAST (rule `ple_value_bf16_FAST`)
- evidence: bf16 fine at [2048,2048]: 141 us UD / 117 us VAL median (0.14 / 0.117 ms/tok). Control proving the bf16 GAP is shape-class-specific, not format-wide.
- source: QUANT-CO-DESIGN.md §5 row ple_value; FINDINGS.md ple evidence
### `blk.N.ssm_a` [F32] — FAST (rule `norm_f32_HOST_SIDE_FAST`)
- evidence: F32 norm/bias weights (0.1-32 KB) are applied via CPU-assigned small MULs OUTSIDE the SYCL graph: the weight tensors never appear as a src of any SYCL node in the plain decode graph (pass-3 log, 0 hits; build_norm = weightless ggml_rms_norm + weight mul, scheduler keeps the small f32 weights host-side). The SYCL-visible part is the weightless RMS_NORM (floor-bound, ~44-73 us first-call / steady floor). Exception measured: ssm_a runs as a SYCL MUL (28 us/call, floor-bound) in the MTP server graph. No device dispatch gap for the weight itself.
- source: results/optime-discovery/ (pass-3 + MTP logs, s2-s9 src census); llama-graph.h build_norm (rms_norm + weight mul)
### `blk.N.ssm_conv1d.weight` [F32] — FAST (rule `ssm_conv1d_f32_SSM_CONV_FAST`)
- evidence: ssm_conv1d F32 [4x8192] dispatches inside the fused SSM_CONV op (s1-attributed, pass-3): 20 us/call median x 30.23 calls/tok = 0.641 ms/tok — at the drain floor, healthy. The GEMV-class dispatch for this type/shape remains unmeasured separately (the tiny-K bf16 GAP class is ple_conv1d's, not this one's).
- source: results/optime-discovery/ raw/agg_UD2.csv (s1 row, P3 window)
- note: GDN conv weight [4,8192] f32 — same shape class as the ple_conv1d GAP class, but production dispatches it inside the fused SSM_CONV op (optime node_35, f32, 53 us median — healthy), not as a GEMV. GEMV-class dispatch for this type/shape is unmeasured.
### `blk.N.ssm_dt.bias` [F32] — FAST (rule `ssm_dt_bias_f32_FAST`)
- evidence: ssm_dt.bias F32 [32] dispatches as a SYCL ADD (s1-attributed, pass-3): 19 us/call median x 30.23 = 0.601 ms/tok — at the drain floor, healthy; the only norm/bias weight that reaches the SYCL graph as a src in the plain decode graph.
- source: results/optime-discovery/ raw/agg_UD2.csv (s1 row, P3 window)
### `blk.N.ssm_norm.weight` [F32] — FAST (rule `norm_f32_HOST_SIDE_FAST`)
- evidence: F32 norm/bias weights (0.1-32 KB) are applied via CPU-assigned small MULs OUTSIDE the SYCL graph: the weight tensors never appear as a src of any SYCL node in the plain decode graph (pass-3 log, 0 hits; build_norm = weightless ggml_rms_norm + weight mul, scheduler keeps the small f32 weights host-side). The SYCL-visible part is the weightless RMS_NORM (floor-bound, ~44-73 us first-call / steady floor). Exception measured: ssm_a runs as a SYCL MUL (28 us/call, floor-bound) in the MTP server graph. No device dispatch gap for the weight itself.
- source: results/optime-discovery/ (pass-3 + MTP logs, s2-s9 src census); llama-graph.h build_norm (rms_norm + weight mul)
### `blk.N.ssm_out.weight` [Q6_K] — FAST (rule `ssm_out_q6_k_FAST`)
- evidence: UD ssm_out q6_K [4096x2048] x 30.23 calls/tok: 115.4 GB/s exact bytes (60 us/call, 1.802 ms/tok) — healthy GEMV rate, no gap.
- source: results/optime-discovery/ raw/agg_UD_pass1_s0.csv (P1 window)
### `output.weight` [Q5_K] — FAST (rule `output_vocab_gemv_FAST`)
- evidence: vocab GEMV output.weight [2048,248320]: 150.1 GB/s (q5_K UD) / 148.3 (q6_K VAL) — 'healthy' both, 1.7-2.0 ms/tok.
- source: QUANT-CO-DESIGN.md §5 row output.weight; optime/agg_{UD,VAL}.csv
### `output_hc_down.weight` [Q8_0] — FAST (rule `output_hc_q8_FAST`)
- evidence: Final hyper-connection q8_0 projections: output_hc_up [256x8192] 66.2 GB/s (34 us), output_hc_down [8192x256] 60.8 GB/s (37 us), 1.01 calls/tok each, 0.034/0.037 ms/tok totals — healthy, trivial cost.
- source: results/optime-discovery/ raw/agg_UD_pass1_s0.csv (P1 window)
### `output_hc_norm.weight` [F32] — FAST (rule `norm_f32_HOST_SIDE_FAST`)
- evidence: F32 norm/bias weights (0.1-32 KB) are applied via CPU-assigned small MULs OUTSIDE the SYCL graph: the weight tensors never appear as a src of any SYCL node in the plain decode graph (pass-3 log, 0 hits; build_norm = weightless ggml_rms_norm + weight mul, scheduler keeps the small f32 weights host-side). The SYCL-visible part is the weightless RMS_NORM (floor-bound, ~44-73 us first-call / steady floor). Exception measured: ssm_a runs as a SYCL MUL (28 us/call, floor-bound) in the MTP server graph. No device dispatch gap for the weight itself.
- source: results/optime-discovery/ (pass-3 + MTP logs, s2-s9 src census); llama-graph.h build_norm (rms_norm + weight mul)
### `output_hc_up.weight` [Q8_0] — FAST (rule `output_hc_q8_FAST`)
- evidence: Final hyper-connection q8_0 projections: output_hc_up [256x8192] 66.2 GB/s (34 us), output_hc_down [8192x256] 60.8 GB/s (37 us), 1.01 calls/tok each, 0.034/0.037 ms/tok totals — healthy, trivial cost.
- source: results/optime-discovery/ raw/agg_UD_pass1_s0.csv (P1 window)
### `per_layer_token_embd.weight` [IQ4_NL] — FAST (rule `gather_iq4_HOST_SIDE_FAST`)
- evidence: Embedding/PLE gather roles are HOST-side row gathers outside SYCL dispatch scope: the production decode graph head is REPEAT(model.input_embed) f32 (no SYCL GET_ROWS node references token_embd/per_layer_token_embd — pass-1 log 2026-12-12); kernel-lab 2026-12-07 measured the PLE host-lazy gather at ~1152 B/token (negligible traffic). No dispatch gap; the SYCL floor does not apply.
- source: results/optime-discovery/ (graph-head observation, pass-1); kernel-lab 2026-12-07 (host gather)
- note: GET_ROWS gather role (embedding / PLE table), not a matmul dispatch. PLE tensor is TENSOR_READ_LAZY -> CPU_Mapped in ANY topology (host-lazy row gathers ~1152 B/token, kernel-lab 2026-12-07 — negligible traffic).
### `token_embd.weight` [IQ4_NL] — FAST (rule `gather_iq4_HOST_SIDE_FAST`)
- evidence: Embedding/PLE gather roles are HOST-side row gathers outside SYCL dispatch scope: the production decode graph head is REPEAT(model.input_embed) f32 (no SYCL GET_ROWS node references token_embd/per_layer_token_embd — pass-1 log 2026-12-12); kernel-lab 2026-12-07 measured the PLE host-lazy gather at ~1152 B/token (negligible traffic). No dispatch gap; the SYCL floor does not apply.
- source: results/optime-discovery/ (graph-head observation, pass-1); kernel-lab 2026-12-07 (host gather)
- note: GET_ROWS gather role (embedding / PLE table), not a matmul dispatch. PLE tensor is TENSOR_READ_LAZY -> CPU_Mapped in ANY topology (host-lazy row gathers ~1152 B/token, kernel-lab 2026-12-07 — negligible traffic).
### `blk.N.ffn_down_exps.weight` [IQ2_XS] — FAST-VERIFIED (rule `experts_iq_mul_mat_id_FAST_VERIFIED`)
- evidence: iq2 mul_mat_id experts 15.5 ms/tok (UD) vs iq3 19.0 (VAL) = 1.23x = byte-traffic delta, 19-24 GB/s implied, 2.5% of device time — HEALTHY. The ranked suspect #1 was REFUTED by direct per-op measurement; verdict cross-verified by the byte-proportionality of the UD/VAL ratio.
- source: FINDINGS.md expert-refutation; QUANT-CO-DESIGN.md §3/§5; VAL-DECODE-PATHOLOGY.md Round 5
- note: 2026-12-12 re-stamp (host recovered vs the 2026-12-08 anomaly): expert group gate 2.91 / up 2.52 / down 2.92 ms/tok (old 6.67/4.36/4.42); type sets iq2_s/iq2_xs/iq2_xxs (gate/up) + iq2_s/iq2_xs/iq3_xxs (down); byte-proportional, FAST-VERIFIED class unchanged.
### `blk.N.ffn_down_exps.weight` [IQ2_S] — FAST-VERIFIED (rule `experts_iq_mul_mat_id_FAST_VERIFIED`)
- evidence: iq2 mul_mat_id experts 15.5 ms/tok (UD) vs iq3 19.0 (VAL) = 1.23x = byte-traffic delta, 19-24 GB/s implied, 2.5% of device time — HEALTHY. The ranked suspect #1 was REFUTED by direct per-op measurement; verdict cross-verified by the byte-proportionality of the UD/VAL ratio.
- source: FINDINGS.md expert-refutation; QUANT-CO-DESIGN.md §3/§5; VAL-DECODE-PATHOLOGY.md Round 5
- note: 2026-12-12 re-stamp (host recovered vs the 2026-12-08 anomaly): expert group gate 2.91 / up 2.52 / down 2.92 ms/tok (old 6.67/4.36/4.42); type sets iq2_s/iq2_xs/iq2_xxs (gate/up) + iq2_s/iq2_xs/iq3_xxs (down); byte-proportional, FAST-VERIFIED class unchanged.
### `blk.N.ffn_down_exps.weight` [IQ3_XXS] — FAST-VERIFIED (rule `experts_iq_mul_mat_id_FAST_VERIFIED`)
- evidence: iq2 mul_mat_id experts 15.5 ms/tok (UD) vs iq3 19.0 (VAL) = 1.23x = byte-traffic delta, 19-24 GB/s implied, 2.5% of device time — HEALTHY. The ranked suspect #1 was REFUTED by direct per-op measurement; verdict cross-verified by the byte-proportionality of the UD/VAL ratio.
- source: FINDINGS.md expert-refutation; QUANT-CO-DESIGN.md §3/§5; VAL-DECODE-PATHOLOGY.md Round 5
- note: 2026-12-12 re-stamp (host recovered vs the 2026-12-08 anomaly): expert group gate 2.91 / up 2.52 / down 2.92 ms/tok (old 6.67/4.36/4.42); type sets iq2_s/iq2_xs/iq2_xxs (gate/up) + iq2_s/iq2_xs/iq3_xxs (down); byte-proportional, FAST-VERIFIED class unchanged.
### `blk.N.ffn_gate_exps.weight` [IQ2_XXS] — FAST-VERIFIED (rule `experts_iq_mul_mat_id_FAST_VERIFIED`)
- evidence: iq2 mul_mat_id experts 15.5 ms/tok (UD) vs iq3 19.0 (VAL) = 1.23x = byte-traffic delta, 19-24 GB/s implied, 2.5% of device time — HEALTHY. The ranked suspect #1 was REFUTED by direct per-op measurement; verdict cross-verified by the byte-proportionality of the UD/VAL ratio.
- source: FINDINGS.md expert-refutation; QUANT-CO-DESIGN.md §3/§5; VAL-DECODE-PATHOLOGY.md Round 5
- note: 2026-12-12 re-stamp (host recovered vs the 2026-12-08 anomaly): expert group gate 2.91 / up 2.52 / down 2.92 ms/tok (old 6.67/4.36/4.42); type sets iq2_s/iq2_xs/iq2_xxs (gate/up) + iq2_s/iq2_xs/iq3_xxs (down); byte-proportional, FAST-VERIFIED class unchanged.
### `blk.N.ffn_gate_exps.weight` [IQ2_XS] — FAST-VERIFIED (rule `experts_iq_mul_mat_id_FAST_VERIFIED`)
- evidence: iq2 mul_mat_id experts 15.5 ms/tok (UD) vs iq3 19.0 (VAL) = 1.23x = byte-traffic delta, 19-24 GB/s implied, 2.5% of device time — HEALTHY. The ranked suspect #1 was REFUTED by direct per-op measurement; verdict cross-verified by the byte-proportionality of the UD/VAL ratio.
- source: FINDINGS.md expert-refutation; QUANT-CO-DESIGN.md §3/§5; VAL-DECODE-PATHOLOGY.md Round 5
- note: 2026-12-12 re-stamp (host recovered vs the 2026-12-08 anomaly): expert group gate 2.91 / up 2.52 / down 2.92 ms/tok (old 6.67/4.36/4.42); type sets iq2_s/iq2_xs/iq2_xxs (gate/up) + iq2_s/iq2_xs/iq3_xxs (down); byte-proportional, FAST-VERIFIED class unchanged.
### `blk.N.ffn_gate_exps.weight` [IQ2_S] — FAST-VERIFIED (rule `experts_iq_mul_mat_id_FAST_VERIFIED`)
- evidence: iq2 mul_mat_id experts 15.5 ms/tok (UD) vs iq3 19.0 (VAL) = 1.23x = byte-traffic delta, 19-24 GB/s implied, 2.5% of device time — HEALTHY. The ranked suspect #1 was REFUTED by direct per-op measurement; verdict cross-verified by the byte-proportionality of the UD/VAL ratio.
- source: FINDINGS.md expert-refutation; QUANT-CO-DESIGN.md §3/§5; VAL-DECODE-PATHOLOGY.md Round 5
- note: 2026-12-12 re-stamp (host recovered vs the 2026-12-08 anomaly): expert group gate 2.91 / up 2.52 / down 2.92 ms/tok (old 6.67/4.36/4.42); type sets iq2_s/iq2_xs/iq2_xxs (gate/up) + iq2_s/iq2_xs/iq3_xxs (down); byte-proportional, FAST-VERIFIED class unchanged.
### `blk.N.ffn_up_exps.weight` [IQ2_XXS] — FAST-VERIFIED (rule `experts_iq_mul_mat_id_FAST_VERIFIED`)
- evidence: iq2 mul_mat_id experts 15.5 ms/tok (UD) vs iq3 19.0 (VAL) = 1.23x = byte-traffic delta, 19-24 GB/s implied, 2.5% of device time — HEALTHY. The ranked suspect #1 was REFUTED by direct per-op measurement; verdict cross-verified by the byte-proportionality of the UD/VAL ratio.
- source: FINDINGS.md expert-refutation; QUANT-CO-DESIGN.md §3/§5; VAL-DECODE-PATHOLOGY.md Round 5
- note: 2026-12-12 re-stamp (host recovered vs the 2026-12-08 anomaly): expert group gate 2.91 / up 2.52 / down 2.92 ms/tok (old 6.67/4.36/4.42); type sets iq2_s/iq2_xs/iq2_xxs (gate/up) + iq2_s/iq2_xs/iq3_xxs (down); byte-proportional, FAST-VERIFIED class unchanged.
### `blk.N.ffn_up_exps.weight` [IQ2_XS] — FAST-VERIFIED (rule `experts_iq_mul_mat_id_FAST_VERIFIED`)
- evidence: iq2 mul_mat_id experts 15.5 ms/tok (UD) vs iq3 19.0 (VAL) = 1.23x = byte-traffic delta, 19-24 GB/s implied, 2.5% of device time — HEALTHY. The ranked suspect #1 was REFUTED by direct per-op measurement; verdict cross-verified by the byte-proportionality of the UD/VAL ratio.
- source: FINDINGS.md expert-refutation; QUANT-CO-DESIGN.md §3/§5; VAL-DECODE-PATHOLOGY.md Round 5
- note: 2026-12-12 re-stamp (host recovered vs the 2026-12-08 anomaly): expert group gate 2.91 / up 2.52 / down 2.92 ms/tok (old 6.67/4.36/4.42); type sets iq2_s/iq2_xs/iq2_xxs (gate/up) + iq2_s/iq2_xs/iq3_xxs (down); byte-proportional, FAST-VERIFIED class unchanged.
### `blk.N.ffn_up_exps.weight` [IQ2_S] — FAST-VERIFIED (rule `experts_iq_mul_mat_id_FAST_VERIFIED`)
- evidence: iq2 mul_mat_id experts 15.5 ms/tok (UD) vs iq3 19.0 (VAL) = 1.23x = byte-traffic delta, 19-24 GB/s implied, 2.5% of device time — HEALTHY. The ranked suspect #1 was REFUTED by direct per-op measurement; verdict cross-verified by the byte-proportionality of the UD/VAL ratio.
- source: FINDINGS.md expert-refutation; QUANT-CO-DESIGN.md §3/§5; VAL-DECODE-PATHOLOGY.md Round 5
- note: 2026-12-12 re-stamp (host recovered vs the 2026-12-08 anomaly): expert group gate 2.91 / up 2.52 / down 2.92 ms/tok (old 6.67/4.36/4.42); type sets iq2_s/iq2_xs/iq2_xxs (gate/up) + iq2_s/iq2_xs/iq3_xxs (down); byte-proportional, FAST-VERIFIED class unchanged.

## Rate-matrix provenance & method
- dataset: GGML_SYCL_OPTIME per-op device timing, tg128 (-p 0 -n 128 -r 1 -ngl 99 -fa 1)
- campaign: results/2026-12-08-tier-envelope/pathology-investigation/optime/ (agg_matrix.txt, agg_{UD,VAL}.{txt,csv}, FINDINGS.md)
- stack stamp: host gpu-host (Arc Pro B50, xe driver, oneAPI 2026.1, compute-runtime 26.40.40196.15, Level Zero 1.34.0, llama.cpp b12992-1-g0570c9701, kernel 7.0.0-44-generic)
- bias: serialized-drain timing adds ~20-80 us/op common-mode floor; ratios robust, absolutes inflate ~1.2-2x; 2026-12-08 host-state anomaly (806 MHz vCPU cap + PLE mmap refaults) depressed absolutes 2-4x — same-window ratios are the valid comparisons (FINDINGS.md).
- UNMEASURED is a first-class verdict: promotion requires a rule citing a measurement (rule table is data — extend via code PR or --rules JSON).
- 'format support != format speed': dispatch coverage is shape-class-aware and per-role (memo §5 reading).
