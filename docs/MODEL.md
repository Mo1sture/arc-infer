# Qwen4-35B-A3B architecture reference (kernel-lab grounding)

Dumped 2026-12-07 from the target GGUF with `scripts/gguf_model_info.py`
(header-only parse; both split parts + the sibling GSQ-RCO-IQ2_S variant for
contrast). Type IDs verified against the host's `ggml/include/ggml.h` enum at
llama.cpp pin b12992-1-g0570c9701. This file grounds Phase 1 kernel work —
the original PLAN items were written against Qwen3.8-27B dims and are updated
to match.

## Model identity

| Key | Value |
|---|---|
| Arch (GGUF) | `qwen4exp` — "Qwen4-35B-A3B", general.size_label 256x23B |
| Quant | imatrix-tuned mixed (Unsloth), headline IQ2_XXS; `general.file_type=19`, split into 2 parts (911 + 1 tensors) |
| Blocks / hidden / vocab | 41 / 2048 / 248320 |
| Context (metadata) | 1048576 (user serves 140k–180k) |
| MoE | **256 experts, top-8 active**, expert FFN dim 512; shared expert FFN dim 512; router `ffn_gate_inp` [2048,256] F32 |
| Hybrid layers | **30 SSM/GDN (recurrent) + 11 full attention**, `full_attention_interval=4` |
| GQA | 16 q heads / 2 kv heads; key_length = value_length = 256 |
| RoPE | freq_base 1e7, `dimension_sections=[11,11,10,0]`, rope dim 64 (partial/multi-section — mechanics TBD from llama-model.cpp) |
| Hyper-connections | count=4, low_rank=256 (4-stream residual structure — Qwen4-new) |
| Sparse-attn indexer | on the 11 full-attn layers: 4 indexer heads, indexer key_length 128, **top_k 2048**, `compress_ratios` = 4 on full-attn layers (0 elsewhere) |
| PLE | per-layer n-gram embeddings: ngram_size 3, 16 heads × ~10M vocab, dim 128; table lives in **part 2** as `per_layer_token_embd.weight` [128, 160003584] IQ4_NL (~11.5 GB) — host-resident in user serving (`-ot per_layer_token_embd=CPU`, `--ple ngram-BF16.gguf` variant 40.9 G) |
| MTP head | `nextn_predict_layers=1`; tensors `nextn.{eh_proj Q4_K [4096,2048], hc_head_up/down Q4_K [256,8192]/[8192,256], enorm/hnorm/hc_head_norm F32}` |

## Tensor inventory by role (part 1 unless noted)

| Role | Pattern ×count | Shape | Type |
|---|---|---|---|
| Routed experts gate/up | ffn_gate_exps / ffn_up_exps ×41 | [2048, 512, 256] | **IQ2_XXS** |
| Routed experts down | ffn_down_exps ×41 | [512, 2048, 256] | **IQ2_XS** |
| Shared expert gate/up/down | ffn_*_shexp ×41 | [2048,512] / [512,2048] | Q8_0 |
| Router | ffn_gate_inp (+_shexp) ×41 | [2048,256] / [2048] | F32 |
| Hyper-conn up (attn/ffn) | hc_*_up ×41×2 | [256, 8192] | Q4_K |
| Hyper-conn down-inject | hc_*_down_inject ×41×2 | [8192, 260] | Q8_0 |
| SSM conv1d / beta_alpha / out | ssm_conv1d [4,8192] F32 ×30; ssm_beta_alpha [2048,64] Q8_0 ×30; ssm_out [4096,2048] **Q6_K** ×30 | — | — |
| SSM small state | ssm_a [32], ssm_dt.bias [32], ssm_norm [128] F32 ×30 | — | F32 |
| Full-attn q/k/v/output | attn_q [2048,8192], attn_k/v [2048,512], attn_output [4096,2048] ×11 | — | Q6_K |
| qkv_gate | attn_qkv_gate ×**30** (SSM layers) | [2048, 12288] | Q4_K |
| Indexer | indexer.q_proj [2048,512], k_proj [2048,128] ×11 | — | BF16 |
| PLE (in-file part) | ple_key [2048,8192] BF16, ple_value [2048,2048] BF16, ple_conv1d [4,8192] F16 ×1 | — | — |
| MTP head | nextn.* ×1 | see above | Q4_K/F32 |
| Embeddings / output | token_embd [2048,248320] IQ4_NL; output.weight [2048,248320] **Q5_K**; per_layer_token_embd [128,160003584] IQ4_NL (**part 2**) | — | — |

Norms (hc_*_norm, ssm_norm, attn_q/k_norm, indexer q/k_norm, ple_norm_*) are F32.
Part-1 histogram: F32×335, Q8_0×232, Q4_K×127, Q6_K×70, IQ2_XXS×48, IQ2_XS×40,
IQ3_XXS×8, BF16×24, IQ4_NL×1, Q5_K×1, F16×1. (Sibling GSQ-RCO-IQ2_S part 1 is
BF16-heavy — different quant strategy, not the target.)

## Sibling variant on disk: VAL-APEX-MiniPlus-V3 (quant-tier A/B partner)

Probed 2026-12-07 — single 26.7 GB file, 882 tensors, no split. Same qwen4exp
family, higher quant tier, slightly different shape: **40 blocks / 10 full-attn**
(vs 41/11); experts **IQ3_S** (vs IQ2_XXS/IQ2_XS); shared expert, attn q/k/v and
ssm_out **Q5_K** (vs Q8_0/Q6_K); hc up/down Q8_0; qkv_gate Q4_K; output.weight
Q6_K; token_embd Q4_K; indexer BF16; **PLE table in-file**
(per_layer_token_embd [128,160M] IQ4_NL ≈ 11.5 GB → body ≈ 15.2 GB, ~3.45 bpw
measured); **no nextn/MTP head**; vision-tagged (image-text-to-text, official
Qwen base). general.file_type=2 is the legacy MOSTLY_Q4_0 headline — the actual
mix is as listed. This is the second point on the bytes-vs-speed-vs-quality
curve for the quant co-design study (PLAN Phase 1); benchmarkable today with
the stamped campaign protocol — no downloads needed.

## Roofline framework (first pass — exact numbers are a kernel-lab deliverable)

Decode is weight-traffic bound. Measured anchors (results/2026-12-07-baseline.md):
SYCL tg 30.4–35.8 t/s, Vulkan tg 40.2 t/s short-ctx. Split accounting (corrected 2026-12-07): part 1 = 11.06 GiB — the model body
(~35.9 B params, ~2.65 bpw measured; **fits** the ~16.7 GiB device); part 2 =
10.7 GiB — the PLE table alone; the full split = 21.78 GiB (what llama-bench
reports) exceeds the device, so the host-side component is the PLE table (and/or
lazy-streamed overflow), not the body. Bench arms ran with plain `-ngl 99` and
no `-ot` overrides — where PLE rows actually live during decode is open
question 7 below. Open quantity per token: **which roles are
VRAM-resident vs host-streamed, and the exact active-byte traffic** (top-8
expert gather of IQ2_XXS/XXS [2048×512]×2 + [512×2048] per layer ×41, shared
expert Q8_0, hc/attn/ssm projections, 248k-vocab Q5_K logits head, PLE gathers).
Compare achieved effective bandwidth against 224 GB/s GDDR6 and host-side
limits — the gap is the engine's headroom (and the answer to "why is stock
decode at only tens of GB/s equivalent").

## Open questions → reference implementations (host: ~/llama.cpp_mainline)

> **Status 2026-12-08: all seven answered** with file:line citations in
> docs/QWEN4-SEMANTICS.md (merged) — incl. per-token traffic tables for both
> variants + placement analysis. One Q5 citation caveat recorded there.
> Questions retained below as the record of what was asked.

1. `attn_qkv_gate` semantics on the 30 SSM layers ([2048,12288] = 6×hidden —
   what does it gate? 4 hyper streams × q/k/v?) — src/llama-model.cpp, llama-graph.cpp
2. `compress_ratios=4` mechanics on full-attn layers (KV compression? which
   tensors compressed 4×?) + indexer top-k sparse read path — src/llama-kv-cache.cpp,
   llama-memory-hybrid-idx.cpp
3. PLE lookup flow per token (3 n-gram gathers → how combined; `ple.layer_multipliers`,
   `head_offsets`, `embedding_length_per_layer_input=128`) — src/llama-model.cpp (qwen4exp)
4. Hyper-connection stream combine in the decode graph (hc_up/down_inject + norms) —
   src/llama-graph.cpp
5. MTP/nextn head input state + draft loop economics (baseline measured net-negative:
   results doc §MTP) — src/llama-graph.cpp spec-decode path
6. RoPE `dimension_sections=[11,11,10,0]` partial-rope layout — src/llama-model.cpp / rope impl
7. Weight placement under stock bench flags: with split.count=2, plain `-ngl 99`
   and no `-ot`, where do part-2 PLE rows live during decode (host mmap/lazy vs
   VRAM overflow), and does the 11.06 GiB body stay fully VRAM-resident at
   ctx 512–2048? (llama.cpp loading path, src/llama-model.cpp; also explains why
   user serving uses explicit `-ot per_layer_token_embd=CPU` + `--ple`.)

## Runtime paths available for the bake-off (host probe 2026-12-07)

`sycl-ls` exposes the B50 twice: `[level_zero:gpu:0]` (oneAPI Unified Runtime
over Level-Zero 20.1.0 / runtime 1.18.40196+15) and `[opencl:gpu:1]` (OpenCL
3.0 NEO 26.40.40196.15) — same device, two SYCL device selectors. The b12992
tree still carries `ggml-opencl` (default OFF; Adreno-focused kernel options —
generic Intel path needs verification). Raw Level Zero: libze-dev 1.34.0
installed. Vulkan: Mesa 26.2.4 ANV (baseline numbers exist).
