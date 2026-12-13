# Fresh high-ROI levers — research digest (2026-12-13)

Research agent (web-grounded) — fresh levers for the arc-infer B50 project, attacking the
dispatch-bound (~1,900 dispatches/tok) + memory-bound reality. Excludes the already-explored
(W4 sparse-FA, MTP, INT2 DPAS, RT sparse-attn, host tuning, SYCL-RT, Execute Indirect, TSU,
MoE-router ANNS).

**Key insight:** the wall is dispatch COUNT + memory BANDWIDTH, not individual op speed.
~1,900 dispatches/tok × 12.8µs serial-submit ≈ the whole ~24ms token period; ~1.9 GiB/token
weight stream at ~82 GB/s effective vs 217 GB/s raw. Faster individual ops do NOT convert E2E
(INT2 DPAS +78-131% kernel → +0.73% E2E; F-EP2 +42-49% lab → neutral; RT 2.3-2.45× → neutral;
persistent core → -6%). Fresh wins therefore **amortize dispatches over tokens** (ngram-spec
verify, B>1 continuous batching) or **cut bytes** (KV q8_0 capacity, lower-tax requant).

## Ranked levers

| # | lever | expected gain | effort |
|---|---|---|---|
| 1 | **Ngram / prompt-lookup spec decoding** (`--spec-type ngram-mod`/`ngram-map-k4v`) | +10-40% decode on repetitive/structured text (MEASURED +32-37% sibling Qwen3.6-35B-A3B, +56% code-rewrite @79% acceptance; ~neutral diverse prose, ~0 on JSON tool calls) | LOW — server flags only; tree already parses it |
| 2 | **Fused ops for latency-bound roles** (shexp-router f32 GEMV, indexer q/k bf16, ssm_beta_alpha, hc_up DMMV inversion, ~14 CPU norm MULs) | +10-25% class tg128 (MODELLED; proven conversion +7.4% router / +4.66% TOP_K_MASK) | MEDIUM — new fused SYCL ops (ROUTER_FUSED precedent) |
| 3 | **KV cache quant q8_0/q4_0 with FA_DPAS** (`-ctk`/`-ctv`) | tg128 ~neutral short ctx; servable-KV ~2× (frontier >196,608 → ~400k; 140k x2 servable; np8 unlocks) | LOW — flags + quality gate; FA_DPAS reads quantized KV directly on Xe2 |
| 4 | **Build/runtime knobs** — AOT spir64_gen bmg-g21 large-GRF, `GGML_SYCL_XMX_MAX_COLS=0` MoE prefill, immediate command lists | decode +0-10% (modelled); prefill +28-55% if MAX_COLS=0 (MEASURED B70 1122→1747 @32K); +0-5% cmd lists | LOW — build flag + env knobs; current build is JIT |
| 5 | **Upgrade pinned tree** (b12992-23 → ~b13209+) for #32730 XMX complete type + register-direct ESIMD | decode +19% on 35B-A3B (MEASURED B60 Q4 experts; IQ2 type coverage differs); prefill +4.4% | MEDIUM — rebase engine patches |
| 6 | **Continuous batching** — `-kvu` unified KV + np4-8 + chunked prefill | aggregate +8.6% @np4 (MEASURED); -kvu recovers throughput @16 slots; chunked prefill halves p99 gap | LOW-MEDIUM — serving config |
| 7 | **GDN/delta-net fused kernel** + state-layout fix (30/41 layers are SSM/GDN) | TG +5-10% (MODELLED from ik_llama fused delta-net +6-7% CUDA); bigger win is PP + graph-parallel | MEDIUM-HIGH — port fused delta-net / fix state thrashing (#20436) |
| 8 | **Dequant-tax requant** for big bandwidth roles (Q6_K ssm_out/attn, Q5_K head → lower-tax) | +2-8% decode (MODELLED; Q6_K tax +27-36%, Q5_K +18-21%) | LOW-MEDIUM — converter requant + PPL gate |
| 9 | **PLE table compression** (IQ4_NL → IQ2/Q3, trim 160M-row table) | tg128 ~neutral (gather ~1152 B/token negligible); helps host-RAM footprint + mmap stability | LOW-MEDIUM — converter requant |

## Top recommendation

**Ngram / prompt-lookup speculative decoding** (`--spec-type ngram-mod` / `ngram-map-k4v`).
The tree already supports it; drafting is CPU-side (no weight re-stream — unlike MTP, which went
net-negative at -11.5% because draft forwards re-stream the mmap'd table), and the k+1-token
verify batch amortizes the ~1,900 dispatches/token over multiple tokens — the direct attack on
the dispatch-bound wall. MEASURED +32-37% on the sibling Qwen3.6-35B-A3B (PR #22168) and +56%
on code-rewrite at 79% acceptance (#33299); the model is ngram-native (PLE per-layer n-gram
embeddings, ngram_size 3). Lowest effort, highest ROI.

**Two caveats:** (1) tune draft length for MoE ("MoEs require long drafts"); (2) verify the B>1
MMVQ fast-path gap converts (the MTP fused draft-verify MODE-template fix applies; F-EP2 lab→E2E
inversion is the lesson). Acceptance collapses on JSON-escaped tool calls — stamp the workload
class with every measurement.

## MEASURED vs MODELLED vs SPECULATIVE

- rank1 ngram: +32-37%/+56% measured on sibling models; B50 conversion unmeasured
- rank2 fusions: +10-25% modelled; conversion pattern proven (+7.4%/+4.66%)
- rank3 KV-quant: capacity ~2× modelled from byte math; A100 depth penalty measured elsewhere
- rank4 AOT/knobs: +28-55% prefill measured B70 (MAX_COLS=0); decode gain modelled
- rank5 tree-upgrade: +19% decode measured B60 (Q4 experts); IQ2 type coverage differs
- rank6 batching: +8.6% np4 measured; -kvu/chunked measured M2 Pro
- rank7 GDN: +6-7% TG measured ik_llama CUDA
- rank8 requant: +2-8% modelled from dequant-tax table
- rank9 PLE: gather negligible — measured

**NOT re-suggested (already explored/noted):** Execute Indirect (Vulkan), TSU divergent MoE
gather, MoE-router ANNS (RT core), W4 sparse-FA, MTP, INT2 DPAS, RT sparse-attention, host
tuning, SYCL-RT.

**Baseline anchor:** tg128 45.16 ± 0.08 / pp512 741.44 ± 8.73 (f16-avx2-baseline).