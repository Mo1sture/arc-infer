# Battlemage (Xe2) capabilities — research + mapping to arc-infer

Researched 2026-12-13 for the dispatch-bound B50 engine. Sources: Intel Arc B-Series
launch briefing, Tom's Hardware / GamersNexus architecture deep-dives, arXiv 2508.06753
("Pushing the Envelope of LLM Inference on AI-PC and Intel GPUs"), the llama.cpp SYCL
backend docs, and PrismML PR #294 (measured on the Arc Pro B50 itself).

## Execute Indirect (native on Battlemage)

- **What:** native hardware support for indirect draw/dispatch — the command front-end
  reads dispatch/draw parameters from a GPU buffer at execution time instead of the CPU
  issuing each one. Alchemist (Xe1) *emulated* it; Battlemage does it in hardware, which
  Intel credits with the **12.5× Draw-XI jump**.
- **APIs:** Vulkan `vkCmdDispatchIndirect` / `vkCmdDrawIndirect`; DX12 `ExecuteIndirect`.
  Mesa/ANV: `EXECUTE_INDIRECT_DISPATCH` (Gfx12.5+), `has_indirect_unroll`.
- **Intel tuning note:** use high max counts, avoid size-0/1 buffers, batch argument
  generation (one-arg-then-one-call in a loop is inefficient).
- **Fit for us:** primarily a *graphics* win. For compute, indirect dispatch matters when
  shapes are dynamic or you want GPU-driven batching to cut CPU dispatch overhead — our
  dispatch-bound profile (~1,900 dispatches/tok). But: (a) the SYCL path doesn't expose it
  (zero usage in ggml-sycl / ggml-vulkan), (b) LLM decode shapes are mostly static, and
  (c) the persistent kernel already tried device-side queuing (NO-GO at B=1). **Verdict:
  unexplored candidate, worth a cheap Vulkan-backend probe, not the headline lever.**

## Capabilities we can exploit (ranked by fit)

1. **Native INT2/INT4 DPAS — the biggest measured lever on B50.** The 2nd-gen XMX supports
   INT2/INT4/INT8/FP16/BF16/TF32 via DPAS (dot-product-accumulate-systolic) instructions.
   PrismML PR #294 fed 2-bit codes *straight* to DPAS (never widening to 8/16-bit) and
   measured on **Arc Pro B50**: 27B model pp128 **2.33×**, tg64 **+33%**, batch-8 aggregate
   **29 → 68.6 t/s**. arXiv 2508.06753 validates the same shape — int2×int8→int32 DPAS with
   quant/dequant fused *inside* the GEMM, within 5-10% of the int8 roofline. Caveat: it wants
   the packed 2-bit layout (PQ2_0/PTQ1_0); our IQ2_XXS is codebook-based and rides the XMX
   dequant-GEMM path instead.
2. **Fused quant/dequant in the GEMM — directly attacks dispatch-bound.** arXiv 2508.06753's
   core insight matches ours: small matrices expose CPU scheduling/launch overhead, so fusing
   activation-quant → GEMM → dequant into one kernel cuts launches. We partially use this
   (llama.cpp XMX dequant-GEMM dequantizes weights straight into XMX tiles, ~+50% pp512 on a
   B60 for IQ3_XXS MoE), but the expert path could go further.
3. **DPAS flash-attention on quantized KV — the long-context lever.** `GGML_SYCL_FA_DPAS`
   runs XMX attention reading a **q4_0/q8_0 KV cache directly** (never materializing an f16
   copy) on Xe2, for decode + batches ≤31 tokens. That compresses KV — the binding constraint
   at >64k — and would stack with sparse FA/W4.
4. **3-way co-issue (FP + INT/EM + XMX per cycle).** Battlemage issues one float, one
   int/extended-math, and one XMX instruction per cycle — more robustly than Alchemist.
   Hardware-automatic; lean on it in the fused-gemm ESIMD kernels (no explicit co-issue
   tuning in the guest tree yet).
5. **TF32 + extended math/FP64 transcendentals.** XMX supports tf32 (8x16x8 combos) for a
   precision middle-ground; the vector engines gained native SIN/COS/LOG/EXP — relevant if we
   ever push attention math onto XMX.

## Already exploited vs. new ground

- **Already in use:** XMX/DPAS int8 (the expert path), IQ2_XXS XMX dequant-GEMM, 256KB SLM
  (fused-gemm-esimd), 64b atomics (persistent-kernel queue), fusion call-count reduction,
  sparse FA/W4.
- **New/unexplored:** native INT2 DPAS (packed 2-bit), DPAS quantized-KV attention,
  Execute Indirect, explicit co-issue tuning, TF32.

## Recommendation

Highest-value next probe: **native INT2 DPAS** — the one with a direct B50 measurement
(2×+ prompt, +33% decode) targeting the exact ceiling we hit (the dequant/arithmetic tax,
raw-load 217 GB/s vs the ~30-40 GB/s expert path). Open question: repack IQ2_XXS into the
packed 2-bit DPAS layout, or evaluate the PQ2_0/PTQ1_0 (Ternary Bonsai) path? Second:
**DPAS quantized-KV attention** for the >64k regime. Execute Indirect: cheap Vulkan probe,
lower confidence.

## Sources

- Intel Arc B-Series launch briefing (hardwareand.co slides PDF): native Execute Indirect,
  native SIMD16, XMX INT2/INT4/TF32, 3-way co-issue, 256KB SLM, 64b atomics, 18MB L2.
- Tom's Hardware B580/B570 announcement: Execute Indirect native, SIMD32→SIMD16, INT2/TF32,
  3-way co-issue.
- GamersNexus Battlemage deep-dive: Execute Indirect native (12.5× Draw XI), SIMD16.
- arXiv 2508.06753: int2×int8→int32 DPAS, fused quant/dequant, BMG B580 measurements.
- PrismML PR #294: XMX DPAS path for PQ2_0/PTQ1_0, measured on Arc Pro B50.
- llama.cpp SYCL backend docs: GGML_SYCL_FA_DPAS, GGML_SYCL_ENABLE_XMX_ESIMD,
  GGML_SYCL_XMX_GATHER_TYPES / MMID_ESIMD.
- llama.cpp issue #31195: IQ quantization optimization for Battlemage (open).

## Addendum (2026-12-13): RT core, TSU, transcendental status — follow-up research

### RT core — sparse/matching operations (candidate; NVIDIA-centric research)

The RT units are not graphics-only. Three recent papers map LLM work onto RT hardware:

- **JUNO++** (ACM TACO 2025): LLM *sparse attention* via the RT core — relevant to our
  >64k regime (sparse attention is exactly what W4/sparse-FA does).
- **RTSpMSpM** (ACM ISCA 2025): sparse×sparse matrix multiply (SpMSpM) as ray-tracing
  intersection tests — 1.85× over cuSPARSE software-only, 3.06× with two small RT tweaks
  (+0.2% area).
- **Spectral-AI "rt-cores-for-moe"**: "attention without matrix multiplication — RT cores
  replace MatMul with O(N log N) ray tracing" — aimed at MoE.

Caveats: the RT core is *fixed-function* (BVH traversal + box/triangle intersection), not
general compute; all three are *NVIDIA* studies (RTX 4090, 128 RT cores). The B50 has 16
Intel RT units + a Thread-Sorting Unit (TSU), and the guest tree only *queries* RT
capability — it does no RT math. Intel applicability is unproven. Best fit: sparse
attention (>64k) + the divergent MoE expert gather. Not a replacement for XMX (dense GEMM).
→ feasibility probe dispatched (rt-sparse-attn lane, 2026-12-13).

**SYCL-RT route (follow-up — LOW PRIORITY, 2026-12-13):** the feasibility probe (results/rt-sparse-attn-probe/README.md, commit 156cf5e) returned FEASIBLE (2.3-2.45× over the XVE software BVH). The engine integration (PR #103, results/rt-sparse-attn-engine/) measured **E2E NEUTRAL at tg128 (-0.5%)** — the kernel-level win doesn't convert: per-token SYCL↔Vulkan boundary copies (11 layers) + descriptor/dispatch overhead + the amortized BVH build cancel the ~2ms/tok stage-1 saving at short ctx; quality gate PASS; the >64k win is modelled only (the B50's 16GB can't hold 35B + >64k KV at ~0.6 MiB/token). RT *can* reach SYCL two ways — (1) **Embree's SYCL API** (`rtcTraversableIntersect1`/`Occluded1`, Xe HPG = B50), or (2) the **Level Zero RT extension** (`ZE_extension_rtas`) — which would eliminate the boundary copies (cost #1) but leave descriptor/dispatch + BVH build. Given the dispatch-bound engine (~1,900 dispatches/tok) + the unmeasurable >64k payoff, SYCL-RT is a **cheap follow-up probe, not a headline lever** — low priority. ggml-sycl has zero RT references today (new op either way).

**ninfer-style KV codec (follow-up — Battlemage hardware CONFIRMED, 2026-12-13):** the ninfer KV formats (rk4v4 = Hadamard-rotated Lloyd-Max 4-bit key + packed int4 V; rk4v4-e8/rk2v4-e8 = E8 lattice 2-bit/dim) map onto Battlemage hardware: (1) **Hadamard rotation** — the EU shuffle unit (cross-lane exchange in 1 clock) + XOR butterflies; **PROVEN on Battlemage by exl3xpu** (Qwen3.8-27B EXL3 on Arc Pro B70 — "GEMM runs in the Hadamard domain", ESIMD Hadamard in/out + DPAS GEMM, prefill int8 1.89×). (2) **Lloyd-Max 4-bit codebook** — ESIMD bit-manipulation ops (bf_insert/bf_extract, pack_mask/unpack_mask, ballot, cbit) + LUT; PROVEN by exl3xpu trellis (bit-exact ESIMD decode) + the INT2 DPAS lane. (3) **E8 lattice** (Conway-Sloane) — integer arithmetic + rounding (ESIMD integer ops); feasible (moderate effort — 240-root codec lookup). (4) **Value-centering** — trivial per-channel subtract/add (exact: softmax weights sum to 1). (5) **4-bit/2-bit KV → DPAS** — XMX supports s4/u4/s2/u2 (int2×int8→int32 native, the INT2 DPAS lane uses it). Payoff: ~2× context at near-int8 quality (rk4v4-e8 measured 2× context on RTX 5090). The capacity win (4-bit → ~2×) is available NOW via llama.cpp q4_0; the quality refinement (Hadamard + Lloyd-Max + E8 + centering) is the custom ggml-sycl KV codec path. Reference implementations: ninfer forks (sergiuszm/ninfer-4090, E8 codecs) + exl3xpu (Hadamard + ESIMD on B70).

### TSU (thread-sorting unit) — divergent-work candidate

The TSU is dedicated hardware that sorts/re-emits shader threads to maximize SIMD coherence
— a natural fit for the *divergent* MoE expert gather (different experts pick different
rows). Unexplored in the engine.

### Transcendental / DP4A status — already exploited

The guest tree already uses native transcendentals: `sycl::exp` / `sycl::rsqrt` /
`log1p` / `expm1` (ggml-sycl `element_wise.cpp` + `norm.cpp`) — the Battlemage extended-math
(EM) pipe runs exp/log/rsqrt/sin/cos in hardware, so softmax/norm/GELU avoid software
polynomial approximation. ✓ DP4A/VNNI is used (`mmq.cpp` + the IQ codebook kernels). ✓ So
"avoiding software translation" is partly done already (transcendentals, DP4A, DPAS, 64b
atomics, SLM, native SIMD16).

### Execute Indirect status

Native on Battlemage (12.5× Draw-XI); unexplored in the engine (zero usage in ggml-sycl /
ggml-vulkan); Vulkan-backend candidate; lower confidence for our static decode shapes.

### Bottom line

XMX is the primary lever (dense matrix — int8 now, int2 in flight). Already exploited:
transcendentals, DP4A, DPAS, TF32/BF16, atomics, SLM, SIMD16. Genuinely unexplored: RT core
for sparse attention / MoE gather (most novel — NVIDIA research; Intel feasibility probe
dispatched), Execute Indirect (Vulkan), TSU (divergent MoE gather).

### Addendum sources

- JUNO++ (ACM TACO 22(4), Art. 133, 2025): ANNS + sparse attention in LLMs via RT core.
- RTSpMSpM (ACM ISCA 2025): SpMSpM via ray tracing (1.85×/3.06× over cuSPARSE).
- Spectral-AI "rt-cores-for-moe": RT cores replace MatMul with O(N log N) ray tracing.
- Intel Xe-HPG architecture whitepaper: RTU + TSU (thread-sorting unit) descriptions.
- zolotukhin.ai Intel Arc B-series inference reference: Xe2 core layout, EM-pipe
  transcendentals, opcode surface.
