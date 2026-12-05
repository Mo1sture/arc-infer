# arc-infer research: a Battlemage XMX-native engine for the Arc Pro B50

Compiled 2026-12-05. Every external claim carries a numbered citation resolved in the
Sources block at the bottom (ledger-verified). Numbers are quoted as the sources state
them; community measurements are labeled as reported, not independently verified.

## 1. Mission and success criteria

Run Qwen-class LLMs on an Intel Arc Pro B50 with ninfer-style efficiency: a
single-model-specialized engine (MTP speculative decoding, aggressive quantization,
graph-captured decode, prefix caching, OpenAI-compatible serving) rebuilt natively
around Xe2 XMX/DPAS hardware. The card is a 70 W TBP, slot-powered part [7][8], so
**performance per watt is the headline metric**, not peak throughput.

Success criteria:

1. Beat every incumbent engine on B50 (llama.cpp SYCL/Vulkan, vLLM-XPU, OpenVINO
   GenAI/OVMS) at equal-or-better output quality, on the same model and quantization.
2. Publish tokens/s/W with a recorded power methodology (Phase 0 harness, docs/PLAN.md).
3. Feature parity with the ninfer serving experience for the target models: MTP
   drafting, structured output, prefix reuse, streaming APIs.

## 2. Hardware: what the B50 is

| Spec | Value | Source |
|---|---|---|
| Architecture | Xe2 Battlemage (BMG-G21), TSMC N5, launched Q3'25 | [7] |
| Compute | 16 Xe cores, 4 render slices, 128 XMX engines, 128 Xe vector engines | [7][9] |
| Peak throughput | 170 INT8 TOPS (XMX), 10.65 TFLOPS FP32, 2.6 GHz max dynamic clock | [7][8] |
| Memory | 16 GB GDDR6, 128-bit, 14 Gbps, 224 GB/s, ECC supported | [7][8] |
| Power | 70 W TBP, no power connector required, min 280 W PSU, 2-slot low profile | [7][8] |
| Host link | PCIe 5.0 x8 (x16 slot, x8 electrical), Gen4 backwards compatible | [7][8] |
| Media | 2 multi-format codec engines; AV1/HEVC/H.264/VP9 encode+decode | [7][8] |

Xe-core organization: each Xe core carries 128 ALUs in eight SIMD16 Xe vector engines
plus 8 XMX units (2048-bit aggregate); XMX executes DPAS (dot-product accumulate
systolic) instructions on 2D systolic arrays [26][27]. XMX data types on Xe2 include
FP16, BF16, INT8, INT4 and INT2 [27]; Intel's optimization guide lists int8/fp16/bf16/
tf32 as the common XMX types depending on generation [26]. Per-XVE DPAS throughput on
the Xe-HPG generation was 128 ops/clk FP16/BF16, 256 INT8, 512 INT4/INT2, co-issuable
with vector work [28] — treat as generation-family guidance until microbenchmarked on
BMG (Phase 1).

### 2.1 The constraint that shapes everything: no native block-scaled DPAS

Intel Xe2 (BMG) has hardware DPAS for bf16/fp16/int8 operands but **no BDPAS** — the
block-scale variant that would natively accept MXFP (FP4/FP8 + E8M0 scale) operands.
On BMG, `dot_scaled`-style ops lower through a software decomposition (upcast →
broadcast scale → multiply → mask → dot) inside the K-accumulation loop, which blows
the 256-GRF register budget and spills; Intel's own Triton backend closed the
"improve MXFP8 performance on BMG" effort as not worth the effort [25].

Implication for engine design: NVIDIA's NVFP4/MXFP4 recipes do **not** port. The
B50-native quantization menu is INT8 DPAS, BF16/FP16 DPAS, and INT4-weight paths
(dequant-to-compute-precision or DP4A-class), with group scales handled in the kernel
epilogue/prologue. This is the single biggest architecture difference from the ninfer
upstream and it drives the Phase 1 kernel lab.

### 2.2 Memory hierarchy and the decode roofline

- Device: 224 GB/s GDDR6 [7]. Decode is bandwidth-bound: tok/s ≲ BW ÷ bytes-read-per-token.
- Host: PCIe 5.0 x8 (~31.5 GB/s class) [7][8] — enough to stream MoE experts for an
  A3B-active model, not enough for dense 27B-per-token.
- USM system allocations let host-resident tensors be addressed directly on BMG-class
  GPUs (Linux, kernel `CONFIG_DRM_XE_GPUSVM`) [10] — the mechanism for host expert
  caches and oversized KV, already proven by arcint's B70 expert cache [24].
- Known BMG trap: the Level Zero driver accepts device allocations beyond VRAM and
  silently overflows to system RAM, which can exhaust host memory; llama.cpp guards
  this with `GGML_SYCL_BMG_VRAM_CHECK` [10].

Roofline arithmetic (224 GB/s, weights-only reads):

| Model class | Bytes/token (weights) | Theoretical decode ceiling |
|---|---|---|
| 7B @ Q4_0 (~3.8 GB) | ~3.8 GB | ~59 tok/s |
| 27B @ 4 bpw (~13.5 GB) | ~13.5 GB | ~16.6 tok/s |
| 27B @ 3 bpw (~10.1 GB) | ~10.1 GB | ~22 tok/s |

MTP speculative drafting multiplies effective throughput because one weight read
verifies several drafted tokens: ninfer reports MTP acceptance of 44–69% across its
Qwen3.x profiles on RTX 5090 [1], and the AMD port runs adaptive drafting up to 7
drafts (DFlash2) [4]. On a bandwidth-bound B50, MTP is not a nice-to-have — it is the
primary lever above the roofline.

## 3. Measured baselines on B50 (what to beat)

Community-measured `llama-bench` records for the Arc Pro B50 (Llama-2-7B Q4_0 unless
noted; tg128/tg32 generation, pp512 prompt processing) [11][12]:

| Workload | Backend | tg tok/s | pp tok/s | Note |
|---|---|---|---|---|
| Llama 7B Q4_0 | llama.cpp SYCL | 45.7–47.8 | ~397–425 | 2026-05 records [12] |
| Llama 7B Q4_0 | llama.cpp Vulkan | 40.1–47.7 | 582–1186 | Windows records reach pp 1186 [11][12] |
| Qwen3.5-2B Q8_0 | llama.cpp SYCL | 81 | 3117–4335 | 2026-10 records [12] |
| Qwen3.5-9B Q4_0 | llama.cpp SYCL | 33 | 607–1150 | 2026-10 records [12] |
| Qwen3.8-27B Q3_K_M | llama.cpp Vulkan | 10.2 | – | 2026-10-03 [12] |
| Qwen3.8-27B GSQ-RCO IQ3_XXS | llama.cpp Vulkan | 10.1 | – | 2026-10-03 [12] |

Reading of the baselines:

- Small-model decode is already near roofline: 46–48 tok/s against a ~59 tok/s
  theoretical ceiling for 7B Q4_0 is ~80% efficiency [12]. Little headroom there —
  the prize is elsewhere.
- The 27B class sits at ~10 tok/s on Vulkan against a ~17–22 tok/s roofline for
  3–4 bpw weights [12] — and no strong SYCL/XMX number for it is published yet.
  This is the gap: XMX-native W4/W3 kernels + MTP should attack both the efficiency
  loss and the roofline itself.
- Prefill varies wildly by stack/OS (400 vs 1186 tok/s on the same 7B) [11][12] —
  prefill is kernel-bound (DPAS GEMM territory) and under-optimized on the SYCL path;
  arcint's int8-DPAS prefill patch reached 4413 pp512 on a B60 vs 933 for stock SYCL
  fp16 (+133%) [24], which is the demonstrated upside.
- Sister-card references for scale: B60 serving Qwen3.6-35B-A3B INT4 — llama.cpp SYCL
  76.1 tok/s single stream, Intel vLLM 59–62, OVMS 53; with 16 concurrent requests
  Intel vLLM aggregates ~410 tok/s [19]. B70: tuned vLLM-XPU reaches ~77–85 tok/s on
  the Qwen3.8-27B class [3]; arcint serves the 180B 512-expert Qwen3.8-Flash-Next on
  a B70 at 15.9–53.8 tok/s across 4k–261k-token contexts using a host-RAM expert
  cache [24].

## 4. Software landscape on Intel GPUs (as of 2026-12)

### 4.1 llama.cpp SYCL backend — the incumbent general engine [10][21]

- XMX-specific paths already upstream: `GGML_SYCL_ENABLE_XMX_ESIMD` (XMX/DPAS
  multi-column mat-vec kernels for reordered Q2_K–Q6_K and Q8_0 on Xe2, speeding
  speculative decoding and short prompt batches), `GGML_SYCL_FA_DPAS` (XMX
  flash-attention kernel reading q4_0/q8_0 KV caches directly on Xe2+), fused MoE,
  and mul_mat reorder optimizations for Q4_K/Q5_K/Q6_K/Q8_0 [10].
- oneAPI 2026.1 improved SYCL build prompt processing 3.1× on an Arc B570
  (1331 vs 434 t/s); 2026.11 moved CI/releases to oneAPI 2026.2 + Level Zero SDK
  1.34.0 [10]. Battlemage AOT compilation via spir64_gen + MMQ subgroup annotations
  merged 2026-05 [21].
- USM system allocations for large buffers on BMG+ (Linux, `CONFIG_DRM_XE_GPUSVM`)
  and the BMG VRAM-overflow guard discussed in §2.2 [10].
- Verified-device table lists Arc B580 (B-series) [10]; B50 is same architecture
  family. SYCL backend is Intel-GPU-only (other vendors removed 2026-02) and requires
  driver + oneAPI versions matching the build [10][13].

### 4.2 vLLM on XPU — upstream, validated on Arc Pro B-series [14][15][16][17]

- Validated hardware for the XPU platform includes Intel Arc Pro B-Series [14];
  Intel's docker quickstart lists B50/B60/B65/B70/B390/B370/130V/140V on Ubuntu
  26.04.1 with `vllm/vllm-openai-xpu` images and `xpu-smi` [15].
- `vllm-xpu-kernels`: custom kernels in SYCL/DPC++ over oneDNN — fused RMSNorm,
  SiLU-and-mul, variable-length flash attention, GDN attention, XE2 attention
  variants, paged KV cache gather, RoPE, MoE topk/grouped-topk, grouped GEMM,
  FP8/MXFP4 quantization+GEMM, LoRA [16]. Requires torch-xpu + Intel OMIX + oneAPI
  2026.1 DPC++ [16].
- intel/vllm image adds: online FP8 weight quantization, FP8 per-tensor KV cache,
  speculative decoding (n-gram, EAGLE, EAGLE3, medusa, suffix), async scheduling,
  prefix caching, TP/PP/DP/EP, and a GDN kernel giving >1.1× on Qwen3-Next-class
  models [17]. Known gaps: no torch.compile; a FusedMoE host-overhead regression on
  Qwen3-30B-A3B at 8k/2k [17].
- Measured on B60 (reported): Intel vLLM 59–62 tok/s single-stream on 35B-A3B INT4,
  scaling to ~410 tok/s aggregate at 16 requests; two B60s reach 818 tok/s total
  [19]. Strong serving stack — but a general one, not perf/W-specialized.

### 4.3 OpenVINO GenAI / OVMS — the fast general path on Battlemage [18][19][20]

- OVMS 2026.2.1 on a B60 measured 67.95 tok/s generation on Qwen3-30B-A3B INT4 vs
  38.6 for llama.cpp Vulkan (Mesa ANV) — a 1.76× gap attributed to Level Zero XMX
  saturation vs generic Vulkan compute, plus INT4 KV cache (added 2026.2), compiled
  model caching, prefix caching, paged attention, continuous batching [20].
- Phoronix measured the B70 leading B580/A770 under OpenVINO 2026, with 2026.1 adding
  official B70 support [18].
- Operational lesson: Intel's curated containers ship a matched oneAPI + Level Zero +
  NEO stack; an ad-hoc SYCL build on a fresh architecture failed from driver/runtime
  mismatch — "a classic SYCL pitfall" [20]. Pin versions or use pinned images.

### 4.4 Things not to build on

- **IPEX-LLM is archived.** Intel's repo states "THIS PROJECT IS ARCHIVED", accepts
  no more patches, and flags known security issues [11][13]. Older guides still point
  at it; ignore them.
- **MXFP4/FP8-block formats on BMG** — software-decomposed, register-spilling, closed
  by Intel as not worth optimizing on the Battlemage platform [25][31].

### 4.5 Runtime stack versions that matter

- Recommended: Ubuntu 26.04.1 [15], oneAPI 2026.2 + Level Zero SDK 1.34 for SYCL
  builds [10], Intel `xe` kernel driver [3].
- arcint's pinned native stack: compute-runtime 26.27.39122.11 (IGC 2.38.2), Linux
  7.0.14 with an out-of-tree xe module carrying upstream 9f83c94469ff ("drm/xe:
  Order ring writes before ring tail updates", mainline v7.2) — a submission-path
  correctness fix that costs a little if absent; their Fedora-43-based container on
  runtime 26.18 measured 0.5–2% slower than native on a B70 [24].
- Mesa 26.1.7 reportedly doubled llama.cpp Vulkan decode on a Battlemage B580 vs
  26.0.8 [20] — driver choice materially moves Vulkan numbers; another reason the
  production path should be SYCL/Level-Zero-class, with Vulkan only as fallback.

## 5. Prior art: ports and predecessors

### 5.1 ninfer-xpu-intel-b70 — the "find it" candidate, early-stage [3]

An experimental patch-based XPU/SYCL port of upstream ninfer (applies to ninfer
commit 3f2e1422), built with oneAPI 2026.1 (icx/icpx) on an Arc Pro B70 with the
Intel `xe` driver:

- Runs a real Qwen3.8-27B GPTQ INT4 G128 model end-to-end: all 64 layers = 48 Gated
  DeltaNet + 16 full-attention/GQA, BF16 activations, FP32 accumulation, USM-backed
  device arena, lossless row-major GPTQ repacking for Intel-friendly decode access.
- Result: **9.39 tok/s** target-only greedy decode (up from 7.30 with native GPTQ
  packing), against a tuned vLLM-XPU reference of **~77–85 tok/s** on the same class
  of B70 hardware — an 8–9× optimization gap, explicitly not claiming to beat vLLM.
- Diagnosed cause: launch/runtime/fusion overhead — microbenchmarks showed substantially
  better raw kernel bandwidth than end-to-end throughput [3].
- Runtime pitfall recorded: a simple SYCL kernel returned
  `UR_RESULT_ERROR_UNSUPPORTED_FEATURE` on Level Zero early in the port; OpenCL
  became the bring-up path, and restoring a proper LZ path is called out as one of
  the highest-value contributions [3].
- The handoff's own contribution wishlist (i.e., the project's TODO list, verbatim
  themes): restore/optimize Level Zero; replace generic SYCL/OpenCL kernels with
  XeTLA/XeTile/XMX-friendly implementations; cut per-layer kernel-launch overhead and
  add graph capture; fuse RMSNorm/projection, activation/projection, residual paths;
  optimize GPTQ G128 decode; add batched/paged KV cache and concurrency; implement
  real prefill; port MTP/speculative decoding after target-only decode is competitive
  [3].

Value to this project: a working XPU-backend skeleton inside real ninfer, a measured
failure mode (overhead, not bandwidth), and a prioritized gap list — on the B70
(608 GB/s, 32 GB), which is 2.7× the B50's bandwidth.

### 5.2 ninfer-amd-r9700 — the template for a finished port [4][22]

The mature non-NVIDIA ninfer port (HIP, gfx1201/Radeon AI PRO R9700, actively pushed
as of 2026-11) shows what full adaptation looks like:

- Full feature parity: OpenAI Chat/Responses + Anthropic APIs, streaming, tools,
  structured answers (JSON/JSON-Schema/EBNF/regex/literal choices), vision,
  perplexity scoring, Prometheus metrics, conversation prefix caches with Device/RAM/
  SSD tiers [4].
- Speculation: DFlash2 adaptive up to 7 drafts (≤12 concurrent requests) and MTP up
  to 3 drafts (≤16 concurrent), optimized proposal heads [4].
- Hardware-specific weight/cache formats: LQ4 = 4-bit codebook weights decoded to FP8
  for computation (21 sensitive projections kept FP8); default paged KV in NVFP4
  E2M1 with E4M3 scales per 16 features; opt-in TurboQuant (Hadamard-rotated K4/V3)
  trading ~1.26× cache capacity for 0.2–0.6% perplexity [4]. The 27B artifact is
  16.75 GB [4] — note the B50's 16 GB forces a leaner format than the R9700's 32 GB.
- Device Graphs for decode; GPU memory planned at startup with workspace shared
  between phases [4].
- Measured (reported, 2026-11-16, one R9700): prefill 3,456 tok/s @8k falling to
  1,364 @245k; DFlash C1 85–136 tok/s by workload; C12 aggregate 487–865 tok/s; MTP
  C16 aggregate up to 924 tok/s [4].

Value: the end-state feature/format checklist, and proof that a per-GPU weight recipe
(LQ4-style, NVFP4-KV-style) is how these ports actually hit their numbers. The B50
equivalent must be re-derived for INT8/INT4/BF16 DPAS (§2.1) and 16 GB.

### 5.3 arcint — the strongest Battlemage-native data point [23][24]

An inference server purpose-built for Arc Pro B70/B60 (A770 retired), explicitly
positioned in the community as "a ninfer-like inference engine for Intel Arc" [23]:

- Engine: GGUF files through libllama (llama.cpp at a pinned commit) with ggml's
  **OpenCL** backend plus a published series of Intel kernel patches: K-quant and
  i-quant matrix products **on the XMX units**, gated delta-net kernels, decode and
  prompt attention, quantized KV, and an expert cache for MoE models larger than the
  card. The serving layer (arcint's own) owns the HTTP surface, chat templates, tool
  calls, reasoning, sampler, named lanes, speculative decoding **with the model's own
  MTP head**, and context checkpoints so follow-ups resume instead of re-reading
  [24].
- Measured (llama-bench protocol, Llama-2-7B Q4_0) [24]:
  - B60: their patched series **4413.44 pp512 / 81.86 tg128** vs stock SYCL fp16
    933.23/84.32 (FA on) and Vulkan 726.81/68.06 — prefill +133% over stock SYCL's
    best, decode −2.9% vs stock SYCL's best decode. Their int8-DPAS prefill (patch
    0099) carries mean KL 0.00105 nats vs CPU reference [24].
  - A770 (historical): 2816.12 pp512 / 70.60 tg128 vs SYCL fp16 1457.24/73.66 [24].
  - The legacy Level Zero adapter was ~5% faster at decode on the B60 (85.96 t/s)
    than their OpenCL path — runtime choice is measurable even inside one project [24].
- Serving scale proof: B70 runs the 512-expert Qwen3.8-Flash-Next (180B class) at
  full 262,144-token context with an expert cache in host RAM — decode 53.8/34.9/24.6/
  15.9 tok/s at 4k/65k/131k/261k-token contexts, needle found at 104k [24]. The 24 GB
  B60 serves dense Qwen3.8-27B and Inkling 2 Mini [24].
- Design history worth keeping: their first design "wrote SYCL off as broken under
  the xe driver; that came from a note about runtimes older than the xe transition
  and was wrong" [24]; an OpenVINO engine existed until 0.8.0 and was retired
  (design preserved at tag `openvino-history`) [24]. They maintain DESIGN.md, a
  machine-readable llm.txt, and docs/concepts.md — a concept catalogue of Intel-Arc
  engine ideas by mechanism with measured effects and what was tried-but-not-adopted
  [24]. For MoE-beyond-VRAM they follow the Strata and FreeToken expert engines [24].

Value: the only published, mechanism-level evidence of XMX-saturated Qwen kernels on
Battlemage, the MTP-head serving pattern on Arc, and a ready patch series to study
(0099's int8-DPAS prefill is exactly the Phase 1 kind of work).

### 5.4 Cautionary ports

- **ninfer-gfx906** [6]: a ROCm port for aged MI50/MI60 that is closed; it works on
  one or two cards but runs **slower than llama.cpp** on that hardware, and its README
  explains why and links better options [6]. Lesson: a generic backend with
  ported-but-untuned kernels loses to the general engine — adaptation must be
  architectural, not cosmetic.
- **ninfer-vulkan**: a Vulkan fork of ninfer exists, described as bringing
  "high-performance single-GPU inference for selected model checkpoints on broader
  GPUs thanks to Vulkan" [5], with no published benchmark results found in this
  research. Vulkan on Battlemage generally trails SYCL on prefill (2.8× slower on B60
  in CArouter's testing [19]) though Mesa updates keep moving it [20], and per-model
  results disagree sharply enough that both backends must be measured on-target — one
  report measured Vulkan decode 53–67% faster than SYCL on gpt-oss-20b [29].
- Community demand is real: r/ROCm and r/LocalLLM threads asked exactly for
  "ninfer but for R9700s"/"for Intel Arc" [22][23].

## 6. Upstream ninfer: the reference behavior [1][2][30]

- Native C++20/CUDA engine; deliberately specialized: one GPU, one resident model,
  startup-fixed capacity of 1–8 active requests; v3 `.ninfer` artifacts carrying
  weights, configuration, tokenizer, chat template and component resources [1].
- Model coverage: Qwen3.6/3.8-27B dense, Qwen3.6-35B-A3B MoE, Qwen4-35B-A3B,
  Qwen3.8-Flash-Next, GLM-5.3-Flash, Inkling-2-Mini; text + vision + tools +
  constrained output + perplexity scoring [1].
- Performance machinery: CUDA Graph decode, chunked prefill, MTP speculative decoding
  (draft windows 1–5), DFlash2 (1–15, companion weights), shared-prefix caching with
  Device/Host State+KV retention tiers, FP8/NVFP4/groupwise-int/K8V4 storage formats,
  OpenAI + Anthropic APIs [1].
- Reference numbers on RTX 5090 (reported): Qwen3.8-27B NVFP4 MTP3 structured decode
  143.8–147.7 tok/s at C=1 rising to 766.6–922.2 at C=8; Qwen3.6-27B NVFP4 C8
  1,146.9 tok/s; Qwen4-35B-A3B with calibrated W4A4 NVFP4 experts + DFlash2 K=7
  scaling 1,288.6 tok/s C=1 → 9,197.5 tok/s C=32 at 79.3–92.1% acceptance [1].
- 16 GB feasibility is proven inside the ecosystem: ninfer-all (the consolidated
  multi-GPU fork line) runs Qwen3.8-27B IQ3_S at 241,664-token context on 16 GB cards
  using `--embedding-q4 --lm-head-q4`, and Qwen3.8-Flash-Next streams experts from
  host memory/disk on 8 GB cards [2]. A 27B-class target on the B50's 16 GB is thus
  realistic; the engine's job is tok/s and W, not fitting.
- Independent benchmark tracking of ninfer exists at llamaperf [30].

## 7. Engine strategy: the decision, and the evidence lean

Three viable bases, all with precedent:

| Option | Model | Precedent | Fastest to | Ceiling risk |
|---|---|---|---|---|
| A. Patched llama.cpp/ggml | own serving layer + Intel kernel patch series | arcint on B60/B70 [24] | working engine (weeks) | ggml runtime + upstream coupling cap perf/W tuning |
| B. ninfer fork + XPU backend | keep ninfer engine/artifacts/serving, replace backend | ninfer-xpu-intel-b70 [3], ninfer-amd [4] | feature parity | must close the 8–9× kernel/runtime overhead gap [3] |
| C. From-scratch SYCL/LZ engine | own scheduler, artifact, kernels, serving | nothing complete on Arc yet | nothing immediately | highest effort; every building block has partial precedent [3][10][16][24][25] |

Evidence lean (to be confirmed or overturned by the Phase 1 kernel lab, not before):

1. The B50 is bandwidth- and overhead-bound, not FLOP-bound: 170 INT8 TOPS against
   224 GB/s [7] means decode perf is won on bytes-moved-per-token and launch overhead,
   exactly where the B70 handoff measured its 8–9× loss [3] and where arcint's fused
   XMX kernels won +133% prefill [24].
2. Option A's decode numbers show the ggml/OpenCL path can match stock SYCL decode
   while multiplying prefill [24] — but arcint itself keeps a custom serving layer,
   i.e., even the "fast" route grows its own engine around llama.cpp.
3. Option C's pure-play advantages (graph capture across the whole decode step,
   W3/W4 custom formats tuned to INT8/INT4 DPAS without BDPAS constraints [25],
   MTP-native scheduling, 70 W power management) are precisely the ninfer differentiators
   [1] — and precisely what no Arc engine does today.
4. Therefore: run Phase 1 as a runtime-agnostic kernel lab; pick A/B/C at its exit on
   measured kernel + graph-capture results. Default hypothesis to falsify: **C's
   architecture on a SYCL/Level-Zero runtime, borrowing arcint's kernel mechanisms
   and the B70 handoff's runtime lessons, with ninfer's artifact/serving design as
   the feature spec.** Model target: Qwen3.8-27B at ~3–3.5 bpw (16 GB fit proven by
   [2][12]); secondary: Qwen3.6-35B-A3B MoE with USM host-expert streaming (arcint's
   B70 pattern [24]; A3B-active fits PCIe 5.0 x8 budgets [7]).

## 8. Risks and pitfalls (registry)

| # | Risk | Evidence | Mitigation |
|---|---|---|---|
| 1 | MXFP4/FP8-block formats are software on BMG (no BDPAS), spill registers | triton-xpu #5634 closed [25] | INT8/BF16 DPAS + INT4 dequant paths only |
| 2 | Driver/runtime version mismatch breaks SYCL builds on new archs | OVMS-vs-ad-hoc-B60 failure [20]; pinned stacks [24] | Pin oneAPI/LZ/compute-runtime/IGC; container with pinned stack [15][17] |
| 3 | LZ driver over-allocates past VRAM into system RAM (host OOM) | `GGML_SYCL_BMG_VRAM_CHECK` [10] | Explicit admission sizing; refuse-overflow policy |
| 4 | Level Zero friction in SYCL runtime (`UR_RESULT_ERROR_UNSUPPORTED_FEATURE` seen on B70 bring-up) | [3] | Phase 1 bake-off: LZ vs OpenCL vs raw LZ; keep OpenCL fallback |
| 5 | 16 GB ceiling: 27B needs ~3–3.5 bpw + lean KV | ninfer-all 16 GB tier [2]; B50 baseline 10.2 tok/s at Q3_K_M [12] | W3/W4 tiers, quantized KV (INT8/FP8-class), embedding/lm-head q4 tricks [2] |
| 6 | GDN hybrid complexity (48 GDN + 16 full-attn layers in Qwen3.8-27B) | [3] implements both; arcint ships GDN kernels [24]; vllm-xpu-kernels has GDN ops [16] | Reuse published kernel mechanisms; correctness tests per layer type |
| 7 | Host expert streaming bounded by PCIe 5.0 x8 (~31.5 GB/s) | [7][8]; USM needs `CONFIG_DRM_XE_GPUSVM` [10] | A3B-active only; aggressive expert caching like arcint [24] |
| 8 | Small-model decode already ~80% roofline on stock SYCL — no prize there | 46–48 vs ~59 tok/s ceiling [12] | Target 27B class + prefill + MTP, not 7B |
| 9 | Kernel/driver submission-path correctness fixes land late (xe ring barrier) | 9f83c94469ff, mainline v7.2 [24] | Track xe drm fixes in runtime pinning |
| 10 | IPEX-LLM gravity — old guides point at an archived project | [11][13] | Documented as dead end in §4.4 |

## 9. Verdict: make vs find

Nothing published today is simultaneously (a) Battlemage-XMX-adapted at the kernel
level, (b) ninfer-class in specialization (MTP-native, quant-tuned, serving-complete),
and (c) tuned for the 70 W 16 GB B50. arcint is closest on kernels but is
llama.cpp-shaped and B60/B70-targeted [24]; the ninfer-XPU handoff is ninfer-shaped
but 8–9× off on a much faster B70 [3]; vLLM-XPU and OVMS are capable general serving
stacks, not per-watt specialists [14][19][20]; the gfx906 port shows the failure mode
of cosmetic porting [6]. The niche is open — **build**, with Phase 1 gates deciding
the base (Option A/B/C, §7) on measured kernel and graph-capture evidence.

## Sources

[1] https://github.com/Neroued/ninfer — NInfer upstream README
[2] https://github.com/iamwavecut/ninfer-all — NInfer-all README
[3] https://github.com/jablyden77/ninfer-xpu-intel-b70 — NInfer-XPU Intel B70 port
[4] https://github.com/jmander11/ninfer-amd-r9700 — NInfer AMD R9700 port
[5] https://github.com/k-i-k-s/ninfer-vulkan — NInfer Vulkan fork
[6] https://github.com/JCraigWasTaken/ninfer-gfx906 — NInfer gfx906 port
[7] https://www.intel.com/content/www/us/en/products/sku/242615/intel-arc-pro-b50-graphics/specifications.html — Intel Arc Pro B50 specs
[8] https://www.intel.com/content/dam/www/central-libraries/us/en/documents/2026-03/datasheet-b50-gpu.pdf — B50 datasheet
[9] https://dgpu-docs.intel.com/overview/architecture/gpu-architecture.html — Intel Arc Pro B-series architecture
[10] https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md — llama.cpp SYCL backend docs
[11] https://hearthscale.com/blog/local-ai-intel-gpu — Hearthscale: local AI on Intel Arc
[12] https://tokatlas.github.io/hardware/arc-pro-b50 — Token Atlas: Arc Pro B50 records
[13] https://vorluxai.com/en/blog/llama-cpp-intel-arc-sycl-local-ai-on-a-budget-gpu-en — VorluxAI: llama.cpp Arc SYCL/Vulkan
[14] https://docs.vllm.ai/en/stable/models/hardware_supported_models/xpu — vLLM XPU supported hardware
[15] https://dgpu-docs.intel.com/getting-started/docker-setup-guide.html — Intel Xe docker+vLLM quickstart
[16] https://github.com/vllm-project/vllm-xpu-kernels — vllm-xpu-kernels
[17] https://hub.docker.com/r/intel/vllm — intel/vllm docker image
[18] https://www.phoronix.com/review/intel-arc-pro-b70-linux/2 — Phoronix Arc Pro B70 LLM/AI benchmarks
[19] https://carouter.ai/blog/qwen3-6-35b-a3b-on-two-intel-arc-pro-b60 — CArouter: 2x B60 Qwen3.6-35B-A3B
[20] https://localaifrontier.com/blog/openvino-beats-vulkan-on-arc-b60 — LocalAI Frontier: OpenVINO vs Vulkan B60
[21] https://github.com/ggml-org/llama.cpp/pull/22147 — llama.cpp Battlemage AOT PR
[22] https://www.reddit.com/r/ROCm/comments/1vsdfl6/ninfer_but_for_r9700s — r/ROCm ninfer-for-R9700 thread
[23] https://www.reddit.com/r/LocalLLM/comments/1w20026/arcint_a_ninferlike_inference_engine_for_intel — r/LocalLLM: arcint ninfer-like engine for Intel Arc
[24] https://github.com/marfrit/arcint — arcint repo
[25] https://github.com/intel/intel-xpu-backend-for-triton/issues/5634 — triton-xpu issue 5634: BMG DPAS/BDPAS
[26] https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/boost-matrix-multiplication-performance-with-intel.html — Intel XMX optimization guide
[27] https://www.hwcooling.net/en/batttlemage-details-of-intel-xe2-gpu-architecture-analysis — HWCooling Battlemage Xe2 analysis
[28] https://www.intel.com/content/www/us/en/developer/articles/technical/introduction-to-the-xe-hpg-architecture.html — Intel Xe-HPG architecture intro
[29] https://marvin.damschen.net/post/intel-arc-llama.cpp — Marvin Damschen: llama.cpp on Intel Arc
[30] https://llamaperf.com/engine/ninfer — llamaperf: NInfer benchmarks
[31] https://github.com/intel/intel-xpu-backend-for-triton — intel-xpu-backend-for-triton
