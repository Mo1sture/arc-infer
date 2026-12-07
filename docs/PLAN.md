# arc-infer work plan

Phased plan for the Battlemage XMX-native engine. Exit criteria gate each phase;
the engine-base decision (Option A/B/C in RESEARCH.md §7) is made at the Phase 1 exit,
with kernel microbenchmark results in hand — not before.

Working agreements: feature branch per task, PR into `master`, push every commit,
verification by real execution (numbers recorded with config + driver/runtime versions).

## Phase 0 — Foundations (current)

- [x] Landscape research (docs/RESEARCH.md, 31+ cited sources).
- [x] Gain access to a B50 host (2026-12-05): `ubuntuai@gpu-host`, key auth,
      passwordless sudo. KVM guest, Ubuntu 26.04.1, kernel 7.0.0-44, xe driver;
      oneAPI 2026.1 + Level Zero 1.34 + compute-runtime 26.40; llama.cpp SYCL
      already built (pin b12992-1-g0570c9701); Qwen3.8-27B Arc-tuned MTP 3.2bpw
      GGUF on disk. Constraints: 3 vCPU, 9.1 GiB RAM, 8.4 G disk free.
      Full survey: docs/HOST.md.
- [x] Pin the software baseline (re-verified live 2026-12-07 after host reboot +
      `apt upgrade`; nothing drifted): oneAPI 2026.1 (icx 2026.1.1 b20260724),
      Level Zero SDK 1.34.0, compute-runtime 26.40.40196.15, llama.cpp SYCL pin
      b12992-1-g0570c9701. IGC ships in the compiler package; `xpu-smi` absent.
      Full table + stamping convention: docs/BASELINE.md.
- [x] Power measurement harness (closed 2026-12-07): xe driver exposes per-rail
      energy counters (`energy1_input`=card, `energy2_input`=pkg, `power1_cap`
      70 W); 1 Hz sampling per arm; first tok/J numbers recorded (clean decode
      windows: SYCL 0.960, Vulkan 1.179 tok/J pkg — results/2026-12-07-baseline.md).
      Clock locking: **negative result** — `intel_gpu_frequency` (i915-era) does
      not recognize xe-bound cards and xe exposes no freq sysfs nodes; baselines
      at dynamic clocks with variance recorded. Host-side clock control deferred
      to Phase 3. Methodology: docs/BASELINE.md.
- [x] Model decision (2026-12-07, user): **primary target = Qwen4-35B-A3B
      UD-IQ2_XXS** (on-disk; matches the user's active serving pattern — MTP
      draft + PLE host offload on the B50). The deleted Qwen3.8-27B Arc-tuned
      GGUF is not re-downloaded for now; re-opening stays cheap (35 G free).
- [x] First-campaign scope (2026-12-07, user): extended — llama.cpp SYCL
      baselines + on-host llama.cpp **Vulkan backend** build for comparison,
      with power/tok-J recording (sysfs energy counters, docs/BASELINE.md).
      Exclusive GPU windows approved by the user for the campaign.

**Exit:** B50 host accessible, incumbent engines installed, baseline numbers + power
draw recorded for: llama.cpp SYCL, llama.cpp Vulkan, vLLM-XPU (docker), OVMS, and
arcint-if-portable.

> **2026-12-07 status:** SYCL + Vulkan baselines recorded with power (results/
> 2026-12-07-baseline.md); vLLM-XPU and OVMS baselines **deferred** by the scope
> decision (extended = SYCL + Vulkan only; OVMS image stays local, vLLM would
> need HF model downloads). arcint not portable to B50 as-is. Phase 0 is
> considered complete-in-substance; Phase 1 kernel lab may start.

## Phase 1 — XMX kernel lab

Microbenchmarks on real silicon, all with versions pinned:

- [ ] Runtime selection bake-off: SYCL-over-Level-Zero vs SYCL/OpenCL vs raw Level Zero
      vs ggml-OpenCL-style paths. Known data points to reproduce/challenge: the B70
      ninfer handoff hit `UR_RESULT_ERROR_UNSUPPORTED_FEATURE` on LZ and shipped on
      OpenCL; arcint ships on OpenCL but reports the legacy LZ adapter ~5% faster on
      B60 decode. Decide the production runtime on evidence. First data point
      recorded 2026-12-07: SYCL vs Vulkan split on B50 — prefill SYCL +13–16%,
      short-ctx decode Vulkan +32% (+23% tok/J), 2k-ctx decode SYCL +38%
      (results/2026-12-07-baseline.md §Findings).
- [ ] GEMV/GEMM DPAS shapes for Qwen3.8-27B dims: INT8 DPAS, BF16/FP16 DPAS, INT4
      weight paths (DP4A / dequant-to-BF16), group scales (g64/g128) handling.
      No MXFP4 chasing: BMG has no native BDPAS (triton-xpu #5634, closed as
      "not worth the effort").
- [ ] XeTLA / oneDNN GPU GEMM evaluation vs hand-rolled DPAS kernels.
- [ ] Decode fusion prototypes: RMSNorm+proj, activation+proj, residual adds; measure
      kernel-launch overhead vs fused paths (the B70 handoff's diagnosed 8–9x gap).
- [ ] Graph capture: Level Zero command lists / SYCL graphs for the decode step
      (ninfer's CUDA-Graph analog); measure per-step launch savings.
- [ ] GDN (gated delta-net) chunked-state kernels + GQA attention kernels for the
      48 GDN + 16 full-attn hybrid layout; quantized KV (INT8/FP8-class) read paths.
- [ ] MTP draft-verify step prototype: amortized weight reads, acceptance-rate
      instrumentation.

**Exit:** chosen runtime + kernel set with measured tok/s/byte efficiency vs the
224 GB/s roofline, and a written decision: engine base = Option A (patched llama.cpp),
B (ninfer fork + XPU backend), or C (from-scratch SYCL/LZ engine).

## Phase 2 — Engine vertical slice

- [ ] Weight artifact + converter (HF → engine format; ninfer v3 artifact layout or
      GGUF-compatible, decided in Phase 1).
- [ ] Single-stream decode + chunked prefill for Qwen3.8-27B on B50, correctness-
      verified (perplexity vs reference), MTP drafting enabled.
- [ ] Serving layer: OpenAI-compatible API, streaming, prefix/exact-cache reuse,
      context tiers (device KV + host RAM/SSD state) — ninfer/arcint feature parity
      minus vision initially.
- [ ] Structured output / tool-call parsing parity check against ninfer behavior.

**Exit:** B50 serves Qwen3.8-27B at ≥ 2× the best incumbent decode tok/s at equal
quality, with MTP acceptance recorded, and a power-attributed tok/s/W number published
in-repo.

## Phase 3 — Optimize, productize, document

- [ ] Perf/W campaign: clock/power tuning, batch-vs-concurrency policy, prefill
      chunking, INT4/INT3 weight tiers, expert streaming for the MoE secondary target.
- [ ] Benchmark suite in-repo (methodology doc like ninfer's), regression gate per
      driver/runtime update.
- [ ] Docs: build/run guides, artifact conversion, tuning knobs, measured tables.
- [ ] Release packaging (binaries or container with pinned runtime stack).

## Open decisions (tracked)

1. Engine base A/B/C — deferred to Phase 1 exit by design.
2. Weight format: GGUF-compatible vs ninfer-v3-style vs custom packed.
3. Vision support: in or out of scope (ninfer has it; B50 16 GB makes it expensive).
4. Multi-card: B50 is slot-powered and PCIe5 x8 — pipeline-parallel two-card serving
   is a later option, not a Phase 2 requirement.

## Decision log

- **2026-12-07 — engine target model**: Qwen4-35B-A3B (UD-IQ2_XXS, 21.8 GiB /
  56.4 B params, 2.06 bpw) is the primary baseline target (user decision).
  Supersedes the original Qwen3.8-27B Arc-tuned primary — that GGUF was removed
  from the host during the user's Qwen4 serving experiments. Re-opening the 27B
  tier stays cheap (35 G disk free).
- **2026-12-07 — first campaign**: extended scope = llama.cpp SYCL baselines +
  on-host Vulkan backend build/comparison + per-phase power (tok/J) recording.
  User pre-approved exclusive GPU windows for the campaign.
- **2026-12-07 — Vulkan ICD verified**: Mesa 26.2.4 open-source driver enumerates
  "Intel(R) Arc Pro B50 Graphics (BMG G21)" as PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
  (Vulkan API 1.4.354) under the xe driver; llvmpipe also present (CPU fallback —
  must not be selected; device check recorded per run).
- **2026-12-07 — smoke result**: stock SYCL `-ngl 99 -fa 1` (no -ot/-lm/-lzm
  overrides) loads and benches UD-IQ2_XXS on the B50: pp128 441.0 t/s, tg32
  37.7 t/s (REPS=1). Build flags in effect: GGML_SYCL_DNNL / F16 / SUPPORT_XMX /
  GRAPH = yes. Stamped campaign numbers follow in results/.
