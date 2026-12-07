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
- [~] Power measurement harness: **method verified 2026-12-07** — xe driver
      exposes per-rail energy counters (`hwmon0/energy1_input`=card 16.4 W idle,
      `energy2_input`=pkg 7.5 W idle, `power1_cap`=70 W); tok/J = tokens /
      (Δpkg-energy/1e6), prefill/decode windows separate. Remaining: clock-lock
      procedure via `intel_gpu_frequency` (untested under KVM) + first recorded
      tok/J number in a campaign. Methodology: docs/BASELINE.md.
- [ ] Model decision: **stalled by inventory change** — the plan's primary
      Qwen3.8-27B Arc-tuned MTP 3.2bpw GGUF was deleted from the host (see
      docs/BASELINE.md); disk now has 35 G free, so re-download fits. User is
      actively serving Qwen4-35B-A3B UD-IQ2_XXS (with MTP draft + PLE host
      offload patterns) on the B50. Decision pending: keep 27B as primary, or
      switch to Qwen4-35B-A3B, or carry both tiers.

**Exit:** B50 host accessible, incumbent engines installed, baseline numbers + power
draw recorded for: llama.cpp SYCL, llama.cpp Vulkan, vLLM-XPU (docker), OVMS, and
arcint-if-portable.

## Phase 1 — XMX kernel lab

Microbenchmarks on real silicon, all with versions pinned:

- [ ] Runtime selection bake-off: SYCL-over-Level-Zero vs SYCL/OpenCL vs raw Level Zero
      vs ggml-OpenCL-style paths. Known data points to reproduce/challenge: the B70
      ninfer handoff hit `UR_RESULT_ERROR_UNSUPPORTED_FEATURE` on LZ and shipped on
      OpenCL; arcint ships on OpenCL but reports the legacy LZ adapter ~5% faster on
      B60 decode. Decide the production runtime on evidence.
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
