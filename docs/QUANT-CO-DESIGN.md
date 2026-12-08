# Quant-format co-design study — recommendation memo (DRAFT)

Status: **draft 2026-12-08T05:00Z** — qualitative findings final; per-role
production-kernel tables PENDING the instrumented rebuild
(deleg_aa9281b2 → `results/2026-12-08-tier-envelope/pathology-investigation/`).
Opened 2026-12-07 by the user's question: *"is there a world where this quant
of qwen4 isn't optimal for the hardware? should that be investigated?"*
Feeds: open decision #2 (weight format), Phase 2 converter design, Phase 3
INT4/INT3 tiers.

## TL;DR (answer so far)

Yes — and the axis is not the one the quant labels suggest. On this stack the
**bytes/token axis is nearly irrelevant (±8%)** while the **per-format
production-kernel maturity axis varies 10–40×**. The on-disk "higher-quality"
variant (VAL-APEX-MiniPlus-V3, IQ3_S/IQ3_XXS experts, ~3.45 bpw) decodes
**10–15× slower** than the lower-precision UD-IQ2_XXS variant (~2.65 bpw)
despite carrying only +8.3% per-token weight traffic — same architecture,
same shapes, same placement, same graph op counts, same kernel-path
selection. The pathology investigation eliminated every structural
explanation with stamped evidence; the residual explanation is
type-specific kernel implementation speed (verdict + exact per-role numbers
pending the instrumented rebuild).

Practical consequences (draft):
- **Stock-stack serving on B50 today:** the UD configuration (IQ2-family
  experts + Q4_K/Q8_0 dense roles) is the proven-fast configuration; IQ3-tier
  expert formats are a 10–15× decode tax on this stack regardless of their
  quality/size tradeoff.
- **arc-infer engine:** format choice should be driven by OUR kernel support
  matrix, not by GGUF quant labels. kernel-lab shows IQ3_S shapes are capable
  of 37.9–41.6 GB/s (17–19% of roofline) with our own kernels — i.e., with
  engine-native dequant-GEMM the tier choice is free again, and the quant
  decision becomes a pure bytes-vs-quality tradeoff.
- **Converter (Phase 2):** must emit UD-style split topology (body part +
  PLE-only part-2) with loader-exact `split.*` KV keys (types documented in
  the surgery reference); weight formats must ship with per-format production
  AND engine-kernel benchmarks.
- **Repack experiment (item c, IQ2→DP4A-friendly blocks): DEPRIORITIZE** —
  its premise (dequant dominance) was not confirmed: IQ2-family dequant tax
  is 0–12% (kernel-lab); the dominant term is kernel path/occupancy, which
  repacking does not address. Revisit only if the instrumented tables show
  dequant-bound roles.

## Evidence

### 1. Bytes axis (small)

docs/QWEN4-SEMANTICS.md (merged 2026-12-07): per-token active-weight traffic
UD-IQ2_XXS 1936.1 MiB vs VAL-APEX 2095.8 MiB = **+8.3%**. Expert top-8 =
6.44 MiB/layer (UD) vs ~10.8 MiB/layer (VAL, IQ3 family) — the tier difference
is real but second-order.

### 2. System-level tier envelope (campaigns 2026-12-07/08, stamped)

| tier | tg128 fa_on | tg128 fa_off | tg512@2k | pp512 | pp2048 | tok/J (tg arm) |
|---|---|---|---|---|---|---|
| UD-IQ2_XXS (SYCL) | 35.8 ± 0.9 | 30.1 | 33.5 ± 1.8 | 673.5 ± 7.1 | 789.4 ± 1.9 | ~0.96 |
| VAL-APEX IQ3 (SYCL) | 3.01 ± 0.46 | 3.00 ± 0.02 | 2.91 ± 0.05 | 515.6 ± 24.7 | 609.3 ± 11.5 | — |
| VAL-APEX (server path) | 0.50 t/s | — | — | — | — | — |

Prefill degrades mildly (1.2–1.4×); decode collapses (10–15×). Context-length
independent (tg128 ≈ tg512@2k) → not a KV/QSA-size effect.

### 3. Pathology investigation (summary — full record in
results/2026-12-08-tier-envelope/pathology-investigation/VAL-DECODE-PATHOLOGY.md)

Nine hypotheses tested; eliminated with stamped evidence: PLE placement via
`-ot`; host/disk streaming (majflt ~1/s, RSS 392 MB during decode); fused-op
CPU fallback (disabled in both models); GGUF file topology (UD-style re-split
surgery → 1.81 t/s, no recovery); weight placement/overflow (`-lv 4`:
identical CPU_Mapped footprints, VAL body fully device-resident); hparams
(36/39 `qwen4exp.*` KV identical); backend support/gating (runtime masks all
on; dispatch gates identical for IQ2/IQ3 families); op volume (debug-log
census: per-token op counts identical to 2 decimals; kernel-path selection
string counts identical); env-knob path selectors (5 knobs, all converge on
the same 1.08–1.30 t/s band). Single-role CPU-offload probes: every move
~2× slower — a COMMON graph-partition penalty (~700 ms/token even for 1-op
moves) swamps role signal; no >300 ms device pathology signature on output
q6_K / ssm_out q5_K / attn q5_K / shared q5_K / hc q8_0-plain.

**Remaining suspects (ranked):** #1 iq3_s/iq3_xxs expert `mul_mat_id`
(432 MB/token, 120 calls/token — the only hot role unique to VAL; ~1.4 GB/s
effective would exactly fit the observed 333–560 ms/token); #2 output.weight
q6_K [2048→248320] (335 MB); #3 ssm_out q5_K (166 MB); #4 hc q8_0-plain path
(189 MB). **Definitive attribution requires per-op device timing** — the
debug logs carry no durations; instrumented ggml-sycl rebuild delegated
(2026-12-08).

### 4. Kernel-lab rates (our harness, results/2026-12-07-gemv-roofline.md)

Achievable rates (B50, LZ backend): IQ3_S expert GEMV 37.9–41.6 GB/s
(16.9–18.6% of the 224 GB/s spec), IQ2_XXS gather 55–73 GB/s, Q6_K
projections 40.6, Q5_K ssm_out 79.0, best GEMV 159.8 (71.3%), d2d memcpy
310 GB/s (spec conservative). Dequant tax: IQ2 family 0–12%, Q5_K 18–21%,
Q6_K 27–36%. The gap between these harness rates and production's implied
rates IS the co-design target.

### 5. Production-kernel-rate matrix [PENDING — agent tables]

Per role × type × model: calls/token, ms/token (median/p95), implied GB/s.
This table answers "is format X optimal on hardware Y" per format instead of
per model, and becomes the converter's format-support matrix.

| role | UD type | UD ms/tok | UD GB/s | VAL type | VAL ms/tok | VAL GB/s |
|---|---|---|---|---|---|---|
| experts (mul_mat_id) | iq2_xxs/xxs | PENDING | | iq3_s/iq3_xxs | PENDING | |
| output.weight | q5_K | PENDING | | q6_K | PENDING | |
| qkv_gate (control) | q4_K | PENDING | | q4_K | PENDING | |
| ssm_out | q6_K | PENDING | | q5_K | PENDING | |
| attn q/k/v | q6_K | PENDING | | q5_K | PENDING | |
| hc_up | q4_K (DMMV q8_1) | PENDING | | q8_0 (plain) | PENDING | |
| shared experts | q8_0 | PENDING | | q5_K | PENDING | |

Note the built-in controls: qkv_gate q4_K is byte-identical in both models —
its production rate must match across them (sanity check on the whole table).

## Recommendations (to finalize with §5 numbers)

1. **Decision #2 (weight format), stock-stack interim:** serve UD-style IQ2
   configurations on B50 until engine kernels exist; treat IQ3-tier expert
   GGUFs as unusable on stock llama.cpp SYCL for decode-heavy workloads.
2. **Engine kernel priority list (from §5 when complete):** rank production
   rates by (ms/tok × role frequency); the top offenders are exactly the
   kernels arc-infer must own first. Pre-registered expectation: iq3-family
   expert mul_mat_id if the verdict confirms suspect #1.
3. **Converter requirements (proven this session):** split topology with
   PLE-only part-2 + exact `split.*` KV types (see skill reference
   gguf-split-surgery.md); PLE table lazy/CPU_Mapped by design (TENSOR_READ_
   LAZY is per-tensor — isolation is a layout requirement, not a perf fix,
   measured).
4. **Phase 3 INT4/INT3 tiers:** gate any new format on a production-kernel
   benchmark row in §5's table before adoption (the VAL lesson: format
   support ≠ format speed).
5. **Quality axis (open):** per-tier perplexity unmeasured (no eval harness
   on host); needed before a final bytes-vs-quality recommendation. Cheap
   path: wiki-text-8bit style eval on the two on-disk variants + one
   re-quantized IQ2_XXS of VAL's base if a checkpoint is available.

## Provenance

All numbers stamped: host gpu-host (B50, xe, oneAPI 2026.1, compute-
runtime 26.40.40196.15, LZ 1.34.0, llama.cpp b12992/0570c9701, kernel
7.0.0-44-generic). Raw evidence: results/2026-12-07-baseline/ (UD campaign),
results/2026-12-08-tier-envelope/ (VAL campaigns + pathology investigation),
results/2026-12-07-gemv-roofline.md (kernel-lab). Repo PRs #13–#18.
