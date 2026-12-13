# Quant-format co-design study — recommendation memo

Status: **FINAL 2026-12-08** — root cause RESOLVED (per-op device timing:
bf16 GEMV dispatch gap on ple_conv1d — not quant-tier kernel immaturity) AND
recast **CONFIRMED end-to-end** (Round 6: tg128 0.97→6.82 t/s same-day =
7.0×, 84.5% of UD control; host degradation — 806 MHz vCPU cap + PLE mmap
refaults — depresses absolutes 2–4×, re-measure after recovery). Remaining
outbound: upstream bug-report filing — DONE 2026-12-10: ggml-org/llama.cpp issue #34322 (filed via fresh PAT at ~/.config/github_token; record + duplicate-scan in docs/UPSTREAM-BF16-GEMV-GATE.md). Host-recovery re-measure DONE
2026-12-08T07:28Z: host still degraded, CPU-side (idle UD tg 5.70, zero
majflt, 806.4 MHz cpuinfo, sha256 64 MB/s, ~54% CPU util) — investigation
doc Round 6 addendum; ratios stand, absolutes await the host fix.
Opened 2026-12-07 by the user: *"is there a world where this quant of qwen4
isn't optimal for the hardware? should that be investigated?"* Extended
2026-12-08 (user): *"if an off-the-shelf engine with a custom quant produced
with arc xmx hardware capability in mind would be the solution, rather than
building and maintaining an engine… how much faster can we get than the ~30
tps UD is getting?"* → §6, §7. Feeds: open decision #2 (weight format /
engine base), Phase 2 converter design, Phase 3 INT4/INT3 tiers.

## TL;DR (final shape)

The bytes/token axis is nearly irrelevant (±8.3% UD vs VAL). The 10–15×
decode gap was **not** tier-wide kernel immaturity — it was **one bf16 GEMV
dispatch gap**: `blk.1.ple_conv1d.weight` ([4,1,8192], 64 KB) runs 637
ms/token in VAL's bf16 form (83.9% of device time) vs 0.48 ms for UD's f16
twin of the identical shape — a **1319× dispatch pathology** because the
ggml-sycl GEMV fast-path chain (ggml-sycl.cpp:5256–5271) is gated on
`src0->type == GGML_TYPE_F16`; non-contiguous bf16 weights fall to a generic
per-element path. The iq3-family experts — the ranked suspect #1 — measure
**healthy** (19.0 vs 15.5 ms/tok = 1.23×, matching the +8.3% byte delta;
19–24 GB/s implied). VAL-minus-ple_conv1d ≈ UD's total: every other role
already runs at UD-class rates. A 4-byte type recast — **CONFIRMED**: tg128
0.97→6.82 t/s same-day (7.0×), 84.5% of UD control — restores VAL to
UD-class decode on the stock stack.

What survives as the real co-design finding: **format support ≠ format
speed** — dispatch coverage is shape-class-aware, and only per-op production
timing reveals it (six hours of byte-budget forensics ranked suspects by
bytes; the killer was a 64 KB latency bug, invisible to every bytes-ranked
test). The production-kernel-rate matrix (§5) is the tool that fixes this —
it is both the quant-vetting allowlist and the engine's kernel priority list.

## Evidence

### 1. Bytes axis (small) — docs/QWEN4-SEMANTICS.md

Per-token active-weight traffic: UD-IQ2_XXS 1936.1 MiB vs VAL-APEX 2095.8
MiB = **+8.3%**. Expert top-8: 6.44 MiB/layer (UD, iq2) vs ~10.8 MiB/layer
(VAL, iq3 family).

### 2. System-level tier envelope (stamped campaigns 2026-12-07/08)

| tier | tg128 fa_on | tg128 fa_off | tg512@2k | pp512 | pp2048 | tok/J |
|---|---|---|---|---|---|---|
| UD-IQ2_XXS (SYCL) | 35.8 ± 0.9 | 30.1 | 33.5 ± 1.8 | 673.5 ± 7.1 | 789.4 ± 1.9 | ~0.96 |
| VAL-APEX IQ3 (SYCL) | 3.01 ± 0.46 | 3.00 ± 0.02 | 2.91 ± 0.05 | 515.6 ± 24.7 | 609.3 ± 11.5 | — |
| VAL-APEX (server) | 0.50 t/s | — | — | — | — | — |

Context-length independent → not KV/QSA-size. (Host-state note: re-measures
on 2026-12-08 under the 806 MHz vCPU cap + PLE refault anomaly gave UD 8.06–
8.89 t/s and VAL 0.97 — both depressed 2–4×; ratios, not absolutes, are the
valid comparisons until the host recovers.)

### 3. Pathology investigation — RESOLVED (full record:
results/2026-12-08-tier-envelope/pathology-investigation/)

Nine structural hypotheses eliminated with stamped evidence (placement, IO,
fused-ops, file topology, hparams, backend gating, op volume, env knobs,
-op role probes — each test + verdict in VAL-DECODE-PATHOLOGY.md). The
missing measurement was per-op device time: GGML_SYCL_DEBUG census carries
no durations, and no GGML_PERF exists in this tree → **GGML_SYCL_OPTIME
instrumented rebuild** (per-node queue-drain timing, +73 lines, zero change
when unset; v1 empty-event bracketing failed — dpct default_queue events do
not order behind submitted kernels on oneAPI 2026.1 — preserved as evidence).
Verdict (optime/FINDINGS.md, high confidence on attribution):

- **Root cause: ple_conv1d bf16 GEMV, 637 ms/token median (n=129, every
  call ≥314 ms) = 83.9% of VAL device time.** UD f16 twin: 483 µs median.
  Mechanism: F16-only GEMV fast paths (mul_mat_vec_p021 / mul_mat_vec_nc /
  batched to_fp16_nc) miss bf16 src0 → generic per-element path for the
  non-contiguous [4,1,8192] shape. 637 ms ≈ 8192 × 78 µs.
- **Expert hypothesis REFUTED by direct measurement** (iq3 = 1.23× iq2,
  byte-proportional; 2.5% of device time).
- Secondary bf16 item: ssm_beta_alpha [2048,64] ×30 — same gate miss,
  spike-tail cost (mean 35.1 vs median 3.2 ms/tok).
- Controls pass: qkv_gate q4_K identical role matches within 1.1× (83 GB/s);
  output q6_K 148 GB/s healthy; VAL-minus-ple = 122.8 ms/tok ≈ UD 135.5.

### 4. Kernel-lab achievability (results/2026-12-07-gemv-roofline.md)

Our harness rates: IQ3_S expert GEMV 37.9–41.6 GB/s, IQ2 gather 55–73, best
GEMV 159.8 (71.3% of the 224 GB/s spec), d2d memcpy 310 GB/s (spec
conservative). Dequant tax: IQ2 family 0–12%, Q5_K 18–21%, Q6_K 27–36%.

### 5. Production-kernel-rate matrix (the co-design dataset — MEASURED)

Per-role steady-state medians, tg128, instrumented runs (full tables:
optime/agg_matrix.txt + agg_{VAL,UD}.{txt,csv}; method + bias notes:
optime/FINDINGS.md — serialized-drain timing adds a ~20–80 µs/op common-mode
floor; ratios robust, absolutes inflate ~1.2–2×):

| role | UD (type) | UD ms/tok | VAL (type) | VAL ms/tok | note |
|---|---|---|---|---|---|
| ple_conv1d | f16 | **0.48** | bf16 | **641.1** | ROOT CAUSE (1319×) |
| ple_value | bf16 | 0.14 | bf16 | 0.117 | bf16 fine at [2048,2048] |
| small-ops floor | — | 62.9 | — | 54.4 | common-mode timing floor |
| router ffn_gate_inp | f32 ×40.3 | 19.9 | f32 ×40.3 | 15.9 | largest steady non-pathology cost, BOTH models — co-design target (~5 GB/s: latency-bound small GEMVs) |
| experts mul_mat_id | iq2 ×120.9 | 15.5 | iq3 ×120.9 | 19.0 | 1.23× = byte-proportional, HEALTHY (19–24 GB/s) |
| hc_up | q4_K-DMMV ×80.6 | 9.1 | q8_0-plain | 5.4 | UD-side DMMV inversion (investigate) |
| hc_inject | q8_0 | 7.0 | q8_0 | 6.5 | ~1 |
| shared experts | q8_0 | 6.8 | q5_K | 6.2 | ~1 |
| qkv_gate | q4_K ×30.2 | 4.5 | q4_K | 5.0 | IDENTICAL control — passes (83 GB/s) |
| ssm_beta_alpha | q8_0 | 2.3 | bf16 | 3.2 med / 35.1 mean | secondary bf16 spikes |
| ssm_out | q6_K | 3.1 | q5_K | 2.9 | ~1 |
| attn q/k/v | q6_K | 2.7 | q5_K | 2.4 | ~1 |
| output.weight | q5_K | 1.7 | q6_K | 2.0 | 148–150 GB/s both, healthy |
| **TOTAL** | | **136.1** | | **763.9** | serialized scale |

Reading: the two big bandwidth roles (experts, qkv_gate) and the vocab GEMV
are healthy in production; the low-GB/s classes (router ~5, hc_up ~6–11,
small ops) are **latency/call-count bound** (100 µs-class per call × 40–120
calls/tok) → the engine's biggest non-pathology lever is FUSION/call-count
reduction, not bandwidth.

### 6. Strategic consideration (user-raised 2026-12-08): off-the-shelf engine + XMX-aware custom quant vs building an engine

**What this investigation proved about the off-the-shelf path:**
- The VAL disaster was ONE bug, not tier immaturity — a 4-byte model-side
  recast (CONFIRMED: 7.0× same-day) restores UD-class decode on stock
  llama.cpp. The iq3 tax is real but small (1.23×).
- A "custom quant with XMX capability in mind" is therefore viable **iff**
  quantization is vetted against dispatch coverage — i.e., against a
  production-kernel-rate matrix like §5. The vetting knowledge is the actual
  asset: it must be rebuilt per engine version (llama.cpp updates shift
  kernel behavior), which is ongoing tooling work on EITHER path.
- Landmine risk is real and was expensive to find: the bf16 gap cost a
  six-hour forensic campaign plus custom instrumentation to locate. Off-the-
  shelf users experience such gaps only as "slow model" mysteries; every new
  model×format combination can hide one.

**Where off-the-shelf caps (measured, not speculative):**
- Stock kernel rates: §5 shows production roles at 5–24 GB/s on latency-bound
  shapes and 19–83 on bandwidth-bound ones, vs harness-achievable 37–160 GB/s
  on the same shapes → 2–4× role-level headroom the stock stack does not
  take (§7).
- MTP speculation is net-negative on stock (12.7 vs 28.8 t/s despite 62.4%
  acceptance — draft forwards re-stream weights); the 4.3–4.7×/token fused
  amortization that fixes this is engine-side kernel work (kernel-lab F-line).
- Sparse-FA/QSA is off by default on SYCL (GGML_SYCL_SPARSE_FA=0): dense FA
  reads 2.7 GiB/token of KV at 140k ctx — the long-context wall is engine
  kernel work.
- Prefill/serving features (chunked prefill, prefix reuse) are outside
  llama-bench-class tuning.

**Middle path (what the evidence supports — input to decision #2):**
Option A-lean: patched llama.cpp as the engine base, with (1) the stock
stopgap shipped NOW (recast + format allowlist from §5-style vetting),
(2) upstreamable backend fixes (the bf16 F16-only-gate bug — a small patch
that also rescues stock serving for every bf16 artifact; good faith +
upstream relationship), (3) engine kernel work scoped to the measured
top-gap items (router/small-op fusion, expert-path maintenance, MTP fused
draft-verify, sparse FA). This keeps off-the-shelf as a supported fallback
and captures headroom incrementally, instead of a big-bank from-scratch bet
(Option C) or a fork-and-migrate (Option B).

**Verdict framing:** off-the-shelf + custom quant is a legitimate Phase-1.5
stopgap that reaches ~30–36 t/s class on vetted artifacts — but it caps
there. The engine case is the 3.7× roofline-class headroom (§7) + working
MTP + long-context viability + owning the dispatch surface where landmines
live. Nothing in the §5/§7 evidence base is wasted on either path.

### 7. Headroom: how much faster than ~30 t/s?

- **Roofline-class model: ~124 t/s decode = 3.7×** stock (kernel-lab:
  per-role budget 1915.8 MiB/tok × 250 GB/s-class kernels; harness already
  demonstrates 159.8 GB/s best GEMV = 71% of the 224 spec, and d2d at 310
  GB/s says the spec is conservative). NOT a measured build — a modeled
  ceiling from measured role rates.
- **Latency-bound fusion:** router + hc + small ops burn 30–45 ms/tok in
  100–350 µs-per-call GEMVs at 40–120 calls/tok (~5–11 GB/s effective).
  Call-count reduction/fusion is the largest non-pathology engine lever
  (§5 reading); realistic capture: tens of ms/tok → +20–40% class.
- **MTP done right:** fused multi-token expert reads amortize 4.3–4.7×/token
  at B=4–8 (measured); with 62.4% acceptance observed, a fused draft-verify
  turns speculation positive → effective multiplier on top of kernel gains
  for long/agentic outputs (order 1.5–2.5×, acceptance-dependent).
- **Long context:** sparse-FA/QSA removes the 2.7 GiB/token KV wall at 140k
  (stock dense-FA class) — keeps decode rates viable at depth where stock
  degrades.
- **Power:** decode is memory-bound; 3× t/s at similar package power ≈ 3×
  tok/J (stock 0.96–1.18 tok/J) — the user's KPI moves with the t/s work.
- **Staging:** (a) artifact-side stopgap → UD class on any vetted tier
  (~1.2× over UD, this week); (b) upstream bf16-gate fix (stock rescue);
  (c) engine kernels on top-gap roles → 60–90 t/s class; (d) fused MTP +
  sparse FA → 100+ t/s class at depth. Prefill is a separate track (stock
  673–789 t/s; engine = chunked + DPAS-tuned).
- Caveats: absolutes pending host-baseline recovery (today's 806 MHz cap +
  PLE refaults depress everything 2–4×); 124 t/s assumes 250 GB/s-class
  kernels across roles (best measured 159.8 — the model is aggressive at the
  margin); re-verify per role as kernels land.

## Recommendations (revised with root cause)

1. **Ship the stopgap:** vetted artifacts on stock — recast ple_conv1d-class
   bf16 GEMV weights to f16 (or ban bf16 for non-contiguous GEMV roles),
   watch ssm_beta_alpha-class spike tails; UD-class decode on tuned tiers
   CONFIRMED (tg 0.97→6.82 t/s same-day = 7.0×, 84.5% of UD control).
2. **Upstream the bug:** bf16 src0 misses the F16-only GEMV fast-path chain
   (ggml-sycl.cpp:5256–5271 class) — FILED 2026-12-10 as ggml-org/llama.cpp issue #34322
   (https://github.com/ggml-org/llama.cpp/issues/34322); rescues stock
   serving for all bf16 artifacts.
3. **Decision #2 input:** Option A-lean (§6 middle path) — stock stopgap +
   upstream fixes + scoped engine kernels; revisit B/C only if A-lean stalls.
4. **Converter requirements (proven):** split topology with PLE-only part-2
   + exact `split.*` KV types (skill ref gguf-split-surgery.md); PLE lazy
   CPU_Mapped by design.
5. **Phase 3 gating rule:** every new format ships a dispatch-coverage row
   in the rate-matrix format (shape-class-aware) before adoption — the VAL
   lesson generalized: format support ≠ format speed.
6. **Engine kernel priority (from §5):** router/small-op fusion first
   (30–45 ms/tok, both models), then expert-path maintenance, then MTP
   fused draft-verify + sparse FA.
7. **Quality axis (CLOSED 2026-12-12, PR #95):** the per-tier PPL ladder is
   measured (results/converter-quality-axis/tiers-extra/). The ladder is
   **NOT monotonic in bpw** — Q3_K (+1.10% Δ′ vs the same-window UD control,
   near parity, parity-gate PASS) beats BOTH IQ3_S (+3.25%, same 3.4375 bpw)
   AND Q4_K (+1.98% — dominated: worse quality AND bigger footprint, 19.26
   vs 15.18 GiB part-1). No tier beats UD. Product picks: **Q3_K = quality
   pick** (best near-parity tier that nearly fits the B50); **IQ2_XXS (T2R,
   +12.55%) = VRAM-fit pick** (only comfortable full-offload tier).

## Status addendum (2026-12-12)

This memo's §5 rate matrix and §7 staging remain the engine's priority map,
and both have since been acted on:

- **Optime discovery (PR #92, results/optime-discovery/)**: the 50
  previously-UNMEASURED role classes are resolved (31 device-measured + 19
  honest-stamped); dispatch-coverage vetting gate PASS. The §5 reading holds —
  production kernels run 5–24 GB/s on latency-bound shapes vs harness-achievable
  37–160 → the 2–4× role-level headroom is now mapped per class, and the
  remaining latency-bound classes are the fusion targets.
- **Fusion (PR #96, results/fusion-stage1/)**: stage 1 (shexp router gate row +
  indexer q/k merge) landed — window-stable (+contention win +2.6 to +19.4%)
  but GATE-FAIL at QUIET (+0.2% < +3%): the fusion lever is exhausted at quiet
  grade; the ~13 µs launch tax is hidden there.
- **Quality axis (PR #95)**: CLOSED — see recommendation #7 above.
- **Architectural rethink (docs/ARCHITECTURAL-RETHINK-20261212.md, PR #93/#94)**:
  the §7 staging is superseded as the planning frame by the staged-hybrid memo
  (fusion → MTP fused draft-verify → persistent kernel; prototype GO 1.81×/1.83×
  in-graph). The ~124 t/s roofline stays modelled; the evidence-backed
  single-stream target is 60–90 t/s (stage c), 100+ at depth (stage d).

## Provenance

Stamped: host gpu-host (B50, xe, oneAPI 2026.1, compute-runtime
26.40.40196.15, LZ 1.34.0, llama.cpp b12992/0570c9701, kernel 7.0.0-44).
Raw evidence: results/2026-12-07-baseline/, results/2026-12-08-tier-envelope/
(pathology investigation + optime/ per-op tables), results/2026-12-07-
gemv-roofline.md. Repo PRs #13–#19 + this memo's PR.
**Appended:** recast confirmation (Round 6, 2026-12-08T06:29Z — tg 0.97→
6.82 t/s same-day = 7.0×). **Pending:** none — host-recovery re-measure closed 2026-12-10; upstream bug-report FILED 2026-12-10 as ggml-org/llama.cpp#34322 (https://github.com/ggml-org/llama.cpp/issues/34322).
