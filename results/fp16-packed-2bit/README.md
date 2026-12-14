# fp16-packed-2bit — pack 8 2-bit values into one fp16 word; three compute routes

**Workstream**: fp16-packed 2-bit compute kernel (Battlemage XMX engine, Intel Arc Pro B50
in a KVM guest). The fp16-mingled approach: the 2-bit ternary weight is mingled with its
per-32 fp16 scale at unpack time, so the XMX DPAS runs **fp16 × fp16 → fp32 with no dequant
and no per-group rescale** (the scale rides in the weight operand). Precedent: PR #101
(INT2 DPAS — +78-131% kernel-level, the dispatch-bound lesson: E2E +0.73%).

**Branch**: `kernel/fp16-packed-2bit` (worktree `~/arc-infer-wt/fp16-2bit`,
off master `942aa97`). **Guest**: ubuntuai@gpu-host, kernel-lab + llama.cpp_mainline
(`fp16/packed-2bit` @ ec56d6506, base 3fd18f83e). **Model**: Qwen4-35B-A3B-UD-IQ2_XXS.
**Date**: 2026-12-14.

## The question

The INT2 DPAS lane (PR #101) packs the 2-bit codes straight to the Xe2 DPAS (int2×int8 →
int32 + per-32 rescale) — +78-131% kernel-level. The fp16-packed question: **pack 8 2-bit
values into one fp16 (16-bit) word** (the s2-repack layout already is that packing — value+1,
2-bit LSB-first, 8 B per 32-group = 4 fp16 words) and parallelize the compute three ways:

| route | compute | dequant? |
|---|---|---|
| (1) int2 DPAS | s2 codes → XMX int2×int8 → int32, per-32 rescale (the PR #101 precedent arm, re-measured same-window) | codebook-free, rescale per group |
| (2) ESIMD SIMD16 | per-k 2-bit field extraction → 2-bit signed → fp16 bits, mingled with the row's scale (fp32 product RNE'd to fp16 — bit-identical to one fp16 multiply; the 13-bit product is exact), widened to fp32, FMA-accumulated | no dequant, no DPAS |
| (3) fp16-mingled DPAS | same unpack + mingle to fp16 → the XMX fp16 VNNI layout [K/2][N][2] halves → fp16×fp16→fp32 DPAS, fp32 accumulator across the whole K | **no dequant, no per-group rescale** |

Falsifier: if the fp16-mingled route does NOT beat the int2 DPAS route at verdict grade,
record the honest negative (the ESIMD unpack + mingle + VNNI-build tax may offset the
fp16 DPAS advantage — the dispatch-bound lesson says kernel wins convert only partially).

## Design

- **Venue**: kernel-lab standalone ESIMD kernels (icpx -fsycl -O3), the three production
  expert shapes (gate/up [2048,512] IQ2_XXS ×8 experts, down [512,2048] IQ2_XS ×8),
  B=1 decode gather, same-window A/B vs the F-EP2 v1b baseline.
- **Weights**: the PR #101 s2 repack (per-32 best-fit 4-level {−2,−1,0,1} × fp16 scale) —
  already the 8-codes-per-fp16-word packing; all three routes read the same bytes
  (wb = 8×N×nb32×10 — 8 B codes + 2 B scale per 32 weights, identical accounting).
- **Activation**: the q8_1 mirror (per-32 int8 + ds). Route 2 consumes the mirror widened
  to fp32 (host-side, exact); route 3 the mirror RNE-rounded to fp16 (the DPAS A operand).
- **Route 2 kernel** (`fp16x::esimd_thread`): lane = output row (16 rows/tile); per 32-group
  the two k16 halves; per k position the 2-bit field extraction + the value mapping
  (arithmetically — no int→half conversion: fp16 bits of {0,+1,−2,−1} built from vp bits)
  + the scale mingle + the fp32 FMA. K-split SLM reduce (the int2x heuristic).
- **Route 3 kernel** (`fp16x::dpas_thread`): the B operand built in ESIMD in the VNNI
  layout [K/2][N][2] halves (k-pair interleaved: int32 kp*16+n = even-k bits | odd-k bits
  << 16); A = 8 token rows × 16 k fp16 (row 0 = the activation, rows 1..7 zero — B=1);
  `xmx::dpas<8, 8, float, float>` (SystolicDepth 8 × 2 fp16 ops/channel = 16 k — the
  fused-gemm-esimd pattern) accumulated across all K/16 halves in fp32 — no rescale.
- **Engine** (E2E): `GGML_SYCL_FP16M` knob (default OFF) — `fp16mix.hpp` (the route-3
  kernel, engine layout: in-place/compact codes + side scales + SoA q8_1 activation with
  the in-kernel qs×ds dequant to fp16), the repack shared with GGML_SYCL_INT2 (same codes
  + scales; FP16M takes precedence when both knobs are on). Same-binary A/B (the
  GGML_SYCL_FEP2 dispatch-level pattern).

## Lab A/B results (verdict-grade, QUIET window)

_RUN: `fp16_lab_ab_20261214T063115Z` — 2 mirrored passes × 3 shapes, 400ms reps,
probe pre EVERY (shape,pass). **Window: QUIET, verdict-grade** (probes 4.06-4.44s,
all ≤6.2s; 8/8 QUIET). **Correctness: 224 CHECK lines, 0 FAIL** — the fp16 kernels
exact vs the repack reference: esimd max_rel 3.3e-06, dpas max_rel 2.5e-07 (tol
1e-3·max_ref+1e-5). Stack: kernel 7.0.0-48-generic, compiler 2026.1.1, compute-runtime
26.40.40196.15, Level Zero 1.34.0, B50 (raw/…/stack.txt)._

### A/B (verdict-grade, QUIET window; med µs, +vs v1b control, GB/s in parens)

| shape | ctrl v1b | int2r32 (precedent) | fp16esimd | fp16dpas |
|---|---|---|---|---|
| expert_gate_iq2xxs | 24.27/23.33 (89.1/92.7) | **+128.4/+124.0%** (246.7/251.7) | −35.6/−37.4% (69.5/70.3) | −35.8/−41.8% (69.3/65.4) |
| expert_up_iq2xxs | 23.96/25.31 (90.3/85.4) | **+123.3/+133.7%** (244.3/242.0) | −29.7/−32.1% (77.0/70.3) | −39.9/−34.1% (65.7/68.2) |
| expert_down_iq2xs | 22.50/22.71 (107.8/106.8) | **+137.4/+150.6%** (276.6/289.3) | −37.6/−32.5% (72.7/77.9) | −35.3/−32.1% (75.3/78.4) |

Gates: **SHIP=YES** (int2r32 ≥ +10% all shapes both passes), **BEATS=YES**. The int2
DPAS precedent arm re-measures **+123-151%** in this window (the PR #101 +78-131% band,
stamped same-window). **Both fp16-mingled routes lose: −29.7% to −41.8% vs the v1b
control** (i.e. ~2.2-2.6× slower than int2r32) — every shape, both passes, consistent
direction. GB/s ~65-78 vs the control's 85-108 and int2r32's 242-289: the fp16 routes
are ESIMD-bound (per-k field extraction + value mapping + scale mingle + VNNI B-operand
build), not memory-bound — the same bytes as int2r32 read at ~⅓ the rate.

### Correctness (the investigation note)

The first campaign's CHECKs failed (max_rel ~1.0 → ~3.6): the kernels were exact all
along — the CHECK's split-K `ypart` buffer holds only the ks==0 slot (the SLM reduce
lands there) and reused freed memory whose stale slots 1..S−1 the reduce summed.
Verified digit-exact during the investigation: gathered scales (all lanes × all groups),
code dwords (all lanes × all 128 dwords), and all 16 K-split partial sums per row
(Σ partials = the double reference to 2e-5). Fix: zero-init the partial buffer (the
`stale-slot guard`). Post-fix: esimd max_rel 3.3e-06 / dpas 2.5e-07 — pure fp32-
accumulation noise vs the double reference.

## Verdict (kernel level)

**The fp16-mingled approach LOSES at kernel level — honest negative.** Packing 8 2-bit
values into one fp16 word is free (the s2 repack already is that packing), but the
compute paths pay it back: the ESIMD route's per-k extraction + mapping + mingle + FMA
and the DPAS route's ESIMD VNNI B-operand build (16 select-places per k16 half) are
ESIMD-bound at ~65-78 GB/s — below even the F-EP2 v1b codebook dequant control (85-108
GB/s), and ~2.2-2.6× below the int2 DPAS route (242-289 GB/s) that feeds codes straight
to the XMX with one DPAS per 32-group. The "no dequant" identity does not pay for the
unpack tax: int2 DPAS (codes → DPAS directly) stays the kernel-level winner, exactly as
PR #101 measured. The fp16-mingled DPAS's fp32 cross-K accumulation (no per-group
rescale) is real but costs more in operand construction than it saves.

**Conversion band (the dispatch-bound lesson):** the expert role is ~17% of decode
traffic; even int2r32's +123-151% converted to only +0.73% E2E (PR #102/int2-e2e).
The fp16 routes' −30-42% predicts a small NEGATIVE at E2E (the expert path slows
~1.4× on ~17% of traffic ≈ −5-6% ceiling, partially absorbed by the dispatch wall) —
the E2E A-B below measures it; the knob lands default-OFF either way.

## E2E tg128 (verdict-grade quiet)

_CAMPAIGN: `~/arc-infer-fp16m/e2e` (raw/e2e/ copy) — same-binary knob A-B
(GGML_SYCL_FP16M default OFF), 12-consecutive-QUIET acquisition, w0 anchor,
p0 baseline-match set + p128 steady set (flip gate), int2ref report-only arm.
**Window: QUIET, verdict-grade** (w0 anchor 44.56 ≥ 40 floor; all final arms
QUIET per arm_band_check; steady-ctrl drift 0.1%)._

### tg128 (t/s; mean, +vs ctrl)

| set | ctrl (FP16M=*** | treat (FP16M=*** | ratio | min-ctrl-excl | grade |
|---|---|---|---|---|---|
| p0 baseline-match (first-token lazy-repack incl.) | 43.28 (41.8/43.4/44.27/43.44/43.48) | 41.93 | **−3.1%** | −3.94% | VERDICT-GRADE |
| p128 steady (repack in pp; real decode) | 44.28 (44.3/44.26/44.28, drift 0.1%) | 42.70 | **−3.6%** | −3.60% | VERDICT-GRADE |
| int2ref (INT2=*** p0, report-only) | — | 43.55 (42.82/44.27) | — | — | reference |

**FLIP-GATE (steady set): ratio −3.58% < +3.0% FAIL; min-ctrl-exclusion −3.60%
< +3.0% FAIL; verdict-grade PASS; w0-anchor PASS → STAYS-OFF** (report-only;
parent/user decides). The knob lands default-OFF (same-binary, instant rollback).

### The conversion band, measured

The fp16-mingled routes lose −30-42% at kernel level but convert to only **−3.6%
E2E** (steady) — the expert role is ~17% of decode traffic and the dispatch wall
absorbs most of the kernel delta (modelled ceiling ~−5-6%; measured −3.6%,
direction consistent). Same lesson as PR #101/#102 (int2r32's +123-151% kernel →
+0.73% E2E): expert-GEMV kernel deltas convert only partially to the dispatch-bound E2E.

## Final verdict

**Kernel level: the fp16-mingled approach LOSES — honest negative.** Packing 8 2-bit
values into one fp16 word is free (the s2 repack already is that packing), but the
compute paths pay it back: ESIMD route per-k extraction + mapping + mingle + FMA and
DPAS route ESIMD VNNI B-operand build are ESIMD-bound at ~65-78 GB/s — below the F-EP2
v1b codebook control (85-108) and ~2.2-2.6× below the int2 DPAS route (242-289) that
feeds codes straight to the XMX. The "no dequant / no per-group rescale" identity does
not pay for the unpack tax. **E2E: −3.6% steady (verdict-grade) → STAYS-OFF.** The
knob (GGML_SYCL_FP16M, default OFF) lands same-binary; the INT2 DPAS route (PR #101)
stays the expert kernel of record. A clean negative: the dispatch-bound wall caps both
the int2 win (+0.73%) and the fp16 loss (−3.6%).

## Evidence

- `results/fp16-packed-2bit/raw/` — lab campaign logs/CSVs/probes + the E2E OUT tree.
- kernel-lab `src/gemv_bench.cpp` — `fp16x` namespace (routes 2+3) + the host arms.
- `scripts/fp16_lab_ab.sh` / `scripts/fp16m_e2e_ab.sh` — the A/B drivers + gates.
- `engine-patches-fp16m/` — the engine patch series (guest `fp16/packed-2bit` @ ec56d6506).
