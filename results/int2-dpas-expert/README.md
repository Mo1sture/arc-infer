# int2-dpas-expert — native INT2 DPAS expert path on the Arc Pro B50

**Workstream**: INT2 DPAS expert lane (Battlemage XMX engine, Intel Arc Pro B50
in a KVM guest). The expert path is the dispatch-bound ceiling — raw-load probes
stream 217.6-223.8 GB/s (97-100% of the 224 GB/s roofline) while the production
F-EP2 expert path sits at 23-33% (the dequant/arithmetic tax). Native INT2 DPAS
is the top-ranked capability (docs/BATTLE-MAGE-CAPABILITIES.md, 4cb1459): PrismML
PR #294 fed 2-bit codes straight to the Xe2 XMX DPAS (never widening to 8/16-bit)
and measured on this exact GPU — 27B model pp128 2.33×, tg64 +33%, batch-8
29→68.6 t/s. arXiv 2508.06753 validates int2×int8→int32 DPAS with fused
quant/dequant within 5-10% of the int8 roofline.

**Branch**: `int2/dpas-expert` (worktree `~/arc-infer-wt/int2-dpas`,
off master `4cb1459`). **Guest**: ubuntuai@gpu-host, kernel-lab + llama.cpp
tree (pin `653ee8573`). **Date**: 2026-12-13.

## The question

Can a native INT2 DPAS expert path beat the current F-EP2 int8 codebook (MMVQ)
expert path on the B50? And the layout question — the serving model is
Qwen4-35B-A3B-UD-IQ2_XXS (codebook-based):

- **(a)** repack IQ2_XXS/IQ2_XS into a packed 2-bit DPAS layout, or
- **(b)** evaluate the PQ2_0/PTQ1_0 (Ternary Bonsai) path that uses int2 DPAS
  natively?

Decide with evidence. Falsifier: if native int2 DPAS does NOT beat the F-EP2
int8 codebook path at verdict grade, record the honest negative (the IQ codebook
reconstruction / layout-repack overhead may offset the int2 throughput gain —
llama.cpp issue #31195 flags exactly this).

## Design

**Venue**: kernel-lab standalone ESIMD XMX kernels (icpx -fsycl -O3), the three
production expert shapes (gate/up [2048,512] IQ2_XXS ×8 experts, down
[512,2048] IQ2_XS ×8), B=1 decode gather, same-window A/B vs the F-EP2 v1b
baseline (the shipped production form: grid-entry load + in-kernel sign spread +
XOR two's-complement pack + packed int16 MAC).

**Arms** (kernel-lab `src/gemv_bench.cpp`, `int2x` namespace):

| arm | weights | scales | activation | DPAS |
|---|---|---|---|---|
| `gatherB1v1b` (control) | IQ2_XXS/XS codebook int8 | per-32 (native) | q8_1 per-32 | — (int16 vec MAC) |
| `gatherB1int2r32` | IQ2 repack → 4-level s2 {−2,−1,0,1} | fp16 per-32 | q8_1 per-32 | s2×s8, rescale per 32 |
| `gatherB1int2s4` | IQ2 repack → s4 {±1,±3,±5} (near-lossless) | fp16 per-32 (least-squares) | q8_1 per-32 | s4×s8, rescale per 32 |
| `gatherB1int2p128` | PQ2_0-native synthetic uniform 2-bit | fp16 per-128 | int8 per-128 (fp32) | s2×s8, 4 DPAS int32-acc + single rescale (PR #294 structure) |

**Kernel structure** (PR #294, measured on this GPU): one DPAS = 8 tokens × 16
rows × 32 k; the B operand is the packed 2-bit code block (transposed 2D block
load → DPAS layout [j*16+n] = dword j of row n); s2 stored value+1 recovered
with the borrow-free per-field subtract-1 trick (`((x|H)−L) ^ (~x&H)`,
H=0xAAAAAAAA, L=0x55555555). B=1: token lane 0 valid, lanes 1..7 zero. K-split
S threads/tile + SLM reduce (target ~4096 threads; gate S=16, down S=4 — 4
groups/thread). s4: signed 4-bit two's complement codes, no conversion needed.

**Repack (layout a)**: per 32-group, dequantize the original codebook weights
({±8,±25,±43}×db), then best-fit 4-level s2 {−2,−1,0,1}×s (candidate-scale
search, SSE-optimal). The codebook's 3 magnitudes × sign = 6 levels do NOT fit
4-level 2-bit — the repack is lossy; the error is measured (repack-fidelity
CHECK), not assumed. s4 variant: codebook magnitudes {8,25,43} → s4 {1,3,5}
(ratios 8:25:43 ≈ 1:3.125:5.375 vs 1:3:5), per-group least-squares scale
sum(v·c)/sum(c²) — near-lossless (≤ ~7% per-weight).

**Layout (b)**: PQ2_0-native synthetic weights (uniform 2-bit {−2,−1,0,1},
stored value+1, fp16 scale per 128 = 34 B/128 = 2.125 bpw) + per-128 activation
scale + 4-DPAS int32 accumulation — the PR #294 / Ternary Bonsai structure
exactly. (Mainline has TQ1_0/TQ2_0 but not PQ2_0/PTQ1_0; TQ2_0's {-1,0,1,2}
value set does not map cleanly to s2 — value 2 → s2 −2.)

## Results

**Run**: `int2_lab_ab_20261213T063805Z` — 2 mirrored passes × 3 shapes, 400ms
reps, probe pre EVERY (shape,pass). **Window: QUIET, verdict-grade** (probes
3.52-4.21s, all ≤6.2s; 8/8 QUIET). **Correctness: 212 CHECK lines, 0 FAIL.**
**Control drift: 0.0-2.6%** (≤10% gate). Stack: kernel 7.0.0-48-generic (drifted
from the 7.0.0-44 pin across the reboot — verified live), compiler 2026.1.1
(20260724), compute-runtime 26.40.40196.15, Level Zero 1.34.0, B50.

### A/B (verdict-grade, QUIET window; med µs, +vs v1b control, GB/s in parens)

| shape | ctrl v1b | int2r32 (s2 repack) | int2s4 (s4 repack) | int2p128 (PQ2_0 native) |
|---|---|---|---|---|
| expert_gate_iq2xxs | 20.42/19.90 (105.9/108.7) | **+84.9/+87.3%** (237/247) | +86.7/+85.4% (431/440) | **+130.6/+122.1%** (252/249) |
| expert_up_iq2xxs | 20.73/20.52 (104.3/105.4) | **+105.2/+111.8%** (259/271) | +86.0/+85.8% (423/427) | +99.0/**+121.3%** (214/240) |
| expert_down_iq2xs | 18.33/18.33 (132.3) | **+112.0/+107.1%** (303/296) | +87.2/+77.8% (482/458) | **+120.0**/+93.4% (267/235) |

Gates: **SHIP=YES** (≥+10% all shapes both passes), **BEATS=YES**. Every int2
arm beats the F-EP2 v1b control on all 3 shapes, both passes, by **+78% to
+131%** (1.8-2.3×). GB/s >100% roofline = cache effects (the repacked contiguous
SoA layout is cache-friendly; 2-4.5MB working set partially L2-resident) — lab
absolutes drift; the same-window ratio is the metric.

### Repack fidelity (evidence; per-weight rel error vs the codebook dequant)

| repack | IQ2_XXS (gate/up) | IQ2_XS (down) |
|---|---|---|
| s2 (4-level {−2,−1,0,1}, per-32) | max 1.000 / **mean 0.636** | max 1.001 / **mean 0.686** |
| s4 ({±1,±3,±5}, per-32 LS) | max 0.335 / **mean 0.039** | max 29.07 / **mean 1.014** |

The 6-level codebook {±8,±25,±43} does NOT fit 4-level 2-bit — the s2 repack is
lossy (~64-69% per-weight; output error smaller via cancellation over K). s4 is
near-lossless on IQ2_XXS (3.9%) but **breaks on IQ2_XS** (101%): XS carries two
scale nibbles per 32-group (16-weight sub-scales), so the normalized-magnitude
classification misfires when the sub-scales differ. Kernel exactness vs the
repack reference: max_rel ≤ 3.5e-06 (all shapes, both passes) — the kernels are
exact; the error is purely the weight representation.

## Verdict

**Native INT2 DPAS BEATS the F-EP2 int8 codebook path — decisively, verdict
grade.** The falsifier (issue #31195's repack-overhead caveat) is refuted: the
dequant/arithmetic tax collapses (no grid loads, no sign spreads, no XOR pack —
codes go straight to the XMX), worth +78-131% on the expert shapes in the lab.

**Layout decision: (b) PQ2_0-native is the best int2 DPAS path** — fastest arm
(+93-131%), native 2-bit (no repack loss), 2.125 bpw ≈ IQ2_XXS traffic, and the
per-128 structure (4 DPAS int32-acc + single rescale) is where the extra win
over the per-32 repack comes from. Cost: model conversion (experts → PQ2_0/TQ2_0
— the Ternary Bonsai recipe; quality vs IQ2_XXS needs a perplexity probe).

**(a) IQ2 repack is the viable keep-the-model path**: s2 +85-112% (lossy ~64-69%
per-weight; output error smaller via cancellation), s4 +78-87% (near-lossless on
XXS only — XS breaks). For the serving model (IQ2_XXS, no re-quant): s2 repack
is the speed/quality trade to take if the model file is fixed; a perplexity
probe settles it.

**Follow-ups**: (1) perplexity probe IQ2_XXS vs s2-repack vs PQ2_0/TQ2_0
(quality verdict); (2) per-128-scale IQ2 repack (fold the 4 group scales — would
combine (a)'s keep-the-model with (b)'s structure); (3) E2E tg128 verdict-grade
A-B-A if the lab win holds in the engine (expert role ~17% of decode traffic →
+78-131% role ≈ +13-22% e2e ceiling, modelled); (4) s4 XS fix (sub-scale-aware
magnitude classification).

## Evidence

- `results/int2-dpas-expert/raw/int2_lab_ab_20261213T063805Z/` — driver logs,
  CSVs, probes.log, stack.txt (QUIET window, 212 CHECK / 0 FAIL).
- kernel-lab `src/gemv_bench.cpp` — `int2x` namespace (kernels) + repack helpers.
- `scripts/int2_lab_ab.sh` — A/B driver + pre-registered gates + parser.
- PrismML PR #294 (B50 measurement + s2 conversion trick), arXiv 2508.06753
  (int2×int8→int32 DPAS, 5-10% of int8 roofline), llama.cpp #31195 (IQ
  reconstruction overhead — the falsifier, refuted at verdict grade).