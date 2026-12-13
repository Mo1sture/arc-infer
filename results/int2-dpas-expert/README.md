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

*(filled after the verdict-grade run)*

### A/B (verdict-grade, QUIET window)

| shape | ctrl v1b med (µs) | int2r32 | int2s4 | int2p128 |
|---|---|---|---|---|
| expert_gate_iq2xxs | _ | _ | _ | _ |
| expert_up_iq2xxs | _ | _ | _ | _ |
| expert_down_iq2xs | _ | _ | _ | _ |

### Repack fidelity (evidence)

| repack | max_rel | mean_rel |
|---|---|---|
| s2 (4-level, per-32) | _ | _ |
| s4 ({±1,±3,±5}, per-32 LS) | _ | _ |

## Verdict

*(pending)*

## Evidence

- `results/int2-dpas-expert/raw/` — driver logs, CSVs, probes, stack stamp.
- kernel-lab `src/gemv_bench.cpp` — `int2x` namespace (kernels) + repack helpers.
- `scripts/int2_lab_ab.sh` — A/B driver + pre-registered gates + parser.