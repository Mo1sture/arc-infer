# F-EP2 design — different-arithmetic production kernel for the MoE expert-role GEMV

**Status**: DESIGN OF RECORD (spec only — no implementation, no builds, no GPU work in
this lane). Branch `fe-p2/design-different-arithmetic` off master `9961f77`
(2026-12-10). Host RE read-only against `~/llama.cpp_stockpin` @ `0570c9701` (pin)
and `~/llama.cpp_mainline` @ `848682f12` (engine tree of record, carries F-EP1 +
item-3 MTP-DV + W2/W3); lab RE against the repo's `kernel-lab/` (source of record,
gemv_bench.cpp @ c907162 lineage).

**Goal**: capture the ceiling probe's measured headroom (+63.6-67.3% lab on the
expert role) as a production SYCL kernel for the ggml `MUL_MAT_ID` / MMVQ expert
path — the largest remaining kernel lever toward the ≥2× exit anchor. Context:
the just-merged all-on composite landed **44.43 t/s tg128 = +8.7% verdict-grade,
decision band BELOW-50 = "further kernel work needed"**
(results/campaign-allover/README.md §2.3-2.4, PR #61).

---

## 0. Plain-English summary

The model's "expert" layers read ~264 MiB of weights per generated token. A
diagnostic probe proved the GPU can stream those exact bytes **2-2.7× faster**
than the production kernel does — but only when the per-weight dequantization
math is removed (the probe does ~1 multiply-add per 2 bytes; production does
~3-6 ALU ops per weight). The prize (+63-67% on this role, worth ~+10-12%
end-to-end if everything converted perfectly) is therefore an **arithmetic
problem, not a memory problem**: find the cheapest *correct* math that approaches
the probe's rate.

This design specifies that arithmetic and its production home. The core finding
from source RE: **the tree already contains half the answer**. The IQ2_XS dot
product (down-projection) uses an integer trick the IQ2_XXS dot (gate/up) does
not — load each 8-byte grid entry once, flip signs with 2 XOR/add ops per 4
bytes (two's-complement), and accumulate 4 integer multiply-adds per
instruction. The IQ2_XXS path still does a per-weight shift-extract + int mul +
conditional-negate select chain. F-EP2-A completes the treatment for IQ2_XXS
(and hardens IQ2_XS): a precomputed sign-mask table, the XOR sign trick on
packed 32-bit halves, integer dot accumulation that is **overflow-proof by
construction** (the weight codebook is only {±8, ±25, ±43} — verified from the
verbatim ggml tables), and therefore **bitwise-exact** output vs today's
production (integer addition is order-free; the fp epilogue order is unchanged).
The same patch must sync the MTP draft-verify kernel, which duplicates the
arithmetic inline.

The honest caveats are load-bearing: (1) the tree's `dp4a` is **emulated** on
Level Zero (4 scalar int muls, dpct/helper.hpp:1859) — whether a *packed*
integer multiply exists in Xe2 hardware is the decisive open question, settled
by a stage-0 ISA probe + lab A/B, not assumed; (2) F-EP1's lab→production
conversion ran at ~50% of projection (+21-25% lab → +1.8% E2E), so the
expected band is **+3-8% composite t/s (44.4 → ~46-48), ceiling case +10-12%
(~49-50)** — F-EP2 alone does not cross the 50 band; the batch-serving regime
stays on the forward path; (3) XMX/DPAS is **rejected as the decode GEMV MAC
engine** by tile-utilization arithmetic (M or N = 1 real dimension → 1/8-1/16
utilization vs ≤2× DPAS rate uplift) — it stays a prefill/batch tool (the tree's
ESIMD grouped-GEMM precedent), and an ESIMD *vector*-arith probe is kept as a
stage-3 fallback only if measurement shows the MAC chain still dominates.

---

## 1. Scope + inputs

### 1.1 What F-EP2 is (recorded definition)

From results/kernel-expert-path/README.md §5 (the backlog entry this design
closes):

> **F-EP2 (P1, ceiling) — different-arithmetic expert dot** to close the
> residual 2.1-2.3× from full-dequant (~30-42% roof) to the demonstrated raw
> ceiling (141-142 gate/up, 213-218 down = 63-97% roof): int8/q8_1-style
> weight-side path (production MMVQ's own approach — first measure what the
> production int dot already achieves; lab int8 precedent on Q8_0: +5-9%) or
> ESIMD/XMX (F1 lineage). The ceiling numbers are the prize bound; UNMEASURED
> as a kernel.

And from results/kernel-fep1/README.md + docs/KERNEL-FUSION.md §12: F-EP1
(v3 bitwise-exact restructure, commit `3f185857e`) landed **+1.8% E2E
verdict-grade** (ctrl 40.93 → treat 41.68, drift 2.9%, 6/6 separation) +
tok/J 2.05→2.10 — sub-expectation vs the +3-4% 1:1 projection because the
production int path already captures part of the tax. **"F-EP2 (different-
arithmetic dot, lab ceiling +63.6-67.3% = 63-97% roof) is the recorded
upside bound."**

### 1.2 Measured inputs (all cited, none from memory)

| fact | value | source |
|---|---|---|
| ceiling probe v2kraw vs control | **+63.6/+63.8% gate, +63.6% up, +67.3/+67.0% down** (141.2/142.2, 141.2, 215.5/213.5 GB/s) | kernel-expert-path §3.1 verdict window 2026-12-09T21:03:50Z |
| down-shape raw ceiling | 217.6-223.8 GB/s = **97-100% of the 224 GB/s roofline** | kernel-expert-path §2.3; roofline doc |
| best full-dequant lab candidates | v2kv3 +20.9-24.2% (bit-exact), v2kv3b up to +25.5% (gate/up 65.1-67.2, down 89.2-94.6 GB/s vs ctrl 51.4-51.5/70.5) | kernel-expert-path §3.1 |
| v3b ≈ v2kceil on gate/up | 67.6 vs 67.0 — factored-scale form reached the no-per-weight-scale-mul ceiling; **remaining 2.1× = grid-table-load + FMA chain itself, "only a different arithmetic closes it"** | kernel-expert-path §2.3 reading 5 |
| dequant compute tax | 2.1× (gate/up), 2.7× (down): same loads, math on vs off | kernel-expert-path §2.3 reading 2 |
| production expert path health | 1.5-3× lab at same shape after the 20-80 µs/op serialized-floor discount; NO second-order pathology | kernel-expert-path §1.4 |
| expert role budget | 264 MiB/tok = 13.8% of the 1915.8 MiB/tok traffic budget; 5.02/29.97 ms = 16.8% of modeled decode time | roofline doc §budget; kernel-expert-path §1.4 |
| ceiling-capture projection | role 5.02 → ~1.7-1.85 ms/tok ≈ −3.1-3.3 ms ≈ 10-11% budget ≈ **+10-12% t/s class IF realized E2E** | kernel-expert-path §1.4/§3.2 |
| F-EP1 conversion ratio | +3-4% projected → +1.8% actual ≈ **~50% conversion** | kernel-fep1 record; KERNEL-FUSION §12 |
| composite standing | 44.43 t/s tg128 all-on, +8.7% verdict-grade, BELOW-50 band; forward path = "F-EP2-class different-arithmetic work and/or the batch-serving regime" | campaign-allover §2.3-2.4 |
| lab run-to-run variability | ±7% cross-run on absolutes; within-run drift ≤0.2%; **ratios same-window only** | kernel-expert-path §3.1 caveats |
| launch overhead | 12.3 µs/kernel (LZ); expert path pays 2 launches/node × 120.9 nodes/tok ≈ 242/tok | roofline doc probes; kernel-expert-path §1.1 |
| dispatch-reduction lever class | same-binary runtime-knob split +11.3% verdict-grade (legA3); W2 node-removal +4.66% quiet | campaign-allover §2.3; PR #59 amendment |
| degraded-window amplification | +15.7% contended → +4.66% quiet (≈3.4× class) — never stamp degraded as verdict | PR #59 / kernel-sparsefa-impl §9 |

### 1.3 Out of scope

- Prefill / B>1 grouped-GEMM paths (fused-gemm.cpp / fused-gemm-esimd.cpp —
  separate device-sched path; F-EP1 precedent deliberately left them out).
- IQ3_S / tier-A expert formats (extension candidate only, §4.6 — the
  quality-axis tier decision is separate; roofline rows exist: 37.9-42.8 GB/s).
- Weight-format change (the codebook IS the format; changing it is a quality
  decision, not a kernel one).
- MTP serving-posture question (legB1/B2 net-negative on all-on — product
  decision, campaign-allover §2.4) — but the MTP-DV *kernel sync* is in scope
  (§4.4) so B>1 verify never diverges from B=1 decode arithmetic.

---

## 2. RE part 1 — the production dispatch + arithmetic path (verified, file:line)

Trees verified identical for the MMVQ/MUL_MAT_ID expert code where noted
(IQ2_XS dot md5-identical stockpin↔mainline: `178d0a83…`; F-EP1 delta is
confined to `vec_dot_iq2_xxs_q8_1` + comments).

### 2.1 Decode (B=1) dispatch chain

| step | file:line (engine tree 848682f12) | what |
|---|---|---|
| entry | ggml-sycl.cpp:5799-5803 | `ne12 == 1` → try `ggml_sycl_mul_mat_id_mmvq_fused`; on miss falls to MTP-DV (:5811) then grouped/per-expert paths |
| eligibility | ggml-sycl.cpp:5638-5656 `ggml_sycl_mul_mat_id_mmvq_eligible` | f32 src1/dst, `ne12==1`, `ne10 % QK8_1 == 0`, contiguous src1, ids i32 `[n_ids, 1]` |
| type gate | ggml-sycl.cpp:5658-5662 → mmvq.cpp:2743-2772 `ggml_sycl_mul_mat_vec_q_id_supports_type` | **IQ2_XXS / IQ2_XS eligible** (plus Q4_0…IQ4_XS list) → fused path TAKEN for UD decode |
| fused path | ggml-sycl.cpp:5666-5717 `ggml_sycl_mul_mat_id_mmvq_fused` | (1) `quantize_row_q8_1_sycl` pre-kernel over the [K] activation → (2) `ggml_sycl_mul_mat_vec_q_id` → `launch_mul_mat_vec_q_moe` |
| reorder | mmvq.cpp:2775-2787 | reorder list = Q8_0/Q3_K/Q4_K/Q5_K/Q6_K/MXFP4 — **IQ2 NOT reorder-eligible** → plain-layout path (load-time cost zero; relevant to §4.5's rejected repack option) |
| kernel | mmvq.cpp:2665-2721 `mul_mat_vec_q_moe` + :2723-2741 launch | grid `(1, n_experts_used=8, ceil(nrows/GGML_SYCL_MMV_Y))`, block `(1, MMV_Y, WARP_SIZE)`, **1 warp per output row** (GGML_SYCL_MMV_Y=1, common.hpp:185-186); warps stride the row's `blocks_per_row` 32-weight sub-blocks calling `vec_dot_q_sycl(&x[ibx], &y[iby], iqs)`; lane-xor reduce; lane0 writes. Skipped slots (`i02 == -1`) zero the row in-kernel |
| pre-kernel | quantize.hpp:121-133 `quantize_row_q8_1_sycl` | separate `parallel_for` (ky × kx/QK8_1 blocks × WARP_SIZE) — **a second device launch per node**; fp32→q8_1 (int8 + per-32 fp16 scale) |
| inst sites | mmvq.cpp:2869-2875 | `launch_mul_mat_vec_q_moe<QK_K, QI2_XXS/…, block_iq2_xxs, VDR_IQ2_XXS_Q8_1_MMVQ, vec_dot_iq2_xxs_q8_1>` (+ IQ2_XS twin) |

Consequences (kernel-expert-path §1.1, re-verified): every expert node = 2
device launches → ~242 launches/tok on the expert path alone (~3 ms/tok of
12.3 µs launch tax, serialized-class); production decode kernel = the MMVQ MoE
kernel, a *different implementation* of the same math as the lab gather (prod:
fp32 act → q8_1, int-style dot; lab: fp32-exact dequant dot).

**bf16-gate lesson carried** (docs/QUANT-CO-DESIGN.md §6 / skill pitfalls):
dispatch eligibility ≠ kernel speed — the ple_conv1d bf16 class ran 1319×
off despite an "enabled" path, and format×shape-class dispatch gaps run
100×+. F-EP2 validation therefore requires a **dispatch census** (the new dot
is actually reached on production shapes) AND a rate measurement — never an
"eligible = won" claim (§7).

### 2.2 The two production dot arithmetics (the tax, precisely)

**IQ2_XXS (gate/up) — post-F-EP1** (vecdotq.hpp:1541-1573, engine tree):

```c
const uint64_t entry = iq2xxs_grid[aux8[l]];            // F-EP1: 1 load / 8 weights
const uint8_t  signs = ksigns_iq2xs[aux32 & 127];
for (int j = 0; j < 8; ++j) {
    const uint8_t gridj = (uint8_t)((entry >> (8 * j)) & 0xff);   // shift-extract ~2 ops
    sumi += q8[j] * gridj * (signs & kmask_iq2xs[j] ? -1 : 1);    // int mul + select ~3-4 ops
}
// per 32-group epilogue (scale factored — the v3b structure, already in-tree):
const float d = (float)bq2->d * (0.5f + aux32) * bq8_1[ib32].ds[0] * 0.25f;
return d * sumi;
```

Per-weight chain ≈ **5-6 ALU ops** (extract + int8×uint8 mul w/ conversions +
conditional-negate select + add) + 2 table loads per 8-weight subgroup.

**IQ2_XS (down)** (vecdotq.hpp:1596-1648, identical both trees):

```c
const uint64_t grid = iq2xs_grid[q2[l] & 511];         // 1 uint64 entry load
const uint32_t sign_bits = iq_sign_bits(q2[l] >> 9);
const uint32_t signs0 = iq_sign_mask(sign_bits);       // bit-spread → 0xFF bytes (bits * 0xff)
const int grid_l = ((uint32_t)grid ^ signs0) + (signs0 & 0x01010101);  // XOR two's-complement trick
sumi1 = dpct::dp4a(grid_l, *((const int *)q8 + 0), sumi1);             // 4-way int dot
sumi1 = dpct::dp4a(grid_h, *((const int *)q8 + 1), sumi1);
// dual accumulators sumi1/sumi2 for ILP; per-group epilogue:
return d * ((0.5f + ls1) * sumi1 + (0.5f + ls2) * sumi2);
```

**The crux (verified)**: `dpct::dp4a` on the SYCL/LZ path is **emulated** —
dpct/helper.hpp:1859-1869: `extract_and_sign_or_zero_extend4` (vec reinterpret
+ per-lane convert) + 4 scalar int32 muls + 3 adds. No hardware dot instruction
rides this path. Emulated cost ≈ 9-11 ops per 4 weights ≈ **2.5-3 ops/weight** —
the same class as IQ2_XXS's scalar chain. That is consistent with the measured
production picture: both formats pay ~3-6 ALU ops/weight, and the lab's
ceil/raw probes put exactly that chain at 2.1-2.7× over the raw ceiling.

### 2.3 The codebook structure (the design's structural lever)

From the verbatim ggml tables (kernel-lab/src/quant_tables.inc, extracted from
ggml-common.h @ 0570c9701 — byte ranges machine-checked):

- `iq2xxs_grid[256]`: uint64 entries; **every byte ∈ {8, 25, 43}** (3 values).
- `iq2xs_grid[512]`: same {8, 25, 43} range.
- `ksigns_iq2xs[128]`: 8-bit sign masks (one per 8-weight subgroup).
- Per 8-weight subgroup: 1 byte grid-index + 7 bits sign-index (from the block's
  aux words); per 32-weight group: 4 subgroups + a 4-bit scale (`0.5+s)*0.25`).
- Dequant value = `d · (0.5+s) · 0.25 · (±codebook_byte)` → signed weight values
  live in **{±8, ±25, ±43}** — int8-representable with 5× headroom.

Consequences used by the design: (a) the int8 dot class is exact for these
formats (no range compression); (b) **int32 accumulation is overflow-proof**
(§5.2) → a bitwise-exact production contract is available; (c) the codebook is
small (2 KB grid + 128 B signs + ≤512 B derived tables) → L1-resident constant
tables, so table-swap-for-ALU is free memory-wise.

---

## 3. RE part 2 — what the ceiling probe does differently, and why production doesn't

### 3.1 The probe's arithmetic (kernel-lab/src/gemv_bench.cpp:1051-1084, `expert_gather_v2k_raw_h`)

- Same v2k split-K distribution as the candidate arms (1 quant block per
  thread, block-major linear mapping → contiguous per-lane streams) and the
  same 2-byte load granularity — **identical memory traffic and addressing**.
- Inner loop, per 2 bytes: `a += (float)row16[w] * xk[(w * 2) & 255];` —
  **1 uint16 load + 1 FMA. Zero table loads, zero sign handling, zero scale
  chain, zero byte-extraction.** Trivial 4-way-split accumulate; explicitly
  "NOT a correctness variant — perf probe only" (:958).
- Result: 141-142 GB/s (gate/up, full coverage) / 213-224 GB/s (down, 95-100%
  roof) = the +63.6-67.3% prize.

### 3.2 The arithmetic delta, as an op budget (per 8-weight subgroup, IQ2_XXS class)

| path | per-weight chain | ops/subgroup (approx) | measured class |
|---|---|---|---|
| v2kraw (ceiling) | 1 load + 1 FMA per 2 B; no dequant | ~4-8 | 141-224 GB/s |
| lab v2kv3b (fp, factored) | extract(2) + byte→float cvt(1-2) + sign select(1) + FMA(1) | ~40 + factored epilogue | 65-95 GB/s |
| prod IQ2_XXS post-F-EP1 | extract(2) + int mul w/ cvt(2) + select-negate(1-2) + add(1) | ~40-48 | (prod rates: 1.5-3× lab serialized-class) |
| prod IQ2_XS (emulated dp4a) | XOR-pack(3 per 4 B) + emulated dp4a(9-11 per 4 w) | ~24-28 + sign spread | same class as above |
| **F-EP2-A target (§4.1)** | XOR-pack(3 per 4 B, table-spread signs) + dot4(≤4 per 8 w if packed; ≈9-11 emulated otherwise) | **~14-28 depending on ISA** | stage-0 decides |

The gap the probe exposes is **unpack cost**: every correct variant must turn
2-bit-indexed codebook entries into per-weight values; the probe skips that
entirely. F-EP2's question is how close a *correct* arithmetic can get — the
answer is bounded above by the probe and decided below by measurement (§4.2,
§7): sign amortization + table-swap + (if the ISA provides it) packed integer
MAC are the three compressible costs; the residual is format-inherent.

### 3.3 Why production doesn't already do it

1. **The IQ2_XXS dot never got the IQ2_XS treatment.** The XOR-sign + dot4
   structure exists in-tree (vecdotq.hpp:1596-1648) but only for IQ2_XS; the
   IQ2_XXS dot kept the scalar per-weight chain (F-EP1 added only the entry
   load, deliberately bitwise-exact-minimal — kernel-fep1 record). The two
   formats' dots evolved separately; no measurement forced convergence until
   now (the ceil/raw probes are what localized the tax to the chain).
2. **`dp4a` is emulated on LZ** (helper.hpp:1859) — so even the IQ2_XS path's
   "integer dot" does not ride a hardware dot instruction through the SPMD
   route; its win over the scalar chain is the sign-trick + ILP structure,
   worth ~2 ops/weight, not 4×. Whether Xe2 offers a packed int16/int8 MAC
   that icx/ESIMD can reach is **unmeasured** (the decisive stage-0 question).
3. **XMX/DPAS is a poor GEMV fit** (roofline-doc follow-up F1: "GEMV M=1 is a
   poor DPAS fit (tile_m ≥ 8)"; quantified in §4.5): the tree's ESIMD XMX
   f16-DPAS grouped GEMM (fused-gemm-esimd.cpp) serves the *prefill* B>1
   regime where M carries real rows. Decode GEMV has one real dimension
   orthogonal to K; DPAS tiles need ≥8.
4. **Historical dispatch-gap pattern** (bf16-gate class): fast-path chains in
   this backend gate on type lists and shape classes; a "different
   arithmetic" that isn't *dispatched* for the right format×shape class is
   worth zero — which is why F-EP2 stays inside the existing MMVQ dispatch
   (§4.3) instead of adding a new path that eligibility checks could miss.

---

## 4. The F-EP2 design

### 4.1 Arithmetic choice — F-EP2-A "int8 codebook dot" (primary)

Complete the production int-accum class (q8_1 activation × IQ2 weight — the
tree's own approach) with the three measured compressions:

1. **Entry loads (kept from F-EP1)**: 1 uint64 `iq2xxs_grid[idx]` load per
   8-weight subgroup (2 KB table, L1-resident). No change.
2. **Sign amortization via a precomputed expanded-sign table** (new):
   `ksigns_exp[128]` → per entry `{uint32 sm_lo, sm_hi}` where each byte lane
   is 0xFF where the sign bit is set (the `bits * 0xff` spread generalized to
   8 bits; the iq_sign_mask precedent, vecdotq.hpp:1526-1532). 256-512 B
   constant table, built once at kernel-module init (or a constexpr literal —
   the 128-entry table is small enough to generate at compile time from
   ksigns_iq2xs). Replaces the per-weight conditional-negate select AND the
   per-subgroup in-kernel bit-spread.
3. **XOR two's-complement pack** (in-tree precedent, IQ2_XS dot):
   `w_lo = (grid_lo ^ sm_lo) + (sm_lo & 0x01010101)` (same for hi) → each
   uint32 now holds 4 **signed int8** weight values ({±8,±25,±43} — §2.3
   bounds). 3 ops per 4 weights = 0.75 ops/weight for sign+pack, vs 1-2
   ops/weight for the select chain today.
4. **Integer dot accumulation**: 2 dot4-class ops per 8-weight subgroup
   (one per uint32 half) against the q8_1 int8 activations, int32 accumulator,
   **dual accumulators for ILP** (IQ2_XS precedent). The dot4 implementation
   is the stage-0 decision: (a) emulated-dp4a shape (portable, known cost),
   (b) `sycl::vec<int8_t,N>` packed form (compiler-packing bet — ISA-dumped),
   (c) ESIMD explicit packed int16/int8 mul-add **if** the stage-0 ISA probe
   shows the hardware op (§4.2-V2). Whatever wins the lab A/B ships.
5. **Epilogue (unchanged structure)**: per-32-group
   `acc += d · (0.5+s) · 0.25 · ds · sumi` in the current fixed fp order —
   the int side is exact and order-free (§5.2); keeping the fp epilogue
   byte-order-identical to today's dot is what makes the whole patch
   **bitwise-exact vs current production output**.

Activation side: unchanged (the existing q8_1 pre-kernel; int8 + per-32 fp16
scale). Optional stage-2 structural variant (pre-kernel fold, §4.6) removes
the second launch — measurement-gated, not part of the minimal patch.

**Expected class (honest)**: sign+pack compression alone takes the chain from
~5-6 to ~3.5-4.5 ops/weight in the emulated case (lab gain class ≈ the v3→v3b
step, +10-25% over the V0 replica — i.e. landing between v2kv3b's 65-95 GB/s
and the ceiling); **if** a packed int MAC exists in hardware (stage-0 ISA
probe), the MAC side drops ~4× and the 80-140 GB/s class on gate/up becomes
plausible. The band in §7 is set by the conservative case; the probe is what
could beat it.

### 4.2 Variant ladder + decision gates (stage-0 lab, all arms on the 3 production shapes)

| arm | what | gate |
|---|---|---|
| `gatherB1v0prodxxs` | V0 replica: post-F-EP1 IQ2_XXS dot structure, production q8_1 activation path (lab adds the quantize step mirroring quantize_row_q8_1_sycl semantics) | establishes the TRUE starting rate ("first measure what the production int dot already achieves" — F-EP2 record's own instruction) |
| `gatherB1v0prodxs` | V0 replica: IQ2_XS emulated-dp4a structure | same, for the down shape |
| `gatherB1v1a` | scalar int codebook dot (emulated-dot4 shape, §4.1) | bitwise-vs-reference gate (§5.1) + rate vs V0 |
| `gatherB1v1b` | `sycl::vec<int8_t,N>` packed variant | ISA-dump attached to the record (objdump of the built binary / ocloc IR) + same gates |
| `gatherB1v1c` | expanded-sign-table variant (§4.1.2) | A/B vs v1a (table-swap value) |
| `gatherB1v1d` | dual-accumulator ILP variant (IQ2_XS precedent) | A/B vs winner |
| `gatherB1v2esimd` (conditional) | ESIMD probe kernel: minimal int16/int8 packed mul-add microkernel + ISA dump — answers "does Xe2 have a reachable packed integer MAC" **without** committing to an ESIMD production kernel | go/no-go for stage-3 (§4.4); fused-gemm-esimd.cpp wiring precedent |
| anchors (existing) | `gatherB1v2kraw` (ceiling 141-224) + `gatherB1v2kv3b` (65-95) + control gatherB1 | band context, same window |

Decision rule (pre-registered): ship the highest-rate variant that passes the
correctness gates on all three shapes; if no V1 variant beats V0-replica by
≥+10% same-window, the ESIMD probe (v2) decides between stage-3 ESIMD and
closing F-EP2-A at the sign-trick level (record the negative — the ceiling
prize then stays unclaimed with a measured reason, and the batch-serving
lever carries the forward path per campaign-allover §2.4).

### 4.3 Kernel structure (production integration shape)

- **No new GGML_OP, no new dispatch path.** The dot swap lands inside
  `vec_dot_iq2_xxs_q8_1` (+ optionally `vec_dot_iq2_xs_q8_1`) — one function
  covering both IQ2_XXS GEMV call sites (MMVQ MoE decode + non-MoE GEMV), the
  F-EP1 precedent shape (1 commit, `3f185857e`). The MMVQ MoE kernel skeleton
  is untouched: grid `(1, 8, ceil(nrows))`, block `(1, 1, WARP_SIZE)`, 1 warp/
  row, lane-xor reduce, in-kernel skipped-slot zeroing.
- **LZ/XMX mapping constraints carried** (skill-pitfall + CMake-verified):
  - LZ rejects non-uniform work-groups → the existing nd_range padding + gid
    guards stay (the kernel already guards `row >= nrows`; any new thread
    mapping must pad to WG multiples — the lab's `pad_to` pattern,
    gemv_bench.cpp).
  - `sycl::selector` string ctor is dead on oneAPI 2026.1 → any new device
    selection uses `ext::oneapi::filter_selector` / the in-tree manual
    backend-enumeration pattern (the lab's selector bake-off precedent).
  - **USM-only kernel args** on the discrete GPU (host pointers fault —
    2026-12-07 incident; the MMVQ path already passes USM buffers; any new
    scratch comes from the compute pool — `ggml_sycl_pool_alloc` precedent,
    mtp-dv.cpp R4 note).
  - Sub-group size: WARP_SIZE per common.hpp (16 preferred on Intel GPU per
    the in-tree note; the MMVQ kernel's `reqd_sub_group_size(WARP_SIZE)` +
    xor-reduce masks stay as-is).
- **Env knob (recommended)**: `GGML_SYCL_FEP2=0/1` (default 1) selecting the
  dot variant at *launch* time (dispatch-level branch, not per-weight) —
  the GGML_SYCL_MTP_DV / GGML_ROUTER_FUSED / GGML_SYCL_TOP_K_MASK pattern.
  Value: same-binary A/B for the verdict campaign (legA3 class) + instant
  rollback. (F-EP1 shipped compile-time-only; the knob is cheap and the
  campaign precedent now favors it.)
- **Prefill untouched**: the device-sched grouped-dequant-GEMM path
  (ggml-sycl.cpp:5820+, requires `src1->ne[2] != 1`) and the ESIMD grouped
  GEMM keep their own dequant sites (F-EP1 scope note; dequantize.hpp /
  fused-gemm.cpp byte-pattern sites stay out).
- **MTP-DV sync is mandatory in the same patch** (§4.4).

### 4.4 MTP-DV sync (the hidden coupling)

mtp-dv.cpp:24-38 (header, verified): the B>1 fused draft-verify kernel
duplicates the B=1 MMVQ dot arithmetic inline — "the int-accum form with v3
weight-side entry-extract — the production B=1 MMVQ dot's arithmetic class …
int arithmetic is exact, so the scalar form is value-identical to the
production dp4a fold for IQ2_XS … group scale applied ONCE per group … fp
accumulation across groups in FIXED order". An F-EP2 dot change that misses
mtp-dv.cpp would silently diverge B=1 decode from B>1 verify arithmetic.
Design requirements:
1. Prefer a **shared inline helper** (the new codebook-dot body) called by
   both vecdotq.hpp and mtp-dv.cpp — single source of arithmetic truth.
2. If duplication is kept for build-structure reasons: same-commit twin
   patch + a verify-shape op-test gate (B>1, both GGML_SYCL_MTP_DV modes).
3. The MTP-DV kernel's fixed-order fp accumulation + no-atomics posture is
   preserved by the bitwise-exact int class (the int side introduces no new
   association; the fp epilogue order is unchanged).
4. Fallback unchanged: GGML_SYCL_MTP_DV=0 declines the fused path (item-3
   precedent) — F-EP2 adds no new failure mode there.
Context note (not a blocker): MTP is currently a net-negative *serving*
posture on the composite build (legB1 −4.7% / legB2 −11.5% verdict-grade,
campaign-allover §2.4) — the sync is for correctness-class hygiene, and the
B>1 kernel stays available if the product question flips back.

### 4.5 Rejected alternatives (recorded with reasons — the design's negative space)

| alternative | why rejected | evidence |
|---|---|---|
| **XMX/DPAS as the decode-GEMV MAC engine** (f16 or int8) | GEMV has 1 real dimension orthogonal to K: DPAS tiles need M≥8 AND the operand structure forces either M-padding (7/8-15/16 of the tile computes duplicate rows — all M rows would carry the *same* activation x, since the 8 experts share x but have *different* weights, and B is shared across M in a dpas) or N-padding (symmetric). Utilization 1/8-1/16 vs DPAS rate uplift ≤~2× over vector fp → net loss. The 8-experts-share-x structure does NOT create a valid M dimension (different B per expert). | roofline-doc F1 ("GEMV M=1 is a poor DPAS fit (tile_m ≥ 8)"); fused-gemm-esimd.cpp header (prefill grouped GEMM, MR=32 real rows, f16 dpas RC=8×16); utilization arithmetic above |
| **ESIMD XMX as primary F-EP2 vehicle** | Same utilization arithmetic for the MAC; ESIMD's value would be explicit *vector* arith for the unpack chain — unproven on Xe2 (no packed int MAC verified) → demoted to the stage-0 probe + conditional stage-3 (§4.2-v2), never the primary bet | §3.3.3; stage-0 gate |
| **Weight repack / reorder-eligibility for IQ2** (SoA layout like Q8_0/Q4_K get) | The load pattern is PROVEN not the limiter: v2kraw streams the identical 2-byte-load gather pattern at 97-100% roof with the math removed. Repack adds load-time cost + memory + a reorder pass for zero measured rate gain on this shape class. | kernel-expert-path §2.3 reading 1; roofline doc |
| **Dense int8/fp16 weight expansion at load time** | 4-8× the weight bytes (IQ2_XXS = 2.06 bpw); decode is weight-traffic-bound → 264 MiB/tok becomes 1-2 GiB/tok; at the demonstrated 141-224 GB/s raw ceiling the expanded formats still stream slower per *weight* than the codebook path. Bandwidth math kills it before any kernel question. | roofline-doc budget model (1915.8 MiB/tok; decode weight-traffic-bound) |
| **Sign folded into the activation** | Signs are per-weight (data-dependent, fixed at conversion); x is shared across 8 experts × all output rows — a per-weight sign cannot live in a shared activation. (The packed-XOR pack applies signs on the weight side precisely because of this.) | §2.3 structure |
| **Base-3 / masked-sum codebook decomposition** (Σ v·s·x via value-class accumulators) | {8,25,43} has no clean integer factorization (deltas 17/18, gcd 1); the masked-sum variant budgets ~70 ops/subgroup (3 masked dot4 passes + sign application) vs ~14-28 for §4.1 — strictly worse; recorded so the child does not re-derive it. | op-budget arithmetic (§3.2 table extended) |
| **fp32-FMA path with bit-trick byte→float** (OR-into-mantissa + sign-XOR on float bits) | Budgets ~4-5 ops/weight (OR + FADD-adjust + bitcast-XOR + FMA) — no better than the current chain; the fp class's inherent per-weight cvt is the wall the int class exists to bypass. v2kv3b's 65-95 GB/s is the measured ceiling of this class. | lab v3b measurements; op budget |

### 4.6 Stage-2 structural option (measurement-gated, separate PR): pre-kernel fold

The q8_1 pre-kernel is a second device launch per expert node (~121/tok ≈
1.5 ms/tok of 12.3 µs launch tax, serialized-class) + a global q8_1 buffer
round-trip. Option: quantize the activation **inside** the MMVQ kernel
(per-WG redundant quantize of the [K] fp32 activation into SLM/registers:
8 KB fp32 → 2 KB int8 + 64 scales; redundancy is L2-served — 4096 WG × 8 KB
= 32 MB L2 traffic/tok vs 264 MiB weight traffic — and the quantize ALU is
trivial against it), removing the launch + buffer. This is the
dispatch-reduction lever class that measured +11.3% (legA3) / +4.66% (W2) on
this host. Gates: lab A/B (launch-saved vs redundant-quantize cost on the 3
shapes), determinism check (fixed-order quantize → bitwise-stable; the
MTP-off contract must hold), census (launch count drop verified), and it must
NOT ship inside the minimal F-EP2 patch (scope discipline — F-EP1's lesson:
one arithmetic change per verdict).

---

## 5. Correctness plan

### 5.1 Lab gates (kernel-lab harness — the exact-dequant reference framework)

The harness's contract (22/22 + 16/16 precedent): kernel-vs-CPU-reference on
identical packed bytes, double accumulation; checks gate timing by
construction. New gates for F-EP2 arms:

1. **Exactness gate (new, strictest)**: a production-shape q8_1 reference arm
   — host-side double-precision reference of `Σ (±codebook_byte) · x8 ·
   (d·(0.5+s)·0.25·ds)` computed from the SAME packed bytes + the SAME
   quantized activation the lab arm uses (quantize step mirrors
   quantize_row_q8_1_sycl semantics: per-32 amax → fp16 scale → int8 rounds).
   V1 arms must match to the fp-epilogue noise class (~1e-7 rel; the
   re-association class documented for v3b, kernel-expert-path §2.2).
2. **Bitwise gate (the production contract)**: V1 arms bitwise-identical to
   each other where arithmetic order is identical (int accumulation is
   order-free given no overflow — §5.2 — so v1a/v1c/v1d must be
   bitwise-identical on the int side; the fp epilogue is fixed-order); and
   the shipped variant bitwise-identical to a scalar reference implementation
   of the same epilogue. Precedent: the v3/v2kv3 bitwise gates (2048/2048 +
   4096/4096, kernel-expert-path §2.2).
3. **Regression**: the 16 pre-existing checks re-run unchanged (the harness
   runs checks before timing by construction).
4. Deterministic K-family self-test (`--dbgK`) stays green.

### 5.2 The overflow proof (why the int class is bitwise-exact here)

- Weight values: |w| ≤ 43 (§2.3 codebook bound — machine-checked from the
  verbatim tables; this is format-specific and would NOT hold for, e.g.,
  Q4_K-class ranges — the proof is part of the contract, re-check if the
  design extends to other types).
- Activation values: q8_1 int8 lanes, |x8| ≤ 128 (q8_1 quantization range;
  bound stated at 128 for safety).
- Per dot4 (4 lanes): |Σ| ≤ 4 · 43 · 128 = 22,016. Per 32-weight group
  (8 dot4): ≤ 176,128. Per row, K=2048 (64 groups), even if ALL groups
  accumulated in one int32 (they don't — the epilogue is per-group fp):
  ≤ 11.3M ≪ 2^31−1. **No overflow is reachable at any production shape**
  (gate/up K=2048; down K=512 — smaller).
- Integer addition is associative and commutative → any accumulation order /
  grouping (scalar, dot4, packed, dual-accumulator) yields the identical
  int32 → the fp epilogue `d·(…)·sumi` in unchanged fixed order yields
  **bitwise-identical output to today's production dot**. This is the same
  argument class mtp-dv.cpp:25-27 already relies on ("int arithmetic is
  exact, so the scalar form is value-identical to the production dp4a fold").

### 5.3 Production gates (the engine-op / F-EP1 bar — all precedents exist)

1. **Op-level**: test-backend-ops MUL_MAT_ID parity on production shapes
   (40 instances × shapes, both backends where applicable), NMSE vs the
   5e-4 class (F-EP1 recorded 8.0e-5/8.9e-5) + **pre/post bitwise gate:
   160/160 sha256-identical output dumps = token-identical decode** (the
   F-EP1 gate pattern — expected to PASS bitwise by §5.2; a non-bitwise
   result would indicate an epilogue-order drift and is a fail, not a
   tolerance question).
2. **Filtered suite parity**: test-backend-ops full run vs the pre-patch
   baseline (F-EP1 precedent: 3670 OK / 0 FAIL with the proven pre-existing
   ADD(float)/bf16 tolerance classes annotated).
3. **PPL**: eval_harness.py compare vs reference (F-EP1: 1.1034 vs 1.1030,
   rel 0.00036, tol 0.02) — expect rel ≈ 0 given bitwise; any drift = red.
4. **MTP-DV verify-shape gate**: B>1 fused path, both GGML_SYCL_MTP_DV
   modes, op-test vs the B=1 path's arithmetic class (the §4.4 sync).
5. **Dispatch census**: GGML_SCHED_DEBUG=2 op census proving the new dot is
   reached on production decode shapes (the bf16-gate lesson — §2.1) +
   launch-count check if the stage-2 fold ships.
6. **Determinism posture**: the MTP-off contract must hold (bitwise-exact
   patch → strictly stronger than the F-EP1/MTP-DV precedents); MTP-on class
   per the PR #56 precedent (batched-verify fp not bitwise there — unchanged
   by this patch, but re-run the V-D check since the arithmetic moved).

---

## 6. Risk list (ranked; each with mitigation)

1. **No packed integer MAC on Xe2 SPMD** (emulated dp4a ≈ scalar — the
   helper.hpp:1859 finding makes this the default assumption until the ISA
   probe says otherwise). Consequence: V1 gains shrink to the sign-trick +
   table-swap class (~+10-25% over V0-replica in lab, not +60%).
   *Mitigation*: the band in §7 is set by the conservative case; the stage-0
   ISA probe (v1b dump + v2 ESIMD probe) is a pre-registered go/no-go, not
   post-hoc; stage-3 ESIMD is a recorded fallback; a measured negative still
   closes F-EP2-A honestly (the ceiling prize stays bounded by the probe).
2. **Lab→production conversion gap** (F-EP1: +21-25% lab → +1.8% E2E ≈ 50%
   conversion; production runs a different grid — 4096 warps × serial
   8-block stride vs the lab's 1-block/thread split-K; different occupancy,
   different DRAM page behavior). *Mitigation*: V0 replica arms anchor the
   starting point in the SAME lab window; the verdict is E2E-only (§7.2);
   the projection carries the ~50% conversion factor explicitly.
3. **MTP-DV sync miss** → B>1 verify diverges from B=1 arithmetic silently.
   *Mitigation*: shared inline helper preferred (§4.4.1); verify-shape gate
   (§5.3.4); GGML_SYCL_MTP_DV=0 fallback exists.
4. **Bitwise contract broken by compiler fp re-association** in the epilogue
   (the int side is exact; the risk is icx fusing/reordering the per-group
   fp epilogue differently than today's codegen). *Mitigation*: fixed-order
   epilogue is a spec requirement (§4.1.5); the 160/160 sha gate catches it
   pre-E2E; if codegen drifts, the fallback is the ~1e-7-rel class gate
   (v3b precedent) with the delta recorded — but bitwise is the target.
5. **oneAPI/build wiring for any ESIMD stage-3**: oneAPI 2026.2 AOT ignores
   `grf_size<256>` on ESIMD kernels → 1.7-3.9× slower than JIT (verified
   in-tree CMakeLists.txt:253-259 comment; workaround `-ze-opt-enable-auto-
   large-GRF-mode` in GGML_SYCL_AOT_BACKEND_OPTIONS); spir64_gen AOT +
   GGML_SYCL_XMX_AOT_SG=16 for bmg/xe2 (CMakeLists.txt:286-304);
   `selector` string ctor dead → filter_selector; LZ non-uniform WG → pad +
   guards; USM-only args (host-pointer fault class — the 2026-12-07 incident,
   wedge-recovery cost a host power cycle). *Mitigation*: every constraint
   is cited to in-tree code; stage-3 child brief carries them verbatim; the
   minimal F-EP2 patch (stage-1) touches NONE of the ESIMD wiring (SPMD only).
6. **Verdict-window risk** (shared N100 box; degraded-window amplification
   ~3.4× class — W2's +15.7%→+4.66% correction precedent; control drift
   gates). *Mitigation*: probe-gated quiet-window-only E2E (expert_ab.sh /
   fep1_perf_ab.sh pattern: sha256-1GB probes <7.0 s QUIET, control ≥15 t/s,
   drift ≤10%, parser dry-run against a committed smoke CSV before launch);
   never stamp degraded as verdict (rc=2 DEFERRED is a valid outcome).
7. **Dispatch-eligibility ≠ kernel-speed** (bf16-gate 1319× class): a dot
   that compiles but isn't reached (or is reached but slow for a
   format×shape-class reason) reads as a null result. *Mitigation*: census
   gate (§5.3.5) + same-window rate measurement of the replica arms; the
   design never claims "enabled = won".
8. **gate-vs-up asymmetry confound** (F-EP3 open: 140 vs 88 µs at identical
   shape/type/path, unexplained — kernel-expert-path §1.5): if the asymmetry
   is DRAM-page/measurement-order state rather than kernel structure, F-EP2
   gains will differ per shape for reasons the design can't predict.
   *Mitigation*: per-shape reporting (never a single blended number); the
   stage-1 E2E piggybacks the F-EP3 decomposition (optime re-apply recipe:
   optime/FINDINGS.md §Repro + stash@{0} in both host trees) to re-measure
   the asymmetry post-patch — F-EP2 and F-EP3 close together or F-EP3 stays
   open with fresh data.

---

## 7. Host-validation plan (for the implementation child)

### 7.1 Stage-0 lab validation (kernel-lab harness — no production risk)

```bash
# host (B50), oneAPI setvars with the set +u/-u guard:
cd ~/kernel-lab   # repo kernel-lab/ synced; new arms added to src/gemv_bench.cpp
cmake --build build -j3 --target gemv_bench        # icpx -fsycl -O3
# preflight discipline: run_lab.sh's trivial-kernel check (enumeration is NOT
# sufficient — the 2026-12-07 wedged-device incident); /tmp/sycl_min recreate
# after /tmp clears.
./build/gemv_bench --device level_zero:gpu:0 --dbgK            # self-test green
# F-EP2 A/B (probe-gated, expert_ab.sh pattern; parser dry-run rule:
# dry-run the gate logic against the last real log line before launch):
OUT=~/arc-infer-campaign/fe_p2_ab_<tag> REPSMS=400 bash ~/kernel-lab/expert_ab.sh
#   (expert_ab.sh extended with the V0/V1 arm set; mirrors=2, drift ≤10%,
#    quiet-probe gate <7.0 s, cross-pass direction disagreement >5 pp flagged)
```

Expected bands (stage-0, same-window ratios — the claim unit, ±7% absolute
variability class):
- V0 replicas: establish the production-class starting rate on the 3 shapes
  (expect ≈ the 51-74 GB/s control class — the lab's gatherB1/v2k band; the
  replicas' exact values ARE the new baseline, recorded).
- V1 winner: **≥ +10% over V0-replica on all three shapes = ship gate**;
  stretch class +25-45% (→ 85-135 GB/s gate/up, 110-160 down) if the packed
  MAC exists; ceiling anchor 141-224 GB/s (v2kraw, never beaten by a correct
  kernel — it skips the unpack entirely).
- Correctness: §5.1 gates all PASS (timing is gated on checks by construction).
- No-go path: if no V1 beats V0 by ≥+10%, run the v2 ESIMD ISA probe; if
  that's negative too, record the measured negative + close (band §7.3's
  lower edge becomes the verdict).

### 7.2 Stage-1/2 production validation (the verdict chain — F-EP1 pattern)

```bash
# build (engine tree, ccache path — fep1_build.sh / FINDINGS.md §Repro):
#   incremental build of the patched tree; ctrl snapshot = flat copy of the
#   pre-patch binary+libs (fep1_perf_ab.sh CTRL_DIR convention)
# op-level + bitwise + suite + PPL: §5.3 gates (fep1_verify_chain.sh pattern)
# E2E verdict-grade tg128 A-B-A (fep1_perf_ab.sh pattern):
TREE=~/llama.cpp_mainline TREAT_DIR=$TREE/build-sycl/bin \
  CTRL_DIR=~/arc-infer-fep2/control OUT=~/arc-infer-fep2/e2e \
  REPS=3 MIRRORS=2 bash scripts/fep1_perf_ab.sh
#   gates: every control ≥15 t/s AND control-drift ≤10% => VERDICT-GRADE;
#   quiet-window discipline (probe-gated; W2 amendment precedent: a degraded
#   window stamped "quiet" voids the verdict — rc=2 DEFERRED is valid);
#   tok/J = t/s / mean pkg W over the arm window (energy2 pkg rail, 1 Hz;
#   quiet-campaign collect_results.py convention) — F-EP1 recorded
#   2.05→2.10; expect a proportional move, recorded not assumed.
# census: GGML_SCHED_DEBUG=2 op census (new dot reached; launch count if the
#   stage-2 fold ships) + F-EP3 piggyback: optime re-apply, per-role re-measure
#   (does the 140-vs-88 gate-vs-up asymmetry persist post-patch?)
```

### 7.3 Expected production band (honest, with the conversion factor stated)

- **Prize bound** (lab ceiling, role-level): +63.6-67.3% expert-role rate →
  role 5.02 → ~1.7-1.85 ms/tok ≈ −3.1-3.3 ms ≈ 10-11% of the 29.97 ms budget
  ≈ **+10-12% composite t/s class IF 1:1 conversion** (kernel-expert-path
  §1.4/§3.2 arithmetic).
- **F-EP1 conversion precedent**: +3-4% projected → +1.8% actual (~50%).
- **F-EP2 expected band**: **composite +3-8% t/s (44.43 → ~45.7-48.0),
  ceiling case +10-12% (~49-50)** — applied to the campaign-allover composite
  baseline (the only same-era verdict-grade standing point). Role-level lab
  target that maps to this band: +25-45% over V0-replica (§7.1).
- **Band honesty**: F-EP2 alone does NOT cross the 50 band (the composite
  stays BELOW-50 in the expected case); the 50-60 and ≥85 exit-anchor classes
  need F-EP2-class work COMPOSED with the batch-serving regime (campaign-
  allover §2.4's own reading) — this design claims its share, not the exit.
- tok/J: expect a proportional move at similar pkg W (F-EP1 class: +2.3%);
  recorded per the energy convention, never extrapolated.

---

## 8. Staged build order for the implementation child

| stage | what | gate to proceed | est. shape |
|---|---|---|---|
| **S0** | kernel-lab: V0 replica arms (prodxxs/prodxs + lab q8_1 quantize step) + V1a-d arms + §5.1 gates + ISA dumps (v1b objdump/ocloc IR; v2 ESIMD int16/int8 mul-add probe) + probe-gated lab A/B (expert_ab.sh pattern) | V1 winner ≥+10% over V0 on all 3 shapes + all correctness gates PASS; else ESIMD-probe decision; else recorded negative + close | ~1 host day (no production risk) |
| **S1** | production minimal patch: vecdotq.hpp codebook dot (S0-selected variant) + `ksigns_exp` table + mtp-dv.cpp sync (§4.4) + GGML_SYCL_FEP2 knob + §5.3 gates 1-5 (op-level, bitwise 160/160, suite, PPL, MTP-DV verify-shape, census) | ALL PASS — bitwise is the target; a non-bitwise epilogue result = fix or explicit ~1e-7-class downgrade WITH the delta recorded | ~0.5-1 day |
| **S2** | E2E verdict: build + fep1_perf_ab.sh-pattern A-B-A (quiet-window-only) + tok/J + F-EP3 piggyback decomposition (gate-vs-up asymmetry re-measure) + verdict-grade record in results/fe-p2-design/ (this dir) + PLAN.md decision-log entry | verdict-grade per §7.2 gates; the record stamps window class honestly (rc=2 DEFERRED = valid outcome, retry on a quiet window) | ~0.5 day + window wait |
| **S3** (conditional) | ESIMD expert-dot kernel — ONLY if S0's v2 probe shows a reachable packed int MAC AND S1/S2 measurement shows the MAC chain still dominates (op-budget attribution from the S0 arm split) | separate PR; carries the §6.5 build constraints verbatim (AOT GRF, spir64_gen, XMX_AOT_SG, filter_selector, WG padding, USM) | deferred — not in the critical path |
| **S4** (optional, measurement-gated) | pre-kernel fold (§4.6) — separate PR; lab A/B + determinism + census gates first | launch-count reduction measured + determinism contract holds | deferred |

File-ownership note for the child: S0 touches kernel-lab/** + host ~/kernel-lab
(sync); S1 touches ggml-sycl/{vecdotq.hpp, mtp-dv.cpp, common.hpp(knob),
CMakeLists.txt(knob)} in the engine tree + the patch series repo-committed
(fep1_apply_patch.py / fep1_commit_msg.txt precedent); S2 writes
results/fe-p2-design/ + docs/PLAN.md decision-log (APPEND-only — parallel
children append at the same spot; on rebase keep BOTH entries chronologically).

---

## 9. Honest notes

- **This lane ran no GPU work and no builds** (design-only, per brief): every
  number cited is a prior measurement with its record + window stamp; every
  structural claim is source-verified against the two host trees (read-only)
  and the repo's kernel-lab source. The op-budget table (§3.2) is an
  ANALYTICAL budget (compiler-dependent), explicitly labeled as such — the
  stage-0 A/B is what converts it into a verdict.
- **The decisive question is unmeasured**: whether Xe2 offers a packed
  integer MAC reachable from SPMD SYCL or ESIMD. The design is built so the
  answer changes the *variant*, not the *structure* (dispatch shape,
  correctness contract, sync points, validation chain are variant-independent)
  — that is deliberate: the durable deliverable is the integration spec +
  the measured decision procedure.
- **F-EP1's conversion gap is the base rate**: ~50% of lab projection reached
  E2E. The §7.3 band applies that factor; a child that reports +10-12% E2E
  should be treated as a ceiling-case outcome requiring extra scrutiny
  (window class, conversion arithmetic), not as the expected result.
- **The gate-vs-up asymmetry (F-EP3) is open** and could make per-shape
  F-EP2 gains unequal for reasons outside the kernel (DRAM page state /
  measurement order). Per-shape reporting is mandatory; the S2 piggyback is
  the cheap way to learn whether it persists.
- **The ceiling probe is not a correctness variant** (gemv_bench.cpp:958) —
  the +63.6-67.3% is a PRIZE BOUND, never a target a correct kernel is
  promised to reach. The unpack cost is format-inherent; closing it fully
  would require a format change (quality axis), not a kernel change.
- **MTP context**: the B>1 sync is correctness hygiene; the serving-posture
  question (MTP net-negative on all-on, legB1/B2) is a separate product
  decision this design neither assumes nor re-opens.
- **Lab absolutes drift ±7% run-to-run** (kernel-expert-path §3.1); all
  F-EP2 claims must be same-window ratios with the window stamped, per the
  standing discipline.

## 10. Pointers

- Records: results/kernel-expert-path/README.md (census + probes + verdict) ·
  results/kernel-fep1/README.md + docs/KERNEL-FUSION.md §12 (F-EP1) ·
  results/2026-12-07-gemv-roofline.md (roofline + F1/F2/F5 follow-ups) ·
  results/campaign-allover/README.md §2-3 (composite standing) ·
  results/mtp-draft-verify-design/ + results/kernel-mtpdv-impl/ (item-3, the
  sync counterpart) · docs/QUANT-CO-DESIGN.md §6-7 (dispatch-gap class,
  headroom memo).
- Source (host, read-only): ~/llama.cpp_stockpin @ 0570c9701 +
  ~/llama.cpp_mainline @ 848682f12 — ggml/src/ggml-sycl/{ggml-sycl.cpp:5638-5830,
  mmvq.cpp:2660-2880, vecdotq.hpp:1526-1650, quantize.hpp:121-133,
  mtp-dv.cpp:1-60, dpct/helper.hpp:1840-1870, fused-gemm-esimd.cpp:1-60,
  CMakeLists.txt:248-305, common.hpp:185-186}.
- Lab: kernel-lab/src/gemv_bench.cpp (shape_registry :505; arms :1877-2011;
  v2kraw :1051; v3/v3b row kernels :195-360) + quant_common.h /
  quant_tables.inc (codebook bounds §2.3) + scripts/run_lab.sh +
  scripts/expert_ab.sh + scripts/fep1_perf_ab.sh (validation drivers).
