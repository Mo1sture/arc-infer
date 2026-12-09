# kernel-expert-path — routed-expert GEMV/gather chain: gap census + RE + prototype (2026-12-09)

**Workstream**: engine-kernel backlog priority after router-fusion (DONE, +7.4%
verdict-grade tg128, PR #36 + quiet-campaign S2): the routed-expert
GEMV/gather chain — the dominant UD-IQ2_XXS decode weight path
(gate/up [2048→512]×256 experts top-8 IQ2_XXS + down [512→2048] IQ2_XS,
×41 layers, 120.9 MUL_MAT_ID calls/tok).
**Branch**: `feature/kernel-expert-path` (off master b069c81).
**Date**: 2026-12-09 · **Host**: ubuntuai@gpu-host (B50 KVM guest).

Status legend: MEASURED = tool-backed number with a committed evidence file ·
DERIVED = arithmetic from MEASURED inputs (formula shown) · UNMEASURED =
deferred, marked as such.

---

## 1. Gap census — where the production expert path actually stands

### 1.1 Production dispatch path (source RE, file:line)

Tree: host `~/llama.cpp_mainline` @ c0589dc8c (branch engine-op-router-fused;
the MUL_MAT_ID expert code is byte-identical to the 0570c9701 reference pin —
the 5 engine-op commits touch only the ROUTER_FUSED op). Drift note: the
brief's `~/llama.cpp` has moved on its own (now 46cbf0e95 "Merge b10796 into
the IQ1 narrow-grid carry", dirty ggml-sycl.cpp +4/-1 — user tree, untouched);
the engine tree of record is `~/llama.cpp_mainline`. The GGML_SYCL_OPTIME
patch is NOT applied in either working tree (preserved as stash@{0} in both +
`optime.diff` in this repo — re-application recipe: optime/FINDINGS.md §Repro).

Decode (B=1) expert GEMV chain, per MUL_MAT_ID node (ggml-sycl.cpp):

| step | file:line | what |
|---|---|---|
| entry | ggml-sycl.cpp:5779 `ggml_sycl_mul_mat_id` | ne12==1 (decode) → try fused MMVQ first (:5793-5797) |
| eligibility | :5634-5651 `mmvq_eligible` + :5654-5658 `should_use_mmvq` | f32 src1/dst, contiguous, ids i32 [8,1], type in MMVQ-id list |
| type gate | mmvq.cpp:2743-2772 `mul_mat_vec_q_id_supports_type` | **IQ2_XXS :2759, IQ2_XS :2760 = ELIGIBLE** → fused path TAKEN for UD decode |
| fused path | :5661-5717 `mmvq_fused` | (1) `quantize_row_q8_1_sycl` pre-kernel over the [2048] activation → (2) `ggml_sycl_mul_mat_vec_q_id` → `launch_mul_mat_vec_q_moe` |
| reorder | mmvq.cpp:2775-2787 reorder list | Q8_0/Q3_K/Q4_K/Q5_K/Q6_K/MXFP4 only — **IQ2 NOT reorder-eligible** (plain layout path) |
| kernel | mmvq.cpp:2665-2721 `mul_mat_vec_q_moe` + :2723-2741 launch | **1 warp per output row** (GGML_SYCL_MMV_Y=1, common.hpp:186); grid (1, n_experts_used=8, ceil(nrows/1)); block (1,1,WARP_SIZE); per-row: warps stride the row's `blocks_per_row` quant blocks, `vec_dot_*_q8_1_moe` int-style dots vs the pre-quantized activation, warp-xor reduce, lane0 writes |
| IQ2_XXS inst | mmvq.cpp:2869-2870 | `launch_mul_mat_vec_q_moe<QK_K, QI2_XXS/2, block_iq2_xxs, VDR_IQ2_XXS_Q8_1_MMVQ, vec_dot_iq2_xxs_q8_1_moe>` |
| device-sched | :5769-5777 + :5806+ grouped dequant-GEMM (fused-gemm.cpp, XMX paths) | **prefill-only**: requires `src1->ne[2] != 1` — decode never takes it |
| fallback | :5830+ per-expert loop | NOT taken for IQ2 decode (MMVQ eligible) |

Consequences: (a) every expert node = **2 device launches** (q8_1 quantize +
MMVQ kernel) → 120.9 calls/tok × 2 ≈ 242 launches/tok on the expert path
alone; (b) the production decode expert kernel is the MMVQ MoE kernel, NOT
the lab's gather pattern — the two are different implementations of the same
math (production: fp32 act → q8_1, int-style dot; lab: fp32-exact dequant
dot); (c) no second-order dispatch pathology class (contrast: router F32 GEMV
25× gap, bf16 ple_conv1d 1319× — both found+fixed/closed).

### 1.2 Per-op production timing (MEASURED — optime, 2026-12-08)

Source: `results/2026-12-08-tier-envelope/pathology-investigation/optime/agg_UD.csv`
(GGML_SYCL_OPTIME=1 serialized-drain instrument, UD tg128, 128 tok; method +
bias notes: optime/FINDINGS.md — per-op floor 20-80 µs, absolutes inflated
~1.2-2×, ratios robust).

| role | calls/tok | call_med µs | call_mean | p95 | min | tok_med ms/tok |
|---|---|---|---|---|---|---|
| ffn_gate_exps MUL_MAT_ID (iq2) | 40.31 | **140.0** | 227.0 | 342 | 66 | 6.669 |
| ffn_up_exps MUL_MAT_ID (iq2) | 40.31 | **88.0** | 116.5 | 245 | 53 | 4.361 |
| ffn_down_exps MUL_MAT_ID (iq2) | 40.31 | **97.0** | 123.7 | 212 | 62 | 4.422 |
| **expert role total** | 120.9 | — | — | — | — | **15.45** |

Context: UD serialized device total 136.1 ms/tok → expert role = 11.4% of the
serialized census (FINDINGS.md table: "experts 15.5 ms/tok, 1.23× vs VAL =
byte-traffic ratio, healthy"). The gate-vs-up asymmetry (140 vs 88 µs at
IDENTICAL shape/type/path) is unexplained — flagged, see §1.5 open items.

### 1.3 Lab same-shape rates (MEASURED — kernel-lab campaign 2026-12-07/08)

Source: results/2026-12-07-gemv-roofline.md (LZ selector, cold-DRAM rotating
working sets, event device time):

| shape | gatherB1 µs | GB/s | % of 224 roof |
|---|---|---|---|
| expert_gate_iq2xxs [2048,512]×256 | 39.17 | 55.2 | 24.7% |
| expert_up_iq2xxs | 39.27 | 55.1 | 24.6% |
| expert_down_iq2xs [512,2048]×256 | 33.23 | 73.0 | 32.6% |

Lab-implied role cost: (39.17+39.27+33.23) µs × 40.3125 = **4.51 ms/tok**
(the roofline doc's role table uses 5.02 ms/tok — same bytes at a uniform
55.2 GB/s; both cited, the per-shape sum is the conservative one).
Dequant tax on these formats: IQ2 family +0-12% (stream-vs-ceil, isolated
matrices; grid-lookup design ≈ dequant-free at bandwidth level) — dequant
math is NOT the primary limiter (roofline doc §Dequant cost).

### 1.4 Gap decomposition (DERIVED — arithmetic shown)

- Production serialized 15.45 ms/tok vs lab 4.51 ms/tok = **3.4× headline**.
- Serialized-floor discount: 120.9 calls × 20-80 µs floor = 2.4-9.7 ms/tok of
  the 15.45 is instrument floor (launch ~10-20 µs + 2 drain wakes ~20-80 µs,
  FINDINGS.md §Method). Discounting a mid floor (~50 µs/call = 6.0 ms/tok):
  production true device ≈ 9.4 ms/tok ≈ **2.1× lab**; at the 22 µs observed
  min: 12.8 ms/tok ≈ 2.8×. Honest range: **production expert device work is
  ~1.5-3× the lab gather rate at the same shape** — within the
  "serialized overhead + pre-kernel + kernel-efficiency" envelope.
- The lab kernel itself is at **24.6-32.6% of the 224 GB/s roofline**, while
  the same memory system demonstrably feeds 159.8 GB/s (f32 router GEMV,
  2 MB matrix) and 310 GB/s (d2d copy) — **2-4× kernel headroom on the
  expert role is the measured prize**: at 150 GB/s-class the role drops
  4.51 → ~1.7 ms/tok (DERIVED: 264 MiB / 150 GB/s × 1.048576 ≈ 1.85 ms;
  roofline-doc budget model: 5.02 → ~1.8 ms/tok ≈ **+3.2 ms/tok ≈ +11% of
  the 29.97 ms/tok decode budget ≈ +10-12% t/s class** IF realized end-to-end
  (lab rate → production translation is the open risk, §1.5).
- Share-of-budget honesty: the expert role is 264 MiB/tok = 13.8% of the
  1915.8 MiB/token traffic budget and 5.02/29.97 = 16.8% of the modeled
  decode time — **not the dominant role** (Q6_K projections 11.1 ms/tok +
  qkv_gate 3.6 + logits 4.2 are larger). It is the recorded backlog priority
  (post-router-fusion) AND the substrate for MTP fused draft-verify
  (4.73×/token down-projection amortization measured; F2 gate/up B=8 wall).

### 1.5 Census verdict + open items

**VERDICT: the expert path is healthy-but-far-from-roofline, and the gap IS
kernel-addressable.** No second-order pathology (the 25×/1319× classes are
absent — production runs 1.5-3× lab at same shape after floor discount, not
10-1000×). The measured headroom is the gather/MMVQ kernel rate itself:
55-73 GB/s lab vs 159.8/310 GB/s demonstrated memory-system capability.
Open items (UNMEASURED, tooling identified):
1. Production per-call device-time decomposition (q8_1 pre-kernel vs MMVQ
   kernel split) — needs finer instrumentation than the node-level optime
   guard, or a GGML_SYCL_DEBUG path census; the gate-vs-up 140-vs-88 µs
   asymmetry at identical shape is unexplained (candidates: DRAM page state
   after the router/topk-moe window, measurement-order effects).
2. Lab-rate → production-rate translation for any kernel fix (the lab gather
   kernel and the production MMVQ kernel are different implementations;
   integration requires patching mmvq.cpp's MoE kernel or emitting the new
   kernel for IQ2 types).
3. gatherB8 only +5% over gatherB1 (58.2 vs 55.2 GB/s at 8× threads/bytes)
   — constrains the hypothesis space (thread count alone is NOT the lever);
   the raw/ceil probes in §3 discriminate load-pattern vs compute limits.

---

## 2. Kernel-lab prototype (correctness first)

[SECTION-2-PLACEHOLDER]

---

## 3. Perf results + verdict

[SECTION-3-PLACEHOLDER]

---

## 4. Production integration

[SECTION-4-PLACEHOLDER]

---

## 5. Follow-ups (recorded, not silently skipped)

[SECTION-5-PLACEHOLDER]