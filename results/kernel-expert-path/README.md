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

## 0. Plain-English summary (user-facing)

**What was asked:** find out where the production "expert" path of the model
(the part that picks 8 of 256 sub-networks per token and runs them — the
biggest chunk of decode weight traffic) actually stands against the memory
bandwidth the GPU can do, and if there is real headroom, build and measure a
faster kernel.

**What was found:**
1. **The production expert path has no second-order bug** — unlike the two
   pathologies found earlier (a router matmul running 25× too slow, a bf16
   conv running 1319× too slow). Production per-call times (88-140 µs,
   serialized instrument scale) are ~1.5-3× the lab's same-shape kernel after
   discounting the instrument's own ~20-80 µs per-op floor. It is simply,
   uniformly slow-ish: 23-33% of the 224 GB/s memory roofline.
2. **The old "memory-pattern-bound" explanation for that slowness was wrong.**
   New probe kernels (same memory accesses, dequant math removed) stream the
   exact same gather pattern at **217.6-223.8 GB/s = 97-100% of the documented
   roofline** on the down-projection shape, and 140-142 GB/s on gate/up with
   full GPU coverage. The memory pattern is fine. **The dequant arithmetic
   chain itself (per-weight table-byte loads + scale/FMA chain) is the tax** —
   it costs 2.1-2.7× on these shapes.
3. **A faster kernel was built and measured.** Two restructures: split-K
   distribution (1 quant block per thread, contiguous per-lane streams) and a
   dequant rewrite (single 8-byte table-entry load + register extracts;
   optional group-scale factoring). Best full-dequant candidates:
   **+20.9-24.2% (bit-exact-identical variant) to +25.5% (re-associated
   variant, ~1e-7 class) over the same-window baseline, on all three expert
   shapes, verdict-grade**: one quiet window (sha256 probes 5.34-5.45 s vs
   the 5.5-6.2 s quiet band), control drift 0.0-0.2%, two mirrored passes
   agreeing within 3.3 pp. Correctness: 16/16 harness checks PASS including
   bitwise-equality gates for the exact variant.
4. **What it's worth:** the expert role is ~17% of the decode traffic budget;
   a +21-25% role gain ≈ 0.9-1.3 ms/token of the ~30 ms/token budget ≈
   **+3-4% end-to-end t/s IF production converts the lab rate 1:1** (it runs
   a different kernel — conversion is the open risk). The ceiling probes say
   the prize is bigger (+63-67% lab, role → ~1.6 ms/tok ≈ ~10% budget) but
   needs different arithmetic (int8-style or XMX), not just restructuring.
5. **Production was NOT patched this run** (time-box clause: RE+lab consumed
   it). The integration design is pointer-complete (follow-up F-EP1: the
   tree's own IQ2_XS dot already uses the uint64-entry pattern the lab's
   IQ2_XXS path lacks — vecdotq.hpp:1590 vs :1555 — and the production MMVQ
   grid already has full CU coverage, so only the compute-structure fixes
   transfer, not the split-K distribution).

**Bottom line:** census verdict = healthy-but-far-from-roofline, gap is
kernel-addressable and partially captured (+21-25% lab, verdict-grade);
the backlog's "expert path" item advances to "integration pending"; the next
biggest measured prize stays MTP fused draft-verify (4.73×/token measured)
with its B=8 gate/up kernel wall now having a measured fix direction.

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

### 2.1 What was added (committed: kernel-lab/src/gemv_bench.cpp, c907162)

| arm | what it isolates |
|---|---|
| `gatherB1ceil` | baseline mapping, dequant arithmetic OFF (grid reads + 256 FMA/block remain) — stream/ceil pair extended to the gather shape |
| `gatherB1raw` | baseline mapping + identical 2-byte load granularity, ALL dequant math removed (trivial 4-way-split accumulate) — load-pattern ceiling at baseline coverage |
| `gatherB1v2k` | split-K restructure: RS row-splits (gate/up RS=8, down RS=2 → **1 quant block per thread**), block-major linear mapping (consecutive lanes → consecutive 66/74-B blocks), fp32 partials + split-K reduce (reduce kernel inside the rep bracket — honest production cost) |
| `gatherB1v2kceil` / `gatherB1v2kraw` | v2k distribution × ceil/raw math — the decisive "compute tax at FULL coverage" pair |
| `gatherB1v3` / `gatherB1v3b` | dequant restructure at baseline mapping: v3 = one uint64 grid-entry load + register byte-extracts (arithmetic order preserved); v3b = + group-scale factored out of the inner product (`acc += db*inner`) |
| `gatherB1v2kv3` / `gatherB1v2kv3b` | v2k distribution × v3/v3b blocks — the candidate kernels |

Design rationale (from the §1.5 hypothesis space): gatherB8's +5%-over-B=1
result had already ruled out thread count as the lever; the raw/ceil probes
discriminated load-pattern vs compute; v2k tests distribution+coverage;
v3/v3b test the compute structure the probes implicated.

### 2.2 Correctness — 16/16 PASS (host, 2026-12-09T21:00:48Z run, log committed)

Gates added this increment (all in the harness check section, run before any
timing — timing is gated on checks by construction):

| check | result | contract |
|---|---|---|
| `gather-v3[iq2xxs mini] bitwise` | **PASS** — 2048/2048 floats BIT-IDENTICAL to the baseline gather on identical packed bytes | v3 = exact-dequant-match (arithmetic order preserved; entry-extract is a pure load restructuring) |
| `gather-v2kv3[iq2xxs mini] bitwise` | **PASS** — 4096/4096 partials bitwise == v2k mode-0 | transitive: v3 blocks bitwise-identical under the split-K distribution |
| `gather-v3b[iq2xxs mini]` | PASS — max_abs 1.190e-04 / ref 6.727e+02 (rel 1.8e-7) | v3b re-associates accumulation (scale factored) → fp32-noise class; the engine-op record's FMA-contraction tolerance class (~1e-7 rel) |
| `gather-v2kv3b[iq2xxs mini]` | PASS — 5.009e-05 / 3.425e+02 (rel 1.5e-7) | same class under v2k distribution |
| 12 pre-existing checks (8 stream formats, int8, gather, v2k, fused) | all PASS, errors identical to the 2026-12-07 campaign record | no regression |

Tolerance note: the harness reference is the campaign's double-accumulation
CPU reference on identical packed bytes (the "exact-GGML-dequant reference
framework"); v3/v2kv3 meet the STRICTEST contract (bitwise); v3b/v2kv3b meet
the documented ~1e-7-rel re-association class. Weights dequantize to exactly
the same values in all modes; only accumulation grouping differs in v3b.

### 2.3 Ceiling-ladder findings (MEASURED — smoke window 21:00Z, reps-ms 150; verdict window follows §3)

LZ selector, cold-ish DRAM, event device time, same-window (all arms one run):

| shape | baseline | ceil | raw | v2k | v2kceil | v2kraw | v2kv3 | v2kv3b |
|---|---|---|---|---|---|---|---|---|
| gate GB/s | 51.5 | 59.0 | 78.3 | 58.0 | 67.0 | **140.3** | 64.3 | **67.6** |
| up GB/s | 51.1 | 58.3 | 78.3 | 58.2 | 65.5 | **142.2** | 64.1 | **64.9** |
| down GB/s | 73.7 | 70.8 | **217.6** | 76.3 | 82.3 | **223.8** | **91.6** | **90.9** |
| roof % (best cand) | 23 | 26 | 35 | 26 | 30 | 63 | 29 | **30** |
| down roof % raw | — | — | **97.1** | — | — | **99.9** | — | — |

Readings (each number = same-window ratio to the same-window baseline):
1. **The gather LOAD PATTERN is not the limiter.** With dequant math removed,
   the identical 2-byte-load pattern streams at 78.3 GB/s (baseline coverage,
   32/128 CUs busy) → 140.3-142.2 GB/s (full coverage, gate/up) → **217.6-
   223.8 GB/s = 97-100% of the 224 GB/s documented roofline** (down). This
   CORRECTS the 2026-12-07 campaign's "memory-pattern/occupancy-bound" reading
   for the gather shape: that inference came from isolated-matrix stream rates
   (28-34 GB/s, latency-bound small matrices) + B1-vs-B8 comparisons; the
   ceil/raw probes separate the variables directly.
2. **The dequant COMPUTE structure is the tax.** Same loads, math on:
   - gate/up: 140.3 (raw@v2k) → 67.0 (ceil@v2k) → 51.5-55.2 (full baseline)
     = the grid-byte-load + per-weight-FMA chain alone costs ~2.1×; sign/scale
     arithmetic a further ~1.2-1.3×.
   - down: 223.8 → 82.3 → 73.7-75.1 = compute chain ~2.7×.
3. **Coverage matters only without the compute tax**: baseline-mapping raw
   (32 WGs) 78.3 vs v2k-mapping raw (256 WGs) 140.3 on gate — but full-dequant
   v2k (58.0) ≈ baseline full-dequant (51.5-55.2): at full dequant, extra
   coverage buys ~+5-13%, while the restructured dequant (v3b) buys +21-31%.
4. **v3 alone at baseline mapping is ~neutral-to-negative on gate/up**
   (53.0 vs 51.5-55.2 — the compiler already coalesces the 8 byte-loads;
   shift-extract ALU costs what the loads saved) but **positive on down**
   (84.0 vs 73.7, +14%) and **strongly positive under v2k distribution**
   (v2kv3 64.3 vs v2k 58.0 = +11%; v2kv3b 67.6 = +17% over v2k). The two
   restructures synergize: short per-thread chains (v2k) hide the extract ALU
   that long chains (baseline) expose.
5. **v3b ≈ v2kceil on gate/up** (67.6 vs 67.0) — the factored-scale form has
   reached the "no per-weight scale-mul" ceiling; the remaining 2.1× gap to
   v2kraw is the grid-table-load + FMA chain itself, which only a different
   arithmetic closes (int8/q8_1 path — production MMVQ's own approach — or
   ESIMD/XMX; recorded as follow-ups with the numbers attached).

Best full-dequant candidates (verdict-window confirmation in §3):
**gate/up: v2kv3b 64.9-67.6 GB/s (+21-31% vs baseline) · down: v2kv3 91.6 /
v2kv3b 90.9 GB/s (+19-24%)** — smoke-window figures, short-rep regime.

---

## 3. Perf results + verdict

### 3.1 Verdict-grade A/B (MEASURED — gated quiet window)

**Window**: 2026-12-09T21:03:50-21:04:53Z · host idle (load 0.13-0.24 pre-run)
· sha256-1GB probes **5.34-5.45 s ×8** (quiet band 5.5-6.2 per docs/HOST.md;
gate <7.0 s QUIET) · **control drift 0.0-0.2%** (gate ≤10%) · 2 mirrored
passes, REPSMS=400 (campaign default), LZ selector.
**Stack**: kernel 7.0.0-48-generic · icx 2026.1.1 (20260724) ·
compute-runtime 26.40.40196.15 · LZ 1.34.0 · UR 1.18.40196+15 ·
binary sha256-prefix `0a542376325962c7` (== committed c907162 source;
stack.txt + probes.log + all CSVs/logs committed under raw/).
Driver: scripts/expert_ab.sh (probe-gated, parser dry-run against the smoke
CSV before launch per the gate-discipline rule).

Per-shape medians (µs) + GB/s, speedup vs same-window control (p1/p2):

| shape | control gatherB1 | v2k | **v2kv3 (bit-exact)** | **v2kv3b** | v2kceil | v2kraw (ceiling) |
|---|---|---|---|---|---|---|
| gate | 41.98/42.08 (51.5/51.4) | +11.5/+11.0% (58.2/57.8) | **+20.9/+21.9% (65.1/65.9)** | +20.0/+21.9% (64.3/65.9) | +21.2/+21.7% | +63.6/+63.8% (**141.2/142.2**) |
| up | 42.08/42.08 (51.4/51.4) | +11.6/+11.1% | **+21.0/+21.8% (65.1/65.7)** | **+23.5/+21.8% (67.2/65.7)** | +22.0/+22.0% | +63.6% (141.2) |
| down | 34.38/34.38 (70.5/70.5) | +6.1/+6.7% (75.1/75.6) | +20.9/+24.2% (89.2/93.1) | **+25.5/+24.5% (94.6/93.5)** | +13.9/+15.5% | +67.3/+67.0% (**215.5/213.5**) |

Full arm set (ceil/raw/v2k/v2kceil/v2kraw/gatherB8/stream/fusedB*) in the
committed CSVs. Cross-pass direction agreement ≤3.3 pp (flag threshold 5 pp).

**VERDICT (lab-level, verdict-grade): the expert-gather restructure is REAL —
+20.9-24.2% (v2kv3, bitwise-exact variant) to +25.5% (v2kv3b, ~1e-7-rel
re-associated variant) over the same-window baseline on all three production
expert shapes.** Down-shape ceiling context: v2kraw 213.5-217.6 GB/s =
95-97% of the 224 GB/s documented roofline (and ≥ the measured 310 GB/s d2d
framing's conservative side — the pattern streams at the documented roof).

Caveats (stamped, honest):
- **Cross-run baseline variability**: the 2026-12-07 campaign recorded
  gatherB1 gate = 39.17 µs/55.2 GB/s; smoke-1 (20:54Z) reproduced 39.17;
  smoke-2 + both verdict passes measured 41.98-42.29 (~7% higher). Within-run
  drift ≤0.2% — the verdict ratios are same-window and unaffected; absolute
  lab rates carry a ~±7% run-to-run band. Ratios, not absolutes, are the claim.
- The v2k arms' rep bracket includes the split-K reduce kernel (honest
  production cost); the main-kernel-only rate is higher (v2kraw total
  15.2-15.4 µs on gate — follow-up F-EP5 attributes it).
- gatherB1ceil on down measured -4.1% in smoke-2 / +11.8% in the verdict run
  (small-row noise ±10% swamps dequant deltas — the campaign's own note;
  use the large-shape rows for dequant-tax claims).
- **tok/J not sampled at lab level**: no token stream in a microbench; card
  idle power would dominate any 10-40 ms device window. tok/J belongs to the
  production-integration E2E measurement (F-EP1) — recorded as such, not faked.

### 3.2 Projected production impact (DERIVED — formula shown; UNMEASURED end-to-end)

- Role-level: expert role at v2kv3 verdict medians = (33.02+33.08+26.62) µs
  × 40.3125 = **3.74 ms/tok** vs this-window baseline (42.03+42.08+34.38) ×
  40.3125 = 4.78 ms/tok → -1.04 ms/tok (-22%). Against the campaign budget
  model (role = 5.02 ms/tok of 29.97): -22% ≈ **-1.1 ms/tok ≈ 3.7% of the
  decode budget ≈ +3-4% t/s class IF production converts the lab rate 1:1**.
- Conversion risk (the honest part): production runs the MMVQ MoE kernel
  (different implementation, q8_1-int arithmetic, full-coverage grid already)
  at an estimated 1.5-3× the lab rate (§1.4) — the lab % does NOT transfer
  automatically. Upper context: the ceiling probes (+63.6-67.3%, role →
  ~1.7 ms/tok ≈ -3.1 ms ≈ 10% budget) bound what different arithmetic could
  add on top. End-to-end verdict requires the production patch + tg128 A-B-A
  (F-EP1) — **UNMEASURED until then**.

---

## 4. Production integration — status: RECORDED FOLLOW-UP (not this run)

Time-box clause invoked (mission: "if RE+lab consume the run, integration
becomes a recorded follow-up — an honest partial beats a rushed integration"):
RE (§1) + probe-design + prototype iteration + correctness gates + the
verdict-grade window consumed the run. The lab win is verdict-grade real and
committed; the production patch is design-pointer-complete, not yet written:

| element | pointer (host tree ~/llama.cpp_mainline @ c0589dc8c) |
|---|---|
| target path | decode MUL_MAT_ID IQ2 → MMVQ fused: ggml-sycl.cpp:5793-5797 → :5661-5717 → mmvq.cpp:2869-2875 (IQ2_XXS/XXS insts) |
| kernel structure | mmvq.cpp:2665-2745 `mul_mat_vec_q_moe` (1 warp/row, GGML_SYCL_MMV_Y=1 common.hpp:186, grid (1,8,ceil(nrows)) = 4096 WGs gate/up — **full coverage already: the v2k distribution does NOT transfer; only the compute-structure fixes do**) |
| compute-structure fix (lab v3 analogue) | vecdotq.hpp:1555 — IQ2_XXS dot uses the per-group BYTE-POINTER grid pattern (`(const uint8_t*)(iq2xxs_grid + aux8[l])`) = the lab baseline pattern v3 improves; **the in-tree IQ2_XS dot at vecdotq.hpp:1590/1603 ALREADY uses the uint64-entry-load pattern** — extending the same treatment to IQ2_XXS is the minimal production analogue of the lab win (precedent exists in the same file) |
| scale-factoring fix (lab v3b analogue) | the dot's per-group scale application (q8_1 block scales) — factor out of the per-weight chain where the arithmetic allows (int-accum class) |
| correctness contract | production dot = q8_1-int arithmetic (NOT the lab fp path): op-level gate = test-backend-ops MUL_MAT_ID parity / engine-op-style harness, both backends, ids/weights ~1e-7 class (engine-op record precedent: 1.49e-7 SYCL / 1.49e-8 CPU) |
| validation + verdict | engine-tree incremental build (ccache path, FINDINGS.md §Repro) + op-level + tg128 E2E A-B-A verdict-grade (scripts/fused_perf_ab.sh pattern, probe-gated) + tok/J (energy counters) — est. 2-4 h, next session |
| risk | the lab→production conversion is the open question (§3.2); if the MMVQ int path already captures part of the compute-chain tax, the production gain may be < the lab % — measure, don't assume |

---

## 5. Follow-ups (recorded, not silently skipped)

- **F-EP1 (P1) — production integration** of the v3/v3b compute structure
  into the MMVQ IQ2 path per §4 pointers + E2E verdict-grade A-B-A + tok/J.
  Carries the expert-path backlog item to closure.
- **F-EP2 (P1, ceiling) — different-arithmetic expert dot** to close the
  residual 2.1-2.3× from full-dequant (~30-42% roof) to the demonstrated raw
  ceiling (141-142 gate/up, 213-218 down = 63-97% roof): int8/q8_1-style
  weight-side path (production MMVQ's own approach — first measure what the
  production int dot already achieves; lab int8 precedent on Q8_0: +5-9%) or
  ESIMD/XMX (F1 lineage, results/2026-12-07-gemv-roofline.md follow-ups).
  The ceiling numbers are the prize bound; UNMEASURED as a kernel.
- **F-EP3 (P2) — production per-call decomposition**: q8_1 pre-kernel vs MMVQ
  kernel split + the gate-vs-up asymmetry (140 vs 88 µs median at identical
  shape/type/path — unexplained; candidates: DRAM page state after the
  router/topk-moe window, measurement-order effects). Tooling: re-apply
  optime.diff (stash@{0} in both host trees + committed diff) with a finer
  guard, or a GGML_SYCL_DEBUG path census.
- **F-EP4 (P2) — B=8 gather/fused with the v2kv3b structure** (MTP
  draft-verify substrate): down-projection 4.73×/token amortization already
  measured (2026-12-07 campaign); the gate/up B=8 fused local-memory wall
  (F2, 172.6-173.4 µs fusedB8 = 12.5 GB/s) now has a measured fix direction
  (row-tiling/smem staging + the v3b block structure); UNMEASURED as a kernel.
- **F-EP5 (P3) — v2k reduce-kernel attribution**: the rep bracket includes
  the split-K reduce; main-kernel-only rates (and a production-shaped
  atomic/fused-tail alternative) UNMEASURED.
- **Carried out-of-scope (per brief, recorded):** MTP fused draft-verify
  (backlog item 3 — 4.73×/token at B=8 measured; F2 wall + F-EP4 direction
  above) and sparse FA (backlog item 4 — QSA indexer disabled by default on
  SYCL; F7 lineage). Neither was touched this run.

---

## 6. Reproduction

```bash
# host (B50), oneAPI setvars with the set +u/-u guard:
cd ~/kernel-lab
cmake --build build -j3 --target gemv_bench        # icpx -fsycl -O3
./build/gemv_bench --device level_zero:gpu:0 \
  --shape expert_gate_iq2xxs --shape expert_up_iq2xxs --shape expert_down_iq2xs \
  --reps-ms 400 --csv out.csv                       # checks gate timing; 16/16 PASS
# verdict-grade A/B (probe-gated, drift-gated, parser dry-run rule):
OUT=~/arc-infer-campaign/expert_ab_<tag> bash ~/kernel-lab/expert_ab.sh
# evidence of record: results/kernel-expert-path/raw/expert_ab_verdict_20261209/
#   (stack.txt, probes.log, driver log w/ parse, 6 CSVs + 6 logs) + smoke1/smoke2 CSVs
```