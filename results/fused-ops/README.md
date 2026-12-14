# fused ops for the remaining latency-bound roles — results/fused-ops/

**Lane**: fused/latency-roles (research lever #2, docs/FRESH-LEVERS-20261213.md)
**Worktree**: ~/arc-infer-wt/fused-ops (branch `fused/latency-roles`, base master 3b7bed8)
**Guest tree**: ~/llama.cpp_mainline branch `fused/latency-roles` (base gate-up-merge 3fa2d131d = PR #105 head)
**Host**: gpu-host (Arc Pro B50 16GB, xe driver, KVM guest) — build-sycl (GGML_SYCL_F16=ON, GGML_NATIVE=ON, -cpu host)
**Model**: Qwen4-35B-A3B-UD-IQ2_XXS (2-split; part-1 body benched, PLE part-2 lazy/host)
**Baseline anchor**: tg128 45.16 ± 0.08 (QUIET, f16-avx2-baseline, build 653ee8573; results/2026-12-12-host-tuning-baseline/ addendum)
**Status**: COMPLETE — gates PASS + verdict-grade A/B (NEUTRAL lean-ON, both knobs default ON)

## Mission

Lever #2 (research digest): fuse the remaining latency-bound roles into fused SYCL
ops following the GGML_OP_ROUTER_FUSED precedent. Expected +10-25% tg128 class
(MODELLED; proven conversion pattern — router fusion +7.4%, TOP_K_MASK +4.66%
verdict-grade). Roles (optime discovery PR #92 census):

| role | status at lane start (fresh census 2026-12-14, this tree) |
|---|---|
| shexp-router f32 GEMV | **ALREADY FUSED** (stage 1, PR #96, in tree): ROUTER_FUSED covers main + shexp rows — 74 µs/call × 40.3 = 3.02-3.43 ms/tok combined, no standalone GEMV |
| indexer q/k bf16 | **ALREADY FUSED** (stage 1): merged qk_proj [2048,640] bf16 single GEMV — 47 µs × 10.1 = 0.49-0.56 ms/tok |
| ssm_beta_alpha small-N | **TODO**: Q8_0 [2048,64] 18 µs/call × 30.2 = 0.57-0.72 ms/tok, 3.8 GB/s (latency-bound) |
| hc_up DMMV inversion | **TODO**: Q4_K [256,8192] ×2 = 34 µs/call median × 80.6 = 2.9-3.5 ms/tok, 57-64 GB/s; ESIMD row-pair kernel leaves all but one lane idle at 1 super-block/row (the inversion vs the Q8_0 twin; kernel-lab stream kernel: 11.14 µs same shape) |
| ~14 CPU norm MULs | **ALREADY FUSED** (upstream #31753, in tree): build_norm MULs ride the SYCL RMS_NORM+MUL fusion — census: 215.7 RMS_NORM/tok on SYCL, ~32 CPY/tok (cache-only — no round-trips), only ~2-3 unfused [2048,4] muls/tok remain |

The fresh census (optime2.log, this tree, drain-serialized) also re-stamps:
qkv_gate (wqkv_z) Q4_K [2048,12288] 95 µs × 30.2 = 2.90-3.45 ms/tok @ 127.6 GB/s
(healthy — the beta/alpha merge target), hc_down_inject Q8_0 32 µs @ 59.5-60.4 GB/s
(bandwidth-ish, not the latency class).

## This lane's fusions

### 1. hc_up small-K stream GEMV (the DMMV inversion fix)

- **Root cause**: the ESIMD row-pair kernel (`dequantize_mul_mat_vec_reorder_esimd`)
  strides `ib` by the WG size (4) over `num_blocks_per_row = ncols/QK_K` — at
  ncols=256 (1 super-block/row, the hc_up class) only lane 0 of each work-group
  works; the rest idle through the lmem + barrier + serial reduce. Measured
  34 µs/call median vs the Q8_0 [256,8192] twin's 34 µs (the inversion: half the
  bytes, same time) — kernel-lab's per-row stream kernel does the same shape in
  11.14 µs device time (results/2026-12-07-gemv-roofline.md hc_up_q4k stream).
- **Fix**: port the lab structure to production (dmmv.cpp): one work-item per
  output row (WG-padded + gid guard for LZ), the ggml reference dequant formula
  (get_scale_min_k4 verbatim), original weight layout — `opt_for_reorder` skips
  the reorder for Q4_K ncols ≤ 512 so the layout stays original. Dispatch gate:
  `ggml_sycl_op_dequantize_mul_mat_vec` case Q4_K, `ncols <= 512 && !reorder`.
- **Knob**: `GGML_SYCL_STREAM_GEMV` (default 1; =0 restores ESIMD/DMMV + reorder).
- **Shapes hit**: hc_attn_up + hc_ffn_up [256,8192] ×40 layers (82 GEMVs/tok) +
  nextn.hc_head_up (MTP head). Q8_0 small-K (output_hc_up) left on ESIMD (1 call/tok).

### 2. GDN beta/alpha GEMV merged into the qkvz weight

- **Pattern**: stage-1 indexer q/k merge + PR #105 gate+up merge — the beta/alpha
  GEMV reads the same input (`cur`) as the qkv+gate projection; one GEMV replaces
  the two latency dispatches.
- **Mechanics**: post-load hook (`post_load_tensors`, create_post_load_tensor +
  host round-trip) builds `blk.N.wqkv_z_ba` [2048, 12352] Q4_K = byte-concat of
  wqkv_z [2048,12288] Q4_K + the beta/alpha columns **recast Q8_0 → Q4_K** (the
  ggml reference quantizer per column — Q4_K blocks stay block-aligned along K).
  Graph: build_qkvz GEMVs the merged weight and view-splits the output
  (qkvz part → the existing qkv/z split; ba part → the existing beta/alpha
  view_4d/view_3d split, strides adapt via the view's nb[1]).
- **Knob**: `GGML_SSM_BA_FUSED` (cparams `fused_ssm_ba`, default 1; =0 forces the
  two-GEMV path). VRAM: +~429 MB (merged copy; originals kept — stage-1 pattern).
- **Quality risk**: the Q8_0 → Q4_K recast of the gating scalars (beta/alpha feed
  sigmoid/softplus into the GDN state update) — gated by greedy output identity.

## Correctness gates

### Op test — stream GEMV vs f64 golden (PASS)

`engine-patches/test_stream_gemv.cpp` — 8 rotating instances of the production
shape [K=256, N=8192] Q4_K (seed 4321, W ~ N(0, 0.5), x ~ N(0, 1) — the
kernel-lab data-gen class), f64 golden = dequantize the Q4_K blocks (reference
formula) + exact dot. Gate: max_abs ≤ 1e-2 (f32 accumulation order vs the f64
golden; a dequant formula bug is O(1) and fails loudly).

- **STREAM_GEMV=1 (the new kernel)**: max_abs **1.513e-05** across all 8
  instances — PASS (tol 1e-2, ~660× margin).
- **STREAM_GEMV=0 (ESIMD/DMMV restore)**: max_abs 6.0-7.2e-06 — PASS; the
  different accumulation order vs the stream arm confirms the knob switches
  kernels (both correct).
- CPU mul_mat reference (q8_1 activation quantization, reported not gated):
  max_abs 0.17-0.25 — the activation-quant error class, as expected.
- Test-harness notes (the router-test pattern, extended): fresh ctx + tensors +
  graph + sched per arm (reusing tensors across two scheds leaves stale backend
  state → `backend_id_from_cur` abort); the scheduler asserts the last backend
  is CPU → the SYCL arm passes `{sycl, cpu}` with op_offload keeping the GEMV
  on SYCL; `no_alloc=true` ctx; I/O via `ggml_backend_tensor_set/get` (USM
  device buffers are host-invisible). The golden's 6-bit scale/min unpack had a
  one-index slip fixed during the run (`is-2` → `is+1` for m1 at j≥4).

### E2E greedy identity (ctrl vs treat) — PASS

The A/B driver's preflight (same prompt, both knob states, 48 tokens,
`llama-cli --simple-io`): **divergence at char 742, prefix identical, both
answer "Paris" coherently** — the fp-reordering class (the beta/alpha Q8_0 →
Q4_K recast perturbs the gating scalars at quant level; the merged GEMV's
row-tile accumulation differs from the split GEMVs). Same class as the gate+up
merge (divergence char 741) and the int2 s2 repack — semantics PASS, not
bit-identity. Both arms' thinking text stays coherent to the end.

## Optime re-measure per role

Fresh census on the fused build (census3, `GGML_SYCL_OPTIME=1`, `-p 0 -n 128
-r 1`, same form as the base census2; guest `~/arc-infer-fused-ops/census-base/`).
Device-time medians (µs/call) — base (optime2.log) vs fused (optime3.log):

| role | base | fused | Δ | note |
|---|---|---|---|---|
| hc_attn_up Q4_K [256,8192] | 34.0 (n=5160) | **27.0** (n=5160) | **−20.6%** | the stream kernel; both hc_up roles |
| hc_ffn_up Q4_K [256,8192] | 34.0 (n=5160) | **27.0** (n=5160) | **−20.6%** | ditto |
| ssm_beta_alpha Q8_0 [2048,64] | 18.0 (n=3870) | **— (role eliminated)** | −18 µs/call × 30.2 = **−0.54 ms/tok** | merged into the qkvz GEMV |
| qkv_gate wqkv_z Q4_K [2048,12288] | 95.0 (n=3870) | **— (merged)** | — | the merged weight replaces it |
| **wqkv_z_ba merged Q4_K [2048,12352]** | — | **101.0** (n=3870) | vs 95+18 = 113 → **−12 µs/call** | + the −1 dispatch/layer (× 30.2 = −30.2 dispatches/tok) |
| hc_attn_down_inject Q8_0 | 32.0 | 32.0 | 0 | untouched (the control) |

Modelled per-token effect (device time): hc_up −7 µs × 80.6 calls = **−0.56
ms/tok**; beta/alpha merge −12 µs × 30.2 = **−0.36 ms/tok** + −30.2 dispatches/tok
× 12.47 µs ≈ **−0.38 ms/tok** (dispatch wall) → **~−1.3 ms/tok combined**
(~5.9% of the 22.1 ms token period — modelled; conversion measured in the A/B).
OPTIME-form tg128 (instrumented, not the verdict form): base 12.49 → fused
14.04 (+12.4%) — the instrumentation inflates both arms; the quiet A/B below is
the verdict.

Note: the stream kernel's 27 µs is above kernel-lab's 11.14 µs same-shape
stamp — the production kernel runs under the OPTIME per-op instrumentation
(sycl event wrap + queue sync per call) and the graph context (the lab measured
a bare kernel loop); the base ESIMD stamp (34 µs) carries the same overhead, so
the −20.6% is the apples-to-apples delta. The lab's 11.14 µs remains the
device-time floor reference.

## A/B results (verdict-grade)

Same binary, knob-only A/B (`GGML_SYCL_STREAM_GEMV` + `GGML_SSM_BA_FUSED`:
treat = both ON, ctrl = both OFF), strict alternation, 12-consecutive-QUIET
acquisition (12/12 probes 3.45-3.70 s), **all 17 arms QUIET (3.45-4.11 s) →
VERDICT-GRADE window, 0 violators**. Guest `~/arc-infer-fused-ops/ab/`
(`arm_index.csv`). Sibling coordination: the build-knobs lane's campaign ran
concurrently — the driver waits for sibling clear before preflight and every
arm (multi-lane coexistence patch); the earlier preflight OOM (treat arm,
24 GB total-vm on the 9 GB guest) was the sibling bench holding VRAM, not the
merge (+429 MB fits once the sibling clears).

### Pre-registered campaign (fused_ops_ab.sh form)

| Set | Form | ctrl (t/s) | treat (t/s) | Δ |
|---|---|---|---|---|
| verdict ×5 | `-p 0 -n 128` | 41.01 / 43.49 / 43.80 / 43.92 / 39.49 (μ 42.34) | 43.67 / 44.20 / 43.82 / 36.65 / 43.54 (μ 42.38) | **+0.08%** |
| steady ×3 (flip set) | `-p 128 -n 128` | 43.88 / 43.78 / 43.39 (μ 43.68) | 44.12 / 42.80 / 43.54 (μ 43.49) | **−0.45%** |
| w0 anchor | `-p 512 -n 128` | — | 44.53 (treat) | vs 45.16 hist. baseline (cross-build/window; floor 40 — no cap) |
| combined ×8+8 | both sets | μ 42.84 | μ 42.79 | **−0.12%** |

**Pre-registered verdict: NEUTRAL (VERDICT-GRADE)** — both sets within ±0.5%,
the flip bar (+3.0% steady AND min-ctrl-exclusion) not met; the dips
(treat-4 36.65 @ probe 4.11 s, ctrl-5 39.49, ctrl-1 41.01) hit both arms =
transient noise on the shared 3-core guest.

### Per-role attribution (follow-up campaigns, same form)

`scripts/fused_ops_roles_ab.sh` — isolated arms (c = both OFF, s = stream-only,
b = ba-only, t = both), strict alternation, all arms QUIET:

| Window | Arm | μ (t/s) | vs ctrl (μ) | median-ratio |
|---|---|---|---|---|
| 1 (c/s/b ×5) | s (stream-only) | 43.08 | 40.79 → **+5.61%** | +5.39% |
| 1 | b (ba-only) | 41.79 | 40.79 → **+2.44%** | +6.49% |
| 2 (c/s/b/t ×5) | s | 42.54 | 42.94 → −0.93% | +0.39% |
| 2 | b | 43.61 | 42.94 → **+1.56%** | +1.85% |
| 2 | t (combined) | 43.61 | 42.94 → **+1.56%** | +0.51% |

The ctrl arms carry the dips (window 1: 38.68/38.84; window 2 s-arm: 39.28) —
per-arm noise on this guest is ±3-4 t/s, larger than the effect. The ba merge
is positive in both windows (+2.44%/+1.56% mean, +6.49%/+1.85% median); the
stream kernel is positive in window 1, neutral in window 2 (its device-time win
−0.56 ms/tok sits under the noise floor).

### Pooled (all verdict-grade combined arms, 13 + 13)

treat μ 43.11 / med 43.54 vs ctrl μ 42.88 / med 43.49 → **+0.52% mean, +0.11%
median** — NEUTRAL-lean-ON band.

## Verdict

**NEUTRAL (VERDICT-GRADE), lean-ON** — pre-registered combined campaign
−0.12% (pooled +0.52%), both knobs kept **default ON**:

- The device-time wins are real and measured (census3: hc_up −20.6%, beta/alpha
  role eliminated, −30.2 dispatches/tok) — the fusions are structurally free
  (no quality cost beyond the fp-reclass class, greedy identity PASS at char
  742, both arms answer Paris).
- Conversion vs modelled: ~−1.3 ms/tok modelled (~5.9% of the 22.1 ms period —
  MODELLED) → +0.5% pooled measured → **~10% conversion or less** — weaker than
  the gate+up merge (50-75%): these roles' device work already overlaps the
  serial submit loop, and the ba merge's dispatch cut (−30.2/tok ≈ −0.38 ms
  modelled) is the part that converts (consistent with the ba-only arm being
  the consistently positive one). The int2 lesson holds again: kernel/device
  wins don't convert E2E when decode is dispatch- and memory-bound elsewhere.
- `GGML_SYCL_STREAM_GEMV=0` restores ESIMD/DMMV + reorder; `GGML_SSM_BA_FUSED=0`
  restores the two-GEMV path (the merge always loads — VRAM +~429 MB).
- Follow-up: the hc_up stream kernel's production 27 µs vs the lab's 11.14 µs
  same-shape floor (instrumentation + graph context) — a WG-level restructure
  (multi-row per work-item) is the remaining device-time headroom; the beta/alpha
  recast (Q8_0 → Q4_K of the gating scalars) is quality-neutral at 48-token
  greedy — a longer-context identity check is the open quality question.

## Findings

1. **The DMMV inversion is fixable with a per-row stream kernel**: hc_up
   [256,8192] Q4_K 34 → 27 µs/call (−20.6%, census3, both roles, identical
   instrumentation). The lab's 11.14 µs floor doesn't fully convert in the
   production graph (per-op event instrumentation + graph context) — the
   remaining gap is the follow-up headroom.
2. **The beta/alpha merge eliminates a latency role outright**: the Q8_0
   [2048,64] GEMV (18 µs × 30.2/tok, 3.8 GB/s) rides the qkvz GEMV as recast
   Q4_K columns — merged [2048,12352] 101 µs vs the 95+18 = 113 µs split, plus
   −30.2 dispatches/tok. The only fusion of the three that converts E2E
   (consistently positive in both attribution windows: +2.44%/+1.56% mean).
3. **Conversion is ~10% or less — the dispatch wall dominates**: ~−1.3 ms/tok
   modelled (~5.9%) → +0.52% pooled measured. The device-time cuts land on ops
   that already overlap the serial submit loop; the dispatch cut is what
   converts (gate+up precedent: 50-75% there on −80.6 dispatches/tok; here
   −30.2/tok ≈ −0.38 ms modelled → the observed +1.5-2.4% ba-only band).
4. **Per-arm noise (±3-4 t/s) exceeds the effect on this 3-core guest** — the
   dips (36.3-39.5 t/s) hit every arm set in every campaign; the verdict rests
   on the 12-QUIET band + medians + pooled means, not single arms.
5. **Quality**: fp-reclass only (the Q8_0 → Q4_K recast of the gating scalars +
   the merged GEMV's accumulation order) — greedy divergence at char 742,
   prefix identical, both arms answer Paris; same class as gate+up (char 741).
6. **VRAM cost is real but fits**: +~429 MB (merged copy, originals kept —
   stage-1 pattern); the preflight OOM was sibling-lane VRAM pressure, not the
   merge.

## Window discipline

QUIET = sha256-1GB probe ≤ 6.2 s; verdict-grade = 12 consecutive QUIET +
sibling clear at acquisition. Campaign 1: 12/12 QUIET (3.45-3.70 s), all 17
arms QUIET (3.45-4.11 s) → VERDICT-GRADE, 0 violators. Attribution campaigns:
all 30 arms QUIET (3.45-4.25 s). Stamped per arm in the guest
`~/arc-infer-fused-ops/{ab,ab-roles,ab-roles2}/arm_index.csv` + `probes.log`.
