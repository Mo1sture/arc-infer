# fused ops for the remaining latency-bound roles — results/fused-ops/

**Lane**: fused/latency-roles (research lever #2, docs/FRESH-LEVERS-20261213.md)
**Worktree**: ~/arc-infer-wt/fused-ops (branch `fused/latency-roles`, base master 3b7bed8)
**Guest tree**: ~/llama.cpp_mainline branch `fused/latency-roles` (base gate-up-merge 3fa2d131d = PR #105 head)
**Host**: gpu-host (Arc Pro B50 16GB, xe driver, KVM guest) — build-sycl (GGML_SYCL_F16=ON, GGML_NATIVE=ON, -cpu host)
**Model**: Qwen4-35B-A3B-UD-IQ2_XXS (2-split; part-1 body benched, PLE part-2 lazy/host)
**Baseline anchor**: tg128 45.16 ± 0.08 (QUIET, f16-avx2-baseline, build 653ee8573; results/2026-12-12-host-tuning-baseline/ addendum)
**Status**: IN PROGRESS — correctness gates + optime re-measure + verdict-grade A/B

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

(PENDING — op test + E2E greedy identity)

## Optime re-measure per role

(PENDING — fresh census on the fused build)

## A/B results (verdict-grade)

(PENDING — 12-consecutive-QUIET acquisition, strict alternation, gate+up campaign
form: w0 anchor -p 512 -n 128 + verdict set ×5 -p 0 -n 128 + steady set ×3
-p 128 -n 128; QUIET = sha256-1GB probe ≤ 6.2 s)

## Verdict

(PENDING)
