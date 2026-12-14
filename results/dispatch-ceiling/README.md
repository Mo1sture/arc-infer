# dispatch-ceiling — the dispatch-bound wall (roadmap lever #2)

**Lane:** dispatch/ceiling (worktree `~/arc-infer-wt/dispatch-ceiling`) · **Date:** 2026-12-13 (UTC) · **Status:** COMPLETE
**Question:** the engine is dispatch-bound at B=1 (~1,900 dispatches/tok × ~12.8 µs ≈ the whole ~24 ms token period). Measure the wall precisely and cut it with fewer/fatter kernels (going more direct).

## 1. The wall — measured

| Quantity | Value | Source |
|---|---|---|
| Empty-kernel submit+wait cost | **12.47 µs** (200 reps) | kernel-lab `gemv_bench` re-stamp, QUIET window (historical band 12.31–12.97; DEGRADED 12.83–12.97) |
| Census ops/token (all roles) | **2,103.2** | `results/optime-discovery/raw/agg_UD2.csv` (s1 pass, -p 0 form) |
| Docs' host-loop figure | ~1,900 dispatches/tok | README.md:121 / postreboot baseline (same loop; census includes extra rows) |
| Modelled wall | 2,103 × 12.47 µs ≈ **26.2 ms/tok** (docs' 1,900 × 12.8 ≈ 24.3 ms) | modelled — the serial host submit loop |
| Measured token period | 22.1 ms (tg128 45.16 t/s, f16-avx2-baseline QUIET) | `results/2026-12-12-host-tuning-baseline` |

The modelled wall ≈ the whole token period → **dispatch-bound confirmed**: device work overlaps the submit loop, and the loop itself is the ceiling. Top rows of the census (calls/tok @ med µs, ms/tok inflated): `ffn_gate_exps` MUL_MAT_ID 40.3 @75, `ffn_gate_inp` ROUTER_FUSED 40.3 @76, `ffn_down_exps` 40.3 @68, `ffn_up_exps` 40.3 @61, `hc_attn_up` 40.3 @43 — the expert path alone is ~161 c/tok across gate/up/down.

## 2. Candidates (fewer/fatter kernels)

| Candidate | Dispatch cut | Weight change | Verdict |
|---|---|---|---|
| **A. Expert gate+up weight merge** (w13-style) | −80.6/tok (40.3 MUL_MAT_ID + 40.3 quantize kernels; 5 launches/layer → 3) | merged tensor replaces gate+up (VRAM/RAM-neutral) | **prototype (this lane)** |
| B. Fused dual-weight+swiglu MUL_MAT_ID kernel | −123/tok (incl. the 40.3 GLU ops) | none | follow-up (kernel work; dense {MUL_MAT,MUL_MAT,GLU} fusion precedent: "two launches replace five") |
| C. hc_inject UNARY fusion (~38 rows × 2.0 c/tok @15–18 µs) | ~−76/tok | none | follow-up |

Dense FFN gate+up+GLU is already fused in SYCL (`ggml_sycl_mul_mat_glu_fused`, "two launches replace five"); the MoE MUL_MAT_ID path had no equivalent — candidate A closes that gap with zero kernel work (the graph's merged path already exists: `build_moe_ffn` gate_up branch + view split).

## 3. Prototype — expert gate+up merge (GGML_FUSE_GATE_UP, default ON)

The GGUF ships separate gate + up expert weights ([2048, 512, 256], type-matched per layer: IQ2_XXS ×24, IQ2_XS ×8, IQ2_S ×8, Q4_K ×1 — verified). The loader now composes ONE merged [2048, 1024, 256] weight per layer (per-expert row concat: gate rows [0,512), up rows [512,1024)) from the two GGUF sources via a new composed-tensor segment mechanism — VRAM/RAM-neutral (merged replaces gate+up; same total bytes). The graph view-splits the GEMV output and swiglu-s as before; the activation is quantized once instead of twice.

- Engine change: `src/llama-model-loader.{h,cpp}` (composed tensors + count-check fix), `src/models/qwen4exp.cpp` (merged creation + segments). Knob `GGML_FUSE_GATE_UP=0` → two-GEMV path. Guest commit `3fa2d131d` (branch `gate-up-merge`), repo patch `engine-patches/0007-fusion-stage2-expert-gate-up-merge.patch`.
- Quality gate: greedy text (24 tok) — long identical prefix, fp-reordering divergence at char 741 (token ~3: "asked"→"asks"), both arms answer "Paris" coherently; same class as the int2 s2 repack (fp-level, semantics PASS). The merged GEMV's row-tile accumulation differs from the two 512-row GEMVs.
- Modelled effect: −80.6 dispatches/tok × 12.47 µs ≈ **−1.0 ms/tok (~4.5% of the 22.1 ms period)** — modelled upper bound; conversion measured below (int2 lesson: kernel wins don't always convert E2E).

### A/B results (verdict-grade)

Same binary, knob-only A/B (`GGML_FUSE_GATE_UP` 0 = two-GEMV ctrl, 1 = merged treat), strict alternation, 12-consecutive-QUIET acquisition, **all 17 arms QUIET (3.34–3.99 s) → VERDICT-GRADE window**. Data: `arm_index.csv` (guest `~/arc-infer-dispatch/ab/`).

| Set | Form | ctrl (t/s) | treat (t/s) | Δ |
|---|---|---|---|---|
| verdict ×5 | `-p 0 -n 128` | 42.59 / 44.22 / 37.16 / 40.45 / 42.04 (μ 41.29) | 44.49 / 44.46 / 40.47 / 40.15 / 43.83 (μ 42.68) | **+3.36%** |
| steady ×3 (flip set) | `-p 128 -n 128` | 44.08 / 43.11 / 44.21 (μ 43.80) | 45.13 / 45.12 / 44.04 (μ 44.76) | **+2.20%** |
| w0 anchor | `-p 512 -n 128` | — | 44.86 (treat) | vs 45.16 hist. baseline (cross-build/window) |
| combined ×8+8 | both sets | μ 42.23 | μ 43.46 | **+2.91%** |

**VERDICT: NEUTRAL (VERDICT-GRADE)** — positive in both pre-registered sets but below the +3.0% flip bar (min-ctrl-exclusion −9.20% from the treat-4 dip 40.15 vs ctrl max 44.22; the 37–40 dips hit both arms ~equally = transient noise). **Lean-ON**: kept default ON (structurally free: VRAM/RAM-neutral, −80.6 dispatches/tok, quality PASS); `GGML_FUSE_GATE_UP=0` reverts to the two-GEMV path; revisit at ≥ +3.0% in a future quiet window. Conversion vs modelled: −1.0 ms/tok modelled (~4.5%) → +2.2–3.4% measured (~50–75% conversion; the int2 lesson holds — dispatch cuts convert partially, the remaining wall is device work + the other ~2,020 dispatches).

## 4. Findings

1. **Dispatch overhead is the ceiling**: 2,103.2 ops/tok × 12.47 µs empty-kernel ≈ 26.2 ms ≈ the token period (modelled; docs' ~1,900 × 12.8 ≈ 24.3 ms). Fewer/fatter kernels is the only lever that moves the wall directly.
2. **The expert path is 161 c/tok** (gate 40.3 + up 40.3 + down 40.3 + router 40.3) — the fattest fusion target; the gate+up merge is its zero-kernel-work subset (−80.6 c/tok, −3.8% of the census).
3. **VRAM/RAM neutrality matters**: a post-load merge would add ~5.7 GiB (device free after load ≈ 5.3 GiB → OOM); the loader-level composed fill keeps the model buffer byte-identical.
4. **Merge converts at ~50–75%**: +2.9% measured vs ~4.5% modelled — the serial submit loop overlaps device work, so removing 80 dispatches yields less than the raw 12.47 µs × 80; the remaining wall is the other ~2,020 dispatches + device-bound ops.
5. **Quality**: fp-reordering only (merged GEMV row-tile accumulation), long identical greedy prefix, both arms answer correctly — same class as the int2 s2 repack.
6. **Follow-up candidates** (bigger cuts, more work): fused dual-weight+swiglu MUL_MAT_ID kernel (−123 c/tok incl. the GLU ops; dense {MUL_MAT,MUL_MAT,GLU} precedent) and the ~38 hc_inject UNARY rows (−76 c/tok).

## Window discipline

QUIET = sha256-1GB probe ≤ 6.2 s; verdict-grade = 12 consecutive QUIET + sibling clear at both acquisition points. Stamped per arm in `arm_index.csv` (guest).
