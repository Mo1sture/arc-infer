# INT2 DPAS expert — E2E tg128 A-B-A (branch `int2/e2e`, 2026-12-13)

**Question**: does the modelled e2e ceiling (+13-22%, expert role ~17% of decode
traffic × the lab's +78-131% expert-kernel win, PR #101) materialize in the real
decode? Native int2 DPAS expert (s2 repack, keep-the-model) vs the current
production expert (standard IQ2_XXS/IQ2_XS MMVQ path; F-EP2 r5 landed FEP2
default OFF — so "current" = the FEP2=*** standard path).

**Verdict grade**: QUIET window, 12-consecutive-QUIET acquisition + per-arm
probe pre/post, sha256-1GB probe ≤6.2s = QUIET (classes QUIET/MARGINAL/DEGRADED/CONTENDED).

## Implementation (same-binary knob A/B — the GGML_SYCL_FEP2 dispatch-level pattern)

- `GGML_SYCL_INT2` knob (default **OFF**): `ggml_sycl_int2_enabled()` (common.hpp),
  dispatch-level branch in `ggml_sycl_mul_mat_id_mmvq_fused` (ggml-sycl.cpp) —
  same binary both arms, instant rollback. Engine commits: `2a926d27f` (path) +
  `ad7df428f` (LSC alignment fix); patch: `engine-patches-int2/0001-…patch`.
- **Lazy s2 repack** (`opt_for_int2_id`, mirrors `opt_for_reorder_id`): best-fit
  4-level {−2,−1,0,1} × per-32 fp16 scale from the IQ2 codebook; the s2 codes
  (value+1, 2-bit LSB-first — already the DPAS operand packing, PR #294) are
  written **in place** over the source blocks when the source row stride is
  16B-aligned, the per-32 fp16 scales go to a side buffer (`int2_scales` on the
  tensor extra). No second weight copy for the aligned experts.
- **LSC alignment fix** (`ad7df428f`): the transposed 2D load (`load_2d`, DPAS B
  operand) needs a **16B-aligned surface pitch** — isolation-tested (max_err 0 at
  16B pitch, mismatch at 8B/2B). In-place works for IQ2_XXS K=2048 (528 B rows)
  and IQ2_XS K=2048 (592 B); the IQ2_XS **K=512 down expert (148 B rows) is not**
  — its codes go to a compact side buffer (`int2_codes`, pitch nb32\*8, always
  64B-aligned). First cut shipped the down expert misaligned → "IKEIKEIKE"
  garbage; fixed + verified (completion + PPL vs control).
- **Kernel** (`int2x.hpp`, port of the lab's `int2x` namespace, PR #101):
  `xmx::dpas<8,8,int,int,s8,s8,s2,s8>` per 32-group; B = 16 rows × 32 k codes
  (transposed 2D block load over the source/compact row stride); A = 8 token rows
  × 32 k int8 (row 0 = the token from the SoA q8_1 activation, rows 1..7 zero —
  B=1 decode); per-group rescale by the fp16 group scale × the activation `ds`
  (the stored half promoted); K-split SLM reduce (target 4096 threads); skipped
  slots (id −1) write zeros (mul_mat_vec_q_moe parity); output scatters straight
  to dst. IGC 2026.1 notes: `sycl::round` / the C float→int cast route through
  the unimplemented `__spirv_ConvertFToS_Rinvalid_type_sat` — the repack best-fit
  uses pure-compare midpoint thresholding + the lab f32→f16 RNE bit manipulation.
- **Activation**: the existing SoA q8_1 (`quantize_and_reorder_q8_1_soa`) —
  per row `[qs: K int8][ds: K/32 half2(d,sum)]`; the kernel reads `ds` at
  `row + K` (`ads[2g]` = the group's `d` half).
- **Coverage**: IQ2_XXS + IQ2_XS expert tensors (the lab-validated types). The
  model's per-layer mix (gate/up: IQ2_XXS blk 0-23, IQ2_XS blk 24-31, IQ2_S
  blk 32-39 + 1 Q4_K; down: IQ2_XS blk 0-23, IQ2_S blk 24-31, IQ3_XXS blk 32-39)
  means IQ2_S/IQ3_XXS/Q4_K expert layers fall back to the standard path.
- **B=1 exact, pp/batch approximate**: the fused MMVQ eligibility takes ne11 ∈ {1,
  n_ids}; the int2 kernel is exact for ne11=1 (B=1 decode). Prompt/batch>1 goes
  through the grouped dequant path reading the repacked layout (approximate —
  short-prompt completions still correct); a grouped int2 kernel or re-quant would
  be needed for exact serving.

## Isolation tests (verdict-grade supporting evidence)

- **Kernel vs double reference** (hand-crafted s2 codes/scales/act, K=256 N=16
  E=2): max_err **0.0** at 16B pitch; mismatch at 8B/2B pitch → the 16B LSC
  alignment requirement (the `ad7df428f` fix).
- **Repack fidelity** (random IQ2_XXS block, d=0.05): codes distributed across
  all 4 stored values (715/1978/1062/341), scales sane ([0.067, 3.90]) — the
  best-fit + RNE scale path is correct.
- **Completion** (llama-cli, temp 0): INT2=*** = INT2=*** ("The user asks a simple
  factual question… Answer: Paris.").
- **Perplexity probe** (follow-up 1, wine-trace `e.txt`, -b 1, chunks 2/4):
  PPL **identical** to the control (1.6245 chunks=2 / 1.5074 chunks=4, ±0.14/±0.08)
  — the s2 repack loss does not move top-1 predictions on this repetitive corpus;
  a natural-language corpus (wiki.test.raw) would give a sharper signal (pending).

## Pre-registered gates (committed before data)

- VERDICT-GRADE: every control ≥ 15 t/s AND control drift ≤ 10% AND every final
  arm probe-post ≤ 6.2s (all-arms-QUIET; violator re-run ONCE, max 2 total).
- FLIP (report-only): RECOMMEND-ON iff verdict-grade AND ratio ≥ +3.0% AND min
  one-at-a-time ctrl-exclusion ≥ +3.0% (steady set — the real-decode number).
- w0 anchor (pp512+tg128, ctrl): < 40 t/s ⇒ window-SUSPECT + REPORT-ONLY cap.
- Arm set: w0 anchor, then ctrl/treat 5+5 strict A-B alternation (−p 0 −n 128,
  the r5/baseline tg128 form), then sc/st 3+3 (−p 128 −n 128 — repack lands in
  pp; tg128 = steady state), then 2 F-EP2 reference arms (report-only).

## Results — VERDICT: NEUTRAL, STAYS-OFF (honest negative vs the modelled +13-22%)

QUIET window (19/19 arms probe-pre/post 3.3-3.5s — all QUIET, sibling clear
throughout, w0 anchor 43.39 ≥ 40 floor). Verdict-grade: controls ≥ 15 t/s ✓,
drift ≤ 10% ✓ (3.09% / 1.88%), all-arms-QUIET ✓.

| set | ctrl (t/s) | treat (t/s) | ratio | min ctrl-exclusion |
|---|---|---|---|---|
| −p 0 −n 128 (baseline-match; first-token lazy-repack cost in treat) | 41.37 / 42.15 / 40.87 / 41.76 / 41.06 → mean **41.44** | 40.82 / 44.61 / 42.61 / 43.81 / 41.25 → mean **42.62** | **+2.84%** | +2.49% |
| −p 128 −n 128 (steady; repack lands in pp; **the real-decode number**) | 43.86 / 43.99 / 43.17 → mean **43.67** | 44.12 / 43.59 / 44.27 → mean **43.99** | **+0.73%** | +0.15% |

- **FLIP-GATE (steady set, pre-registered)**: ratio +0.73% < +3.0% AND min
  ctrl-exclusion +0.15% < +3.0% ⇒ **STAYS-OFF** (~neutral). The −p 0 set
  (+2.84%, min-exclusion +2.49%) is also below the +3.0% bar — the verdict is
  robust to the set choice.
- **F-EP2 reference** (INT2=*** FEP2=1, −p 0): 39.58 / 42.37 → mean 40.98 ≈
  −1.1% vs the INT2=*** control — consistent with the r5 NEUTRAL verdict.
- **The modelled +13-22% did NOT materialize.** The lab's +78-131% expert-kernel
  win does not convert: decode is memory-bound elsewhere (attention, shared
  experts, dense layers, KV, and the 11.0 GiB `per_layer_token_embd` PLE
  embedding dominate the 17% expert role). Same pattern as F-EP2 (lab +42-49% →
  e2e +0.09%) and the persistent MoE kernel (NO-GO) — the expert GEMV is not the
  e2e bottleneck on this model/GPU.
- **Recommendation**: keep `GGML_SYCL_INT2` default **OFF** (same-binary knob,
  instant flip if a future model/shuffle shifts the bottleneck); the path is
  landed, correct (B=1), and one env var away.

## Follow-ups

- [x] perplexity probe (wine-trace: PPL identical to control — weak signal;
      natural-language corpus pending)
- [ ] per-128 IQ2 repack (PQ2_0-native structure on the IQ2 codebook)
- [ ] s4 IQ2_XS fix (the s4 arm breaks on IQ2_XS — lab follow-up 3)
- [ ] IQ2_S / IQ3_XXS expert coverage (the blk 24-39 layers fall back today)
- [ ] grouped int2 kernel (exact pp/batch>1 serving)