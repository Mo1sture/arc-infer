# VAL-DECODE-PATHOLOGY: per-op device timing verdict (GGML_SYCL_OPTIME)

Date: 2026-12-08 · Host gpu-host · llama.cpp b12992 (0570c9701) · build-sycl incremental rebuild with opt-in patch
Models: VAL = Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3 (26.7 GB, prod 1.8-3.0 t/s) · UD = Qwen4-35B-A3B-UD-IQ2_XXS part-1 (prod 30-36 t/s)
Method: `GGML_SYCL_OPTIME=1` per-op timing patch in ggml-sycl.cpp + tg128 `-p 0 -n 128 -r 1 -ngl 99 -fa 1` benches (both models, GPU exclusive).

## VERDICT

**Expert hypothesis (suspect #1: iq3_s/iq3_xxs mul_mat_id): REFUTED.**
**True root cause: `blk.1.ple_conv1d.weight` — a SINGLE bf16 MUL_MAT (GEMV) per token, shape src0 [4,1,8192] → dst [1,1,8192] (64 KB of weights) — median 637 ms/token = 83.9% of VAL's steady-state device time. UD's f16 twin of the identical shape runs 0.483 ms — the bf16 path is 1319x slower.**

| steady-state (per-token medians) | VAL ms/tok | UD ms/tok | ratio |
|---|---|---|---|
| **ple (ple_conv1d + ple_value)** | **641.1 (83.9%)** | 0.6 | **~1000x** |
| ungrouped small ops + timing floor | 54.4 | 62.9 | ~1 (common-mode floor) |
| router (ffn_gate_inp f32 x40.3) | 15.9 | 19.9 | 0.8 |
| experts (iq3_s/xxs vs iq2, 120.9 calls) | 19.0 | 15.5 | **1.23** (= byte-traffic ratio, healthy) |
| hc_up (q8_0-plain vs q4_K-DMMV) | 5.4 | 9.1 | 0.6 (UD-side slow, not a VAL issue) |
| hc_inject | 6.5 | 7.0 | ~1 |
| shared_experts (q5_K vs q8_0) | 6.2 | 6.8 | ~1 |
| qkv_gate q4_K (IDENTICAL control) | 5.0 | 4.5 | 1.1 (measurement variance — control passes) |
| ssm_beta_alpha (bf16 vs q8_0) | 3.2 | 2.3 | 1.4 (+ spike tail, see below) |
| ssm_out (q5_K vs q6_K) | 2.9 | 3.1 | ~1 |
| attn_qkv (q5_K vs q6_K) | 2.4 | 2.7 | ~1 |
| output.weight (q6_K vs q5_K) | 2.0 | 1.7 | 1.2 — 148 GB/s both, healthy |
| **TOTAL** | **763.9** | **136.1** | 5.6 (serialized-run scale) |

**VAL minus ple_conv1d = 122.8 ms/tok ≈ UD's 135.5 ms/tok (difference is the common-mode floor) → every other VAL role already runs at UD-class rates. Fixing ple_conv1d alone should restore VAL to ~UD decode rates (~30 t/s class, +8-15x).**

## ple_conv1d evidence (raw per-call µs, n=129 = 128 tok + 1 warmup)

- VAL (bf16): min 313,887 · p25 563,045 · **median 637,219** · p75 774,739 · max 2,903,177 — EVERY call ≥314 ms, high variance, no fast tail. 1 call/token (blk.1 only).
- UD (f16, same [4,1,8192] shape): min 239 · **median 483** · max 428,097 (first-call one-time prep only) — steady state 0.24-0.48 ms.
- Both models also carry `ple_value.weight [2048,2048] bf16` (1 call/tok): VAL median 117 µs (fast), UD first-call 5.6 s one-time PLE prep then ~0.16 ms. So bf16 is NOT universally slow — it is the **[4,1,8192] GEMV shape in bf16** that is pathological (ne0=4 tiny-K and/or ne2=8192 batch dim).
- Scale sense: 637 ms ≈ 8192 × 78 µs — consistent with a per-batch-iteration launch+sync loop or a per-call host-side conversion in the bf16 dispatch path for this shape, not bandwidth (64 KB of weights). Mechanism needs source-level confirmation in the ggml-sycl mul_mat family (bf16 eligibility/dispatch for this shape class); the timing is conclusive either way.
- Prior eliminations now explained: op-count census couldn't see it (both models: identical 1 call/token — a RATE difference at identical shape/count); -ot PLE probes missed it (single small tensor, ~700 ms/token split penalty masked any change); debug-log decomposition saw the total (VAL device ≈560 ms/tok) but no per-op timing existed. This measurement is exactly the missing piece.

## Production-kernel-rate matrix (the co-design dataset)

Full per-role tables (BOTH models, every role, calls/tok, per-call med/mean/p95, ms/tok, per-token medians, implied GB/s):
- `agg_VAL.txt` / `agg_VAL.csv` — VAL, sorted by ms/tok desc
- `agg_UD.txt` / `agg_UD.csv` — UD control
- `agg_matrix.txt` — both tables + cross-model group comparison
Headline rates: experts VAL iq3_s ~19-24 GB/s (432 MiB/tok) vs UD iq2 ~15.5-18.8 ms/tok; output q6_K 148 GB/s vs q5_K 150 GB/s; qkv_gate q4_K 70-83 GB/s; hc q8_0-plain 31.8 GB/s vs UD q4_K-DMMV 10.0 GB/s (UD's DMMV subpath is SLOWER than VAL's plain q8_0 — a UD-side co-design item, not a VAL pathology).

## Secondary findings

1. **ssm_beta_alpha bf16 (VAL)**: mean 35.1 ms/tok vs median-token 3.2 — 19 calls >1 ms (multi-ms spikes, max-tail). Second bf16-related pathology (q8_0→bf16 via to_fp16 DMMV per investigation notes). ~4% of VAL — worth a follow-up, not the main event.
2. **Router ffn_gate_inp (f32, 40.3 calls/tok)**: 15.9-19.9 ms/tok in BOTH models — the largest steady non-pathology cost after experts; a quant/fusion opportunity for the co-design memo.
3. **One-time first-token costs** (both models): UD ple_value 5.6 s, UD ple_conv1d 0.43 s, VAL ple_conv1d first call 1.2 s, VAL hc_attn_down_inject 72 ms — visible in mean-vs-median gaps; medians/per-token medians filter them.
4. **UD hc_up q4_K-DMMV (10.5 ms/tok) slower than VAL hc q8_0-plain (6.2 ms/tok)** at similar shapes — the "quantize_row_q8_1 DMMV subpath" UD uses is not paying off vs plain q8_0; investigate for the engine.

## Method + caveats (read before quoting absolute numbers)

- Patch: `ggml_sycl_optime_guard` RAII in `ggml_backend_sycl_graph_compute_impl` (ggml-sycl.cpp, +73 lines, final diff `optime.diff`): ctor drains queue + records t0; dtor drains + logs us. Covers ALL dispatch paths (generic fuse, 10+ specific fusions, compute_forward) — one guard per node, zero change when env unset. No-op verification is PARTIAL: VAL prod re-run (OPTIME unset) = 0.97 t/s vs VAL OPTIME run 1.01 t/s (parity within 4% — the guard-disabled path adds nothing measurable at VAL's cost scale), but see Host-state anomaly below: today's prod absolutes sit below the recorded baselines for BOTH models for host reasons, so the patched binary's no-op-ness vs the ORIGINAL stock baseline could not be confirmed today. UD prod (8.06-8.89) vs UD OPTIME (3.75) shows the expected serialization penalty when the env IS set.
- **v1 attempt failed and is preserved** (`optime_v1_events.diff`, `*_run_v1_events.log`): empty-event bracket (submit ev before/after op, wait both, host wall between) measured ~0 µs for every op — on this stack (dpct default_queue, oneAPI 2026.1) empty-kernel events do NOT order behind the op's kernels (out-of-order completion), while wall time was still ~194 ms/tok (UD) — proving host serialization, not device work, dominated. v2 = mission-sanctioned fallback: per-op queue drain + host wall.
- **Bias (v2)**: each measured window includes host kernel-launch (~10-20 µs) + two drain wakes (~20-80 µs) → per-op floor ~20-80 µs (observed min 22 µs; trivial ops cluster 50-80 µs). Serialized wall: UD 267 ms/tok (3.75 t/s), VAL 990 ms/tok (1.01 t/s) vs prod 28-33 / 333-555 — the floor (~130-190 ms/tok over 2421 logged nodes/tok) inflates absolute totals ~1.2-2x, common-mode across models (op counts identical: 2421.6 nodes/tok both). Role attribution and the 1319x type ratio are measured under identical conditions and are robust; per-role ms/tok = true work + calls×floor (≤7 ms for the 120-call expert group).
- Token-split: anchor = output.weight MUL_MAT (1/forward, 129 occurrences incl. warmup) → clean per-token groups; tokmed = median of per-token role sums (filters first-token one-time costs).
- Byte budgets: VAL exact from investigation (experts 432, output 335, ssm_out 166, hc_up 189, qkv_gate 420, attn 81, shared 81, beta_alpha ~3-5 MiB); UD entries are bpp-ratio derivations (~) — marked in table notes. GB/s = MiB/tok ÷ ms/tok × 1.048576.
- Logs: 310K lines/run (250K op lines + bench output). Aggregator: `op_aggregate.py` (stdlib only).

## Host-state anomaly (prod re-runs came in BELOW recorded baselines — read before quoting absolutes)

Prod re-runs today (patched binary, OPTIME unset, GPU exclusive, host otherwise idle):
VAL tg128 = 0.97 t/s (recorded baseline 1.8-3.0) · UD tg128 = 8.89 then 8.06 t/s (recorded 30-36).
BOTH models ~2-4x below baseline => host state changed since the investigation's measurements; not model-specific. Evidence:
1. **Decode-time disk refaults**: 1 Hz /proc/PID/stat sampling of a UD bench (`UD_prod2_majflt.txt`, `UD_prod2.log`) shows majflt climbing ~1400/s throughout the tg phase (4008 -> 11281 over 8 s; flat at 4007-4008 during load), RSS oscillating 223->307 MB. The investigation's elimination run measured majflt ~1/s (warm page cache). Host has 9.4 GB RAM vs 23-27 GB mmap'd model files; kswapd0 active; today's ~1 h of icpx builds churned the cache. The PLE/n-gram working set (~700 KB/token ≈ 174 pages) is being re-read from NVMe per token => tens of ms/token added to BOTH models.
2. **CPU performance state suspect, unverifiable in-guest**: no cpufreq sysfs (KVM guest); /proc/cpuinfo pinned at 806.4 MHz both idle AND under a 3-way load — either host vCPUs are capped/low-P-state now, or the guest's frequency reporting is frozen. If vCPUs really run ~4x slower than the investigation era, host-dispatch-bound decode (UD: 2421 launches/token) scales ~proportionally => exactly the observed UD 8-9 vs 30-36 t/s.
3. dmesg: no xe resets/faults/wedged messages during today's runs (apparmor noise + benign drm_atomic vblank warnings only); device enumerated healthy (17095M, driver 1.18.40196+15). No in-guest recovery actions taken (per incident rules).

Implication for this memo: absolute per-op ms (incl. ple_conv1d's 637 ms) may be inflated by host-state factors — slow host dispatch stretches every serialized window, and if the bf16 path is a per-element launch loop, 8192 launches x ~78 us at low clock fits 637 ms exactly. The VERDICT is unaffected: both models were measured back-to-back under identical conditions with the same instrument; ple_conv1d(bf16) vs its f16 twin (1319x) and the 1.23x expert ratio are within-run comparisons. Re-measure absolutes once the host is back to baseline (warm cache + normal CPU P-state).

## Repro

```
ssh ubuntuai@gpu-host
cd ~/llama.cpp_mainline && git diff   # = kernel-lab/optime/optime.diff (v2)
cd ~/kernel-lab/optime && ./run_optime_bench.sh VAL ~/models/Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3.gguf
./run_optime_bench.sh UD ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
python3 op_aggregate.py agg 128 UD UD_run.log VAL VAL_run.log
```
Build: `build3.sh` (incremental build-sycl; ggml-sycl.cpp.o via ccache ~30 s, relink ~3 min). Stock binary preserved: `llama-bench-stock-b12992`; stock build-sycl was REPLACED by the patched build (reproducible: `git stash` the patch + rebuild). The aborted separate-dir attempt (`build-optime/`, full-tree icpx rebuild — 3-core box, ~50 SYCL TUs all ccache-miss, killed at 19% after ~40 min) was removed to free disk; its lesson: incremental in-place is the only viable rebuild path on this host.

## Recommended next steps

1. Source-level: in ggml-sycl mul_mat family, find the bf16 dispatch for MUL_MAT ne=[4,1,8192]×[8192] (B=1 GEMV, batch dim 8192) — identify why bf16 takes a ~78 µs/iteration path while f16 does not (eligibility predicate, per-iteration sync, or host-side conversion per call).
2. Reproduce in kernel-lab at the exact shape/layout (harness exists; add bf16 vs f16 arm for [4,8192]→[8192] B=1).
3. Model-side workaround to test NOW: re-quantize/recast ple_conv1d to f16 (UD-style) in the VAL GGUF → expect VAL decode to jump to UD class (all remaining roles already match UD within 1.23x).
4. Follow-ups: ssm_beta_alpha bf16 spikes; router f32 cost (both models); UD hc q4_K-DMMV vs q8_0-plain inversion.
