# KV-quant A/B — pre-registration (committed BEFORE measurement)

Research lever #3 (docs/FRESH-LEVERS-20261213.md): KV cache quantization
q8_0/q4_0 with FA_DPAS (`-ctk`/`-ctv`). Model: Qwen4-35B-A3B-UD-IQ2_XXS
(part 00001-of-00002, `-ngl 99`). Host: B50 card1 (Xe2/BMG), guest
gpu-host, tree `~/llama.cpp_mainline` @ 3fa2d131d (branch
gate-up-merge — the dispatch-ceiling lane's landed state; GGML_FUSE_GATE_UP
default ON), build GGML_SYCL_F16=ON + AVX2 host-passthrough. Binary FROZEN
snapshot `~/arc-infer-kv/bin-snapshot` (libggml-sycl sha256 6cfcaf1b416650a5…,
llama-bench 0a58d1fe7e905727…; RUNPATH caveat — LD_LIBRARY_PATH pins the
snapshot libs). Baseline anchor: tg128 45.16 ± 0.08 (653ee8573 f16-avx2,
QUIET) — context only; the w0 arm RE-STAMPS the window on this build.

## 1. Mechanism (source-verified)

- fattn.cpp:257 (guest tree): "q4_0 / q8_0 K/V decode and small batches on
  Xe2: read the cache directly, no F16 copy of K and V" → BEST_FATTN_KERNEL_DPAS
  (fattn-dpas.cpp; Xe2 s8×s4 DPAS, head dims 64/96/128/256/512 — model head_dim
  256 ✓, GQA 16q/2kv = ratio 8 ≤ 32 ✓, decode Q->ne[1]=1 ≤ 31 ✓).
- f16 KV decode → VEC kernel (BMG D=256 single-query vector path). The A/B is
  therefore VEC-f16-cache vs DPAS-q8/q4-cache — the exact serving comparison.
- Prefill (Q->ne[1] ≥ 32): ONEDNN/MKL paths dequant non-F16 KV to F16 for GEMM
  — pp numbers are secondary (reported, not gated).
- W4 sparse FA (master ON, zero-config) fires at 32k+ (n_kv ≥ ~4.6k); short-ctx
  arms are dense (DPAS/VEC). Depth arms carry the sparse interaction — recorded.
- KV bytes/token (arch): 11 full-attn layers × 2 (K,V) × 2 kv heads × 256 dim:
  f16 = 22,528 B = 22.0 KiB; q8_0 = 34 B/32-elem block → 11,984 B = 11.7 KiB
  (×1.88 capacity); q4_0 = 18 B/32 → 6,336 B = 6.19 KiB (×3.56 capacity).
  Measured f16 anchor 20.25 KiB/token (w4-ext W1 ladder) — band, not point.

## 2. Window discipline + gates (pre-registered)

- VERDICT-GRADE QUIET = 12 CONSECUTIVE sha256-1GB probes ≤ 6.2s + sibling clear
  at both points (the task's window definition). Sibling mesh: ngram-spec lane
  (active on host) + dispatch-ceiling (landed) — ps-check per arm, overlap
  stamped (sibling_active), NOT auto-voiding; the bar decides.
- All-arms-QUIET band: every final arm probe-post ≤ 6.2s; ONE pre-registered
  re-run per violator (max 2 total, -b2 label).
- Control gates: w0 ≥ 40 t/s (post-tuning healthy class ~45) AND control drift
  ≤ 10% across rounds. w0 < 40 → window-SUSPECT caveat + REPORT-ONLY cap.
- Flip bands (report-only): q8_0 RECOMMEND-ON iff verdict-grade AND short-ctx
  ratio ≥ −3.0% AND min depth ratio (32/64/96k) ≥ 85% AND PPL delta ≤ +0.5%
  AND 140k×2 FEASIBLE. q4_0 capacity-option iff min depth ratio ≥ 80% AND PPL
  delta ≤ +1.5% AND (96k×8 OR 140k×4) FEASIBLE.
- Depth caveat (task): A100 showed 55%-of-f16 decode at 64K from per-step
  dequant; Xe2 FA_DPAS reads quantized KV directly — measure 32k/64k/96k.

## 3. Arm set (same frozen binary all arms — flag-only A/B)

- smoke: GGML_SYCL_MKL_FA_DEBUG=1 census, q8_0 + f16, -p 512 -n 8 (DPAS/VEC
  kernel-name proof).
- w0: f16 -p 512 -n 128 (window anchor, floor 40).
- verdict set: rounds r=1..4 of [f16, q8_0, q4_0], -p 512 -n 128 -r 1 (12 arms;
  4 samples/tier across the window; strict rotation cancels drift).
- depth set: for ctx ∈ {32768, 65536, 98304}: [f16, q8_0, q4_0], -p ctx -n 128
  -r 1 (9 arms; the depth-penalty measurement; single rep, same-window ratios).
- completion: llama-cli --temp 0 -n 24 per tier (greedy divergence check).
- PPL: llama-perplexity -f wiki.test.raw -c 512 -b 512 --chunks 32 per tier
  (the repo's chunk protocol; wiki.test.raw downloaded 2026-12-14, the sharper
  natural-language signal the int2 record flagged pending).
- frontier: server load-success cells (w4ext pattern: load rc + health + mini-gen
  = FEASIBLE; load fail = INFEASIBLE honest), per KV type.

## 4. Frontier math (MODELLED — the sweep measures)

KV budget [3.75, 5.00) GiB above the ~11.06 GiB body (w4-ext measured bracket;
f16 servable total-KV >196,608 ≤262,144 tokens). Scaling by per-token KV bytes:

| type | KiB/tok | modelled servable bracket |
|---|---|---|
| f16  | 22.0  | (196,608, 262,144] (measured, w4-ext) |
| q8_0 | 11.7  | (~336k, ~448k] → frontier ~2× |
| q4_0 | 6.19  | (~636k, ~847k] → frontier ~3.5× |

Cells (label:np:ctx_slot:type; total = np×ctx_slot), ascending:

| cell | np | ctx/slot | total tokens | KV GiB (type bytes) | PREDICTION |
|---|---|---|---|---|---|
| P0 | 1 | 8,192 | 8,192 | 0.16-0.18 | FEASIBLE (device-health preflight) |
| Q32_8 | 8 | 32,768 | 262,144 | 2.9 (q8_0) | FEASIBLE (f16 INFEASIBLE — np8@32k unlock) |
| F140_2 | 2 | 143,360 | 286,720 | 6.0 (f16) | INFEASIBLE (w4 boundary re-stamp) |
| Q140_2 | 2 | 143,360 | 286,720 | 3.2 (q8_0) | FEASIBLE (the headline 140k×2 cell) |
| T140_2 | 2 | 143,360 | 286,720 | 1.7 (q4_0) | FEASIBLE |
| Q96_4 | 4 | 98,304 | 393,216 | 4.4 (q8_0) | UNCERTAIN (boundary) |
| Q64_8 | 8 | 65,536 | 524,288 | 5.9 (q8_0) | INFEASIBLE (above modelled ceiling) |
| T64_8 | 8 | 65,536 | 524,288 | 3.1 (q4_0) | FEASIBLE (np8@64k unlock) |
| T140_4 | 4 | 143,360 | 573,440 | 3.4 (q4_0) | FEASIBLE |
| T96_8 | 8 | 98,304 | 786,432 | 4.7 (q4_0) | UNCERTAIN (boundary) |
| T64_16 | 16 | 65,536 | 1,048,576 | 6.2 (q4_0) | INFEASIBLE (np16 probe — "only if it fits") |

Residuals NOT in the per-token term (budget consumers, recorded): SSM/GDN state
(30 layers, per-slot fixed), hyper-connections, indexer cache detail
(compress_ratios=4 unresolved), compute/graph buffers (~0.5-1.5 GiB, scales
with np), fragmentation. The measured bracket, not the math, is the answer.

## 5. Exit

rc: 0 = campaign complete | 2 = DEFERRED (no clean window in cap) | 3 = arm-band
violation standing | 4 = WEDGE-ABORT. Record: results/kv-quant/README.md.
PR (no self-merge). Labelled numbers: MEASURED (this campaign) vs MODELLED
(frontier math) vs ANCHOR (45.16, prior build).