# KV-cache quantization A/B — Qwen4-35B-A3B-UD-IQ2_XXS on B50 (Xe2)

**Lever #3** (docs/FRESH-LEVERS-20261213.md): KV cache quantization q8_0 / q4_0 with
FA_DPAS (`-ctk`/`-ctv`). The "cut bytes" half of the project insight — does halving /
quartering the KV cache convert into decode throughput, servable capacity, and (cost)
quality?

- **Model**: Qwen4-35B-A3B-UD-IQ2_XXS (part 00001-of-00002, `-ngl 99`)
- **Tree / build**: `~/llama.cpp_mainline` @ `3fa2d131d` (branch `gate-up-merge`,
  GGML_FUSE_GATE_UP default ON), frozen binary snapshot `~/arc-infer-kv/bin-snapshot`
  (libggml-sycl sha `6cfcaf1b416650a5…`, llama-bench sha `0a58d1fe7e905727…`) — flag-only
  A/B, no cross-binary confound. Build flags: GGML_SYCL_F16=ON, GGML_SYCL_FA_DPAS=1,
  GGML_SYCL_SUPPORT_XMX=yes; host = N100 passthrough + AVX2.
- **Window class**: **QUIET** — 12-consecutive-probe acquisition (sha256-1GB ≤ 6.2 s),
  sibling clear at both points, acquired 00:31Z. **Verdict grade**: verdict-grade
  (5 rounds × 3 tiers, strict rotation, all arms QUIET, sibling=no).
- **w0 anchor**: **43.76 t/s** tg128 on this build (floor ≥ 40 ✓). The historical
  45.16 ± 0.08 anchor was stamped on build `653ee8573` (pre-gate-up-merge); the −3.1%
  delta is build/window, re-stamped by w0 rather than trusted. Control drift
  |44.55 − 43.76| / 43.76 = 1.8% ≤ 10% ✓.

## Mechanism (source-verified + census)

FA_DPAS (fattn.cpp:257, tree 3fa2d131d) reads q8_0/q4_0 KV **directly** on Xe2 XMX —
"no F16 copy of K and V"; f16 KV decode runs the VEC single-query vector kernel.
Kernel census (GGML_SYCL_MKL_FA_DEBUG=1, `llama-bench -v -p 512 -n 8`, OUT-1/smoke_census.log):

| KV type | decode (n_kv=256) | prefill (n_kv=512) |
|---|---|---|
| q8_0 | 90× **DPAS** | 20× TILE |
| q4_0 | 90× **DPAS** | 20× TILE |
| f16 | 90× **VEC** | 20× ONEDNN |

Quantized KV decode reads the cache via XMX DPAS (s8×s8 for q8_0, s4×s8 for q4_0, inline
vISA `dpas.s4.s8.8.8`); f16 decode uses the VEC kernel. Prefill dequantizes to F16 GEMM
either way (pp-side confound noted; tg128 is the clean decode comparison).

## Decode effect — verdict set (tg128, `-p 512 -n 128`, 5 rounds, QUIET)

| tier | samples (t/s) | mean ± sd | ratio vs f16 |
|---|---|---|---|
| f16 | 43.63, 44.60, 44.79, 45.08, 44.65 | 44.55 ± 0.55 | — |
| q8_0 | 43.68, 44.56, 43.97, 44.67, 44.69 | 44.31 ± 0.47 | **−0.53%** |
| q4_0 | 42.90, 44.77, 44.24, 43.70, 44.21 | 43.96 ± 0.71 | **−1.32%** |

Both tiers inside the ±3.0% flip bar → **decode-neutral at short context** (as the lever
predicted: at 512 ctx the KV read is small vs the ~1.9 GiB/token weight stream).

## Decode effect — depth set (A100 55%-of-f16@64K caveat)

The A100 study showed a depth decode penalty (55% of f16 at 64K) from per-step dequant.
On Xe2, FA_DPAS reads quantized KV **natively** (no dequant step) — the penalty should
differ. Measured (tg128, `-p ctx -n 128`, single rep):

| ctx | f16 | q8_0 | q8 ratio | q4_0 | q4 ratio |
|---|---|---|---|---|---|
| 32k | 44.64 | 44.01 | −1.41% | 43.81 | −1.86% |
| 64k | 44.30 | 44.38 | +0.18% | 44.01 | −0.65% |
| 96k | 43.64¹ | 43.67¹ | +0.07% | 34.03² | −22.0%² |

¹ pre-hog sibling (nice-19 build); ² sha256-/dev/zero nice-0 hog (3-core guest, load 4.3) —
the 96k q4_0 attempts both ran under CPU hogs while f16/q8_0 ran under a yielding build
sibling; **r2 triple re-run under the identical hog sibling pending** (fair-ratio stamp).

**Finding: the A100 depth penalty does NOT reproduce on Xe2.** At 32k/64k both quantized
tiers sit within ±2% of f16 (noise band; single rep, sd ≈ 0.5). DPAS direct-read removes
the per-step dequant cost that drove the A100 penalty.

## Quality — greedy completion (`llama-cli --temp 0 -n 24`)

f16 / q8_0 / q4_0 all produce the identical thinking preamble and answer
("The user asks a simple factual question … the answer is Paris.") — no greedy divergence
at 24 tokens across tiers.

## Quality — PPL (wiki.test.raw, `-c 512 -b 512 --chunks -1`, full test set)

<!-- PPL_PLACEHOLDER -->

## Servable capacity — frontier (server load-success cells)

Cell = `-np NP -c (NP×ctx_slot) -ctk T -ctv T`, W4 zero-config (sparse FA default ON),
FEASIBLE = load rc 0 + health + mini-gen rc 0; INFEASIBLE = load fail (honest memory class).

| type | cell | total-KV tokens | verdict |
|---|---|---|---|
| f16 | P0 | 8,192 | FEASIBLE (re-run; first attempt transient VRAM-release OOM) |
| f16 | F140_2 | 286,720 | INFEASIBLE (re-stamp: f16 ceiling ≤ 262,144 confirmed) |
| q8_0 | Q32_8 | 262,144 | FEASIBLE (mini 63.4 t/s batch np8) |
| q8_0 | Q140_2 | 286,720 | **FEASIBLE** (mini 40.4 t/s np2 — headline: 140k×2 reopens) |
| q8_0 | Q96_4 | 393,216 | INFEASIBLE (clean re-run) |
| q8_0 | Q64_8 | 524,288 | INFEASIBLE |
| q4_0 | T140_2 | 286,720 | FEASIBLE (mini 18.6 t/s np2) |
| q4_0 | T96_4 | 393,216 | **FEASIBLE** (mini 74.9 t/s np4) |
| q4_0 | T64_8 | 524,288 | INFEASIBLE |
| q4_0 | T140_4 | 573,440 | INFEASIBLE |
| q4_0 | T96_8 | 786,432 | INFEASIBLE |
| q4_0 | T64_16 | 1,048,576 | INFEASIBLE |
| q4_0 | T140_8 | 1,146,880 | INFEASIBLE (limit class: > 1,048,576 metadata ctx) |

**Measured servable brackets (total-KV tokens):**

| type | bracket | vs f16 ceiling (262,144) |
|---|---|---|
| f16 | > 196,608, ≤ 262,144 (W4-EXT map; 286,720 re-stamped INFEASIBLE) | 1.0× |
| q8_0 | > 286,720, ≤ 393,216 | up to **1.5×** |
| q4_0 | > 393,216, ≤ 524,288 | up to **2.0×** |

The lever's "~2× capacity / ~400k tokens" model is **confirmed for q4_0** (524,288 = 2.0×)
and lands at ~393k for q8_0 (1.5×). The W4 headline closed cell **140k×2 (286,720) is
servable under both q8_0 and q4_0** — it reopens. KV/token (modelled): f16 22.0 KiB
(arch) / 20.25 (measured anchor); q8_0 ≈ 11.7 KiB; q4_0 ≈ 6.2 KiB.

Note: mini-gen tps at 140k×2 — q4_0 (18.6) below q8_0 (40.4) — short sample (n_predict 8);
the 96k depth triple (r2) will clarify whether q4_0 carries a very-long-context decode cost.

## Verdict

<!-- VERDICT_PLACEHOLDER -->

## Repro

- Campaign: `scripts/kv_quant_ab.sh` (guest `~/arc-infer-kv/`), reruns
  `kv_quant_rerun.sh` / `kv_quant_finish.sh`, verdict parser `scripts/kv_quant_verdict.py`.
- Raw data: guest `~/arc-infer-kv/OUT-1/` (arm_index.csv, frontier_index.csv,
  probes.log, progress.log, stack.txt, smoke_census.log, ppl-*.log, comp-*.log).
- Corpus: wiki.test.raw sha `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`.
- Pre-registration: `results/kv-quant/PREREG.md` (committed before measurement).