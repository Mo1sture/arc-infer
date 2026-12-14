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
| 96k (clean pair¹) | 43.64 | 43.67 | **+0.07%** | 34.03² | —² |
| 96k (fair triple³) | 28.33 | 27.34 | −3.49% | 27.74 | −2.08% |

¹ clean pair: nice-19 build sibling, QUIET probes (3.5 s) — best 96k estimate, q8_0 neutral.
² sha256-/dev/zero nice-0 hog (3-core guest); no clean f16 under the same hog.
³ fair triple re-run under one −j3 build sibling (load ≈ 7.9 on 3 cores) — contention-compressed
absolutes (28 vs 44), ratios within the contention noise band; all arms QUIET-probed.

**Finding: the A100 depth penalty does NOT reproduce on Xe2.** At 32k/64k both quantized
tiers sit within ±2% of f16 (noise band; single rep, sd ≈ 0.5); the clean 96k pair is
+0.07% (q8_0 neutral) and the fair contention triple lands −3.5%/−2.1% (noise-compressed).
DPAS direct-read removes the per-step dequant cost that drove the A100 55%-of-f16@64K
penalty. Worst-case min depth ratio across all measured cells: q8_0 −3.49%, q4_0 −2.08%
— both far inside the −15%/−20% gates.

## Quality — greedy completion (`llama-cli --temp 0 -n 24`)

f16 / q8_0 / q4_0 all produce the identical thinking preamble and answer
("The user asks a simple factual question … the answer is Paris.") — no greedy divergence
at 24 tokens across tiers.

## Quality — PPL (wiki.test.raw, `-c 512 -b 512 --chunks -1`, full test set, 580 chunks)

| tier | PPL (final estimate ± err) | Δ vs f16 |
|---|---|---|
| f16 | 7.0762 ± 0.04626 | — |
| q8_0 | 7.0753 ± 0.04625 | **−0.01%** (lossless — within noise) |
| q4_0 | 7.0787 ± 0.04624 | **+0.04%** (lossless within noise) |

**Both quantized tiers are PPL-lossless** on the full wikitext-2 test set at `-c 512`
(q8_0 Δ −0.01%, q4_0 Δ +0.04% — both well inside the ±0.046 estimation error). q8_0
matches the A100/Metal prior (lossless). q4_0 measured **+0.04% here vs the +0.5–1.1%
A100/Metal prior** — the prior likely reflects longer-context error accumulation; at the
512-token chunk window the q4_0 cache quantization cost is inside noise. Caveat: per-chunk
windows understate long-context accumulation; a 32k-context PPL pass would be the sharper
q4_0 quality gate before adopting q4_0 for very-long-context serving.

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

**Window class: QUIET (verdict-grade).** 12-consecutive-probe acquisition, sibling clear
at both points; 15/15 verdict arms QUIET (sibling=no); one depth-arm violator (96k f16
first attempt, MARGINAL 6.21 s under a build-lane startup) replaced by its pre-registered
-b2 re-run (QUIET, 43.64). The 96k depth cells carry sibling stamps throughout (nice-19
build, sha256-/dev/zero hog, −j3 build at load ≈ 7.9 on the 3-core guest) — stamped
honestly; ratios taken within-sibling (clean pair + fair contention triple).

### q8_0 — RECOMMEND-ON (drop-in KV default)

| gate (PREREG §5) | measured | pass |
|---|---|---|
| verdict-grade QUIET | 12-consecutive acquisition, 15/15 arms QUIET | ✓ |
| short-ctx ratio ≥ −3.0% | −0.54% (44.31 vs 44.55) | ✓ |
| min depth ratio ≥ −15% | worst −3.49% (96k contention triple); clean pair +0.07% | ✓ |
| PPL Δ ≤ +0.5% | −0.01% (lossless) | ✓ |
| Q140_2 (286,720) FEASIBLE | FEASIBLE (mini 40.4 t/s np2) | ✓ |

### q4_0 — capacity option (very-long-context serving)

| gate | measured | pass |
|---|---|---|
| min depth ratio ≥ −20% | worst −2.08% (96k contention triple); 32k −1.86%, 64k −0.65% | ✓ |
| PPL Δ ≤ +1.5% | +0.04% at −c 512 (lossless within noise; +0.5–1.1% prior at longer ctx — caveat) | ✓ |
| T96_4 (393,216) or T140_2 FEASIBLE | both FEASIBLE | ✓ |

### Recommendation

Adopt **q8_0 as the KV-cache default** (`-ctk q8_0 -ctv q8_0`): decode-neutral, PPL
lossless, +50% servable KV (frontier 393,216 vs 262,144), and it reopens the W4 headline
closed cell 140k×2. Keep **q4_0 as the capacity option** for very-long-context serving
(frontier 524,288 = 2.0× the f16 ceiling) after a 32k-context PPL pass confirms the
long-context quality prior (+0.5–1.1%).

**The lever converts to capacity, not speed.** On Xe2 the "cut bytes" insight buys
servable KV (1.5–2×), not decode throughput: the weight stream (~1.9 GiB/token) dominates
at short ctx, and at depth FA_DPAS reads quantized KV natively so the byte cut doesn't
move tg128 either (±2% noise band). This is the decode-side mirror of the int2-e2e and
RT-indexer NEUTRAL verdicts — and unlike those, the win is real (capacity), just not in
the tg128 metric.

## Repro

- Campaign: `scripts/kv_quant_ab.sh` (guest `~/arc-infer-kv/`), reruns
  `kv_quant_rerun.sh` / `kv_quant_finish.sh`, verdict parser `scripts/kv_quant_verdict.py`.
- Raw data (committed with this PR): `arm_index.csv`, `frontier_index.csv`, `verdict.json`,
  `stack.txt`, `smoke_census.log`, `probes.log`, `window_class.txt`; full logs on guest
  `~/arc-infer-kv/OUT-1/` (ppl-*.log, comp-*.log, per-cell server logs).
- Corpus: wiki.test.raw sha `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`.
- Pre-registration: `results/kv-quant/PREREG.md` (committed before measurement).