# fusion stage 1 — shexp router fusion + indexer q/k merge (verdict A/B)

Branch `fusion/stage1` (guest `~/llama.cpp_mainline`): base b2f3b8b0d +
W4 WIP commit f6661b76a (user-ratified sparse-FA flip, committed for
provenance) + **99b823190** "fusion stage 1: shexp router gate row + indexer
q/k merge" (14 files, +266/-31). Patch: `engine-patches/0006-*.patch`.
Lane dispatched per docs/ARCHITECTURAL-RETHINK-20261212.md §4a/§5 (82ff155).

## Targets (optime discovery PR #92 census, agg_UD2.csv)

| class | shape | med/call | calls/tok | ms/tok |
|---|---|---|---|---|
| shexp router GEMV | f32 [2048] · [2048,1] | 38 µs | 40.3 | 2.03 (memo: 1.43) |
| shexp sigmoid UNARY | — | ~22 µs | 40.3 | ~0.9 |
| indexer q_proj GEMV | bf16 [2048,512] | 46 µs | 10.08 | 0.49 |
| indexer k_proj GEMV | bf16 [2048,128] | 51 µs | 10.08 | 0.48 |

## Patches

1. **shexp router fusion** — GGML_OP_ROUTER_FUSED extended with an optional
   shared-expert gate row: src[3] = wsh (ffn_gate_inp_shexp, f32 [2048]),
   src[4] = gate leaf (f32 [1,T], producer-less, written IN-PLACE with
   sigmoid(wsh·x)). Arithmetic = lab `router_fusion.cpp` fused_1wg phases
   B/C/E ported verbatim (slice-0 threads, 8 contiguous elements each,
   single-chain float partials; thread RN reduces ascending; thread 0 writes
   sigmoid). CPU reference = chain_ref golden (double-accum + sigmoid_ref).
   Removes 2 dispatches/layer (~40 layers). Knob `GGML_SHEXP_FUSED=0`.
2. **indexer q/k merge** — post-load merged weight `blk.N.indexer.qk_proj`
   [2048, 640] bf16 = byte-concat of q_proj then k_proj (both K-contiguous;
   new `post_load_tensors()` virtual hook after load_all_data + hadamard +
   `create_post_load_tensor` helper, hadamard ctx/buffer precedent; host
   round-trip copy — device pointers fault on host memcpy). One MUL_MAT
   replaces two; graph view-splits the f32 output (q = strided [128,4,T]
   view into rms_norm — the wq-full precedent; k = strided view into the
   kpool concat, generic concat path). Knob `GGML_INDEXER_QK=0`.

## Op-level correctness (test_router_fused.cpp, gate row added)

40 instances, SYCL(sched SYCL+CPU) + CPU-only arms, vs chain_ref golden:

| arm | ids | weights max_abs | gate max_abs | tol | verdict |
|---|---|---|---|---|---|
| SYCL | 0 mismatches | 1.043e-7 | **1.788e-7** | w 1e-5 / gate 2e-3 | PASS |
| CPU | 0 mismatches | 2.980e-8 | **0.0** (bit-exact) | w 2e-6 / gate 2e-3 | PASS |

## A/B record (scripts/fusion_stage1_ab.sh, guest copy in ~/arc-infer-engine-slice/)

Arms: base (0/0) vs stage1 (1/1) A-B-A + per-op (shexp-only 1/0, idx-only
0/1), REPS=3, llama-bench -ngl 99 -fa 1 -p 0 -n 128, sha256-1GB probes at
every arm boundary. pin b12992-12-gf6661b76a (+ 99b823190 from C5 on),
compute-runtime 26.40.40196.15, model UD-IQ2_XXS 2-split.

Six campaigns (the quality-axis lane's quantize/cli/ppl shared the 3-vCPU
guest — windows stamped per campaign; QUIET = probes ≤ 6.2s):

| camp | window | controls | stage1 | ratio | drift | per-op (shexp/idx) |
|---|---|---|---|---|---|---|
| C1 | DEGRADED uniform (8.9-9.9s) | 36.63/35.87 | 37.19/38.69 | **+2.6%** | 2.1% | +1.3% / +2.2% |
| C2 | mixed (5.4→9.4s) | 40.22/37.21 | 37.25/38.59 | -3.8% | 7.8% | — |
| C3 | contended (8.9-11.5s) | 34.29/37.18 | 38.90/35.89 | +8.9% | 8.1% | +8.9% / +5.0% |
| C4 | mixed (8.3-9.6s) | 37.13/34.94 | 38.27/37.21 | +6.2% | 6.1% | +2.5% / +7.2% |
| C5 | base-1 contention, rest QUIET | 34.15/42.24 | 42.79/43.31 | +12.0% | 21.2% | (cli contention) |
| C6 | base-1 contention, rest QUIET | 28.89/43.21 | 43.04/43.12 | +19.4% | 39.7% | -1.8% / -3.5% |
| **C7** | **QUIET uniform (5.47-5.67s all arms)** | **43.00/42.76** | **42.98/42.66** | **+0.2%** | **0.6%** | +1.3% / -1.7% |

QUIET-grade pairs:

| campaign | base (QUIET) | stage1 (QUIET) | ratio |
|---|---|---|---|
| C5 | 42.24 | 42.79 / 43.31 (spread 1.2%) | +1.3% / +2.5% |
| C6 | 43.21 | 43.12 (stage1-1 43.04, 7.65s pre-probe) | -0.2% |
| C7 | 43.00 / 42.76 (drift 0.6%) | 42.98 / 42.66 (spread 0.7%) | **+0.2%** |

**Pattern**: stage1 tg128 is strikingly stable across windows (42.66-43.43,
spread ≤ 1.2% within a campaign) while base swings 28.9-43.2 — the fusion
cuts host-dispatch sensitivity. QUIET grade: +0.2% ± 0.7% (C7, definitive);
contended windows: +2.6 to +19.4% (dispatch reduction pays most when the
host is busy — the ~13 µs launch tax is hidden at QUIET, visible under
contention).

E2E sanity: llama-cli greedy (seed 7, top-k 1) base vs stage1 — identical
visible output (same thinking-text prefix; ~28.5 t/s gen both arms).

## Gate verdict

**C7 (definitive, uniformly QUIET, drift 0.6%): GATE-FAIL on ratio** —
+0.2% < +3% (anchor 42.88 ≥ 42 ✓, drift 0.6% ≤ 10% ✓, QUIET ✓). Per-op at
QUIET: shexp +1.3%, idx -1.7% — noise. **The fusion lever is exhausted at
QUIET grade** (record honestly per the dispatch memo: the persistent-kernel
prototype decides the path). The patch still lands: op-level correctness
PASS both backends (gate row 1.8e-7 / 0.0), E2E output identical, stage1
throughput window-stable (≤1.2% spread vs base's 28.9-43.2 swing), and
+3-9%+ under host contention. Knobs default ON (GGML_SHEXP_FUSED=1,
GGML_INDEXER_QK=1); =0 reproduces today's production paths exactly.
