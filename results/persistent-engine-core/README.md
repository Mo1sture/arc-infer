# persistent-engine-core — stage 3: the per-layer persistent MoE decode core

**Verdict: NO-GO at tg128 (−5.7% … −6.7%, QUIET-window A-B-A-B)** — the
persistent core is correct (op-level PASS both backends, E2E output identical
in the deterministic zone) but does not convert at B=1 in the production
graph. The op + knob land with **default OFF** (`GGML_MOE_PERSISTENT=0`),
kept for the MTP batch-first lane (B>1 amortizes the expert gather
differently). Bar: persistent >= +3% tg128 (pre-registered, fusion-stage1
pattern); controls >= 39 t/s; drift <= 10%.

Stage 3 of the architectural rethink (docs/ARCHITECTURAL-RETHINK-20261212.md
§5): scale the prototype's 1.81x/1.83x combined in-graph result
(results/persistent-kernel-proto — GO) into the production decode path.

## What was built

`GGML_OP_MOE_PERSISTENT` — one resident work-group-loop kernel per MoE layer
replacing the router op + 3x MUL_MAT_ID (gate/up/down) + SWIGLU + MUL +
add-chain (~13 dispatches/layer -> 1; ~533 -> 41 dispatches/token for the MoE
portion). Device-side atomic work queue + monotonic epoch counters + finisher
pattern = the prototype protocol verbatim (kernel-lab/src/persistent_proto.cpp);
expert arithmetic = the production MMVQ F-EP2 int8 codebook dot on q8_1
activations (vecdotq.hpp helpers verbatim); the router chain keeps the
router_fused golden semantics (ids exact, tolerance-gated weights/gate).

Shipped config (campaign 1, the best of the three measured): 305 items/layer —
xq(1) + router k-slices(32, ksplit=64; the 32nd slice's WG runs the chain tail
inline: reduce -> softmax tree -> rank top-8 -> norm clamp 2^-14 -> shexp
sigmoid) + gate/up row-groups(128; 4 threads/row, K split 512; the slot's 16th
item quantizes act inline) + down row-groups(128; 1 thread/row serial K) +
weighted-sum(16). 128 threads/WG, G = max_compute_units workgroups, per-context
zero-initialized monotonic state. Cross-phase deps spin on monotonic counters
(thread-0 spin + group barrier).

## Correctness (test_moe_persistent.cpp, engine-patches-moecore/)

40 rotating production-shape instances; golden = chain_ref router semantics +
q8_1 serial expert mirror of the F-EP2 arithmetic. Gates: ids EXACT; gate 2e-3;
dst 8.0 abs floor + 2e-3 rel (the act-quantize round-boundary flip class: one
flipped act value shifts 2048 down outputs by ~0.1-5).

- SYCL arm: ids mismatches 0, gate max 1.192e-07, dst max_abs 6.491 — **PASS**
- CPU-only arm: ids 0, gate 0.0 (bit-exact), dst max_abs 6.265 — **PASS**

## A/B (tg128, UD-IQ2_XXS, SYCL — llama-bench -r 3 -ngl 99 -fa 1 -p 0 -n 128)

| campaign | config | per-call (t/s) | persistent (t/s) | ratio | window |
|---|---|---|---|---|---|
| 1 (02:29Z) | 4-thread gu, G=1cu | 40.11 / 40.56 (med 40.34, drift 1.1%) | 37.75 / 37.55 (med 37.65) | 0.933 (−6.7%) | QUIET (probes 5.85-6.02) |
| 2 (02:41Z) | 4-thread gu, G=4cu | 40.69 | 36.66 | 0.901 (−9.9%) | MARGINAL (6.5-9.8) |
| 3 (02:5xZ) | 16-lane MMVQ mapping, G=4cu | 40.85 | 34.43-35.17 | ~0.86 (−14%) | MARGINAL (6.6-8.6) |
| final (03:1xZ) | shipped config (= campaign 1) | 40.55 | 38.25 | 0.943 (−5.7%) | QUIET (5.91-6.06) |

Controls consistent across campaigns (40.1-40.9 vs the 40.85 ± 0.41 baseline).
E2E determinism (llama-cli temp0/seed1234): short-run (deterministic zone)
cross-arm **IDENTICAL**; the 64-token run shows near-tie flips in BOTH arms
(the per-call arm flips too — tree fp-noise class, the fused_det_ab.sh
precedent: reported not failed).

## Key findings

1. **The F-EP2 inversion lesson, round 2**: the prototype's 1.81x was measured
   against the lab's per-call baseline (split_emul router + f32-dequant expert,
   ~30-78 GB/s class). The production per-call anchor is the F-EP2-optimized
   MMVQ path (16 lanes/row, 4096x16-thread WGs) + fused_1wg router — already
   efficient; the persistent kernel's dispatch elimination (~6 ms/token host
   saving) is eaten by its device-time overhead (phase serialization router ->
   gu -> down -> wsum with spin gaps, item-queue atomics, per-item finishers).
2. **Occupancy/mapping variants did not convert**: G=4*cu (matching MMVQ's
   512 threads/CU) measured worse (−9.9%); the 16-lane MMVQ-bitwise mapping
   measured worst (−14%) — more lanes/row = more tree-reduce + queue overhead
   at 8 rows/item. The 4-thread/row + G=1cu config is the local best.
3. **Correctness is clean**: ids exact both backends, gate 1.19e-7, E2E output
   identical in the deterministic zone — the persistent core is a drop-in
   replacement arithmetically; only the wall clock disagrees.
4. **The dequant/arithmetic tax remains the ceiling** (results/kernel-expert-
   path: raw-load ceiling 217 GB/s vs the ~30-40 GB/s expert path) — the
   bigger prize needs int8/XMX arithmetic, not dispatch (noted, not chased).
5. **The MTP batch-first lane can re-evaluate**: at B>1 (draft-verify) the
   expert gather amortizes across draft tokens — the persistent core's
   work-queue shape may convert there; the op + knob stay in the tree.

## Stack

- Host: ubuntuai@gpu-host (KVM, Arc Pro B50 16 GB, 128 compute units)
- kernel 7.0.0-48-generic, xe 1.18.40196+15, oneAPI 2026.1.1,
  compute-runtime 26.40.40196.15, Level Zero 1.34.0
- Tree: ~/llama.cpp_mainline branch `persistent/moe-core` (base 99b823190
  fusion/stage1; pin b12992-17-g653ee8573 at the final measurement)
- Model: Qwen4-35B-A3B UD-IQ2_XXS (2-split), -ngl 99 -fa 1

## Raw files

- `raw/ab-campaign.log` — campaign 1 (shipped config, QUIET)
- `raw/ab-campaign2.log` — campaign 2 (G=4cu variant)
- `raw/final-percall.log`, `raw/final-persist.log` — final-tree confirmation pair
- `raw/test_sycl.log`, `raw/test_cpu.log` — op-level correctness (both arms)
- `raw/det_short_identical.txt` — cross-arm short-run identity evidence