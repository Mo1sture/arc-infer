# W4-EXT frontier map OF RECORD (measured — sweep 08:19:53-08:29:53Z, rc=0)

Evidence: `raw/frontier/` (host OUT-frontier-1 copy; 552K). Prediction
committed pre-measurement: `FRONTIER-MATH.md`. Sweep instrument:
`scripts/w4ext_frontier.sh` (zero-config server env — envknobs column shows
`GGML_SYCL_FEP2=0` ONLY on every cell: the sparse knobs were UNSET, the
#90 shipping default under test).

## Provenance stamps

- Host `~/arc-infer-w4-ext/OUT-frontier-1`, 2026-12-12T08:19:53Z start,
  08:29:53Z complete, rc=0 (all 15 cells stamped; zero UNTESTED).
- Stack: tree `b2f3b8b0d` branch `fep2-codebook-dot` dirty=3 (the W4 working
  stack — undisturbed); server `ee3cc12620d96091`, bench `52d955d26c0418`,
  lib `f38354fdd13ecff1` (the #90 flipped build — verified, NOT rebuilt);
  model part-1 sha `514843cfeff9b3d6`.
- Window: 29/30 probes QUIET (5.23-5.62s); ONE MARGINAL blip (F140_2
  probe-pre 6.49s) — stamped, not laundered (the sweep is window-independent:
  feasibility is memory, not speed; stamps are discipline, not gates).
- Siblings: `sibling=[]` on EVERY cell (sole host-GPU lane; self-exclusion
  active — empty column = no sibling processes found).
- Feasibility test per cell = load rc + /health 200 + concurrent mini-gen
  (512-tok prompt x np slots, n_predict=8) rc=0 — the wedge-class lesson
  (alive != executing) made explicit: every FEASIBLE cell EXECUTED decode.
- Side-observation (recorded, not a gate): mini_sha `68d335bb90f8120d`
  IDENTICAL across all six feasible geometries (greedy, same prompt) —
  cross-geometry token determinism held in the sweep.
- Instrument note: the fail_tail grep can catch a benign W-level line
  ("failed to fit params to free device memory: n_gpu_layers already set by
  user to 99; abort" — appears on FEASIBLE cells too, e.g. F96_2); the
  rc-based verdict column is authoritative, the tails are mode evidence.

## Measured map (vs the pre-committed prediction)

| cell | np | ctx/slot | -c (ctxarg) | total KV tok | KV GiB @20-22KiB | PREDICTED | MEASURED | probes (pre/post) | mini agg t/s |
|---|---|---|---|---|---|---|---|---|---|
| P0 | 1 | 8,192 | 8,192 | 8,192 | 0.16-0.18 | FEASIBLE | **FEASIBLE** | 5.36/5.44 Q | 9.178 |
| F32_2 | 2 | 32,768 | 65,536 | 65,536 | 1.25-1.38 | FEASIBLE | **FEASIBLE** | 5.38/5.33 Q | 49.401 |
| F64_2 | 2 | 65,536 | 131,072 | 131,072 | 2.50-2.75 | FEASIBLE | **FEASIBLE** | 5.31/5.38 Q | 49.597 |
| F32_4 | 4 | 32,768 | 131,072 | 131,072 | 2.50-2.75 | FEASIBLE | **FEASIBLE** | 5.31/5.35 Q | 83.314 |
| F140_1 | 1 | 143,360 | 143,360 | 143,360 | 2.73-3.00 | FEASIBLE | **FEASIBLE** | 5.24/5.30 Q | 9.325 |
| F96_2 | 2 | 98,304 | 196,608 | 196,608 | 3.75-4.12 | UNCERTAIN | **FEASIBLE** | 5.27/5.33 Q | 35.371 |
| F32_8 | 8 | 32,768 | 262,144 | 262,144 | 5.00-5.50 | likely INFEAS | **INFEASIBLE** | 5.43/5.35 Q | — |
| F64_4 | 4 | 65,536 | 262,144 | 262,144 | 5.00-5.50 | likely INFEAS | **INFEASIBLE** | 5.42/5.35 Q | — |
| F140_2 | 2 | 143,360 | 286,720 | 286,720 | 5.46-6.01 | likely INFEAS | **INFEASIBLE** | 6.49M/5.41 Q | — |
| F96_4 | 4 | 98,304 | 393,216 | 393,216 | 7.50-8.24 | INFEASIBLE | **INFEASIBLE** | 5.55/5.34 Q | — |
| F32_16 | 16 | 32,768 | 524,288 | 524,288 | 10.0-11.0 | INFEASIBLE | **INFEASIBLE** | 5.61/5.44 Q | — |
| F64_8 | 8 | 65,536 | 524,288 | 524,288 | 10.0-11.0 | INFEASIBLE | **INFEASIBLE** | 5.62/5.32 Q | — |
| F140_4 | 4 | 143,360 | 573,440 | 573,440 | 10.9-12.0 | INFEASIBLE | **INFEASIBLE** | 5.45/5.23 Q | — |
| F96_8 | 8 | 98,304 | 786,432 | 786,432 | 15.0-16.5 | INFEASIBLE | **INFEASIBLE** | 5.35/5.36 Q | — |
| F140_8 | 8 | 143,360 | 1,146,880 | 1,146,880 | 21.9-24.1 | INFEASIBLE | **INFEASIBLE** | 5.45/5.45 Q | — |

Prediction score: 14/15 class-correct; the ONE uncertainty (F96_2, predicted
UNCERTAIN between the conservative and optimistic budget views) measured
FEASIBLE — the boundary is higher than the conservative view, consistent
with the LZ 17.1 GB-gmem view (predicted ceiling 230-255k tokens). No
post-hoc band editing: FRONTIER-MATH.md stands as the pre-data statement;
this table supersedes it as the measured map.

## Failure mode (INFEASIBLE cells)

All nine infeasible cells: `common_init_: failed to create context with
model ...` -> `load_model: failed to create_context` -> `server_run_i:
exiting due to model loading error` (exit before /health; rc_load=1). The
memory-fit class: KV/context allocation at load fails with the 11.06 GiB
body resident. (F140_8 additionally carries -c 1,146,880 > 1,048,576 model
metadata ctx — the rope/limit class would surface identically at that
total; the mode is not further resolved, recorded honestly.)

## The frontier, stated

- **Servable total-KV budget on this device: > 196,608 tokens and <=
  262,144 tokens** (measured bracket; at 20-22 KiB/token that is a KV
  budget in [3.75, 5.00) GiB above the ~11 GiB body + compute/overhead).
- **Servable cells**: 32k x 2, 32k x 4, 64k x 2, 96k x 2, 140k x 1 (and the
  8k x 1 preflight class). **NOT servable**: 140k x 2 (the mission's
  headline batch cell — closes honestly as "not servable on 16 GB at np2";
  the 140k class remains single-stream-servable: F140_1 FEASIBLE, decode
  executed), ANY np4+ at 64k+, ALL np8 at grid ctx, ALL np16 (the brief's
  "np16 only if it fits" probe: it does not fit).
- The extension campaign band therefore = **np2 at 64k/96k** (batch) + the
  np8+ stacking question relocated to the 8k class where the +8.6%
  batch-capacity finding lives (sweep-2 addendum, below).

## Sweep-2 addendum (np8+ stacking question — stamped addendum, PREREG §3)

Rationale (post-sweep-1 lane decision, annotate-in-place): with every np8
grid cell INFEASIBLE and the np4@64k fallback INFEASIBLE, the "np8+/
higher-concurrency stacking" question is only answerable at the 8k class —
the ctx where the +8.6% finding was measured (4 streams agg ~36.5 > single
33.6). Addendum cells: F08_8 (np8@8k, total 65,536 — the proven-total class)
+ F08_4 (np4@8k, same-window control for the stacking ledger). Measured,
never extrapolated: selected for the campaign IFF sweep-2 stamps them
FEASIBLE (w4ext_select.py addendum rule).

**Sweep-2 MEASURED 2026-12-12T08:31-08:33Z (OUT-frontier-2, rc=0, evidence
`raw/frontier-2/`)**: F08_8 (np8@8k) **FEASIBLE** (rc 0/0, mini-gen 99.88
t/s agg executed — 8 concurrent slots at 8k/slot) and F08_4 (np4@8k)
**FEASIBLE** (rc 0/0, mini-gen 81.033 t/s agg). Both at the proven-total
class (65,536 / 32,768 tokens), zero-config env, sibling=[], probes QUIET.
The np8+ stacking question IS answerable at the 8k class after all — the
campaign selects C_stack8 + C_stack4 via the selector addendum rule
(PIT-CHECK 1 output, stamped): `C_cont:2:32768 C_ext1:2:65536
C_stack8:8:8192 C_stack4:4:8192 C_int:2:98304`.

POST-SCRIPT (D10, 10:16:40Z): the np8 follow-up probe (OUT-np8probe-1,
repo raw/np8probe/) resolved the campaign's short-census INERT-at-ns8 as a
slot-trickle artifact — a longer census (n_predict=64) logs **FIRES-AT-NS8
(430 lines = 43 full 8-stream steps; ramp ns=2..8)**. The W4 path fires at
full np8; no implementation ns cap at source (fattn-sparse.cpp:380+ gate).
