# kernel-sparsefa-impl — sparse-FA / QSA-indexer implementation record (backlog item 4)

**Date**: 2026-12-09/10 · **Branch**: `feature/kernel-sparsefa` (off master `667df6a` =
the item-3 merge; host tree `~/llama.cpp_mainline` branch `feature/kernel-sparsefa`
off `324f4e7c2` = item-3 kernel on F-EP1 `3f185857e`)
**Scope**: W1 ctx-ladder validation of the env-gated sparse-gather FA + W2 SYCL
`GGML_OP_TOP_K_MASK` kernel + W3 determinism hardening (index-order compaction +
loud overflow guard). W4/W5 = design notes only (deferred per the brief).
Design of record: `docs/SPARSE-FA.md` + `results/sparse-fa-design/` (PR #52).
Sole host-GPU owner this session; merge-order F-EP1 ✓ → item-3 ✓ → this (last).

**Status**: IN PROGRESS — this README is the living record; every number here
is backed by a committed evidence file under `results/kernel-sparsefa-impl/`
(host raw logs are copied in; paths cited per section).

---

## 1. Plain-English summary

(TO BE FINALIZED — the user reads this section first.)

Working version: Qwen4's 11 full-attention layers pick the ~2048 most relevant
KV cells per token via a small "indexer", but the engine was running DENSE
attention over the whole KV cache anyway — at 140k context that is ~2.7 GiB of
KV reads per token, ~98.5% of it selected-out. Intel's upstream llama.cpp
already ships the fix (a gather-then-attention path, env `GGML_SYCL_SPARSE_FA`)
and it was already in the engine tree — but never turned on or measured here,
and silently inert below ~5k context. This work: (W1) turn it on and prove it
across a 2k/8k/32k/140k context ladder with the project's quiet-window
discipline; (W2) add the missing GPU kernel for the keep-list builder that the
tree lacks (today ~220 tiny GPU ops/token fall back to a chain; the router
predecessor proved this op class worth ~+7% end-to-end); (W3) make the gather
deterministic (the upstream version's atomic counter makes run-to-run fp order
vary, which would break the project's MTP-off bit-stability contract).

---

## 2. W0 — baseline re-stamp (COMPLETE)

Evidence: host `~/arc-infer-sparsefa/w0/` (copied to `raw/w0/` here).

- **Stack**: tree `324f4e7c2` (item-3 tip) + F-EP1 `3f185857e` + engine-op
  router-fused series; kernel 7.0.0-48-generic; compute-runtime 1.34.0;
  oneAPI 2026.1.1 (icpx 2026.1.1.20260724); model UD-IQ2_XXS p1
  (sha 514843cfeff9b3d6); bench sha 52d955d26c0418cd; lib sha
  36f6ab67b038f554.
- **Window**: sha256-1GB probes 5.38-6.01 s (quiet band 5.3-6.2) throughout
  W0/W1-correct; control tg128 = **42.09 t/s** (fa_on arm `-ngl 99 -fa 1
  -p 512 -n 128 -r 3`; healthy band ≥ 34.9 quiet — window QUIET, gate ≥15 PASS).
- **Census re-stamp** (W0.1; `census_w0.log`, 34334 lines, 10 graph dumps,
  SCHED_DEBUG=2 + `-v`):
  - dumps 0-3 = **probe graphs**: 2964 nodes, **TOP_K_MASK = 10/dump, all
    placed on CPU** (`node #499 (TOP_K_MASK): indexer_sel-3 [CPU]` class),
    11 CPU splits each — the `resolve_fused_ops` probe while ftkm still true;
  - resolve lines: `layer 3 is assigned to device SYCL0 but fused top-k mask
    is assigned to device CPU … not supported, set to disabled` (log lines
    14139-14140) — the probe-disable mechanism, confirmed live on this tree;
    `fused MoE router enabled` (line 17471) — router fusion active;
  - dumps 4-9 = **production decode graphs**: TOP_K_MASK = 0, 1 CPU split
    (the input-layer split) each; **two shape classes**: 4× 3184 nodes
    (router-FUSED, T=1 decode) + 2× 3424 nodes (router-UNFUSED, T>1 pp-class
    graph — the fused-router contract pins T==1). Delta 3424−3184 = 240 =
    the router-fusion node saving (engine-op record); the QSA fallback mask
    chain (~220 nodes = 10 layers × 22) is present in BOTH classes
    (TOP_K_MASK=0 ⇒ fused emission dead ⇒ fallback).
  - **NEW fact vs the design record** (the design predated router fusion in
    its census baseline): post-W2 expectations are 3184→2964 (T=1 decode) and
    3424→3204 (T>1 class), i.e. the design's "3424→~3204" delta (−220) holds;
    the T=1 decode class lands exactly at the probe-graph count (2964) once
    the fused emission survives — a self-consistency check.
- **Gate check** (W0.3 — MIN_RATIO inert at default ctx):
  - (a) DEBUG arm, default ctx, `GGML_SYCL_SPARSE_FA=1` + `DEBUG=1`, env line
    confirmed `: 1`: **0 `[FA-SPARSE]` lines** — path inert as designed (the
    deterministic gate check; n_kv ≤ 640 ≪ 5120);
  - (b) A-B-A default ctx `-r 2`: 42.95 / 41.66 / 42.87 t/s — B-arm −2.9% vs
    A-mean; within the -r 2 noise class (control -r 3 = 42.09; cross-arm
    spread 41.7-43.0). Directional: NEUTRAL (consistent with (a); the t/s A/B
    alone would not be verdict-grade at -r 2).

## 3. W1 — enable + validate the sparse-gather FA

### 3.1 The enabling finding: the path NEVER engages on this tree (W1.1 gate)

Evidence: host `~/arc-infer-sparsefa/w1/` (run-1 `w1_at1/`, run-2 `w1/`;
copied to `raw/w1/` here).

- DEBUG first-decode verification arms at EVERY validation ctx
  (`GGML_SYCL_SPARSE_FA=1 GGML_SYCL_SPARSE_FA_DEBUG=1`, `-p ctx-128 -n 8`,
  rc=0 all arms, env lines confirmed):
  | ctx | FA-SPARSE lines | verdict |
  |---|---|---|
  | 2048 | 0 | INERT-AS-DESIGNED (MIN_RATIO gate; the R9 check) |
  | 8192 | **0** | NO-LINES-UNEXPECTED — path should engage (n_kv 8065 ≥ 5120) |
  | 32768 | **0** | same |
  | 143360 | **0** | same |
- So the upstream kernel is not "unmeasured" on this tree in the sense of
  "off but ready" — its applicability gate rejects the QSA decode FA calls at
  every ctx. The design's "W1 needs no port" premise is FALSIFIED by direct
  measurement (the design was source-only; it mapped the kernel's gates but
  not the tree's runtime tensor layout at the gate).
- Root-cause investigation: `diag/` (instrumented one-shot dump of the FA-op
  tensor shapes/strides/types at the gate, under the existing DEBUG flag) —
  RESULTS: (FILLED IN AFTER PROBE).
- Fix: (FILLED IN — patch 0001 in engine-patches-sparsefa/).

### 3.2 Correctness gates (pre-fix state recorded; post-fix re-run = the gate)

- **Server parity** (fixed 44100-byte prompt sha 438dc7bd86710ef4 ≈ 11k tokens,
  greedy temp=0 seed=1234 n_predict=64 return_tokens:true, MTP-off, `-fa on`,
  `-c 16384`, SPARSE_FA 0 vs 1): run-1 + run-2 both **PARITY-EXACT (64/64
  tokens identical)** — NOTE: pre-fix this is trivially exact (both arms run
  the dense path — the finding above); the parity gate is only meaningful
  POST-fix and is re-run there (record marks which state each result covers).
- **Smoke**: serve + completion + explicit-PID stop, orphans=0 both runs ✓.
- **PPL** (fixture `scripts/tests/fixtures/ppl_sample.txt` sha
  bb6b535765436542b802ae501e29e06cbfc4272fd8fabe8d7b6734daa55c88c5;
  invocation = engine-op S6 / mtpdv WI-2: `-c 512 -b 512 --chunks 2
  --ppl-output-type 0 --no-warmup -ngl 99`):
  | arm | fa | SPARSE_FA | final PPL | vs ref 1.1030±0.02 |
  |---|---|---|---|---|
  | run-1 ref_repro | off | 0 | 1.1015 | PASS (−0.0015) |
  | run-1 faon_off | on | 0 | 1.1025 | PASS (−0.0005) |
  | run-1 faon_on | on | 1 | 1.1034 | PASS (+0.0004) |
  | run-2 ref_repro | off | 0 | 1.1031 | PASS (+0.0001) |
  - cross-check faon on-vs-off: |Δ| = 0.0009 (run-1) — PASS (ctx 512 ⇒ sparse
    gated off ⇒ must agree; pre-fix trivially so).
  - **OBSERVATION (recorded, not gated)**: the SAME invocation measured
    1.1015 (run-1) vs 1.1031 (run-2) — ~0.0016 run-to-run spread of the PPL
    number itself on this stack (batch/thread scheduling class; consistent
    with the known fp-order non-determinism family). Within the 0.02 tol, but
    the "PPL shapes must not move" contract should be read as ±0.002-class
    for THIS invocation, not bit-zero.

### 3.3 ctx-ladder perf campaign (W1.3)

(FILLED IN AFTER THE FIX — the ladder measures the FIXED tree; a pre-fix
ladder would be an A/A test. Script: `scripts/sparse_fa_impl_w1_ladder.sh`;
protocol: A-B-A same-window env toggle, REPS 2 (≤32k) / 1 (140k), probes
pre/post per arm, A-arm <15 t/s abort gate, drift ≤10% ⇒ verdict-grade.)

## 4. W2 — SYCL TOP_K_MASK kernel

(FILLED IN — kernel `engine-patches-sparsefa/src/top-k-mask.{hpp,cpp}`,
op-level bit-exact test `test_top_k_mask.cpp`, census re-stamp, tg128 A-B-A.)

## 5. W3 — determinism hardening + overflow guard

(FILLED IN — index-order compaction design + device gate + n≥2-3 determinism
sessions per build state.)

## 6. W4/W5 — deferred state (design notes only)

- **W4 (index-direct fused selection)**: NOT started (per the brief — re-open
  only if the long-ctx record shows the residual O(n_kv) mask write/scan
  (~2.7 MiB/tok @ 140k) matters after W1-W3).
- **W5 (indexer bf16 GEMV dispatch coordination)**: the engine tree carries NO
  bf16-gate fix as of this record (mainline = pin + router-fused + F-EP1 +
  item-3 + this series — verified: `grep` for the gate change in
  ggml-sycl.cpp mul_mat_vec path = the F16-only gate stands). Coordination
  stays with the parent / upstream filing (docs/UPSTREAM-BF16-GEMV-GATE.md);
  the 2.30 ms/tok serialized indexer GEMV class persists post-sparse-FA
  (design R11). NOT a sparse-FA kernel item.

## 7. Honesty ledger

| claim | status | basis |
|---|---|---|
| sparse path never engages pre-fix (all ctx ≥ 5120) | MEASURED | w1 run-1/run-2 DEBUG arms, rc=0, env confirmed, 0 lines at 8k/32k/140k |
| probe-disable mechanism live on this tree | MEASURED | w0 census resolve lines 14139-14140 + TOP_K_MASK on CPU in probe dumps |
| production decode = 3184 (T=1) / 3424 (T>1) nodes, 0 TOP_K_MASK | MEASURED | w0 census dumps 4-9 |
| window quiet W0/W1-correct | MEASURED | probes 5.3-6.2 s + control 42.09 t/s |
| PPL invocation run-to-run spread ~0.002 | MEASURED (n=2) | run-1 1.1015 vs run-2 1.1031, same invocation |
| (post-fix sections as they land) | | |

## 8. Reproduction

(host scripts + repo scripts; fill in at the end.)