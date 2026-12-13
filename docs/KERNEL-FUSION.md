# KERNEL-FUSION — design of record + measured prototype

**Workstream**: engine-kernel priority #1 (QUANT-CO-DESIGN §7): router/small-op
fusion — the largest measured non-pathology engine lever.
**Date**: 2026-12-08 · **Branch**: `feature/kernel-fusion` (off master `65988f0`)
**Stack**: host ubuntuai@gpu-host (B50 KVM guest), kernel 7.0.0-44-generic,
icx 2026.1.1 (20260724), compute-runtime 26.40.40196.15, Level Zero 1.34.0,
UR 1.18.40196+15, llama.cpp pinned b12992-1-g0570c9701. Window: QUIET
(sha256-1GB 5.50–5.83 s; full stamps in `results/2026-12-08-kernel-fusion/WINDOW-STATE.md`).

---

## 1. Op census → fusion candidates

Baselines: optime per-op census (serialized drain scale — inflates absolutes
~1.2–2×, ratios robust; `results/2026-12-08-tier-envelope/pathology-
investigation/optime/`) + QUANT-CO-DESIGN §5 matrix + Round-3 GGML_SYCL_DEBUG
done-calls census (`VAL-DECODE-PATHOLOGY.md`).

### 1.1 The router chain (primary target — measured)

Per-token production cost, UD (serialized scale):

| role | ops/tok | ms/tok | per-call med | production path (pinned tree) |
|---|---|---|---|---|
| router GEMV `ffn_gate_inp` [2048,256] f32 | 40.31 | 15.05 (tok_med) / 16.57 (mean) | 334.0 µs | MUL_MAT → generic op → oneMKL direct (see §1.4) |
| router GEMV `ffn_gate_inp_shexp` [2048] f32 | 40.31 | 4.84 / 5.44 | 103.0 µs | same |
| router SOFT_MAX [256] | 40.31 | 5.50 | 106.7 µs | `llama-graph.cpp:2452-2456` |
| MoE tail: argsort×3 + get_rows + sum_rows + clamp + div | ~100 (invisible to SYCL — §1.3) | ~2.9 (SYCL-visible portion) | — | `llama-graph.cpp:2502-2565` |
| MoE glue: glu/mul/add/clamp | ~120 | ~7.9 | — | `llama-graph.cpp:2568+` |
| **router role total** | **285.2** | **37.34 (UD) / 33.65 (VAL)** | | |

The QUANT-CO-DESIGN matrix headline "router ffn_gate_inp ×40.3 = 19.9 ms/tok"
is the **tok_med sum of both router GEMVs** (15.054 + 4.835); the mean-based
figure is 22.0. Both cited; tok_med is the conservative one.

Lab reference (same shape, same stack): FP32 GEMV [2048,256] = **13.12 µs /
159.8 GB/s** (2026-12-07 campaign), re-verified in-window today via
`gemv_bench --shape router_f32`: 152.5 GB/s (68.1% of 224 roof). Empty-kernel
launch overhead measured in-window: **13.50 µs** (submit+wait).

**The 25× GEMV gap** (334 µs production vs 13 µs lab, same shape) is the
single largest per-op dispatch pathology found outside ple_conv1d.

### 1.2 Other fusion candidates (ranked by measured ms/tok)

| candidate | calls/tok | ms/tok (UD, serialized) | fusion shape | precedent in tree |
|---|---|---|---|---|
| hc_up q4_K [256,8192] ×80.6 | 80.6 | 9.1 | DMMV-path investigation (§6); not a fusion target per se | reorder lists `ggml-sycl.cpp:4369-4440` |
| hc_inject ×80.6 | 80.6 | 7.0 | already fused ops (dsv4_hc_pre/post, 80.62 each) — residual is around them | `ggml-sycl.cpp:6173-6180` |
| shared experts ×41 | — | 6.8 | batched/small-GEMM grouping | MMID paths exist |
| MoE glue (glu/mul/add_moe, clamp ×21) | ~165 | ~7.9 | extend in-graph fuse passes (ADD+UNARY+MUL etc.) | `ggml_sycl_can_fuse` patterns, `ggml-sycl.cpp:6895-6960` region |
| scale ×204.6 / sigmoid ×152.2 / add ×126 / mul ×93.7 | ~577 | common-mode floor 54-63 ms/tok total | can_fuse pattern extension | same |

### 1.3 FINDING: the MoE top-k/weight-norm chain is NOT on the SYCL device

The chain `ARGSORT_TOP_K → GET_ROWS → SUM_ROWS → CLAMP → DIV` ×40 layers
(`llama-graph.cpp:2502-2565`) is **absent from both SYCL instruments**:

- optime per-node agg (`agg_UD.csv`/`agg_VAL.csv`, 250K+ op rows/run): zero
  ARGSORT rows, zero DIV rows, no MoE-shaped SUM_ROWS/CLAMP/GET_ROWS (the
  CLAMPs present are [1,64]/[3,1]/[1,4] indexer/HC shapes; SUM_ROWS 1.01/tok
  is the [2048,4] HC-stream average, not the [8,1] MoE weight sum).
- Round-3 `GGML_SYCL_DEBUG=1` census (883K lines): `ggml_sycl_argsort` ×0,
  `ggml_sycl_div` ×0 — while `supports_op ARGSORT -> true` ×360 in a 3-token
  run and `ffn_moe_*` node names appear only in `buffer_init_tensor` lines.

Inference: the ggml scheduler places the chain on a **CPU backend split**
(op-support is not the blocker — supports_op returns true; the split-placement
rule is flagged for source-level confirmation, §8). Consequences:

1. The serialized 37.34 ms/tok census **undercounts** the router role: ~200
   CPU-side ops/tok plus up to **80 device↔host split boundaries/tok**
   (copies + syncs) are invisible to per-op device timing.
2. This is part of the "small-op common-mode floor" and of the host-dispatch
   loop that contention hits (HOST.md: ~1,900 dispatches/tok depressed SYCL
   bench 5.7× in contended windows while GPU work was fine —
   `results/2026-12-08-postreboot-baseline/`).
3. **A fused on-device router kernel eliminates the CPU split entirely** —
   the fusion win is larger on the host side than device-side numbers show.
4. It fragments SYCL graph capture (§7 option 3): each split is captured
   separately, shrinking replay benefit.

**Correction (2026-12-09, engine-op session — results/2026-12-09-engine-op/
§A.0):** the mechanism inference above is **refuted** for this model. A
working `GGML_SCHED_DEBUG=2` placement census (trigger: llama-bench `-v`
plus the env var — llama-bench nulls the ggml log callback unless `-v`,
llama-bench.cpp:2196/2332; the earlier probe's "no matching output" was
that, not the debug format) shows the FULL router chain — MUL_MAT logits,
SOFT_MAX, ARGSORT, GET_ROWS, SUM_ROWS, CLAMP, DIV — assigned **SYCL0** in
one split per layer, and the only CPU splits in the decode graph are the
sparse-attention indexer TOP_K_MASK nodes (layers 3,7,…,39). The chain is
invisible to per-node instruments because the in-tree SYCL fusion pass
`ggml_sycl_fuse_topk_moe` (ggml/src/ggml-sycl/topk-moe.cpp, #25217)
consumes SOFT_MAX→RESHAPE→ARGSORT→VIEW→GET_ROWS→RESHAPE→SUM_ROWS→CLAMP→DIV
→RESHAPE into one fused kernel dispatched under the SOFT_MAX node's window
(consumed nodes skipped → no rows; the 106.7 µs SOFT_MAX row includes the
fused kernel). Consequence edits: (1) "up to 80 device↔host split
boundaries/tok" from the router is retracted — the splits belong to the
indexer path; (2) consequence 3's "eliminates the CPU split" is moot for
the router (no split existed) but the GEMV+softmax fusion win stands
unchanged (334 µs oneMKL GEMV + fused-tail window → single ~60 µs kernel);
(3) consequence 4 stands for the indexer splits. The empirical observations
(zero ARGSORT/DIV rows in both instruments) were real; only the CPU-split
inference was wrong.

### 1.4 FINDING: why the production F32 router GEMV is 25× off roofline

Code-derived (runtime trace pending, §8): for [2048,256]×[2048,1] f32,
`gemm_flops = 256×1×2048 = 524,288` < `SYCL_F32_DNNL_MIN_GEMM_FLOPS`
(256³ = 16,777,216, `ggml-sycl.cpp:3277`) → not the oneDNN wrapper path;
F32 is absent from the DMMV type list (`ggml-sycl.cpp:4441-4459`);
`ggml_sycl_supports_mmq` hard-returns false (:4363-4367, "TODO: accuracy
issues in MMQ") → falls through the dispatch chain (:5225-5288) to the
generic `op_mul_mat_sycl` → direct oneMKL `dpct::column_major::gemm`
(:3427-3445, `use_mkl_direct` branch). A general-purpose BLAS library call
for a 2 MiB memory-bound GEMV pays library overhead + non-streaming access
patterns ≈ 6 GB/s effective vs 160 GB/s achievable. **The lab FP32 GEMV
kernel is the fix shape** — it is already correctness-proven (22/22 campaign)
and now embedded in the fused prototype (§5).

---

## 2. Design options, ranked

### Option 1 — kernel-level fusion (PROTOTYPED + MEASURED this session)

One (or two) kernels compute the whole chain: GEMV(+shexp row) → softmax →
top-8 → weight-norm → sigmoid gate. Production shapes: K=2048, N=256, f32,
top-8, ×40 trunk layers (shape uniform across layers — `qwen4exp.cpp:308,312`
create every layer's router as `{n_embd, n_expert}`; the 41st MTP-head router
is the same shape).

Three launch decompositions measured (identical math, same window):

| arm | launches | dev med | sd | p95 | wall | est ms/tok (×40.31) |
|---|---|---|---|---|---|---|
| split_emul (per-node emulation, lab-quality kernels) | 6 | 47.71 µs | 52.61 | **214.58** | 70.99 | 1.92 dev / 2.86 host |
| **fused_2k** (GEMV+shexp row ∥ fused tail) | 2 | **31.35 µs** | 2.58 | 32.50 | 32.05 | **1.26 dev / 1.29 host** |
| fused_1wg (single 1024-thr workgroup, whole chain) | 1 | 59.90 µs | 1.71 | 61.77 | 60.14 | 2.41 dev / 2.42 host |

Reading:
- **fused_2k is the production recommendation**: 1.52× faster than the
  split-emul median, **6.6× tighter tail** (p95/med = 1.04 vs 4.5 — the
  6-launch chain's p95=214 µs is itself an argument for fusion: long
  dependent-launch chains have unstable tails), 3× fewer host dispatches.
- fused_1wg trades device time (single-CU bandwidth bound, 35 GB/s) for the
  minimum dispatch tax (1 launch/layer = 40.3/tok total) — the fallback for
  maximally contended host windows; still 6× below the production serialized
  chain rate.
- split_emul is a deliberately **optimistic** split baseline (lab-quality
  GEMV at 152 GB/s, tail collapsed to 1 kernel vs production's 4 nodes);
  production pays ~10 graph nodes + the CPU split (§1.3) per layer.

GEMV-only sanity: fused_2k's GEMV arm runs at the campaign-proven rate
(2.008 MB/31.35 µs = 67 GB/s aggregate incl. tail; GEMV portion ≈ lab rate).

### Option 2 — ggml graph-level fused op (the integration shape for option 1)

The tree's strongest precedent is the **dsv4_hc fused ops** (this model's own
HC streams): op declarations `ggml/include/ggml.h:2541-2580`, backend kernels
`dsv4-hc.cpp`, dispatch `ggml-sycl.cpp:6173-6180`, `supports_op`
:7660-7666, graph-builder gated emission (`qwen4exp.cpp:398-403` region),
and the `resolve_fused_ops` device-mismatch probe (`llama-context.cpp:644-712`)
which **already probes a "fused top-k mask" (auto_ftkm)** — a precedent for
exactly this fusion's probe-and-fallback wiring. In-backend fuse passes
(`ggml_sycl_can_fuse`: ADD+RMS_NORM+MUL, RMS_NORM+SCALE, ADD+ADD, UNARY+MUL,
ADD+UNARY+MUL, L2_NORM batching — `ggml-sycl.cpp:6895-6960` region) show the
pattern for combining *existing* nodes; the router chain needs a **new fused
op** (multi-op fusion across MUL_MAT+SOFT_MAX+ARGSORT+... has no existing
pass), emitted at graph-build time and probed at resolve time with fallback
to the current path.

Options 1+2 converge: the prototype kernels ARE the backend implementation;
the graph-level work is the op registration + emission + probe + CPU fallback.

### Option 3 — launch-count reduction via LZ command graphs (MEASURED, env-var only)

The tree already implements SYCL graph capture/replay
(`ggml_backend_sycl_graph_compute`, `ggml-sycl.cpp:7219-7325`: warmup 2
stable calls → `sycl::ext::oneapi::command_graph` capture → updatable replay
→ re-finalize on topology change), compiled `GGML_SYCL_GRAPH:BOOL=ON`
(build-sycl CMakeCache), runtime-gated default-OFF (`GGML_SYCL_ENABLE_GRAPH`,
`ggml-sycl.cpp:442`). Compatibility scan (:7133-7217) rejects oneDNN
MUL_MAT/FLASH_ATTN_EXT and host-waiting ops from capture.

**Measured this session (production tree, UD tg128, quiet window, A-B-A):**

| time (UTC) | arm | t/s |
|---|---|---|
| 21:49:11 | control | 32.83 |
| 21:49:47 | `GGML_SYCL_ENABLE_GRAPH=1` | **37.93** |
| 21:51:45 | control | 32.56 |
| 21:52:18 | graph | **37.01** |
| 21:52:51 | control | 34.56 |

**+10.2–15.5% (median +12.4%) decode, zero code change.** Earlier probe
observed capture+reuse working ("graph id N reused") and one topology-update
exception handled by re-finalize (exit 0). Limits: CPU-split MoE chain
fragments capture per split (§1.3); shape churn (prefill↔decode, PLE) forces
re-finalization. **Fusion and graphs are complementary**: fusion removes
nodes and the CPU split, making capture more robust and its benefit larger;
graph replay then removes the remaining per-launch host tax.
> **UPDATE 2026-12-09 (results/2026-12-09-quiet-campaign/ §6.8):** the
> +10.2–15.5% above did NOT reproduce on the recovered host — verdict-grade
> quiet A-B-A re-measure (scripts/graph_perf_ab.sh, REPS=3, drift 0.0%):
> graph_ratio **−1.1%** on the UD bench path, joining serving-side +1.29%
> (§6.3) and VAL-bench −0.3% (§6.4) as neutral. Treat as window-inflated
> (pre-recovery era; dispatch-bound hosts amplify it like contention
> amplified the fused-router). KEEP DEFAULT OFF stands; the bench-path
> flip rationale is withdrawn.

---

## 3. Prototype: kernel-lab `router_fusion` (deliverable B)

`kernel-lab/src/router_fusion.cpp` + `kernel-lab/src/router_ref.h` (shared
reference semantics), new CMake target, `run_lab.sh --fusion` flag (extends
the existing runner — no fork), host-only fixture tests
`kernel-lab/tests/` (run off-host: `tests/run_local_tests.sh`, g++ 14.2.0
aarch64, **21/21 PASS**, committed runner).

**Correctness-first gating** (the harness refuses to time on failure, exit 5):
- `router_ref.h` pins the production contract with file:line citations
  (llama-graph.cpp:2437-2565, qwen4exp.cpp:1264-1272, clamp floor
  6.103515625e-5 = `llama-graph.cpp:2560`; eps path exists at :2557-2559 but
  qwen4exp leaves `expert_weights_norm_eps=0` → clamp path is production).
- Tie-break: production argsort is `std::sort` (UNSTABLE —
  `ggml-cpu/ops.cpp:8845`), so exact-tie order is unspecified there; the
  reference and device both use deterministic (value DESC, index ASC),
  documented as a deviation, pinned by fixture F1 (uniform tie → ids 0..7).
- Fixtures: F1 uniform-tie, F2 dominant-logit, F3 rank-8/9 boundary
  near-tie (golden prob gap ~2.6e-7) — all PASS on all 3 arms.
- 40 production-shape instances (= the 40 trunk layers; distinct random
  weights/activations at trained-router scale) vs double-accum golden:
  **weights max_abs ≤ 1.19e-7 (tol 3.43e-4), gate ≤ 1.79e-7, ids exact
  (0 mismatches, 0 tie-boundary events)** — all arms.

**Design notes earned the hard way** (recorded so they aren't re-learned):
- First measured pass had thread-0 serial topk scans (8×256 dependent local
  iterations) → ~121 µs/chain regardless of launch count. Fixed with tree-
  reduction softmax + rank-based parallel top-8 (each thread counts elements
  preceding it under the same total order — O(RN) spread across RN threads,
  identical output order). The serial-tail pass is kept in WINDOW-STATE.md
  as the data point.
- SYCL idiom must match the pinned tree: `local_accessor<float,1>(range,cgh)`
  + `group_barrier(item.get_group())` (NOT `sycl::local<>` + member
  barrier — `ggml-sycl.cpp:3043+` idiom); one kernel per command group
  (chain via `depends_on`); USM-only kernel args; WG-multiple nd_ranges.
- Tail workgroup sized 384 (RN+1 active threads padded to 128 multiple).

---

## 4. Measurement memo (deliverable C)

### 4.1 Same-window A/B (lab, quiet, 21:48:38Z, reps_ms=400)

Raw: `results/2026-12-08-kernel-fusion/{rf_final.log,rf_final.csv}`.
Rep = 1 chain instance over 40 rotating instances (matches production's
40-layer working set; cold-DRAM per rep like the campaign method).

- fused_2k vs split_emul: **1.52× median, 6.6× p95-tightening, 3× fewer
  launches**; wall (host-submit) 32.0 vs 71.0 µs/chain.
- Extrapolated router-role device cost: **1.26 ms/tok (fused_2k) vs 27.5
  ms/tok production serialized GEMV+softmax (22.0+5.5)** → ~22× on the
  serialized scale; after the documented ÷1.2–2 serialized-bias discount:
  **~11–18×**. Host dispatches for the role: 285.2 calls/tok → 80.6
  (fused_2k) or 40.3 (fused_1wg), **plus elimination of the CPU-split
  top-k chain and its ≤80 split boundaries/tok** (§1.3).

### 4.2 t/s impact, honestly bounded

UD decode today (quiet window, degraded-host CPU): 32.6–34.6 t/s ≈
29–30.7 ms/tok wall. The router role's serialized device cost (27.5
ms/tok) exceeds the whole token budget → serialized scale definitely
overstates true wall contribution (ops overlap other work; drain floor
inflates). Honest estimate: the router role's true wall share is single-digit
to ~15 ms/tok; fused_2k removes ~85–95% of its device-side cost and ~72% of
its host dispatches. **Expected combined impact (fusion + graph capture,
benefits partially overlapping): +10–25% t/s class on UD decode** — the
lower half of the co-design memo's "+20-40% call-count-reduction" envelope
for this role alone; the upper half requires the §1.2 glue-op candidates
too. Graph capture alone is already measured at +10-15% (§2 option 3).

### 4.3 Bias notes (carry the optime method caveats)

- Production baselines are serialized-drain scale (absolute inflation
  1.2–2×; FINDINGS.md); lab A/B is pipelined same-window — **ratios across
  arms are the robust claim; cross-instrument absolutes are indicative**.
- Lab rotation (40 instances × 2 MiB = 80 MiB working set) matches
  production's per-token weight stream; neither is LLC-resident.
- split_emul uses lab-quality GEMV (optimistic for split) and collapses the
  4-node tail into 1 kernel (optimistic for split) — the true production
  split cost is higher than 47.7 µs/chain.
- Graph-capture A/B is n=2 per arm in one quiet window; ±1 t/s control
  drift observed (32.56–34.56). The +10-15% exceeds drift; re-validate on
  VAL + engine-slice serving before flipping any default.

---

## 5. hc_up DMMV-inversion finding (PARTIAL — source-level only)

Task asked to investigate hc_up q4_K [256,8192] ×80.6 = 9.1 ms/tok UD vs
VAL q8_0 "plain" 5.4 ms/tok (the DMMV inversion). Source-level findings
(`ggml-sycl.cpp`, pinned tree):

- Reorder support (:4369-4440): Q4_K is in the reorder lists for MMVQ, DMMV
  **and** ESIMD when `!prioritize_dmmv` (default 0, :123/:460) — so hc_up
  q4_K can take reorder-accelerated paths; Q8_0 is unconditionally in all
  three lists.
- DMMV for q4_K pays: `quantize_row_q8_1` pre-kernel on the activation +
  heavier inner-loop dequant math (per-64-group scale/min unpack) vs q8_0's
  trivial `d*qs`; DMMV_X=32 constraint (`common.hpp:183`).
- The lab already brackets the achievable rate: hc_up q4_K stream = 105.8
  GB/s (11.14 µs) vs production 102 µs/call (~11 GB/s) — a ~9× dispatch
  gap of the same class as the router GEMV (§1.4).

**Not completed**: runtime attribution of which path (DMMV vs MMVQ vs
ESIMD-reorder) hc_up actually takes per call — needs a per-node path probe
(no such instrumentation exists in the tree). Labeled partial.

---

## 6. Integration-path recommendation (deliverable C)

| path | what | effort | risk | expected |
|---|---|---|---|---|
| **A. env-var now** | `GGML_SYCL_ENABLE_GRAPH=1` in serve/bench configs; validate VAL + engine-slice; watch topology re-finalize under shape churn | S (config) | M (unupdatable-topology edge; CPU-split fragmentation caps benefit) | **+10-15% tg128 measured** |
| **B. production ggml-sycl fused router op** | new fused op following dsv4_hc precedent: ggml.h decl + fused_2k kernels (this prototype, correctness-gated) + emission in `build_moe_ffn`/qwen4exp gated + `resolve_fused_ops` probe (auto_ftkm pattern) + CPU fallback = current path | M-L | M (correctness harness exists: router_ref + fixtures + 40-instance gate; tie-break deviation documented) | router role 285→81 calls/tok; serialized device 27.5→1.3 ms/tok; kills CPU split + ≤80 boundaries/tok |
| C. engine-layer fusion (outside ggml) | fuse in engine slice | M | **H** — bypasses resolve_fused_ops/CPU-fallback machinery the tree provides | same device win, more integration risk — **not recommended first** |
| D. follow-ups | fused_1wg for contended windows; can_fuse extension to MoE glue (glu/mul/add_moe, clamp); hc_up path attribution probe | M | M | upper half of the +20-40% envelope |

**Recommended sequence: A → B → D.** A is free and measured; B is the
structural fix with the strongest in-tree precedent and a correctness gate
already built; C only if B's op-registration path proves blocked upstream
(the bf16-GEMV filing gate, `docs/UPSTREAM-BF16-GEMV-GATE.md`, is a related
upstream-dependency lesson).

---

## 7. Contradictions with pre-baked facts (explicit)

1. **"MoE top-k chain is part of the SYCL-side router cost" — FALSE**
   (§1.3): absent from both SYCL instruments; runs on CPU splits. The
   serialized census undercounts the role; fusion's host-side win is larger
   than device-side numbers suggest. Mechanism (scheduler split placement
   despite supports_op=true) not yet source-confirmed — flagged §8.
2. **Router "19.9 ms/tok" is tok_med of BOTH router GEMVs**, not the
   gate_inp GEMV alone and not mean-based (mean would be 22.0). Cited both.
3. **hc_up "q8_0-plain" characterization unconfirmed at source level** (§5):
   q8_0 is also DMMV/reorder-eligible; the inversion mechanism is partially
   explained (dequant math + pre-kernel costs) but the actual per-call path
   was not runtime-traced.
4. **"~5 GB/s effective" for the router GEMV**: 2.008 MB/334 µs = 6.0 GB/s —
   same order, fine; the matrix figure is tok_med-based.
5. Graph capture was previously assumed blocked/limited — **measured +10-15%
   anyway** (CPU-split fragmentation caps, not blocks, the benefit).

## 8. Not finished / open items (honest list)

- Runtime trace of the oneMKL direct path for the router GEMV and of the
  hc_up DMMV/MMVQ/ESIMD attribution (source-derived only).
- Scheduler split-placement source confirmation for §1.3 (GGML_SCHED_DEBUG
  probe produced no matching output; the debug format at
  `ggml-backend.cpp:1451` needs a different trigger — empirical fact stands
  on two independent instruments). — **RESOLVED 2026-12-09** (engine-op
  session): trigger = llama-bench `-v` + `GGML_SCHED_DEBUG=2` (bench nulls
  the log callback without `-v`); census refutes the §1.3 inference — the
  router chain is SYCL0-assigned and consumed by the in-tree topk-moe
  fusion pass; the real CPU splits are the indexer TOP_K_MASK nodes
  (results/2026-12-09-engine-op/ §A.0).
- VAL-side fused A/B (UD only; router shapes are model-identical).
- fused_1wg tail optimization (subgroup-shuffle reductions; currently
  thread-0 serial norm/sigmoid over 8 values — negligible but measurable).
- Prefill interaction: router fusion targets decode B=1; prefill uses the
  batched path (not claimed).
- Engine-slice end-to-end validation of a production fused op (no production
  patch this session — design + prototype scope per task).
- Upstream bf16-GEMV filing still blocked on expired GitHub PAT (unchanged).

## 9. Reproduction

```bash
# host-side (B50):
./kernel-lab/scripts/run_lab.sh --fusion          # builds + runs all arms, LZ
# or directly:
./kernel-lab/build/router_fusion --device level_zero:gpu:0 --reps-ms 400
# off-host correctness (any C++17):
./kernel-lab/tests/run_local_tests.sh
# production graph-capture A/B:
llama-bench -m $UD -p 0 -n 128 -r 1 -ngl 99 -fa 1            # control
GGML_SYCL_ENABLE_GRAPH=1 llama-bench -m $UD ... (same args)  # graph
```

---

## 10. Status append (2026-12-09, kernel-expert-path increment)

Backlog item 2 (expert path) advanced: census + RE + lab prototype + verdict-
grade A/B recorded in **results/kernel-expert-path/README.md** (branch
`feature/kernel-expert-path`). Key deltas to this doc's framing:

- Production decode expert path identified: fused MMVQ MoE kernel
  (ggml-sycl.cpp:5793-5797 → mmvq.cpp:2665-2745; IQ2 eligible mmvq.cpp:2759-
  2760; 2 launches/node incl. the q8_1 pre-kernel) — healthy at ~1.5-3× lab
  after serialized-floor discount; NO second-order pathology class.
- **Correction to the 2026-12-07 roofline reading**: the gather shape is NOT
  "memory-pattern/occupancy-bound" — new ceil/raw probes stream the identical
  load pattern at 217.6-223.8 GB/s (97-100% of the 224 roofline, down shape)
  with dequant math removed; the **dequant compute chain** (grid-byte loads +
  per-weight scale/FMA) is the 2.1-2.7× tax. Dequant-tax framing for the IQ2
  family ("+0-12%") holds only for the isolated-matrix stream variant.
- Candidate kernels (v2k split-K distribution + v3/v3b dequant restructure;
  bitwise-exact and ~1e-7 variants) measured **+20.9-25.5% over same-window
  baseline, verdict-grade** (quiet window 2026-12-09T21:03-21:04Z, drift
  0.0-0.2%, 16/16 correctness PASS incl. bitwise gates). Ceiling probes bound
  the remaining prize at +63.6-67.3% (different arithmetic — F-EP2).
- Production integration = recorded follow-up F-EP1 with file:line pointers
  (vecdotq.hpp:1555 byte-pointer IQ2_XXS dot vs the in-tree uint64-entry
  precedent at :1590); v2k distribution does NOT transfer (production MMVQ
  grid already full-coverage).
- MTP fused draft-verify (item 3) + sparse FA (item 4) remain out of scope /
  follow-ups; F-EP4 records the B=8 fused-kernel fix direction (F2 wall).

## 11. Status append (2026-12-09, design fan-out: items 3+4 designed)

Both remaining kernel-backlog items now have designs of record + implementation
briefs (parent-merged PR #52/#53; design-only children honored the F-EP1
GPU/window ownership — no measurement claimed, everything UNMEASURED marked):

- **Item 3 MTP fused draft-verify**: docs/MTP-DRAFT-VERIFY.md +
  results/mtp-draft-verify-design/ (README + IMPLEMENTATION-BRIEF). Two-layer
  design: fused batched expert-read kernel (backend-internal, inside
  ggml_sycl_mul_mat_id — no new GGML_OP; ROUTER_FUSED fallback gated on the
  WI-0 census) + engine-controlled draft path. RE finding: B>1 verify batches
  miss the MMVQ fast path today (ggml-sycl.cpp:5639/5793-5797 → per-expert
  loop w/ host sync per node :5838-5848). Wall-fix in both variant branches
  (v3 bitwise / v2kv3b re-associated; swap = MODE template param; F-EP1
  choice syncs at implementation time). Expected +10-13% t/s class at full
  overlap (DERIVED; WI-0 census + WI-4 measured overlap gate go/no-go).
- **Item 4 sparse-FA/QSA**: docs/SPARSE-FA.md + results/sparse-fa-design/
  (README + IMPLEMENTATION-BRIEF + scripts/sparse_fa_mask_semantics.py
  contract tests). Verdict: DO NOW after F-EP1, as the long-context/serving
  lever (path inert below n_kv 5120; kernel already exists upstream —
  fattn-sparse.cpp + GGML_SYCL_SPARSE_FA — UNMEASURED, 3 preconditions).
  W1 ctx-ladder validation → W2 SYCL TOP_K_MASK kernel (−~220 nodes/decode)
  → W3 determinism hardening (index-order compaction; mandatory pre-flip) →
  W4/W5 deferred. Engine-op §A.0 census CORRECTED: the "10/decode indexer
  CPU splits" were probe graphs; production decodes have zero.
- Sequencing note for the implementation children: F-EP1 (expert-path
  production integration) lands first — build-tree serialization; both
  briefs carry merge-order + file-ownership notes.

## 12. Status append (2026-12-09, F-EP1 production integration)

F-EP1 — the integration follow-up recorded in §10 / results/kernel-expert-path
§4 — is COMPLETE: **results/kernel-fep1/README.md**. Deltas to this doc's
framing:

- Patch series repo-committed + applied + built (1 commit, `3f185857e`, host
  branch `fep1-mmvq-iq2xxs` off the engine-op tip c0589dc8c):
  `vec_dot_iq2_xxs_q8_1` byte-pointer grid loads → uint64-entry load +
  register extracts (the lab v3 restructure; the in-tree IQ2_XS dot is the
  same-pattern precedent). One function covers both IQ2_XXS GEMV call sites
  (MMVQ MoE decode + non-MoE GEMV); the prefill-only fused-gemm and
  dequantize/repack byte-pattern sites are deliberately out of scope.
- **Variant choice: bitwise-exact v3; v3b has no production analogue** — the
  production q8_1-int dot already applies the group scale once per group
  (the factored structure v3b approximates on the lab's fp path). Confirms
  the §4 "int-accum class" reading of the scale-factoring pointer.
- Correctness verdict-grade: op-level both backends on production shapes
  (40 instances × 2 shapes, NMSE 8.0e-5/8.9e-5 vs the 5e-4 class);
  **pre/post bitwise gate 160/160 sha256-identical** (token-identical
  decode); filtered test-backend-ops parity (3670 OK / 0 FAIL, identical to
  the pre-patch baseline — the full-run ADD(float) SYCL abort + 11 bf16
  SIGMOID/HARDSIGMOID tolerance FAILs are PROVEN pre-existing at both
  revisions via the control-lib snapshot); PPL 1.1034 vs 1.1030 reference
  (rel 0.00036, tol 0.02).
- **E2E verdict-grade tg128 A-B-A (quiet window, 6 mirrored arms, gates
  pass: controls ≥15 t/s, drift 2.9%): +1.8% t/s** (control mean 40.93 →
  treat mean 41.68; 6/6 directional separation, treat spread 0.3%) + tok/J
  2.05→2.10 (pkg rail, +2.3% — first production tok/J for this path; the
  lab's deferral honored).
- **Verdict: sub-expectation class** — the +3-4% projection assumed 1:1 lab
  conversion; production's int path already captures part of the tax
  (measure-don't-assume, as §10's F-EP1 pointer framed it). Recorded as a
  legitimate verdict per the honesty clause; **F-EP2 (different-arithmetic
  dot, lab ceiling +63.6-67.3% = 63-97% roof) is the recorded upside
  bound**. Expert-path backlog item 2: CLOSED-integrated.

## 13. Status append (2026-12-10, MTP fused draft-verify — item 3)

Full record: `results/kernel-mtpdv-impl/README.md` (evidence index §9).
Summary for the fusion thread:

- **What landed**: the fused batched expert-read for the B>1 MTP verify
  batch, selected inside `ggml_sycl_mul_mat_id` (no new GGML_OP — the
  census proved the expert path split-free at B>1, WI-0 §2). F-EP1-synced
  arithmetic (int-accum v3; the ksigns-parity == iq_sign_bits fold verified
  against ggml-common.h:509-527 — value-identical to the landed dots),
  device-side stable grouping (single-WI counting sort; -1 ids → sentinel
  zero-fill), zero host syncs, eligibility-gated + `GGML_SYCL_MTP_DV`
  toggle. The B=8 IQ2_XXS local-memory wall class is sidestepped by the
  int form (no w[32]/xptr[B] materialization — record §4.1); the lab's
  smem-staging A/B (WI-1) measured the fp-path wall that motivated it.
- **The production-layout discovery** (probe3 — the run's most reusable
  finding): production verify nodes differ from the design's RE assumption
  — gate/up src1 [K,1,B] broadcast BUT ids a STRIDED view (topk transpose);
  down src1 [K, n_expert_used, B] PER-SLOT activations (the
  weight_before_ffn graph path). Kernel v2 handles both layouts; the
  eligibility debug probe (`GGML_SYCL_MTP_DV_DEBUG`) that found it is kept
  as a diagnostic. The reorder-bail hypothesis was tested and dead (IQ2 is
  never reordered — ggml-sycl.cpp:5120-5144).
- **Verdict (verdict-grade, quiet window)**: leg 1 fused-vs-stock **+4.1%**
  (VERDICT-GRADE; direction robust; conservative read +1.7..+4.1%) +
  tok/J MTP path 1.44→1.60 (+10.6%); leg 2 fused-vs-nomtp **-4.4%** — MTP
  speculation is net-negative vs no-MTP on t/s for this workload even with
  the kernel (the serving-level MTP value question is the parent/serve-doc
  decision). Overlap realized **1.43-1.45×** — the design's value-model
  correction confirmed by measurement: the prize is the overhead delta at
  partial overlap, not the 4.73×/token full-overlap ceiling. V-D
  output-preservation hypothesis verification: DIFFER at char 143 —
  batched-verify fp association is not bitwise (the same sensitivity any
  batched spec-decoding implementation has); recorded either way per the
  honesty clause. Sub-expectation-class verdict recorded.
- **Correctness posture**: G6 kernel-vs-kernel 400/400 (worst 3.4e-05, both
  ids layouts) + TBO filtered pre/post STATUS-IDENTICAL + PPL 1.1022 vs ref
  1.1030 + fused-vs-CPU 6.2-6.6e-05/token; the strict G1 1e-8 op-level gate
  did not complete a full clean run (a harness-flow device-lost — the
  production interleave is verified clean: probe4 210 selections,
  server-alive); the MTP-off contract holds (PPL + TBO + the B=1 path
  untouched: the branch sits after the MMVQ block, B>1-only).

## 14. Status append (2026-12-10, sparse-gather FA / QSA indexer — item 4)

Full record: `results/kernel-sparsefa-impl/README.md` (evidence index + raw
logs under `raw/`). The LAST kernel-backlog item; merge-order F-EP1 ✓ →
item-3 ✓ → this. Three landed pieces, three honest verdicts:

**W1 — enable + validate the env-gated sparse-gather FA (`GGML_SYCL_SPARSE_FA`):
NEUTRAL (no single-stream decode speedup).** The kernel was already in the tree
(additive #28796 + ordering #30812 + graph #28725) but UNMEASURED. Two findings
the design predated: (1) the *verification methodology* — this `llama-bench`
builds separate tests per `-p`/`-n`, so a `tg` test decodes from an EMPTY prompt
(n_kv ≤ n_gen, below the 5120 MIN_RATIO gate); the path only engages under
`-pg PP,TG` / a server `/completion` at ctx. An instrumented probe proved the
path FIRES correctly (`applicable=1 n_kv=8192 hint=2051 finite=2049`, K in the
post-permute `[d,n_kv,heads]` layout the gather expects) — the design's "W1
needs no port" premise HOLDS; the earlier "never engages" reading was a bench
artifact, not a code defect. (2) the *envelope* — a window-gated server-based
A-B-A ladder (2k/8k/32k/140k, decode t/s at ctx via `predicted_per_second`)
measures **8k +0.9% (quiet, verdict-grade, drift 2.3%)** and **140k +2.2%
(drift 7.6%, within noise)**; 32k inconclusive (window contamination both
runs); 2k inert (the gate). Correctness is clean: DEBUG first-decode at
8k/32k/140k = fa_lines 90, finite ∈ [2048,2051] (= n_sel − tail overlap; 2051 =
top_k 2048 + 3), OVERFLOW 0; PPL reproduces the reference (1.1031 vs 1.1030,
tol 0.02). **Why neutral:** single-stream decode at these ctx is NOT
KV-bandwidth-bound — the 140k full-KV read is ~3-5 ms of an ~87 ms/token step
(the rest is MoE FFN, the indexer's own full-cache scoring pass that sparse-FA
does NOT remove, gather indirection, launch overhead), so cutting the attention
KV read ~94.5% moves wall-clock ~0-2%. The design's "−94.5% KV ≈ 56% of the
byte budget" was a MEMORY-TRAFFIC figure; the wall-clock prize it implied does
not exist single-stream. The batch/multi-stream SERVING win (where KV bandwidth
is contended) is NOT what this ladder measures — recorded UNMEASURED (a W4/W5-
class follow-up), not refuted.

**W2 — SYCL `GGML_OP_TOP_K_MASK` kernel (the QSA keep-list builder): a real,
verdict-grade win.** The op + CPU reference + qwen4exp fused emission +
resolve_fused_ops probe all pre-existed; only the SYCL kernel was missing, so
the probe disabled the fused emission at ctx init and production fell back to a
~22-node/layer device mask chain (~220 nodes/token). `top-k-mask.{hpp,cpp}` is
a raw-bit data-movement transcription of `ggml_compute_forward_top_k_mask` (the
output is discrete — mask-value bits / -inf bits — so bit-exact parity is the
gate class; the FMA-contraction tolerance does not apply), two ordered launches
(fill -inf, scatter keeps), USM-only, WG-padded nd_range + gid guards, no host
syncs. `GGML_SYCL_TOP_K_MASK=0` is a same-binary A/B knob (the
GGML_ROUTER_FUSED / GGML_SYCL_MTP_DV pattern). Evidence: **census 3424 → 3204
nodes (−220), fused TOP_K_MASK now ON SYCL0 (10/dump)** with the resolve line
flipping "not supported, disabled" → "enabled"; **PPL preserved** (knob1 1.1030
vs knob0 1.1028, |Δ| 0.0002, both vs ref 1.1030); **tg128 A-B-A +15.7%
verdict-grade** (knob0 15.67/16.48 vs knob1 18.60, drift 5.0%, quiet probes) —
the same −220-node class as the router-fusion +7.4% anchor, a larger effect
(the mask chain's per-node overhead exceeds the router's); **bit-exact vs the
in-tree CPU reference, 74/74 cases** (n_kv {512,8192,143360} × {F16,F32} × T=1
+ T=4 broadcast; the kernel output is byte-identical to the CPU reference — the
op-test's hand-written golden had a blocks-tensor layout bug, fixed, now
74/74). Caveat recorded: tg128 is the overhead-dominated empty-prompt regime
(the win shrinks at production ctx where compute dominates), but it is the
convention-comparable metric (the router anchor used it too).

> **AMENDMENT 2026-12-10 (window-class correction; record §9, evidence
> `results/kernel-sparsefa-impl/raw/w2e2e-amend/`):** the "quiet probes" label
> on the +15.7% above is wrong — 8.68-9.63s is the DEGRADED band (quiet =
> 5.3-6.2s). Quiet-window re-stamp (same binary/protocol, W0-class control
> anchor 43.76 t/s, probes 5.31-5.62s): **+4.66% VERDICT-GRADE (drift 3.14%)
> = the honest product number**; the degraded window amplified it ~3.4× — the
> same window-sensitivity class as the router (+29-34%→+7.4%,
> results/2026-12-09-quiet-campaign/ §4) and the graph claim (refuted to
> −1.1%, §6.8). The "larger effect than the router" comparison mixed window
> classes and is withdrawn (quiet-vs-quiet: +4.7% < +7.4%).

**W3 — determinism hardening (index-order compaction + loud overflow guard):
DETERMINISTIC.** The upstream atomic `fetch_add` mask compaction made the
gather order run-to-run variable (fp32 online-softmax accumulation ⇒ ulp drift
⇒ a threat to the MTP-off bit-stability contract, design risk R5). Replaced with
a 3-pass index-order (stable) compaction — per-chunk finite counts → exclusive
prefix sum → in-order scatter — so the gathered SET is identical and the ORDER
is ascending-index deterministic every run. The silent drop-on-overflow
(fattn-sparse.cpp:52-54, a wrong hint read `indices[]` out of bounds) becomes a
CLAMPED count (no OOB possible) + in-order drop + an `overflow`/`total` flag the
DEBUG path reports loudly (production-loud-without-a-host-sync is impossible by
construction — any host read serializes the queue — so the clamp makes overflow
bounded+deterministic and the DEBUG flag + first-decode gates are the loud
validation). A 3-server-session × 2-completion determinism probe (MTP-off,
SPARSE_FA=1, 7631-tok prompt ⇒ path engaged) = **6/6 identical token-sha
⇒ VERDICT: DETERMINISTIC** — the contract holds with the path on. The contract
suite `scripts/sparse_fa_mask_semantics.py` was extended with T5 (the W3
overflow-guard semantics: clamped count + index-order kept + overflow flag +
dropped accounting) — 91/91 PASS.

**Net for the fusion thread:** item 4 lands a verdict-grade +15.7% (W2, node
reduction — the same lever as router-fusion) and a determinism/contract fix
(W3), but the sparse-ATTENTION KV-read reduction (W1) is wall-clock-neutral
single-stream on this stack — the long-context serving win the design hoped for
is a batch-regime question, left UNMEASURED (W4/W5). Decision-log entry:
2026-12-10 kernel-sparsefa. Results: results/kernel-sparsefa-impl/README.md.

> **AMENDMENT 2026-12-10:** the "+15.7% verdict-grade" net claim above carries
> the corrected window class — its probes (8.68-9.63s) were the DEGRADED band,
> and the quiet-window re-stamp (same binary/protocol + control anchor) gives
> **+4.66% tg128 VERDICT-GRADE = the honest product number** (record §9; see
> the W2 paragraph's amendment note). The kernel, census (−220 nodes),
> bit-exact 74/74, PPL-neutral and W3 determinism claims are window-
> independent and unaffected.


---

## 15. Status append (2026-12-12 — fusion stage 1 landed: window-stable + contention win, honest GATE-FAIL at QUIET)

The stage-1 lever (ARCHITECTURAL-RETHINK §4a: the remaining measured
latency-bound classes) landed as PR #96 — patch `engine-patches/0006`
(shexp router gate row + indexer q/k merge; knobs `GGML_SHEXP_FUSED` /
`GGML_INDEXER_QK`, default ON, `=0` reproduces the production paths exactly).
Record: `results/fusion-stage1/`.

- **Honest verdict — C7 (definitive, uniformly QUIET, drift 0.6%): GATE-FAIL
  on ratio**: +0.2% aggregate < the pre-registered +3% bar (anchor 42.88 ≥ 42
  PASS, drift PASS, QUIET PASS). Per-op at QUIET: shexp +1.3%, idx −1.7% —
  noise. **The fusion lever is exhausted at QUIET grade** — the ~13 µs launch
  tax is hidden in a quiet window. Recorded per the dispatch memo: the
  persistent-kernel prototype decides the path.
- **The window-stability finding (the real win)**: stage1 tg128 is strikingly
  stable across windows (42.66–43.43, spread ≤ 1.2% within a campaign) while
  base swings 28.9–43.2 — fusion cuts host-dispatch sensitivity. Under host
  contention the win is real: **+2.6 to +19.4%** (C1/C3/C4/C5/C6 — dispatch
  reduction pays most when the host is busy).
- **Correctness**: op-level PASS both backends (40 instances; ids exact;
  weights 1.043e-7 SYCL / 2.980e-8 CPU; gate 1.788e-7 / 0.0 bit-exact);
  E2E greedy output identical (seed 7, top-k 1).
- **Where this leaves the fusion thread**: the router +7.4% / TOP_K_MASK
  +4.66% anchors stand (call-count reduction converts); stage 1 closes the
  remaining latency-bound classes at QUIET grade. The persistent-kernel
  prototype (PR #94, GO — 1.81×/1.83× combined in-graph) is the path forward:
  stage 3 active, engine-core lane in flight.
