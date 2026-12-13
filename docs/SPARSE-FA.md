# SPARSE-FA — design of record: QSA sparse-attention / indexer path for the B50 engine

**Workstream**: Phase 2 kernel backlog item 4 (sparse FA / QSA indexer) — docs/PLAN.md
Phase-1 remainder bullet "Qwen4-specific paths"; QUANT-CO-DESIGN §6 ("the long-context
wall is engine kernel work") / §7 (sparse FA named in the headroom staging).
**Date**: 2026-12-09 · **Branch**: `feature/sparse-fa-design` (off master `3d42add`)
**Status**: **DESIGN-ONLY** — no GPU measurement, no host builds were run for this doc
(a sibling workstream, F-EP1, owns the host GPU + build tree this session). Every
number below is either cited to a stamped record / pinned source, or marked
*(est.)* with its basis. The implementation brief is
`results/sparse-fa-design/IMPLEMENTATION-BRIEF.md`; the gap-census record is
`results/sparse-fa-design/README.md`.

**Trees** (drift note resolved per results/kernel-expert-path/README.md §1.1):
- citation reference = `~/llama.cpp_stockpin` @ `0570c9701` (= pin b12992-1-g0570c9701,
  stable; all file:line cites below verified by reading it on 2026-12-09);
- **engine tree of record = `~/llama.cpp_mainline` @ `c0589dc8c`** (branch
  `engine-op-router-fused` = 0570c9701 + the 5 ROUTER_FUSED commits; expert-path
  code byte-identical to the pin there) — the implementation child works HERE;
- `~/llama.cpp` (unsloth fork @ `46cbf0e95`, "IQ1 narrow-grid carry") is **NOT** the
  engine tree and **lacks the entire QSA-fused stack** (no `fattn-sparse.cpp`, no
  `GGML_OP_TOP_K_MASK`, no `build_qsa_sel` fused emission — verified by grep 2026-12-09).
  Do not target it; a port there would be far larger than the design below.

---

## 1. Model facts (ground truth)

From docs/MODEL.md + docs/QWEN4-SEMANTICS.md §0 (GGUF-verified at the pin):

| fact | value | cite |
|---|---|---|
| hybrid layers | 41 slots = 30 SSM/GDN + 10 trunk full-attn + 1 MTP (blk.40) full-attn | QWEN4-SEMANTICS §0 |
| full-attn = QSA layers | **11** (trunk 3,7,…,39 = 10 + MTP blk.40); `full_attention_interval=4` | MODEL.md; GGUF `recurrent_layers` |
| indexer | 4 heads, key dim 128, **top_k 2048**, `compress_ratios`/`indexer_kpool` = 4 on all 11 QSA layers | MODEL.md; QWEN4-SEMANTICS §0 |
| GQA | 16 q / 2 kv heads, head dim 256 | MODEL.md |
| per-token decode weight traffic | **1936.1 MiB/token** (UD); attn paths 213.3 MiB + indexer 25 MiB of it | QWEN4-SEMANTICS §8 |
| KV read, dense FA (default!) | `n_kv × 20 KiB`/token total → **160 MiB @ 8k ctx, 2.7 GiB @ 140k** | QWEN4-SEMANTICS §9 |
| KV read, sparse-gather FA | ≈ `10 × n_sel × 2048 B` = **~40-50 MiB/token, ctx-independent** (n_sel = 2051) | QWEN4-SEMANTICS §9; §2 below |
| selection budget | `n_sel = kpool·min(n_pool, top_k/kpool) + kpool − 1` = **2051** cells (512 pools × 4 + 3-cell tail) once n_pool ≥ 512 | `src/models/qwen4exp.cpp:804` |
| user serving pattern | 140k–180k ctx (model metadata ctx 1048576) | MODEL.md §Model identity |

## 2. The current production path (verified source RE, 2026-12-09)

### 2.1 Per-QSA-layer decode chain (steady state, UD, SYCL0)

From the `GGML_SCHED_DEBUG=2` placement census (results/2026-12-09-engine-op/,
raw/scheddbg_n4.log, dumps 4–8 = production decode graphs, 3424 nodes each):

1. `index_k_proj` GEMV **bf16** [2048,128] → raw key; concat with zeroed pool slot;
   `SET_ROWS` into the indexer KV cache (`cpy_k`, raw keys cached unrotated —
   `src/models/qwen4exp.cpp:838-843`, QWEN4-SEMANTICS §2).
2. Pool lifecycle: gather the ubatch's new pools → mean of 4 member raw keys →
   RMSNorm → RoPE at the block's first-member position → `scatter_pooled`
   (`qwen4exp.cpp:849-868`); then gather **all** `n_pool` pooled keys by cell
   (`gather_pooled`, `:869`) — the 4×-compressed scoring read (≈n_kv/4 × 128 elems).
3. `index_q_proj` GEMV **bf16** [2048,512] → q [128, 4, T], RMSNorm, RoPE (`:873-877`).
4. `ggml_lightning_indexer(q, pooled, weights=1/√128, pool_mask)` → score
   [n_pool, T] (`:879-883`; op contract `ggml/include/ggml.h:2515-2530`).
5. `ggml_top_k(score, 512)` — unordered top pools (`:885-887`; SYCL HAS a TOP_K
   kernel: `ggml-sycl.cpp:6435, 7805`, radix select `ggml_sycl_top_k_radix:3555`).
6. **Selection mask** — two paths (`:888-955`):
   - **fused** (`cparams.fused_top_k_mask`, `:894-902`): ONE `ggml_top_k_mask`
     node (op enum `ggml.h:417`, decl `:2592-2598`, CPU reference
     `ggml/src/ggml-cpu/ops.cpp:11869-11953`). **SYCL does NOT support it** —
     no case in `do_ggml_backend_sycl_device_supports_op` (`ggml-sycl.cpp:7861-7866`
     ends `default: return false`; TOP_K exists at :7805, TOP_K_MASK does not),
     so the scheduler would place the node on CPU.
   - **fallback** (`:905-955`): ~23-24 scheduled device nodes/layer —
     fill(−inf)[n_kv+n_sel] + repeat + fill(0) + repeat + GET_ROWS(pool_idxs) +
     CONCAT(tail) + live-pool/live-tail clamp chain + CUMSUM dump-row remap +
     SET_ROWS scatter + view + cont — i.e. **O(n_kv) device work per token per
     layer**, all on SYCL0 in steady state (census-verified: dumps 4–8 show the
     whole chain on SYCL0, zero indexer CPU splits).
7. **Dense GQA FA** over the FULL K/V cache views with the [n_kv, T] mask
   (`build_attn_qsa` `:959-1016`; `build_attn_mha(..., n_sel, ...)` `:1007`;
   the n_sel hint lands in the FA op via `ggml_flash_attn_ext_set_n_kv_max`,
   `src/llama-graph.cpp:3261-3262`; contract: "n_kv_max must bound the number of
   finite entries in every mask row", `ggml.h:2308-2310`). Kernel selection on
   BMG G21 (B50), D=256, single-query decode = **VEC** vector kernel
   (`fattn.cpp:279-289`: "BMG, D=256: single-query decode runs materially faster
   on the vector kernel … 832 vs 1150 us at kv=65536, GQA4, **B70-measured**").
   The dense kernel iterates **all n_kv cells**; the mask only restricts softmax
   support, not KV bandwidth (QWEN4-SEMANTICS §2.8).

### 2.2 The sparse-gather FA that already exists (upstream, env-gated OFF)

`ggml/src/ggml-sycl/fattn-sparse.cpp` (268 lines, added by upstream PR #28796
`cd74ef627` 2026-09-25; ordering fix #30812 `8115b4c31`; graph record/replay
support #28725 `7377bada8` — all three are in 0570c9701 and therefore in the
engine tree of record):

- hook: first thing inside `ggml_sycl_flash_attn_ext` (`fattn.cpp:324-326`) —
  if applicable, gather + re-dispatch, else fall through to dense.
- mechanism (`fattn-sparse.cpp:174-268`): reset counter → **compact** the finite
  mask entries into an index list (atomic `fetch_add`, unordered — `:29-56`) →
  **gather K rows / V rows / mask** into scratch buffers of `n_kv_g` slots
  (`:60-115`, plain byte-copy row gather, padding zeroed) → shallow-copy the
  Q/K/V/mask tensors retargeted at the gathered buffers, `op_params[4] = 0`
  (re-entry guard) → re-dispatch the UNCHANGED dense kernel on n_kv_g rows.
- applicability (`:117-172`): `n_kv_max > 0`; no max_bias/logit_softcap;
  **Q->ne[1] == 1 (single-token decode only)**; 3-D K/V + 2-D mask; mask f16
  with `ne[0] >= n_kv`; K/V row-contiguous (`nb[0] == type_size`), row sizes
  % 4 == 0; and the size gate —
  `n_kv_g = GGML_PAD(n_kv_max + margin, 256)`, applicable iff
  **`n_kv_g × SPARSE_FA_MIN_RATIO(=2) <= n_kv`** (`:8-9, 165-168`).
- env knobs (`ggml-sycl.cpp:496-498`, logged `:634-636`, documented
  `docs/backend/SYCL.md:838-840`): `GGML_SYCL_SPARSE_FA` (**default 0**),
  `GGML_SYCL_SPARSE_FA_DEBUG` (0; prints `[FA-SPARSE] n_kv=… finite=… OVERFLOW`
  with a D2H memcpy+wait — a serialization point), `GGML_SYCL_SPARSE_FA_MARGIN`
  (default 256 — slack for "always-attended positions" callers may exceed the
  hint with, `:23-26`).
- **production arithmetic** (n_sel = 2051, margin 256): n_kv_g =
  GGML_PAD(2307, 256) = **2560**; sparse engages iff **n_kv ≥ 5120** — i.e. it
  is silently OFF at bench-default ctx and at any ctx < 5120, ON from ~5k up.
  Read ratios: 31.25% @ 8k (vs the ideal 2051/8192 = 25% — margin+pad tax),
  **1.79% @ 140k**, 1.42% @ 180k. (Pinned by `scripts/sparse_fa_mask_semantics.py`
  T4 — runs anywhere, 68/68 PASS 2026-12-09.)
- overflow behavior: compaction drops indices beyond n_kv_g **silently**
  (`:52-54` guard; only the DEBUG flag reports OVERFLOW, `:221-229`) — a wrong-
  result failure mode, not a crash. Production headroom at n_sel=2051 is 509
  slots (2560 − 2051); the hint is exact for qwen4exp (mask has exactly n_sel
  finite entries/row by construction, less when the tail overlaps a picked
  pool), so overflow requires a wrong hint — but the guard must not stay silent
  (risk R4).
- determinism: the atomic compaction makes the gathered K/V **order** run-
  dependent; the upstream comment ("Unordered output is fine: softmax over the
  selected set is permutation invariant", `:28`) is true in exact arithmetic,
  **not** under fp32 online-softmax accumulation — a new ulp-level
  non-determinism source inside the MTP-off determinism contract (SERVING.md
  §6.1). Risk R5; fix = work item W3.

### 2.3 The fused-op probe machinery (why the fused path never reaches production)

- `cparams.fused_top_k_mask = true` + `auto_ftkm = (indexer_top_k > 0)` by
  default (`src/llama-context.cpp:314-316`); `resolve_fused_ops` (`:644-720`)
  builds a probe graph per fused family, asks the scheduler which backend got
  each fused node, and disables the op on device mismatch
  (`:666-687`; probe decl `:157`, ftkm resolve call `:714-717`).
- On SYCL the TOP_K_MASK node lands on CPU → mismatch → **disabled at context
  init** with the warning seen in every server log
  ("layer 3 is assigned to device SYCL0 but fused top-k mask is assigned to
  device CPU … not supported, set to disabled" — results/2026-12-07-baseline/
  mtp_server_mtp_on.log:5-6, mtp_server_mtp_off.log:35-36; the MTP log also
  shows **layer 40** — the draft layer hits the same path).
- Consequence: production graphs take the fallback chain (§2.1.6), and the
  fused emission is dead code on SYCL until a SYCL TOP_K_MASK kernel exists
  (work item W2).

### 2.4 CENSUS CORRECTION to results/2026-12-09-engine-op §A.0 (important)

The engine-op record's headline "the only CPU splits in the decode graph are
the sparse-attention indexer TOP_K_MASK nodes (10/decode-dump)" is **an
artifact of dump misclassification**, corrected here from the same raw log
(`raw/scheddbg_n4.log`, 9 graph dumps):

| dumps | shape | TOP_K_MASK nodes | CPU splits | identity |
|---|---|---|---|---|
| 0–3 | 3204 nodes | 10 each (30 mentions) | 11 each (10 indexer + 1 input) | **probe graphs** built BY `resolve_fused_ops` (HC pre/comb/post + ftkm) while `fused_top_k_mask` was still true — the resolve INFO/WARN lines interleave exactly here (log lines 1578, 4958, 8338, 11718, 11719, 15099-15100) |
| 4–8 | 3424 nodes | **0** | **1 each** (the input-layer split `SPLIT #0: CPU # 0 inputs`, present in every graph) | **production decode graphs** (post-disable): full indexer chain + ~23-node fallback mask build + dense FA, **all SYCL0** |

The 3424 − 3204 = 220 = 10 layers × 22 net nodes is exactly the fallback chain
replacing the single fused node. The engine-op record's raw counts are correct;
its "4 decode + 5 prefill-class" labeling was wrong (there is no prefill in a
`-p 0 -n 4` run). **Design consequence**: the per-decode indexer cost is NOT
CPU-split cost — it is (a) ~220-240 small SYCL0 nodes/token (launch-tax class),
(b) O(n_kv) mask-build device traffic/token, (c) the dense FA KV read. The
CPU-split framing stays relevant only for the one-time startup probe graphs
(and for any future force-enable of the fused op without a SYCL kernel). The
sibling record is a shared doc — this note annotates, it does not edit it.

## 3. Why is sparse FA disabled by default? (RE question 1 — verdict)

**UNMEASURED, with three structural preconditions unmet.** Evidence:

1. **Never enabled in any stamped campaign**: every arm log in the repo dumps
   `GGML_SYCL_SPARSE_FA: 0` (results/2026-12-07-baseline/*.log:49-51,
   results/2026-12-08-postreboot-baseline/*.log, results/converter-tier1/s5/*.log
   — grepped 2026-12-09, 100% of env dumps). No correctness or perf record for
   it on B50 exists in any era. It is not "disabled because it measured bad";
   it is "off because nobody turned it on" (upstream default 0, `ggml-sycl.cpp:496`).
2. **The ctx gate makes it a no-op at bench ctx**: MIN_RATIO ⇒ OFF below
   n_kv 5120 (§2.2) — llama-bench's default-ctx arms would show literally
   nothing, so a casual early A/B could easily have been abandoned as
   "no effect / broken" (validation protocol must stamp ctx per arm).
3. **The fused selection op it pairs with is probe-disabled on SYCL** (§2.3) —
   upstream shipped the gather path without the mask path being device-native,
   so the two halves of the QSA win were never jointly exercisable without
   W2 (the fallback mask chain still runs; the sparse path only shrinks the
   FA read).
4. Known-hardening gaps (all design-stage findings, none measured as failures):
   silent overflow drop (R4), atomic-order non-determinism (R5), quantized-KV
   interaction untested (R8), graph-capture compatibility untested on this
   stack (R7; upstream added record/replay support in #28725 but this tree has
   graphs KEEP-OFF anyway).

## 4. Design — work items (numbered; the implementation brief expands these)

Effect classes: **BW** = device byte traffic, **OPS** = node/launch count,
**LAT** = latency/serialization, **QA** = quality/correctness envelope.

### W1 — Enable + validate the upstream sparse-gather FA (the fast path) — P1
- **target**: engine tree of record (`~/llama.cpp_mainline`); code already
  present (fattn-sparse.{cpp,hpp} + fattn.cpp:324 hook + env gates) — **no port
  needed on this tree**; on any tree lacking it, cherry-pick `cd74ef627` +
  `8115b4c31` + the `7377bada8` fattn-sparse hunks (3-file changeset + doc).
- **change**: runtime enablement only (`GGML_SYCL_SPARSE_FA=1` in the arm env,
  scoped INSIDE the detached launcher per campaign discipline) + the W1
  correctness gates below + a serving-profile knob entry (serving_config.py
  ENV_KNOBS already lists `GGML_SYCL_SPARSE_FA` — flip its `status` field
  pending→validated/rejected as evidence lands; that file is SHARED — coordinate
  the one-line status edit with the parent at merge time).
- **expected effect**: BW — KV read at 140k drops 2.7 GiB → ~50 MiB/token
  (−94.5% of the KV budget; cited §1); est. FA-side device time ~18 ms/tok →
  ~1-2 ms/tok @ 140k *(est.: basis = B70-measured VEC rate class 832 µs @
  kv=65536, fattn.cpp:279-281 ⇒ ~160 GB/s effective KV streaming × the §1 byte
  tables; UNMEASURED on B50 — the validation campaign measures it)*. Short-ctx
  (≤5k): **neutral by design** (gated off).
- **correctness gate**: (a) first-decode `GGML_SYCL_SPARSE_FA_DEBUG=1` run at
  every validation ctx: no OVERFLOW line, `finite == n_sel` (±tail-overlap
  reduction); (b) output parity sparse-on vs sparse-off at ctx ≥ 8192 (logit
  max_abs ≤ f16-accumulation class; E2E = llama-perplexity vs the stamped
  reference 1.1030, tol 0.02 — engine-op S6 precedent); (c) PPL + smoke +
  determinism (MTP-off, n≥2-3 runs per build state — determinism-lottery
  lesson, results/2026-12-09-quiet-campaign §6.7).
- **measurement plan**: ctx-ladder A-B-A (2k/8k/32k/140k), quiet-window gated
  protocol (brief §V); expect NEUTRAL at 2k (gate off — that IS the check),
  growing win with ctx; tok/J via energy{1,2}_input counters.

### W2 — SYCL `GGML_OP_TOP_K_MASK` kernel (the structural fix) — P1
- **target**: `ggml/src/ggml-sycl/` — new `supports_op` case + kernel (follow
  the ROUTER_FUSED 5-patch precedent in `engine-patches/`, results/
  2026-12-09-engine-op §B: op/CPU-ref/emission/probe all already exist here,
  so this is a **backend-only** patch: supports_op case next to `GGML_OP_TOP_K`
  (`ggml-sycl.cpp:7805`) + dispatch case next to `:6435` + kernel file).
- **change**: one kernel per QSA layer replacing the ~23-node fallback chain:
  per mask row — write −inf across n_kv, scatter the `keep` value into the
  cells of every LIVE pick (score > −inf gate; blocks = pool_idxs [kpool,
  n_pick]) + the tail cells; semantics = the CPU reference
  (`ops.cpp:11869-11953`) pinned by `scripts/sparse_fa_mask_semantics.py`
  (T1/T2 — out-of-range skip, invisible-pool skip, idempotent duplicates,
  sentinel skip). Output is discrete (0.0 / −inf) ⇒ **bit-exact parity with
  the CPU reference is achievable** (unlike the router op's fp arithmetic —
  tolerance gates not needed here; FMA-contraction lesson engine-op §B.ii-5
  does not apply to pure data movement).
- **constraints** (tree lessons, all cited in the skill/records): nd_range
  padded to WG multiples + in-kernel gid guards (LZ rejects non-uniform WGs);
  USM device pointers only (host-pointer kernel args = the 2026-12-08 wedge
  class); no host-visible state; graph-capture-safe (no waits/memcpys — the
  debug path's memcpy+wait pattern is the anti-example).
- **expected effect**: OPS — production decode graph 3424 → ~3204 nodes/token
  (−220 = the census-measured delta, §2.4); O(n_kv) mask-build traffic → one
  n_kv-sized write per layer (−~20 MB/token @ 140k *(est.: 10 layers ×
  ~3× mask bytes written by the fill/repeat/scatter chain; basis = semantics
  §9 "bytes negligible; the cost is op count/latency" + the 26-83 µs serialized
  per-op floor class from optime)*); removes the probe-disable oddity (fused
  emission survives → the graph the probe validated IS the production graph);
  short-ctx t/s effect **low-single-digit % class** *(est.; the only anchor is
  the router-fusion precedent: −240 nodes/tok → verdict-grade +7.4% tg128,
  results/2026-12-09-quiet-campaign S2 — the QSA mask chain is the same
  small-op class; UNMEASURED E2E)*.
- **correctness gate**: op-level vs CPU golden on production shapes
  (n_kv ∈ {512, 8192, 143360} × T=1, f16 + f32 mask, duplicate/invisible/
  overlap fixtures from the test script) — bit-exact; then E2E: emission
  census (GGML_SCHED_DEBUG=2 + llama-bench `-v`, trigger per engine-op §A.0 —
  expect TOP_K_MASK=10/dump ON SYCL0, chain nodes 0), PPL parity, determinism.
- **measurement plan**: tg128 A-B-A short-ctx (W2-only effect, expected small
  positive) + the W1 ctx-ladder (W1+W2 combined arm).

### W3 — Determinism hardening + overflow guard — P1 (gates any default flip)
- **target**: `fattn-sparse.cpp` compaction (`:29-56`) + overflow guard
  (`:52-54`).
- **change**: (a) replace atomic-`fetch_add` compaction with **index-order**
  (stable) compaction — classic 2-pass stream compaction (per-block finite
  count → prefix sum → scatter) or a single workgroup-ordered scan; the
  gathered set is identical, the ORDER becomes deterministic ⇒ FA accumulation
  order deterministic ⇒ the MTP-off determinism contract (SERVING.md §6.1)
  survives the sparse path. Cost: one extra mask read (n_kv × 2 B — 280 KB @
  140k, negligible vs the 2.6 GiB saved). (b) overflow: keep the drop-guard
  but add a debug-build assert / first-decode verification hook so the failure
  mode is loud in validation instead of silent in production.
- **expected effect**: QA — restores bit-stability of the greedy-decode
  fixture protocol under SPARSE_FA=1 (the 3×64 MTP-off cell stays a valid
  contract cell with the sparse path on).
- **correctness gate**: `sparse_fa_mask_semantics.py` T3 SET-invariance
  already pins the property; add the device-side gate = greedy 3×64 fixture
  determinism n≥2-3 per build state (quiet-campaign discipline) with the flag
  ON, plus the existing parity gates.
- **measurement plan**: none beyond correctness (determinism is a gate, not a
  perf claim).

### W4 — Index-direct fused selection (end-state; DEFERRED until W1-W3 land) — P2
- **target**: new fused op (score + top_k + pool_idxs + tail_idxs → compacted
  index list directly, no [n_kv] mask materialization) + a gather-FA variant
  consuming indices instead of compacting a mask.
- **why deferred**: W1+W2 already capture the byte + op-count wins with
  upstream-shaped code; W4 removes the remaining O(n_kv) mask write + scan
  (~2.7 MiB/token @ 140k — small) at M-L design effort and a new op contract.
  Re-open only if long-ctx serving shows the mask path matters after W1-W3.
- **expected effect**: BW/OPS residual (small); design sketch stays here so
  the later child doesn't re-derive it.

### W5 — Indexer bf16 GEMV dispatch-gap coordination — P2 (separate fix class)
- **finding (this session, cited)**: `index_q_proj`/`index_k_proj` GEMVs are
  **bf16** (MODEL.md tensor inventory) and run at **109/99 µs per call
  serialized, 2.30 ms/tok total, 1.15% of device** (optime UD census,
  results/2026-12-08-tier-envelope/pathology-investigation/optime/agg_UD.csv —
  rows `blk.*.indexer.{q,k}_proj.weight`, 10.08 calls/tok each). That is the
  oneMKL-direct/generic class (≈5-19 GB/s effective), the SAME dispatch-gap
  family as the 25× router GEMV (KERNEL-FUSION §1.4) and the 1319× ple_conv1d
  (bf16 misses the F16-only mul_mat_vec gate — docs/UPSTREAM-BF16-GEMV-GATE.md).
- **action**: NOT a sparse-FA kernel item — coordinate with the upstream
  bf16-gate fix (Option A-lean decision 2026-12-08 already carries it as a
  draft). It compounds with W1/W2 (the indexer GEMV cost remains after the
  sparse path lands); fix-then-re-measure the 2.30 ms/tok class against the
  lab F16 GEMV rates (5-20 µs for these shapes *(est. from roofline
  proportions: 512 KiB / 2 MiB at 100-160 GB/s class)*).

### Inventory (ADJACENT, out of scope — inventory only per brief)
- **GDN/SSM chunked-state kernels** (30 SSM layers): the sparse path does not
  touch them. Their decode cost: SSM-path weights 609.6 MiB/tok + recurrent
  state R+W 120 MiB/tok + conv history 5.6 MiB/tok (QWEN4-SEMANTICS §8/§9) =
  the largest single weight class after the experts. Separate backlog item;
  this design neither designs nor blocks it.
- **MTP fused draft-verify** (backlog item 3): blk.40 is a QSA layer — W1-W3
  apply to draft steps too (draft-cache n_kv is small ⇒ sparse gated OFF
  there; the W2 op-count win applies at every draft step). No interaction
  conflict; both can land in any order.
- **PLE host gather**: 1152 B/token — negligible, untouched.

## 5. Parity contract with the QSA semantics (what "correct" means)

1. **Selection**: res[c,i] = keep-value iff c ∈ cells(live picks of row i) ∪
   extra row i, else −inf; picks out of [0, n_pick) skipped; picks with
   score == −inf (invisible/filled pools) skipped; duplicates idempotent;
   tail always kept. = `ops.cpp:11869-11953` = `ggml.h:2585-2598` =
   `scripts/sparse_fa_mask_semantics.py` T1/T2 (68/68 PASS, pure stdlib,
   RPi-runnable).
2. **Bound**: the FA hint n_kv_max = n_sel must bound the finite count per row
   (`ggml.h:2308-2310`); production n_sel = 2051 (n_pool ≥ 512), n_kv_g = 2560,
   headroom 509; tail-overlap only reduces the count (T3).
3. **Threshold**: sparse engages iff n_kv ≥ 2·n_kv_g = 5120 at production
   constants (T4) — validation and serving policy must be ctx-aware.
4. **Scoring**: lightning indexer = rectified per-head score sum, weights
   1/√128 all-ones, f16 pool mask (`ggml.h:2515-2530`; QWEN4-SEMANTICS §2.4);
   pooled keys = mean of 4 raw → RMSNorm → RoPE at first-member position
   (`qwen4exp.cpp:849-868`); IMROPE layout per QWEN4-SEMANTICS §6 (unchanged
   by this design — no rope work here).
5. **FA math**: unchanged — the sparse path re-dispatches the SAME dense
   kernel on gathered rows (`fattn-sparse.cpp:231-265`); the VEC kernel's
   −inf handling is pre-existing (fattn-vec.hpp:19 HALF_MAX_HALF init guards
   the −inf−(−inf) NaN class); gathered padding slots carry −inf masks + zero
   rows, the same situation as causal dead slots today.

## 6. Expected-value analysis (RE question 4 — the honest case)

**The win envelope is context-dependent, and the honest headline is: this is a
LONG-CONTEXT/SERVING lever, not a short-ctx bench lever.**

| regime | per-token byte budget | sparse-FA effect |
|---|---|---|
| bench tg128 (ctx ≤ 5k) | 1936 MiB weights + ≤100 MiB KV | **~0** — MIN_RATIO gates the path OFF below n_kv 5120; W2 alone = −220 nodes/tok (low-single-digit % class, UNMEASURED) |
| serving 8k | 1936 MiB + 160 MiB KV | KV read −69% (31% ratio incl. margin tax) ≈ 110 MiB/tok saved |
| serving 140k (user pattern) | 1936 MiB weights + 2.7 GiB KV + 120 MiB state ≈ 4.7 GiB | **KV read −94.5% ≈ 2.6 GiB/tok saved ≈ 56% of the total per-token byte budget** — the single largest lever in this regime (QWEN4-SEMANTICS §9: "the default path moves ~2.7 GiB/token of KV that QSA's selection says is ~98.5% unnecessary") |
| serving 180k | ≈ 5.5 GiB | same, ~98% of KV saved |

- Time envelope *(est., UNMEASURED on B50)*: at the B70-measured VEC streaming
  class (~160 GB/s effective, fattn.cpp:279-281) the dense FA KV read costs
  ~18 ms/tok @ 140k; sparse lands ~1-2 ms/tok ⇒ **~16-17 ms/tok saved @ 140k**,
  ~2 ms/tok @ 8k. The engine's decode wall at short ctx is dequant/GEMV/launch
  class (58-82 GB/s effective vs 224 roofline, QWEN4-SEMANTICS §8) — sparse FA
  does not touch it; that is what F-EP1/F-EP2 (expert path) and the MTP item
  are for. **The two are complementary, not competing**: different byte classes.
- **Do-now case**: (1) the user's actual serving pattern IS 140k-180k — the
  regime where this is the biggest single lever; (2) the kernel already exists
  upstream and is already in the engine tree of record — marginal cost is a
  validation campaign (W1) + a backend-only op (W2, M effort, strongest
  in-tree precedent: ROUTER_FUSED) + a determinism patch (W3, S); (3) the
  probe-disable + census-artifact findings (§2.3-2.4) remove two standing
  confusions from the backlog; (4) long-ctx viability is a named Phase-2/3
  product requirement (MODEL.md serving pattern; QUANT-CO-DESIGN §6).
- **Do-later case (why it is NOT top priority)**: the Phase-2 exit anchor
  (≥2× incumbent ≈ 85 t/s class, short-ctx) is untouched by W1 (gated off at
  bench ctx); W2's short-ctx effect is unmeasured and precedent-bounded at
  ~+7% class; F-EP1 (+3-4% E2E projected, verdict-grade lab +20.9-25.5%) and
  MTP fusion (4.73×/token measured amortization) are larger short-ctx levers
  and F-EP1 is in flight NOW (build-tree serialization).
- **Verdict**: **DO NOW as backlog item 4, sequenced after F-EP1 lands** —
  W1 first (cheapest, unlocks the serving product's long-ctx wall), W2+W3
  next (structural + contract-safe), W4 deferred, W5 coordinated separately.
  Do NOT sell it as the short-ctx exit-anchor lever; sell it as the
  long-context lever + the −220-nodes/token structural cleanup.

## 7. Interactions

- **30 SSM layers**: untouched (no KV/FA on GDN layers). The sparse path
  affects exactly the 11 QSA layers = 10 trunk (decode) + blk.40 (draft steps,
  gated off at draft-cache sizes). Honest share: sparse FA addresses the KV-read
  term of the 11 layers only — the SSM layers' 609.6 MiB/tok weight class +
  120 MiB/tok state traffic are the adjacent workstream's prize.
- **MTP-on serving**: draft steps run blk.40's QSA at small draft-cache n_kv
  ⇒ sparse gated OFF there (dense is cheap); trunk QSA layers benefit. The W2
  op applies to draft graphs too (same emission path; the 12-07 MTP server log
  shows layer 40 hitting the same probe-disable). MTP acceptance should be
  re-checked post-W1/W2 (draft tokens change if any fp drift — W3 keeps it
  deterministic).
- **Determinism contract (SERVING.md §6.1)**: MTP-off = the only stable cell.
  W3 is mandatory before SPARSE_FA=1 joins any determinism-sensitive serving
  profile; until then the sparse arm is best-effort like MTP-on.
- **Graph capture (KEEP-OFF default)**: the sparse path pool-allocates during
  compute + resets via `single_task` (the #30812 ordering fix); upstream added
  record/replay support (#28725) and the debug path guards on recording state
  (`fattn-sparse.cpp:221`). Untested on this stack; graphs are off everywhere
  today (quiet-campaign verdict) ⇒ non-issue now; a test item if graphs are
  ever re-enabled (R7).
- **Quantized KV**: baseline is f16 KV (sparse path verified against f16 row
  layout). q4_0/q8_0 KV would take the DPAS direct-read path today; the
  sparse gather byte-copies quantized rows (row_size % 4 gate,
  `fattn-sparse.cpp:159-163`) and re-dispatches — plausible, **UNTESTED**
  (R8). Hadamard K/V rotation (quantized caches only,
  `llama-kv-cache.cpp:311-340`) applies before cache write, so gathered rows
  are rotation-consistent either way.
- **serving_config.py**: `GGML_SYCL_SPARSE_FA` is already in the ENV_KNOBS
  allowlist (scripts/serving_config.py:85-89, status pending) — the validated/
  rejected flip is a one-line shared-file edit; coordinate with parent at
  merge (file ownership).

## 8. Risk list (numbered; cited where possible)

| # | risk | class | mitigation / gate |
|---|---|---|---|
| R1 | device-wedge cascade: host-pointer kernel args or a killed-in-flight faulted kernel wedge the xe device silently; unbind/bind can D-state; **only QEMU power-cycle recovers** (skill pitfall 2026-12-08; engine-op run3 segfault+bcs fault) | ops | sparse path is USM-clean by construction (tensor->data under SYCL compute + pool USM); W2 kernel USM-only; preflight = RUN a trivial kernel; explicit-PID SIGTERM + wait, never kill -9/pkill mid-run; debug flag's memcpy+wait OFF in measured arms |
| R2 | non-uniform WG padding — LZ rejects (skill pitfall; fattn-sparse pads `GGML_PAD(n_kv,256)` correctly at `:36-39`) | kernel | W2 kernel: nd_range WG-multiple + gid guards (tree idiom) |
| R3 | USM-only kernel args (2026-12-08 incident class) | kernel | W2 harness I/O via backend tensor_set/get (engine-op S1 lesson); applicable() could add a device-buffer check (defensive, optional) |
| R4 | silent overflow drop: count > n_kv_g drops selected rows → wrong attention, no error (fattn-sparse.cpp:52-54; debug-only OVERFLOW print) | correctness | W1 gate (a) first-decode DEBUG verification at every ctx; W3 loud guard; production headroom 509 slots with exact hint (T3) |
| R5 | determinism: atomic compaction order → FA accumulation order → ulp drift → near-tie token flips; breaks the MTP-off contract cell if flipped naively | correctness | W3 index-order compaction before any default/profile flip; determinism n≥2-3 per build state (lottery lesson) |
| R6 | probe/resolve interplay: after W2 the fused emission survives → production graph shape changes (3424→~3204) → any census/harness keyed on node counts must be re-stamped | process | SCHED_DEBUG census re-run as a W2 gate (expect TOP_K_MASK=10/dump on SYCL0) |
| R7 | graph-capture compatibility of the sparse path (pool-alloc + single_task during compute) untested on this stack | perf/ops | graphs KEEP-OFF ⇒ deferred; bounded test item if graphs re-enabled |
| R8 | quantized-KV × sparse-gather interaction UNTESTED (f16 is the stamped baseline) | correctness | out of W1 scope; gate if quantized KV is ever adopted; Hadamard-rotation consistency noted (§7) |
| R9 | ctx-threshold misread: sparse OFF below n_kv 5120 → a default-ctx A/B shows nothing and reads as "broken/no effect" | process | validation protocol stamps ctx per arm; ctx-ladder mandatory (brief §V); T4 pins the threshold |
| R10 | host-side kpool bookkeeping (set_input_kpool, llama-memory-hybrid-idx.cpp:750-1003) stays CPU per token — contention-window dispatch exposure unchanged by W1-W3 | perf | recorded, out of scope; W4 would shrink device side only |
| R11 | indexer bf16 GEMV dispatch tax (2.30 ms/tok serialized) persists post-sparse-FA | perf | W5 coordination (UPSTREAM-BF16-GEMV-GATE fix); re-measure class after |
| R12 | tree drift: ~/llama.cpp (unsloth fork) lacks the QSA-fused stack entirely; engine tree of record is ~/llama.cpp_mainline @ c0589dc8c (kernel-expert-path §1.1) | process | implementation brief pins the tree + commits; F-EP1 coexistence: build-tree serialization (child starts after sibling lands or coordinates a separate worktree) |

## 9. Plain-English summary (the user reads this)

**What this is.** Qwen4's 11 full-attention layers don't attend to everything:
a small "indexer" scores the context in compressed blocks of 4 and keeps the
top 2048 cells (plus a 3-cell tail) — that's the QSA / sparse-attention design.
The engine today builds that keep-list on the GPU and then runs *dense*
attention over the **whole** KV cache anyway: the mask only zeroes out softmax
terms, it doesn't save any memory reads. At your 140k-180k serving context
that means ~2.7 GiB of KV reads per token — more than the entire 1.9 GiB of
model weights — of which QSA's own selection says ~98.5% is unnecessary.

**What exists.** Intel's upstream llama.cpp already ships the fix for the
GPU side (a "gather the kept rows, then run attention on just those" path,
`fattn-sparse.cpp`, env knob `GGML_SYCL_SPARSE_FA`, default OFF) and it is
already inside the engine tree the project uses. It has simply never been
turned on or measured here — every logged campaign ran with it at 0. It also
silently does nothing below ~5k context (a built-in size gate), so bench-run
tests would show zero effect even when enabled.

**What's missing / what we'd build.** (1) Turn it on and *prove* it: correctness
gates + a context-ladder A/B campaign (2k/8k/32k/140k) with the project's
quiet-window discipline. (2) A small GPU kernel for the keep-list builder that
the tree currently lacks — today that path is auto-disabled on the GPU and
falls back to ~23 tiny GPU ops per layer per token (~220 ops/token total);
one fused kernel replaces them (the router-fusion work proved this op class is
worth ~+7% end-to-end). (3) A determinism patch: the upstream gather uses an
atomic counter whose order varies run-to-run, which would break the project's
MTP-off bit-stability contract; a stable index-order compaction fixes it
cheaply. (4) Separately noted: the indexer's two matrix-multiplies run in a
known-slow bf16 dispatch class (~2.3 ms/token serialized) — an existing
upstream-fix candidate, not a sparse-FA kernel item.

**Expected payoff, honestly.** At bench context lengths: ~nothing from (1)
(gated off) and a small unmeasured gain from (2). At your real serving
lengths: (1) removes ~95% of the KV-read traffic — estimated ~16-17 ms/token
at 140k (an estimate from upstream-measured kernel rates, to be replaced by
real B50 numbers in the validation campaign) — making 140k+ serving viable at
all; that is the product case. It is *not* the short-context speed lever —
that remains the expert-path and MTP work — so it should be sequenced after
the in-flight expert-path integration, not during it.

**Bottom line.** Worth doing now, as a serving/long-context play with a cheap
entry point (the kernel already exists); worth less as a bench-speed play
than the other backlog items. The full design, citations, risk list and the
numbered implementation brief are in this repo: `docs/SPARSE-FA.md` +
`results/sparse-fa-design/`.
---

## 10. Implementation status (2026-12-10, backlog item 4 CLOSED)

The validation campaign + the two engine patches landed. Record of record:
`results/kernel-sparsefa-impl/README.md`; engine patches (format-patch series,
applied + built on the host tree `~/llama.cpp_mainline` branch
`feature/kernel-sparsefa`): `engine-patches-sparsefa/` (W3 = commit
`1ca329986`, W2 = commit `848682f12`, stacked on item-3 `324f4e7c2`).

- **W1 (ctx-ladder validation of the existing env-gated sparse kernel):
  NEUTRAL — measured, not assumed.** A-B-A server decode t/s (same binary,
  `GGML_SYCL_SPARSE_FA=0/1`, window-gated): 2k inert as designed (0 path lines,
  MIN_RATIO gate); 8k +0.9% (verdict-grade, drift 2.3%); 140k +2.2% (within the
  7.6% A-A drift band — directional only); 32k contaminated (drift 25%, both
  runs — unusable). The design's "140k KV read −94.5%" is memory traffic, not
  wall-clock: at 140k dense decode is ~87 ms/token of which the full-KV read is
  ~3-5 ms, so cutting 94.5% of it moves single-stream decode ~0-2%. Decode here
  is NOT KV-bandwidth-bound. The batch-serving win (concurrent KV reads) stays
  UNMEASURED — that is W4/W5 territory. §6's estimates are replaced by these
  measurements; the §6 table row "140k serving" now carries a measured caveat.
- **W2 (SYCL `GGML_OP_TOP_K_MASK` kernel): +15.7% tg128, verdict-grade.**
  Backend-only kernel (discrete output, raw-bit movement); op-test bit-exact
  74/74 vs the CPU reference in BOTH modes; census knob-A/B confirms the fused
  emission engages (production-decode nodes 3424→3204, −220/tok as predicted);
  PPL preserved (1.1030 vs 1.1028 fallback, |Δ|=0.0002). A/B knob
  `GGML_SYCL_TOP_K_MASK=0` forces the fallback chain for future re-verification.
  > **AMENDMENT 2026-12-10 (window-class correction; record §4/§9, evidence
  > `results/kernel-sparsefa-impl/raw/w2e2e-amend/`):** the "+15.7% …
  > verdict-grade" above carries a mislabeled window — its probes (8.68-9.63s)
  > are the DEGRADED band (quiet = 5.3-6.2s per this campaign's own W0 window,
  > 5.38-6.01s + 42.09 t/s control). Quiet-window re-stamp (same binary +
  > exact protocol + W0-class control anchor 43.76 t/s, probes 5.31-5.62s):
  > **+4.66% tg128 VERDICT-GRADE (drift 3.14%) = the honest product number**;
  > the +15.7% was degraded-window-amplified ~3.4× (the S2-router
  > +29-34%→+7.4% class; graph-claim refutation class). The structural claims
  > (census −220 nodes, bit-exact 74/74, PPL neutral) are window-independent
  > and stand.
- **W3 (determinism hardening, pre-flip): DETERMINISTIC.** Index-order
  (stable) 3-pass compaction replaces the atomic fetch_add (the gathered set is
  unchanged; the order is now ascending-index every run) + loud overflow guard
  (clamp + flags + truthful DEBUG report replacing the silent drop). Evidence:
  6/6 identical token-sha across sessions (MTP-off, SPARSE_FA=1); contract
  suite extended (T5 overflow semantics) 91/91 green.
- **W4/W5: deferred, design-notes only** (batch serving; indexer bf16 GEMV
  dispatch-gap coordination) — untouched, as briefed.

Honesty ledger + reproduction commands: record README §7-§8. First-run FAIL
evidence kept (op-test golden-layout bug, bench-flag archaeology, 503 health
gate) — the failures are part of the record.


---

## 11. Status append (2026-12-12 — W4 measured, flipped default-on, extended)

§10's "W4/W5: deferred, design-notes only" is superseded. The batch-serving
prize the design hoped for is now MEASURED and SHIPPED:

- **W4 batch win measured (#82, results/kernel-sparsefa-impl/ + the W4 lanes)**:
  aggregate throughput +13.44%/+18.75% at the 32k batch cells — the multi-stream
  KV-read contention the design predicted (W1 single-stream neutrality stands:
  decode is not KV-bound single-stream; the win is a batch-regime lever).
- **Adoption + flip (#84 T-knob, #89 ADOPT-VERIFIED, #90 master flip)**:
  `GGML_SYCL_SPARSE_FA_T` ctx-conditional ON (#84), 7/7 hard gates verified
  (#89: on-vs-off 100% token match, determinism identity, T-independence),
  then the master `GGML_SYCL_SPARSE_FA` default flipped OFF→ON — **zero-config
  default-on since #90** (results/sparse-fa-w4-master-flip/).
- **Extension lane (#91, results/sparse-fa-w4-ext/) — the project's largest
  win, verdict grade, QUIET acquisition**: the win GROWS with context —
  aggregate **+11.63% @32k / +34.84% @64k / +53.88% @96k (np2)**; the 96k
  number lands far above #82's +13-18% @32k band. W4 cuts the 32k→96k
  ctx-scaling penalty ~3.9× (−32.7% → −8.4%). 8k class neutral (the gather-tax
  crossover #82 predicted, reproduced); np8 capacity plateaus np4 (−0.9% —
  the +8.6% batch-capacity finding stops at 4 streams; the short-census
  INERT-at-ns8 was a slot-trickle artifact — FIRES-AT-NS8 per the named
  follow-up probe).
- **Servable frontier (measured, not extrapolated)**: 32k×2/×4, 64k×2, 96k×2,
  140k×1, 8k×8/×4; total-KV budget >196,608 ≤262,144 tokens. **140k×2 NOT
  servable** on 16 GB (the device cannot hold two 140k caches); 140k remains
  single-stream-servable. Record: results/sparse-fa-w4-ext/FRONTIER-MAP.md.
- **Remaining cells lane (in flight)**: verdict-grade A/B on the servable
  cells #91 mapped but didn't measure — 140k×1 + 8k×8/×4 (branch
  w4/remaining-cells, record results/w4-remaining-cells/).

The design's product case held: sparse FA is the long-context serving lever,
and with W4 default-on the engine ships 96k×2 at +53.88% aggregate — the
batch-regime answer the §6 estimates anticipated (now measured).
