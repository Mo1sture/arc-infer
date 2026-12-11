# sparse-fa-w4-design — W4-class T>1-capable index-direct selection+gather: design of record

**Lane**: W4 design (host-free) — PLAN.md continuation-queue item (7) "batch-serving
sparse FA"; the W4 gate RE-OPEN (revised scope) verdict of results/sparse-fa-serving/
(PR #77, merged 587b972, quadruple-backed).
**Date opened**: 2026-12-11 · **Branch**: `sparse-fa/w4-design` (off master `587b972`)
**Status**: SKELETON — sections land in small commits (work-style mandate); this
index is the resume anchor. Every number below is cited to a stamped record or a
pinned source re-verified THIS session (tree `~/llama.cpp_mainline` @ `b2f3b8b0d`,
read-only ssh) or marked *(est.)* with basis.

## 1. The finding this design answers (cited — results/sparse-fa-serving/, PR #77)

**H1-BULK-INERT (IMPL-LOG D4 + README verdict)**: the upstream sparse-gather FA
is gated to single-token decode; concurrent batch decode runs T = n_slots tokens
per ubatch, so the path fires on only **6.25% (np2) / 3.12% (np4)** of concurrent
decode steps (control np1 fires 310 [FA-SPARSE] lines vs np2/np4 40 = 4 decode
steps × 10 QSA layers, while walls truly overlap — concurrency ratios 1.97/3.91;
log-position proof: the FA cluster sits AFTER a slot's `release` line and BEFORE
the survivor's final timing ⇒ the path fires only in the **solo tail**, T=1 after
a slot finishes). All 4 batch cells verdict-grade **NEUTRAL** (C1 −3.12 / C2
−1.11 / C3 +0.67 / C4 +0.77%, drift <0.6%, one quiet window 5.27-5.83s probes);
C0 single-stream **RESOLVABLE-LOSS −6.2%** (the gather's per-token overhead is
exposed in a quiet window); tokens_sha identical across every arm (W3 determinism
holds in batch). The batch prize is **structurally inert — unreachable-in-regime,
not refuted-as-small**. Orthogonal: 4 concurrent streams agg ~36.5 > single 33.6
(+8.6% aggregate from batching — the serving prize is real; it just doesn't
involve the sparse path today). 140k×≥2 slots = VRAM-INFEASIBLE f16 (≥17.7 GiB
vs 16 GB — a KV-cache capacity fact orthogonal to this design's scratch, §3.6).

**The W4 gate**: RE-OPEN (revised scope), quadruple-backed (census mechanism +
4 verdict-grade cells) — a T>1-capable index-direct selection + gather is the
ONLY route into the batch regime (results/sparse-fa-serving/README §(b)).

**The design questions this record answers** (the dispatch brief's list):
per-slot top-k selection at T>1 (reuse/extend W2 TOP_K_MASK vs a new op shape);
the T>1 gather path (extend fattn-sparse.cpp vs engine-local vs new kernel);
occupancy/scheduling in the decode graph (the F-EP2 inversion mechanism);
fused-router/MTP interaction; W3 determinism under batching (tokens_sha);
VRAM/compute cost model; the W5 batch-regime note (T>1 indexer GEMMs, bf16
dispatch UNMEASURED — does the design depend on it, and what must be measured
first); #34322 interaction. Each is answered in §2-§7 with its evidence class.

## 2. Source RE this session (tree `~/llama.cpp_mainline` @ `b2f3b8b0d`, read-only ssh)

All file:line cites below were read AT THIS PIN this session (2026-12-11) unless
marked with an older-pin citation. The engine tree is the implementation
target's base (the tree the W2/W3 patches live on: 848682f12 W2 + 1ca329986 W3,
within b2f3b8b0d).

### 2.1 The applicability gate is DOUBLE, not single — a refinement of the record's attribution

`fattn-sparse.cpp` `sparse_fa_applicable()` (:191-246) rejects on, in order:

1. **the T gate (:214-217)**: `if (Q->ne[1] != 1) return false;` — "single-token
   decode only; prefill amortises the scan already" (the gate the census record
   cites, fattn-sparse.cpp:214);
2. **the STREAM gate (:218-220)**: `if (K->ne[3] != 1 || V->ne[3] != 1 ||
   mask->ne[2] != 1 || mask->ne[3] != 1) return false;` — the multi-stream /
   multi-token mask dimensions are ALSO rejected;
3. mask type/size (:221-223: f16 mask, `mask->ne[0] >= K->ne[1]`), row
   contiguity + %4 (:229-237), and the size gate (:239-242):
   `n_kv_g = GGML_PAD(n_kv_max + margin, 256)`, applicable iff
   `n_kv_g × MIN_RATIO(2) <= K->ne[1]` (the 5120-cell engagement floor at
   production constants).

**Why this matters (the FA-op shape convention, verified)**: `llama-graph.cpp`
`build_attn_mha` (:3267: `n_stream = kv_rows ? kv_rows->ne[1] : k->ne[3]`; :3272
q 4-D view splitting dim-2 (tokens) across streams; :3274-3276 permutes) +
`llama-kv-cache.cpp:85` (`n_stream(unified ? 1 : n_seq_max)`, :135 assert) +
`get_k` (:1425-1455: 4-D view `[head_dim, n_head_kv, n_kv, ns]`) establish the
FA-op contract shapes: **Q = [d, T/n_stream, n_head_q, n_stream], K/V =
[d, n_kv, n_head_kv, n_stream], mask = [n_kv, T/n_stream, 1, n_stream]** — the
W1-era diag probe confirmed exactly this at T=1 (`Q=[256,1,16,1] K=[256,8192,2,1]
M=[8192,1,1,1]`, kernel-sparsefa-impl §3.1). The census served with
`kv_unified='false'` (default; sparse-fa-serving IMPL-LOG D3 calibration) ⇒
`n_stream = n_seq_max` ⇒ in concurrent decode (T = n_slots, one token per slot):
**Q->ne[1] = T/n_stream = 1 PASSES the T gate, but K->ne[3] = mask->ne[3] =
n_stream > 1 REJECTS at the stream gate (:218-220)**. The census's empirical
finding (fires only in solo tails) is correct and is re-explained mechanically:
the solo tail runs with a single active stream (get_k's `ns` = the ubatch's
active-stream span) ⇒ both gates pass. **Design consequence: a W4 fix that only
lifts the T gate would still be inert in the concurrent regime — the stream
dimension is the co-blocker, and the record's :214-only attribution is
incomplete.** (The T gate still matters for the T>1-per-stream case — prefill,
and any future multi-token-per-stream decode; the design addresses both, §3.)

### 2.2 The selection side is ALREADY T>1/n_stream-capable — W2 is reusable as-is

- `qwen4exp.cpp` `build_qsa_sel` fused branch (~:895-904 at this pin; the design
  record cites :894-902 at c0589dc8c — one-line drift, same code): ONE
  `ggml_top_k_mask(keep, top_k, score, pool_idxs, tail_idxs)` ⇒ `sel` =
  **[n_kv, n_tokens]** — per-token columns. `top_k` = [n_top_pool, n_tokens]
  (per-token pool picks), `score` = [n_pool, n_tokens], `tail_idxs` =
  [kpool−1, n_tokens] — the whole selection chain is per-token by construction.
- `build_attn_qsa` (~:1003-1006): `sel` reshaped to [n_kv, T/n_stream, 1,
  n_stream] — "the selection replaces the kq_mask: split it into the streams of
  the K view" (assert `sel->ne[0] == k->ne[2]` binds the mask's cell dimension
  to the PER-STREAM n_kv: each token column selects cells within its own
  stream's KV space — the mask is per-token AND per-stream-space today).
- The W2 SYCL kernel (`top-k-mask.cpp`, committed 848682f12) is a line-by-line
  device transcription of the CPU reference with a per-row (i1,i2,i3) loop —
  it already handles T>1, and the op gate **verified T=4** (74/74 bit-exact,
  kernel-sparsefa-impl §4: "n_kv {512, 8192, 143360} × {F16, F32} × T=1 + T=4
  broadcast-mask"). Production firing verified at T=1 (census: TOP_K_MASK=10/
  dump ON SYCL0, "fused top-k mask enabled", −220 nodes/token, +4.66%
  verdict-grade).
- **Verdict on the design question "reuse/extend W2 vs a new op shape"**: the
  selection side is REUSED AS-IS — no new selection kernel, no new op contract.
  The original W4 sketch's "index-direct" framing (SPARSE-FA.md:292-301: skip
  the [n_kv] mask materialization) was scoped to remove a residual that W2
  already made cheap (~2.7 MiB/token @ 140k mask write/scan — small; the
  op-count win was the +4.66% lever and it landed). Index-direct selection is
  therefore an OPTIONAL optimization (§3.4 Strategy C), NOT a prerequisite.
  UNVERIFIED-at-T>1 note (a WI-0 gate item, §5): the T>1 TOP_K_MASK firing is
  inferred from the op's T-capability + per-layer emission, not directly
  census-stamped at T>1 in any record (the W0 census stamped T=1 decode +
  pp-class graphs; the D4 census counted [FA-SPARSE] lines at T>1, not
  TOP_K_MASK lines).

### 2.3 The gather side is single-row/single-stream by construction — this is the new work

At the pin, `ggml_sycl_flash_attn_ext_sparse` (:248-357) does, for ONE shared
selection: W3 3-pass index-order compaction (`sparse_fa_compact_mask`, :60-130)
that scans `mask[i]` for i ∈ [0, n_kv) — **a single flat row** (:88-90, :121-128;
for a [n_kv, T] mask this reads stream-0's column only) — producing ONE
`indices[]`/`count`; then `sparse_fa_gather_rows` (:134-167) gathers K/V into
one scratch via that shared list, `sparse_fa_gather_mask` (:169-189) gathers the
mask row-wise at the SAME shared indices; then shallow-copy re-dispatch of the
UNCHANGED dense kernel on n_kv_g rows (:320-354, `op_params[4] = 0` re-entry
guard). At T>1/n_stream>1 every one of those assumptions breaks: each stream's
token has a DIFFERENT selection over a DIFFERENT KV region, so the gather needs
per-stream index lists and per-stream gathered K/V — and the re-dispatched
kernel must express "query stream s attends only to gathered rows of stream s".
**The gather + re-dispatch strategy is the design's core new work (§3); the
selection side needs none (§2.2).**

### 2.4 The re-dispatch target and its kernel-selection facts

- **The kernel selector keys on `Q->ne[1]` = PER-STREAM token count, not global
  T** (fattn.cpp `ggml_sycl_get_best_fattn_kernel`, read at this pin): the
  `Q->ne[1] == 1` branch (:277-289) selects the VEC vector kernel on BMG
  G21/G31 with D=256 (the B70-measured "832 vs 1150 us at kv=65536" note), and
  fattn-vec.hpp:625-637 has the matching single-query `Q->ne[1] == 1` launch
  branch (cols_per_block=1). **In the census's batch geometry (kv_unified=false,
  T = n_slots, 1 token/stream), Q->ne[1] = T/n_stream = 1 ⇒ the production
  dense concurrent-decode path runs the VEC kernel** — the batch parallelism
  lives in ne[3] (streams), which the kernel handles internally (the C1-C4
  cells ran dense VEC with 2-4 streams). TILE is the per-stream Q->ne[1] > 1
  class (prefill; kv_unified=true multi-token decode — fattn.cpp:292+; the
  gqa_opt path fattn-tile.hpp:1177/1180 applies there). **Design consequence
  (favorable): the W4 batch-regime re-dispatch target is the SAME VEC
  single-query kernel the current T=1 sparse path re-dispatches to** — the
  gather feeds it per-stream gathered rows; no new FA kernel is required for
  the primary strategy (§3.3/§3.4). The kernel-selection behavior on the
  GATHERED shape (n_kv_g rows × ns streams) is a WI-1 microbench item (§5),
  not an assumption.
- The T=1 path re-dispatches via shallow-copy retarget + `ggml_sycl_flash_attn_ext`
  re-entry (:320-354, `op_params[4] = 0` guard) — the mechanism the W4 extension
  generalizes (§3.3), not replaces.
- The n_kv watchdog (`GGML_SYCL_MKL_FA_DEBUG`, fattn.cpp:90-120, [FA-DISP]
  lines) is a ready-made census instrument for the WI-0/WI-2 firing verification
  (it logs n_kv per FA call — gathered calls would show n_kv_g).
- `GGML_SCHED_DEBUG=2` graph dumps (the W0/W2 census method) remain the
  structural census instrument; the concurrent-DECODE graph class (T = n_slots
  decode) has NOT been node-count-stamped in any record (the W0 census stamped
  T=1 decode = 3184-node router-FUSED class and pp-class = 3424-node
  router-UNFUSED class, kernel-sparsefa-impl §2 — "the fused-router contract
  pins T==1"). WI-0(c) (§5) censuses the concurrent-decode graph directly: the
  design's §2.1 shape claims are source-derived and must be verified against
  the production graph before implementation.

### 2.5 The W5/#34322 scope question — does W4 depend on the T>1 indexer GEMM class?

W5-ASSESSMENT §4 (this repo, cited): T>1 turns the indexer projections into
small GEMMs ([2048,128]×[128,T], [2048,512]×[512,T]) whose bf16 dispatch is
UNMEASURED; the constrained bf16 DNNL GEMM path (ggml-sycl.cpp:3320) requires
`row_diff == src0->ne[1]` — for a T-token GEMM that holds only at T = src0->ne[1]
(128/512), so the T>1 indexer GEMMs plausibly do NOT take the DNNL path and may
sit in the generic class (the R11/2.30 ms/tok family persists or worsens at T>1
— UNMEASURED either way). **#34322** (the F16-only GEMV gate, OPEN/0-comments)
is the T=1 class; the T>1 GEMM class is a DIFFERENT dispatch the issue does not
cover. **Design verdict: W4 does NOT depend on it either way** — the indexer
projections run every decode step regardless of the gather path (the dense path
consumes the same selection; the C1-C4 baseline arms already pay that cost), so
W4 neither adds nor removes the indexer class. BUT it BOUNDS the relative prize:
if the T>1 indexer GEMM class eats a large share of the T>1 step budget, the
KV-traffic saving's share shrinks accordingly. Therefore WI-0(b) (§5) measures
the T>1 op-budget split (indexer-GEMM class vs FA-KV class vs MoE class) in the
batch regime BEFORE any kernel work — the "what must the implementation phase
measure first" answer to the design question, and the W5-ASSESSMENT's open
scope question closed as a side effect (recorded, no upstream action from this
lane — filing stays parent/user territory).

## The F-EP2 lesson this design is built around (cited)

results/fe-p2-design/ (RESULTS.md §7-§9 + IMPL-LOG D14): the F-EP2 kernel measured
**+42-49% in the isolated lab** and then **inverted to −6.3% VERDICT-GRADE inside
the production decode graph** (different occupancy/scheduling; direction-consistent
across all 3 pairs). Consequences baked into this design:
1. **Honest conversion band** (§4): the lab per-role ceiling is NOT a product t/s
   gain — end-to-end expectation + stacking ledger vs the exit anchor (≥2×
   incumbent ≈ 85 t/s class; current composite all-on = +8.7% verdict-grade) +
   what this lever cannot achieve alone.
2. **Graph-context validation is a MANDATORY implementation phase** (§5 WI-3): a
   census/microbench proving the new op actually fires + helps in the REAL decode
   graph, not just isolated. Lab→E2E translation is unproven for this op class;
   F-EP2 is the recorded inversion precedent.
3. **Verification gates pre-registered BEFORE implementation** (§5): WI-0-style
   census go/no-go gates designed before any kernel work.

## 3. The design of record — W4-class T>1-capable selection + gather

### 3.1 Op strategy — where selection and gather live (answers design Q1+Q2)

**Selection: REUSE the W2 `TOP_K_MASK` kernel AS-IS — no new selection op, no
new op contract.** §2.2 established the selection side is already per-token and
per-stream-space-capable: `build_qsa_sel` emits ONE `ggml_top_k_mask` ⇒ `sel` =
[n_kv, n_tokens] (per-token columns), reshaped to [n_kv, T/n_stream, 1, n_stream]
for the FA op; the W2 SYCL kernel is a bit-exact (74/74) device transcription
with a per-row loop that **already verified T=4**. The mask IS the per-token
selection the gather consumes. The original W4 sketch's "index-direct" framing
(SPARSE-FA.md:292-301 — skip the [n_kv] mask materialization) is therefore an
OPTIONAL optimization (§3.4 Strategy C), NOT a prerequisite: W2 already made the
mask path cheap (−220 nodes/token, +4.66% verdict-grade landed), and the
residual mask write/scan (~2.7 MiB/token @ 140k single-stream) is small vs the
KV-read prize. **Answer to "reuse/extend W2 vs a new op shape": reuse W2 as-is;
the gather needs a new SHAPE but not a new op (§3.3).**

**Gather: EXTEND `fattn-sparse.cpp` (the backend-local FA hook) — not a new
kernel, not an engine-local op.** The hook already intercepts the FA op at
dispatch time (`fattn.cpp:324-326`: `if (ggml_sycl_flash_attn_ext_sparse(ctx,
dst)) return;`) — the W4 extension generalizes the single-row/single-stream
compaction+gather (§2.3) to **per-stream index lists + per-stream gathered
K/V/mask**, then re-dispatches the **UNCHANGED** FA kernel on the gathered
shape. The FA op's existing contract (Q/K/V/mask + the `n_kv_max` hint in
`op_params[4]`) already carries everything the gather needs — the mask IS the
selection, the hint bounds the per-row finite count — so **no graph change, no
op-contract change, no new GGML_OP**. The gate is relaxed for the decode shape
(§3.2), the compaction/gather generalize per-stream (§3.3), and the re-dispatch
reuses the proven shallow-copy mechanism (:320-354, `op_params[4]=0` re-entry
guard). **Answer to "extend fattn-sparse.cpp vs engine-local vs new kernel":
extend fattn-sparse.cpp (backend-local); the re-dispatch target is the SAME
unchanged VEC single-query kernel the T=1 path uses (§2.4) — kernel reuse.**

### 3.2 The T>1 firing mechanism — how the path fires in the batch regime

The blocker is the **DOUBLE gate** (§2.1): the T gate (:214-217, `Q->ne[1] != 1`)
AND the stream gate (:218-220, `K->ne[3] != 1 || mask->ne[3] != 1`). In the
census's batch geometry (kv_unified=false, T = n_slots, 1 token/stream),
`Q->ne[1] = T/n_stream = 1` PASSES the T gate, but `K->ne[3] = mask->ne[3] =
n_stream > 1` REJECTS at the stream gate. The W4 extension:

1. **Relax the stream gate for the decode shape**: accept `ns > 1` when the
   per-stream token count is 1 (`Q->ne[1] == 1`, `mask->ne[2] == 1`) and the
   mask is [n_kv, 1, 1, ns] (per-stream selection columns) — the concurrent
   decode shape. The T gate STAYS at per-stream `Q->ne[1] == 1`: the per-stream
   multi-token case (prefill; kv_unified=true multi-token decode; MTP verify
   B>1) stays DENSE — prefill amortises the scan already (the upstream comment's
   rationale), and those shapes are out of W4's batch-prize scope. **The record's
   "T>1-capable" language means MULTI-STREAM-capable for the batch decode regime
   (global T = n_slots > 1 via ns > 1), not per-stream multi-token** — stated
   precisely here so the implementation child does not over-scope.
2. **Per-stream selection consumption**: each stream s's token attends to stream
   s's KV region with its OWN selection (the mask column [n_kv, 0, 0, s]). The
   gather produces ns independent index lists (§3.3), one per stream.
3. **Per-stream MIN_RATIO gate**: the engagement floor (`n_kv_g × 2 <= n_kv`,
   :239-242) is checked PER STREAM (each stream's K view carries its own n_kv;
   per-stream variable context lengths are handled by the per-token mask columns
   — cells beyond a stream's used range are −inf in that stream's column). The
   8k/32k cells fire (n_kv ≥ 5120); the 2k cells stay inert by design (R9
   ctx-aware discipline: stamp ctx per arm).
4. **Firing contract post-extension**: the path fires on EVERY concurrent decode
   step where per-stream n_kv ≥ 5120 — the H1-BULK-INERT firing fraction (3-6%)
   goes to ~100% of concurrent steps. The T=1 solo-tail path is UNCHANGED
   (backward compat: ns=1 takes the existing code path, bit-identical — a WI-3
   regression gate). The firing census (WI-2): [FA-SPARSE] lines per concurrent
   step ≈ 10 QSA layers × every step + [FA-DISP] n_kv_g lines + finite ∈
   [~2048, 2051] per stream, no overflow.

### 3.3 The gather implementation — Strategy A (the primary, recommended)

Backend-local per-stream gather extension of `fattn-sparse.cpp`, four steps
generalizing the existing single-stream mechanism (§2.3):

1. **Per-stream compaction** — generalize the W3 3-pass index-order compaction
   (`sparse_fa_compact_mask`, :60-130) to ns columns: for each stream s, scan
   `mask[c, 0, 0, s]` for c ∈ [0, n_kv) (stride `mask->nb[3]`) → an ascending-
   index list `indices[s]` (≤ n_kv_g) + `count[s]` + per-stream overflow flag
   (the W3 clamp/guard semantics PER STREAM). Determinism: each stream's list is
   index-order ascending, no atomics — the W3 contract generalized (per-stream
   independence; no cross-stream ordering coupling). For ns=1 this reduces to
   the existing single-row scan (bit-identical — the WI-3 regression gate).
2. **Per-stream K/V gather** — gather K's stream-s rows at `indices[s]` into
   segment s of a stacked scratch `[n_head_kv, ns × n_kv_g, row]` (stream s's
   segment at offset s × n_kv_g), same for V. Padding slots (beyond `count[s]`)
   zeroed (the existing `sparse_fa_gather_rows` semantics, :134-167, per stream).
3. **Per-stream mask gather** — gather the mask values at `indices[s]` into
   `mask_g` segment s (finite for gathered slots, −inf padding — the existing
   `sparse_fa_gather_mask` semantics, :169-189, per stream column).
4. **Re-dispatch** — shallow-copy retarget `K_g`/`V_g`/`M_g` at the stacked
   scratch with per-stream strides (`nb[3] = n_head_kv × n_kv_g × row`), set
   `dst_g.src[1..3]`, `op_params[4] = 0` (re-entry guard), re-enter
   `ggml_sycl_flash_attn_ext` → the **UNCHANGED VEC single-query kernel** on the
   gathered shape `Q=[d,1,n_head,ns]`, `K_g=[d,n_kv_g,n_head_kv,ns]`,
   `mask_g=[n_kv_g,1,1,ns]`. The re-dispatch shape is structurally identical to
   the dense concurrent shape (same Q/K/V/mask layout, `n_kv` → `n_kv_g`) — the
   kernel's native stream loop (`ne[3]`) handles per-stream attention on the
   gathered rows with NO modification (§2.4: the selector keys on per-stream
   `Q->ne[1]==1` → VEC; the gathered shape keeps `Q->ne[1]==1`).

**No graph change, no op-contract change, no new kernel.** The QSA emission
(`qwen4exp.cpp`) and the FA op are untouched; the entire extension is inside
`fattn-sparse.cpp` + the applicability gate. The kernel-selection behavior on
the gathered shape is a WI-1 microbench item (not an assumption).

### 3.4 The strategy space — A (primary) / B (measured fallback) / C (deferred)

- **Strategy A (RECOMMENDED, primary)**: §3.3 — backend-local per-stream gather
  extension, kernel-native stream handling, no compute waste. The gather feeds
  the unchanged VEC kernel per-stream gathered rows. Cost: scratch ~20-40 MiB
  transient (§3.6); per-stream compaction+gather launches (the overhead class —
  bounded by the W2/router precedent: −220 nodes ≈ +4.66%, so the per-stream
  launch addition is a measured WI-1/WI-2 item, not a feared one). Risk: the
  F-EP2 inversion class (in-graph occupancy/scheduling) — mitigated by the
  MANDATORY graph-context validation (WI-2, §5), NOT avoided a priori (§3.5 Q3).
- **Strategy B (fallback, ONLY if WI-1 measures it needed)**: stacked
  single-re-dispatch with a block-diagonal mask — gather all streams' rows into
  one `[ns × n_kv_g]` buffer, reshape to a single-stream FA with T=ns queries,
  block-diagonal mask (each query attends only to its own segment). One
  re-dispatch, no per-stream loop — BUT the kernel reads ns × n_kv_g rows per
  query (compute waste: each query scores all segments, masked to −inf). Trade:
  launch reduction vs compute waste. **Pre-registered: implement A; B fires only
  if WI-1 shows the per-stream re-dispatch launch overhead dominates at the
  target geometries, and then only with measurement** (the F-EP2 lesson: never
  bet on the un-measured shape).
- **Strategy C (deferred/optional — the original W4 sketch)**: index-direct
  fused selection — a new op producing compact index lists directly from
  (score, top_k, pool_idxs, tail_idxs), skipping the [n_kv] mask materialization
  + the compaction scan. Needs a new op contract (the FA op doesn't carry the
  selection indices; the emission changes in qwen4exp + a new fused node family +
  probe handling — the ROUTER_FUSED/W2 precedent exists but each is real work).
  The residual it removes is small (~2.7 MiB/token @ 140k mask write/scan).
  **Verdict: NOT a prerequisite — scoped as a follow-up optimization with its own
  go/no-go, fired only if WI-0/WI-2 measurement shows the mask write/scan is a
  material share of the T>1 step budget.**

### 3.5 Interactions (answers design Q3-Q8)

- **Q3 occupancy/scheduling (the F-EP2 inversion mechanism)**: it CANNOT be
  avoided a priori — it is **MEASURED** (WI-2 graph-context validation,
  mandatory, §5). The design REDUCES exposure by: (i) reusing the proven W3 path
  + the unchanged VEC kernel (the F-EP2 inversion was a NEW kernel's occupancy
  interacting with the graph; the existing path's in-graph behavior is already
  measured — C0 −6.2% at 8k single-stream, the W1 ladder); (ii) the
  graph-context validation as a mandatory phase (firing census + in-graph optime
  + E2E batch A/B); (iii) the band stated as a RANGE with close-conditions
  pre-registered (§4/§7). The honest possibility, stated up front: **the batch
  prize may not survive the graph either** (the F-EP2 precedent: +42-49% lab →
  −6.3% in-graph) — a definitive negative IS a valid deliverable.
- **Q4 fused-router/MTP**: the concurrent-decode graph class is
  router-UNFUSED (the fused-router contract pins T==1; WI-0(c) censuses the
  concurrent-decode graph class directly — the node-count stamp for that class
  does not exist in any record). W4 Strategy A is backend-local → it does NOT
  change the graph → the router class is unchanged by W4; the census re-stamp
  verifies. MTP: blk.40 draft steps run at small draft-cache n_kv → the
  per-stream MIN_RATIO gate keeps sparse OFF there (unchanged — draft steps stay
  dense). MTP-on verify batches (B>1, per-stream Q->ne[1] > 1): the T gate keeps
  them dense (out of W4 scope). Product answer is MTP-off (the composite
  finding) — the MTP-on interaction is RECORDED, not gated.
- **Q5 W3 determinism under batching**: per-stream index-order compaction (W3
  generalized to ns columns, §3.3 step 1) → per-stream ascending-index order
  deterministic → per-stream FA accumulation order deterministic → **tokens_sha
  same-config repetition identity holds** (the gate: identical tokens_sha across
  repeated sessions, n≥2-3 per build state — the determinism-lottery discipline,
  results/2026-12-09-quiet-campaign §6.7). **On-vs-off token identity is NOT
  guaranteed** — the gathered-subset vs full-row FA changes fp accumulation
  order → ulp drift → near-tie argmax flips (the W1 §3.3/§3.5 near-tie class).
  The batch campaign's tokens_sha-identical-across-arms held because the path
  was inert in bulk (only solo tails fired). With W4 firing on every concurrent
  step, on-vs-off divergence at near-tie positions becomes EXPECTED — the
  determinism contract is same-config repetition identity (on-vs-on), and the
  on-vs-off comparison is a **match-rate/semantic-preservation gate** with the
  W1 §3.5 caveat PRE-REGISTERED (§5 WI-3): token-level parity is a noisy gate;
  the reliable gates are structural firing + PPL + same-config determinism.
- **Q6 VRAM/compute cost model**: the gather scratch = `ns × n_kv_g ×
  (k_row + v_row) × n_head_kv` + index/count arrays ≈ **20-40 MiB transient**
  (pool-allocated per FA call, freed after, reused across the 10 QSA layers) —
  does NOT scale with n_kv (only ns × n_sel). At ns=4, n_kv_g=2560, n_head_kv=2,
  row=1 KiB (D=256 f16): 4 × 2560 × 2 × 1 KiB = 20 MiB (K+V). **The
  140k×≥2-slots VRAM-infeasibility (≥17.7 GiB KV cache vs 16 GB) is a KV-cache
  capacity fact, ORTHOGONAL to W4's scratch — W4 neither worsens nor fixes it**
  (the scratch is trivial vs 16 GB at any feasible geometry; the KV cache is the
  binding constraint, and quantized KV is the separate lever, R8 untested).
- **Q7 the W5 batch-regime note (T>1 indexer GEMMs, bf16 UNMEASURED)**: W4 does
  NOT depend on it either way (§2.5 — the indexer projections run every decode
  step regardless of the gather path; the C1-C4 baseline arms already pay that
  cost; W4 neither adds nor removes the indexer class). BUT it BOUNDS the
  relative prize → **WI-0(b) measures the T>1 op-budget split (indexer-GEMM
  class vs FA-KV class vs MoE class) in the batch regime BEFORE any kernel
  work** — the "what must the implementation phase measure first" answer, and
  the W5-ASSESSMENT's open scope question closed as a side effect (recorded, no
  upstream action from this lane).
- **Q8 #34322 interaction**: #34322 (the F16-only GEMV gate, OPEN/0-comments)
  is the T=1 GEMV class; the T>1 GEMM class is a DIFFERENT dispatch the issue
  does not cover (the DNNL GEMM path at ggml-sycl.cpp:3320 requires
  `row_diff == src0->ne[1]`, which doesn't hold for T-token GEMMs). **W4 is
  independent of #34322's resolution**; the batch-regime optime measurement
  (WI-0(b)) records the actual T>1 class. No upstream action from this lane
  (filing = parent/user territory).

### 3.6 The cost model (VRAM/compute, the design's footprint)

Let `cell_bytes` = per-cell per-stream KV bytes = `2 (K+V) × n_head_kv × d ×
type_size` = 2×2×256×2 = **2 KiB** at production constants (D=256, f16, n_head_kv
=2); the record's "20 KiB/token" KV-read figure = 10 QSA layers × 2 KiB (cited).
Let `n_sel` = 2051 (the selected cells), `n_kv_g` = 2560 (the gathered slots incl.
margin+pad). All bytes *(est.)* — UNMEASURED on B50; WI-0(b)/WI-1 replace them
with stamped numbers.

| term | formula | at ns=4, 32k | scales with |
|---|---|---|---|
| gather scratch (resident) | ns × n_kv_g × cell_bytes | 4×2560×2 KiB = **20 MiB** | ns × n_sel (NOT n_kv) |
| index/count arrays | ns × (n_kv_g×4 B + 3×4 B) | ~40 KB | ns × n_sel |
| compaction scan | ns × n_kv × 2 B (mask reads) | 4×32768×2 = 256 KB/layer | ns × n_kv |
| gather traffic (read+write) | 2 × ns × n_sel × cell_bytes | 2×4×2051×2 KiB = 32 MiB/layer | ns × n_sel |
| kernel-read of gathered | ns × n_kv_g × cell_bytes | 4×2560×2 KiB = 20 MiB/layer | ns × n_sel |
| **sparse-path traffic/step** | ns × (2×n_sel + n_kv_g) × 20 KiB | 4×6662×20 KiB = **520 MiB** | ns × n_sel |
| dense-read/step | ns × C × 20 KiB | 4×32768×20 KiB = 2.5 GiB | ns × C |
| **KV-read saving/step** | ns × (C − 2×n_sel − n_kv_g) × 20 KiB | 2.5 GiB − 520 MiB = **2.0 GiB (80%)** | ns × (C − n_sel) |

The gather scratch is transient + pool-reused across the 10 QSA layers → peak
~20-40 MiB vs 16 GB: **trivial**. **The footprint respects the 140k×≥2
VRAM-infeasibility (the KV cache is the constraint, orthogonal) — W4's scratch is
O(ns × n_sel), not O(n_kv).** At 8k×4 the saving collapses: dense 640 MiB −
sparse 520 MiB = **120 MiB (19%)** — the 3×-n_sel-class gather traffic eats the
8192/2560 = 3.2× ratio (the §4.1 band's 8k-marginal case, and the C0 −6.2%
warning that overhead is exposed when the traffic saving is marginal).

## 4. Conversion band + stacking ledger (the F-EP2 lesson, mandatory)

### 4.1 The honest conversion band

The F-EP2 precedent (results/fe-p2-design/ IMPL-LOG D14): the kernel measured
**+42-49% in the isolated lab** and **inverted to −6.3% VERDICT-GRADE in the
production decode graph** (different occupancy/scheduling; direction-consistent
across all 3 pairs). The lab per-role ceiling is NOT a product t/s gain. Applied
to W4:

- **Mechanism prize (traffic arithmetic, UNMEASURED-in-graph)**: per decode step
  at ns slots × ctx C, dense FA reads `ns × C × 20 KiB`; the gathered path reads
  ~`ns × 3 × n_sel × 20 KiB` (gather-read + gather-write + kernel-read; the
  margin/pad tax n_kv_g/n_sel ≈ 1.25 included). Net saving ≈ `ns × (C − 3×n_sel)
  × 20 KiB`/step *(est., §3.6)*: at 32k×4 ≈ 2.0 GiB/step (80% cut); at 8k×4 ≈
  120 MiB/step (19% cut — the 3× gather tax eats the 8192/2560 = 3.2× ratio).
  **The 8k-class is marginal-to-break-even on traffic before overhead** — the
  C0 single-stream 8k −6.2% RESOLVABLE-LOSS is the warning (the gather overhead
  is exposed when the traffic saving is marginal).
- **Wall-clock ceiling = the KV-read share of the step × the traffic-cut
  fraction.** The single-stream anchor (W1, measured): at 140k the KV read is
  ~3-5 ms of ~87 ms/token (3.4-5.7%) — decode is NOT KV-bandwidth-bound
  single-stream, hence NEUTRAL. In batch the KV term scales ×ns while the MoE
  weight term amortizes (the +8.6% batching win) → the KV share GROWS with
  ns×C. **Whether the batch-decode step becomes KV-bound at 32k×4 is
  UNMEASURED — that is exactly WI-0(b)'s question** (§5), with a pre-registered
  go/no-go bar.
- **The band**: **E2E aggregate gain at the feasible cells (2-4 slots × 8k-32k):
  0% (8k-class — marginal traffic + overhead) to low-single-digit % (32k-class,
  IF the KV share is material AND the in-graph conversion holds), with the F-EP2
  inversion risk stated** (lab→in-graph translation unproven for this op class;
  the recorded precedent inverted). The structural win — the firing fraction
  3-6% → ~100% of concurrent steps — lands REGARDLESS of the t/s outcome (the
  census-verifiable deliverable; WI-2).
- **No E2E verdict is claimed from lab numbers.** The WI-1 microbench (gathered-
  shape re-dispatch rate, compaction/gather launch cost) is scoped as a CEILING,
  not a product prediction (the F-EP2 lesson stated in the brief).

### 4.2 The stacking ledger vs the exit anchor

- **Exit anchor**: ≥2× incumbent ≈ 85 t/s class (short-ctx tg128 convention).
  Current composite all-on = **+8.7% verdict-grade** (44.43 t/s, BELOW-50 band).
- **W4 is a LONG-CTX/SERVING lever — it does NOT move the short-ctx anchor at
  all** (the path is gated OFF below 5120 cells; the anchor metric is the
  empty-prompt tg128). W4's stacking contribution to the exit anchor is ~ZERO by
  construction (orthogonal — a serving-capacity/long-ctx lever, not a short-ctx
  t/s lever). **Stated plainly so the ledger is not misread**: W4 cannot cross
  the exit anchor, alone or in any plausible stack (the anchor is short-ctx
  single-stream).
- **What W4 CAN stack with**: the batch-capacity finding (+8.6% aggregate from
  1→4 streams — cited) — W4 would add on top of THAT in the serving regime (the
  aggregate t/s at 2-4 concurrent slots × 8k-32k). That is the serving-product
  dimension, orthogonal to the short-ctx anchor.
- **What the lever cannot achieve alone**: (1) cross the 85 t/s exit anchor
  (wrong regime); (2) fix the single-stream C0 −6.2% loss (that is the gather
  overhead at short ctx — a separate kernel-quality item); (3) make 140k×batch
  VRAM-feasible (the KV cache is the constraint — ≥17.7 GiB f16; quantized KV is
  the separate lever, R8 untested); (4) guarantee in-graph conversion (the F-EP2
  precedent — WI-2/WI-3 decides). The band analysis is brief-recommendation
  material, not a disappointment (the design-lane convention).

## 5. Verification plan — pre-registered go/no-go gates (WI-0-style, BEFORE implementation)

The F-EP2 lesson made operational: the gates are pre-registered HERE, before any
kernel work, and the graph-context validation is a MANDATORY phase (WI-2). Each
gate has a pre-registered go/no-go rule; a gate that fails CLOSES the workstream
with the measurement (a valid honest outcome — the F-EP2 R3 "recorded negative +
close" precedent).

- **WI-0 — census gate (window-independent; the FIRST kill-switch).** Run BEFORE
  any kernel work. (a) **T>1 TOP_K_MASK firing verification**: the selection side
  is live at T>1 — census TOP_K_MASK firing at np2/np4 (the §2.2 UNVERIFIED-at-
  T>1 note closed). (b) **T>1 op-budget split** (optime-class or SCHED_DEBUG
  census): indexer-GEMM class vs FA-KV class vs MoE class at T=ns, 8k+32k —
  bounds the relative prize; answers the W5-ASSESSMENT open scope question as a
  side effect (§2.5/Q7). (c) **concurrent-decode graph class census**: node count
  + the FA op's Q/K/V/mask shapes at T>1 — verifies the §2.1 shape claims against
  the production graph (source-derived today). **GO/NO-GO**: proceed only if
  (i) the selection fires at T>1, (ii) the FA-KV share ≥ the pre-registered bar
  (proposal: the KV-read time share must be ≥ 2× the gather-overhead class
  estimate — basis: the C0 −6.2% overhead anchor; below that the ceiling prize is
  bounded below the noise floor → **close as bounded-small, no kernel work**),
  (iii) the graph shapes match §2.1 (else re-derive the gather design against
  the actual shapes).
- **WI-1 — lab microbench (scoped as CEILING only, the F-EP2 lesson).** The
  gathered-shape re-dispatch microbench: the VEC kernel on n_kv_g=2560 rows ×
  ns∈{2,4} streams vs the dense VEC on n_kv rows × ns (the per-cell rate); the
  compaction+gather launch cost; the Strategy-A vs B re-dispatch shape comparison
  (§3.4). Lab numbers are CEILINGS, not product predictions — stated in the
  brief so no future reader mistakes a lab rate for a product number.
- **WI-2 — graph-context validation (MANDATORY; the F-EP2 phase).** (a) **Firing
  census at T>1**: [FA-SPARSE] lines per concurrent step ≈ 10 layers × every step
  (the H1-BULK-INERT inverse) + [FA-DISP] n_kv_g lines + finite ∈ [~2048,2051]
  per stream, no overflow. (b) **In-graph optime-class per-op timing**: the FA
  op's device time dense-vs-gathered in the REAL batch decode graph — the
  inversion check (the gathered path must win IN-GRAPH, not just in the lab).
  (c) **E2E batch A/B verdict-grade re-run**: the C1-C4 cells re-run with the W4
  knob ON vs OFF — the existing `sparse_fa_batch_serving.sh` instrument, same-
  window A-B-A, the D7 aggregate-abort discipline (NOT per-slot), the all-arms-
  QUIET rule, the sibling ps-check mesh (§6). **GO/NO-GO**: the path must FIRE
  (structural) before any perf verdict; the perf verdict is verdict-grade only
  under the quiet-window discipline; **a verdict-grade negative CLOSES the
  workstream with the measured mechanism** (the F-EP2 D14 precedent: a definitive
  negative IS the deliverable).
- **WI-3 — determinism + contract.** (a) The W3 contract extended —
  `sparse_fa_mask_semantics.py` T-class fixtures for per-stream compaction (T>1:
  per-stream index lists, ascending order per stream, per-stream overflow clamp,
  cross-stream independence); (b) **tokens_sha same-config repetition identity**
  (on-vs-on, n≥2-3 sessions per build state — the determinism-lottery
  discipline); (c) the **ns=1 backward-compat regression** (the T=1 solo-tail
  path bit-identical post-extension — the W3 contract regression gate); (d) the
  on-vs-off comparison = match-rate/semantic-preservation gate with the near-tie
  caveat PRE-REGISTERED (§3.5 Q5; the W1 §3.5 discipline — token-level parity is
  a noisy gate).
- **WI-4 — the adoption hold.** Default OFF (a new knob, e.g.
  `GGML_SYCL_SPARSE_FA_T`, or an extension of `GGML_SYCL_SPARSE_FA` semantics —
  implementation detail); the default flips ONLY on a verdict-grade WI-2(c)
  positive in a sustained quiet window (the F-EP2 §7 precedent); a negative/defer
  keeps the hold with the record. The merge-before-adoption pattern (the skill's
  perf-kernel governance) applies: land the kernel behind the opt-in knob, default
  OFF, let a later verdict-grade measurement decide.

## 6. Implementation brief — the host-validation handoff protocol

The implementation child (a future GPU lane) runs on host gpu-host. This
section is the handoff protocol; the design lane is HOST-FREE (no builds/GPU/
campaigns were run for this record — every host number the child produces is NEW
evidence).

- **Tree pin**: `~/llama.cpp_mainline` @ `b2f3b8b0d`+ (re-verify LIVE, never
  trust the doc — the tree drifts with apt/commits). The W2/W3 patches live on
  this tree (848682f12 W2 + 1ca329986 W3, within b2f3b8b0d). Build discipline:
  source `/opt/intel/oneapi/setvars.sh` under `set +u/-u` (the unbound-var trap),
  `TMPDIR=~/build-tmp` (/tmp is a 4.6G tmpfs the offload-bundler overflows),
  icpx Release GGML_SYCL=ON.
- **Window discipline (the two ACTIVE measurement lanes at dispatch)**: the E2E
  r4 lane + the quiet-suite baseline lane are both polling windows inside the
  user's secured quiet period. The implementation child MUST run the **three-lane
  sibling ps-check mesh** before every acquisition attempt + every arm launch:
  - `[s]parse_fa_batch|[l]lama-server|[l]lama-bench` (the E2E r4 lane + the
    batch-serving instrument),
  - `[f]ep2|[k]nob_ab` (the F-EP2 suite lane),
  - `[b]aseline|[n]ewera` (the quiet-suite baseline lane),
  - + the archgate watch (`~/.archgate/run.*` dir mtimes — the D13/D14 protocol;
    fresh ≤10 min = active, older = residual).
  Stamp `sibling_active=yes/no` + `archgate_active=yes/no` per arm + every wait-
  probe (the co-scheduling protocol: overlap is RECORDED, not auto-voiding — the
  6.2s bar + the class stamps decide).
- **Acquisition**: probe-gated (sha256-1GB, 2 consecutive ≤6.2s = QUIET), bounded
  horizon (the F1-retry 90-min / D14 50-min precedents), deadline → best STABLE
  window (≤12s, class stamped honestly) or **DEFER rc=3 (a VALID outcome — never
  window-shop beyond the pre-registered campaign)**.
- **Verdict discipline**: the D7 aggregate-abort rule (device-pathology floor is
  AGGREGATE < 5 t/s = device stall, NOT per-slot <5 — the D7 misfire lesson);
  all-arms-QUIET for a verdict-grade (zero MARGINAL tolerance, the tightened
  rule); same-window A-B-A only; W0-class control anchor paired with the campaign
  (the metric class must match — a tg rate compared against a pp-class anchor is
  void); per-arm probe pre+post; the per-arm class-post stamps are the campaign
  truth (acquisition stamps ≠ campaign truth — mid-campaign degradation is a
  recurring regime).
- **Determinism discipline**: n≥2-3 sessions per build state (the lottery-ticket
  lesson — never close a causal determinism verdict on one run); tokens_sha
  same-config repetition identity is the contract (§3.5 Q5).
- **Evidence conventions**: host evidence tree → repo `raw/` copy (the record is
  the repo copy); OUT-dir discipline (fresh subdir per run, never clobber — the
  `OUT=` override convention); the annotate-never-rewrite rule (as-run artifacts
  + bugs + fixes all recorded; no verdict changed by rewriting); the cleanup
  recipe recorded in the lane report; df checked before disk-dependent decisions.
- **Kernel classes (the tree lessons)**: USM-only kernel args (host-pointer args
  = the 2026-12-08 wedge class); nd_range WG-padded + in-kernel gid guards (LZ
  rejects non-uniform WGs); no host waits/memcpys inside kernels (graph-capture
  safe — though graphs are KEEP-OFF); the device-wedge preflight (RUN a trivial
  kernel, never just enumerate); explicit-PID SIGTERM + wait, never kill -9/pkill
  mid-run; the `cmd1 || cmd2` fallback-chain trap (parsers print the input path
  first; verify each output block's identity).
- **The first thing the child measures** (§2.5/Q7 + WI-0): the T>1 op-budget
  split (indexer-GEMM class vs FA-KV class vs MoE class) in the batch regime —
  BEFORE any kernel work. If the FA-KV share is below the WI-0 bar, the
  workstream closes as bounded-small with the measurement (no kernel work).

## 7. Risks + what-would-change-your-mind

- **R-W1 — the F-EP2 inversion class** (the lab ceiling doesn't convert in-graph;
  occupancy/scheduling differs). Mitigation: WI-2 mandatory graph-context
  validation; the band stated as a range (§4); the close-conditions pre-registered
  (§7 below). The inversion is a MEASURED possibility, not a fear — a definitive
  negative IS the deliverable.
- **R-W2 — the gate-attribution refinement is wrong somewhere** (§2.1: the
  census attributed inertness to :214 alone; the source RE shows the :218-220
  stream gate co-blocks in the kv_unified=false regime). If the server uses
  kv_unified=true in some profile, the T gate is the blocker instead — the design
  addresses BOTH dimensions (§3.2), but the implementation child re-verifies the
  shape claims against the live graph (WI-0(c)) before building.
- **R-W3 — Strategy A's per-stream overhead eats the prize at 8k-class cells**
  (the C0 −6.2% warning: the gather overhead is exposed when the traffic saving
  is marginal). The crossover with ctx is MEASURED, not assumed (WI-1/WI-2); the
  honest possibility is "fires but neutral-to-loss at 8k, wins at 32k" (a
  ctx-conditional product answer — a serving profile flips the knob by ctx).
- **R-W4 — Strategy B's diagonal-block waste** (if B is ever fired: ns × FA work
  if the kernel doesn't skip −inf blocks). Pre-registered: A is primary; B fires
  only on WI-1 measurement.
- **R-W5 — determinism** (the on-vs-off contract refinement: near-tie divergence
  becomes live when the path fires on every step). Mitigation: the contract is
  same-config repetition identity (on-vs-on); on-vs-off is a match-rate gate with
  the near-tie caveat PRE-REGISTERED (§3.5 Q5/WI-3(d)).
- **R-W6 — the T>1 indexer GEMM class caps the relative prize** (if the indexer
  GEMMs at T>1 are slow-class, the KV prize's share shrinks). Mitigation: WI-0(b)
  measures the op-budget split BEFORE kernel work; the go/no-go bar accounts for
  it.
- **R-W7 — VRAM** (non-issue for the scratch: ~40-80 MiB transient, O(ns×n_sel);
  the 140k×batch infeasibility is the KV cache's, orthogonal — W4 neither worsens
  nor fixes it).
- **R-W8 — the MTP/fused-router interaction** (the concurrent-decode graph class
  is router-UNFUSED; the stream-split... — Strategy A is backend-local, no graph
  change, so the router class is unchanged; the census re-stamp verifies. The
  T>1-per-stream case (MTP verify B>1) stays dense via the T gate.)
- **What would change your mind (the close conditions, pre-registered)**:
  (a) WI-0 showing the FA-KV share < the bar at all feasible cells → **close
  bounded-small, no kernel work** (the prize is below the noise floor);
  (b) WI-1 showing Strategy B's waste collapses (the kernel skips −inf blocks) →
  prefer B over A (no engine change, no dispatch multiplication) — a measured
  re-decision;
  (c) the in-graph A/B showing a resolvable positive at 32k-class but negative at
  8k-class → a **ctx-conditional shipping answer** (serving profile: sparse-W4 ON
  for long-ctx, OFF for short);
  (d) a verdict-grade negative across all feasible cells → **the batch prize does
  not survive the graph either** — recorded honestly, the workstream closes with
  the measurement (the F-EP2 D14 precedent);
  (e) WI-0(c) showing the graph shapes differ from §2.1 → re-derive the gather
  design against the actual shapes before building.

## 8. Plain-English summary (the user reads this first)

**The question.** Sparse attention keeps only the ~2048 most-relevant KV cells
per token. The GPU shortcut that gathers just those cells was built (upstream)
for ONE token at a time. When the server decodes 2-4 requests at once, it
batches their tokens, and the shortcut sits out — it only ran when a single
request was decoding alone (~3-6% of concurrent steps). So the KV-traffic saving
it promises never applied to the concurrent work — the "long-context prize" for
multi-user serving was structurally out of reach.

**What this design does.** It makes the shortcut work for batched (multi-request)
steps. The selection side (which cells each request keeps) ALREADY works for
batched steps — it was built and proven bit-exact for up to 4 tokens at once;
it's reused as-is. The NEW work is the gather side: instead of gathering one
shared set of KV rows, it gathers each request's OWN selected rows (per-request
index lists), then re-runs the SAME attention kernel on the gathered rows. No
new attention kernel, no graph change — a backend-local extension of the existing
gather hook, reusing the proven deterministic compaction.

**The honest payoff (the F-EP2 lesson applied).** A previous kernel (F-EP2)
measured +42-49% in a lab and then LOST 6.3% inside the real decode graph — lab
wins don't always convert. So this design states a conversion band, not a
promise: **0% (at 8k context — the traffic saving is marginal and the gather
overhead may eat it) to low-single-digit % (at 32k context, IF the batch decode
is actually limited by KV reads AND the win survives the graph)** — with a
mandatory "prove it fires + helps in the real graph" phase before any product
number is claimed. It will NOT move the short-ctx speed anchor (≥2× ≈ 85 t/s —
that's a different regime; this is a long-context/multi-user serving lever). The
structural win — the shortcut turning on for ~100% of concurrent steps instead of
~3-6% — lands regardless of whether the throughput win materializes.

**What it is NOT.** Not "sparse attention is refuted" (single-stream it was
already neutral; the batch result was unreachable, not tiny). Not a reason to
abandon long-context serving (batching itself delivers a real +8.6% aggregate
win, orthogonal). It is precisely-scoped work to make the batch-regime saving
REACHABLE, with pre-registered gates that can honestly close it ("the prize is
too small" or "it doesn't survive the graph") if the measurement says so — a
definitive negative is a valid outcome, not a failure.

## Cited records (never re-derived; cite, don't edit)

- `results/sparse-fa-serving/` — README verdict + plain-English, IMPL-LOG D0-D10,
  PLAN.md pre-registration (D1 frozen + D4a/D7 amendments), W5-ASSESSMENT.md,
  raw/ census + campaign evidence. (PR #77 / 587b972.)
- `docs/SPARSE-FA.md` — the original design of record (W1-W5 definitions, the
  W4 sketch at :292-301, risks R1-R12, parity contract §5).
- `results/kernel-sparsefa-impl/` — W1 ctx-ladder (NEUTRAL; decode not
  KV-bandwidth-bound single-stream), W2 TOP_K_MASK (bit-exact 74/74, +4.66%
  verdict-grade amendment; census −220 nodes), W3 determinism compaction (6/6
  token-sha, 91/91 contract).
- `results/fe-p2-design/` — F-EP2 design+impl: the CONVERSION-BAND precedent
  (RESULTS.md §7-§9 + IMPL-LOG D14: lab +42-49% → in-graph −6.3%).
- `results/sparse-fa-design/` — the gap-census record + the original
  implementation brief (house-style precedent for this record).
