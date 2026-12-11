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

## Record structure (grows in small commits)

| file / section | content | status |
|---|---|---|
| `README.md` | this index + the design of record | SKELETON |
| `IMPL-LOG.md` | D-numbered lane decision log | D0 landed |
| §1 finding (cited) | the H1-BULK-INERT record + the design questions | SKELETON |
| §2 source RE (this session) | the gate structure, verified at b2f3b8b0d | SKELETON |
| §3 design | op strategy; where selection/gather live; how it fires at T>1 | SKELETON |
| §4 conversion band + stacking ledger | honest E2E expectation vs the exit anchor | SKELETON |
| §5 verification plan | pre-registered go/no-go gates WI-0..WI-4 | SKELETON |
| §6 implementation brief | host-validation handoff protocol + sibling ps-check mesh | SKELETON |
| §7 risks + what-would-change-your-mind | R-W1.. + close conditions | SKELETON |
| §8 plain-English | the user reads this first | SKELETON |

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
