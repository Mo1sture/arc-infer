# W5-ASSESSMENT — indexer bf16 GEMV dispatch-gap coordination (deliverable c)

**Lane**: sparse-fa-serving (W4/W5 territory) · **Date**: 2026-12-11 ·
**Status**: ASSESSMENT ONLY — no upstream actions from this lane (filing is
parent/user territory, dispatch mandate). Every fact cited to a record, a
pinned source line re-verified this session, or a live upstream check.

## 1. What W5 is (cited, never re-derived)

- Design of record: `docs/SPARSE-FA.md` §W5 (:303-317) + risk **R11** (:442).
- The finding: `index_q_proj` / `index_k_proj` GEMVs are **bf16**
  ([2048,512] / [2048,128]) and run at **109/99 µs per call serialized,
  2.30 ms/token total, 1.15% of device** — optime UD census,
  `results/2026-12-08-tier-envelope/pathology-investigation/optime/agg_UD.csv`
  (rows `blk.*.indexer.{q,k}_proj.weight`, 10.08 calls/token each). That is
  the oneMKL-direct/generic class (~5-19 GB/s effective), the SAME
  dispatch-gap family as the 25× router GEMV (KERNEL-FUSION §1.4) and the
  1319× ple_conv1d (docs/UPSTREAM-BF16-GEMV-GATE.md).
- Design verdict (:312-317): **NOT a sparse-FA kernel item** — coordinate
  with the upstream bf16-gate fix; it compounds with W1/W2 (the indexer GEMV
  cost remains after the sparse path lands); fix-then-re-measure the
  2.30 ms/token class against lab F16 GEMV rates (5-20 µs est. for these
  shapes).

## 2. Upstream state (verified LIVE this session, read-only)

- **llama.cpp#34322** "Eval bug: SYCL bf16 src0 misses the F16-only GEMV
  fast-path chain - up to ~1300x" — **state OPEN, 0 comments, updated
  2026-12-10T18:04:14Z** (GitHub API, authenticated, 2026-12-11T05:1xZ).
  Filed 2026-12-10, restructured same-day to full repo compliance
  (`docs/UPSTREAM-BF16-GEMV-GATE.md`; gate RE-verified live on current
  master at filing time: ggml-sycl.cpp#L4096-L4112 @ 9aeaa889c6f6).
- No upstream movement since filing (0 comments) — the fix class is
  **unclaimed upstream**; coordination = the parent/user decision recorded
  in UPSTREAM-BF16-GEMV-GATE.md (options: fresh PAT re-verification, manual
  paste-filing, browser-session filing — all resolved: the issue IS filed).

## 3. Tree state (re-verified at the lane's pinned tree this session)

Engine tree `~/llama.cpp_mainline` @ `b2f3b8b0d` (lane pin, D1):

- **The F16-only GEMV gate STANDS**: `ggml-sycl.cpp` mul_mat_vec chain
  asserts `src0->type == GGML_TYPE_F16` at **:4064 / :4095 / :4157**
  (mul_mat_vec_p021 + batched variants); the dispatch gate at :3360
  accepts F16-or-quantized only. This confirms the kernel-sparsefa-impl §6
  fact ("the engine tree carries NO bf16-gate fix") still holds at the
  current pin — the 2.30 ms/token indexer class persists on this tree.
- **New tree fact (this session, refines the picture)**: a bf16 **DNNL
  GEMM** fast path DOES exist at `ggml-sycl.cpp:3320` —
  `src0->type == GGML_TYPE_BF16 && g_ggml_sycl_enable_dnn &&
  ggml_sycl_dnnl_has_optimized_gemm(...) && ggml_is_contiguous(src0) &&
  row_diff == src0->ne[1]` (knob default 1: :109 / :446). It sits on the
  GEMM dispatch path with contiguity + row-diff constraints — NOT on the
  GEMV fast-path chain where the indexer gap was measured. The two facts
  coexist: GEMV-class bf16 (T=1 decode) misses the F16-only chain; GEMM-class
  bf16 (contiguous, full-row) may take the DNNL path.

## 4. Batch-regime coordination note (NEW — this lane's contribution)

This lane measures the batch-serving regime, where decode ubatches carry
T = n_slots tokens (docs/SERVING.md §2; server-context.cpp:1620). Consequence
for W5 scoping:

1. **At T>1 the indexer projections become small GEMMs** ([2048,128]×[128,T],
   [2048,512]×[512,T]) instead of GEMVs. The dispatch-gap family (R11) was
   measured and cited for the **T=1 GEMV class** (optime census, single-stream
   decode). The bf16 behavior of the **T>1 GEMM path is UNMEASURED**: it may
   take the DNNL bf16 path (:3320, if contiguity + row_diff hold for the
   indexer weights) or fall to a generic path — the gap may shrink, persist,
   or change class. An optime-class measurement in the batch regime would
   answer it; **out of scope for this lane, recorded as an open scope
   question** for whoever takes the W5 fix (upstream filing or engine-side).
2. **R11 stands across regimes**: the design's "the indexer GEMV cost remains
   after the sparse path lands" is regime-independent — W5 compounds with
   W1/W2 in every regime, including whichever batch-serving outcome this
   lane's census/perf evidence lands (H1-INERT / H2 / verdicts).
3. **Share-of-budget citation**: W5's 2.30 ms/token is 1.15% of single-stream
   device time (UD census). Its share of the batch-regime per-token budget is
   cited from this lane's committed evidence when it lands
   (`results/sparse-fa-serving/` verdict + census), or marked UNMEASURED if
   no window arrives — the assessment never invents a rate.

## 5. Honesty ledger

| claim | status | basis |
|---|---|---|
| indexer bf16 GEMV 109/99 µs/call, 2.30 ms/tok, 1.15% device | CITED (not re-measured here) | SPARSE-FA.md §W5 + optime agg_UD.csv (2026-12-08 census) |
| #34322 OPEN, 0 comments, updated 2026-12-10T18:04:14Z | VERIFIED LIVE this session | GitHub API, authenticated read |
| F16-only GEMV gate stands at b2f3b8b0d | VERIFIED this session | ggml-sycl.cpp:4064/4095/4157/3360 reads at the pin |
| bf16 DNNL GEMM path exists at :3320 (constrained) | VERIFIED this session | ggml-sycl.cpp:3320-3325 + knob defaults :109/:446 |
| T>1 GEMM bf16 dispatch behavior | **UNMEASURED** (open scope question) | no optime-class batch-regime measurement exists; this lane scopes, does not chase |
| W5 fix action | **NONE from this lane** (mandate) | filing = parent/user territory |