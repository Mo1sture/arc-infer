# IMPL-LOG — sparse-fa-w4-impl lane

Lane journal for the W4-class T>1-capable (multi-stream) sparse-FA
selection+gather implementation. D-numbers are lane-local (D0, D1, …),
distinct from sibling lanes' D-logs (cited ones carry their record path).

## D0 — 2026-12-11T08:0xZ lane open (skeleton; watchdog dispatch under the pre-registered backstop)

- Dispatched ~07:57Z by the external watchdog under the PRE-REGISTERED
  recommended-path backstop (imatrix-vs-W4-impl sequencing: recorded lean =
  W4-impl; parent quiet since 07:19Z; board idle). Decision + rationale
  recorded in docs/PLAN.md decision log (this branch's EOF entry, verified
  LAST). **imatrix stays QUEUED BEHIND this lane** (CPU-saturating; would
  consume the quiet window WI-2(c) must probe-poll).
- Worktree `~/arc-infer-wt/sparse-fa-w4-impl`, branch
  `sparse-fa/w4-impl`, base a45c14d (= master, the #81 merge), verified clean.
- Mission: execute the design of record (results/sparse-fa-w4-design/, PR
  #81) — Strategy A: reuse W2 TOP_K_MASK selection as-is + extend
  fattn-sparse.cpp gather PER-STREAM + re-dispatch the UNCHANGED VEC
  single-query kernel. Pre-registered gates WI-0..WI-4 IN ORDER; WI-0 census
  kill-switch FIRST; WI-2 mandatory graph-context validation (the F-EP2
  phase); verdict-grade negative closes honestly.
- Host state at open (verified): load 0.11, NO sibling procs (the two active
  measurement lanes finished/aged out), df / 108G free, tree
  ~/llama.cpp_mainline @ b2f3b8b0d clean (W2 848682f12 + W3 1ca329986 within).
  The quiet window's status is UNKNOWN (last genuine acquisition 06:43Z,
  probes 5.27-5.97s) — probe-gate everything, never assume.
- Pre-registration ceremony honored: the gate matrix + the WI-0(b) bar
  operationalization + the WI-2(c) campaign rules are frozen in README.md in
  this FIRST commit, BEFORE any lane data exists.
- Work-style mandate: skeleton commit first (this); record grows in many small
  commits; push every commit; checkpoint-and-exit on degeneration.