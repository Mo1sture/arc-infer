# IMPL-LOG — sparse-fa-w4-design lane

Decision log for this lane. D-numbers are lane-local (D0, D1, …), distinct from
sibling lanes' D-logs (cited ones carry their record path).

## D0 — 2026-12-11 lane open (skeleton)

- Worktree `~/arc-infer-wt/sparse-fa-w4-design`, branch
  `sparse-fa/w4-design` off master `587b972` (the #77 merge), verified clean.
- Mission: the W4-class T>1-capable index-direct selection+gather DESIGN of
  record — the only recorded route into the batch-regime sparse-FA win
  (results/sparse-fa-serving/ W4 gate RE-OPEN, revised scope). Deliverables:
  self-contained README (finding, design, conversion band + stacking ledger,
  verification plan with pre-registered gates, implementation brief, risks +
  what-would-change-your-mind) + docs/PLAN.md decision entry + Gitea PR.
- **HOST-FREE lane**: two measurement lanes are ACTIVE on the host (E2E r4 +
  the quiet-suite baseline). Allowed: repo reads, READ-ONLY ssh source
  inspection (cat/grep/find of ~/llama.cpp_mainline + the pinned tree), design
  docs. NOT allowed: host builds, GPU workloads, measurement campaigns, writes
  to any shared host tree.
- F-EP2 lesson is load-bearing (results/fe-p2-design/ IMPL-LOG D14): the design
  MUST carry an honest conversion band + a mandatory graph-context validation
  phase + pre-registered go/no-go gates.
- Work-style mandate: skeleton commit FIRST; the design grows in many small
  commits; never one huge response; checkpoint-and-exit cleanly if output
  degenerates (pushed commits are recoverable, lost sessions are not).
- Source-RE pin verified at lane open (read-only ssh): engine tree
  `~/llama.cpp_mainline` @ `b2f3b8b0d` (branch fep2-codebook-dot = W2 848682f12
  + F-EP2 default-OFF; the tree the implementation child will build on). All
  file:line citations in this record were re-verified against THIS pin unless
  marked with an older-pin citation.

## D1 — 2026-12-11T07:16Z LANDING: design of record complete, PR #81 opened

- **PR #81 OPENED** (http://gitea-host:3000/admin/arc-infer/pulls/81; head
  sparse-fa/w4-design ← base master; parent verifies + merges, lane does not
  merge). HTTP 201, state open.
- **Deliverables (all DONE)**:
  - `README.md` — the design of record, self-contained §1-§8: §1 cited finding
    (H1-BULK-INERT + the design-question list), §2 source RE at b2f3b8b0d (the
    DOUBLE-gate refinement + the per-stream gather analysis + the W5/#34322
    scope verdict), §3 the design (Strategy A primary / B fallback / C deferred
    + the T>1 firing mechanism + interactions Q3-Q8 + the cost model), §4 the
    honest conversion band + stacking ledger (F-EP2 lesson), §5 the
    pre-registered go/no-go gates WI-0..WI-4 (WI-2 graph-context validation
    MANDATORY), §6 the implementation brief (host-validation handoff + the
    three-lane sibling ps-check mesh), §7 risks R-W1..8 + the pre-registered
    close conditions, §8 plain-English.
  - `IMPL-LOG.md` — this log (D0 open + D1 landing).
  - `docs/PLAN.md` — decision entry appended at branch EOF, verified LAST
    (line 1393, after the #77 entry at 1340; keep-both chronological at merge
    if a sibling appends — parent handles).
- **Commits** (work-style mandate honored — skeleton first, grew in small
  commits, never one huge response): aa786ed (SKELETON: record dir + outline +
  cited-finding block + F-EP2-lesson anchor), 284cb52 (§1-§2 cited finding +
  source RE), 71ef146 (§3-§8 the design body + cost model), + this landing
  commit (PLAN.md + IMPL-LOG). All pushed.
- **Host-free compliance**: ZERO host builds / GPU workloads / measurement
  campaigns / shared-host-tree writes. Only repo reads + READ-ONLY ssh source
  inspection (cat/grep/find/sed of ~/llama.cpp_mainline @ b2f3b8b0d — the
  fattn-sparse.cpp / top-k-mask.cpp / qwen4exp.cpp / llama-graph.cpp /
  llama-kv-cache.cpp / fattn.cpp / fattn-vec.hpp reads cited in §2). The two
  active measurement lanes (E2E r4 + quiet-suite baseline) were undisturbed.
- **Design's honest bound (the verdict-implication headline)**: the design
  re-opens W4 with a viable route (Strategy A: reuse W2 selection + extend
  fattn-sparse gather per-stream + re-dispatch the unchanged VEC kernel; no new
  op/graph/kernel). The conversion band is honest (0% at 8k → low-single-digit
  % at 32k conditional, F-EP2 inversion risk stated) and the stacking ledger
  states W4 cannot cross the short-ctx exit anchor alone (orthogonal lever).
  The pre-registered gates (WI-0 census kill-switch first, WI-2 mandatory
  graph-context validation) can close the workstream honestly at any stage —
  "the batch prize may not survive the graph either" is a recorded possibility,
  a successful outcome per the dispatch brief.
- **Key new finding for the record (source-RE refinement)**: the applicability
  gate is DOUBLE (T :214 + stream :218-220); in the census's kv_unified=false
  concurrent decode the T gate PASSES (Q->ne[1]=T/n_stream=1) and the STREAM
  gate is the co-blocker — the :214-only attribution in the serving record is
  incomplete. A W4 fix that lifts only the T gate would still be inert. This
  is recorded in §2.1 + the PLAN.md entry so the implementation child does not
  under-scope.
