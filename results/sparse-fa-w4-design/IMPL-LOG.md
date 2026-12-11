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
