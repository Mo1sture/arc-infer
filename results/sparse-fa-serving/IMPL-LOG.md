# IMPL-LOG — sparse-fa-serving lane

Decision log for this lane. D-numbers are lane-local (D0, D1, …), distinct
from sibling lanes' D-logs (cited ones carry their record path).

## D0 — 2026-12-10 lane open (skeleton)

- Worktree `~/arc-infer-wt/sparse-fa-serving`, branch
  `sparse-fa/batch-serving` off master `8ef0dcb`, verified clean/untouched.
- Mission: deliverables (a) batch-serving measurement, (b) W4 re-open gate
  verdict, (c) W5 coordination assessment, (d) measurement plan +
  pre-registration. See README.md.
- Work-style mandate: skeleton commit first; grow in small commits; never
  one huge response; if output degenerates, checkpoint + end cleanly.
- Tree pin (to be confirmed in D1 pre-registration): engine tree
  `~/llama.cpp_mainline` — master pin per dispatch brief = 848682f12
  (mainline incl. W2 TOP_K_MASK); R12 drift note: older designs pinned
  c0589dc8c; F-EP2 branch fep2-codebook-dot @ b2f3b8b0d = default-OFF, not
  needed by this lane.