# Crash event #1 — leg 9 abort (2026-12-11 ~18:45:30Z) — ENVIRONMENTAL: co-tenant
# GPU activity broke the SYCL context-health query; orchestrator D5e recovered automatically.

## What happened

- Leg 9 (`--chunk 52`, child 394529, window 52 in progress since 18:37:18) **aborted
  ~18:45:30**: rc=-6 (SIGABRT). Backtrace (leg9.log): `ggml_print_backtrace ←
  ggml_abort ← ggml_sycl_error ← ggml_backend_sycl_synchronize ←
  ggml_backend_sched_graph_compute_async ← llama_context::graph_compute ←
  process_ubatch ← decode ← compute_imatrix ← main` plus
  `ERROR: Failed to query context health, ctx_id: 5, ret: -1, treating as GPU hang`.
- **Mechanism**: the build-sycl binary initializes the SYCL backend even at `-ngl 0`
  (the merged record's S5 incident class); the sibling lane's concurrent GPU use made
  the context-health query fail → "treating as GPU hang" → ggml_abort. ENVIRONMENTAL,
  not content/position-bound (w52 is not a historical spin position; first occurrence
  of this class in the run).
- **Siblings identified at the time** (orchestrator's own relaunch sibling-check +
  ps census): the F-EP2 **r5 lane** — `~/arc-infer-fep2/r5_build_treat.sh /
  fep2_e2e_r5.sh` build activity (2× clang-cc1/icpx ~95% CPU) + `llama-server
  -m Qwen4-35B-A3B-UD-IQ2_XXS part-1 -ngl 99 -fa on -c 8192 -np 1 --port 8205`
  (mainline tree). Arrived AFTER this lane's 12:26Z dispatch (the 18:37:18
  sibling-check read clear). Mesh discipline applies: overlap RECORDED
  (sibling_active=yes stamped from here until the r5 lane clears), no auto-voiding,
  no yielding — this lane holds the host CPU per its brief; the r5 lane is a
  legitimate GPU-side sibling.

## Recovery (100% pre-registered machinery)

- 18:47:20 orchestrator: `child exited rc=-6 — crash path (D5e)` →
  `crash-relaunch 1/2 from at_42 (C1=84992, k=0)` → sibling-check stamped ACTIVE
  (r5 lane — the check works) → **LEG 10 launch `--chunk 53 --in-file at_42`**
  (52+0+1 — window 52 = **crash-SKIP, 0%**: the in-progress window at crash time,
  formula-consistent with the D3/D5e skip semantics; its ~8 min of in-memory work
  was lost, as designed for any crash).

## Ledger + monitoring posture

- Bank unchanged: 84,992 tokens (50.0% of corpus) at 18:47Z. Projection:
  84,992 + 30×2,048 (w53-82) = **146,432 = 86.14%** if no further skips.
  This-run loss tally: 8 spin-skips (w16/18/24/30/34/43/49/51) + 1 crash-skip
  (w52) = 9 losses in 29 position tests.
- **Crash-recurrence contingency (documented, NOT exercised)**: if SYCL-abort
  crashes recur ≥3 in a 60-min window (sibling GPU lane persisting), investigate
  the health-query source — the message string is NOT in the tree's ggml/src
  (grep 18:5xZ: zero hits → likely a Level-Zero runtime message surfaced through
  ggml_sycl_error) — then either an env isolation (GGML_SYCL_* knob list captured:
  BMG_VRAM_CHECK/DEV/DEBUG/DYNAMIC_PRECISION/... — a DEV pin to a quiet device or
  DEBUG-off variant may sidestep the health watchdog) via an orchestrator restart
  (re-attach path handles the live child), or let the outer bound arbitrate
  (stop-and-use-partial at reached coverage — the valid outcome class).
- The spin machinery is UNAFFECTED by this class (crash ≠ spin: rc=-6 exits
  immediately; the 40-min/8-min spin guards never engage for crashes).
