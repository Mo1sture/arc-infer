# PLAN — sparse-fa-serving measurement plan (pre-registration target)

Status: SKELETON. The full measurement plan + pre-registered decision rules
(variance-aware thresholds, abort/re-run rules, save points, pit-check,
outer-bound timestamps, DEFER semantics) land here as D1/D2 commits in
IMPL-LOG.md BEFORE any data.

Sketch of sections to fill (order of landing):

1. Regime definition — serving-mode batch/concurrent (llama-server parallel
   slots; docs/SERVING.md slot-state contract; scripts/eval_harness.py).
2. Context ladder + per-arm ctx stamps (R9: sparse INERT < n_kv 5120).
3. Knob A/B design — GGML_SYCL_SPARSE_FA same-window states.
4. Window/era discipline — probe-gated acquisition, per-arm pre/post probes,
   archgate co-tenant stamps, bounded hunt horizon, no window-shopping.
5. Decision rules — verdict thresholds, drift/contamination rules, abort,
   re-run-once-per-violator, DEFER rc semantics.
6. Save points / evidence layout (raw/ subdirs, OUT-dir overrides).
7. W4 re-open gate criteria (what measurement would flip the gate).
8. W5 assessment method (citations + upstream state check; no actions).