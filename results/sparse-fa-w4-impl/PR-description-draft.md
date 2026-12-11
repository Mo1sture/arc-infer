# PR description draft — sparse-fa/w4-impl (open on lane landing; parent verifies+merges)

**Title**: sparse-fa-w4-impl: W4-class T>1-capable (multi-stream) sparse-FA selection+gather IMPLEMENTATION — Strategy A landed, WI-0 GO, WI-2(a) structural win (firing 6.25% -> ~100% of (1,ns) concurrent steps), WI-2(b) op-level -64% at 32k (no F-EP2 inversion), WI-2(c) VERDICT-GRADE E2E POSITIVE (C3 +13.44% / C4 +18.75% at 32k; 8k neutral), WI-3 determinism [verdict on landing], WI-4 adoption hold (default OFF)

## What this is

The W4 implementation lane (watchdog-dispatched 2026-12-11 ~07:57Z under the
pre-registered recommended-path backstop; decision + rationale in the PLAN.md
decision-log EOF entry). Executes the design of record
(results/sparse-fa-w4-design/, PR #81) — Strategy A: reuse the W2 TOP_K_MASK
selection as-is + extend fattn-sparse.cpp's gather PER-STREAM + re-dispatch the
UNCHANGED VEC single-query kernel on the gathered shape. No new op, no graph
change, no new FA kernel. Pre-registered gates WI-0..WI-4 executed IN ORDER,
each stage's verdict committed before the next.

## Implementation (the engine delta)

- `fattn-sparse.cpp`: the multi-stream (ns>1) extension — per-stream W3
  3-pass index-order compaction (the determinism contract generalized per
  stream; no atomics, no cross-stream coupling), per-stream gathered K/V/mask
  into a stacked head-major scratch, re-dispatch of the unchanged dense kernel
  on the gathered shape. The ns=1 path is kept BYTE-IDENTICAL (the WI-3
  backward-compat gate). Defensive gate: mask nb[0] contiguity check.
- `ggml-sycl.cpp`: the `GGML_SYCL_SPARSE_FA_T` knob (default OFF = the WI-4
  adoption hold; merge-before-adoption pattern).
- The tree patch set lives in results/sparse-fa-w4-impl/patch/ (the .orig/.new
  sources + git-apply-ready diffs); host deployment via scripts/w4_deploy.sh
  (baseline-sha guard + dual rebuild + smoke).
- **Design-vs-graph refinement (census finding)**: the production concurrent
  graph carries the design's (1,ns) stream-split shape as the DOMINANT class
  (the stream-gate relaxation targets exactly it) + a secondary (T,1) mixed
  composition that stays dense under the T-gate (scope note; firing contract
  revised to "~100% of (1,ns)-composition concurrent steps"). The n_kv_max
  hint semantics verified at source AND in production (n_sel ~2051 => n_kv_g
  2560 => the 5120-cell engagement floor).

## Gate verdicts (the record: results/sparse-fa-w4-impl/README.md)

| gate | verdict | key numbers |
|---|---|---|
| WI-0 census kill-switch | **GO** | selection fires at T>1 (640-3360 dispatches/arm incl T>1 shapes); FA_KV share 4.00/6.50/12.19% (np2@8k/np4@8k/np2@32k) — the frozen 6.25% bar cleared, ns×C growth monotonic; (1,ns) dominant shape confirmed |
| WI-1 lab microbench | ceiling landed | in-graph optime A/B = the ceiling instrument (consolidated with WI-2b, recorded): np2@32k ~8 ms/step saving (~8% ceiling) |
| WI-2(a) firing census | **PASS** | 150 ns=2 firing lines vs 40 solo-tail-only (6.25% -> ~100% of the dominant class); per-stream finite [2048,2050] in band; 0 overflow; ns=1 format unchanged |
| WI-2(b) in-graph optime | **op-level positive at 32k** | FA 12.558->4.517 ms/step = **-64% at np2@32k (no F-EP2 inversion)**; np4@8k neutral; np2@8k +22.6% loss (the design's marginal-cell prediction); binary equivalence +0.2/+0.4% verified |
| WI-2(c) E2E A/B verdict-grade | **VERDICT-GRADE POSITIVE** | C3 (np2@32k) **+13.44%** / C4 (np4@32k) **+18.75%**; C1/C2 (8k) NEUTRAL (-3.07/-0.74, inside the frozen 5% band); all 13 arms QUIET, control 44.63 HEALTHY, drift <=1.3%, tokens_sha identical across every arm; cross-lane attribution vs the serving lane's inert-path cells (+0.67/+0.77) |
| WI-3 determinism | **PASS** | 4/4 identical tokens_sha across two geometries (on_s1 == on_s2 == off_s1 @ np2@8k + the C3 on_b == on_b2 piggyback @ np2@32k); the ON sessions' census lines confirm the W4 path FIRED inside the identity sessions; on-vs-off 100% match at the tested scales (W1 §3.5 caveat stays pre-registered); ns=1 backward-compat verified 3 ways |
| WI-4 adoption hold | default OFF (in effect) | the knob ships OFF; flip conditions pre-registered (sustained verdict-grade positive + user/parent adoption — the morning brief is the first ratification point). Recommendation material (not a decision): the ctx-conditional serving profile (ON long-ctx: +13.44/+18.75% measured; OFF-or-ON short-ctx: neutral, MIN_RATIO keeps sub-5120-cell dense by construction) |

## Conversion-band statement (the honest product framing — F-EP2 lesson; MEASURED final)

The design's band PREDICTED 0% (8k-class) to low-single-digit % (32k-class,
conditional on KV-boundness + in-graph conversion). MEASURED: 8k-class
NEUTRAL (-3.07% / -0.74% — inside the frozen 5% band, as predicted) and
32k-class **VERDICT-GRADE POSITIVE +13.44% (np2) / +18.75% (np4)** — ABOVE
the conservative band, because both design conditions measured TRUE
(WI-0(b): FA_KV share 12.19% at np2@32k, growing with ns×C; WI-2(b): -64%
in-graph at the op level) and the serialized-scale instrument over-stated the
dense baseline relative to production (recorded as an instrument note, not a
mechanism change). The structural win landed as pre-registered: firing
fraction 3-6% -> ~100% of the dominant (1,ns)-composition concurrent steps
(census-verifiable; the (T,1) secondary class stays dense by design). W4 is
ORTHOGONAL to the short-ctx exit anchor (>=2x ~= 85 t/s — gated off below
5120 cells); it stacks on the batch-capacity +8.6% finding (the C3/C4 wins
ARE the serving regime). Cannot cross the exit anchor alone — stated. The
F-EP2 inversion (lab +42-49% -> in-graph -6.3% precedent) did NOT occur at
either the op level or E2E. The ctx-conditional serving answer (ON long-ctx /
OFF-or-ON short-ctx — a serving-profile knob flip, not a code fork) is the
pre-registered §7(c) decision class, measured.

## Files (lane ownership)

- results/sparse-fa-w4-impl/ — README (stamped record: gate matrix, verdicts,
  conversion band, stacking ledger, plain-English per verdict) + IMPL-LOG (D0-D7)
  + raw/ (w0-census, w12-session, w2-campaign, w3-det) + patch/ (the engine
  delta: .orig/.new + diffs)
- scripts/w4_*.sh, scripts/w4_*.py — the lane tooling (deploy, census, session,
  campaign, verdict parser, determinism) — the setvars-clobber capture/reassign
  fix included (oneAPI setvars exports BIN_DIR=bin64 — recorded trap)
- docs/PLAN.md — the decision-log EOF entry (dispatch decision + rationale;
  imatrix QUEUED BEHIND this lane)
- NO shared-file edits beyond the PLAN.md entry (the engine delta is recorded
  in patch/ + deployed on the host tree; the merge target takes the patch set
  as the record — the host tree application is the lane's operational step,
  stamped in the record).

## Notes for the verifier

- The W4 build + the W4+optime build are on the host (tree b2f3b8b0d carries
  BOTH the env-guarded optime no-op patch and the W4 patches — stamped in
  every stack); the tree state is recorded (git status in the stacks).
- The campaign's all-arms-QUIET rule + the replacement-sample protocol + the
  aggregate abort floor are pre-registered in the README BEFORE campaign data;
  the verdict parser has a SELFTEST fixture dry-run PASS.
- FINAL ROLLUP (landed): WI-0 GO / WI-1 ceiling / WI-2(a) PASS / WI-2(b)
  op-level -64% at 32k / WI-2(c) VERDICT-GRADE POSITIVE (C3 +13.44%, C4
  +18.75%; 8k neutral) / WI-3 PASS (4/4 identity) / WI-4 adoption hold
  (default OFF; ctx-conditional profile recommendation recorded). The lane
  is COMPLETE — the workstream does not close negative; the knob ships OFF
  pending the user/parent adoption decision (morning brief = first
  ratification point). The imatrix workstream stays QUEUED BEHIND (its
  CPU-saturating run would consume the quiet windows this lane probe-polls).