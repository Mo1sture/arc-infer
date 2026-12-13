# engine-patches-fep2 — F-EP2-A production patch series

The F-EP2-A codebook-dot patch (design: `results/fe-p2-design/README.md` §4;
lab verdict: `results/fe-p2-design/IMPL-LOG.md` + `evidence/s0-lab-ab-r2/`).
Same format as `engine-patches-fep1/`: `git format-patch` artifacts from the
host engine tree + provenance + the apply script that reproduces them.

## Files

| file | what |
|---|---|
| `0001-sycl-F-EP2-A-codebook-dot.patch` | THE series (one logical change): `common.hpp` knob helper + `vecdotq.hpp` helpers/twins + `mmvq.cpp` adapters/branches + `mtp-dv.cpp` sync |
| `../scripts/fep2_apply_patch.py` | anchored-edit apply script (count-asserted, fails loudly, no partial writes) — the reproducible source of the .patch |

## Provenance

- Base tree: `~/llama.cpp_mainline` @ `848682f12` (stock pin `0570c9701`),
  host, built with icx/icpx 2026.1.1 (Dec 10 2026 oneAPI).
- Applied + committed on branch `fep2-codebook-dot` (commit sha + `git am`-
  provenance recorded in `IMPL-LOG.md` at apply time).
- Apply either way: `git am 0001-*.patch` OR `python3 scripts/fep2_apply_patch.py <tree>`
  (dry-run-verified against fresh host-tree copies: all 8 anchors hit).

## The patch (v1b form — the S0 winner, +42-49% over the V0-replica, all 3 expert shapes, both passes)

- `vecdotq.hpp`: `fep2_spread4` (iq_sign_mask generalized: bit k -> byte k 0xFF)
  + `fep2_dot4_packed` (XOR two's-complement pack -> sign-extend int8->int16
  (exact: |43*128| = 5504 < 32768) -> `vec<int16,4>` MAC) + `vec_dot_iq2_xxs_q8_1_fep2`
  / `vec_dot_iq2_xs_q8_1_fep2` twins. **Legacy dots untouched** (= the knob-0
  path); production fp epilogues VERBATIM. Bitwise-exact by construction
  (§5.2 overflow proof: codebook {±8,±25,±43}, per-row |sumi| << 2^31, int
  accumulation exact + order-free).
- `mmvq.cpp`: `_moe` fep2 adapters + launch-site knob branches (IQ2_XXS/XS —
  dispatch-level, both template instantiations in-binary).
- `mtp-dv.cpp`: `vecdotq.hpp` include + the B>1 verify sync (weight-side pack
  shared across pairs via `fep2_spread4`; per-pair dot via `fep2_dot4_packed`;
  value-preserving => B>1 never diverges under either knob state — §4.4.1).
- `common.hpp`: `ggml_sycl_fep2_enabled()` — `GGML_SYCL_FEP2=0` reverts the
  MMVQ MoE expert dots to the pre-FEP2 form (same-binary A/B + instant
  rollback; default ON). No CMake change (no new files; runtime env knob).
- No lab table needed: the S0 A/B showed the table-swap (v1e) SLOWER than
  spread+packed; the production tree's existing `ksigns64[128]` (= verified
  spread(ksigns_iq2xs), D8) stays available for future work.

## Verification (scripts/fep2_verify_chain.sh — results recorded in IMPL-LOG)

1. Bitwise 3-way: `pre_mmvq` == `post_mmvq_fep2on` == `post_mmvq_fep2off`
   (sha256 per file, the fep1 S2 gate shape).
2. MTP-DV sync gate: B>1 harness, canonical item-3 recipe (`--sycl-only
   --no-check --dump`, env external), BOTH `GGML_SYCL_MTP_DV` modes, post vs
   pre bitwise (the sync is value-preserving).
3. TBO post-filtered (`-o MUL_MAT_ID,MUL_MAT,ADD_ID`) + FAIL-line diff vs the
   pre-patch baseline (the F-EP1 S3 pattern — pre-existing FAIL classes
   annotated, not chased).
4. PPL: `eval_harness.py ppl` + compare vs `~/arc-infer-engine-slice/records/ppl_sycl.json`
   (bitwise => rel ≈ 0; any drift = red, §5.3.3).
5. §5.3.5 census: `GGML_SCHED_DEBUG=2` decode-shape run — MUL_MAT_ID routed to
   SYCL (the dispatch-eligibility lesson gate: prove the path is taken AND the
   rate is measured).
6. S2 E2E: `scripts/fep2_e2e_ab.sh` — probe-gated, A-B-A + W0 anchor,
   verdict-grade gates (controls ≥15 t/s, drift ≤10%), tok/J per the energy
   convention; rc=2 DEFERRED is a valid outcome.

## F-EP2 follow-on notes

- F-EP3 piggyback (optime re-application): best-effort per IMPL-LOG R10 —
  separate step after the S2 verdict, not part of this series.
- MTP-posture memo, W4/W5 sparse-FA, quality-axis checkpoint-retry: the
  post-landing serial queue (PLAN.md decision log) — NOT this lane.

## Validation status

VERDICT COMPLETE (2026-12-12, results/fe-p2-e2e-r5/): **verdict-grade NEUTRAL
+0.09% tg128 — flip-gate STAYS-OFF** (pre-registered 5+5 re-run + verified
clean-rebuild; §7 close confirmed — a valid outcome, recorded not papered
over). The F-EP2 inversion class (lab +42–49% → E2E ~neutral) is the project's
durable conversion-band lesson (docs/ARCHITECTURAL-RETHINK-20261212.md §2).
Bitwise gates + MTP-DV sync + TBO + PPL per the chain above: recorded in
results/fe-p2-design/IMPL-LOG.md + evidence/.
