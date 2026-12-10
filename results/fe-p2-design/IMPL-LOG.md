# F-EP2 implementation log — lane fe-p2/impl-fep2a (INCREMENTAL, committed per milestone)

**Spec of record**: `results/fe-p2-design/README.md` (696-line design, master 6103af3).
**Worktree**: `~/arc-infer-wt/fep2-impl`, branch `fe-p2/impl-fep2a` (from master 6103af3).
**Host**: ubuntuai@gpu-host (sole GPU owner; re-check ps+df before every measurement workload).
**This file is the resume anchor**: a truncated session resumes from the branch alone — every
milestone commits here + the stage artifacts. Status line below is updated per milestone.

**STATUS (live)**: S0 in progress — lab arms being written (2026-12-10T21:4xZ dispatch; host idle,
df 109G).

---

## Pre-registered decision rules (committed BEFORE any S0 data — host-ops rule 9)

These bind the lane. Any deviation is recorded here with rationale at decision time.

- **R1 (S0 ship gate)**: ship the highest-rate V1 variant that passes ALL correctness gates
  (§5.1) and beats its V0-replica by **≥ +10% same-window** (per-shape med-GB/s ratio,
  cross-pass direction-consistent) on **all 3 shapes** (gate/up IQ2_XXS, down IQ2_XS).
  Same-window ratios only; lab absolutes drift ±7% (§1.2/§9).
- **R2 (partial-pass interpretation — recorded pre-data)**: if ≥1 shape passes ≥+10% and
  ≥1 shape fails: run the pre-registered ESIMD v2 probe (answers the ISA question for the
  record), then **ship the passing shapes** (S1 patch covers the winning format) and record
  the failing shape(s) as measured negatives ("close at the sign-trick level" — for IQ2_XS
  the production dot already IS the sign-trick level, so the V0-prodxs measurement IS the
  record). Rationale: §8 gate text + §9 "per-shape reporting is mandatory" + §4.2 negative-
  close clause; blocking passing shapes on a failing one would contradict the per-shape
  contract. The ESIMD probe result feeds the S3 go/no-go either way.
- **R3 (all-3 fail)**: ESIMD-probe decision; if the probe is negative too → **recorded
  negative + close** (a valid deliverable per the dispatch brief; S1/S2 do not fire; the
  ceiling prize stays unclaimed with a measured reason; batch-serving carries the forward
  path per campaign-allover §2.4).
- **R4 (ESIMD probe scope)**: v2 probe = minimal int16/int8 packed mul-add microkernel +
  ISA dump; fires ONLY when R1/R2 leaves ≥1 shape without a passing V1 (conditional arm,
  §4.2). Go/no-go input for S3 only — never a reason to skip a passing S1.
- **R5 (window discipline)**: lab A/B = probe-stamped same-window ratios (expert_ab.sh
  pattern: probe pre/post every pass, drift ≤10% gate, class stamped honestly, never label
  degraded as quiet). E2E (S2) = probe-gated quiet-window-ONLY (sparse_fa_w2_amend.sh
  pattern: poll sha256-1GB ~2-min cadence until 2 consecutive ≤6.2s → QUIET; deadline →
  best STABLE window ≤12s with class stamped honestly; else rc=DEFERRED — a VALID outcome,
  retry later). W0-class control arm (-p 512 -n 128 -r 3; healthy quiet 42-44 t/s, floor
  ≥34.9) paired with the E2E campaign. Same-window A/B only for the verdict.
- **R6 (bitwise contract)**: S1 target = **bitwise-exact** vs pre-patch production (§5.2
  overflow proof: |w|≤43, |x8|≤128, per-row ≤11.3M ≪ 2^31). Gate = 160/160 sha256-identical
  op dumps (F-EP1 pattern) + knob=0 path bitwise == pre-patch + knob=1 path bitwise ==
  pre-patch. Non-bitwise result = FAIL → fix, or explicit ~1e-7-class downgrade WITH the
  delta recorded (§6.4) — never silently tolerated.
- **R7 (MTP-DV sync)**: mandatory same-patch (§4.4); shared inline helper preferred
  (§4.4.1); verify-shape gate §5.3.4 (B>1, both GGML_SYCL_MTP_DV modes) must pass; the
  sync is value-preserving (int exact + fp epilogue order unchanged) so B>1 outputs must be
  bitwise-identical pre vs post patch.
- **R8 (knob)**: `GGML_SYCL_FEP2` env knob, default 1 (F-EP2 on), dispatch-level branch at
  the launch sites (same-binary A/B + instant rollback, legA3 class). knob=0 must reproduce
  pre-patch output bitwise (legacy dot preserved in-tree as the knob-0 path).
- **R9 (energy convention)**: tok/J = t/s / mean pkg W over the arm window (energy2 pkg
  rail, 1 Hz; whole-window mean includes model load — estimate, quiet-campaign convention).
  Recorded, never extrapolated. F-EP1 precedent 2.05→2.10.
- **R10 (F-EP3 piggyback)**: best-effort in S2 (optime re-apply, per-role re-measure of the
  gate-vs-up asymmetry). If the window/time does not permit: recorded NOT-RUN (non-blocking;
  F-EP3 stays open with fresh data).
- **R11 (emergency-lever governance)**: any deletion of shared/other-workstream state gets a
  post-hoc ratification flag in the record (parent ratifies; veto-able).
- **R12 (expectation band, §7.3)**: composite E2E +3-8% t/s expected (44.43 → ~45.7-48.0);
  ceiling case +10-12% (~49-50) requires EXTRA scrutiny (window class + conversion
  arithmetic — F-EP1 conversion was ~50% of lab projection). An E2E outcome ≥+10% is treated
  as a ceiling-case outcome needing audit, not as the expected result. F-EP2 alone does NOT
  cross the 50 band; the exit anchor is not chased here.

## S0 design decisions (lab arms — recorded pre-build)

- **D1 (mapping)**: V0-replica + V1 arms run on the **v2k split-K mapping** (1 quant block
  per thread on production shapes; RS = gather_rs_for(nblk): 8 for gate/up, 2 for down) —
  the mapping carrying the ceiling anchors (v2kraw) and the candidate precedent (v2kv3/v3b),
  so V0-vs-ceiling context is same-window. fp-class context on both mappings remains via the
  existing gatherB1 / gatherB1v2k arms (auto-run per shape).
- **D2 (activation mirror)**: q8_1 activations mirror `quantize_row_q8_1_sycl` /
  `quantize_q8_1_impl` semantics exactly: per-32 amax → d = amax/127 (fp32) →
  qs = round(x/d) (round-half-away = lround, matches sycl::round) → stored ds = fp16-RNE(d)
  consumed as fp32 (production stores sycl::half, the dot promotes to float). amax==0 →
  d=0, qs=0 (production: d=1 used for the quantize divide, stored d=0 — all-zero block).
  Lab f32→f16 uses a proper RNE codec (the lab's existing f32_to_f16 is round-up-on-sticky;
  NOT used for activations).
- **D3 (V0 replica)**: production dot structure verbatim — IQ2_XXS: post-F-EP1 scalar chain
  (uint64 entry load + per-weight shift-extract + int mul + conditional-negate select,
  single accumulator, aux32 >>= 7 sign walk); IQ2_XS: iq_sign_bits + 2× iq_sign_mask +
  XOR two's-complement pack + emulated dp4a (dpct/helper.hpp:1859 shape: per-lane
  sign-extended byte mul-add) + dual accumulators (l<2→sumi1, l≥2→sumi2). Epilogue =
  production's exact fp expression order (XXS: d=(float)d_w*(0.5f+scale)*ds*0.25f; return
  d*sumi. XS: d=(float)d_w*ds*0.25f; return d*((0.5f+ls1)*sumi1+(0.5f+ls2)*sumi2)).
  Lab accumulates per-32-group returns serially (fixed order) — the lab-internal contract;
  production bitwise identity is the S1 160/160 gate, not a lab claim (different lane-xor
  association in production's MMVQ reduce).
- **D4 (V1 arms)**: F-EP2-A codebook dot (§4.1): entry load (kept) + XOR two's-complement
  pack `(g ^ sm) + (sm & 0x01010101)` per uint32 half + int dot4 accumulation. Variants:
  v1a = in-kernel sign spread (iq_sign_mask-class ops, no table); v1b = packed
  sycl::vec<int16_t,4> MAC (compiler-packing bet — ISA-dumped; int16 lane products exact:
  |43×128| = 5504 < 32768); v1c = expanded-sign table `ksigns_exp[128]` (per entry
  {sm_lo, sm_hi}, byte lane 0xFF where the sign bit set — generalized iq_sign_mask
  bits*0xff spread to 8 bits; literal generated from ksigns_iq2xs by
  kernel-lab/tools/gen_ksigns_exp.py + runtime-verified against the computed spread);
  v1d = v1c + dual accumulators (ILP, IQ2_XS precedent). All V1 arms produce the IDENTICAL
  int32 sumi (§5.2 order-free) and share the V0 epilogue expression → bitwise-identical
  outputs (the §5.1.2 gate). On the down shape (IQ2_XS) the V1 candidates are v1c-xs
  (ksigns_exp replaces iq_sign_bits+2×iq_sign_mask — the table IS parity-augmented because
  ksigns_iq2xs[v] = v | (popcount(v)&1)<<7, verified: index 1→129, 2→130, 3→3 per the
  in-tree mtp-dv.cpp comment + quant_tables.inc values) and v1b-xs (packed MAC on the XS
  structure). Arm names: gatherB1v0prodxxs / gatherB1v0prodxs / gatherB1v1a / gatherB1v1b /
  gatherB1v1c / gatherB1v1d (gate/up carry v1a-d; down carries v1b/v1c).
- **D5 (ksigns_exp validity)**: one table serves BOTH formats (verified above): for IQ2_XXS
  the sign walk is (aux32 >> 7l) & 127; for IQ2_XS the sign index is (v >> 9) & 127 with
  production's parity fold already baked into ksigns_iq2xs. Table = 128 × 8 B = 1 KB
  constant (L1-resident; §2.3c).
- **D6 (gates, §5.1)**: (1) exactness — double-accum reference from the SAME packed bytes +
  SAME quantized activations (mini instances full-output; production-shape sampled outputs
  via re-packed expert-0 host bytes, deterministic rng(424242+mb)); (2) bitwise — V0 ≡ v1a
  ≡ v1b ≡ v1c ≡ v1d (and v1b-xs/v1c-xs ≡ v0prodxs) on identical inputs, full outputs on
  mini instances + sampled production shapes; (3) regression — the 16 pre-existing checks
  unchanged (harness runs checks before timing by construction); (4) --dbgK green.
  ksigns_exp literal vs computed-spread runtime CHECK line.

## Evidence index (paths as created)

- S0: kernel-lab/src/gemv_bench.cpp (arms + gates), kernel-lab/tools/gen_ksigns_exp.py,
  scripts/fep2_lab_ab.sh, host OUT=~/arc-infer-campaign/fe_p2_lab_ab_<tag>/ (stack.txt,
  probes.log, per-shape pass CSVs, driver log), ISA dumps (v1b objdump / ocloc IR — best
  effort, honest record if blocked).
- S1: engine-patches-fep2/ (apply script + patch + commit msg + README + op-test),
  host ~/arc-infer-fep2/{control,dumps,logs,ppl}/, gates per §5.3.
- S2: scripts/fep2_e2e_ab.sh (probe-gated), host ~/arc-infer-fep2/e2e/, record in
  results/fe-p2-design/ (FEP2-IMPL-RECORD.md, kernel-fep1 format precedent).

## Decision log (incremental)

- **2026-12-10T21:2xZ (dispatch)**: design read in full; host verified idle (load 0.18,
  df 109G, no llama/bench procs); repo kernel-lab md5-identical to host ~/kernel-lab;
  production sources RE-verified live on 848682f12 (vecdotq.hpp:1541-1648 dots, mtp-dv.cpp
  duplication :262-330, mmvq.cpp _moe adapters :16-27 + launch sites :2869-2881 + non-MoE
  GEMV :445, quantize.hpp q8_1 impl, dpct dp4a emulation helper.hpp:1859-1869,
  ggml-common.h tables :513/:560). Pre-registered rules R1-R12 + design decisions D1-D6
  committed. Host trees: mainline 848682f12 (clean except untracked out.txt), stockpin
  0570c9701.