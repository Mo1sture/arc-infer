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
- **2026-12-10T22:0xZ (S0 build+smoke)**: lab arms + gates built (icx 2026.1.1, RC=0).
  Smoke surfaced 4 defects, all fixed + re-verified: B1 (prod arm ternary swapped — XS
  set ran on XXS shapes; the "PASS" bitwise lines were three copies of one kernel via the
  launcher default branch), B2 (packed v1b missed the hi half; XS packed also wrote sumi1
  unconditionally, breaking the ls1/ls2 split), B3 (both exactness refs dequantized row 0
  vs sampled row r — isolated with a host-only debug program that proved formula+mirror
  CONSISTENT at 2.7e-6 before the fix), B4 (driver preflight single-marker check
  false-failed a healthy device — run_lab-flavored /tmp/sycl_min prints TRIVIAL_KERNEL_OK).
  Post-fix smoke: ALL gates PASS (bitwise mini+prod both formats; exactness max_rel
  1.2e-7..2.9e-6 = fp-epilogue noise class per §5.1.1).
- **2026-12-10T22:11Z (S0 run-1, OUT=~/arc-infer-campaign/fe_p2_lab_ab_20261210)**:
  window QUIET (8 probes 5.29-5.87s, spread 0.58s); correctness 176 CHECK / 0 FAIL;
  same-window ratios vs per-pass V0: gate v1a +37.0/+5.1 v1b +60.7/+30.0 v1c +38.8/+7.4
  v1d +38.2/+8.3 (%); up v1b +67.2/+24.1; down v1b +54.0/+61.2 v1c +24.3/+34.1.
  **V0 baseline drift artifact**: gate V0 med 32.81us(sd 8.4)/25.73us(sd 3.9) = 24.2%
  cross-pass, up 30.1%, down 8.5% — while ALL V1 arms are ±2% stable in both passes.
  Diagnosis (CSV evidence): V0 is the FIRST timed arm, run right after the gate's
  host-side exactness re-pack (~1-3 s) + idle gap => GPU downclock => ramp-contaminated
  med (p1); p2 runs hot. Not window contention (probes stable; V1 stable). Consequence:
  the parser's drift gate marked gate/up NOT-SHIP despite v1b >= +24% vs per-pass V0 on
  BOTH passes on ALL 3 shapes (R1's ratio clause met; the drift clause is window-quality
  control, and the window was clean).
- **D7 (2026-12-10T22:1xZ, pre-rerun)**: (a) GPU warmup burn (~3000 back-to-back V0
  submits, ~100 ms) before each pass's timing block — kills the idle-ramp artifact;
  (b) NEW arm v1e / v1e-xs = expanded-sign table + packed MAC (the complete §4.1
  compression stack: table-swap + XOR-pack + packed-MAC; bitwise-identical by §5.2 —
  verified at the mini+prod gates). Rationale: run-1's winner (packed MAC) is consistently
  the best compression, and table+packed strictly dominates packed+spread in the op
  budget (~14-20 vs ~20-36 ops/8-weight subgroup) — the ship form should be the measured
  best, and the combination was the one untested cell of the §4.1 matrix. Gates
  unchanged (R1-R3); this is the "resolve before deciding" re-run, NOT a gate change.
  ESIMD v2 probe (R4) fires only if the re-run leaves the ratio clause unmet.
- **ISA dump (v1b static companion, NEGATIVE — recorded honestly)**: three routes
  attempted, all blocked by the host toolchain: (1) spir64_gen AOT offload bundle —
  extracted (5240 B, sha in /tmp/isa_temps/bundle.bin) but no SPIR-V magic inside
  (opaque container) and no disassembler present (no spirv-dis/llvm-dis/llvm-objdump);
  (2) JIT cache artifacts — none produced (~/.cache/intel-sycl* absent, no recent
  /tmp artifacts); (3) ocloc — not installed (find /opt/intel: 0 hits). The decisive
  evidence remains the RATE A/B (v1b packed-bet vs v1a emulated-shape, same window) —
  the design's own decision procedure is rate-based (§4.2 "whatever wins the lab A/B
  ships"). If the ship gate ever fails, the ESIMD v2 probe (R4) is the formal ISA
  answer. Artifacts kept: kernel-lab/tools/isa_probe.cpp (compiles clean for
  spir64_gen).
- **2026-12-10T22:18Z (S0 run-2 = VERDICT, OUT=~/arc-infer-campaign/fe_p2_lab_ab_20261210r2;
  evidence: results/fe-p2-design/evidence/s0-lab-ab-r2/ + -r1/)**:
  window QUIET (8 probes 5.27-5.37s, spread 0.10s); correctness 194 CHECK / 0 FAIL;
  V0 drift 0.0%/1.2% (warmup fix effective — V0 med identical across passes).
  **R1 SHIP — all 3 shapes >= +10% both passes vs V0-replica:**
  | shape | V0 GB/s | v1a | v1b | v1c | v1d | v1e |
  |---|---|---|---|---|---|---|
  | gate | 72.8 | +12.7/+21.3 | **+49.2/+48.4 (108.7/108.1)** | +23.9/+26.1 | +24.5/+25.0 | +22.8/+23.4 |
  | up   | 72.8 | +7.1/+21.8  | **+47.7/+48.4 (107.6/108.1)** | +26.7/+27.2 | +25.5/+26.1 | +22.8/+22.8 |
  | down | 94.2/93.1 | — | **+42.0/+42.9 (133.8/133.0)** | +12.3/+16.8 | — | +19.9/+22.5 |
  (ratios p1/p2 vs per-pass V0 med; med-based, same-window). Winner = **v1b (packed
  vec<int16> MAC + in-kernel sign spread)** on ALL shapes, both passes — the
  design's stretch band (+25-45% -> 85-135 gate/up, 110-160 down; §7.1) is met
  (108 gate/up, 133 down = 59.7% roof) => the packed-MAC-exists case is
  empirically confirmed (the ISA dump is blocked but the rate A/B IS the design's
  decision evidence). Residual to the ceiling anchors (v2kraw 141-224 GB/s) = the
  format-inherent unpack cost (§9) — recorded, not chased.
  **Negative recorded (D7's v1e hypothesis)**: table+packed (v1e) is MEASURED SLOWER
  than spread+packed (v1b) — +22.8% vs +48.4% gate, +19.9/+22.5 vs +42.0/+42.9 down,
  consistent across passes/shapes. The op-budget ordering (table strictly fewer ops)
  lost to latency/scheduling (the table load sits on the pack chain's critical path;
  the spread is register-only). Ship form = v1b. This is exactly why §9 mandates
  measurement over budget analysis.
  **Ship decision (R1)**: ship v1b to S1 — IQ2_XXS: entry load + in-kernel sign
  spread + XOR two's-complement pack + packed int16 MAC + production epilogue;
  IQ2_XS: same with the production iq_sign_bits/iq_sign_mask spread kept. ESIMD v2
  probe (R4) does NOT fire (ship gate met). S3 not triggered.
- **D8 (ksigns64 finding)**: the production tree ALREADY contains the expanded-sign
  table in uint64 form — ggml-common.h `ksigns64[128]` (GGML_TABLE block after
  ksigns_iq2xs). Verified 128/128: ksigns64[i] == (spread4(ksigns_iq2xs[i]>>4) << 32)
  | spread4(ksigns_iq2xs[i] & 0xF) == the lab's ksigns_exp literal (host-side
  python check, both trees' tables md5-identical mainline<->stockpin). S1 therefore
  needs NO new table literal — but the shipped v1b form uses in-kernel spread anyway
  (v1e/table measured slower), so ksigns64 stays an in-tree alternative; recorded
  for any future table-swap revisit. Lab keeps its generated ksigns_exp literal
  (runtime-verified equivalent; quant_tables.inc has no ksigns64 block).

## S1 — production patch (applied 2026-12-10 ~22:4xZ, build+chain running)

- **Prephase COMPLETE** (`scripts/fep2_prephase.sh`, host `~/arc-infer-fep2/`):
  ctrl snapshot (build-sycl/bin flat -> `control/`, SHA256SUMS, 342M), pre-dump A
  (test_mmvq_iq2xxs `--sycl-only --dump pre_mmvq`: VERDICT PASS, 80 dumps),
  pre-dump B (test_mtp_dv_fused, canonical item-3 recipe `--sycl-only --no-check
  --dump`, env external: dv1+dv0 rc=0, 400+400 dumps), TBO pre-baseline
  (`-o MUL_MAT_ID,MUL_MAT,ADD_ID`: **3668/3668 PASS, zero FAIL lines** = clean
  parity baseline).
- **Incident (recorded)**: the first pre-dump B attempt (non-canonical
  `--stats-verbose` in-process invocation) hit UR_RESULT_ERROR_DEVICE_LOST
  (error 20) — the item-3-documented intermittent class; device recovered
  (TBO ran 3668 tests clean after; TRIVIAL_KERNEL_OK preflight re-verified).
  The canonical `--no-check` path ran clean first-attempt on retry. No wedge,
  no pci recovery needed.
- **Patch applied**: host tree `~/llama.cpp_mainline` branch `fep2-codebook-dot`
  (base 848682f12 -> **5b2666507**), via `scripts/fep2_apply_patch.py` (8
  anchored edits, count-asserted, dry-run-verified first). Series committed to
  repo: `engine-patches-fep2/0001-sycl-F-EP2-A-codebook-dot.patch` (format-patch,
  20221 B) + README + commit-msg. Files: common.hpp (knob helper
  `ggml_sycl_fep2_enabled`, GGML_SYCL_FEP2 default ON), vecdotq.hpp (fep2_spread4
  + fep2_dot4_packed + the two *_fep2 dot twins; legacy dots untouched = knob-0
  path; production fp epilogues VERBATIM), mmvq.cpp (_moe fep2 adapters +
  launch-site knob branches IQ2_XXS/XS), mtp-dv.cpp (include + B>1 verify sync:
  weight-side pack shared across pairs, per-pair shared dot — value-preserving,
  §4.4.1 shared-helper form).
- **Build**: `fep2_build.sh fep2` detached (llama-bench + llama-perplexity +
  test-backend-ops; done-marker `build-fep2.done`); header patch => full
  consumer recompile (~28 min F-EP1 precedent).
- **Verify chain** (`scripts/fep2_verify_chain.sh`, detached, waits for the
  build marker): S1/S2 post-dumps knob=1/knob=0 -> S3 bitwise 3-way (pre ==
  fep2on == fep2off, sha256 per file, prefix-aware keys) -> S4 MTP-DV sync
  gate (B>1, both DV modes, post vs pre bitwise) -> S5 TBO post-filtered +
  FAIL-line diff vs pre -> S6 PPL (eval_harness + compare vs ppl_sycl.json).
- **Remaining after the chain**: §5.3.5 census (GGML_SCHED_DEBUG=2 decode
  shape — MUL_MAT_ID routed to SYCL = the dispatch-eligibility lesson gate) +
  S2 E2E (`scripts/fep2_e2e_ab.sh`: probe-gated A-B-A + W0 anchor, gates
  controls>=15 t/s + drift<=10% => VERDICT-GRADE, tok/J per the energy
  convention, rc=2 DEFERRED valid; gate logic dry-run-verified against
  synthetic real-format logs).

### S1 chain run-1 results + D9 (MTP-DV gate redesign) — 2026-12-10 ~23:2xZ

- **S3 BITWISE 3-way: PASS** — 80/80 files: `pre_mmvq == post_fep2on ==
  post_fep2off` sha256-identical (the production codebook dot is bitwise-exact
  vs the scalar chains it replaces, BOTH knob states; the core S1 contract).
- **D9 (measured, mid-lane, before any verdict use)**: the MTP-DV **B>1 fused
  path is intrinsically run-to-run non-deterministic** — 240-320 of 400 dump
  files differ between ANY two runs of the SAME binary (pre-patch ctrl 320/400;
  post-patch orig-vs-r2 240/400, r2-vs-r3 296/400; fp accumulation order). The
  pre==post cross-run bitwise gate was therefore ILL-DEFINED (it would fail
  pre-vs-pre too). Evidence preserved in `~/arc-infer-fep2/dumps-determinism/`
  (1600 files, 4 run-prefixes).
- **Device-lost (environmental, patch-independent)**: the G1 check-inclusive
  default path faults with UR_RESULT_ERROR_DEVICE_LOST (rc=134; dmesg: xe
  Tile0 GT0 fault + timed-out job in test_mtp_dv_fus + GPU coredump) — measured
  **4/4 identical failures on BOTH the post-patch lib AND the pre-patch ctrl
  lib** (plus the 22:23Z pre-patch --stats-verbose occurrence) => the
  item-3-documented, parent-reproduced class, NOT a patch effect. The
  `--no-check --sycl-only` fused path runs 400+ instances clean (pre-dumps,
  post-dumps, determinism runs, selection probe — all rc=0). Device recovered
  every time (TRIVIAL_KERNEL_OK preflight; no pci recovery needed).
- **S4 gate redesign (committed before chain run-2)**: 4a-0 SELECTION PROOF
  (hard: `[mtp-dv] node` lines >= 1 — measured **402 lines** post-patch,
  B=2/3/4 realized 1.000-1.385x) + 4a G1 in-process gate device-lost-tolerant
  (retry x2; device-lost => WARN+CONTINUE; explicit FAIL/non-device-lost =>
  abort) + 4b dump comparison noise-floor-calibrated (band 240-320/400
  measured same-day; >360/400 => investigate). The sync claim then carries on:
  selection proof + **S3 transitivity** (the sync uses the SAME shared helpers
  `fep2_spread4`/`fep2_dot4_packed` as the B=1 dot that S3 verified bitwise
  == pre-patch — single source of truth, design §4.4.1) + the 4b band. G1
  semantic gate (NMSE<=1e-08) recorded BLOCKED-environmental; retry on a later
  pass when the check path is stable.
- Chain run-2 relaunched (fresh log; run-1 archived `verify-chain-run1.log`):
  S1-S4 re-run + S5 TBO post + S6 PPL pending.

### S1 chain run-2 COMPLETE + S2 E2E r1 VOID (D10) — 2026-12-11 00:1xZ

- **Chain run-2 COMPLETE (CHAIN DONE 23:52:01Z)**: S1/S2 harness VERDICT PASS
  (both knobs), S3 bitwise 3-way PASS 80/80, S4a-0 selection 402 lines,
  S4a G1 BLOCKED-DEVICE-LOST (warn+continue as designed), S4b PASS within
  band, S5 TBO FAIL-line parity PASS (OK 3670=3670), S6 PPL PASS (rel 0.0003
  vs tol 0.02). Evidence: `evidence/s1-gates/` (chain logs run1+run2, compare
  logs, faillines, census summary, harness logs, device-lost excerpts).
- **§5.3.5 census PASS**: `GGML_SCHED_DEBUG=2 --verbose` (the --verbose
  requirement recorded: GGML_LOG_DEBUG gate, common.cpp:2332 — without it the
  sched dump prints 0 lines): 1200 MUL_MAT_ID lines, ffn_moe_gate/up/down
  (66M IQ2_XXS / 74M IQ2_XS expert tensors) -> **SYCL0**, BOTH knob states,
  build 5b2666507. The dispatch-eligibility lesson gate: path TAKEN + rate
  MEASURED (the E2E carries the rate).
- **D10 (S2 E2E r1 VOID — gate fired correctly)**: campaign r1
  (`evidence/e2e-r1-void/`, host `~/arc-infer-fep2/e2e-r1-void/`) acquired a
  QUIET window (probes 6.15/5.62s consecutive) but the window DEGRADED
  mid-campaign (per-arm probe-post: 5.70 -> 7.79 -> 6.28 -> 6.85 -> **10.41
  (DEGRADED)** -> 6.16). ctrl-3 ran under contention (tg 30.67 vs 39.6/39.8
  for the other controls) => control drift **24.8% > 10% => NOT-VERDICT-GRADE**
  (pre-registered R5 fired as designed — no post-hoc arm surgery; the
  per-arm class-post stamps + probes carry the honest record). W0 anchor
  37.28 t/s (above the 34.9 floor, below the 42-44 healthy class — this
  machine-state's absolute rate ran low; same-window RATIOS remain the
  claim, per the measurement discipline). Directional-only (NOT verdict):
  treat_mean 38.01 vs ctrl_mean 36.67 = +3.6% (noise-dominated; treat arms
  33.84/40.88/39.31). tok/J recorded per the energy convention (1.688-2.215
  tok/J across arms; W_pkg 17.9-21.1 W). r2 relaunched fresh (OUT
  `~/arc-infer-fep2/e2e`, probe-gated wait phase; rc=2 DEFERRED valid).

### D11 — S2 E2E r2 verdict + attribution (FINAL) — 2026-12-11 01:1xZ

- **r2 campaign** (`evidence/e2e-r2/`, host `~/arc-infer-fep2/e2e/`): QUIET
  window acquired (wait-probes 5.66-6.15s consecutive; per-arm probe-post
  5.58-6.86s, no DEGRADED arm). Arms: W0 37.34 / ctrl 40.07, 40.64, 40.05
  (drift **1.5%** — tight) / treat 38.89, 35.40, 39.31. **Gate (pre-registered
  R5): VERDICT-GRADE — ratio −5.9%** (treat_mean 37.87 vs ctrl_mean 40.25).
  treat-2 (35.40, tok/J 1.753 vs 1.94-2.26 others) is the dragging outlier —
  NO post-hoc arm surgery (the r1 lesson); the gate-verified number stands:
  **the E2E A-B-A did NOT demonstrate a composite speedup — it measured
  negative on a verdict-grade window.** Absolute rates ran low machine-state
  (W0 37.3 vs the 42-44 healthy class — same-window ratios remain the claim).
- **Attribution (the sharp question — is the −5.9% the dot's arithmetic?):**
  the same-binary knob A/B (the knob's designed purpose; `scripts/fep2_knob_ab.sh`)
  could NOT resolve it in the available window states: the clean committed run
  (probe 8.78->10.02s DEGRADED, `evidence/e2e-r2/knob-ab.log`) is UNRESOLVED
  (knob=1: 17.52/13.73 vs knob=0: 17.68/13.79 — the arms track each other 1:1,
  window noise dominates); an earlier truncated lane-terminal attempt
  (18.58/18.59 vs 17.31, ~+7% for fep2) suggested the dot is not slower, but
  is not a clean instrument. Binary-level effects (the header patch forces a
  whole-library rebuild; cross-binary A/B on a shared host) are within a few %
  and can dominate. => **the −5.9% is NOT attributable to the dot's
  arithmetic with the instruments available here**; follow-up F1 = a
  verdict-grade same-binary knob A/B in a quiet window (~10 min when the
  window allows — the machine is user-active; no window-shopping beyond the
  two pre-registered campaigns).
- **What holds regardless**: bitwise-exact (S3 80/80 three-way), the full S1
  gate matrix green, census proves the path TAKEN, the lab verdict R1 SHIP
  stands (+42-49% lab gate), and `GGML_SYCL_FEP2=0` is the instant rollback.
  The lab->production conversion question is answered honestly: **not
  demonstrated E2E on this machine state** (F-EP1 precedent converted ~50% of
  lab projection; here the verdict-grade measurement is negative and the
  attribution instrument is window-blocked).
- Host end-state: dumps kept as evidence (880 gate dumps + 1600 determinism
  files + e2e-r1-void/e2e trees; <100M total; cleanup recipe = delete after
  sha-recording, quality-axis precedent). No orphaned processes; df recorded
  in the PR report.
- **PR #71 OPENED** (2026-12-11 01:2xZ, Gitea admin/arc-infer, base master,
  head fe-p2/impl-fep2a @ 4f93cbf+; 73 files; parent verifies + merges — the
  lane does not merge). Branch state = the deliverable: pushed, coherent,
  self-describing (this log + RESULTS.md + the evidence trees).

### D12 — user judgment on r2 + remeasure dispatch (PRE-REGISTERED BEFORE DATA) — 2026-12-11 01:2xZ

- **User judgment**: the r2 window was judged NOT TRULY QUIET — three per-arm
  MARGINAL stamps (probe-post 6.2-6.9s) made the −5.9% verdict-grade suspect
  despite passing the pre-registered gates. **r2 is downgraded to REPORT-ONLY
  pending r3** — the gate arithmetic stands as written (controls 40.07/40.64/
  40.05 drift 1.5% ≥15 ≤10%); the downgrade is a measurement-discipline
  judgment, recorded in place (RESULTS.md §5 annotated, never rewritten).
  Parent probes 01:26-01:29Z: 5.72/5.99/5.95s — 3 consecutive ≤6.2 = a QUIET
  window live at dispatch. Lane re-verifies with its OWN probes (stamps, not
  the parent's) before launch.
- **Remeasure dispatched, tightened discipline, PRE-REGISTERED before any
  data arrives** (the R1-R12 ceremony):
  - **F1 FIRST** — verdict-grade SAME-BINARY knob A/B (`scripts/fep2_knob_ab.sh`
    r3 form): one binary (post-patch 5b2666507), `GGML_SYCL_FEP2=1` vs `=0`,
    interleaved 3 pairs (6 arms), r=3, per-arm probe pre+post. Acquisition =
    2 consecutive ≤6.2s (QUIET), deadline 20 min else DEFER rc=2.
    **VERDICT-GRADE-F1 iff** every arm probe-post ≤6.2s (zero MARGINAL
    tolerated) AND the knob1−knob0 delta direction is consistent across all 3
    pairs. Violating arm → re-run ONCE (its own probe gates the re-run); else
    UNRESOLVED honest stamp. Isolates the dot's runtime effect from the
    cross-binary rebuild confound (D11).
  - **THEN E2E r3** (`scripts/fep2_e2e_ab.sh` tightened): acquisition unchanged
    (2 consecutive ≤6.2s; WAIT_MINUTES=45 for this campaign). Verdict-grade
    ADDITIONALLY requires **EVERY arm (W0 + all ctrl/treat, per-arm probe-post)
    ≤6.2s — zero MARGINAL arms in a verdict**. An arm exceeding the band →
    re-run that arm ONCE (both samples on record; the re-run REPLACES the
    original for gate computation — pre-registered replacement, not surgery;
    max 2 re-runs total); re-run also violating OR window lost at re-run →
    ARM-BAND violation stands → gate stamps NOT-VERDICT-GRADE-ARM-BAND with
    rc=3 (DEFER semantics). Existing gates (controls ≥15 t/s, drift ≤10%)
    unchanged. ARM_TIMEOUT=300 for this campaign. The r1 VOID pattern is the
    precedent: gates fire, no arm surgery, no post-hoc stamping.
  - **Time-box + defer**: bounded deadlines (acquisition 45 min; arms ≤300s;
    ≤2 re-runs); window lost mid-campaign or never re-acquired → best-STABLE
    honest stamp or DEFERRED rc — recorded, not chased. **This is the ONE
    pre-registered remeasure campaign** (no window-shopping beyond it).
- Lane remains sole host-GPU owner (cap=2, no sibling lanes). Host end-state
  hygiene as before (no orphaned procs, evidence kept, cleanup recipe
  recorded, df checked).
- **Piggyback CANCELLATION (user ruling ~01:5xZ, supersedes the baseline
  steer)**: the new-era baseline runs INDEPENDENTLY as its own sibling lane —
  this lane drops it entirely (no run_baseline.sh suite, no
  results/2026-12-11-new-era-baseline record here). The prepared baseline
  branch `baseline/new-era-20261211` (launcher `scripts/newera_baseline.sh` +
  record skeleton, pushed 2026-12-11 ~01:47Z off master 5aae12d) is left in
  place as a head start / reference for the sibling — NOT deleted (shared
  state; ratification-governed). Coordination: the sibling's probe-bursts and
  short GPU arms may contend — this lane's per-arm stamps + pre-registered
  rules handle contamination (elevated class-post => arm re-run or campaign
  DEFER); a quick ps check for sibling bench procs before launching an arm is
  courtesy, not a gate. Mission unchanged: F1 + r3 verdict, tightened
  all-arms-QUIET discipline, r2 downgrade annotation.
- **F1 RESULT (2026-12-11 01:50-01:55Z): rc=3 UNRESOLVED (ARM-BAND)** — the
  window oscillated around the 6.2s boundary throughout (wait-acquired QUIET
  ~01:52Z; per-arm probe-post 5.62-6.94s, arms alternating QUIET/MARGINAL).
  Pre-registered re-run fired for the first violator (k1-p1 6.94s MARGINAL ->
  k1-p1-b2 5.64s QUIET 39.46, replacement applied); budget max-1 exhausted ->
  k0-p1 (6.51 MARGINAL, 35.07) and k1-p2 (6.59 MARGINAL, 32.55) violations
  STAND => VERDICT-GRADE-F1 requires all-arms-QUIET => **UNRESOLVED rc=3**
  (honest, per pre-registration — no post-hoc stamping). DIRECTIONAL data
  (NOT verdict): pair deltas k1-k0 = +4.39 (+12.5%) / −7.62 (−19.0%) / +1.38
  (+3.3%) — direction INCONSISTENT across pairs; the window never held.
  NEW-ERA absolute rates 32.55-43.70 t/s (k0-p3 42.32 = the old healthy class
  42-44 — the affinity restructure is visibly effective; absolutes are
  new-era, not comparable to old-era per the D12 era-boundary rule). Evidence:
  `evidence/f1-knob-ab-r3/` (probes/arms/arm_index/progress; host
  `~/arc-infer-fep2/knob-ab-r3/`).
- **r3 dispatched** (post-F1, same window regime): pre-registered env
  WAIT_MINUTES=45, ARM_TIMEOUT=300, MIRRORS=2, REPS=3, R3_TIGHT=1, OUT
  `~/arc-infer-fep2/e2e-r3` — verdict-grade requires EVERY arm probe-post
  ≤6.2s (zero MARGINAL); violator re-run max-2 with pre-registered
  replacement; violations standing => NOT-VERDICT-GRADE-ARM-BAND rc=3.
  Sibling-baseline-lane courtesy ps-check done pre-launch (no bench procs).
- **r3 RESULT (2026-12-11 02:0x-02:1xZ): NOT-VERDICT-GRADE rc=3 (DEFER
  semantics) — DOUBLE gate failure.** The window never held QUIET during the
  campaign (wait-acquired ~02:01Z; probes 6.4-7.5s MARGINAL throughout;
  W0 36.56; arms 26.43-31.36 t/s). Gates: controls 28.56/26.43/30.92 drift
  **15.7% > 10%** (the conventional gate ALSO fails) + **arm-band: ALL 7
  final arms MARGINAL** — pre-registered re-runs fired for w0-ctrl (-> 6.96
  MARGINAL) and ctrl-1 (-> 6.92 MARGINAL, replacement applied), budget max-2
  exhausted, 5 violations stand => NOT-VERDICT-GRADE-ARM-BAND rc=3.
  Directional (NOT verdict): treat_mean 30.50 vs ctrl_mean 28.64 = **+6.5% —
  OPPOSITE sign to r2's −5.9%** (noise-dominated both). tok/J 1.49-1.73
  (W_pkg 17.4-22.0 W; new-era absolutes). Evidence: `evidence/e2e-r3/`.
  Machine state: the sibling baseline lane may have been active (courtesy
  ps-check clear at launch; probes never quiet — stamped as measured, no
  attribution claimed).
- **Remeasure net (D12 close)**: F1 UNRESOLVED rc=3 + r3 NOT-VERDICT-GRADE
  rc=3 + r2 downgraded REPORT-ONLY => **the E2E effect is below the noise
  floor of the available new-era windows; verdict AND attribution are both
  window-blocked**, honestly recorded per the pre-registered rc=3/DEFER
  semantics (they exist for exactly this). F1 retry + a future verdict-grade
  E2E on a sustained QUIET window stay open (§6 F1). No window-shopping
  beyond the pre-registered campaigns (the D12 cap held: one F1 + one r3).
- **ERA BOUNDARY note (user infra update, boundary pinned 2026-12-11
  ~01:25:14Z)**: the host REBOOTED at ~01:25:14Z with the user's KVM-host
  affinity restructure applied (3 of 4 host cores now pinned EXCLUSIVELY to
  this VM / the 5.45 guest; 1 core remains with other VMs — uptime showed
  11 min at 01:36:24Z). The host is still shared but the VM now has dedicated
  cores. Probe bands and the pre-registered rules are UNCHANGED; machine
  state differs from every prior era => absolute rates (t/s, tok/J, W0
  anchors) are NOT comparable across the boundary — same-window ratios remain
  the claim, exactly as before. The parent's 01:26-01:29Z probes (5.72/5.99/
  5.95) were POST-reboot (1-4 min into boot) — early NEW-era data points, not
  pre-restructure; only THIS lane's stamps are authoritative for F1/r3 (this
  lane's first post-reboot probes read 6.51/6.87/6.95s = MARGINAL at
  01:36Z — probe-decides, no adjustment). The old-era instrument record is
  the prior knob-ab.log (D11, probes 8.78/10.02 — pre-reboot); everything
  written from now on is new-era. Everything on disk persisted (repo,
  evidence trees, build dirs, scripts — the reboot destroyed no lane state;
  no running procs existed at reboot time). The restructure makes the
  all-arms-QUIET discipline MORE attainable (the user's intent) — do NOT
  loosen it; stamp what is measured, honestly. No gate/band/rule retuning
  mid-campaign.

### Adoption amendment (parent-side, 2026-12-11 02:51-03:0xZ — user decision (b))

- Merged PR #71 with the kernel opt-in: artifact patch + host tree default
  flipped 1→0 (GGML_SYCL_FEP2 env reader, common.hpp); host `fep2-codebook-dot`
  amended 5b2666507 → b2f3b8b0 (1-line diff, verified by before/after grep +
  diff --stat ±1/±1); format-patch regenerated, re-landed as
  engine-patches-fep2/0001-*.patch (file diff vs old = header sha + index
  hashes + the one default line only). Both knob states bitwise-verified in
  S1 → flip carries no correctness risk; evidence forms unchanged (gates ran
  on explicit env states over 5b2666507). Adoption hold recorded in
  RESULTS.md §7: default ON only on a verdict-grade F1/E2E positive in a
  sustained quiet window.
- Context stamped at merge: user directed the chunker workstream off 5.45
  (~02:2xZ); parent host audit identified the non-arc-infer "archgate"
  workstream footprints on the host (run.<pid> dirs @ 00:44/00:57/01:21Z —
  protected-ELF gate jobs, make/bash/curl .prot + Wine prefixes + Redis
  state; nothing post-reboot; no resident unit). The 00:44Z run overlaps
  r2's MARGINAL arms (00:43-00:47Z) = contention suspect for the user's
  r2 window judgment; three-way attribution (sibling/archgate/neighbor) is
  chartered to the baseline lane, which is running.

### D13 — F1-RETRY pre-registration (user green-lit ~04:1xZ; BEFORE any data) — 2026-12-11

- **Charter**: PLAN.md 03:5xZ entry + RESULTS.md §7 adoption-hold semantics —
  the verdict-grade same-binary knob A/B that D12 chartered but the window
  states blocked (F1-r3 UNRESOLVED rc=3: the window oscillated around the
  6.2s bar). The adoption hold releases ONLY on a verdict-grade F1 positive
  in a sustained quiet window (§7: parent/user decides the default flip —
  this lane reports, does not decide). Charter evidence: the baseline lane
  (PR #72, results/2026-12-11-new-era-baseline/) characterized the new-era
  idle band as BOUNDED 5.53-7.46s with ZERO plateaus (honest idle floor
  6.5-7.5s = host-neighbor/KVM residual tax +0.8-1.2s above the old 6.2s
  bar); dips DO occur and DO sustain multi-arm runs (3 dips in 23 wait-
  probes ≈ 46 min; F1-r3's own 4 QUIET arms at 5.62-5.71s). The bar STAYS
  at 6.2s (cross-era comparability); acquisition is now DIP-HUNTING; the
  clean pair +3.3% (n=1) finally gets its verdict-grade test.
- **Instruments unaffected by the §7 adoption amendment** (default 1→0, host
  tree fep2-codebook-dot amended 5b2666507 → b2f3b8b0d): explicit env states
  dominate the default; both knob states bitwise-verified (S3 80/80); NO
  rebuild — the existing build-sycl binaries remain valid (verified 03:12Z:
  tree at b2f3b8b0d, branch fep2-codebook-dot, 0 llama/bench procs, probe
  7.68s = idle-floor band).
- **Rules (D12 carried + charter deltas)**:
  * Campaign: `scripts/fep2_knob_ab.sh` D13 form — 3 interleaved pairs
    (k1/k0 ×3), r=3, per-arm probe pre+post, OUT=`~/arc-infer-fep2/f1-retry/`
    (NEW subdir; r3 evidence never clobbered — OUT-override convention).
  * Acquisition (DIP-HUNTING): 2 consecutive probes ≤6.2s as always;
    bounded wait horizon **90 min**. RATIONALE (pre-registered): baseline
    observed 3 dips/46 min => dip recurrence ~1/15 min; a verdict-grade run
    needs a dip sustaining ~8-10 min (6 arms × 60-75s + probes + up to 6
    per-violator re-runs); 90 min = the top of the dispatch's defensible
    60-90 band — maximizes the chance of catching a sustaining dip while
    staying bounded. NO window-shopping beyond this one campaign; no dip
    sustained within the horizon => honest DEFER rc=2.
  * VERDICT-GRADE-F1 iff EVERY arm probe-post ≤6.2s (zero MARGINAL) AND the
    knob1−knob0 delta direction is consistent across all 3 pairs; else
    UNRESOLVED rc=3 (D12 semantics).
  * DELTA from D12 (recorded): re-run budget = max 1 PER VIOLATOR (charter
    wording; D12 was max-1 total) — each violating arm gets its own single
    re-run (label -b2, pre-registered replacement, both samples on record,
    violator list snapshotted before re-runs append — no chaining).
  * NEW — **archgate co-tenant watch** (dispatch requirement; archgate
    RE-EMERGED post-reboot — baseline forensics 02:50Z saw run.1005720 +
    newer run.* dirs; detection template = the baseline's watcher log +
    forensics file): before each arm + during waits, check (a) gate procs
    (make/bash/curl .prot bracket patterns), (b) ~/.archgate/run.* dir mtimes
    (fresh ≤10 min = active; older = residual). Stamp EVERY arm
    `archgate_active=yes/no` + detection evidence. Overlap does NOT auto-void
    an arm (the per-arm QUIET bar decides) — it must be VISIBLE (contamination
    attribution stays possible).
    **(CORRECTED 2026-12-11 03:19Z — parent host check, read-only: the
    "archgate RE-EMERGED post-reboot" premise was a BASELINE-WATCHER MISFLAG.
    Evidence: run.1005720/'s contents (bash.prot, curl.prot, dump.rdb) are ALL
    DATED DEC 8 07:28-29 — a 3-day-old directory, not a new run; the newest
    actual run dir is run.3705891 @ 01:21Z tonight (pre-reboot); ZERO run dirs
    post-reboot; zero gate processes; zero live ssh sessions. The chunker
    workstream independently confirmed zero chunker-family activity (their
    suspension holds). CONSEQUENCES: the watch is KEPT as cheap empirical
    insurance — it is mtime-freshness-based, so it correctly stamps
    archgate=no on the Dec-8 residual dirs (this lane's live watcher output:
    archgate=no at 03:21-03:25Z — cited as the post-correction empirical
    layer); a NEW run.<pid> dir with a tonight/post-reboot timestamp WOULD be
    stamped as a genuine re-emergence (that would be real). The baseline
    record's 00:44:40Z r2 co-tenancy finding STANDS (dir-mtime based,
    independent of the misflag). Bounded amend-in-place per the W2/graph-claim
    precedent — annotate, never rewrite.)**
- **Verdict implications (report, don't decide)**: verdict-grade F1 POSITIVE
  unlocks the adoption decision per §7 (parent/user flips the default);
  NEGATIVE/UNRESOLVED/DEFER keeps the hold (recorded honestly either way).
- Evidence conventions: D12 (host tree kept; committed evidence copy;
  cleanup recipe recorded).
- **F1-RETRY RESULT (2026-12-11 03:16-04:48Z): DEFERRED rc=2 — honest
  pre-registered close; the adoption hold STANDS (§7)**. The 90-min
  dip-hunting horizon was consumed in full: **81 wait-probes, 0 dips** (no
  reading ≤6.2s — floor 6.95-8.58s across the 63 archgate-absent
  wait-probes, above the baseline lane's 5.53-7.46s idle band (the retry
  window ran busier — co-tenant activity was observed in-window); co-tenant-
  present probes (n=18) spanned 7.22-10.77s incl. one DEGRADED at
  03:48:48Z inside run.3801355's window. Parent merge-verification 05:0xZ:
  prose range corrected from the initial 7.06-8.53s claim to the exact
  committed-raw values; operative facts (81 probes, 0 dips, deadline
  arithmetic, stamps) verified exact. The host was in a no-dip state
  throughout the hunt). DEFER stamped 04:48:27Z per D13: "no sustaining dip within the
  90min horizon; probes=81 dips=0". NO arms ran (acquisition never fired —
  arm_index.csv is header-only, by design). Contrast: the baseline lane saw
  3 dips in 23 wait-probes (its window) — dips are stochastic; this hunt
  landed in a no-dip regime. Deadline met exactly as pre-registered (no
  window-shopping: one campaign, bounded horizon, honest DEFER).
- **archgate genuine re-emergence (the correction's "would be real" case
  FIRED)**: the D13 watcher stamped **2 genuine post-reboot run dirs** —
  run.3801355 (contents dated tonight 03:45-03:46Z: bash/curl/git.prot +
  dump.rdb; detected fresh 03:51-03:52Z; the gate job finished before the
  03:52Z forensics check) and run.3823372 (fresh 04:10-04:11Z) — the FIRST
  genuine archgate activity post-reboot (the 03:19Z correction's misflag was
  about run.1005720 = Dec 8; these are current-boot pid-class dirs,
  tonight-dated). Stamp transitions visible in probes.log (no ->
  yes(fresh_run_dirs) -> no -> yes -> no); per the D13 rule the stamps are
  VISIBLE insurance — the per-arm QUIET bar decides (no arms ran, so no arm
  was affected). The gate jobs did not move the sha-probe floor materially
  (absent-co-tenant probes 6.95-8.58s; co-tenant-present probes elevated to
  7.22-10.77s incl. one DEGRADED — visible and stamped, no dip prospects
  created or destroyed in either regime; parent merge-verification recompute).
- **Verdict implications (report, don't decide — §7)**: DEFER keeps the
  adoption hold (default stays OFF, host tree b2f3b8b0d). The hold releases
  only on a verdict-grade F1/E2E positive in a sustained quiet window —
  retry remains open (the instrument is ready; the window regime is the
  blocker). Evidence: `evidence/f1-retry/` (probes.log = the full 81-probe
  series + archgate stamps; progress.log; f1.done=2; arm_index.csv
  header-only; launch log). Cleanup recipe: host `~/arc-infer-fep2/f1-retry/`
  + `~/arc-infer-fep2/logs/f1-retry-launch.log` kept (small; delete after
  sha-recording per the quality-axis precedent).

### D14 — F1-retry-r2 PRE-REGISTRATION (opportunity dispatch ~05:3xZ; BEFORE any data) — 2026-12-11

- **Context (regime change)**: the user SUSPENDED the other KVM VMs (~05:2xZ)
  — the baseline's 6.5-8.5s "idle floor" was NEIGHBOR-VM tax, suspendable,
  not inherent KVM overhead. Parent idle probes 05:33-05:35Z: 5.37/5.39/5.80
  (3 consecutive ≤6.2 = QUIET by the band). The D13 hunt (03:16-04:48Z) saw
  0 dips because that regime was busier; the floor is now BELOW the bar —
  but the window is OPPORTUNISTIC (the suspension may be lifted).
- **Rules (D12/D13 UNCHANGED + r2 layers)**: D13-form instrument (3
  interleaved pairs r=3, per-arm probes pre+post, max-1 re-run per violator
  with -b2 replacement + snapshot, VERDICT-GRADE-F1 iff all-arms-QUIET +
  direction-consistent, else UNRESOLVED rc=3 / DEFER rc=2; 6.2s bar KEPT).
  NEW layers:
  * **SIBLING PROTOCOL (D14)**: the W4/W5 batch-serving lane is ACTIVE
    (sparse_fa_batch_serving.sh; may run llama-server/llama-bench arms for
    hours). Before every acquisition attempt + every arm launch: ps-check
    [s]parse_fa_batch|[l]lama-server|[l]lama-bench — if active, wait and
    retry. Stamp EVERY arm (and every wait-probe) sibling_active=yes/no +
    evidence (parallel to the archgate stamps; arm_index.csv gains a sibling
    column). Overlap is recorded, NOT auto-voiding — the 6.2 bar + class
    stamps decide (as D13 archgate). Acquisition = my own 2-consecutive
    ≤6.2 WITH sibling clear at both points (a sibling interruption RESETS
    the consecutive count — a clean opportunity requires a clean pair); a
    final sibling re-check gates the launch itself.
  * **OPPORTUNISTIC TIME-BOX (D14)**: bounded hunt cap **50 min** (mid of
    the dispatch's defensible 45-60 band). Rationale: suspension transience
    — the window is live NOW and may be lifted any moment; the cap bounds
    the hunt if the sibling lane or the window state blocks a clean
    opportunity; acquisition fires at the FIRST clean opportunity (no
    window-shopping). No clean opportunity within the cap => honest DEFER
    (the hunt evidence is the record).
  * Observed at dispatch (05:41Z, lane's own stamps): sibling census ACTIVE
    (sparse_fa_batch_serving.sh census, pids 48001/50310, load 2.42) + lane
    probes 6.68/6.65/7.60 MARGINAL — NO clean opportunity at dispatch; the
    hunt waits for one (sibling clear + 2-consecutive ≤6.2). The suspension
    is still in effect per the dispatch (the floor-drop is real but the
    sibling lane's own activity is the current contention source).
- Verdict implications (report, don't decide — §7): verdict-grade F1 POSITIVE
  releases the adoption hold (parent/user decides the default flip);
  NEGATIVE/UNRESOLVED/DEFER keeps the hold, recorded honestly.
- OUT=~/arc-infer-fep2/f1-retry-r2/ (NEW subdir; r3 + f1-retry evidence never
  clobbered — OUT-override convention). Work-style mandate: skeleton commit
  first, records grow in many small commits (pushed commits are recoverable,
  lost sessions are not).
- **F1-RETRY-R2 RESULT (2026-12-11 05:46-05:52Z): VERDICT-GRADE-F1 rc=0 —
  attribution RESOLVED: KNOB0 (legacy dot) FASTER, mean -2.76 t/s (-6.3%),
  direction consistent across all 3 pairs.** The clean opportunity arrived
  4 min after dispatch (acquisition 05:46:22Z: 2-consecutive ≤6.2 + sibling
  clear; dips=2/2, sib_waits=0 — the suspension was in effect AND the sibling
  census had cleared): the floor-drop is REAL and documented by this lane's
  own probes (acquisition + arm probe-post 5.29-5.58s = BELOW the old 6.2
  bar — the baseline's 6.5-8.5s "idle floor" was indeed neighbor-VM tax,
  suspendable). Arms (final set, ALL QUIET): k1-p1 43.67 / k0-p1 44.18 /
  k1-p2 43.47 / k0-p2-b2 43.92 (re-run replacement — the original k0-p2 hit
  7.73 MARGINAL when sibling pid 51868 appeared mid-arm; the pre-registered
  re-run cleared it to 43.92 QUIET) / k1-p3 36.32 / k0-p3 43.65. Pair deltas:
  -1.2% / -1.0% / -16.8% — ALL knob0-faster (direction consistent).
- **Caveats (recorded, not laundered)**: (a) k1-p3's 36.32 (pair3's -16.8%)
  ran with sibling co-tenancy (stamp yes/yes, pid 51868) + probe-pre 6.98
  MARGINAL (post 5.42 QUIET = valid per the bar — the POST class decides) —
  the sibling overlap likely depressed that k1 arm; pairs 1-2 alone are
  -1.2%/-1.0% (direction IDENTICAL — knob0 faster either way; the
  pre-registered verdict uses all 3 pairs: mean -6.3%). (b) The late campaign
  (k0-p2 post / k1-p3 / k0-p3 / k0-p2-b2) overlapped sibling pid 51868
  (W4/W5 lane) — stamped, recorded, NOT auto-voiding (D14 rule: the 6.2 bar
  + class stamps decide). (c) archgate: no/no on every arm (the D13 watch
  stayed clean through the campaign).
- **Convergence (the attribution question, answered)**: the verdict-grade
  same-binary test (-6.3% mean, direction consistent) CONVERGES with r2's
  cross-binary E2E (-5.9%, report-only per the user's window judgment) — the
  fep2 dot is GENUINELY slightly slower in the production decode-graph
  context (not a cross-binary rebuild confound — D11's question resolved).
  The S0 lab verdict (+42-49% isolated-kernel) does NOT convert: in-graph the
  packed-MAC kernel loses ~1-17% per pair (mean -6.3%). The lab measured the
  kernel in isolation (dedicated warmup, back-to-back submits); production
  runs it interleaved with other ops at different occupancy/scheduling — the
  lab->production conversion here is not just reduced, it INVERTS.
- **Verdict implications (§7 — report, don't decide)**: verdict-grade
  NEGATIVE => the adoption hold STANDS (the default stays OFF — already the
  case per the §7 amendment b2f3b8b0d). The +3-8% band stays unrealized —
  now with a verdict-grade measurement of WHY (the dot is slower in production
  context, direction-consistent). Any future reversal would need a new
  verdict-grade positive (the instrument is proven; the regime was the blocker
  for D13, and it delivered a definitive negative).
- Evidence: `evidence/f1-retry-r2/` (probes.log = the full hunt + arm series
  with sibling/archgate stamps; progress.log; f1.done=0; arm_index.csv with
  the sibling column; arms.log; launch log with the verdict printout).
  Cleanup: host `~/arc-infer-fep2/f1-retry-r2/` + launch log kept (small;
  delete after sha-recording per the quality-axis precedent).
