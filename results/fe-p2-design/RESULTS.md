# fe-p2-design — F-EP2-A int8 codebook dot for the MoE expert-role GEMV (implementation + verdict)

**Workstream**: F-EP2 = the production-integration step of the arc-infer kernel
workstream (Battlemage XMX engine, Intel Arc Pro B50 in a KVM guest). Carries
the design of record (`results/fe-p2-design/README.md`, PR #62) from design to
a shipped patch: the S0 lab A/B verdict, the S1 production minimal patch
(vecdotq.hpp codebook dot + mtp-dv.cpp sync + `GGML_SYCL_FEP2` knob), the S1
gate matrix, and the S2 verdict-grade E2E tg128 A-B-A on UD-IQ2_XXS.
**Branch**: `fe-p2/impl-fep2a` (off master `6103af3`).
**Host tree**: `~/llama.cpp_mainline` branch `fep2-codebook-dot` @ `5b2666507`
(base `848682f12`; series = `engine-patches-fep2/0001-*.patch`).
**Date**: 2026-12-10/11 · **Host**: ubuntuai@gpu-host (B50 KVM guest).

Status legend (kernel-expert-path convention): MEASURED = tool-backed number
with a committed evidence file · DERIVED = arithmetic from MEASURED inputs ·
UNMEASURED/DEFERRED = marked as such, never papered over.

> **STATE: COMPLETE (2026-12-11, remeasure closed) — S0 R1 SHIP verdict + S1
> bitwise-exact patch + full gate matrix green; S2 E2E: r1 void (drift gate),
> r2 −5.9% DOWNGRADED TO REPORT-ONLY (user judgment: window not-truly-quiet),
> F1 knob A/B UNRESOLVED (rc=3 — window oscillated around the band), r3
> NOT-VERDICT-GRADE (rc=3 — drift 15.7% + all-arms MARGINAL) => the E2E effect
> is BELOW THE NOISE FLOOR of the available windows; verdict + attribution
> both window-blocked, honestly recorded (the pre-registered rc=3/DEFER
> semantics exist for exactly this). §5 carries the stamps; §6 the follow-ups
> (F1 retry stays open).**

---

## 0. Plain-English summary (user-facing)

**What was asked:** the lab proved a faster way to do the MoE "expert"
multiply-accumulate at decode time (+42-49% on the three expert shapes,
measured same-window against the exact production kernel shape). Put that
form into the production engine with the same correctness bar F-EP1 set —
bit-for-bit identical outputs — and measure whether the real model gets
faster (verdict-grade quiet-window A-B-A).

**What was done:**
1. **S0 — lab A/B verdict (R1 SHIP, variant v1b).** A probe-stamped 2-pass
   A/B in the kernel lab, production-shape gates + V0-replica anchor:
   **v1b (packed `vec<int16>` MAC + in-kernel sign spread) wins all 3 expert
   shapes, both passes: +49.2/+48.4% (gate), +47.7/+48.4% (up),
   +42.0/+42.9% (down)** over the V0-replica — the design's stretch band met
   => the packed-MAC-exists case is empirically confirmed (the lab A/B IS the
   design's decision evidence, §4.2; the static ISA dump is blocked on the
   host toolchain — recorded negative). Evidence:
   `evidence/s0-lab-ab-r1|r2/` (QUIET window, probes 5.27-5.37s, 194 CHECK
   / 0 FAIL, V0 drift 0.0-1.2%). Negative recorded: the table-swap variant
   (v1e) measured SLOWER than spread+packed (op-budget ordering lost to
   latency) — ship form = v1b, exactly why §9 mandates measurement.
2. **S1 — production minimal patch (one logical change, 4 files).** The v1b
   form: grid-entry load (kept from F-EP1) + in-kernel sign spread
   (`fep2_spread4`) + XOR two's-complement pack + packed int16 MAC
   (`fep2_dot4_packed`) + the production fp epilogue VERBATIM, as
   `vec_dot_iq2_{xxs,xs}_q8_1_fep2` twins next to the untouched legacy dots
   (= the knob-0 path); `_moe` adapters + launch-site branches (IQ2_XXS/XS)
   selected by `GGML_SYCL_FEP2` (default ON, `=0` instant rollback,
   same-binary A/B); the MTP-DV B>1 verify kernel synced to the SAME shared
   helpers (single source of truth, §4.4.1 — value-preserving, so B>1 never
   diverges under either knob state). No CMake change, no new table (the
   in-kernel spread measured faster than any table form — D7/D8).
3. **Bitwise-exact, proven not claimed:** 80/80 production-shape output files
   sha256-identical three-way (`pre == post_knob1 == post_knob0`). The
   arithmetic is exact by construction (§5.2 overflow proof: codebook
   {±8,±25,±43} verified from the verbatim tables; |43×128| = 5504 < 32768
   int16-lane exact; per-row |sumi| << 2^31 int-exact + order-free; the fp
   epilogue expression is byte-identical).
4. **Correctness (S1 gate matrix, all recorded):** op-harness VERDICT PASS
   both knob states; TBO `-o MUL_MAT_ID,MUL_MAT,ADD_ID` 3668/3668 pre, FAIL-
   line parity post (OK counts 3670 = 3670); PPL 1.1033 vs 1.1030 reference
   (rel delta 0.0003, tol 0.02 — 66× margin); §5.3.5 census PASS (1200
   MUL_MAT_ID expert-node lines, ffn_moe_gate/up/down → SYCL0, BOTH knob
   states, on the patched binary — the dispatch-eligibility lesson gate: the
   path is TAKEN; the rate is MEASURED by §5).
5. **The MTP-DV sync gate needed redesign after measurement (D9)** — the B>1
   fused path is INTRINSICALLY run-to-run non-deterministic (240-320 of 400
   dump files differ between ANY two runs of the SAME binary, pre- AND
   post-patch — fp accumulation order), so a cross-run bitwise gate is
   ill-defined. Resolution: selection proof (402 `[mtp-dv] node` lines — the
   fused kernel dispatches B=2/3/4) + transitivity (the sync uses the same
   helpers as the B=1 dot that the bitwise gate verified) + noise-floor
   calibration (pre-vs-post sits inside the intrinsic band). The G1 semantic
   gate (NMSE≤1e-08) is BLOCKED by the item-3-documented environmental
   device-lost class — measured 4/4 identical failures on BOTH the post-patch
   AND the pre-patch ctrl libs (patch-independent; dmesg xe timed-out job +
   coredump; device recovered every time) — recorded, retry on a later pass.

**The product number — §5:** see the E2E section for the final stamp
(VERDICT-GRADE / caveat / DEFERRED). Expectation band (design §7.3, honest):
composite +3-8% t/s (44.43 -> ~45.7-48.0), ceiling +10-12%; F-EP1's precedent
conversion was ~50% of lab projection. F-EP2 alone does NOT cross the 50 band.

---

## 1. S0 — lab A/B verdict (MEASURED)

- Driver: `scripts/fep2_lab_ab.sh` (probe-stamped 2-pass, pre-registered
  ship-gate parser). Lab source: `kernel-lab/src/gemv_bench.cpp` (F-EP2 arms
  v0-replica + v1a-e, bitwise mini+prod gates both formats, q8_1-mirror
  activation per D2/D3, D7 warmup burn).
- **Run-2 verdict** (`evidence/s0-lab-ab-r2/`): window QUIET (probes
  5.27-5.37s, spread 0.10s), 194 CHECK / 0 FAIL, V0-replica drift 0.0%/1.2%
  (D7 burn eliminated the run-1 ramp artifact — run-1 recorded superseded,
  `evidence/s0-lab-ab-r1/`).

  | shape | V0-replica GB/s | v1a | **v1b (SHIP)** | v1c | v1d | v1e |
  |---|---|---|---|---|---|---|
  | gate | 72.8 | +12.7/+21.3 | **+49.2/+48.4 (108.7/108.1)** | +23.9/+26.1 | +24.5/+25.0 | +22.8/+23.4 |
  | up   | 72.8 | +7.1/+21.8  | **+47.7/+48.4 (107.6/108.1)** | +26.7/+27.2 | +25.5/+26.1 | +22.8/+22.8 |
  | down | 94.2/93.1 | — | **+42.0/+42.9 (133.8/133.0)** | +12.3/+16.8 | — | +19.9/+22.5 |

  (ratios p1/p2 vs per-pass V0 med; down role 133 GB/s = 59.7% of the 224
  GB/s roofline; residual to the ceiling anchors = format-inherent unpack
  cost, §9 — recorded, not chased.)
- **R1 ship gate MET** (≥+10% same-window, all 3 shapes, both passes, drift
  ≤10%, correctness PASS) => ship v1b to S1; ESIMD v2 probe (R4) does not
  fire; S3 not triggered.
- Negatives recorded: v1e (table+packed) slower than v1b (spread+packed) —
  the table load sits on the pack chain's critical path; the static ISA dump
  is blocked on the host toolchain (no ocloc/spirv-dis; AOT bundle opaque) —
  the rate A/B is the design's decision evidence (§4.2).

## 2. S1 — production patch (the series)

`engine-patches-fep2/0001-sycl-F-EP2-A-codebook-dot.patch` (format-patch of
host `5b2666507`; apply via `git am` OR `scripts/fep2_apply_patch.py` — 8
anchored edits, count-asserted, dry-run-verified first):

| file | change |
|---|---|
| `common.hpp` | `ggml_sycl_fep2_enabled()` — `GGML_SYCL_FEP2` knob (default ON; `=0` reverts the MMVQ MoE launch sites to the legacy dots — same-binary A/B + instant rollback) |
| `vecdotq.hpp` | `fep2_spread4` (bit k -> byte k 0xFF) + `fep2_dot4_packed` (XOR two's-complement pack -> int8->int16 sign-extend (exact: \|43×128\|=5504 < 32768) -> `vec<int16,4>` MAC) + `vec_dot_iq2_xxs_q8_1_fep2` / `vec_dot_iq2_xs_q8_1_fep2` (legacy dots untouched; production fp epilogues VERBATIM) |
| `mmvq.cpp` | `_moe` fep2 adapters + launch-site knob branches (IQ2_XXS / IQ2_XS — both template instantiations in-binary) |
| `mtp-dv.cpp` | `vecdotq.hpp` include + the B>1 verify sync: weight-side pack shared across pairs (`fep2_spread4`), per-pair dot via `fep2_dot4_packed` — value-preserving (§4.4.1 single source of truth) |

Bitwise-exactness argument (§5.2, MEASURED-confirmed): codebook {±8,±25,±43}
verified from the verbatim ggml tables; per-32-group |sumi| ≤ 176128, per-row
≤ 11.3M << 2^31 => int accumulation exact + order-free; the fp epilogue
expression is byte-identical to the legacy dots.

## 3. S1 gate matrix (MEASURED — `scripts/fep2_verify_chain.sh`, host `~/arc-infer-fep2/logs/`)

| gate | result | detail |
|---|---|---|
| S1/S2 op harness | **PASS** | `test_mmvq_iq2xxs` (ne12==1 decode shapes) `--sycl-only`: knob=1 VERDICT PASS, knob=0 VERDICT PASS (80 dumps each) |
| S3 bitwise 3-way | **PASS 80/80** | `pre_mmvq == post_fep2on == post_fep2off` sha256-identical (the core contract — both knob states bitwise == pre-patch) |
| S4a-0 selection proof | **PASS** | 402 `[mtp-dv] node` lines — the fused kernel dispatches B=2/3/4 (realized 1.000-1.385x), post-patch, clean path rc=0 |
| S4a G1 semantic gate | **BLOCKED (environmental)** | item-3-documented UR_RESULT_ERROR_DEVICE_LOST class: 4/4 identical rc=134 failures on post-patch AND pre-patch ctrl libs (patch-independent; dmesg xe timed-out job + coredump; device recovered every time). Retry on a later pass — §6 |
| S4b dump comparison | **PASS (within band)** | pre-vs-post 240/400 (dv1), 320/400 (dv0) — inside the intrinsic run-to-run band 240-320/400 measured same-day (D9) |
| S5 TBO | **PASS** | `-o MUL_MAT_ID,MUL_MAT,ADD_ID`: pre 3668/3668, post FAIL-line parity PASS (OK counts 3670 = 3670, zero FAIL lines both) |
| S6 PPL | **PASS** | 1.1033 vs 1.1030 reference, rel delta 0.0003 (tol 0.02 — 66× margin); per-chunk worst 0.0004 |
| §5.3.5 census | **PASS** | `GGML_SCHED_DEBUG=2 --verbose`: 1200 MUL_MAT_ID lines, ffn_moe_gate/up/down (66M IQ2_XXS / 74M IQ2_XS expert tensors) → **SYCL0**, BOTH knob states, build 5b2666507 (the `--verbose` requirement recorded — GGML_LOG_DEBUG gate, common.cpp:2332) |

## 4. D9 — the MTP-DV gate redesign (measured mid-lane, before any verdict use)

- **Finding**: the B>1 fused path is intrinsically run-to-run non-deterministic
  — 240-320 of 400 dump files differ between ANY two runs of the SAME binary
  (pre-patch ctrl 320/400; post-patch 240/400 + 296/400 — fp accumulation
  order). Evidence: `~/arc-infer-fep2/dumps-determinism/` (1600 files).
- **Consequence**: the cross-run bitwise pre==post gate is ill-defined (it
  would fail pre-vs-pre too) — the S4 gate was redesigned BEFORE any verdict
  use: selection proof (hard) + G1 device-lost-tolerant + noise-floor
  calibration (band 240-320/400; >360/400 => investigate).
- **Sync claim carries on**: selection proof (fused dispatches) + S3
  transitivity (the sync uses the SAME `fep2_spread4`/`fep2_dot4_packed`
  helpers as the B=1 dot that S3 verified bitwise == pre-patch) + the 4b band
  (pre-vs-post indistinguishable from noise).
- **Device-lost isolation**: the G1 check-inclusive path faults 4/4 on BOTH
  libs => environmental, patch-independent (the `--no-check --sycl-only`
  fused path runs 400+ instances clean: pre-dumps, post-dumps, determinism
  runs, selection probe — all rc=0).

## 5. S2 — E2E verdict-grade tg128 A-B-A (FINAL STAMP)

**ERA BOUNDARY (user infra update, boundary pinned 2026-12-11 ~01:25:14Z
host reboot + KVM affinity restructure — 3/4 host cores exclusively this VM;
IMPL-LOG D12)**: machine state differs from every prior era; absolute rates
(t/s, tok/J, W0 anchors) are NOT comparable across the boundary; same-window
ratios remain the claim (bands/rules unchanged, not retuned; only this lane's
post-reboot stamps are authoritative for r3/F1 — the D11 knob-ab.log is the
old-era instrument record).

Driver: `scripts/fep2_e2e_ab.sh` (probe-gated wait phase — sparse_fa_w2_amend
pattern; A-B-A + W0-class window anchor; gates: controls ≥15 t/s + drift
≤10% => VERDICT-GRADE; window class stamped honestly; rc=2 DEFERRED valid;
tok/J per the energy convention; gate logic dry-run-verified against
real-format synthetic logs before launch).

<!-- E2E-FILL: campaign outcome (window class + probes, W0 anchor, per-arm
     tg128, gate verdict, tok/J, evidence tree) or the DEFERRED stamp + retry
     note. Filled by the lane before the PR opens. -->

**r1 (2026-12-11 00:0xZ): VOID — gate fired as designed (D10).** QUIET window
acquired (probes 6.15/5.62s consecutive) but the window degraded mid-campaign
(per-arm probe-post 5.70 -> 7.79 -> 6.28 -> 6.85 -> **10.41 DEGRADED** ->
6.16); ctrl-3 ran under contention (tg 30.67 vs 39.60/39.75 other controls)
=> control drift **24.8% > 10% => NOT-VERDICT-GRADE**. No post-hoc arm
surgery (pre-registered R5); per-arm class stamps carry the honest record.
W0 anchor 37.28 t/s (above the 34.9 floor, below the 42-44 healthy class —
this machine-state's absolute rate ran low; same-window RATIOS remain the
claim). Directional-only (NOT verdict): treat_mean 38.01 vs ctrl_mean 36.67
= +3.6% (noise-dominated). tok/J 1.688-2.215 (W_pkg 17.9-21.1 W). Evidence:
`evidence/e2e-r1-void/` (progress/probes/arm_index/stack; host raw tree
`~/arc-infer-fep2/e2e-r1-void/`).

**r2 (2026-12-11 00:4xZ): VERDICT-GRADE — ratio −5.9% (NEGATIVE).**
**USER JUDGMENT (2026-12-11 01:2xZ, IMPL-LOG D12): r2 window judged NOT
TRULY QUIET — three per-arm MARGINAL stamps (probe-post 6.2-6.9s) make the
−5.9% verdict-grade suspect despite passing the pre-registered gates. r2 is
DOWNGRADED TO REPORT-ONLY pending r3** (remeasure with tightened per-arm QUIET
discipline dispatched — §5 r3 + F1 below). The gate arithmetic stands as
written; the downgrade is a measurement-discipline judgment recorded in place,
not a rewrite. QUIET
window acquired (wait-probes 5.66-6.15s consecutive; per-arm probe-post
5.58-6.86s, no DEGRADED arm). Arms: W0 37.34 / **ctrl 40.07, 40.64, 40.05
(drift 1.5%)** / treat 38.89, 35.40, 39.31 => **gate VERDICT-GRADE, ratio
−5.9%** (treat_mean 37.87 vs ctrl_mean 40.25). treat-2 (35.40; tok/J 1.753 vs
1.94-2.26 others) drags the mean — NO post-hoc arm surgery (the r1 lesson);
the gate-verified number stands: **the E2E A-B-A did NOT demonstrate a
composite speedup — it measured negative on a verdict-grade window.** Absolute
rates ran low machine-state (W0 37.3 vs the 42-44 healthy class; same-window
ratios remain the claim). tok/J 1.684-2.258 (W_pkg 17.7-22.2 W). Evidence:
`evidence/e2e-r2/` (progress/probes/arm_index/stack/gate block + knob-ab.log;
host raw trees `~/arc-infer-fep2/e2e{,-r1-void}/`).

**Attribution (D11)**: the −5.9% is NOT attributable to the dot's arithmetic
with the instruments available here — the same-binary knob A/B
(`scripts/fep2_knob_ab.sh`) is UNRESOLVED in the contended window states
(clean run probe 8.78-10.02s: knob=1 17.52/13.73 vs knob=0 17.68/13.79 —
arms track 1:1; an earlier truncated attempt suggested ~+7% for fep2 but is
not a clean instrument), and cross-binary A/B on a shared host carries
binary-rebuild effects within a few % (the header patch forces a
whole-library rebuild). Follow-up F1: a verdict-grade same-binary knob A/B in
a quiet window (~10 min when the window allows; no window-shopping beyond the
two pre-registered campaigns).

**Net S2 verdict: NEGATIVE-CLOSE (honest)** — the lab verdict (R1 SHIP,
+42-49%) and the bitwise/S1 gates stand; the lab->production conversion is
**not demonstrated E2E on this machine state** (F-EP1 precedent converted
~50% of lab projection; here the verdict-grade measurement is negative and
the attribution instrument is window-blocked). `GGML_SYCL_FEP2=0` is the
instant rollback; adoption is the parent/user's informed by this record.

**REMEASURE OUTCOME (D12 — user-ordered 2026-12-11 ~01:3xZ, executed same
night; NEW-era machine, post ~01:25:14Z reboot + affinity restructure)**:
r2 **downgraded to REPORT-ONLY** (user judgment: window not-truly-quiet —
three per-arm MARGINAL stamps 6.2-6.9s; gate arithmetic stands as written).
**F1** same-binary knob A/B ran **UNRESOLVED (rc=3)**: the window oscillated
around the 6.2s boundary (arms alternating QUIET/MARGINAL 5.62-6.94s; the
pre-registered re-run fired for k1-p1 -> k1-p1-b2 QUIET 39.46, budget max-1
exhausted with k0-p1/k1-p2 violations standing); directional pair deltas
+12.5/−19.0/+3.3% — inconsistent; new-era absolutes 32.55-43.70 t/s (k0-p3
42.32 = the old healthy class — the restructure is visibly effective).
**r3** re-run **NOT-VERDICT-GRADE (rc=3 DEFER semantics) — double gate
failure**: drift 15.7% > 10% AND every one of the 7 final arms MARGINAL
(6.4-7.5s; re-runs w0/ctrl-1 both MARGINAL, budget max-2 exhausted); W0
36.56; arms 26.43-31.36 t/s; directional treat_mean +6.5% vs ctrl_mean —
**OPPOSITE sign to r2's −5.9%**.

**Net remeasure: the E2E effect is BELOW THE NOISE FLOOR of the available
windows — verdict AND attribution both window-blocked** (the opposite-sign
directionals confirm noise-domination, not a zero effect). The pre-registered
rc=3/DEFER semantics carried the close honestly; the D12 no-window-shopping
cap held (one F1 + one r3). **F1 retry** (quiet-window same-binary knob A/B)
and a future verdict-grade E2E on a sustained QUIET window stay open (§6 F1).
**Adoption posture**: the patch is bitwise-exact with a green gate matrix and
an instant-rollback knob; the E2E speedup is undemonstrated — the parent/user
decides with this record.

## 6. Follow-ups (recorded, not chased — deferrals by policy)

0. **F1 — verdict-grade same-binary knob A/B in a quiet window** (the sharp
   attribution instrument, ~10 min when the window allows): isolates the dot's
   E2E effect from binary-rebuild noise (the r2 −5.9% is NOT attributable to
   the dot with the window states available; D11). The machine is user-active
   — run it when a genuine quiet window appears; no window-shopping beyond the
   two pre-registered campaigns.
1. **G1 semantic gate retry** (MTP-DV fused-vs-B1 NMSE≤1e-08): blocked by the
   environmental device-lost class on the check path (4/4, patch-independent)
   — retry on a later pass when the check path is stable (the `--no-check`
   path is healthy; the fault is in the check-inclusive default path).
2. **F-EP3 piggyback** (optime re-application): best-effort per IMPL-LOG R10
   — separate step after the S2 verdict.
3. **Table-swap revisit**: `ksigns64[128]` already in-tree (ggml-common.h,
   D8-verified == spread(ksigns_iq2xs)); the S0 A/B measured the table form
   SLOWER in the lab context — a production-context revisit is measurement,
   not speculation.
4. **Post-landing serial queue** (PLAN.md): MTP-posture memo (confirmatory) →
   W4/W5 batch-serving sparse FA → quality-axis checkpoint-retry (user
   decision) — NOT this lane.

## 7. Adoption amendment (parent-side, 2026-12-11 02:51-03:0xZ — USER decision (b))

PR #71 merged with the kernel **OPT-IN**: the `GGML_SYCL_FEP2` env-reader
default is flipped 1→0 in the artifact patch and the host tree (host branch
`fep2-codebook-dot` amended **5b2666507 → b2f3b8b0da1f8fc454f5bc6e8776c447f14053f0**;
diff = the one-line default constant; format-patch regenerated and re-landed
as engine-patches-fep2/0001-*.patch). The gated/built/evidence form remains
5b2666507 as cited throughout this record — the amendment post-dates all
gate evidence and changes no measured claim. **Correctness-safe by
construction**: S1's bitwise 3-way verified BOTH knob states (pre == knob1
== knob0, 80/80), so the default direction carries zero quality risk;
runtime env semantics unchanged (=1 opts in, =0 is now the default). Host
rebuild is optional for knob-semantics work (env dominates the default);
required only to test default behavior itself. **Rationale (user)**: the
component is proven (S0 lab +42-49% verdict-grade, bitwise-exact production
form) while the E2E speedup is undemonstrated (r2 −5.9% report-only per the
user's window judgment; r3 rc=3 NOT-VERDICT-GRADE double-gate failure; F1
clean pair +3.3% n=1 UNRESOLVED) — the product ships nothing unproven and
the work banks now. **ADOPTION HOLD**: the default flips ON only on a
verdict-grade F1/E2E positive in a sustained quiet window — queued behind
the baseline lane's era characterization (F1 retry ~10 min when the window
regime allows). Hold cost stated: the +3-8% band stays unrealized until
then; either direction is a one-env-var flip.

## 8. F1-retry addendum (2026-12-11 03:16-04:48Z — D13; adoption-hold status: HOLD STANDS)

The F1-retry lane (user green-lit; charter = the PLAN.md 03:5xZ entry + this
§7) re-ran the verdict-grade same-binary knob A/B with DIP-HUNTING
acquisition (the bar KEPT at 6.2s for cross-era comparability; bounded
90-min pre-registered horizon; per-violator re-run budget; archgate
co-tenant watch per the D13 rules).

**RESULT: DEFERRED (rc=2) — honest pre-registered close. The adoption hold
STANDS (§7 semantics: DEFER keeps the hold).** The 90-min horizon was
consumed in full: **81 wait-probes, 0 dips** — no reading ≤6.2s (floor
6.95-8.58s across 63 archgate-absent probes, above the baseline lane's
5.53-7.46s idle band — the retry window ran busier; co-tenant-present
probes 7.22-10.77s incl. one DEGRADED at 03:48:48Z; parent
merge-verification recompute corrected the initial 7.06-8.53s prose; the
host was in a no-dip state throughout the hunt; contrast: the baseline
lane saw 3 dips in 23 wait-probes — dips are stochastic). NO arms ran
(acquisition never fired; arm_index.csv header-only by design). DEFER
stamped 04:48:27Z per D13. Deadline met exactly as pre-registered — no
window-shopping (one campaign, bounded horizon, honest DEFER).

**archgate (the correction's "would be real" case FIRED)**: the D13 watcher
stamped **2 genuine post-reboot run dirs** — run.3801355 (contents dated
tonight 03:45-03:46Z: bash/curl/git.prot + dump.rdb) and run.3823372 (fresh
04:10-04:11Z) — the FIRST genuine archgate activity post-reboot (the 03:19Z
premise correction: the earlier "re-emergence" claim was a watcher misflag —
run.1005720 = Dec 8 dated; the baseline's 00:44:40Z r2 co-tenancy finding
STANDS, dir-mtime based). Stamp transitions visible in probes.log; the gate
jobs did not move the sha-probe floor materially (7.0-8.5s throughout).

**Net**: the hold releases only on a verdict-grade F1/E2E positive in a
sustained quiet window; the instrument is ready (D13 form, pre-registered,
dry-run-verified), the window regime is the blocker. **Retry remains open**
(the honest next step when a dip regime returns). Evidence:
`results/fe-p2-design/evidence/f1-retry/` (the full 81-probe series +
archgate stamps + DEFER stamp; cleanup recipe in IMPL-LOG D13).

## 9. F1-retry-r2 addendum (2026-12-11 05:46-05:52Z — D14; adoption-hold status: HOLD STANDS — verdict-grade NEGATIVE)

The opportunity-dispatch rerun (the user SUSPENDED the other KVM VMs ~05:2xZ
— the baseline's 6.5-8.5s idle floor was NEIGHBOR-VM tax, suspendable, not
inherent KVM overhead) with the D14 sibling protocol (W4/W5 batch-serving
lane ps-checked before every acquisition attempt + arm launch, stamped
per-arm/per-probe, overlap recorded not auto-voiding) + the 50-min
opportunistic hunt cap (suspension-transience rationale, pre-registered
before data).

**RESULT: VERDICT-GRADE-F1 rc=0 — attribution RESOLVED: KNOB0 (legacy dot)
FASTER, mean -2.76 t/s (-6.3%), direction consistent across all 3 pairs.**
The clean opportunity arrived 4 min post-dispatch (acquisition 05:46:22Z:
2-consecutive ≤6.2 + sibling clear; dips=2/2, sib_waits=0). **The floor-drop
is REAL, documented empirically by this lane's own probes**: acquisition +
arm probe-post 5.29-5.58s — BELOW the old 6.2 bar (the baseline's 6.5-8.5s
"idle floor" was indeed suspendable neighbor-VM tax). Final set ALL QUIET:
k1-p1 43.67 / k0-p1 44.18 / k1-p2 43.47 / k0-p2-b2 43.92 (re-run replacement
— the original k0-p2 hit 7.73 MARGINAL when sibling pid 51868 appeared
mid-arm; the pre-registered re-run cleared it) / k1-p3 36.32 / k0-p3 43.65.
Pair deltas -1.2% / -1.0% / -16.8% — ALL knob0-faster. Caveats recorded not
laundered: k1-p3 (pair3's -16.8%) ran with sibling co-tenancy (stamp
yes/yes) + probe-pre 6.98 MARGINAL (post 5.42 QUIET = valid — the POST class
decides); pairs 1-2 alone are -1.2%/-1.0% (direction IDENTICAL); the late-
campaign sibling overlap is stamped, not voided; archgate no/no throughout.

**CONVERGENCE (the attribution question, answered)**: the verdict-grade
same-binary negative (-6.3% mean, direction consistent) CONVERGES with r2's
cross-binary E2E (-5.9%, report-only per the user's window judgment) — the
fep2 dot is GENUINELY slightly slower in the production decode-graph context
(NOT a cross-binary rebuild confound — D11's question resolved). The S0 lab
verdict (+42-49% isolated-kernel) does NOT convert: in-graph the packed-MAC
kernel loses ~1-17% per pair (mean -6.3%) — the lab measured the kernel in
isolation (dedicated warmup, back-to-back submits); production runs it
interleaved with other ops at different occupancy/scheduling; the
lab->production conversion here is not just reduced, it INVERTS.

**§7 semantics: verdict-grade NEGATIVE => the adoption hold STANDS** (the
default stays OFF — already the case per the §7 amendment b2f3b8b0d). The
+3-8% band stays unrealized — now with a verdict-grade measurement of WHY
(the dot is slower in production context, direction-consistent). Any future
reversal would need a new verdict-grade positive (the instrument is proven;
the regime was the blocker for D13, and it delivered a definitive negative).
Evidence: `results/fe-p2-design/evidence/f1-retry-r2/` + IMPL-LOG D14.
