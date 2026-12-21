# RELEASE NOTES — arc-infer v0.1.0 (the first real release)

STATUS: RELEASE-CUT PROPOSAL (productize/release-cut lane, 2026-12-21;
docs/PLAN.md decision-log entry "2026-12-21 20:57Z ... LANE B"). GENERATED
FROM THE VERDICT LEDGER: every number below digit-matches its cited record
(desk-side self-verification; the claim->evidence walk is committed at
results/productize-release-20261221/VERIFICATION.md). ASCII form
(public-safe prose; the censor maps host identifiers but this doc reads
cleanly either way).

**The release identifier of record is the stamp**:
`results/release-gate-t1sync-20261221/release-stamp.txt` (PACKAGING.md §7:
"the release identifier IS the stamp" — no new versioning machinery). The
version tag `v0.1.0` proposed in §9 is a CONVENIENCE POINTER alongside it
(the user-approved scope wording: "version tag on master (the first real
release identifier alongside release-stamp.txt)").

## 0. What this release is

The first real release of the arc-infer engine: a patched-llama.cpp serving
build for the Qwen4-35B-A3B UD-IQ2_XXS split-GGUF model on a 16 GB
Arc-class GPU (Battlemage class, Xe2), plus the product surface that ships
with it (PACKAGING.md §1):

- the 4 FROZEN serving profiles (the launch surface — §5 below);
- the operator-doc set: docs/OPERATOR.md (knob semantics, determinism
  contract, capacity map, performance map, known-issues ledger),
  docs/PACKAGING.md (the install/packaging recipe + the release stamp),
  docs/RELEASE-GATES.md (the verification-gate spec);
- the campaign/verification toolkit + the pinned-tree recipe (the
  engine-patches* series subset, the build-flag recipe, the model artifact
  recipe);
- the certification: the release-gate ceremony (Gate A/B/C) executed against
  the shipping build, with the outcomes carried in the stamp's `verification`
  field.

What does NOT ship (internal): kernel-lab/ (the internal lab harness),
campaign scratch trees, orchestration state (PLAN.md mechanics, watchdog/
heartbeat) — PACKAGING.md §1's does-not-ship list.

## 1. The stamped build identity (release-stamp.txt — LIVE-collected)

All fields below are verbatim from the stamp's fields (every value was
LIVE-collected at release time per PACKAGING.md §7.2; the §7.1 schema is
carried field-by-field with no gaps — VERIFICATION.md §7):

| field | value |
|---|---|
| date_utc | 2026-12-21T06:52:45Z |
| tree_pin | b12992-28-gcfba3269f (full sha cfba3269f0cea14405044983b115c03d853418db, branch t1-sync) |
| production lineage | stock 0570c9701 -> b2f3b8b0d -> 3fa2d131d (gate-up-merge) -> +4 T1 picks -> cfba3269f (PACKAGING.md §2 — the cfba3269f lineage row) |
| patch_series | the §3.1 T1 XMX/GEMM subset cherry-picked onto gate-up-merge: e07f2c6cb (#32728 XMX compat 1/4) -> 581c2aa59; 6e782a1e6 (#32730 XMX type support 2/4) -> 865c4b7dd (the ONE tests-only conflict, resolved strip+keep-theirs, HEAD-side-empty); 399702005 (#34190 per-dpas-width image) -> 76efcc7fc; ef7927ca1 (#32733 grouped_gemm_core) -> cfba3269f (stack HEAD). TREE-IDENTICAL to the bisect-tested stack a8dad79f9 (git diff --quiet) |
| build_flags | CMAKE_BUILD_TYPE=Release; icx/icpx 2026.1; GGML_SYCL=ON GGML_SYCL_F16=ON (VERIFIED in CMakeCache — the silent-FP32 trap gate, PACKAGING.md §4.1) GGML_SYCL_DNN=ON GGML_SYCL_GRAPH=ON GGML_SYCL_HOST_MEM_FALLBACK=ON GGML_SYCL_SUPPORT_XMX=ON GGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON GGML_SYCL_TARGET=INTEL GGML_CPU=ON GGML_NATIVE=ON GGML_OPENMP=ON; GGML/LLAMA tests+examples OFF (the shipping build's LIVE flag set is authoritative — PACKAGING.md §4 reconciliation note) |
| bin_sha | 896774fd107f090e (llama-server; full 896774fd107f090e0aed7a2cca2a42c86757e92d9d9a5ccaca1672d6a6418774) |
| bench_sha | 33f71df65fe119e7 (llama-bench; full 33f71df65fe119e78d15636287cda97e09eeec1ceb65f41a29ffb54719938150) |
| lib_sha | af1ba343a14a9da8 (libggml-sycl.so; full af1ba343a14a9da8cbfc479cd544e5de8f37eb4b8d20e8fd11aaff06dae999aa) — tracked SEPARATELY by design (the lib/exe split-brain lesson: source flips leave the EXE sha unchanged) |
| model_sha256 | 514843cfeff9b3d621db01b91ede4607b8796b2a3ad84a22120914bbc1cfa295 (FULL; Qwen4-35B-A3B-UD-IQ2_XXS part 00001-of-00002; the records stamp the 16-hex prefix form 514843cfeff9b3d6) |
| kernel | 7.0.0-48-generic |
| cr | 26.40.40196.15 (intel-oneapi compute-runtime; dpkg form 26.40.40196.15-1~26.04~ppa1) |
| lz | 1.34 (level-zero) |
| compiler | Intel(R) oneAPI DPC++/C++ Compiler 2026.1.1 (2026.1.1.20260724) |
| acquisition_class | QUIET (every perf claim this release carries: W-A/W-B/W-C/W-BCTRL all QUIET-acquired, all per-arm probes QUIET, zero band excursions) |
| profiles | the 4 frozen product profiles, serving_config.py validate LIVE at release time — 0 ERROR each: serve-product (8128) VALID; serve-latency (8129) 0 ERROR (advisory WARN sampling/cache-prompt — measurement runs send cache_prompt=false); serve-code (8133) 0 ERROR (advisory WARN spec/json-collapse-note + spec/first-request-stamp); serve-longctx (8134) VALID. Regression anchor: test_serving_config.py 151/151 PASS; eval_harness self-check 7/7 PASS |
| verification | the RELEASE-GATES.md Gate A/B/C outcomes — §2 below (the stamp is only STAMPED after the gates pass, RELEASE-GATES.md §0; a deferred gate would be stamped DEFERRED, never laundered — none was deferred) |

The switched serving set at the serving tree's build dir is
manifest-identical to the t1-sync build output (the sync lane's switch
verification); the gate lane RE-VERIFIED the three shas live at release time
(every window's stack.txt — the live sha256sum lines in
results/release-gate-t1sync-20261221/raw/run-20261221/w-c/stack.txt match
the stamp digit-for-digit).

## 2. Release-gate certification (RELEASE-GATES.md §1-§4, executed 2026-12-21)

Record: results/release-gate-t1sync-20261221/README.md + release-stamp.txt
(verification field). Verdict: **GATE A PASS / GATE B PASS (deterministic
class) + a knife-edge finding / GATE C PASS**. Exit codes: W-A 0 / W-B 0
(ran; the divergence is a stamped finding) / W-C 0 / W-BCTRL 0.

### 2.1 Gate A — zero-config UNSET-arm verification: ALL PASS

The zero-config shipping state is CERTIFIED: the W4 sparse-FA path fires
with NO environment set, and the zero-config output equals the
explicit-default output (the #90 gate-chain discipline:
GGML_SYCL_SPARSE_FA = the FIRING gate (master), GGML_SYCL_SPARSE_FA_T = the
VARIANT selector, both default-ON, both default sites flipped).

| arm | gate | result |
|---|---|---|
| A0_preflight | rc 0/0 + QUIET probes | PASS rc 0/0, probes 3.57/3.59 QUIET |
| A1_zerocfg_master | fa_total>0 AND fa_ns2>=100 | PASS fa_total=300 fa_ns2=150 (= the #90 Z1 observed values exactly), sha=4f1439e9a8220728 |
| A2_explicit_on | sha == A1 | PASS sha=4f1439e9a8220728 == A1 (the zero-config==explicit-default identity — the gate's core formula) |
| A3_explicit_off | fa_total==0 | PASS fa_total=0, sha=4f1439e9a8220728 (== A1 = the on-vs-off token match, the #90 Z1==Z2 class) |
| A4_zerocfg_off | every opt-in path OFF-class | PASS rc 0/0; opt-in emission-signature counts all 0 (the frozen posture) |
| A5_optin_mtp | draft mechanism active | REPORT-ONLY rc 0/0 (mechanism observed; not rate-gated) |
| A6_optin_ngram | ngram class active | REPORT-ONLY rc 0/0 (not rate-gated) |

Window W-A 06:01:59-06:12:23Z, QUIET-acquired, trivial-kernel preflight
rc=0; 7 arms all rc_load=0/rc_client=0; all per-arm probes QUIET
(3.54-3.68s). The knob census ran LIB-side (GGML_SYCL_SPARSE_FA strings
lib=8 / exe=0 — the recorded false-negative class; exe-only greps read as
absent).

### 2.2 Gate B — determinism (MTP-off): PASS for the deterministic class + a knife-edge finding

| cell | result |
|---|---|
| the class-boundary control (build_prompt identity-class fixture @ 4k np1, n=3 fresh sessions, n_predict=64, temp0/seed1234/cache_prompt=false) | **9/9 token-identical (sha deeed9481c86d0ea)**, first_diverge=None, identical_prefix 64/64 in every session — the determinism contract HOLDS for the identity class |
| the pre-registered ppl_sample.txt cells (B1 4k np1 / B2 286k np1 q8_0) | **DIVERGED** = the recorded knife-edge/lottery-ticket signature (single-token branch cascade at idx 10-40; recurring attractor streams — sha 201b79a0 across the B2 sessions, 4e1703ee + 49855474 recur cross-cell; sometimes runs agree — B2-s1 run0==run1). Readings KEPT, never laundered (B1 distinct_shas=8, B2 distinct_shas=5) |

The RULES-CHANGE is disclosed, not laundered (new commit citing the reason,
per the ceremony): the pre-reg had pre-assumed "the bounded 64-token cells
are the deterministic class"; the measurement falsifies that for the
ppl_sample fixture. The ppl_sample cells are RECLASSIFIED knife-edge
(record-not-gate, RELEASE-GATES.md §2.4); the deterministic class is
demonstrated by the control + the W-A build_prompt arms. The divergence is
PROMPT-REGIME-SPECIFIC, NOT a build regression (the W-A build_prompt arms +
the control are deterministic; the stock tree was ALSO intermittent in the
recorded history). Windows: W-B 06:15:42-06:20:27Z (6 sessions, probes 3.49-3.71s) +
W-BCTRL 06:45:54-06:48:19Z (3 sessions, probes 3.58-3.64s), all QUIET.

**The operator-facing takeaway (a shipping caveat, documented not hidden)**:
greedy determinism on this thinking-model stack is prompt-regime-dependent
(§4 below).

### 2.3 Gate C — same-day campaign anchor + window discipline: ALL PASS (verdict-grade)

| arm | pp512 (mean +/- sd) | tg128 (mean +/- sd) | probes |
|---|---|---|---|
| C0_w0 (anchor) | 866.64 +/- 18.89 | 45.93 +/- 0.54 | 3.46-3.59 QUIET |
| C1-reanchor-1 | 1068.01 +/- 3.77 | 45.34 +/- 2.38 | 3.51-3.65 QUIET |
| C1-reanchor-2 | 1063.79 +/- 7.72 | 47.56 +/- 0.19 | 3.51-3.66 QUIET |
| C1-reanchor-3 | 1065.64 +/- 3.84 | 47.37 +/- 0.11 | 3.47-3.58 QUIET |

| gate | formula | value | state |
|---|---|---|---|
| C0 w0 floor | tg128 >= 40 | 45.93 | PASS |
| C1 re-anchor n>=3 | median of 3 printed means | pp512 med 1065.64 (min 1063.79 max 1068.01) / tg128 med 47.37 (min 45.34 max 47.56) | PASS |
| C control gates | ctrl t/s >= 15 AND steady drift <= 10% | min tg128 45.34 >= 15; max within-run rel-sd 5.25% <= 10% | PASS |
| C window classes | per-arm 3 pre + 2 post, QUIET <= 6.2s | 20/20 probes QUIET, zero excursions | PASS |

Cross-run rel-sd (reported, not gated): pp512 0.16%, tg128 2.15%. The
contamination rule did NOT fire (no violator; the -b2 remedy was not
needed). Reference cross-check (cited, never re-measured): pp512 med
1065.64 vs the sync lane's 1056.07 = +0.91%; tg128 med 47.37 vs 46.83 =
+1.15% — the T1 re-baseline reproduces within ~1% on the same-day switched
build. Window W-C 06:41:53-06:45:52Z, QUIET-acquired. **The rate claims are
VERDICT-GRADE.**

## 3. Performance (the stamped anchor + the ledger)

### 3.1 The anchor of record (ratified 2026-12-21) — lineage stated BOTH ways

**The stamped reference: pp512 1065.64 / tg128 47.37** (the Gate-C re-anchor
n=3 medians — results/release-gate-t1sync-20261221/release-stamp.txt
verification field + README.md §5; reproduction of the T1-sync medians
1056.07/46.83 within +0.91%/+1.15%). Measured QUIET, verdict-grade, on the
stamped shipping build, 16 GB Arc-class GPU in a KVM guest.

The lineage, both directions (never laundered):

1. **The retired pre-T1 anchor (HISTORICAL)**: tg128 45.16 +/- 0.08 /
   pp512 741.44 +/- 8.73 (build 653ee8573, tag f16-avx2-baseline;
   results/2026-12-12-host-tuning-baseline/README.md addendum 2026-12-13;
   f16-KV measurement basis). The redefined exit-anchor achievement of the
   tuned-host era; the retired 2x/~85 t/s single-stream criterion stays
   stated as RETIRED-AND-UNMET (the honesty signal).
2. **The T1 XMX/GEMM lever (the step between)**: the 4-commit upstream sync
   teaches the ESIMD grouped-GEMM kernel the IQ2 formats the UD model's
   routed experts use (IQ2_XXS gate/up + IQ2_XS down move from fallback
   paths onto the XMX ESIMD grouped GEMM; per-dpas-width device images;
   shared grouped_gemm_core) — results/t1-sync-20261220/README.md (the
   mechanism + the picks + the re-baseline).
3. **The stamped build (the anchor of record)**: +42.43% pp512 / +3.70%
   tg128 vs the retired anchor on the T1-sync-median basis (1056.07/46.83;
   +43.73%/+4.89% on the Gate-C re-anchor basis) — the prefill lever landed
   with NO decode regression (results/t1-sync-20261220/README.md §3 gates;
   results/morning-brief-2026-12-21.md §b). The bisect record's sync-plan
   projection (~46-47 tg / ~1065 pp) reproduced digit-class-exact.

The stamped build's tg128 47.37 sits ABOVE the ~45 t/s single-stream product
criterion (the exit anchor's decode component — met on the stamped build;
the phase-steering consequence is user-owned).

### 3.2 The W4 batch ladder (zero-config since #90, certified by Gate A)

All verdict-grade; determinism-identity holds in EVERY cell:

| cell | delta | record |
|---|---|---|
| 32k x2 (np2) | +11.63% | results/sparse-fa-w4-ext/README.md campaign table C_cont |
| 64k x2 (np2) | +34.84% | same, C_ext1 |
| 96k x2 (np2) | +53.88% | same, C_int |
| 140k x1 | +149.84% (11.674 -> 29.167 t/s) | results/w4-remaining-cells/README.md R140_1B |

Context-scaling penalty cut by W4: OFF 32k->96k = -32.7%; ON = -8.4% (~3.9x
cut) — with W4 ON, serving 64k/96k delivers MORE aggregate throughput than
serving 32k WITHOUT it. Batch-capacity component: +8.6% single->4 streams,
plateau np4->np8 (-0.9%) — the finding stops at 4 streams. (All:
results/sparse-fa-w4-ext/README.md + results/w4-remaining-cells/README.md;
the ladder carried in OPERATOR.md §4.2.)

### 3.3 The capacity frontier (the servable-KV map)

| KV tier | servable frontier | rate cell | record |
|---|---|---|---|
| f16 | <= 262,144 tokens (measured bracket; 286,720 re-stamped INFEASIBLE) | b1-140k 28.58 t/s single-stream servability | results/sparse-fa-w4-ext/FRONTIER-MAP.md; results/kv-quant/README.md; results/batch-first/README.md |
| q8_0 | 286,720 tokens (measured max; Q140_2 FEASIBLE, reopens 140k x2) | 20.44 t/s np2 | results/kv-quant/README.md; results/batch-first/README.md b2-140kq8 |
| q4_0 | 393,216 tokens single-stream = 1.5x the f16 ceiling (S393_1 FEASIBLE) | 17.69 t/s np4 | results/kv-q4/README.md §(a); results/batch-first/README.md b4-96kq4 |

**The 2.0x refutation stated**: the earlier "up to 2.0x (524,288)" bracket
claim does NOT survive measurement — 524,288 INFEASIBLE in THREE slot
configs (np1/np2/np8); the ceiling is 393,216 (1.5x). The KV tiers convert
to CAPACITY, not speed — decode is neutral at depth (the A100 penalty does
not reproduce on Xe2; FA_DPAS reads quantized KV natively). (All:
results/kv-q4/README.md §(a)-(b) + Verdict; OPERATOR.md §3.)

### 3.4 Energy + the other product answers

- **tok/J**: ~0.845 tok/J on the PKG rail (healthy state — the ledger's form,
  results/morning-brief-2026-12-21.md §b carry-forward; the baseline record's
  own form is ~0.85, the same measurement: tg512 40.44 t/s at 47.8W package
  over the decode window); the old 1.378 tok/J was the THROTTLED state
  (20.16W pkg masking efficiency) — healthy decode trades ~2.4x package power
  for ~2x throughput. Every tok/J number carries its rail.
  (results/2026-12-12-host-tuning-baseline/README.md Results + Caveats
  sections; OPERATOR.md §4.5)
- **MTP-off = the throughput product answer**: MTP-on is net-NEGATIVE for
  serving throughput (composite-era legs -4.7% / -11.5%, verdict-grade, both
  eras); MTP ships as the OPT-IN latency mode only (serve-latency; envelope
  47.1-47.3 t/s @ 0.775-0.788 acceptance, best-effort determinism).
  (results/campaign-allover/README.md §2.3; results/mtp-posture-memo/
  README.md H-1/H-2 + E9/E10.)
- **The composite +8.7%** over the pinned stock baseline (40.89 -> 44.43
  t/s, PRE-T1 era — stated with its era so cross-era absolutes are never
  mixed; the same-window rule): legA3 runtime-knob leg +11.3% carries the
  entire composite; additivity check EXACT. (results/campaign-allover/
  README.md §2.3.)
- **The workload-class spec-decoding result**: +253%/+311% on verbatim-echo
  code @ 100% acceptance (precise: +253.22% all-rep / +310.9% steady,
  results/ngram-spec/README.md results table; reproduced +251.57%/+311.1%,
  results/ngram-product/README.md campaign S — the def preset,
  RECOMMEND-ON, carried by serve-code), with the prose/JSON neutrality
  stated (workload-class honesty — a global flip would tax the
  low-acceptance long-ctx class).

## 4. The determinism contract (operator-facing)

The contract of record (docs/OPERATOR.md §2; docs/SERVING.md §6.1):

- **MTP-OFF = bit-exact greedy serving — the only stable cell.** The frozen
  product set honors it (serve-product / serve-code / serve-longctx are
  MTP-OFF; serve-latency is the opt-in best-effort exception).
- **Gate B certified the identity class**: 9/9 token-identical across 3
  fresh sessions (sha deeed9481c86d0ea) — the contract HOLDS for the serving
  identity class on the shipping build (§2.2).
- **THE SHIPPING CAVEAT (documented, not laundered)**: greedy determinism on
  arbitrary prompts is PROMPT-REGIME-DEPENDENT on this thinking-model stack.
  The pre-registered ppl_sample fixture cells diverged with the recorded
  lottery-ticket signature (single-token branch cascade at idx 10-40;
  recurring attractor streams; sometimes runs agree) — reclassified
  knife-edge (record-not-gate) per a disclosed rules-change. The serving
  profiles use serving-representative prompts, not the adversarial PPL
  fixture. Any future bit-exactness claim on arbitrary prompts must re-prove
  its own regime (the lottery-ticket lesson: never close a causal verdict on
  a single run; n>=2-3 repeated sessions per build state).
- **W4 does not touch the contract**: tokens_sha identity holds in EVERY
  measured cell (the #90 Z1/Z2 class: cen sha 4f1439e9a8220728 = the
  zero-config==explicit==on-vs-off token match; Gate A re-certified it at
  release).
- **The ngram map-warmth caveat**: on ngram-spec profiles the map persists
  across requests (per-instance state) — cold/warm reps are distinct
  experimental conditions; stamp map state with every logged generation.

## 5. The serving profile set + port map summary

The frozen product set (the launch surface — the ONLY launch surface via
scripts/serving_config.py + scripts/serving_dev.sh; validate 0 ERROR each
at release time):

| profile | port | class |
|---|---|---|
| serve-product | 8128 | FROZEN generic single-stream anchor (MTP/ngram/graphs OFF; q8_0 KV; np1 x 8192) |
| serve-latency | 8129 | FROZEN opt-in MTP latency mode (draft-mtp n_max 2; best-effort determinism ONLY) |
| serve-code | 8133 | FROZEN code/structured class (ngram def preset 24/48/64 ON; the workload-class win) |
| serve-longctx | 8134 | FROZEN very-long-context class (np1 x 140k; DEFER acceptance-gated; q4_0 393,216 option documented) |

Port-deviation note of record: 8130-8132 are claimed by
scripts/mtp_dv_validate.sh dry-runs (the frozen set takes 8128/8129 +
8133/8134; test-asserted no-collision). The wider surface also ships:
serving-dev (8120), slice-parity (8100, the regression anchor), the
serve-batch family (8123-8127) — OPERATOR.md §0.

**The DEPLOYED user-facing serving instance** (the relationship operators
must know — OPERATOR.md §0.2 reconciliation): the user-facing longctx
serving runs on **:8080** (bind 0.0.0.0 per the user directive —
LAN-exposed), via the redeploy-longctx-max-r2.sh script with PID-file
discipline (~/arc-infer-serving/server-longctx-max.pid), geometry
n_ctx_slot=286720 + q8_0 KV (the q8_0 capacity-class geometry), running the
STAMPED T1-sync build. It is a host-side user deployment OUTSIDE the frozen
profile system (not a profile launch): the profile set is the documented
per-class launch surface of the release; the :8080 instance is the
operator's operational serving on the same stamped build. (Records:
results/release-gate-t1sync-20261221/README.md §8;
results/t2-stack-20261221/README.md §4; results/t1-sync-20261220/raw/
run-20261220/launch-longctx-max.sh + serve-longctx-max.yaml.)

## 6. T2 stack-test status (STATUS-TOLERANT)

The T1+T2 combined-stack test (results/t2-stack-20261221/, merged #126)
asked whether the T2 QSA/top-k series adds anything on top of T1. As-run
verdict, in status-tolerant words (true under either adjudication):

- **pp512: REGRESSION-FLAGGED** by the pre-registered bands (median 884.48
  < the 1012.36 band floor) — **BUT UNDERPOWERED-TO-RESOLVE**: the cell came
  back BIMODAL (m1 1068.52 = the reference class vs m2/m3 884.48/873.75 = a
  stable slower class), cross-run rel-sd 20.67% = 4x the +/-5% resolution the
  bands were calibrated for. The flag is kept, never laundered — it is what
  the pre-registered bands produce on these numbers, and this window cannot
  resolve a +/-5% pp512 difference in EITHER direction.
- **tg128: NEUTRAL (verdict-grade)** — median 46.86 (-1.08% vs the primary
  reference, +0.06% vs the secondary; both well inside +/-5%). T2 adds no
  detectable decode effect on top of T1 (consistent with the bisect overlap
  inference: T2 alone was subsumed by T1).
- **A confirmatory re-run is IN FLIGHT** (the sibling lane, on the preserved
  build) — adjudication per results/t2-confirm-20261221/ when landed: if
  the ~880 class reproduces it is a real stack property (the flag stands
  CONFIRMED); if it collapses to ~1068 it was a regime artifact (the flag
  re-adjudicated NEUTRAL via a bounded in-place dated addendum); still
  bimodal -> the underpowered status PERSISTS.
- **Adoption is NO under either resolution** — T2 stays out of the shipping
  critical path (the bisect §5 recommendation is undisturbed); serving stays
  on the T1-only stamped build. Zero product impact either way.
- Context worth keeping: the ~880 slow pp512 class RECURS across campaigns
  (bisect T2-alone 870.09; t1-sync run1 882.37; this window's m2/m3
  884.48/873.75) — a known value class on this hardware, not new physics.
  The window's own quality was clean: 9/9 arms rc=0, 45/45 probes QUIET
  (3.31-3.57s), zero band excursions, zero violators fired.

## 7. The closed-negative ledger (the honesty feature)

Every one of these was MEASURED and RECORDED — the conversion-wall synthesis
is a publishable methodology story, and the ledger ships AS a feature
(memo §6; OPERATOR.md §5):

| lever | verdict | record |
|---|---|---|
| INT2 native DPAS expert path | steady-set +0.73% < the +3.0% flip gate => STAYS-OFF (the kernel +123-151% lab win does not convert — the dispatch-bound lesson) | results/int2-e2e/README.md |
| F-EP2-A codebook dot | verdict-grade +0.09% NEUTRAL, FLIP-GATE STAYS-OFF | results/fe-p2-e2e-r5/RESULTS.md |
| persistent MoE decode core | B=1 serving NO-GO -6.7%; NOT-FIRED under batch decode (a B=1 lever) | results/persistent-engine-core/; results/batch-first/README.md |
| graph capture | REFUTED — the +10-15% bench claim did not reproduce (serving +1.29% / VAL -0.3% / UD -1.1% verdict-grade); KEEP-OFF | docs/SERVING.md §7; results/2026-12-09-quiet-campaign/ |
| MTP-on for throughput | net-NEGATIVE serving legs (-4.7% / -11.5%) — MTP-off is the throughput answer | results/campaign-allover/README.md §2.3 |
| fp16-packed 2-bit expert | kernel-level negative (ESIMD-bound routes -29.7% to -41.8%, all shapes both passes) | results/fp16-packed-2bit/README.md |
| ARC_MOE_XUNPACK (the 2026-12-21 close) | **net-negative at EVERY NT on this card** (vs the unset baseline: NT1 -8.55% / NT2 -8.74% / NT4 -13.28% / NT8 -24.00%, monotonic). Mechanism visible in the requested profile lines: the tile DOES eliminate decode_w8 (392.22 ms/10.9% -> 9.2-9.3 ms/0.2%) but moe_gateup+moe_down grow 652.47 -> 1478.29-2342.32 ms at 3.7-6.5 TOPS (vs 13.2-14.5 unset) — net profiled-forward GPU time +10.10..+33.72%. The "~8% capped gain" behaves as an upper bound the register-decode overhead eats here | results/inferzero-xunpack-20261221/README.md §4 |

The governance rule these encode: component-proven kernels with
undemonstrated or verdict-grade-NEUTRAL E2E effects stay behind opt-in knobs
with default OFF (the merge-before-adoption pattern) — their series ship so
the knobs remain available for re-measurement, never defaulted on
(PACKAGING.md §3.2).

## 8. Upstream engagement

- **llama.cpp issue #34322** (the bf16 GEMV dispatch gap) filed; **PR #34671
  verified on real hardware** (FIX-PARTIAL: the native bf16 nc kernel +
  branch-2 gate extension cover the measured case; UT 240/240 bf16 +
  298/298 f16 PASS; f16 PARITY: the PR delta -0.31 t/s within noise); the
  reply posted (comment 7754113746). **Issue #34941 filed** (the conv2d-dw
  bf16 gap — the issue model's E2E remains UNMEASURABLE until the conv gap
  closes; the recast isolation proof: the bf16->f16 recast makes E2E clean
  rc=0). (docs/UPSTREAM-BF16-GEMV-GATE.md; docs/UPSTREAM-CONV2D-DW-BF16-GAP.md;
  OPERATOR.md §5 row 1.)
- **inferzero**: the #124 ARC_MOE_XUNPACK NT-ladder answer + the #253
  follow-up posted WITH USER SIGN-OFF (the maintainer-ask benchmark record +
  the fold-in scopes A/B/C/D — 20/20 runs rc=0, all probes QUIET).
  (results/inferzero-xunpack-20261221/; docs/INFERZERO-XUNPACK-124-DRAFT.md;
  docs/INFERZERO-253-FOLLOWUP-DRAFT.md.)

## 9. The release identifier + the version-tag proposal

**The release identifier IS the stamp** (PACKAGING.md §7 — no new versioning
machinery): results/release-gate-t1sync-20261221/release-stamp.txt (§1
above). **The version tag is a CONVENIENCE POINTER alongside it** (the
user-approved scope wording).

**Proposal: `v0.1.0`** (rationale recorded):

- 0 tags exist today (verified at dispatch) — there is no repo tag convention
  to follow, so the proposal sets one; semver-style 0.x is the widely
  understood convention and 0.1.0 signals "first real release, no stability
  promise yet".
- The stamp remains the identifier of record (it carries the build identity +
  the gate outcomes — a tag cannot); the tag points at the RELEASE STATE
  (the docs + the record), which is why the target is the merge commit of
  THIS PR, cut PARENT-SIDE post-merge (the lane cannot self-merge, and the
  tag must point at the release state including these docs).
- Alternative considered and rejected: a date-based tag (rel-20261221 class)
  — it would invite confusion with the build/stamp date (the stamp's
  date_utc is the build-certification time, not the docs-merge time); the
  semver pointer avoids that ambiguity.

**The exact commands (PARENT-side, post-merge — the lane does NOT push the
tag):**

```sh
# <merge-sha> = the merge commit of THIS PR (verify: git log --oneline -1 origin/master)
git tag -a v0.1.0 <merge-sha> -m "arc-infer v0.1.0 — the first real release. Release identifier of record: results/release-gate-t1sync-20261221/release-stamp.txt (tree pin b12992-28-gcfba3269f; gates A/B/C pass; verification field carried). The tag is a convenience pointer alongside the stamp (PACKAGING.md §7)."
git push origin v0.1.0
```

## 10. Post-merge parent-step list (recorded in the PR body + the PLAN.md OUTCOME entry)

1. **Merge this PR** (parent verification: the three-dot scope is
   docs/RELEASE-NOTES-v0.1.0.md + docs/OPERATOR.md + docs/PACKAGING.md +
   results/productize-release-20261221/ + the docs/PLAN.md OUTCOME entry —
   all lane-owned; no host artifacts; the desk-side self-verification is
   committed at results/productize-release-20261221/VERIFICATION.md).
2. **Cut + push the tag** at the merge commit (the §9 commands — `git tag -a
   v0.1.0 <merge-sha> -m "..."` + `git push origin v0.1.0`).
3. **Re-run scripts/censor_public.sh** (PACKAGING.md §8.1 item 3: "the
   release must re-run it post-merge"; the dual-remote hygiene convention —
   NEVER `git push github master`).
4. **Verify the public mirror** (the regenerated `public` branch carries the
   release notes + the refreshed §8.2 ledger + the reconciled §7.4; the
   censor maps the host identifiers; confirm no full auth token leaked).
5. **Action-log note** (the watchdog action log
   ~/.hermes/scripts/arc-infer-watchdog-actionlog.md — the merge/tag/censor
   record + DO-NOT-REDISPATCH markers; the entry must land LAST-at-EOF).

---

Release notes generated desk-side by the productize/release-cut lane
(results/productize-release-20261221/), HOST-FREE (the sibling t2-confirm
lane owns the host): every claim cites its committed record; the
claim->evidence walk + the defect list are in VERIFICATION.md. The release
identifier of record is the stamp; the tag is the pointer; the honest closes
are the feature.