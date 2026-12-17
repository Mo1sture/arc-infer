# RELEASE-GATES — the pre-release verification-gate spec (SPEC-ONLY)

STATUS: SKELETON (operator-docs + packaging lane, 2026-12-17; docs/PLAN.md
decision log 13:5xZ dispatch entry). Grows in follow-up commits.

SPEC-ONLY: this doc is the gate spec the FOLLOW-UP HOST MEASUREMENT LANE
executes — the docs lane never runs host commands (zero ssh, no GPU, no
campaigns from this lane; the 13:5xZ dispatch entry's hard constraint). The
format precedent is the batch-first ceremony: scripts/batch_first_campaign.sh
(the instrument) + results/batch-first/PRE-REGISTRATION.md (the committed
decision contract, BEFORE any data). The follow-up lane instantiates this spec
into its own PRE-REGISTRATION.md (the rules-changed-after-data = new-commit
ceremony applies).

Built from memo §7.1 item 5 (docs/PRODUCT-CONSOLIDATION-20261216.md lines
554-559: "Verification gates before the release stamp") + the #90
zero-config-verification lesson + the determinism-contract discipline
(docs/SERVING.md §6.1) + the window-discipline rules
(results/batch-first/PRE-REGISTRATION.md §1-§4).

## 0. Scope + ceremony

**What the gates certify**: the pre-release verification state for the
product-surface release (the 4 frozen profiles + the operator-doc set + the
packaging recipe — memo §7.1 item 5, lines 554-559 "Verification gates
before the release stamp"). The release stamp (docs/PACKAGING.md §7) is only
STAMPED after these gates pass; a deferred gate is stamped DEFERRED with its
reason, never laundered (PACKAGING.md §7.1 `verification` field).

**SPEC-ONLY**: this doc is the gate SPEC the follow-up host measurement lane
executes — the docs lane never runs host commands (zero ssh, no GPU, no
campaigns from this lane). The follow-up lane instantiates this spec into its
own results/<campaign>/PRE-REGISTRATION.md. The ceremony is the batch-first
precedent (results/batch-first/PRE-REGISTRATION.md header): the spec is
committed BEFORE any measurement data arrives; ANY rule change AFTER data
exists is a NEW commit citing the reason, never an edit of the committed file.

**The gate order** (mechanism before rate):

- **Gate A** (§1) — zero-config UNSET-arm verification of the frozen defaults.
  MECHANISM check, window-INDEPENDENT (probe/classify gates, not rates).
- **Gate B** (§2) — determinism probes under the §2.2 contract (OPERATOR.md).
  MECHANISM check, n>=2-3 sessions per build state.
- **Gate C** (§3) — the same-day campaign anchor + window discipline. The RATE
  campaign: the w0 control + window classes + per-arm class stamps + the
  verdict formulas.
- **§4** — the executable arm-matrix + gate-formula spec (the deliverable
  format the follow-up lane instantiates).

**The exit-code convention** (results/batch-first/PRE-REGISTRATION.md §2, the
recorded precedent): **0 = ran; 2 = DEFERRED; 3 = band violation (standing,
after the pre-registered re-run); 4 = device-suspect.** A DEFER is a VALID
stamped outcome — DEFERRED runs are committed as valid records with their
report-only numbers, never dropped.

## 1. Gate A — zero-config UNSET-arm verification of the frozen defaults

**The rule** (memo §7.1 item 5 + the #90 instrument lesson): every frozen
default is verified in the UNSET state — an arm mode that leaves each knob
UNSET (no env var set at all). **Explicit-every-arm instruments never test
the flipped default**: the #89 verifier's `start_server` always passed the
master knob explicitly, so zero-config was never the tested state; the #90
verifier was extended with an `sp=unset` arm mode for exactly this reason
(results/sparse-fa-w4-master-flip/README.md §5). The release's zero-config
claims (the W4 default-ON class, OPERATOR.md §1) are only certified through
UNSET arms.

### 1.1 The eligibility-gate-chain re-trace (before certifying anything)

Re-trace the COMPLETE eligibility-gate chain IN SOURCE at BOTH default sites
(the static initializer + the env-fallback read) AT THE RELEASE TREE PIN —
never from docs (line numbers drift; the chain SHAPE is the invariant). The
#90-era chain (the precedent to re-locate, results/sparse-fa-w4-master-flip/
README.md + OPERATOR.md §1.1):

- `GGML_SYCL_SPARSE_FA` (master) = the **FIRING** gate: `sparse_fa_enabled()`
  returns the master ONLY (fattn-sparse.cpp:17-19); the caller gates on it
  (:472). Master default sites: ggml-sycl.cpp:163 (static init) + :502
  (env-fallback read).
- `GGML_SYCL_SPARSE_FA_T` (T-knob) = the **VARIANT** selector (default-ON
  since #84): sites ggml-sycl.cpp:165 (static init) + :504 (env-fallback).
  `sparse_fa_applicable` gates the T-knob class at :214, stream at :218-220.
- `GGML_SYCL_SPARSE_FA_MARGIN` (256) = tuning (:166/:505).
- `GGML_SYCL_SPARSE_FA_DEBUG` = diagnostic-only, no behavior change (:529/:651).

The exactly-4-knob census (#90): master + T + MARGIN + DEBUG are the ONLY
knobs on the class; shape/physics gates are ELIGIBILITY CONDITIONS, not knobs.

### 1.2 The FIRING-vs-VARIANT recording requirement

Every knob row in the arm matrix records whether the knob **FIRES** (master
gate class — the ON/OFF of the kernel path) or **SELECTS A VARIANT** (T-knob
class — which kernel variant runs when the master is ON). The two classes are
verified by DIFFERENT gate formulas (§1.4): a master knob's UNSET arm asserts
the path's firing state (census FA-op counts); a T-knob's UNSET arm asserts
the variant's behavior class (token identity + the applicable-gate state), not
the path's firing. Conflating the two is the recorded gate-chain error class
(the #90 census instrument lesson).

### 1.3 The Gate A arm matrix (the UNSET arms + their explicit counterparts)

The #90 verifier's geometry is the precedent (master-flip README §5: port
8206, np2@32k ctx 65536, prompt 32736 tok, n_predict=16, DEBUG=1 for census
visibility; P0 preflight np1@8k rc_load=0 rc_client=0 + probes):

| arm | env state | geometry | expected class | gate |
|---|---|---|---|---|
| A0_preflight | (device health) | np1@8k, 512-tok prompt, n_predict=8 | device ALIVE + EXECUTING | rc_load=0 AND rc_client=0; probes QUIET-class (the trivial-kernel RUN rule — the wedge-class trap, PACKAGING.md §6.1c) |
| A1_zerocfg_master | SPARSE_FA master **UNSET**, T UNSET | np2@32k (ctx 65536), n_predict=16, DEBUG=1 | FIRES (default-ON per #90) | census fa_total>0 AND fa_ns2>=100 (the #90 Z1 gate; observed fa_total=300 / fa_ns2=150 = #89 A1 exactly); sha recorded |
| A2_explicit_on | SPARSE_FA=1 EXPLICIT, T default | same as A1 | FIRES, identical tokens | fa_total>0 AND tokens_sha IDENTICAL to A1 (the zero-config == explicit-default identity — the gate's core formula) |
| A3_explicit_off | SPARSE_FA=0 EXPLICIT, T default | same as A1 | SILENT | fa_total==0 (the #90 Z2 gate); sha recorded (the on-vs-off token-match class mirrors #89 A6; the knife-edge caveat applies — §2.4) |
| A4_zerocfg_off_class | FEP2 / INT2 / FP16M / GRAPH-runtime / PERSISTENT / MTP / ngram ALL **UNSET** | np1@8k short generation | all OFF (the frozen posture) | every opt-in path SILENT/OFF-class (no spec acceptance, no persistent-op emission, no INT2/FP16M kernel strings active — the LIB-side census) |
| A5_optin_mtp | MTP explicit per serve-latency (--spec-type draft-mtp --spec-draft-n-max 2) | np1@4k bounded | opt-in arm behaves per class record | the draft mechanism active (acceptance band per results/mtp-posture-memo/README.md §2.3: 0.775-0.788); the arm is REPORTED, not gated on the rate |
| A6_optin_ngram | ngram def-preset explicit per serve-code (--spec-default) | np1@4k verbatim-echo code prompt | opt-in arm behaves per class record | the ngram acceptance class active (the +253.22%/+310.9% band reference, results/ngram-spec/ + results/ngram-product/); REPORTED, not gated on the rate |

A4/A5/A6 carry the FROZEN-POSTURE verification (the memo §1 matrix's OFF
rows are verified UNSET, not assumed) and the opt-in arms' mechanism state
(their rate bands live in the profiles' citations, not re-measured here).

### 1.4 The Gate A gate formulas (the pass conditions)

- **Zero-config identity**: A1 (UNSET) == A2 (explicit=1) — rc 0/0, census
  firing state equal, tokens_sha IDENTICAL where the geometry is
  deterministic (the W3 identity class: sha `e1fa852d239a86bf` for the W4-rate
  arms / `4f1439e9a8220728` for the #90 Z1/Z2 class — RE-COLLECT at the
  release build, never copy from the record: the shas are build-state stamps).
- **Off-class silence**: A3 census fa_total==0; A4 every opt-in path
  SILENT/OFF-class.
- **Census class stamping**: every census output is stamped FIRED / SILENT /
  REPORT-ONLY with the instrument class (long-census n_predict=64 or the
  REPORT-ONLY stamp — the short-census artifact class: a short-census INERT
  reading was a slot-trickle artifact, resolved FIRES-AT-NS8; OPERATOR.md §5
  row 8; results/sparse-fa-w4-ext/README.md C_stack8 + np8probe).
- **Instrument rules** (the #90 record's lessons, carried verbatim):
  - the census runs on the **LIB** (libggml-sycl.so) — an exe-only grep is the
    recorded false-negative class (the #90 census read exe=0 / lib=8 —
    master-flip README §4);
  - the arm_index sibling column is unquoted and comma-joined (giving
    header+1 fields) — a DictReader parse shifts every field after `sibling`;
    use POSITION-BASED parsing on the stable front fields (arm..rc_client) +
    the stable trailing fields (sha/fa_total/fa_ns1/fa_ns2/finite/nkvmax/
    overflow) (master-flip README §5.1 — the schema quirk RECURRED once).
- **Probes**: every arm carries its probe readings + QUIET/MARGINAL class
  stamp (the Gate A arms are mechanism gates — their probe classes are
  recorded, the verdict is the mechanism state, not a rate).

## 2. Gate B — determinism probes under the §2.2 contract

[STUB — memo §7.1 item 5 + docs/SERVING.md §6.1. Content: n>=2-3 repeated
sessions per build state (never close on one run — the lottery-ticket lesson:
stock PASS 3/3 then DIVERGED 3/3 ten minutes later, same protocol/window);
the MTP-off cell (the only stable cell; MTP-on = best-effort); the probe
command pattern (eval_harness.py determinism --repeats 3 --n_predict 64;
cache_prompt=false + explicit temp0/seed per request); the pass formula
(token-identity across sessions; the fixture-protocol discipline); the
build-state stamping requirement (each session stamped with the tree/build
state — a determinism verdict is per build state, never cross-state).]

## 3. Gate C — the same-day campaign anchor + window discipline

[STUB — memo §7.1 item 5 + results/batch-first/PRE-REGISTRATION.md §1-§4.
Content: the w0 control (llama-bench -ngl 99 -fa 1 -p 512 -n 128 -r 3 — the
SAME metric class as the campaign anchor being compared; a pp-class anchor
silently shifts the gate); the floor (tg128 >= 40 t/s; w0 < 40 => REPORT-ONLY
cap, the L-campaign precedent w0 39.70 fired as written); the window classes
(QUIET <=6.2s / MARGINAL <=12s / else DEGRADED — the canonical sha256-1GB
probe battery); the acquisition rule (2-consecutive + sibling clear + the
180-min deadline fallback to the best STABLE window with an HONEST class stamp,
never laundered); per-arm class-post stamps = CAMPAIGN TRUTH (acquisition
stamps are not — the mid-campaign-degradation rule); the violator re-run
budget (ONE pre-registered re-run per violator, suffix -b2, replaces its base;
max 2 per campaign; a standing violation => rc=3 DEFER, never laundered); the
DEFERRED-is-a-valid-outcome rule.]

## 4. The executable arm-matrix + gate-formula spec

[STUB — the deliverable format (the batch-first PRE-REGISTRATION §7 table
pattern): the arm-matrix table (arm id / geometry / env state / expected
class / prior reference), the gate formulas (explicit pass/fail conditions per
gate, with the citation of the rule's origin), the stamp inventory (the files
the campaign must commit: arm_index.csv, per-arm response jsons, server logs,
window_class.txt, w0_value.txt, w0_gate.txt, stack.txt, census-*.txt,
probes.log, e2e.done), the sibling ps-check requirement (the chunker
workstream signatures: docker/wine/qemu patterns — three-way attribution),
and the honest-close rule (rule-8: missing/failed cells are stamped with their
explicit reason, never laundered into a neutral).]