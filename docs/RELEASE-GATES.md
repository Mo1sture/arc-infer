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

[STUB — what the gates certify (the release stamp in docs/PACKAGING.md §7 is
only stamped after these pass); the ceremony (this spec committed BEFORE the
campaign; the follow-up lane's PRE-REGISTRATION instantiates it; any rule
change after data = a new commit citing the reason); the exit-code convention
(0 ran / 2 deferred / 3 standing band violation / 4 device-suspect —
results/batch-first/PRE-REGISTRATION.md §2).]

## 1. Gate A — zero-config UNSET-arm verification of the frozen defaults

[STUB — memo §7.1 item 5 + the #90 instrument class. Content: the UNSET-arm
rule (an arm mode that leaves each knob UNSET — explicit-every-arm instruments
never test the flipped default; the #90 verifier's sp=unset arm precedent,
results/sparse-fa-w4-master-flip/README.md §5); the complete
eligibility-gate-chain re-trace requirement at BOTH default sites (static
initializer + env-fallback read — ggml-sycl.cpp:163/:502 master + :165/:504
T-knob class sites; re-locate at the release tree pin, never from docs); the
FIRING-vs-VARIANT recording requirement per knob; the arm matrix (UNSET arm +
explicit arm per frozen default: SPARSE_FA master ON, _T variant ON, MARGIN
256 tuning, DEBUG diagnostic-only, FEP2/INT2/FP16M/GRAPH/PERSISTENT/MTP/ngram
OFF); the gate formula (unset == explicit-default behavior; tokens_sha
identity; the census FIRED/SILENT class stamping rule incl. the short-census
artifact lesson — n_predict=64 long-census or REPORT-ONLY stamp).]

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