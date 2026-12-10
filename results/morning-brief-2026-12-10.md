# arc-infer MORNING BRIEF — 2026-12-10 (05:50 PST / 13:50Z)

> Living snapshot of the autonomous overnight run. **This brief is a reporting
> checkpoint, NOT an exit** — the pipeline continues (parent loop + change-gated
> watchdog). Board at write time: master `66b257b`, 0 open PRs, 1 active lane
> (quality-axis imatrix, host CPU), F-EP2-impl held for host serialization.

## 0. Headline

**The ALL-ON composite campaign landed VERDICT-GRADE overnight** (PR #61,
run-20261210T075500Z, fully quiet window — 30/30 probes 5.29–5.70 s):

- **Composite (stock → all landed levers ON, one build): 40.89 → 44.43 t/s
  tg128 = +8.7%** (drift 3.0%, mirrored arms, both passes agreeing).
- **Decision band: `BELOW-50-60-CLASS (further kernel work needed)`** —
  parser reports, user decides (PROTOCOL §6). The engine stands at ~44.4 t/s:
  below the 50–60 band, far below the ~85 t/s (2× incumbent) exit-anchor
  class. The bar was NOT crossed with landed levers.
- **MTP is net-negative on the composite build**: legB1 MTP_DV fusion prize
  −4.7% (vs +4.1% prior) and legB2 MTP-on vs no-MTP −11.5% (vs −4.4% prior) —
  the value question reads MORE negative on all-on, verdict-grade.
- **F-EP2 (different-arithmetic expert dot) was designed overnight** (PR #62):
  the recorded biggest remaining kernel lever (lab ceiling +63.6–67.3%), with
  an honest conversion band of **E2E +3–8% (44.43 → ~46–48), ceiling case
  +10–12% (~49–50) — F-EP2 alone does NOT cross the 50 band**; batch-serving
  stays on the forward path.

Three campaign runs, all honest: run-1 MARGINAL-flicker DEFERRED (+10.0%
report-only), run-2 transient-DEGRADED DEFERRED (+12.6% report-only), run-3
QUIET → COMPLETE verdict-grade. No degraded data was ever stamped as a
verdict; all three tell one consistent story (§5 of the record).

## (a) Decisions synopsis — merged records

Late 2026-12-09 (context; all merged):

- **#43/#45** — determinism bisect: config bundle RULED OUT (step 1), then the
  step-2 confirm REVISED the verdict — stock INTERMITTENT (PASS 3/3 once,
  DIVERGED 3/3 ten minutes later, same protocol/window), patched systematic →
  product answer = **determinism-sensitive serving is MTP-OFF (only stable
  cell), written into SERVING.md §6.1**; bisect campaign SKIPPED per user.
  Same batch: **graph-capture claim REFUTED** (verdict-grade −1.1%, drift 0.0%
  → KEEP-OFF solidified on all 3 paths) + slot-state API contract LIVE-VERIFIED
  (handoff step 7 CLOSED). Record: results/2026-12-09-quiet-campaign/.
- **#46/#47** — docs: Phase 2 continuation resume prompt + resume decisions +
  SERVING.md §6.1 determinism caveat.
- **#48** — converter tier-1 COMPLETE: S1–S5 pipeline on the real artifact,
  split GGUF pair emitted (UD-style topology), S4 gates PASS, S5 load+bench+PPL
  verified, 46/46 fixtures. Q2_K fallback mode: decode parity vs UD within
  0.1% (40.50 vs 40.53 t/s), **+12.2% PPL delta = the measured no-imatrix
  cost**; imatrix follow-up deferred then (corpus staged). Record:
  results/converter-tier1/.
- **#49** — docs: post-PR#48 decisions (host cleanup executed, imatrix
  deferred, item #4 resumes).
- **#50** — structured-output/tool-call parity CLOSED: JSON/JSON-Schema/enum/
  tools/streaming = live-verified PARITY (34 probe cells); EBNF/regex =
  mapped-only (GBNF ::= stricter; regex anchored-subset w/ silent relaxation).
  ZERO kernel work — CPU-side GBNF parse + sampler masking. Record:
  results/structured-output-parity/.
- **#51** — expert-path census + verdict-grade gather restructure: **+20.9–25.5%
  lab** (quiet window); integration deferred = F-EP1. Record:
  results/kernel-expert-path/.

Overnight 2026-12-10 (the autonomous run):

- **#52/#53/#54** — design fan-out: sparse-FA + MTP draft-verify designs of
  record with self-contained implementation briefs + consolidation. Records:
  results/sparse-fa-design/, results/mtp-draft-verify-design/.
- **#55** — **F-EP1 merged**: v3 bitwise-exact production integration into the
  MMVQ IQ2_XXS dot; **E2E verdict-grade +1.8% t/s, tok/J 2.05→2.10**
  (sub-expectation vs +3–4% lab — F-EP1's ~50% lab→production conversion
  factor is now the base rate for F-EP2 banding). Parent re-ran S1/S2 fresh
  green + recomputed gate arithmetic pre-merge. Record: results/kernel-fep1/.
- **#56** — **MTP fused draft-verify merged**: **+4.1% vs stock-MTP
  verdict-grade**, tok/J +10.6%; **MTP recorded net-NEGATIVE vs no-MTP
  (−4.4%, protocol-specific)**; V-D DIFFER documented (MTP-on not bitwise;
  MTP-off contract holds). Record: results/kernel-mtpdv-impl/.
- **#57** — **sparse-FA merged (kernel backlog's last item)**: W1 ctx-ladder
  NEUTRAL (decode is not KV-bandwidth-bound — the long-context prize is
  memory traffic, ~0–2% single-stream; batch-serving = W4/W5 unmeasured),
  W2 TOP_K_MASK SYCL kernel (census −220 nodes verified, bit-exact 74/74),
  W3 determinism compaction (6/6 token-sha, 91/91 contract). Record:
  results/kernel-sparsefa-impl/.
- **#58** — composite campaign package (prep-only, dry-run-validated 4/4).
  Record: results/campaign-allover/PROTOCOL.md.
- **#59/#60** — **W2 amendment**: quiet-window re-stamp gives the honest
  product number **+4.66% VERDICT-GRADE** (control anchor 43.76 t/s, probes
  5.31–5.62 s); the original +15.7% was degraded-window-amplified ~3.4× and
  is superseded in place (PLAN.md annotation, PR #60). Records:
  results/kernel-sparsefa-impl/ §9 + raw/w2e2e-amend/.
- **#61** — **composite EXECUTED** — the headline of §0 above. Record:
  results/campaign-allover/README.md + run-20261210T075500Z/verdict.json.
- **#62** — **F-EP2 design of record**: F-EP2-A int8 codebook dot (expanded-
  sign table + XOR two's-complement pack + dot4-class MAC, bitwise-exact
  contract, overflow-proof by construction — codebook bounds {8,25,43}
  machine-checked 0/768 violations); XMX/DPAS rejected by tile-utilization
  arithmetic (dp4a is emulated on LZ — neither format rides a hardware dot
  today); MTP-DV sync mandatory in the same patch; variant ladder V0→V1a-d
  with pre-registered gates. Record: results/fe-p2-design/README.md.

## (b) PERF LEDGER — verified stamped numbers only

Cross-window absolutes are NOT comparable; only same-window A/B ratios are
verdict-grade. (The composite's stock-pin read 40.19–40.89 t/s inside the
neighbor-VM-paused ultra-quiet window — quieter than the standing quiet band;
the machine-best 42.41 below was a different window.)

| # | number | grade | window/record |
|---|---|---|---|
| machine-best stock decode | 42.41 t/s tg128 (42.31 tg512); serving-MTP protocol 47.1–47.3 @ acceptance 0.775–0.788 | stamped | results/2026-12-09-quiet-campaign/ |
| router fusion (S2) | +7.4% tg128 | verdict-grade | results/2026-12-09-quiet-campaign/ |
| F-EP1 expert dot | +1.8% E2E t/s; tok/J 2.05→2.10 | verdict-grade | results/kernel-fep1/ |
| MTP fused draft-verify | +4.1% vs stock-MTP; tok/J +10.6%; **−4.4% vs no-MTP** | verdict-grade | results/kernel-mtpdv-impl/ |
| W2 TOP_K_MASK | **+4.66%** (the +15.7% was degraded-amplified ~3.4× — superseded, PR #59/#60) | verdict-grade | results/kernel-sparsefa-impl/ §9 |
| sparse-FA W1 ctx-ladder | NEUTRAL (decode not KV-bandwidth-bound) | measured | results/kernel-sparsefa-impl/ |
| sparse-FA W3 determinism | 6/6 token-sha, 91/91 contract | PASS | results/kernel-sparsefa-impl/ |
| **ALL-ON COMPOSITE** | **40.89 → 44.43 t/s tg128 = +8.7%**; runtime-knobs +11.3% carries it; tree-delta+F-EP1 flat −2.3%; additivity EXACT | verdict-grade, QUIET | results/campaign-allover/run-20261210T075500Z/ |
| composite serving legs | legB1 MTP_DV −4.7%; legB2 MTP-on vs no-MTP −11.5% | verdict-grade | same |
| composite tok/J | all-on 2.01–2.09 vs stock 1.89–1.92 (+~8%, proportional) | verdict-grade | same |
| F-EP2 expected band | E2E +3–8% (~46–48), ceiling +10–12% (~49–50) — NOT crossing 50 alone | design-of-record band | results/fe-p2-design/README.md |

## (c) COMPOSITE CAMPAIGN — MEASURED (not estimated)

Verdict exists: `results/campaign-allover/run-20261210T075500Z/verdict.json`
— `"verdict": "COMPLETE"`, `"campaign_window": "QUIET"`,
`"decision_class": "BELOW-50-60-CLASS (further kernel work needed)"`,
`all_on_mean_tg128 = 44.43`, anchor arm 40.19 ≥ 34.9 gate. Two earlier runs
are committed as valid DEFERRED records (report-only +10.0% / +12.6%). The
decision number is real and quiet-stamped; what it DECIDES (exit-anchor
re-decision) is the user's per PROTOCOL §6 — see (d1).

## (d) Recommendations awaiting ratification

1. **Exit-anchor re-decision** — the composite band is now measured: 44.43 t/s
   = BELOW-50 class. Per PROTOCOL §6 the parser reports and the user decides.
   Recommended path (already the de-facto queue): record + continue kernel
   work — F-EP2-impl next (design merged), then batch-serving W4/W5; re-take
   the anchor question after the next lever lands. Alternatives: re-set the
   ~85 t/s anchor, or declare a lower product bar.
2. **MTP serving posture** — legB data is now verdict-grade and MORE negative
   on the composite build (B1 −4.7%, B2 −11.5% vs the −4.4% prior).
   Recommended: **MTP-off as the throughput-serving product posture** (also
   the only determinism-stable cell, SERVING.md §6.1). MTP-on remains the
   latency/acceptance-protocol option (47+ t/s @ 0.78 acceptance) pending the
   posture memo (queued docs batch — legB data is its input).
3. **Quality-axis GO** — already dispatched and IN FLIGHT (no decision
   needed; status in (e)). First per-tier imatrix artifact; per-tier PPL rows
   follow after it lands.
4. **F-EP2 as next kernel lever** — design merged (#62), implementation
   brief-ready; honest band says it does not cross 50 alone, so it is a
   stacking-lane item, not a silver bullet. Recommended: dispatch F-EP2-impl
   as the next GPU lane the moment the imatrix lane releases the host.

## (e) Queue state + next dispatches + blocked on user

**Active lane — quality-axis imatrix (host CPU, task-0, worktree
`quality-axis-imatrix` @ 9a0dd87):** T2 imatrix generation on the host,
CPU-only (−ngl 0). Overnight timeline, all evidence-committed: conversion
PASS (1099 s, 59.98 GB, 912 tensors) → pass-1 77-min pathology hard-stopped
10:25Z (explicit-PID ceremony) → tail relaunch → window-0 measured 389.34 s
fast-class → **pit-check FIRED 13:16:20Z** (window-1 single-thread-spin class
confirmed: main 94.8% CPU / workers futex-sleep / zero progress signals) →
**skip-restart COMMITTED 13:35Z** (`--chunk 2` geometry, windows 2..82 =
81/83 = 97.6% corpus coverage; window-1 exclusion documented as a
host-budget pathology class reproducible across two processes, not corpus
content; reduction rejected per pre-registered rules — 97.6% coverage IS the
honest artifact). First checkpoint PROVEN (imatrix_t2.gguf.at_5, 13:48Z);
live process verified 13:50Z (pid 638708, 101% CPU). Projection ~22:40Z;
guards armed: 16:00Z pass-line recheck, per-poll health sampling, Q1 disk
guard. Decision-rules lineage v2→v3.1→v3.2 pre-registered — the child
out-disciplined the monitor exactly as the contract intends.

**Next dispatches (in order):**
1. **F-EP2-impl** — HELD until imatrix lands (host serialization: 3 vCPUs,
   GPU contention). Design-of-record brief is in results/fe-p2-design/;
   dispatch as sole host-GPU owner on lane completion.
2. **MTP serving-posture memo** — parent docs batch; input data now exists
   (composite legB −4.7%/−11.5% + the −4.4% prior + SERVING.md §6.1).
3. **W4/W5 batch-serving sparse FA** — the unmeasured long-context prize
   (campaign-allover §2.4's own reading keeps batch-serving on the forward
   path); design exists (results/sparse-fa-design/), measurement lane after
   F-EP2.
4. **Quality-axis extra tiers + per-tier PPL** — after the imatrix artifact
   lands and is gated.

**Blocked on user:**
- **GitHub PAT for the upstream bf16-GEMV filing** — stored PAT 401-re-verified
  dead; filing draft ready at docs/UPSTREAM-BF16-GEMV-GATE.md (options: fresh
  PAT, manual paste-filing, or browser-session filing). Not blocking any lane.
- Ratifications in (d1)/(d2) at convenience — the loop proceeds on the
  recommended path meanwhile (autonomous-mode directive; morning brief is the
  ratification checkpoint).

**Mechanics:** change-gated cron watchdog (nominal ticks, last substantive
action 09:02Z = PR #62 verify+merge + worktree cleanup) + in-session heartbeat
(~25-min sleeper) — both current. Post-brief: pipeline continues, no stop.

## ADDENDUM (16:05Z — post-write developments, same living-snapshot spirit)

- **Q1 emergency lever EXERCISED + PARENT-RATIFIED** (14:47Z): at df=24G the
  child deleted regenerable VAL-split DUPLICATES (4 parts; originals intact,
  logs preserved, restore recipe recorded) → df 74G free; Q1 pinch retired.
  Pre-registered lever, reviewed against criteria and ratified under the
  standing recommended-path authority; user-veto-able (rejection cost = rerun
  the restore recipe). Commit 79c1f97.
- **Rules lineage v3.3** (1bf8b4f): 16:00Z recheck decision tree + .at_30
  checkpoint + 04:00Z outer bound pre-registered before the recheck fired.
- **BAND(3) FIRED 15:42-15:48Z — supersedes the §(e) 97.6% projection**: the
  spin-class pathology RECURRED at the second corpus position → child executed
  STOP-AND-USE-PARTIAL with the verified .at_10-state imatrix at **12.3%
  coverage** (= the reduce-formula clamp[12,45] floor — the system landed
  exactly on its pre-registered boundary), verdict scoped corpus-limited.
  The 81-window full run was abandoned by decision tree, not improvisation.
- **Tail restarted into QUANTIZE**: IQ2_XXS requant on the partial imatrix,
  12.2 GB output @15:58Z and growing (branch synced 8cf8b6b). Next anchors:
  quantize completion → T2 record/PR → parent verify/merge → **F-EP2-impl
  releases from hold**.
- Quality-axis honesty note: the +12.2% PPL delta verdict will be the
  PARTIAL-coverage kind (12.3%); weaker evidence than a full-corpus run,
  recorded as the rules dictate rather than chased past the spin pathology's
  unbounded cost.
