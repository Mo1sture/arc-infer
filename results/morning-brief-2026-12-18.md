# arc-infer MORNING BRIEF — 2026-12-18 (05:50 PST target; produced 07:0x PST by the watchdog recovery)

> Living snapshot of the autonomous run. **This brief is a reporting checkpoint,
> NOT an exit.**
>
> **RECOVERY PROVENANCE**: the 05:50 PST one-shot (`a9c5f5ba24d4`,
> arc-infer-morning-brief-20261218) was **BLOCKED at pre-dispatch validation** —
> its `deliver` value was the literal string `local:local-8820d6...` with
> `origin: None`, rejected as "delivery platform 'local' is not a known cron
> delivery target"; **no LLM call ran** and the one-shot repeat burned
> (state=completed, enabled=False, execution a8022a11 failed 05:50:53). This
> brief was therefore produced by the 06:32 PST watchdog tick (execution
> 688ec7e944b84abeb2098eb4079a0156) ~1 hour late; the 20261219 one-shot was
> recreated and its record surgically restored to the working deliver form
> after the verify-after-create dump caught the CLI re-fabricating the broken
> literal (see §f), and the failure mode is recorded in the skill. Board at write time: master `4237904` ==
> origin/master, **0 open PRs** (Gitea API HTTP 200, empty list), **0
> worktrees** (main checkout only, porcelain clean), **0 arc-infer lanes in
> flight** (delegate_task list 0). Host: passive idle-check only (load 0.11,
> 42G free, serving PID 304837 on :8080 /health {"status":"ok"}, dmesg
> wedge/timeout count 0, RAM 12G available, up 2d10h = the 12-16 ~03:50Z boot
> — the RAM-16G event; QUIET windows attainable and attained: last-night
> campaigns ran 3.37-4.04s probes). Previous briefs on record: 2026-12-10,
> 2026-12-12, 2026-12-16, 2026-12-17.

## 0. Headline

**The upstream prefill gap is ATTRIBUTED, and the fix is a 4-commit cherry-pick
away — your call.** Four lanes landed since the last brief (#118 operator-docs +
packaging; #119 the #34941 re-verification with the upstream reply POSTED; #120
the engine-vs-master-era A/B → NO MIGRATION; #121 the prefill-bisect). The
story arc is complete: the master-era tree (e2dd959de) decodes 22% SLOWER than
our engine tree but prefills 42% FASTER; the bisect attributes the entire
prefill gain to the **T1 XMX/GEMM series** (e07f2c6cb + 6e782a1e6 +
399702005 + ef7927ca1) — **+45.70% pp512 in-window, +6.66% tg128, QUIET
verdict-grade** — because the base tree's ESIMD grouped GEMM lacked the
IQ2_XXS/IQ2_XS format specializations that the UD model's routed experts need.
The record's sync plan: cherry-pick the T1 series onto the engine tree (~0
adaptation, ONE tests-only conflict), expected pp512 ~1065 / tg128 ~46.9,
anchors re-baselined post-switch. **The serving tree was NOT switched** — that
is the standing user steer (§d item 1). Everything else on the board is idle or
user-gated; nothing is stalled.

## (a) Decisions + landings since the 2026-12-17 brief (PLAN.md citations)

| when (UTC) | what | record |
|---|---|---|
| 12-17 13:5xZ | operator-docs + packaging lane DISPATCHED (the 12-17 brief turn; boundary pre-approved first action) | PLAN 13:5xZ entry; worktree product/operator-docs |
| 12-17 ~14:4xZ | **LANE LANDED + MERGED (#118 → `11b8b82`)**: the §1 frozen profile set (serve-product 8128 / serve-latency 8129 / serve-code 8133 / serve-longctx 8134 + t_product_profiles tests), OPERATOR.md §0-§5 (knob-semantics incl. the #90 FIRING-vs-VARIANT gate chain, determinism contract MTP-OFF, capacity + performance maps), PACKAGING.md §1-§8 (release-stamp formalized; the silent-FP32 trap section), RELEASE-GATES.md §0-§4 **SPEC-ONLY** (Gate A zero-config UNSET-arm / Gate B determinism n≥3 / Gate C same-day anchor); suite re-run parent-side 151/151 | PR #118; docs/OPERATOR.md, PACKAGING.md, RELEASE-GATES.md; PLAN 14:3xZ OUTCOME |
| 12-17/18 | **USER DIRECTIVE**: the upstream issue got a reply (arthw) — re-verify on B50 + reply | PLAN 06:2xZ entry (mission line) |
| 12-18 06:2xZ | **#34941 re-verification LANDED + MERGED (#119 → `3ad9c04`)**: B50 gold run on arthw's exact build (e2dd959de stamp-identical; exact cmd rc=0, pp512 801.39±9.88, tg128 32.53±0.65) + control arm (engine tree pre-#34164 = conv2d-dw fix DORMANT; First-Bad-Commit attribution confirmed) + **reply POSTED** comment 7832248039 after user sign-off 'b' (read-back verified) | results/ upstream-reverify record; docs/UPSTREAM-CONV2D-DW-BF16-GAP.md |
| 12-18 07:2xZ | **engine-vs-master-era A/B LANDED + MERGED (#120 → `b41e65f`)**: NO MIGRATION verdict — engine tg128 42.74±0.44 vs e2dd 33.33±0.67 = **-22.02% for e2dd (primary → the engine tree STAYS the serving build)**; e2dd pp512 1032.88±3.20 = **+42.05% (secondary → the prefill-bisect candidate)**; QUIET verdict-grade (15/15 probes 3.53-3.76s), pre-reg committed pre-data (84f5629 07:16:36Z < run 07:18:15Z) | results/engine-ab record; PLAN 07:2xZ OUTCOME |
| 12-17 23:4xZ | user "dispatch" directive → **prefill-bisect lane** dispatched (the #120 follow-up) | action-log 00:38Z..11:2xZ entries |
| 12-18 10:4xZ | **PREFILL-BISECT OUTCOME** (the lane closed 02:35 PST; the parent's merge path hit the approval gate at 02:38:58 and TIMED OUT 02:43:58 with the user absent — the **watchdog verified + merged #121 → `4237904` at 11:17:23Z under backstop merge authority**: head match, 73-file lane-owned scope, offline recompute digit-exact 14/14 parser-fidelity + 8/8 verdict deltas, QUIET labels verified, pre-data ceremony, JIT-violator protocol honest, OUTCOME last-at-EOF) | results/prefill-bisect-20261218/; PLAN 10:4xZ OUTCOME; action-log 11:2xZ entry |
| 12-18 13:50Z | **THE 20261218 BRIEF ONE-SHOT BLOCKED AT DISPATCH** (deliver-config bug, above) → **watchdog recovery**: this brief committed, the 20261219 one-shot recreated with the verified form, the skill patched with the failure mode | this file; action-log (this tick's entry) |

## (b) Perf / verdict ledger — what moved since the last brief

### The prefill lever (the headline; record results/prefill-bisect-20261218/)

- **W1b2 (the verdict window, -b2 clean, rel-sd 0.44%): T1 = pp512 1065.02±4.66
  vs in-window engine 730.99±18.62 = +45.70%; tg128 46.90±0.58 vs 43.97±0.48 =
  +6.66%.** Both LEVER gates PASS (pp512 ≥ +10%; tg guard ≥ -5%).
- W1: full-tree e2dd reproduces the gain in-window (+44.64% pp512, within drift
  of #120's +42.05%); T1 tg +7.36%; the W1 t1 pp512 arm is the contaminated
  base reading (first-use JIT compile of the new kernel image, rel-sd 81.49%) —
  kept, NOT laundered; the pre-registered -b2 re-run replaced it per ceremony.
- W2: T2 (QSA/topk cluster, 3 commits) = +18.43% pp512 / +2.93% tg128 —
  LEVER-class alone but **SUBSUMED by T1** (full-tree e2dd ≈ T1 alone); T3
  residual NOT-NEEDED per the pre-reg clause.
- **Mechanism (source-evidenced)**: the base tree's ESIMD grouped GEMM
  (fused-gemm-esimd.cpp @ 0570c9701) lacked IQ2/q2_K/q2_0 format
  specializations; upstream 6e782a1e6 adds block_iq2_xxs/xs/s + q2_0 — and the
  UD serving model's routed experts ARE those formats, so prefill expert matmuls
  move onto the XMX grouped-GEMM fast path.
- **Sync plan (the record's deliverable)**: cherry-pick e07f2c6cb → 6e782a1e6 →
  399702005 → ef7927ca1 onto the engine tree, in tested order. ONE conflict
  total (tests/test-backend-ops.cpp, HEAD-side empty, measurement-neutral under
  GGML_BUILD_TESTS=OFF); adaptation ~0 (the engine never touched the
  fused-gemm/layout/esimd files since base). Expected post-switch: pp512 ~1065
  / tg128 ~46.9 on this model+geometry; **anchors re-baselined post-switch**
  (historical bands are pre-series). Known risk: one-time first-use JIT compile
  at the first MoE prefill after a switch (driver-cached process-to-process —
  proven by the -b2 clean re-run; a serving restart absorbs it). Total serving
  downtime across the lane: ~11 min vs the 45-min budget.
- **Honest note (non-gate)**: the record's drift prose says cross-window
  engine-baseline drift +4.3%; independent recompute gives +4.41% (W1 denom) /
  +4.22% (W1b2 denom) — inside the record's own ~±5% measurement-resolution
  framing; verdicts are in-window-referenced either way. Carried for the parent's
  awareness (a bounded in-place prose amend remains available if precision is
  ever wanted; NOT required).

### The engine-vs-master-era A/B (#120 — why the engine tree stays)

- Primary: engine tg128 42.74±0.44 vs master-era e2dd 33.33±0.67 = e2dd
  **-22.02%** on decode → NO MIGRATION; the engine tree remains the serving
  build. Secondary: e2dd pp512 1032.88±3.20 vs engine in-window 727.10±22.40 =
  **+42.05%** prefill → became the bisect that produced the lever above. The
  two lanes together say: keep the engine tree, take the T1 series.

### Unchanged anchors / ledgers (carry forward)

- Serving anchor (f16-avx2 baseline, build 653ee8573): **tg128 45.16±0.08 /
  pp512 741.44±8.73** — unchanged since 12-13; the bisect's in-window engine
  readings (730.99/43.97) are consistent with it. Post-sync re-baseline is the
  user-gated follow-on (§d item 1).
- W4 sparse-FA ladder (zero-config since #90): +11.63/+34.84/+53.88% @32k/64k/96k
  np2; capacity frontier f16 ≤262,144 / q8_0 286,720 (20.44 t/s) / q4_0 393,216
  (17.69 t/s); batch-capacity +8.6% plateau at np4.
- Batch-first (lane C): acceptance-dependent ngram bands (+262.82%/+273.05% echo
  class; -1.62%/-0.05%/-11.01% low-acceptance long-ctx) — per-class opt-in as
  ratified.
- tok/J: decode 0.845 pkg-rail (healthy state); MTP-off = the throughput-serving
  product answer. Quality axis parked (8a); HF source kept (7a).

## (c) The prefill-lever story — plain-English status

Upstream has been ~42% faster at prefill than our engine tree for a while
(measured same-window in #120). This night's bisect asked WHICH upstream commits
cause it, and the answer is one tight series: four SYCL GEMM/XMX commits that
teach the grouped-GEMM ESIMD kernel the IQ2 format specializations our quantized
model's experts actually use. Without them, prefill expert matmuls fall off the
XMX fast path; with them, prefill jumps +45.70% in-window (and decode improves
a further +6.66% — the series is not prefill-only). T2 (a QSA/topk cluster)
also helps alone (+18.43%) but adds nothing once T1 is in. The cherry-pick is
pre-validated: ~zero adaptation, one tests-only conflict, expected pp512 ~1065
/ tg128 ~46.9. What is NOT done: the serving tree still runs the pre-series
engine — switching is a build + short downtime + anchor re-baseline, i.e. a
host-window decision, which is why it waits on you (§d item 1) rather than
being dispatched autonomously.

## (d) Recommendations awaiting ratification (answer in terse codes, e.g. "1 go 2 defer 3 after")

1. **Sync-plan execution — cherry-pick the T1 series onto the engine tree +
   verify + switch serving + re-baseline the anchor** (the #121 record's own
   deliverable; expected pp512 ~1065 / tg128 ~46.9 = the biggest single lever
   since W4; one tests-only conflict; ~0 adaptation). **RECOMMEND: GO.** Cost of
   override ~zero (no lane dispatched yet). The serving switch is the
   user-owned part (short downtime + anchor re-decision); the cherry-pick +
   build-verify + bench legs can run as one lane with the switch as its gated
   final step.
2. **T1+T2 combined stack test** (the record's "decisive future-lane test"; T2
   alone is subsumed, so the expected marginal value is small). **RECOMMEND:
   defer**, or fold into item 1's lane as an optional add-on measurement within
   the pre-registered 3-unit stack cap (same window, no extra host time).
3. **Release-gate verification lane** (RELEASE-GATES.md §4 instantiation: Gate
   A zero-config UNSET-arm, Gate B determinism n≥2-3 sessions MTP-off, Gate C
   same-day anchor) — **RECOMMEND: run AFTER item 1** so the gates stamp the
   build that actually ships (running them pre-switch and re-running post-switch
   would burn two QUIET windows). Needs your GPU-window approval + sibling
   ps-checks covering the chunker docker/wine/qemu signatures.
4. **Standing user-owned items (no action needed now, listed for completeness)**:
   BIOS PL1 15W persistence (user-side console lever — NOTE the host booted
   12-16 ~03:50Z; if the BIOS was never set to 15W/128s, the 12-12 runtime
   tuning reverted at that boot; measured bands are excellent regardless —
   last-night probes 3.37-4.04s, better than the post-tuning 12-12 band);
   B2-lite (deferred, available on steer); named follow-ups NOT armed
   (real-trace ~100k agentic ngram, W4 census via llama-bench, JSON-escape
   lever #33299 class-break); quality axis stays parked (8a); HF source kept
   (7a).

## (e) Queue state — what waits on whom

- **IN FLIGHT**: nothing arc-infer. The board is idle at master `4237904` with
  0 open PRs / 0 worktrees / 0 lanes; cap 3 with **0 arc-infer children used**.
  The sibling chunker workstream holds live RPi/x64 lanes in another session
  (deleg_1b6c8a61 #446 C12-thread x64 stochastic-crash hunt [wt-c12446,
  hunt/446-c12-stochastic, dispatched 06:16:46], deleg_f7c8c365 #397 x64 PE
  re-protect [wt-pe397], deleg_d1d05437 trio #458 ENCSCOPE-inc3 / a64 realbin
  wave / #459 sqlite3 db-open [aged out of the monitor window 06:01],
  deleg_76cad998 K1 keyed-layer [aged out]) — cross-reference only,
  DO-NOT-ADOPT; their host usage is CPU/x64-testing, nothing measurement-armed
  on 5.45's GPU beyond what is attributed above.
- **Waits on user**: the §d asks (sync-plan execution = the serving-switch
  decision; release-gate lane = GPU-window approval); BIOS PL1 (console); B2-lite
  + named follow-ups (steer). Nothing else is user-gated; nothing is stalled.
- **Off-roadmap** (measured closes, do NOT re-tread): single-stream op
  micro-optimization, graphs, the 85 t/s chase, W4 beyond the frontier, MTP-on
  throughput, B=1 architectural rethink, the persistent MoE op at B>1
  (NOT-FIRED), F-EP2 (neutral, default OFF), T2-alone stacking (subsumed).

## (f) Orchestration

- **Watchdog e0d367e29d15**: healthy — this run dispatched on time (scheduled
  06:32:01, monitor changed 06:32:50 on active_children 4→2); last run 06:02:01
  ok; failure_streak 0 (the 12-15 model-flap last_failure is historical /
  self-healed per the model-not-found rule). The 04:28/04:59/05:30/06:01
  scheduler firings left no action-log entries — consistent with monitor-unchanged
  suppression (the fingerprint's active_children line is COUNT-based, so sibling
  composition rotated at constant count 4 through 03:49→06:31; the 06:32:50
  change = the d1d05437 trio + 76cad998 aged out of the 30-min window while
  1b6c8a61 + f7c8c365 entered). No missed agent ticks; the action-log protocol
  is intact.
- **The brief-chain failure + repair (this tick's main event)**: diagnosis
  above (header block). The failed job a9c5f5ba24d4 is left completed/disabled
  as the forensic record (execution a8022a11 in `hermes cron runs` carries the
  blocked_config detail). The 20261219 one-shot was recreated this tick
  (`hermes cron create ... --deliver origin`, job e26fedce3a8e) — and the
  verify-after-create dump CAUGHT THE SAME BUG RECURRING: the CLI had
  materialized `--deliver origin` as the literal `local:local-01f1c38e...`
  with `origin: null` (the cron-session create trap — the creating session's
  origin is baked in as a literal string the dispatch validator then rejects).
  The record was surgically fixed in jobs.json (deliver='origin' + the origin
  block restored to the proven working form — platform local, chat
  local-8820d6... = the parent-session chat where the 20261216/17 briefs
  landed; atomic tmp+replace, backup in scratch) and re-verified (cron list:
  active, next run 2026-12-19 05:50; doctor: clean). The lesson + the fix
  recipe are recorded in the skill's AUTONOMOUS CONTINUATION MODE section.
- **Bidirectional obligation**: this tick appends its dated action-log entry
  (the brief recovery + the chain repair + DO-NOT-REDISPATCH/DO-NOT-RE-MERGE
  markers + the new public tip) BEFORE the next changed tick — neither actor
  double-processes the same board state.
- **Heartbeat**: off (user directive — completion-message-driven). The cron
  watchdog is the session-death backstop; complementary, not redundant. The
  parent session (local-8820d6) has been idle since 02:44 PST (it consumed the
  #121 completion, hit the approval-gate timeout at 02:38-02:44, and the
  watchdog's 11:2xZ merge discharged the pending action).
- **Public mirror**: scripts/censor_public.sh re-ran after this brief's master
  push (the DO-NOT-RE-CENSOR marker discharges with the new tip reported in the
  action log + the delivery message). NEVER push master to github; only the
  regenerated `public` branch (the script's form).
- **hermes-instance repo (~/.hermes)**: the arc-infer skill file was patched
  this tick (the deliver-form lesson) ON DISK; per the standing marker the repo
  commit stays deferred to the parent/boundary actor (the pre-existing dirt —
  the 02:35 lane self-patch, sibling skill files, config.yaml/cron — is
  deliberately left uncommitted; the boundary actor commits skills/arc-infer/*
  at minimum).
- **Host state**: passive idle-check only (no measurement lane live): load
  0.11, 42G free (92% used — free space churns with model artifacts; check live
  df before disk-dependent decisions), RAM 15Gi total / 12Gi available, up 2d10h,
  serving PID 304837 healthy on :8080 (/health ok — the lane-restored state,
  DO-NOT-TOUCH/RESTART), dmesg wedge/timeout count 0, no build/measure processes
  (bracket-pattern ps). No GPU workloads run this tick beyond read-only HTTP.
  BIOS PL1 / powercap NOT guest-verifiable (user-side).

## (g) Plain-English bottom line

Since the last brief, the overnight lanes closed the loop the 12-17 brief left
open: the operator docs + packaging shipped (#118 — the product is now
documented end-to-end), the upstream conv2d-dw thread was re-verified on real
B50 hardware and answered publicly (#119), and the engine-vs-upstream question
got a definitive same-window answer (#120: our engine tree stays the serving
build — it decodes 22% faster — but upstream prefills 42% faster, and #121
traced that entire prefill gap to four SYCL GEMM/XMX commits that add the IQ2
kernel specializations our quantized experts need). The practical upshot: a
pre-validated 4-commit cherry-pick would lift serving prefill ~45% (pp512 ~1065)
with a ~7% decode bonus, at ~zero adaptation cost and one tests-only merge
conflict — the biggest single lever since W4. It waits on one user decision
(switch the serving build + re-baseline the anchor, §d item 1), after which the
release-gate verification lane (§d item 3) is the natural finish line. Your
brief one-shot mechanism broke this morning on a delivery-config bug (the job
died before any model call); the watchdog recovered it — this brief is the
recovery, tomorrow's one-shot is re-armed with the verified form, and the
failure mode is now recorded in the skill so the chain heals itself. Nothing is
stalled; the only things that wait on you are the numbered asks in §d.

---
Brief generated by the 06:32 PST watchdog tick (cron session, execution
688ec7e944b84abeb2098eb4079a0156) as the recovery of the blocked 05:50 PST
one-shot (a9c5f5ba24d4). Board state at write time is the source of truth; the
PLAN.md decision log carries the authoritative decision record (the #121 OUTCOME
entry + the dispatch/outcome entries cited above are committed the same turn or
earlier on master).
