# arc-infer MORNING BRIEF — 2026-12-17 (05:50 PST / 13:50Z)

> Living snapshot of the autonomous run. **This brief is a reporting checkpoint,
> NOT an exit.** Board at write time: master `06a62ef` (the phase-boundary
> handoff commit) == origin/master, **0 open PRs** (Gitea API HTTP 200, empty
> list), **0 worktrees**, **0 lanes in flight at write time** (the operator-docs
> + packaging lane is dispatched by this turn — see §e). Host: passive idle-check
> only (uptime/df/ps — no measurement lane live, no GPU workloads run): load 0.29,
> 42G free, 15G RAM / 14G available, no llama/ninja/compile processes (only
> dockerd + kworker). Previous briefs on record: 2026-12-10, 2026-12-12,
> 2026-12-16 (no 12-13/14/15 brief fired — those days ran under live user
> steering).

## 0. Headline

**The batch-first phase is complete and the productization phase opens.** Lane C
(batch-first serving) landed end-to-end since the last brief: the design memo
(#116 -> `5f0ec75`) and the execution package (#117 -> `8fd74b1`) both merged,
carrying the verdict-grade measurement (20/20 arms, QUIET window, w0 42.94 PASS)
whose headline is that the ngram verify-batch / dispatch-amortization conversion
band is **ACCEPTANCE-DEPENDENT** — it converts enormously on the high-acceptance
repetitive class (+262.82% np1 / +273.05% np2 @4k echo, acceptance 1.000) and is
neutral-to-negative on the low-acceptance long-context class (-1.62% @32k /
-0.05% np4-32k / -11.01% @64k, acceptance 0.09-0.34). That result **validates the
ratified per-class ngram opt-in** (no global flip) and extends the compressed-KV
capacity frontier (q8_0 286,720 tok = 20.44 t/s; q4_0 393,216 tok = 17.69 t/s —
both FIT, past the 96k-f16+spec device-memory wall). With lane C merged, **ALL
roadmap lanes have landed** (A #115, B1 #114 + issue ggml-org/llama.cpp#34941
filed, C design #116 + execution #117, D memo #113 with all 8 §7.2 decisions
ratified). The 22:3xZ phase boundary recorded queue EMPTY; this turn executes the
boundary's **pre-approved next-session first action**: the **operator-docs +
packaging lane is DISPATCHED** (§e) — the Q2 precondition (lane-C measurement
verdict landed, so the perf/capacity maps carry final numbers) is satisfied. The
user-owned decision packages from the last brief were all answered (18:12Z /
18:5xZ); nothing blocks the board.

## (a) Decisions + landings since the 2026-12-16 brief (PLAN.md citations)

| when (UTC) | what | record |
|---|---|---|
| 12-16 14:0xZ | LANE C design memo COMPLETE (batch-first serving design of record) | PR #116 `5f0ec75`; docs/BATCH-FIRST-DESIGN-20261216.md |
| 12-16 18:12Z | **USER ANSWERED THE DECISION PACKAGES**: B1 filed as issue ggml-org/llama.cpp#34941 (created 18:12:18Z, read-back exact-match verified 12227 chars; option A + 011-bug-results + long title + short footer); memo §7.2 **ALL 8 ratified at recs** ("go with recs": 1c q8_0 KV default + q4_0 long-ctx option, 2a ngram per-class guidance, 3a MTP opt-in profile, 4a repo+scripts+docs+release-stamp, 5a publish censored ledger, 6a BIOS PL1 15W user-side, 7a keep HF source, 8a quality axis parked); B2-lite DEFER; lane C ratified | PLAN 18:12Z entry; docs/UPSTREAM-CONV2D-DW-BF16-GAP.md STATUS=POSTED |
| 12-16 18:5xZ | **STEERING INTERVIEW ANSWERED**: Q1 dispatch lane C execution NOW; Q2 operator-docs + packaging lane AFTER the lane-C measurement verdict; Q3 B2-lite DEFERRED; Q4 follow-ups NOT armed; Q5 FRESH SESSION at the next phase boundary | PLAN 18:5xZ entry |
| 12-16 ~19:xx-22:xxZ | **LANE C EXECUTION LANDED**: 5 serve-batch profiles (echo/long/140k/deep/wide, ports 8123-8127) + config-manager additions (ctx_per_slot, KV-frontier ERRORs) + verdict-grade campaign 20/20 (19 verdict-grade ok + 1 honest-close); suite 105/105 + self-check 18/18; host smoke-verified all 5 | PR #117 `8fd74b1`; results/batch-first/ |
| 12-16 22:17Z | LANE C OUTCOME entry (the verdict of record — see §b/§c) | PLAN 22:17Z entry |
| 12-16 22:3xZ | **PHASE BOUNDARY HANDOFF**: all roadmap lanes landed; queue EMPTY; master `8fd74b1` -> handoff commit `06a62ef`; host idle+clean (43G free); public tip `928e8dd325` | PLAN 22:3xZ entry; skill phase-boundary UPDATE block |
| 12-16 overnight | Watchdog NO-ACTION ticks (change-gated); sibling chunker-project lanes flapping in another session (deleg_c3742e30 / deleg_2ac794d2 / deleg_ae7d4194 / deleg_cae9f445 — #391/#401/#402/#443/#444/#445 lineage, NOT arc-infer); arc-infer board re-verified unchanged each tick; PL1 persistence dispositioned NOT guest-verifiable (user-side console lever) | action-log 00:14Z..12:00Z entries |
| 12-17 13:50Z | **THIS RUN**: morning brief committed + **operator-docs + packaging lane DISPATCHED** (the boundary's pre-approved next-session first action) | PLAN dispatch entry (this turn); §e |

## (b) Perf / verdict ledger — what moved since the last brief

### The lane-C batch-first verdict (the headline; record results/batch-first/)
Same-window A/B, QUIET acquisition (probe 3.67s = project-best class), w0 42.94
PASS (floor 40), determinism identity every cell, verdict parser re-run
digit-exact parent-side:

- **High-acceptance repetitive class CONVERTS** (P2 echo, measured acceptance
  1.000): **b1-4k np1 40.82 -> 148.09 t/s = +262.82%** and **b2-4k np2 51.57 ->
  192.40 t/s aggregate = +273.05%** (batch amplifies over np1: 192.40 > 148.09).
  Reproduces lane A's +251.57% np1 code/echo within ~11pp.
- **Low-acceptance long-context class does NOT convert**: (L prompt, acceptance
  0.09-0.34) **-1.62% @32k / -0.05% np4-32k / -11.01% @64k** -> the per-class
  ngram opt-in (ratified §7.2 2a) is **validated**; no global flip.
- **W4 sparse-FA clean isolate +14.02%** decode @32k np2 (def-vs-w4off; consistent
  with the +11.63% W4-ext ledger entry).
- **Persistent MoE op NOT-FIRED under batch decode** (+0.68% REPORT-ONLY;
  source-verified `n_tokens==1` emission gate src/llama-graph.cpp:2481 = a B=1
  lever; census inconclusive-by-instrument because llama-server emits no
  SCHED_DEBUG dumps — a llama-bench census is a named follow-up, NOT armed).
- **Compressed-KV frontier EXTENDED** past the 96k-f16+spec VMM OOM wall:
  **q8_0 286,720 tok = 20.44 t/s FIT** and **q4_0 393,216 tok = 17.69 t/s FIT**;
  **b1-140k servable 28.58 t/s**; np8 capacity cells measured (b8-32kq8 22.14 /
  b8-8k 48.10 t/s). Validates serve-batch-deep + the §7.2 1c KV-tier decision.
- **1 honest-close, never laundered**: b2-96k-def MEASURED-NO-RATE (SYCL VMM-pool
  device-memory OOM — the f16+spec 96k wall).
- **5 serve-batch profiles shipped** (serve-batch-echo/long/140k/deep/wide,
  ports 8123-8127); ctx-split semantics MEASURED (= ctx/np, via the server's own
  n_ctx_slot startup line, not assumption); config-manager KV-frontier ERRORs at
  f16 262,144 / q8_0 286,720 / q4_0 393,216.

### Unchanged anchors / ledgers (carry forward)
- **Product anchor ACHIEVED**: tg128 **45.16 +/- 0.08** / pp512 **741.44 +/-
  8.73** (QUIET verdict-grade, build 653ee8573, tag f16-avx2-baseline;
  results/2026-12-12-host-tuning-baseline/ addendum). The retired 2x/~85 t/s
  criterion stays recorded as retired-and-unmet.
- **W4 ladder** (completed): +11.63/+34.84/+53.88% @32k/64k/96k np2 + 140k x1
  +149.84%; zero-config; determinism-identity-verified.
- **Capacity**: servable KV frontier f16 <=262,144 / q8_0 286,720 / q4_0 393,216
  (= 1.5x f16; the 2.0x/524,288 bracket refuted); decode-neutral at depth (the
  A100 55%-of-f16@64K penalty does NOT reproduce on Xe2).
- **Closed-negative ledger (do NOT re-tread)**: INT2 DPAS (+0.73% E2E STAYS-OFF)
  / F-EP2 (+0.09% NEUTRAL) / fp16-packed-2bit (kernel -29.7..-41.8%) / fused-ops
  stage 3 (NEUTRAL) / build-knobs probe (0/3 convert) / persistent-core at B=1
  (-6% NO-GO) / RT-indexer engine (-0.5%) / graph capture (neutral x3) / MTP-on
  for throughput (net-negative) / the 85 t/s chase (anchor retired).
- **tok/J**: baseline decode ~0.85 on the pkg rail (the old 1.378 figure was the
  throttled state — rail-stamp rule).

## (c) The batch-first story — plain-English status

**The question it answered.** The persistent-kernel engine core was NO-GO at
B=1 (-6%), but the proto showed 1.81x dispatch reduction *inside a graph* — and
the only regime where that could convert was batch decode (B>1). Lane A had
already shown ngram spec-decoding wins massively on repetitive work and stacks
with np2. So: does eliminating per-token dispatch work at B>1 (the batch-first
thesis) turn into product throughput, and on which workloads?

**What happened.** We pre-registered a 20-arm verdict-grade campaign (gates,
window discipline, honest-close rules committed BEFORE data), ran it in a QUIET
window (the project-best probe class yet, 3.67s), and measured same-window A/B
across np1/2/4/8 x 4k/32k/64k/96k/140k x f16/q8_0/q4_0, with ngram spec on/off.

**What the numbers say.** The win is real but **workload-conditional**: on
verbatim-echo/repetitive code at 100% acceptance, batch-first + ngram gives
+262.82% (single-stream) / +273.05% (np2 aggregate 192.40 t/s) — the largest
relative wins in the project. On long-context with low draft acceptance (0.09-
0.34), the same lever is neutral-to-negative (-1.62% to -11.01%) because the
verify-batch overhead is not repaid when drafts miss. Separately, the compressed-
KV tiers extend the servable frontier (q8_0 286,720 / q4_0 393,216 tok both FIT
and decode at 20.44 / 17.69 t/s), and W4 sparse-FA contributes a clean +14.02%
decode at 32k np2. The persistent MoE op did NOT fire under batch decode (it is
a B=1 lever) — recorded honestly, not laundered.

**Why it matters.** This is the acceptance that the batch-first phase ships as a
**per-class opt-in** (serve-batch profiles + the ratified per-class ngram
guidance), NOT a global default. It converts the design-ledger into a shippable
product surface and hands the operator-docs lane final numbers for the capacity
and performance maps. The exit anchor (~45 t/s single-stream) is unchanged and
achieved; batch-first is the throughput/capacity axis on top.

**What's next.** The operator-docs + packaging lane (dispatched this turn) turns
the ratified §7.2 decisions into the operator doc set + release-stamp packaging;
then the release-gate verification (zero-config UNSET-arm + determinism probes +
same-day anchor) is a follow-up host measurement lane; then the release merge +
public re-sync.

## (d) Recommendations awaiting ratification (answer in terse codes, e.g. "1 keep 2 keep 3 defer")

1. **The operator-docs + packaging lane dispatch (executed this turn)** —
   **RECOMMEND: keep.** It is the boundary's pre-approved next-session first
   action (18:5xZ Q2, precondition = lane-C verdict, satisfied); off-host (zero
   contention with the live sibling chunker host work); cap 3 with 1 used.
   Override cost ~zero (stop the child, remove the worktree).
2. **Lane scope — §1 frozen profile-set YAMLs included** — **RECOMMEND: keep in
   scope.** Ratified §7.2 decisions 1c/2a/3a are *profile-behavior* decisions
   (q8_0 KV default + q4_0 option; serve-code carries the ngram preset;
   serve-latency is the MTP opt-in) that name profiles which do not exist as
   YAMLs yet; an operator-doc set describing non-existent profiles would be
   incomplete. The lane writes serve-product/serve-latency/serve-code/serve-longctx
   against the SERVING.md §4 config-as-data pattern + the lane-C config-manager
   schema. If you want docs-only (no YAMLs), steer at the PR review — the child
   sequences docs first, YAMLs second, so a scope cut is clean.
3. **Release-gate sequencing after the lane lands** — §7.1 item 5 (zero-config
   UNSET-arm verification of the frozen defaults + determinism probes under the
   §2.2 contract, n>=2-3 sessions, MTP-off cell + a same-day campaign anchor) is
   **host measurement work**. **RECOMMEND: a follow-up lane after the operator-docs
   lane lands**, under window discipline (QUIET acquisition + sibling ps-checks
   covering the chunker docker/wine/qemu signatures). It does NOT block the docs
   lane (the docs lane SPECs the gates; it does not run them).
4. **Standing user-owned items (no action needed now, listed for completeness)**:
   BIOS PL1 15W persistence (user-side console lever — verify at next host touch;
   NOT guest-verifiable, per the watchdog's 10:58Z disposition); B2-lite (engine-
   side conv2d-dw patch — deferred, available on steer; issue #34941 carries the
   ask); named follow-ups NOT armed (real-trace ~100k agentic ngram, W4 census via
   llama-bench, JSON-escape lever #33299 class-break); quality axis stays parked
   (§7.2 8a).

## (e) Queue state — what waits on whom

- **IN FLIGHT (this turn)**: the **operator-docs + packaging lane** — worktree
  `arc-infer-wt/operator-docs`, branch `product/operator-docs` (created at master
  `06a62ef`+ so the branch carries the pre-committed DISPATCH entry; the lane's PR
  legitimately skips PLAN.md dispatch scope and appends its OUTCOME entry at
  landing). Deliverables: (1) §1 frozen profile-set YAMLs (serve-product /
  serve-latency / serve-code / serve-longctx) implementing ratified §7.2 1c/2a/3a;
  (2) the §2 operator-doc set (knob-semantics table incl. FIRES-vs-SELECTS,
  determinism contract = MTP-OFF, capacity map with the batch-first frontier,
  performance map with the 45.16/741.44 anchor + win bands + tok/J) + the §3
  known-issues ledger; (3) the §5 packaging recipe (tree pin + patch-series subset
  + build-flag recipe incl. the silent-FP32 trap + model artifact recipe) + the
  formalized release stamp; (4) the §7.1 item-5 verification gates SPEC-ONLY (the
  follow-up host lane runs them). **OFF-HOST** (zero host commands — the sibling
  chunker workstream is live on 5.45). PR via the Gitea API, NOT self-merged
  (parent verifies + merges). Cap 3, **1 used**.
- **Waits on the lane landing**: the release-stamp verification gates (§7.1 item
  5 — a host measurement lane, needs a QUIET window + sibling ps-checks); the
  public README narrative (§6, ratified 5a); the release merge + censor re-sync.
- **Waits on user**: BIOS PL1 (console); B2-lite steer; named follow-ups
  (real-trace ngram / W4 census / JSON-escape lever); quality-axis reopening
  (parked 8a). Nothing else is user-gated; nothing is stalled.
- **Off-roadmap** (measured closes, do NOT re-tread): single-stream op
  micro-optimization, graphs, the 85 t/s chase, W4 beyond the frontier, MTP-on
  throughput, B=1 architectural rethink, the persistent MoE op at B>1 (NOT-FIRED).

## (f) Orchestration

- **Watchdog e0d367e29d15**: healthy — active, last run ok (05:34), next tick
  06:04, failure_streak 0 (the 12-15 model-flap last_failure is historical /
  self-healed per the model-not-found rule). The bidirectional obligation is
  discharged: this turn appends a dated action-log note (brief commit + lane
  dispatch = the processing record; explicit DO-NOT-REDISPATCH markers; the
  recorded plan for the next actor) BEFORE its next changed tick.
- **Brief one-shot chain**: 42bdfa61d400 "arc-infer-morning-brief-20261217" FIRED
  (this run). One-shots do not recur — the **2026-12-18 brief one-shot is
  recreated this turn** via the `hermes cron` CLI (the cronjob MCP tool is absent
  from cron sessions, but the CLI works here; verify-after-create recorded).
- **Heartbeat**: off (user directive — completion-message-driven). The cron
  watchdog is the session-death backstop; complementary, not redundant.
- **Cap**: 3, **1 used** (the operator-docs lane). The sibling chunker workstream
  holds other-session children (host CPU work); the cap governs arc-infer lanes
  and this lane is off-host -> zero contention.
- **Public mirror**: scripts/censor_public.sh re-runs after this turn's master
  pushes (brief + dispatch entry) — it operates on a fresh mktemp clone
  (concurrent-safe). NEVER push master to github; only the regenerated `public`
  branch (the script's form). The public tip is reported in the delivery message.
- **PLAN.md discipline**: the lane DISPATCH entry is parent-committed to master
  docs-only (no PR) and pre-carried on the lane's branch; the lane still records
  its OUTCOME entry at landing (EOF append, chronological).
- **Host state**: passive idle-check only (no measurement lane live): load 0.29,
  42G free, 15G RAM / 14G available, up 1d10h (boot 2026-12-16 ~03:50Z = the
  recorded RAM-16G event — QUIET windows attainable; lane C hit probe 3.67s).
  No GPU workloads run. BIOS PL1 / powercap NOT guest-verifiable (user-side).

## (g) Plain-English bottom line

Since the last brief you answered every open decision package (B1 filed upstream
as #34941; all 8 product-consolidation decisions ratified at their recommendations;
B2-lite and the named follow-ups deferred), and lane C landed the batch-first
measurement that was the last roadmap lane. The batch-first result is the story:
dispatch-elimination at batch size turns into huge wins on repetitive work
(+262/273% on echo-class code) and nothing on low-acceptance long-context — so
the product ships it as a per-class opt-in, exactly as the ratified knob matrix
predicted. The compressed-KV frontier also grew (q8_0/q4_0 both FIT and decode
usable rates), which is what the serve-batch-deep profile and the q8_0-default
decision are built on. With the roadmap exhausted and the board idle at the
boundary, this turn dispatched the pre-approved operator-docs + packaging lane —
the work that turns the ratified decisions into the shippable operator doc set and
release stamp. After it lands, the only thing between here and a release is the
verification-gate measurement lane (zero-config + determinism + same-day anchor),
which needs a QUIET window and your go. Nothing is stalled; nothing else waits on
you except the user-owned host levers (BIOS PL1) and the deferred steering items
(B2-lite, named follow-ups).

---
Brief generated by the 05:50 PST one-shot (cron session, 42bdfa61d400). Board
state at write time is the source of truth; the PLAN.md decision log carries the
authoritative decision record (the lane DISPATCH entry + this brief are committed
the same turn).
