# arc-infer MORNING BRIEF — 2026-12-22 (05:50 PST target; produced ON SCHEDULE by its own one-shot — fourth consecutive clean firing)

> Living snapshot of the autonomous run. **This brief is a reporting checkpoint,
> NOT an exit.**
>
> **PROVENANCE**: this brief was produced by the 05:50 PST one-shot
> (`c1a49de6c91c`, arc-infer-morning-brief-20261222; execution
> `56d13ee94f4f406683f8060fe3961432`) firing on schedule. Board at write
> time: master `c66be11` == origin/master, **0 open PRs** (Gitea API-verified),
> remote heads = master ONLY, main checkout clean, **0 worktrees**, **0
> lanes**, **0 live children**, cap 3 with 0 used. **v0.1.0** annotated tag
> `cd9bba88` on origin (GITEA-ONLY — peels #127 merge `0f0e771`; the tag
> object carries uncensored history, never push it to the github remote).
> GitHub mirror `public` tip `121a105` = censored twin of `c66be11` (in
> sync; this brief's push re-censors). PLAN.md tail = the 01:5xZ #124-battery
> entry (last-at-EOF). Host: read-only probe 13:52 UTC — serving UP + healthy
> (inferzero .04, n_ctx 262144, pid 206306 == pidfile), load 0.19, 278G
> disk free. Previous briefs on record: 2026-12-10, -12, -16, -17, -18, -19,
> -20, -21.
>
> **STALENESS NOTE**: the run-prompt's context snapshot (master `cbf0742`,
> T2 armed as the fresh session's first action) lagged executed lanes — the
> T2 arc, productize/release, serving switch, tuning campaign, ctx-256K,
> #124 battery, and disk lane ALL landed after it. This brief is the
> validated current state (the skill's resume-checklist rule: re-validate
> the prompt's option list against the live board first).

## 0. Headline

**The kernel road is measured-closed and the product shipped — in one night.**
Since yesterday's brief: the T2 stack-test arc completed honestly (stack test
#126 REGRESSION-FLAGGED/underpowered → user-steered confirmatory re-run #128
adjudicated **PERSISTS** — the flag stays as landed, adoption NO, T2 CLOSED);
the **first real release v0.1.0** was cut (#127) and tagged; the serving layer
**switched to inferzero** per user directive (FAST mode — +78.8% pp4096
measured); the "prefill sucks" directive ran a pre-registered tuning campaign
(winner S1 +10.8% cold prefill) which the **ctx-256K directive then
deliberately traded back** (-13.6% vs S1, for 262,144 context — the user's
chosen trade, recorded not laundered); upstream rizagp's B50 test request on
release 2026.12.22.03 opt-ins was fulfilled with a 12-run QUIET-window
**NEUTRAL** verdict (reply DRAFTED awaiting sign-off); and **255.9 GiB** of
stale host disk was reclaimed (278G free / 43%). The board is released,
serving, measured, idle — every remaining lever is a user decision (§d), none
are stalled.

## (a) Decisions + landings since the 2026-12-21 brief (PLAN.md cites)

Nine events, in order (all entries in docs/PLAN.md decision log unless noted):

1. **inferzero-xunpack lane LANDED (PR #125, merge `fc09eb2`; PLAN 18:2xZ)**:
   the #124 six-run ARC_MOE_XUNPACK NT-ladder on .04 + the #253 fold-in —
   **XUNPACK is NET-NEGATIVE on this card at every NT** (run6 deltas
   -8.55/-8.74/-13.28/-24.00%; moe_gateup+down grow 652→1478-2342 ms at 1/3
   TOPS) — closed. Fast-vs-precise measured in-turn: **+78.8% pp4096** (fast
   1062.92 vs the "about 1,050" prediction), +18.6% tg steady, MTP-gen
   +23-28%; the 32K block ran on .03 AS SPECCED (+81-83% pp / +29.6% tg at
   depth); llama.cpp same-depth reference 726.71±7.84 pp32768 / 46.30±0.27
   tg128. 20/20 runs rc=0, all probes QUIET 3.34-3.93s. Its two posting
   drafts (#124 ladder answer + #253 follow-up) are **POSTED** (comments
   7924048165 + 7924049177, per the draft files' STATUS blocks).
2. **T2 stack-test lane DISPATCHED (PLAN 19:54Z) — the fresh session's first
   action per user steering** (interview #2 answer 4): T1+T2 combined-stack
   test, the decisive test the bisect record deferred (T2 alone was
   LEVER-class +18.43% pp512 but SUBSUMED by T1).
3. **T2 LANDED (PR #126, merge `8efaa3a`; PLAN 20:45Z)**: **REGRESSION-FLAGGED
   (pp512) + NEUTRAL (tg128 47.01, -0.76%)** with an UNDERPOWERED-TO-RESOLVE
   caveat — bimodal pp512 (fast ~1068 class vs slow ~880 class), the window
   cannot resolve the difference either way. Serving UP end-state.
4. **User dispositions (clarify interview, PLAN 20:57Z, 2 answers)**:
   (1) T2 = **CONFIRMATORY RE-RUN first** (verbatim: "if the ~880 class
   reproduces it is a real stack property (flag stands); if it collapses to
   ~1068 it was a regime artifact (re-adjudicate NEUTRAL)"); (2) productize =
   **"Dispatch now"** at the release-cut scope. Both lanes dispatched same
   hour.
5. **productize/release-cut lane LANDED (PR #127, merge `0f0e771`; PLAN
   21:16Z)**: RELEASE-NOTES-v0.1.0.md generated from the verdict ledger +
   §8.2 ledger refresh (stale pre-T1 anchor replaced by the stamped reference,
   old numbers KEPT as stated lineage) + §7.4 reconciliation (the release
   identifier of record = results/release-gate-t1sync-20261221/
   release-stamp.txt; the doc-time stamp SUPERSEDED-BY-POSTER, kept verbatim)
   + desk-side recipe verification (7 defects found: 6 fixed docs-only, 1
   recorded with a named follow-up) + OPERATOR.md final pass (port-map
   reconciliation incl. the deployed :8080 instance + the 8081 USER-DECISION/
   VERIFY item). **v0.1.0 tag cut parent-side at the merge commit**
   (`cd9bba88`; Gitea-only).
6. **T2 confirmatory re-run LANDED (PR #128, merge `647fe5f`; PLAN 21:24Z)**:
   adjudication **PERSISTS** per the pre-registered §3 contract (committed
   pre-data `76c29ef`): MIXED class split (1 fast + 2 slow, cross-run rel-sd
   19.44% > 10% + class split — both triggers fired); the ~880 slow class did
   NOT reproduce, the fast class did NOT collapse tight; the fast run is
   position-unlocked (m1 in #126, m2 here) — the recurrence pattern across
   the two windows IS data (strengthens the stateful-pp512-split reading).
   Secondary mechanism evidence (pre-registered, never gate inputs): per-arm
   rail power FLAT across classes within ~1W (no decisive power separation),
   dmesg clean. **The #126 flag stays as landed (in-place addendum, never a
   rewrite); adoption NO under either resolution — T2 CLOSED.**
7. **SERVING SWITCHED to inferzero (user directive, PLAN 21:51Z, verbatim:
   "shutdown llama-server and host inferzero with optimal settings on the same
   ip and port config, then continue")**: llama-server stopped cleanly;
   inferzero 2026.12.21.04 serving **FAST mode** on 0.0.0.0:8080 (same
   ip/port); XUNPACK unset (measured net-negative), MTP OFF for this cut
   (named follow-up = a serving-depth MTP A/B), determinism note: sampling
   defaults temp 1/top_p 0.95 (the prior contract pinned server-side;
   determinism-sensitive clients pass their own params — recorded). Hazards
   recorded: the llama-server deploy is PAUSED with artifacts + rollback
   snapshot INTACT, but redeploy-longctx-max-r2.sh would COLLIDE on :8080
   while inferzero serves — do not run it blind.
8. **PREFILL-TUNING campaign COMPLETE (user directive, PLAN 23:15Z, verbatim:
   "tune the server for better performance. prefill sucks.")**: decision rule
   PRE-COMMITTED before any data; parent-driven (no subagent). Winner **S1
   (`--ctx 131072`) ADOPTED**: 106K cold prefill 685.4→**759.6 t/s (+10.8%**,
   TTFT 155.5→140.3s), 36K +13%, gen@106K +18%. **S2 (`--chunk 8192`, +23.7%
   prefill) FAILS the pre-committed gen guard (-9%)** → flagged USER-DECISION
   alternative, not adopted. S3 control killed the freshness confound dead
   (685.6 ≈ 685.4). Structural finding: the ctx-auto plan forced chunk 2048 +
   W8 JIT (the engine's own tuning docs list prompt chunks <4096 as
   measured-worse).
9. **CTX-256K directive fulfilled (user, PLAN 00:1xZ, verbatim: "maintain
   long prefix. ideally 256k")**: serving on `--ctx 262144` (first-try
   success); the directive SUPERSEDES the S1 adoption by explicit user-chosen
   trade. S5 battery quantified it: 106K cold **656.0 t/s** (-13.6% vs S1-131K
   759.6; -4.3% vs the 237K class), 36K 732.7, gen@106K 37.05; **NEW capacity
   region measured**: 155,405-tok cold = 614.5 t/s (graceful, -6.3% — the
   RAM-tier expert path does not collapse at depth); cap behavior is a MANAGED
   event (exceed_context_size_error + Pi-style compact-retry). Cached-prefix
   turns are plan-size-independent — the 256K cost lands on COLD prompts
   only. Session cache disk-persistent → the user's live conversation
   survived the restarts.

Plus two host-side events recorded in the watchdog action log (not PLAN):

10. **UPSTREAM #124 test request fulfilled (user: "check for responses and
    run requested tests"; PLAN 01:5xZ)**: rizagp posted comment 7932620881 —
    release 2026.12.22.03 adds ARC_MOE_PLAN=qin / ARC_MOE_GU_SWQ /
    ARC_QSA_SLM (bit-for-bit opt-ins, laptop-validated only), B50 explicitly
    named. 12-run battery in a QUIET window (probes 3.36-3.62s, serving
    stopped for the window + restarted on .04/262144): **VERDICT NEUTRAL on
    this card** (SWQ +0.3-0.4% gen consistent both passes — above the 0.12-
    0.16% reproducibility but ~1/4 of the laptop's +1.7%; qin -0.8/-0.9%
    nominally negative; both -0.3-0.5%; QSA_SLM neutral at 36K). No switch
    earns a serving change → serving STAYS .04/262144. **Reply DRAFTED
    (docs/INFERZERO-124-MOE-OPTINS-DRAFT.md) awaiting user sign-off —
    DO-NOT-POST without it.** Upstream elsewhere: #253 no reply (our 7924049177
    stands); llama.cpp #34941 silent; #34322 informational only.
11. **Disk lane P1 COMPLETE + parent-verified (user approval "p1"; action-log
    03:18Z/03:28Z)**: **255.9 GiB reclaimed** (models/hf 106G + models/
    converter 87G + ngram-BF16 38.1G + VAL-APEX-MiniPlus-V3 24.9G), df 22G→
    **278G free / 43%**; pre-delete reference verification clean; serving
    SURVIVED (no stop/restart; pidfile==live==206306, expert file bytes +
    mtime UNCHANGED). **P2 (~73G) / P3 (~29.5G) / P4 (3.2G) PARKED** — a
    future user word executes them independently.

## (b) Perf / verdict ledger (deltas since the 2026-12-21 brief)

- **Engine anchor (llama.cpp shipping build, stamped) — UNCHANGED**: med
  pp512 1065.64 / tg128 47.37 (release-stamp.txt = the release identifier of
  record; tree pin b12992-28-gcfba3269f; Gates A/B/C pass). The exit anchor's
  single-stream component (~45 t/s) is MET at tg128 47.37. Old anchor
  741.44/45.16 = historical lineage (never laundered).
- **T2 stack — CLOSED**: pp512 bimodal (~1068 fast / ~880 slow), confirmatory
  re-run PERSISTS as MIXED (spread 19.44% > 10%; energy rails flat ~1W = no
  power separation); tg128 47.01 NEUTRAL (-0.76%, guard PASS). Adoption NO
  under either resolution; the #126 flag stays as landed.
- **Serving path (inferzero) — the new reality**: FAST mode = **+78.8% pp4096
  / +81-83% pp32K / tg128 50.25 vs llama.cpp 46.30 @32K** (results/
  inferzero-xunpack-20261221/); XUNPACK closed net-negative at every NT;
  .22.03 opt-ins (qin/swq/QSA_SLM) all NEUTRAL on B50.
- **Prefill tuning (serving path)**: S1 winner +10.8% cold-106K / +18% gen
  vs the ctx-auto baseline — then DELIBERATELY TRADED BACK per the ctx-256K
  directive: current serving config (ctx 262144) = 106K cold 656.0 t/s, 155K
  cold 614.5 t/s graceful, 36K 732.7, gen@106K 37.05. The dominant production
  TTFT lever remains **prefix reuse** (cached 94-97K → 11.0s TTFT vs 125-155s
  cold) — tuning improved the cold path only.
- **Host disk**: 22G free / 96% → **278G free / 43%** (P1 reclaim; verified).
- **Carry-forward (unchanged)**: W4 sparse-FA ladder +11.63/+34.84/+53.88%
  @32k/64k/96k np2 (zero-config since #90); capacity frontier f16 ≤262,144 /
  q8_0 286,720 (20.44 t/s) / q4_0 393,216 (17.69 t/s); tok/J 0.845 pkg-rail;
  MTP-off = the throughput/determinism product answer; quality axis parked
  (8a).

## (c) Plain-English status

Yesterday morning the engine was stamped and the T2 stack test was the last
queued kernel lane. Last night that lane ran — and the answer was honestly
ambiguous: the combined stack's prefill came back bimodal (sometimes ~1068,
sometimes ~880), too scattered to call a regression or a win, so your steered
confirmatory re-run re-measured it in a fresh quiet window and the split
PERSISTED (a different run was fast each time; power rails flat across
classes) — meaning the regression flag stays as landed and T2 is not adopted,
which closes the kernel road with an honest record. Meanwhile you redirected
the project at the deployment layer: serving switched from llama.cpp to
inferzero (its FAST mode measured +79% prefill over the precise path), then
your "prefill sucks" directive ran a pre-committed tuning campaign (winner:
smaller context plan, +10.8% cold prefill, +18% gen), then your 256K
directive deliberately traded some of that speed back for +131K context
headroom — measured graceful to 155K tokens, and your cached conversations
are unaffected because prefix caching ignores plan size. Upstream, rizagp
asked for B50 numbers on three new opt-in knobs in release .22.03: twelve
quiet-window runs said NEUTRAL on this card; the reply is drafted and waits
only on your sign-off. The first real release (v0.1.0) was cut and tagged,
and 256G of stale model artifacts were reclaimed (278G free now). Net:
released, serving, measured, idle — nothing stalled, nothing queued.

## (d) Recommendations awaiting ratification (answer in terse codes)

1. **#124 reply sign-off**: post docs/INFERZERO-124-MOE-OPTINS-DRAFT.md
   verbatim (NEUTRAL verdict; details mechanically assembled from raw with
   hard-number asserts; the established gate = no post without your sign-off).
   **RECOMMEND: post.**
2. **Anchor re-decision ratification**: adopt the Gate-C re-anchor (pp512
   1065.64 / tg128 47.37) as the anchor of record, retiring 741.44/45.16 to
   historical status. NOTE: effectively EXECUTED already via #127 — the
   release notes + OPERATOR §4.1 cite the stamped anchor as the anchor of
   record with the old anchor kept as lineage. **RECOMMEND: ratify** (a
   formality that keeps the decision log clean).
3. **Serving-path follow-ups** (all named in the campaign README, none armed —
   user-steered): (a) the S2 alternative (`--chunk 8192`: +23.7% cold prefill
   but gen -9% guard fail — wins only if you want prefill at any gen cost);
   (b) S2b middle cell `--chunk 4096` (~10 min, possible middle ground);
   (c) deeper gen A/B (resolve the S2 guard with several 64-128-tok samples);
   (d) **serving-depth MTP A/B** (the only orthogonal tg lever left — the
   +23-28% MTP evidence is a 4K mode-comparison, not a serving-depth
   on/off measurement on this card; MTP-off remains the throughput product
   answer). **RECOMMEND: (d) if more decode matters; otherwise none — the
   current config sits at your measured trade point.**
4. **Disk P2-P5**: parked (~105G more reclaimable: P2 ~73G / P3 ~29.5G /
   P4 3.2G). **RECOMMEND: leave parked** (278G free; cleanup is optional
   hygiene, not urgency).
5. **BIOS PL1 15W persistence**: the host rebooted 2026-12-20 21:29Z — unless
   the BIOS was set, the 12-12 runtime tuning reverted at that boot (guest-
   side not verifiable). Measured bands are excellent regardless: EVERY
   window since ran QUIET 3.3-4.3s. **RECOMMEND: no action** unless you want
   reboot-proof tuning.
6. **Quality axis** (per-tier PPL): still parked (8a). **RECOMMEND: stays
   parked** while serving is the focus.

## (e) Queue state — what waits on whom

- **IN FLIGHT**: nothing. Board at `c66be11`: 0 open PRs / 0 worktrees / 0
  lanes / 0 children; cap 3 with **0 used**.
- **ROADMAP**: EMPTY — DO-NOT-DISPATCH without a user word (standing marker;
  roadmap of record docs/ROADMAP-20261216.md). No dispatch this run: correct
  under the marker + the delegate-from-cron-synchronous constraint.
- **Waits on user**: the §d items 1-6 (all with recommended defaults);
  upstream replies (#253 awaiting — our 7924049177 stands; llama.cpp #34941
  silent).
- **Off-roadmap (measured closes, do NOT re-tread)**: carry the 12-21 list
  (single-stream op micro-opt, graphs, the 85 t/s chase, W4 beyond the
  frontier, MTP-on throughput, B=1 architectural rethink, persistent MoE op
  at B>1, F-EP2, T2-alone) **plus NEW**: the T2 STACK (dispatched →
  stack-tested → confirm-PERSISTS → adoption NO — CLOSED), XUNPACK
  (net-negative at every NT — CLOSED), .22.03 MoE opt-ins (NEUTRAL on B50 —
  closed pending the reply post), the 12-12 host-tuning era (superseded by
  the `-cpu host` + F16 baseline then the inferzero serving path).
- **Sibling cross-reference**: code-chunker-protector lanes (sibling session;
  wave-11 lanes finished 04:27Z; dockerd idle on 5.45) — DO-NOT-ADOPT,
  cross-reference only.

## (f) Orchestration

- **Watchdog `e0d367e29d15`**: healthy — last run 05:38 PST ok, dispatch on
  time; the 14:05 PST 12-21 repetition-loop failure self-healed (no
  reconfigure/pause). Action log current through the 05:23Z tick (idle-clean;
  its DO-NOT-REPROCESS markers stand; this brief run appends its own entry
  last-at-EOF per the bidirectional-coordination rule).
- **THE BRIEF-CHAIN**: 20261222 fired ON SCHEDULE (this run — **fourth
  consecutive clean firing**). The **20261223 successor** is created this run
  with the same verified recipe (ISO schedule + --repeat 1 + --deliver
  origin) and GATE-VERIFIED: the three-field check (deliver=origin + non-null
  origin block + failure_deliver null/absent) AND the formal
  cron/scheduler_preflight.py::_preflight_check_delivery under
  hermes-agent/venv/bin/python3.11 — result recorded in the action log. The
  create-time fabrication trap (20261218/19 failure mode) is checked, not
  assumed; the chain is covered through 20261223.
- **Public mirror**: scripts/censor_public.sh re-runs after this brief's
  master push (the new public tip is reported in the delivery message).
  NEVER push master to github; only the regenerated `public` branch. Tag
  v0.1.0 stays GITEA-ONLY.
- **Heartbeat**: off (user directive — completion-message-driven). The cron
  watchdog is the session-death backstop.
- **Parent session**: local-14167c89 ran everything from the T2 dispatch
  through the disk lane (last action 03:28Z; the serving switch / tuning /
  256K / #124-battery were all parent-driven or parent-verified). No
  session-death event observed; this brief run is a routine checkpoint, not
  a takeover.
- **Host state** (read-only probe 13:52 UTC this run; no measurement lane
  live, no GPU workloads): serving UP + healthy — /health ok, n_ctx 262144,
  model UD-IQ2_XXS part-1, **pid 206306 == pidfile**, serverz argv confirms
  `--ctx 262144 --think-budget 8192 --session-cache-gb 8 --no-webui` on
  :8080 (engine .04 fc1d1a84 from ~/inferzero-xunpack-20261221/), running
  since the #124-window restart (uptime ~12h); load 0.19/0.11/0.09, RAM 12G
  available, disk 278G free / 43%. Benign residue (recorded 02:05Z): the
  blocked-wrapper chain from the moe-window restart (moe-window.sh /
  restart256.sh / the zero-launcher 1Hz supervisor) — harmless, optional
  explicit-PID cleanup, parent-owned. BIOS PL1/powercap not guest-verifiable.
- **hermes-instance repo (~/.hermes)**: not committed this run (working tree
  holds cron runtime churn only) — deferred to the next session-boundary
  actor to avoid racing the scheduler's jobs.json writes.

## (g) Plain-English bottom line

The kernel road is done and the product shipped: v0.1.0 is tagged, serving is
inferzero FAST mode at your chosen 256K trade point (cold-prefill speed
deliberately traded for context headroom — cached turns unaffected), the last
ambiguous kernel result (T2) was adjudicated honestly as PERSISTS/not-adopted,
the upstream test request got a quiet-window NEUTRAL answer awaiting your one-
word post, and the host has 278G free. Nothing is stalled and nothing is
queued — the six §d items are all user decisions with recommended defaults.
Answer in terse codes (e.g. "1 post 2 ratify 3 d 4-6 defer").

---
Brief generated by the 05:50 PST one-shot (`c1a49de6c91c`, execution
`56d13ee94f4f406683f8060fe3961432`) ON SCHEDULE — fourth consecutive clean
firing. Board state at write time is the source of truth; the PLAN.md
decision log carries the authoritative decision record (tail = the 01:5xZ
#124-battery entry, last-at-EOF). The 20261223 successor is created + verified
this run (see (f)).
