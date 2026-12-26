# arc-infer MORNING BRIEF — 2026-12-26 (05:50 PST target; produced ON SCHEDULE by its own one-shot)

> Living snapshot of the autonomous run. **This brief is a reporting checkpoint,
> NOT an exit.**
>
> **PROVENANCE**: this brief was produced by the 05:50 PST one-shot
> (`arc-infer-morning-brief-20261226`, `9c5b600c735b`) firing on schedule —
> the **eighth consecutive on-schedule firing**. Board at write time: master
> `f84af79` == origin/master (fetch + ls-remote verified), **0 open PRs**
> (Gitea API `pulls?state=open` -> `[]`), remote heads = master ONLY (origin)
> + `public` ONLY (github, tip `c113b7f`), main checkout clean, **0 worktrees**,
> **0 lanes**, **0 live children** (the two most recent delegation batches are
> sibling-chunker churn, both completed 12-25 18:01/19:36 PST per the watchdog
> attribution), cap 3 with 0 used. **v0.1.0** annotated tag `cd9bba88`
> GITEA-ONLY (peels #127 merge `0f0e771`; never push the tag object to github).
> PLAN.md tail = the 2026-12-22 01:5xZ #124-battery entry (last-at-EOF; no
> entries since — no user steer landed after 2026-12-25 14:00Z; the watchdog's
> 12-25 17:0x -> 12-26 04:1xZ ticks are all passive sibling-chunker churn +
> upstream freshness probes, zero arc-infer movement; action log checked this
> run). **Serving remains DELIBERATELY DOWN** (user directive 2026-12-24
> 16:53Z; re-verified live this run — see §a). Previous briefs on record:
> 2026-12-10, -12, -16, -17, -18, -19, -20, -21, -22, -23, -24, -25.

## 0. Headline

**Quiet day #4 on the repo board — and the one substantive movement is upstream:
inferzero #124 woke up after ~35 hours of silence.** 9 new comments landed
(71 -> 80; `updated_at` 2026-12-26T06:17:09Z), all on the **encoder subthread**
and a **new NemoChonk/MXFP4 workstream** — the B580 default-verification
outcome that would sharpen the serving-upgrade A/B candidate (§d.3(e)) is
**STILL unposted**, so that wait condition is unchanged. Serving is still
parked by your 12-24 word (re-verified down this run: no serverz proc, :8080
silent, restart script ready), the repo board is idle-clean, and the machine is
healthy and idle (load 0.29, 273G disk free). The upstream activity does NOT
change any pending decision — it sharpens two notes: the #124 reply draft's
freshness caveat (the thread's center of gravity has moved), and the
serving-upgrade A/B should test against whatever release is CURRENT at
execution time, not a pinned .23.02 (the upstream tree is moving weekly — new
main commits, model rebuilds in flight). Everything else is unchanged: the same
six decisions are queued for you (§d) with the same recommendations.

## (a) Decisions + landings since the 2026-12-25 brief

**Repo board: NO landings.** Master unchanged at `f84af79` (the 12-25 brief
commit); 0 open PRs; 0 worktrees; 0 children; PLAN.md decision-log tail
unchanged (2026-12-22 01:5xZ #124-battery entry, last-at-EOF). The v0.1.0
release, T2 closure (PERSISTS, adoption NO), serving switch, prefill-tuning +
ctx-256K campaigns, and disk P1 reclaim all predate yesterday's brief.

**No user steer after 2026-12-25 14:00Z** — the watchdog action log (checked
this run) carries only passive ticks: sibling-chunker Wave-17 batches
dispatched 16:57/18:12 PST and completed 18:01/19:36 PST (all sibling-owned,
PRs #575-#580 in the CHUNKER repo, zero arc-infer keywords), plus the upstream
freshness probes recorded below. The DO-NOT-DISPATCH-without-a-user-word marker
stands (roadmap EMPTY).

**Serving: still DELIBERATE-DOWN** (user directive 2026-12-24 16:53Z,
verbatim: *"bring down the infer server on 5.45"*). Re-verified live this run
(read-only probe 13:51Z): no inferzero/llama-server/moe-window processes, :8080
no listener, VRAM sysfs n/a (no GPU workload). Recovery remains one command on
your word: `bash ~/arc-infer-serving/prefill-tuning-20261221/restart256.sh`
(present + ready, 3620 B). **Config of record unchanged**: FAST mode, ctx
262144, chunk 2048, session-cache 8G (disk-persistent), think-budget 8192.

**Upstream #124 — the day's substantive movement** (authenticated API probe
this run; full texts in scratch `iz124_full_dump_20261226.txt`; 80 comments,
`updated_at` 2026-12-26T06:17:09Z):

1. **Encoder subthread (catduckgnaf + rizagp)**: catduckgnaf posted a
   speech+picture encoder baseline on one B50 (release 2026.12.25.01, driver
   26.44.40734.8): Gemma 4 encoders run f16 **no-XMX by default** (31B =
   slowest in the table, 4,625-4,683 ms @ 1,110 tok), Qwen4 35B-A3B f16 XMX
   (538-552 ms), Qwen3.5-type int8 two-pass XMX; proposed the
   `ARC_VIT_XMX`/`ARC_VIT_ATTN_XMX` comparison as the first measurement.
   rizagp agreed and specified what a default change needs (knobs one-at-a-time
   and together vs neither, start lines, small-print read same-ness). Then
   rizagp issued a **plan change**: the Gemma 4 encoder is DROPPED from the
   queue — Gemma 4 is being rewritten new from the start on the shared design
   (present code removed from main; released versions keep it). New first step
   = **Qwen3.5's encoder**: whether the f16 XMX form (`ARC_VIT_Q2=0`) is faster
   than the int8 two-pass at ~1,110 and ~300 tokens.
2. **New NemoChonk/MXFP4 workstream**: catduckgnaf is running `UD-Q4_K_XL` as
   a daily model on 5 cards (1x B60 + 4x B50, `--split layer`, 6 slots of
   262,144); a two-hour 6-concurrent run came out clean (477 requests, zero
   failures, memory flat to 0.01 GiB, no new xe faults). rizagp greenlit **two
   new workstreams as PRs**: (1) **MXFP4 experts through decode + GEMM** —
   first numbers **+70% on a 12K prompt** (448 -> 760-763 tok/s), gen flat,
   +0.2 GiB/card, with a pre-registered verification battery (decoded-weights
   equality vs the file, start check vs the slower kernels, KL on code/prose at
   480 and 2,048 positions, pp4096 there-and-back, launch-budget invariant);
   (2) **prompts pipelined over the stages** (opt-in; logits bit-for-bit;
   hand-off-buffer memory disclosure; interaction with main's new
   prompt-checkpoints `8a5ab73b`). catduckgnaf took both, small PR first.
3. **B580 default-verification outcome: STILL UNPOSTED** — none of the 9 new
   comments touches the moe-opt-ins default decision; rizagp's last word on
   that question predates all of it. The §d.3(e) wait condition is unchanged.

**Implications (recorded, no action owed):**

- **#124 reply draft** (`docs/INFERZERO-124-MOE-OPTINS-DRAFT.md`, the .22.03
  qin/swq/QSA_SLM NEUTRAL battery, DO-NOT-POST without sign-off): the thread's
  center of gravity has moved to encoder/MXFP4 work — the draft answers the
  .22.03 opt-in test request that was never formally closed, and remains the
  ONLY UD-IQ2_XXS single-card data set for it, so posting value is unchanged;
  but the freshness caveat is sharper (~10 comments since the draft was
  written). If posted, consider a one-line context note. Posting stays
  user-gated (§d.1).
- **Serving-upgrade A/B (§d.3(e))**: wait condition unchanged (B580 verdict
  unposted), but the upstream tree is moving fast (main commits like
  `8a5ab73b`, model rebuilds in flight, MXFP4 decode path under verification).
  When the word comes, A/B against the **latest release at execution time**,
  not a pinned .23.02. The MXFP4-expert work could become a future serving
  lever on inferzero's own quant surface — NOT directly transferable to ours
  (our serving model is UD-IQ2_XXS GGUF on one card; their number is a
  5-card split of a different quant).

**#253 / #34941**: both unchanged (#253: 2026-12-21T19:33:11Z, 3 comments —
our 7924049177 stands; llama.cpp #34941: 2026-12-18T06:23:37Z, 2 comments —
silent since our 12-18 post-fix pass report).

**Host (read-only probe 13:51Z, no GPU/build commands)**: load 0.29
(0.15/0.09), up 5d16h; disk 273G free / 44%; RAM 14G available (total 15G);
no serving/lane/housekeeping processes; moe-window wrapper (205413) still
gone; restart256.sh present + ready.

## (b) Perf / verdict ledger (deltas since the 2026-12-25 brief)

**NONE — no measurements ran** (serving down, no lane live). The ledger stands
exactly as recorded:

- **Anchor of record (pending ratification)**: Gate-C re-anchor pp512
  **1065.64** / tg128 **47.37** (inferzero .04 fast-mode; effectively executed
  via #127; old anchor 741.44/45.16 kept as lineage/historical).
- **Serving config of record**: inferzero .04 fast-mode, UD-IQ2_XXS, ctx
  262144, chunk 2048, session-cache 8G, think-budget 8192 — **stopped**
  (deliberate-down since 12-24 16:53Z); restarts verbatim via `restart256.sh`.
  Recorded trade at ctx 262144: 106K cold 656.0 t/s vs S1-131K's 759.6, 155K
  cold 614.5 graceful.
- **T2 stack**: CLOSED — adjudication PERSISTS (#128; the #126 pp512 REGRESSION
  flag stays as landed; adoption NO).
- **#124 .22.03 opt-in battery on B50**: NEUTRAL (swq +0.3-0.4% gen, qin
  -0.8/-0.9%, both -0.3-0.5%, QSA_SLM neutral@36K) — serving stays .04.
- **Community context (theirs, not ours)**: catduckgnaf's three-knob
  (`ARC_MOE_SEG=1` / `ARC_HC_UPMIX=16` / `ARC_MOE_WY=4`) +7.0%/+9.7% fast-mode
  prompt numbers (12-23) remain the input to §d.3(e); his NEW MXFP4 +70%
  12K-prompt number (12-26, this brief) is on a 5-card UD-Q4_K_XL surface —
  context only, not transferable, not our measured number.

## (c) Plain-English status

Quiet day again, and the only movement is the upstream conversation waking up —
in a direction that does NOT change any pending decision. The inferzero
maintainer and the community B50 tester have spent the night on two things:
speeding up vision/speech **encoders** (Gemma 4's turned out to run without the
fast XMX path by default; Gemma 4 is being rewritten anyway, so the next
encoder measured is Qwen3.5's), and a new **MXFP4 expert-kernel** path that
showed +70% prefill on the tester's 5-card setup (verification battery
running). Meanwhile the **B580 default verdict** — the one outcome that would
tell us whether the three MoE opt-in knobs become defaults, and so sharpen our
serving-upgrade A/B — is **still not posted**. The repo board is idle-clean,
the server is still off by your word (recovery-ready in one command), and the
machine is healthy and idle. Two notes sharpened, nothing else moved: if you
green-light the #124 reply, the thread has moved on but the draft still answers
an open ask; if you green-light the serving upgrade later, test against
whatever release is current then — upstream is moving weekly. The same six
decisions are queued for you (§d) with the same recommendations.

## (d) Recommendations awaiting ratification (answer in terse codes)

Substantively unchanged from the 2026-12-25 brief §d; the only new context is
the #124 thread activity (§a). Recommendations restated:

1. **#124 reply sign-off**: post `docs/INFERZERO-124-MOE-OPTINS-DRAFT.md`
   verbatim (the .22.03 qin/swq/QSA_SLM NEUTRAL battery, 12 quiet-window runs,
   UD-IQ2_XXS single-card). Freshness note (updated): the thread has moved
   ~10 comments since the draft was written (encoder subthread + MXFP4
   workstream), but the draft answers the .22.03 opt-in test request that was
   never formally closed and remains the only single-card data set for it.
   **RECOMMEND: post as drafted** (optionally with a one-line context note
   acknowledging the thread moved; posting mechanics unchanged — verbatim
   extraction, sign-off one word).
2. **Anchor re-decision ratification**: adopt the Gate-C re-anchor (pp512
   1065.64 / tg128 47.37) as the anchor of record, retiring 741.44/45.16 to
   historical status. Effectively EXECUTED already via #127. **RECOMMEND:
   ratify** (formality; keeps the decision log clean).
3. **Serving-path follow-ups** (user-steered; none armed). Serving is
   deliberately DOWN — any of these requires restarting the server first
   (`restart256.sh`, one command). Options: (a) S2 alternative `--chunk 8192`
   (+23.7% cold prefill, gen -9% guard fail); (b) S2b `--chunk 4096` middle
   cell; (c) deeper gen A/B; (d) serving-depth MTP A/B (the only orthogonal tg
   lever left); **(e) serving-upgrade A/B — inferzero latest ± the three knobs
   (`ARC_MOE_SEG=1 ARC_HC_UPMIX=16 ARC_MOE_WY=4`) on our serving config**.
   Status of (e): the B580 default-verification outcome is STILL UNPOSTED
   (checked this run) — wait condition unchanged, and the recommendation is
   unchanged: **(i) your word, and (ii) optionally the B580 outcome known**
   (test the defaults rather than chase them). NEW refinement: at execution
   time, A/B against the **latest release then-current**, not a pinned .23.02
   (upstream is moving weekly). Caveats to carry: knob gains measured at
   4K/16K on a 32K-class plan (our 262K plan-size behavior unmeasured); SEG's
   48-143 MiB needs free VRAM (our GPU residency was 14.38 GiB at ctx 262144 —
   verify headroom before enabling); needs a quiet GPU window. **RECOMMEND:
   hold (e) per (i)+(ii); (a)-(d) unchanged — none beat (e) for expected value
   right now.**
4. **Disk P2-P5**: parked (~105G more reclaimable; 273G free now).
   **RECOMMEND: leave parked** (hygiene, not urgency).
5. **BIOS PL1 15W persistence**: host up 5d16h; bands remain excellent.
   **RECOMMEND: no action** unless you want reboot-proof tuning.
6. **Quality axis** (per-tier PPL): still parked (8a). **RECOMMEND: stays
   parked** while serving is the focus.

(No new housekeeping asks.)

## (e) Queue state — what waits on whom

- **Waiting on YOU**: the §d words — (1) #124 reply post-y/n, (2) anchor
  ratification y/n, (3) serving-path follow-up choice (a-e, default = hold;
  serving must be restarted first for any of them), (4-6) parking confirmations
  (default = as-is). Plus the standing user-steer gate on any new lane
  (roadmap EMPTY; DO-NOT-DISPATCH-without-a-user-word marker stands). And, if
  you want the server back: the word to run `restart256.sh`.
- **Waiting on upstream**: rizagp's B580 default-verification outcome (#124) —
  the input that would make §d.3(e) a defaults test instead of a knob chase;
  the encoder/MXFP4 subthreads are theirs/community to drive (no action owed
  by us); #253 and #34941 silent.
- **Waiting on nobody else**: 0 open PRs, 0 worktrees, 0 children, 0 queued
  lanes; cap 3 with 0 used. Serving deliberately DOWN (restart on the user's
  word). The watchdog (e0d367e29d15) covers session death; the brief chain is
  covered through 12-26 (this run) and the 20261227 successor is created +
  GATE-verified this turn (§f).
- **Cron-session constraint (standing)**: `delegate_task` from a cron session
  runs SYNCHRONOUSLY (recorded 2026-12-17) — a multi-hour measurement lane
  belongs to the interactive session, not to a brief run. If you say the word
  for (e) or for a serving restart from chat, the interactive session dispatches
  it; a cron-run word would block the run for its duration.

## (f) Orchestration

- **Watchdog**: `arc-infer-watchdog` (e0d367e29d15) every 30m, active, last
  ticks passive (12-25 17:0x / 18:3x / 20:1x PST — sibling-chunker attribution
  + upstream freshness probes; the 20:1x tick recorded #124's 04:11Z plan-change
  comment). Action-log tail verified current through the 12-26 04:1xZ tick
  (header count 207). Last failure was 2026-12-21 (repetition-loop,
  long-since-recovered). Correctly instructed to leave serving DELIBERATE-DOWN.
- **Brief chain**: 20261226 one-shot fired ON SCHEDULE (this run; eighth
  consecutive on-schedule firing). Successor `arc-infer-morning-brief-20261227`
  (schedule 2026-12-27T05:50:00-08:00, --repeat 1) created this turn and
  GATE-verified per the recorded protocol: deliver=origin + non-null origin
  block + failure_deliver null/absent, then
  `cron/scheduler_preflight.py::_preflight_check_delivery` under
  `~/.hermes/hermes-agent/venv/bin/python3.11` (PYTHONPATH
  ~/.hermes/hermes-agent) — PASS required before turn end (the
  create-time fabrication class recurred on 20261226 and was repaired; the
  gate-level verify is mandatory).
- **Autonomous continuation**: this brief is a checkpoint, NOT an exit. With
  the roadmap empty, the DO-NOT-DISPATCH marker standing, serving deliberately
  down, and no user steer pending, the correct autonomous posture today is: no
  dispatch, no merges, no host writes — the board is idle-clean and every
  candidate lane is user-steered. The next meaningful signals are: your §d
  answers (or the word to restart serving); an upstream post (#124 B580
  outcome — or further encoder/MXFP4 traffic worth a freshness re-check before
  any posting); or parent activity of any kind.

## (g) Plain-English bottom line

Quiet day #4, with the upstream conversation finally moving again — on
encoders and a new MXFP4 expert-kernel path (+70% prefill on the community
tester's 5-card setup), not on the B580 default verdict we're waiting for.
That verdict is still unposted, so the biggest pending measurement candidate
(staying correctly parked until your word + optionally that outcome) is
unchanged. The repo is idle-clean, the server is off by your word and
recovery-ready in one command, the automation chain is verified through an
eighth on-schedule brief, and the same six decisions are queued for you (§d,
all with defaults). The system keeps itself alive and waits — exactly the
designed behavior.
