# arc-infer MORNING BRIEF — 2026-12-31 (05:50 PST target; produced ON SCHEDULE by its own one-shot)

> Living snapshot of the autonomous run. **This brief is a reporting checkpoint,
> NOT an exit.**
>
> **PROVENANCE**: this brief was produced by the 05:50 PST one-shot
> (`arc-infer-morning-brief-20261231`, `69f36e76f86d`) firing on schedule —
> the **thirteenth consecutive on-schedule firing**. Board at write time: master
> `edd0466` == origin/master (fetch + ls-remote verified), **0 open PRs**
> (Gitea API `pulls?state=open` -> `[]`, HTTP 200), origin heads = master
> ONLY, main checkout clean (porcelain empty), **0 worktrees** beyond the main
> checkout, **0 lanes**, **0 children** (delegate_task list count 0), cap 3
> with 0 used. **v0.1.0** annotated tag `cd9bba88` GITEA-ONLY (peels #127
> merge `0f0e771`; never push the tag object to github). github = `public`
> only (tip `00f7f46` at write time; re-censored this run after the brief
> commit). PLAN.md tail = the 2026-12-30T01:25Z webui-enable entry (last-at-EOF).
> Previous briefs on record: 2026-12-10, -12, -16, -17, -18, -19, -20, -21,
> -22, -23, -24, -25, -26, -27, -28, -29, -30.

## 0. Headline

**A fully static day — and that is the designed steady state.** No landings
since the 2026-12-30 brief (`edd0466`): master unchanged, 0 PRs, 0 worktrees,
0 lanes, 0 children. **No user steer** has arrived since 2026-12-30 01:25Z
(the webui-enable directive; PLAN.md + the watchdog action log checked this
run — the only post-that block is the watchdog's own 12-30 14:55 PST
no-action tick, which is a monitor artifact, not a board event). **Upstream
remains silent on all three threads** (re-probed this run via the
authenticated API): inferzero **#124** still 80 comments / `2026-12-26T06:17:09Z`
— the **B580 default-verification verdict is STILL unposted** (~5.3 days), so
the §d.3(e) serving-upgrade wait condition is unchanged; **#253** unchanged
(3 comments, our `7924049177` stands, 12-21); **llama.cpp #34941** unchanged
(2 comments, our 12-18 post-fix pass, 12-18). The **serving server is UP and
healthy** (verified live this run: pid 986289 in screen `serve-inferzero`,
/health ok `webui:true`, load 0.14, 271G free/44%, 9G RAM available). The
**watchdog is healthy** (e0d367e29d15, 893 repeat ticks, last_status ok,
delivery gate clean; the 12-27 monitor-scoping fix holding — DO-NOT-REVERT).
The machine is healthy and lightly loaded. The same six standing decisions
remain queued for you (§d), all with recommended defaults; nothing new is
armed because every candidate lane is user-steered (roadmap EMPTY,
DO-NOT-DISPATCH-without-a-user-word marker stands).

## (a) Decisions + landings since the 2026-12-30 brief

**None.** Master was static at `edd0466` entering this run (the 12-30 brief
commit, itself on top of the 12-29/30 session's chunk-8192 REJECT `9860680`
+ webui-enable `d2289a2`, both already recorded in PLAN.md and the prior
brief). No PRs opened or merged, no worktrees added or removed, no children
dispatched, no host writes. **No user directive** landed after 2026-12-30
01:25Z: the PLAN.md decision log's last entry is the webui-enable record
(`## 2026-12-30T01:25Z — serving: web UI + /metrics ENABLED`), and the
watchdog action log's only post-that block is the `## 2026-12-30 14:55 PST —
WATCHDOG TICK (no-action; fingerprint flip = monitor-side artifact)` entry —
a monitor-side transient (`openpr:ERR` clearing), explicitly diagnosed as NOT
a board event, with the board re-verified idle-clean inside it. This is a
**static day #1** following the busy 12-29/30 (four user directives, all
executed + recorded, summarized in the 12-30 brief §a).

### a.1 The 12-29/30 landings still stand (context; full detail in the 12-30 brief)

- **Serving RESTORED UP** (user word 12-29: *"host the inference server, most
  performant varient with long ctx"*) — up since 12-29 19:21Z on the measured
  most-performant long-ctx config, now in a screen session.
- **chunk-8192@262K A/B CLOSED: REJECT** (user word *"a/b it"*; commit
  `9860680`; record `results/inferzero-chunk8192-ab-20261229/`) — +22.0% cold
  prefill but -36.8% generation (expert-cache squeeze; misses 1.3->3.1 GiB);
  the config of record (chunk 2048) stands.
- **Screen-session serving** (user request) — session `serve-inferzero`;
  attach `screen -r serve-inferzero`; **NEW RESTART STANDARD =
  serve-screen.sh**.
- **Web UI + /metrics ENABLED** (user word *"do it"*; commit `d2289a2`) —
  `/` serves the inferzero web app, `/metrics` serves Prometheus; **NEW
  STANDARD: webui ON**.

## (b) Perf / verdict ledger (deltas since the 2026-12-30 brief)

**No new measurements this cycle** (static day — no campaign ran). The ledger
stands exactly as recorded in the 12-30 brief §b. Restated for continuity:

| quantity | value | status |
|---|---|---|
| **Anchor of record** (pending ratification) | pp512 **1065.64** / tg128 **47.37** | Gate-C re-anchor (inferzero .04 fast-mode); old anchor 741.44/45.16 kept as lineage |
| **Serving config of record** | inferzero .04 FAST, UD-IQ2_XXS, ctx 262144, chunk 2048, session-cache 8G, think-budget 8192, **webui ON**, screen `serve-inferzero`, :8080 | **UP** since 12-29 19:21Z |
| Recorded cold-prefill trade @262144 | 106K 656.0-660.2 t/s, 155K 614.5-616.1 (graceful), gen 37-46 | S5 battery + chunk-8192 arm-A reproduction |
| **chunk-8192 A/B** | REJECT (-36.8% gen @106K, expert misses x2.4) | closed 12-30; curve mapped at both ends (2048 + 8192) |
| **T2 stack** | CLOSED — adjudication PERSISTS (#128; adoption NO) | #126 flag stays as landed |
| **#124 .22.03 opt-in battery on B50** | NEUTRAL — serving stays .04 | 12 quiet-window runs; reply DRAFT awaiting sign-off |

**Community context (theirs, not ours; unchanged):** catduckgnaf's three-knob
(`ARC_MOE_SEG=1`/`ARC_HC_UPMIX=16`/`ARC_MOE_WY=4`) +7.0%/+9.7% fast-mode
prompt numbers and the MXFP4 +70% 12K-prompt 5-card number — context only, not
transferable to our 262K plan-size / single-card config.

## (c) Plain-English status

A quiet day — and that's the system working as designed, not a stall. Nothing
new landed because nothing was ordered to: the four things you asked for on
12-29/30 (server back up, the chunk-8192 A/B, screen-session serving, web UI +
metrics) all completed and are recorded, and since then there has been no new
instruction and no new measurement to run. The server is up and healthy on the
same measured-best long-context config, now in a screen session you can attach
to with the web UI and a metrics endpoint live. Upstream is still completely
quiet — the one B580 verdict we're waiting on (the input that would turn the
next serving-upgrade decision into a defaults test instead of a knob chase)
hasn't posted in about five days, and the other two threads we're watching
have been silent for 9-13 days. The watchdog is healthy and the public GitHub
mirror is clean (scrubbed `public` branch only; the accidental internal branch
from 12-29/30 was deleted yesterday and stays deleted). The machine is lightly
loaded and idle. **The same six decisions are queued for you (§d), each with a
recommended default — nothing is blocked on me, everything is waiting on your
word.** The system keeps itself alive and waits; this is exactly the intended
behavior for a board with an empty roadmap and a standing user-steer gate.

## (d) Recommendations awaiting ratification (answer in terse codes)

Unchanged from the 12-30 brief (no new state to fold in); answers in terse
codes as usual ("1 a 2 yes...").

1. **#124 reply sign-off**: post `docs/INFERZERO-124-MOE-OPTINS-DRAFT.md`
   verbatim (the .22.03 qin/swq/QSA_SLM NEUTRAL battery, 12 quiet-window runs,
   UD-IQ2_XXS single-card). The thread has NOT moved since 12-26 (~5.3 days) —
   the freshness caveat is static (the draft answers the .22.03 opt-in test
   request that was never formally closed; a one-line context note
   acknowledging the thread's age is optional). **RECOMMEND: post as drafted**
   (sign-off one word). DO-NOT-POST without your sign-off.
2. **Anchor re-decision ratification**: adopt the Gate-C re-anchor (pp512
   1065.64 / tg128 47.37) as the anchor of record. Effectively EXECUTED via
   #127. **RECOMMEND: ratify** (formality).
3. **Serving-path follow-ups** (user-steered; none armed). Serving is UP, so
   the old "restart first" precondition is void — these are measurement
   campaigns that stop/restart serving inside their own harness. Status:
   **(a) chunk-8192 @262K = CLOSED/RESOLVED** (REJECT — no longer an option);
   remaining: **(b)** S2b `--chunk 4096` middle cell — low expected value now
   (the 131K S2 gen-guard fail and the 262K collapse trace to the same
   expert-cache squeeze, so 4096's gen cost at 262K is plausibly negative too;
   a middle cell would mainly quantify the curve); **(c)** deeper gen A/B;
   **(d)** serving-depth MTP A/B (the only orthogonal tg lever left; MTP is OFF
   in serving); **(e) serving-upgrade A/B — inferzero latest ± the three knobs
   (`ARC_MOE_SEG=1 ARC_HC_UPMIX=16 ARC_MOE_WY=4`) on our serving config**.
   Status of (e): the B580 default-verification outcome is STILL UNPOSTED
   (re-probed this run) — wait condition unchanged. Execution-time rule stands:
   A/B against the **latest release then-current**. Caveats: knob gains measured
   at 4K/16K on a 32K-class plan (our 262K plan-size behavior unmeasured);
   SEG's 48-143 MiB needs free VRAM (GPU residency 14.38 GiB at ctx 262144 —
   verify headroom); needs a quiet GPU window. **RECOMMEND: hold (e) for (i)
   your word + (ii) optionally the B580 outcome known; (b)-(d) unchanged — none
   beats (e) for expected value right now.**
4. **Disk P2-P5**: parked (~105G more reclaimable; 271G free now).
   **RECOMMEND: leave parked** (hygiene, not urgency).
5. **BIOS PL1 15W persistence**: host up 10d16h; bands remain excellent.
   **RECOMMEND: no action** unless you want reboot-proof tuning.
6. **Quality axis** (per-tier PPL): still parked (8a). **RECOMMEND: stays
   parked** while serving is the focus.

## (e) Queue state — what waits on whom

- **Waiting on YOU**: the §d words — (1) #124 reply post-y/n, (2) anchor
  ratification y/n, (3) serving-path follow-up choice (b-e, default = hold),
  (4-6) parking confirmations (default = as-is). Plus the standing
  user-steer gate on any new lane (roadmap EMPTY; DO-NOT-DISPATCH-without-a-
  user-word marker stands).
- **Waiting on upstream**: rizagp's B580 default-verification outcome (#124)
  — the input that would make §d.3(e) a defaults test instead of a knob chase;
  #253 and #34941 silent; the encoder/MXFP4 subthreads are theirs/community to
  drive (no action owed by us).
- **Waiting on nobody else**: 0 open PRs, 0 worktrees, 0 children, 0 queued
  lanes; cap 3 with 0 used. Serving UP (screen session `serve-inferzero`,
  webui ON). The watchdog (e0d367e29d15) covers session death and is
  arc-infer-scoped; the brief chain is covered through 12-31 (this run) and the
  20270101 successor is created + GATE-verified this turn (§f).
- **Cron-session constraint (standing)**: `delegate_task` from a cron session
  runs SYNCHRONOUSLY (recorded 2026-12-17) — a multi-hour measurement lane
  belongs to the interactive session, not to a brief run.

## (f) Orchestration

- **Watchdog**: `arc-infer-watchdog` (e0d367e29d15) every 30m, active,
  healthy (job record verified this run: enabled, scheduled, last_status=ok,
  deliver=origin + non-null origin block + failure_deliver null; 893 repeat
  ticks completed). Last real tick 2026-12-30 14:55 PST (a no-action tick —
  fingerprint flip from a transient `openpr:ERR` clearing, diagnosed as a
  monitor-side artifact, board re-verified idle-clean inside it); the
  monitor-scoping fix (12-27 11:56 PST) is holding — DO-NOT-REVERT. Silence
  before/after that = zero fingerprint movement (its components are open PRs +
  worktrees + arc-infer child transcripts — master commits and serving state
  are not components). Last failure 2026-12-21 (repetition-loop, recovered).
  Serving is UP — normal watchdog serving checks resume.
- **Brief chain**: 20261231 one-shot fired ON SCHEDULE (this run; thirteenth
  consecutive on-schedule firing; job record verified: enabled, deliver=origin
  + non-null origin + failure_deliver null). Successor
  `arc-infer-morning-brief-20270101` (schedule 2027-01-01T05:50:00-08:00,
  --repeat 1) created this turn and GATE-verified per the recorded protocol:
  deliver=origin + non-null origin block + failure_deliver null/absent, then
  `cron/scheduler_preflight.py::_preflight_check_delivery` under
  `~/.hermes/hermes-agent/venv/bin/python3.11` (PYTHONPATH
  ~/.hermes/hermes-agent) — PASS required before turn end (the
  create-time fabrication class has recurred on 20261219, 20261226, 20261229,
  20261230 and 20261231 and was surgically repaired each time; the gate-level
  verify is mandatory).
- **Autonomous continuation**: this brief is a checkpoint, NOT an exit. With
  the roadmap empty, the DO-NOT-DISPATCH marker standing, and no user steer
  pending beyond the §d asks, the correct autonomous posture is: no dispatch,
  no merges, no host writes — every candidate lane is user-steered. The next
  meaningful signals are: your §d answers; an upstream post (#124 B580
  outcome); or parent activity of any kind.

## (g) Plain-English bottom line

A quiet, clean day — the system idling exactly as designed. Nothing new landed
because nothing was ordered to; the four 12-29/30 directives (server up, the
chunk-8192 A/B which came back a clean pre-registered NO, screen-session
serving, web UI + metrics) are all complete and recorded. The server is up and
healthy on the measured-best long-context config. Upstream is still fully quiet
(~5 days on the one verdict that matters to the next upgrade decision). The
watchdog and the brief chain are both verified healthy through a thirteenth
on-schedule firing, and the public mirror is clean. The same six decisions are
queued for you (§d, all with defaults). The system keeps itself alive and
waits for your word — the intended steady state while the roadmap is empty and
the user-steer gate stands.
