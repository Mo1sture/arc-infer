# arc-infer MORNING BRIEF — 2026-12-24 (05:50 PST target; produced ON SCHEDULE by its own one-shot)

> Living snapshot of the autonomous run. **This brief is a reporting checkpoint,
> NOT an exit.**
>
> **PROVENANCE**: this brief was produced by the 05:50 PST one-shot
> (`arc-infer-morning-brief-20261224`, created + surgically repaired +
> GATE-verified during the 12-23 brief run) firing on schedule — the SIXTH
> consecutive clean firing (chain: 12-18/19 were the historical blockages,
> both repaired; 12-20 through 12-24 all on-schedule). Board at write time:
> master `363bdf0` == origin/master (fetch + ls-remote verified), **0 open
> PRs** (Gitea API `pulls?state=open` -> `[]`), remote heads = master ONLY
> (origin) + `public` ONLY (github, censored tip `9217d34`), main checkout
> clean, **0 worktrees**, **0 lanes**, **0 live children**, cap 3 with 0 used.
> **v0.1.0** annotated tag `cd9bba88` GITEA-ONLY (peels #127 merge `0f0e771`;
> never push the tag object to github). PLAN.md tail = the 2026-12-22 01:5xZ
> #124-battery entry (last-at-EOF; no entries since — no user steer landed
> after 2026-12-23 14:00Z in PLAN.md or the watchdog action log, both checked
> this run; the watchdog's 12-23 16:3x-19:4x + 12-24 00:5x-01:5x entries are
> all passive sibling-chunker-lane churn, zero arc-infer movement). Host:
> read-only probe 13:52Z — serving UP + healthy (inferzero .04 fc1d1a84,
> n_ctx 262144, pid 206306 unchanged — up 2d12h since the #124-window
> restart, listening 0.0.0.0:8080), load 0.10, 273G free / 44%, RAM 12G
> available. Previous briefs on record: 2026-12-10, -12, -16, -17, -18, -19,
> -20, -21, -22, -23.

## 0. Headline

**A second consecutive quiet board day — and the upstream front has gone
quiet too.** No lanes ran, no PRs opened, no user directives landed since
yesterday's brief (PLAN.md + watchdog action log both checked); the project
board is released, measured, idle, and the serving stack has been up 2d12h
without a restart. The one live front of yesterday — inferzero #124 (community
B50 tester catduckgnaf + the .23.01/.02 three-knob sweep +7.0%/+9.7% fast-mode
prompt + rizagp's pending B580 default-verification) — **has had ZERO new
activity for ~25 hours** (last comment 2026-12-23T13:04:28Z, verified via the
authenticated API this run; 71 comments total, all already covered by the
12-23 brief). #253 and llama.cpp #34941 likewise unchanged. So the
serving-upgrade A/B candidate (yesterday's §d.3(e)) remains exactly where it
was: recorded, user-steered, and correctly WAITING — the B580 outcome that
would tell us whether the three knobs become B-series DEFAULTS is still
unknown, and testing defaults beats chasing them. Everything awaiting the
user is unchanged and re-listed in §d with the same recommendations. Housekeeping
note only: a leftover `moe-window.sh` wrapper (host pid 205413, sleeping,
`tail`/`tee` children) from the 12-22 #124 test window is still on the host —
harmless, killable at the next host touch (not urgent; it holds no GPU).

## (a) Decisions + landings since the 2026-12-23 brief

**Repo board: NONE.** Master unchanged at `363bdf0` (the 12-23 brief commit);
0 open PRs; 0 worktrees; 0 children; PLAN.md decision-log tail unchanged
(2026-12-22 01:5xZ #124-battery entry, last-at-EOF). No user steer landed
after 2026-12-23 14:00Z — both sources checked this run. The v0.1.0 release,
the T2 closure (PERSISTS, #126 flag stays as landed, adoption NO per #128),
the serving switch (inferzero .04 fast-mode on :8080), the prefill-tuning +
ctx-256K campaigns, and the disk P1 reclaim all predate yesterday's brief and
are recorded there (§a items 1-11 of the 12-23 brief).

**Upstream — all three threads silent (verified 13:52Z this run):**

1. **inferzero #124** (`rizagp/inferzero`, open): `updated_at`
   2026-12-23T13:04:28Z — UNCHANGED; 0 new comments since the 12-23 brief's
   freshness cutoff; 71 comments total. The B580 default-verification outcome
   rizagp promised ("this is the kind of result that moves a default") has NOT
   posted yet. The three-knob sweep numbers (+7.0% @4K / +9.7% @16K fast-mode
   prompt, same logits, gen neutral, default-4K +2.9%, 16K row retracted as
   disk-noise) remain the latest word — already covered in yesterday's brief.
2. **inferzero #253**: unchanged (2026-12-21T19:33:11Z; our comment
   7924049177 stands).
3. **llama.cpp #34941**: unchanged (2026-12-18T06:23:37Z; silent since our
   12-18 post-fix pass report).

**Host (read-only probe 13:52Z, no GPU/build commands — no measurement lane
live):** serving UP + healthy on :8080 — engine inferzero 2026.12.21.04
(fc1d1a84), model UD-IQ2_XXS-00001-of-00002, n_ctx 262144, gpus 1, serverz
pid 206306 (up 2d12h; launcher pid 206205), `/health` ok; load 0.10; disk
273G free / 44%; RAM 12G available. Housekeeping: leftover
`~/inferzero-moe-test-20261222/moe-window.sh` wrapper (pid 205413, state S,
children = `tail -14` + `tee window.log`) — a sleeping remnant of the 12-22
test window; no GPU held, zero interference; candidate for cleanup at the
next host touch (a one-line `kill 205413` — user/host-ops discretion, since
the host is shared).

## (b) Perf / verdict ledger (deltas since the 2026-12-23 brief)

**NONE — no measurements ran.** The ledger stands exactly as recorded:

- **Anchor of record (pending ratification)**: Gate-C re-anchor pp512
  **1065.64** / tg128 **47.37** (inferzero .04 fast-mode; effectively
  executed via #127 — release notes + OPERATOR §4.1 cite the stamped anchor;
  old anchor 741.44/45.16 kept as lineage/historical).
- **Serving config of record**: inferzero .04 fast-mode, UD-IQ2_XXS, ctx
  262144, :8080 (user directive 2026-12-21 21:51Z; S1-winner tuning
  superseded by the ctx-256K directive; the recorded trade: 106K cold 656.0
  t/s vs S1-131K's 759.6, 155K cold 614.5 graceful).
- **T2 stack**: CLOSED — adjudication PERSISTS (#128 confirmatory re-run:
  MIXED class split, spread 19.44%; the ~880 slow class did NOT reproduce,
  the fast class did NOT collapse tight; the #126 pp512 REGRESSION flag stays
  as landed; adoption NO).
- **#124 .22.03 opt-in battery on B50**: NEUTRAL (swq +0.3-0.4% gen, qin
  -0.8-0.9%, both -0.3-0.5%, QSA_SLM neutral@36K) — serving stays .04.
- **Community sweep (theirs, not ours)**: .23.01/.02 three-knob
  (`ARC_MOE_SEG=1` / `ARC_HC_UPMIX=16` / `ARC_MOE_WY=4`) +7.0% @4K / +9.7%
  @16K fast-mode prompt on catduckgnaf's 4×B50/Q4_K_M-class surface — the
  input to the pending serving-upgrade A/B candidate (§d.3(e)), NOT our
  measured number.

## (c) Plain-English status

Nothing changed in the repo, and that is the point: the engine project is in
a released, measured, idle steady state (v0.1.0 tagged, serving live, every
campaign closed with a stamped record). The only externally-moving piece —
the inferzero developer thread about B50 MoE kernel opt-ins — paused ~25 hours
ago mid-conversation: a community B50 owner measured +7-10% prompt gains from
three new opt-in knobs, and the maintainer is verifying them on a B580 to
decide whether they become defaults. Until that verdict posts, our best next
measurement (an upgrade A/B of our serving stack to .23.02+ with those knobs)
stays correctly parked: it is user-steered, and waiting one or two days for
the defaults question to resolve is the recommended posture, not a delay.
Meanwhile the machine is healthy and idle (load 0.10, serving up 2.5 days,
273G disk free), the automation chain is verified (watchdog + brief one-shot,
sixth clean firing), and everything else is parked by your own earlier
decisions. In short: **the system is working as designed — autonomous, quiet,
and waiting on exactly four human words (§d).**

## (d) Recommendations awaiting ratification (answer in terse codes)

Unchanged from the 2026-12-23 brief §d — nothing has moved to invalidate any
of them; recommendations restated for convenience:

1. **#124 reply sign-off**: post `docs/INFERZERO-124-MOE-OPTINS-DRAFT.md`
   verbatim (the .22.03 qin/swq/QSA_SLM NEUTRAL battery, 12 quiet-window
   runs, UD-IQ2_XXS single-card). Freshness note (updated): the thread has
   now been silent ~25h, so the draft is no longer racing a live discussion —
   it remains the ONLY UD-IQ2_XXS single-card .22.03 data set (the surface
   rizagp now uses), and the ask was never formally closed. **RECOMMEND: post
   as drafted** (the verbatim-extraction posting mechanics stay intact; the
   optional one-line "thread has moved" acknowledgment is now optional since
   the discussion paused — but posting the draft AS-DRAFTED keeps the
   sign-off one word).
2. **Anchor re-decision ratification**: adopt the Gate-C re-anchor (pp512
   1065.64 / tg128 47.37) as the anchor of record, retiring 741.44/45.16 to
   historical status. Effectively EXECUTED already via #127. **RECOMMEND:
   ratify** (formality; keeps the decision log clean).
3. **Serving-path follow-ups** (user-steered; none armed): (a) S2 alternative
   `--chunk 8192` (+23.7% cold prefill, gen -9% guard fail); (b) S2b
   `--chunk 4096` middle cell; (c) deeper gen A/B; (d) serving-depth MTP A/B
   (the only orthogonal tg lever left); **(e) serving-upgrade A/B —
   inferzero .23.02+ (or latest) ± the three knobs (`ARC_MOE_SEG=1
   ARC_HC_UPMIX=16 ARC_MOE_WY=4`) on our serving config (UD-IQ2_XXS, fast
   mode, ctx 262144)**. Status of (e) since yesterday: the B580 default-
   verification outcome is STILL UNPOSTED (checked this run) — the wait
   condition is unchanged and still recommended: **(i) your word, and
   (ii) optionally the B580 outcome known**. Caveats to carry: knob gains
   measured at 4K/16K on a 32K-class plan (our 262K plan-size behavior
   unmeasured); SEG's 48-143 MiB needs free VRAM (our GPU residency is
   14.38 GiB at ctx 262144 — headroom must be verified before enabling);
   the .04→.23.02 release upgrade is its own A/B axis; needs a quiet GPU
   window. **RECOMMEND: hold (e) per (i)+(ii); (a)-(d) unchanged — none beat
   (e) for expected value right now.**
4. **Disk P2-P5**: parked (~105G more reclaimable; 273G free now).
   **RECOMMEND: leave parked** (hygiene, not urgency).
5. **BIOS PL1 15W persistence**: host up 3d16h; bands remain excellent
   (serving steady, load 0.10). **RECOMMEND: no action** unless you want
   reboot-proof tuning.
6. **Quality axis** (per-tier PPL): still parked (8a). **RECOMMEND: stays
   parked** while serving is the focus.

(New, non-blocking, FYI only: the leftover `moe-window.sh` wrapper on the
host — §(a) housekeeping note. No decision needed; fold into any future host
visit or ignore.)

## (e) Queue state — what waits on whom

- **Waiting on YOU**: the four words in §d — (1) #124 reply post-y/n,
  (2) anchor ratification y/n, (3) serving-path follow-up choice (a-e,
  default = hold), (4-6) parking confirmations (default = as-is). Plus the
  standing user-steer gate on any new lane (roadmap EMPTY;
  DO-NOT-DISPATCH-without-a-user-word marker stands).
- **Waiting on upstream**: rizagp's B580 default-verification outcome (#124)
  — the input that would make §d.3(e) a defaults test instead of a knob chase;
  #253 and #34941 silent (no action owed by us).
- **Waiting on nobody else**: 0 open PRs, 0 worktrees, 0 children, 0 queued
  lanes; cap 3 with 0 used. The watchdog (e0d367e29d15) covers session death;
  the brief chain is covered through 12-24 (this run) and the 20261225
  successor is created + GATE-verified this turn (§f).
- **Cron-session constraint (standing)**: `delegate_task` from a cron session
  runs SYNCHRONOUSLY (recorded 2026-12-17) — a multi-hour measurement lane
  (e.g. a dispatched §d.3(e) A/B) belongs to the interactive session, not to
  a brief run. If you say the word for (e) from chat, the interactive session
  dispatches it; a cron-run word would block the run for its duration.

## (f) Orchestration

- **Watchdog**: `arc-infer-watchdog` (e0d367e29d15) every 30m, state
  scheduled, last_status ok (per its own action-log entries; last ticks
  12-23 16:3x/17:4x/19:4x + 12-24 00:5x/01:5x PST = passive sibling-churn
  classification, zero arc-infer action — the DO-NOT-redispatch markers from
  the v0.1.0 era were discharged long ago). Action-log tail verified
  current through the 12-24 01:5x tick.
- **Brief chain**: 20261224 one-shot fired ON SCHEDULE (this run; sixth
  consecutive clean firing). Successor `arc-infer-morning-brief-20261225`
  (schedule 2026-12-25T05:50:00-08:00, --repeat 1) created this turn and
  GATE-verified per the recorded protocol: deliver=origin + non-null origin
  block + failure_deliver null/absent, then
  `cron/scheduler_preflight.py::_preflight_check_delivery` under
  `~/.hermes/hermes-agent/venv/bin/python3.11` (PYTHONPATH
  ~/.hermes/hermes-agent) — PASS required before turn end
  (the 20261218/19 fabrication classes: `local:` literals in deliver AND
  failure_deliver; field-check alone was the gap that let 12-19 block).
- **Autonomous continuation**: this brief is a checkpoint, NOT an exit. With
  the roadmap empty and the DO-NOT-DISPATCH marker standing, the correct
  autonomous posture today is: no dispatch, no merges, no host writes — the
  board is idle-clean and every candidate lane is user-steered. The next
  meaningful signals are: your §d answers; an upstream post (#124 B580
  outcome, #253, #34941); or parent activity of any kind.

## (g) Plain-English bottom line

Quiet day #2: repo unchanged, serving healthy and idle for 2.5 days, the
upstream conversation paused overnight, automation chain verified through a
sixth on-schedule brief. Nothing is broken, nothing is stranded, nothing is
running that shouldn't be. Four decisions are queued for you (§d, all with
defaults); one upstream outcome (the B580 verdict) would sharpen the biggest
pending measurement candidate. Until then the system keeps itself alive and
waits — exactly the designed behavior.