# arc-infer MORNING BRIEF — 2027-01-01 (05:50 PST target; produced ON SCHEDULE by its own one-shot)

> Living snapshot of the autonomous run. **This brief is a reporting checkpoint,
> NOT an exit.**
>
> **PROVENANCE**: this brief was produced by the 05:50 PST one-shot
> (`arc-infer-morning-brief-20270101`, `e96fb83ecd12`) firing on schedule —
> the **fourteenth consecutive on-schedule firing**. Board at write time: master
> `0f48bc7` == origin/master (fetch + rev-parse verified), **0 open PRs**
> (Gitea API `pulls?state=open` -> `[]`, HTTP 200), origin heads = master
> ONLY, main checkout clean (porcelain empty), **0 worktrees** beyond the main
> checkout, **0 lanes**, **0 children** (delegate_task list count 0), cap 3
> with 0 used. **v0.1.0** annotated tag `cd9bba88` GITEA-ONLY (peels #127
> merge `0f0e771`; github carries NO tags — re-verified this run). github =
> `public` ONLY after this run's leak-fix (the update session's push re-added
> an uncensored `master`; deleted this run — see §f); public tip will be
> re-censored after this brief commit. PLAN.md tail = the 2027-01-01T05:42Z
> update-ADOPTED entry (last-at-EOF). Previous briefs on record: 2026-12-10,
> -12, -16, -17, -18, -19, -20, -21, -22, -23, -24, -25, -26, -27, -28, -29,
> -30, -31.

## 0. Headline

**A major landing overnight — and the user was in the loop for the hard part.**
The "update inferzero" directive (2027-01-01 ~01:2xZ) was executed end-to-end
by the interactive session and is now the serving standard: engine
**.04/fc1d1a84 -> 2026.12.31.02/a79b15e8, ADOPTED**, probe **~2x the old
reference at every shape** (4K +114%, 36K +116%, 106K +93% prefill; TTFT -48%
to -54%; gen +17.3% at 106K — and gen@106K 46.60 exceeds the .04-era
best-ever 45.89). The road there was rough and is fully recorded: the .04
server SIGABRT'd ~01:01Z after ~2 days (Xe driver direct-submission path; the
209K-token conversation was saved first), left the GPU forcewake-dead, killed
the first .31.02 launch at zeInit, and a sysfs GPU-reset attempt hard-locked
the platform (~4h) until **the user rebooted the VM via console ~05:33Z**.
Clean reboot -> clean GPU (0 MMIO errors) -> launch 05:35:05Z (one-time
OpenCL kernel compile, 65.9s load) -> auto plan chunk 4096 (expert squeeze
negligible: misses 1.4 vs 1.3 GiB) -> verified UP (health/webui//metrics/
props/smoke/LAN all green; session cache 4 conversations 6.9G intact, the
209K conversation present, lazy-loads). **Serving is UP right now on the new
engine** (verified live this run: screen `serve-inferzero` 8h17m uptime,
/health ok `webui:true` n_ctx 262144, web 200 + metrics 200, host load 0.08,
272G free/44%, 9G RAM available, dmesg clean — 0 wedged/MMIO-unreliable/abort
since the reboot). Upstream: the three watchlist threads are ALL unchanged
(#124 80 comments / 2026-12-26T06:17Z — B580 default-verdict still unposted,
~6.3 days; #253 our 12-21 post stands; #34941 our 12-18 pass stands) — but
**#131 (the multi-GPU thread) moved Dec 27-Jan 1**: rizagp merged a community
improvement to main today (`b66367a4`, not in a release yet) — signs of an
active upstream development cycle (context only). **GitHub hygiene regression
caught + fixed this run**: the update session's "pushed to both remotes"
re-added an UNCENSORED `master` to the github remote (the 12-29/30 leak
class); deleted — github = `public` only again, no tags. Watchdog healthy
(last run 05:40:49 ok, post-update board). The six standing asks (§d) are
restated with the update folded in; nothing new is armed because every
candidate lane is user-steered (roadmap EMPTY, DO-NOT-DISPATCH-without-a-
user-word marker stands).

## (a) Decisions + landings since the 2026-12-31 brief

**ONE major landing — the engine update — plus this run's hygiene fix.**

### a.1 inferzero update .04 -> 2026.12.31.02: ADOPTED (user directive "update inferzero", 2027-01-01)

Full record: `results/inferzero-update-20261231/` (README + raw: probe output,
tarball sha256 `6bffd39a...9078f`, launch console) + PLAN.md entry
`2027-01-01T05:42Z` (last-at-EOF) + watchdog action-log blocks (01:24Z update
window, 01:41Z freeze, 05:42Z complete+ADOPTED — freeze window CLOSED).
Compressed sequence:

1. **~01:01Z — the .04 server crashed on its own** (pid 986289, up ~2 days,
   serving a 209,247-token conversation at 99.9% expert hits): SIGABRT at
   `direct_submission_hw.inl:864` (Xe driver direct-submission path; core
   dumped). NOT the .31.02 headline crash-fix (that one is A770/A750
   linear_stream.h — B-series does not take that path), so **if it recurs on
   .31.02 it is a NEW upstream data point to report to rizagp** (watch item;
   dmesg clean for 8h17m post-reboot so far). Session cache saved BEFORE the
   abort (210,149 tok / 2632 MB, disk-written).
2. **01:28Z — first .31.02 launch died at zeInit**: the crash had left the GPU
   forcewake-dead (MMIO reads 0xFFFFFFFF; "Level Zero driver did not start").
3. **01:33Z — sysfs GPU reset hard-locked the platform** (tee stuck D-state;
   platform frozen ~4h; network dead). **~05:33Z — the USER rebooted the VM via
   console** (the only way out; recorded with thanks — this is the third time
   host-side recovery has needed a console/hypervisor action on this stack).
4. **05:35:05Z — launch succeeded** via `serve-screen.sh --ctx 262144`:
   first start compiled GPU kernels through the OpenCL platform (the
   release-notes one-time cost; "loaded in 65.9 s"); auto plan chose **chunk
   4096** with expert RAM tier 1.9 / GPU misses 1.4 GiB (vs the .04-era 2048
   plan's 1.8/1.3 — negligible squeeze, nowhere near the chunk-8192 collapse
   3.6/3.1). Launcher flag migration done: `--no-opt fn_precise` ->
   `--mode fast` (serve-screen.sh patched, host + scratch in sync; rollback =
   .04 tree kept at `~/inferzero-xunpack-20261221/`).
5. **VERDICT: ADOPTED as the serving standard**; auto chunk 4096 KEPT (no
   pin). **NEW CONFIG OF RECORD: .31.02/a79b15e8, --mode fast, ctx 262144,
   chunk 4096 (auto), webui ON (/ + /metrics), screen `serve-inferzero`,
   session-cache 8G, :8080.** Launch command given to the user stands as-is.
   New standing markers (from the record): **DO-NOT pin `--chunk 2048`**
   (keep-auto settled by probe), **DO-NOT re-run the .04-vs-.31.02 A/B**
   (verdict clear), 155K capacity probe on .31.02 = optional follow-up.

### a.2 This run (cron brief): GitHub hygiene regression caught + fixed

The update session's records say "pushed both remotes + public censored" —
the public side was done correctly (tip `1522450`, censoring verified: no
`gpu-host` anywhere on public), but the push ALSO re-added an uncensored
`master` branch to the github remote (the exact 12-29/30 leak class; the
default branch is `public`, so nothing user-facing leaked, but the branch was
fetchable). **Deleted this run** (`git push github --delete master`; verified:
github heads = `public` only, tags = none). The rule is unchanged and now has
a second occurrence on record: **never push anything but `master:public`
(the censor script's form) to the github remote** — a bare `git push github`
from a master checkout re-adds the uncensored branch.

### a.3 Everything else static

0 PRs opened/merged, 0 worktrees added/removed, 0 children dispatched, no
host writes this run (probe/ls only). No user directive beyond "update
inferzero" landed after 2026-12-31 14:00Z (PLAN.md + action-log checked).
The 12-29/30 directives (serving restored, chunk-8192 A/B REJECT, screen
serving, webui ON) all stand as recorded in the 12-30/12-31 briefs.

## (b) Perf / verdict ledger (deltas since the 2026-12-30 brief)

**ONE new measurement cycle — the update probe** (cold, cache-busted, unique
prefixes, real text; reference = arm A of the chunk-8192 A/B: .04/chunk-2048):

| shape | .31.02 auto-4096 | .04 ref-2048 | delta |
|---|---|---|---|
| 4K it0 | 1291.0 t/s (JIT-warm cell, labeled) | 657.2 | +96% |
| 4K it1 | **1549.7** t/s, TTFT 3.06s, gen8 51.59 | 725.6, 6.5s, 45.37 | **+114% / TTFT -53% / gen +13.7%** |
| 36K | **1610.2** t/s, TTFT 22.64s, gen8 39.35 | 744.0, 48.99s, 38.72 | **+116% / TTFT -54% / gen +1.6%** |
| 106K | **1274.1** t/s, TTFT 83.67s, gen64 46.60 | 660.2, 161.42s, 39.72 | **+93% / TTFT -48% / gen +17.3%** |

Also beats the old chunk-8192 champion (.04 arm B) by +58-78% at 36K/106K
WITHOUT its gen collapse — the prefill-vs-gen chunk tradeoff that forced the
chunk-8192 REJECT is substantially alleviated in the new engine. **Unmeasured
on .31.02: the 155K capacity region** (probe shapes end at 106K; the S5-shape
battery is the instrument if depth numbers are ever needed).

| quantity | value | status |
|---|---|---|
| **Serving engine of record** | inferzero **2026.12.31.02/a79b15e8**, --mode fast, ctx 262144, chunk 4096 (auto), webui ON, screen `serve-inferzero`, :8080 | **UP** since 01-01 05:35:05Z |
| Anchor of record | pp512 1065.64 / tg128 47.37 (Gate-C, measured on **.04**) | ratification ask now STALE as a forward reference — see §d.2 |
| chunk-8192 @262K | REJECT (-36.8% gen; expert misses x2.4) | closed 12-30; superseded in practice by .31.02 auto-4096 |
| T2 stack | CLOSED — adjudication PERSISTS (#128; adoption NO) | #126 flag stays as landed |
| #124 .22.03 opt-in battery | NEUTRAL — reply DRAFT awaiting sign-off | thread unchanged since 12-26 |

**Community context (theirs, not ours):** #131's Dec 27-Jan 1 activity is
manoreken2/rizagp on DeepSeek-V4.1-Flash Engram/multi-GPU work; rizagp merged
a zero-init improvement to main today (`b66367a4`, unreleased). catduckgnaf's
three-knob numbers remain context-only. **Upstream development is active
again** — a next release (possibly carrying the #124 B580 verdict) would not
be surprising soon.

## (c) Plain-English status

You told me to update inferzero, and it's updated, verified, and roughly
twice as fast as before on every prompt length we measure — including the
106K-token case that was our long-context pain point (time-to-first-token
cut roughly in half, and generation got FASTER too, which is unusual: the
old engine made you trade one against the other, and that trade is what
killed the chunk-8192 experiment). The update had a rough night: the old
server crashed on its own around 1 AM (a graphics-driver bug path, after two
days of solid service — your 209K-token conversation was saved automatically
and is intact), the crash left the GPU in a dead state that froze the whole
VM for about four hours, and you rebooted it from the console — that got us
clean. The new engine compiled its kernels on first start (one-time), picked
its own chunk size (4096, and the probe says trust it), and everything checks
out: web UI, metrics endpoint, your saved conversations, LAN access. Upstream
is still quiet on the three threads we watch, but the developer merged a
community fix to main today on the multi-GPU thread, so a new release may be
close. I also caught and fixed a mirror-hygiene slip from the update session
(the internal un-scrubbed history briefly re-appeared on the public GitHub
remote as an extra branch; deleted — the scrubbed `public` branch was always
correct and remains the only thing there). **The six decisions in §d are
restated with all of this folded in — nothing is blocked on me.**

## (d) Recommendations awaiting ratification (answer in terse codes)

Answers in terse codes as usual ("1 a 2 yes..."). Changes from the 12-31
brief are marked **[CHANGED]**; everything else is restated unchanged.

1. **#124 reply sign-off** (unchanged): post
   `docs/INFERZERO-124-MOE-OPTINS-DRAFT.md` verbatim (the .22.03 qin/swq/
   QSA_SLM NEUTRAL battery, 12 quiet-window runs). The thread has NOT moved
   since 12-26 (~6.3 days); a one-line context note acknowledging the thread's
   age is optional. **RECOMMEND: post as drafted.** DO-NOT-POST without
   sign-off.
2. **Anchor re-decision** **[CHANGED]**: the pending ask was to ratify the
   .04-era Gate-C re-anchor (pp512 1065.64 / tg128 47.37). The engine has now
   moved ~2x under it, and the update probe is NOT verdict-grade (no w0
   control, no window stamps) — so ratifying the .04 numbers as the FORWARD
   anchor of record is stale. **RECOMMEND: (i) ratify the .04 Gate-C numbers
   as the .04-era anchor of record / lineage (formality, keeps the ledger
   honest), and (ii) treat a .31.02-based Gate-C anchor campaign as an
   optional user-steered follow-up when verdict-grade reference numbers for
   the new engine are wanted.**
3. **Serving-path follow-ups** (user-steered; none armed). Serving is UP on
   .31.02. Status after the update:
   **(a) chunk-8192 @262K = CLOSED/REJECT** (unchanged);
   **(b) S2b chunk-4096 middle cell on .04 = now SUPERSEDED in practice**
   (.31.02's auto-4096 beats the old pinned reference everywhere; a .04-era
   middle cell would only quantify a dead engine's curve) — **recommend
   drop**;
   **(c) deeper gen A/B** — unchanged, low priority now (gen improved +1.6 to
   +17.3% with the update);
   **(d) serving-depth MTP A/B** — unchanged; still the only orthogonal tg
   lever left, MTP is OFF in serving;
   **(e) serving-upgrade A/B** — **EXECUTED by the update itself** (user
   directive, adopted with probe evidence). The residual question is only the
   three-knob variant A/B (`ARC_MOE_SEG=1 ARC_HC_UPMIX=16 ARC_MOE_WY=4`) on
   .31.02 — no longer tied to the B580 wait (the upgrade happened anyway);
   expected value is unmeasured on the new engine (the knob numbers were
   .28-era, 4K/16K, 32K-class plans). **RECOMMEND: (e) closed; keep (d) as
   the only standing candidate if you ever want more tg; the knob A/B is
   optional curiosity, not a lever with a measured case.**
4. **Disk P2-P5** (unchanged): parked (~105G more reclaimable; 272G free).
   **RECOMMEND: leave parked.**
5. **BIOS PL1 15W persistence** **[NOTE]**: the host rebooted today (your
   console reboot, freeze recovery) — any runtime-only PL1 tuning did not
   survive it, but the measured performance is excellent regardless (the
   update probe above; load 0.08; bands nowhere near stressed). **RECOMMEND:
   no action** unless you want reboot-proof tuning (host-console lever).
6. **Quality axis** (per-tier PPL): still parked (8a). **RECOMMEND: stays
   parked** while serving is the focus.

## (e) Queue state — what waits on whom

- **Waiting on YOU**: the §d words — (1) #124 reply post-y/n, (2) anchor
  handling (recommend: lineage-ratify + optional .31.02 anchor campaign
  later), (3) follow-up confirmations (default = drop (b), keep (d) as the
  only standing candidate, (e) closed), (4-6) parking confirmations (default
  = as-is). Plus the standing user-steer gate on any new lane (roadmap
  EMPTY; DO-NOT-DISPATCH-without-a-user-word marker stands).
- **Waiting on upstream**: the #124 B580 default-verification verdict (still
  unposted ~6.3 days — now mainly of historical interest since the upgrade
  executed); #253/#34941 silent; #131 shows active development (next release
  possibly soon — if a new inferzero release lands, the standing rule applies:
  A/B against latest-release-then-current, user-steered).
- **Waiting on nobody else**: 0 open PRs, 0 worktrees, 0 children, 0 queued
  lanes; cap 3 with 0 used. Serving UP on .31.02 (screen `serve-inferzero`,
  webui ON, restart standard = serve-screen.sh --ctx 262144). The watchdog
  (e0d367e29d15) covers session death and is arc-infer-scoped; the brief
  chain is covered through 01-01 (this run) and the 20270102 successor is
  created + GATE-verified this turn (§f).
- **Cron-session constraint (standing)**: `delegate_task` from a cron session
  runs SYNCHRONOUSLY (recorded 2026-12-17) — a multi-hour measurement lane
  belongs to the interactive session, not to a brief run.

## (f) Orchestration

- **Watchdog**: `arc-infer-watchdog` (e0d367e29d15) every 30m, active,
  healthy (job record verified this run: last run 2027-01-01T05:40:49 ok —
  i.e. it ticked AFTER the 05:35 launch and saw the post-update board;
  deliver=origin + non-null origin block + failure_deliver null; the 12-27
  monitor-scoping fix holding — DO-NOT-REVERT). Its action-log blocks for the
  update window (01:24Z / 01:41Z / 05:42Z) are written by the update session
  per the boundary contract; the 05:42Z block CLOSED the freeze window. Its
  fingerprint components (open PRs + worktrees + arc-infer child transcripts)
  saw no movement — expected on a static-PR board even during a big landing
  (master commits and serving state are not components).
- **Brief chain**: 20270101 one-shot fired ON SCHEDULE (this run; fourteenth
  consecutive on-schedule firing). Successor
  `arc-infer-morning-brief-20270102` (schedule 2027-01-02T05:50:00-08:00,
  --repeat 1) created this turn and GATE-verified per the recorded protocol:
  deliver=origin + non-null origin block + failure_deliver null/absent, then
  `cron/scheduler_preflight.py::_preflight_check_delivery` under
  `~/.hermes/hermes-agent/venv/bin/python3.11` (PYTHONPATH
  ~/.hermes/hermes-agent) — PASS required before turn end (the
  create-time fabrication class has recurred on 20261219, 20261226, 20261229,
  20261230 and 20261231 and was surgically repaired each time; expect it —
  and it DID recur on THIS create, 6th occurrence: deliver/origin/failure_deliver
  all fabricated as `local:local-...` literals, origin null). This create ALSO
  carried a NEW off-by-one class: the record was named/scheduled as the
  successor-of-successor (20270103 @ 01-03) while its prompt was the 01-02
  brief's — which would have left the 01-02 slot uncovered. BOTH fixed
  surgically (atomic tmp+replace, backups `jobs.json.bak-20270101briefrepair{,2}`
  in ~/.hermes/cron/; origin block copied from proven record 69f36e76f86d):
  record `24c4f8ca6836` now = name `arc-infer-morning-brief-20270102`,
  schedule 2027-01-02T05:50:00-08:00, deliver=origin + origin NON-NULL +
  failure_deliver null; the record's prompt carries the lesson (job name +
  schedule MUST match the prompt's own milestone date — verify name+schedule+
  delivery fields TOGETHER, never deliver alone). GATE PASS: `_preflight_check_delivery`
  returns None under the hermes-agent venv python. Full detail: the watchdog
  action-log's `2027-01-01 05:50 PST — BRIEF RUN` block (last-at-EOF).
- **GitHub hygiene**: leak fixed this run (§a.2) — github = `public` only,
  no tags, default branch `public`; `public` re-censored after this brief
  commit (censor_public.sh; never `git push github master`, never bare
  `git push github`).
- **Autonomous continuation**: this brief is a checkpoint, NOT an exit. With
  the roadmap empty, the DO-NOT-DISPATCH marker standing, and no user steer
  pending beyond the §d asks, the correct autonomous posture is: no dispatch,
  no merges, no host writes — every candidate lane is user-steered. The next
  meaningful signals are: your §d answers; an upstream post (#124 B580
  verdict, or a new inferzero release — #131's activity suggests one may be
  near); a SIGABRT recurrence on .31.02 (new upstream data point); or parent
  activity of any kind.

## (g) Plain-English bottom line

The update you ordered is done, verified, and live: the server is roughly
twice as fast as before on every prompt length we test, your saved
conversations survived the crash-and-freeze night intact, and the new engine
picked a chunk size the probe says to trust. The one thing that went wrong
(the VM freeze) needed your console reboot and is fully recorded; the driver
crash that started it is a watch item — if it comes back on the new engine,
it's a fresh bug report for the developer. Upstream is quiet on our three
threads but active on a fourth, so a new release may be close. I fixed a
public-mirror hygiene slip from the update session and verified the whole
chain (watchdog, brief successor, serving health). The six decisions in §d
are queued for you with recommended defaults; the system keeps itself alive
and waits for your word.