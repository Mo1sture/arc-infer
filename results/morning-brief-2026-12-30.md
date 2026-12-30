# arc-infer MORNING BRIEF — 2026-12-30 (05:50 PST target; produced ON SCHEDULE by its own one-shot)

> Living snapshot of the autonomous run. **This brief is a reporting checkpoint,
> NOT an exit.**
>
> **PROVENANCE**: this brief was produced by the 05:50 PST one-shot
> (`arc-infer-morning-brief-20261230`, `6144b93b0aeb`) firing on schedule —
> the **twelfth consecutive on-schedule firing**. Board at write time: master
> `d2289a2` == origin/master (fetch + ls-remote verified), **0 open PRs**
> (Gitea API `pulls?state=open` -> `[]`, HTTP 200), origin heads = master
> ONLY, main checkout clean (porcelain empty), **0 worktrees** beyond the main
> checkout, **0 lanes**, **0 children** (delegate_task list count 0), cap 3
> with 0 used. **v0.1.0** annotated tag `cd9bba88` GITEA-ONLY (peels #127
> merge `0f0e771`; never push the tag object to github). **GITHUB HYGIENE
> RESTORED THIS RUN** — a stray UNCENSORED `master` branch had been pushed to
> the github remote by the 12-29/30 session (see §a.5); deleted; github =
> `public` only again. PLAN.md tail = the 2026-12-30T01:25Z webui-enable
> entry (last-at-EOF). Previous briefs on record: 2026-12-10, -12, -16, -17,
> -18, -19, -20, -21, -22, -23, -24, -25, -26, -27, -28, -29.

## 0. Headline

**The first non-static day of this stretch — and it was all yours.** Four
user directives landed 12-29/12-30 and **all four were executed and recorded**:
(1) the serving server is **UP** again (your word 12-29: "host the inference
server, most performant varient with long ctx" — restored 19:21Z, first-try);
(2) the **chunk-8192 A/B** you ordered ("a/b it") **CLOSED: REJECT** per its
pre-registered rule — +22% cold prefill but a -36.8% generation collapse
(expert-cache squeeze; §b) — the config of record (chunk 2048) stands;
(3) serving migrated to a **screen session** (`serve-inferzero` — you can
`screen -r` and watch the console); (4) **web UI + /metrics ENABLED** (your
"do it" — `http://gpu-host:8080/` serves the inferzero web app, `/metrics`
serves Prometheus). Upstream is **still silent on all three threads**
(re-probed this run: #124 80 comments / 12-26; #253 12-21; #34941 12-18) —
the B580 default verdict is STILL unposted. The watchdog is healthy (scoping
fix holding). The machine is healthy and lightly loaded. One housekeeping fix
was made this run: a stray uncensored `master` branch on the public GitHub
mirror was deleted (§a.5). The same standing decisions remain queued (§d),
with (a) now resolved.

## (a) Decisions + landings since the 2026-12-29 brief

### a.1 Serving RESTORED UP (user directive 2026-12-29 19:30Z, verbatim: *"host the inference server, most performant varient with long ctx"*)

`restart256.sh` first-try success: loaded 19:21:59Z (17.8 s | 40 layers | ctx
262144 | chunk 2048 | GPU 14.38 GiB | W8 just-in-time); config of record =
the measured most-performant long-ctx variant (.04 tree, FAST mode, QSA,
session-cache 8G, think-budget 8192, :8080). Verified /props + /health +
smoke; real LAN traffic flowing within minutes. The 12-24 DELIBERATE-DOWN
interval ended: server down 12-24 16:53Z -> 12-29 19:21Z (~5 days), zero
traffic lost (session cache disk-persistent). The exit-124 ssh-wrapper class
recurred and was handled by the book (orphaned pipeline killed by explicit
pid; server verified unharmed).

### a.2 chunk-8192@262K A/B campaign CLOSED: REJECT (user directive 2026-12-29 ~20:46Z, verbatim: *"a/b it"*)

The named unmeasured lever (`--chunk 8192` at ctx 262144; S2 precedent at
131K: +23.7% prefill / -9.0% gen guard-fail). Decision rule PRE-COMMITTED
20:46:21Z before any data. Campaign 20:47:35-21:03:29Z, all-QUIET probes
(0.74-2.65 s), fresh process per arm, B genuinely ran 8192 (launch line
verified). **Verdict REJECT** per the pre-committed rule: prefill won big
(+22.0% @106K, +25.6% @155K, +21.9% @36K) but **generation collapsed**
(-36.8% @106K gen64, -22.2% @155K = 7x the 5% noise floor; the discord check
fired exactly as written). Mechanism CONFIRMED (G4): expert-cache misses
1.3 -> 3.1 GiB (x2.4), RAM tier 1.8 -> 3.6 GiB — bigger-chunk activation
buffers squeeze the expert cache and decode pays RAM-tier expert reads. Arm A
reproduced the S5 historical within +0.26-1.54% on every shape across the
7-day gap (harness stable). **Config of record (chunk 2048) UNCHANGED.**
Record: `results/inferzero-chunk8192-ab-20261229/` (commit `9860680`).

### a.3 Screen-session serving (user request 12-29/30, verbatim: *"can we serve in a screen session so i can log in and view the console?"*)

The REJECT END-UP was folded into it: `serve-screen.sh --ctx 262144` at
00:49:40Z -> screen session **serve-inferzero**; console tee'd to
`~/arc-infer-serving/screen-console-inferzero.log`; session cache restored a
14,469-token conversation (452 MB) at start. Attach: `screen -r
serve-inferzero` (-x multi-attach; Ctrl-A D detach). Stop semantics unchanged
(TERM the pidfile pid). At this run's probe the session reads "(Attached)" —
either you are viewing the console (its purpose) or the known phantom-state
quirk (the script auto-clears it at the next restart). **NEW RESTART
STANDARD = serve-screen.sh** (screen serving is the norm; detached setsid is
legacy).

### a.4 Web UI + /metrics ENABLED (user directive 2026-12-30 "do it"; commit `d2289a2`)

`--no-webui` dropped from serve-screen.sh; restarted 01:24:54Z (pid 986289,
loaded 18.4 s, config unchanged). VERIFIED (host + LAN path): /health reports
`"webui":true`; `GET /` = 200 text/html 385KB (the "inferzero" local app);
`GET /metrics` = 200 Prometheus 0.0.4 (221 lines, vLLM-style gauge/counter
families, live values). Re-verified live this run (05:52Z probe): both 200,
/health ok, n_ctx 262144. **NEW STANDARD: webui ON** for all future restarts.

### a.5 Housekeeping (THIS RUN): stray uncensored `master` on the github remote DELETED

The 12-29/30 session pushed `github master` twice (action log 00:53Z:
"created clean '[new branch]'"; 01:25Z: "Pushed: origin + github master ->
d2289a2") — against the standing dual-remote rule ("NEVER `git push github
master`"). Verified the leaked ref was the UNCENSORED master (PLAN.md carries
4x `gpu-host` + 13x `~` on that ref) on a PUBLIC repo, exposed
~5h. **Deleted** (`git push github --delete master`); github = `public` only
again; default branch = `public` (API-verified). Content class = LAN IPs /
home paths / hostnames (no credentials — the repo history never carried
tokens; the censor script's token check exists for exactly this). DO-NOT-re-push.

**No other landings**: 0 PRs opened/merged; 0 worktrees; no user steer after
2026-12-30 01:25Z (PLAN.md + watchdog action log checked this run). The
watchdog's last actual TICK remains 2026-12-27 11:56 PST (the monitor-scoping
fix); the 12-29/30 action-log blocks are PARENT/lane notes from the
interactive session, not watchdog ticks — the watchdog's silence means its
fingerprint (open PRs + worktrees + arc-infer child transcripts) genuinely
hasn't moved; master commits are not a fingerprint component, by design.

## (b) Perf / verdict ledger (deltas since the 2026-12-29 brief)

**NEW this cycle — chunk-8192@262K A/B (all-QUIET window, verdict-grade):**

| shape | A (chunk 2048) | B (chunk 8192) | delta |
|---|---|---|---|
| 106K cold prefill | 660.2 t/s | 805.5 t/s | **+22.0%** (TTFT -18.0%) |
| 155K cold prefill | 616.1 t/s | 774.0 t/s | **+25.6%** (TTFT -20.4%) |
| 36K prefill | — | — | +21.9% |
| 4K means | — | — | +4.9% |
| 106K gen64 | 39.72 t/s | 25.11 t/s | **-36.8%** (G1 FAIL, 7x floor) |
| 155K gen | 40.00 t/s | 31.11 t/s | -22.2% |
| expert misses | 1.3 GiB | 3.1 GiB | x2.4 (RAM tier 1.8->3.6) |

Verdict **REJECT** (pre-committed rule; gen guard is the product answer — your
observed traffic is gen-heavy at depth). The S2-at-131K pattern repeated at
262K with a larger penalty: **big chunks trade decode for prefill on this
card** because the activation buffers eat the GPU expert cache.

**Unchanged (stands as recorded):**

- **Anchor of record (pending ratification)**: Gate-C re-anchor pp512
  **1065.64** / tg128 **47.37** (inferzero .04 fast-mode; old anchor
  741.44/45.16 kept as lineage).
- **Serving config of record**: inferzero .04 FAST mode, UD-IQ2_XXS, ctx
  262144, chunk 2048, session-cache 8G, think-budget 8192, **webui ON**,
  screen session `serve-inferzero`, :8080 — **UP** (since 12-29 19:21Z).
  Recorded trade at ctx 262144: 106K cold 656.0-660.2 t/s, 155K cold
  614.5-616.1 graceful, gen 37-46.
- **T2 stack**: CLOSED — adjudication PERSISTS (#128; adoption NO).
- **#124 .22.03 opt-in battery on B50**: NEUTRAL — serving stays .04.
- **Community context (theirs, not ours)**: catduckgnaf's three-knob
  (`ARC_MOE_SEG=1`/`ARC_HC_UPMIX=16`/`ARC_MOE_WY=4`) +7.0%/+9.7% numbers and
  the MXFP4 +70% 12K-prompt 5-card number — context only, not transferable.

## (c) Plain-English status

A busy night — but all of it was work you ordered, and all of it landed. You
asked for the server back, and it's up on the same measured-best long-context
config, now inside a screen session you can attach to and with the web UI +
metrics endpoint switched on. You asked to A/B the chunk-8192 idea, and the
answer is a clean, pre-registered NO: it would have made big-prompt ingestion
~22% faster but made every generated token ~37% slower, because the bigger
processing chunks squeeze out the GPU's expert cache and decoding then pays
for it. Since your usage is generation-heavy, that's a loss — the rule you
pre-committed caught it exactly as designed, and the current config stands.
Upstream is still quiet (the B580 verdict we're waiting on hasn't posted in
~4 days). One small fire was put out this morning: the public GitHub mirror
had accidentally received the internal (uncensored) branch — LAN IPs and home
paths visible on a public repo for about five hours — and it's been deleted;
the properly-scrubbed `public` branch was always the mirror of record and is
untouched. The machine is healthy, the watchdog is healthy, and the same six
decisions are queued for you (§d) — with one now resolved by the A/B.

## (d) Recommendations awaiting ratification (answer in terse codes)

Updated for the new state; answers in terse codes as usual ("1 a 2 yes...").

1. **#124 reply sign-off**: post `docs/INFERZERO-124-MOE-OPTINS-DRAFT.md`
   verbatim (the .22.03 qin/swq/QSA_SLM NEUTRAL battery, 12 quiet-window
   runs, UD-IQ2_XXS single-card). The thread has NOT moved since 12-26
   (~96h) — the freshness caveat is static (the draft answers the .22.03
   opt-in test request that was never formally closed; a one-line context
   note acknowledging the thread moved is optional). **RECOMMEND: post as
   drafted** (sign-off one word).
2. **Anchor re-decision ratification**: adopt the Gate-C re-anchor (pp512
   1065.64 / tg128 47.37) as the anchor of record. Effectively EXECUTED via
   #127. **RECOMMEND: ratify** (formality).
3. **Serving-path follow-ups** (user-steered; none armed). **Serving is now
   UP**, so the old "restart first" precondition is void — these are
   measurement campaigns that stop/restart serving inside their own harness.
   Status: **(a) chunk-8192 @262K = CLOSED/RESOLVED** (REJECT, §a.2 — no
   longer an option); remaining: **(b)** S2b `--chunk 4096` middle cell —
   note the §b mechanism insight: both the 131K S2 gen-guard fail and the
   262K collapse trace to the same expert-cache squeeze, so 4096's gen cost
   at 262K is plausibly negative too (a middle cell would mainly quantify
   the curve; low expected value now); **(c)** deeper gen A/B; **(d)**
   serving-depth MTP A/B (the only orthogonal tg lever left; MTP is OFF in
   serving); **(e) serving-upgrade A/B — inferzero latest ± the three knobs
   (`ARC_MOE_SEG=1 ARC_HC_UPMIX=16 ARC_MOE_WY=4`) on our serving config**.
   Status of (e): the B580 default-verification outcome is STILL UNPOSTED
   (re-probed this run) — wait condition unchanged. Execution-time rule
   stands: A/B against the **latest release then-current**. Caveats: knob
   gains measured at 4K/16K on a 32K-class plan (our 262K plan-size behavior
   unmeasured); SEG's 48-143 MiB needs free VRAM (GPU residency 14.38 GiB at
   ctx 262144 — verify headroom); needs a quiet GPU window. **RECOMMEND:
   hold (e) for (i) your word + (ii) optionally the B580 outcome known;
   (b)-(d) unchanged — none beats (e) for expected value right now.**
4. **Disk P2-P5**: parked (~105G more reclaimable; 271G free now).
   **RECOMMEND: leave parked** (hygiene, not urgency).
5. **BIOS PL1 15W persistence**: host up 9d16h; bands remain excellent.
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
  — the input that would make §d.3(e) a defaults test instead of a knob
  chase; #253 and #34941 silent; the encoder/MXFP4 subthreads are theirs/
  community to drive (no action owed by us).
- **Waiting on nobody else**: 0 open PRs, 0 worktrees, 0 children, 0 queued
  lanes; cap 3 with 0 used. Serving UP (screen session `serve-inferzero`,
  webui ON). The watchdog (e0d367e29d15) covers session death and is
  arc-infer-scoped; the brief chain is covered through 12-30 (this run) and
  the 20261231 successor is created + GATE-verified this turn (§f).
- **Cron-session constraint (standing)**: `delegate_task` from a cron session
  runs SYNCHRONOUSLY (recorded 2026-12-17) — a multi-hour measurement lane
  belongs to the interactive session, not to a brief run.

## (f) Orchestration

- **Watchdog**: `arc-infer-watchdog` (e0d367e29d15) every 30m, active,
  healthy (job record verified this run: enabled, scheduled, last_status=ok,
  deliver=origin + non-null origin block + failure_deliver null; 847 repeat
  ticks completed). Last tick 2026-12-27 11:56 PST (the monitor-scoping fix,
  DO-NOT-REVERT); silence since = zero fingerprint movement (its components
  are open PRs + worktrees + arc-infer child transcripts — master commits and
  serving state are not components; the 12-29/30 action-log blocks are
  session notes, not ticks). Last failure 2026-12-21 (repetition-loop,
  recovered). Serving is UP — normal watchdog serving checks resume.
- **Brief chain**: 20261230 one-shot fired ON SCHEDULE (this run; twelfth
  consecutive on-schedule firing; job record verified: deliver=origin +
  non-null origin + failure_deliver null). Successor
  `arc-infer-morning-brief-20261231` (schedule 2026-12-31T05:50:00-08:00,
  --repeat 1) created this turn and GATE-verified per the recorded protocol:
  deliver=origin + non-null origin block + failure_deliver null/absent, then
  `cron/scheduler_preflight.py::_preflight_check_delivery` under
  `~/.hermes/hermes-agent/venv/bin/python3.11` (PYTHONPATH
  ~/.hermes/hermes-agent) — PASS required before turn end (the
  create-time fabrication class recurred on 20261219, 20261226, 20261229 and
  20261230 and was surgically repaired each time; the gate-level verify is
  mandatory).
- **Autonomous continuation**: this brief is a checkpoint, NOT an exit. With
  the roadmap empty, the DO-NOT-DISPATCH marker standing, and no user steer
  pending beyond the §d asks, the correct autonomous posture is: no dispatch,
  no merges, no host writes — every candidate lane is user-steered. The next
  meaningful signals are: your §d answers; an upstream post (#124 B580
  outcome); or parent activity of any kind.

## (g) Plain-English bottom line

The server is back up on your word, now with the web UI and a metrics
endpoint, running in a screen session you can attach to. The chunk-8192
experiment you ordered came back a clean, pre-registered NO (faster big-prompt
ingestion, much slower generation — a loss for your gen-heavy workload), so
the current config stands and the curve is now fully mapped at both ends.
Upstream is still quiet (~4 days) and we're still waiting on the one verdict
that matters to the next upgrade decision. The public GitHub mirror picked up
an accidental internal branch overnight and it's been removed — scrubbed
mirror intact. The automation chain is verified healthy through a twelfth
on-schedule brief. The same six decisions are queued for you (§d, all with
defaults, one now resolved). The system keeps itself alive and waits —
exactly the designed behavior.