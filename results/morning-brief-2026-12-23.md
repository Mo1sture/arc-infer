# arc-infer MORNING BRIEF — 2026-12-23 (05:50 PST target; produced ON SCHEDULE by its own one-shot)

> Living snapshot of the autonomous run. **This brief is a reporting checkpoint,
> NOT an exit.**
>
> **PROVENANCE**: this brief was produced by the 05:50 PST one-shot
> (`43543fb89678`, arc-infer-morning-brief-20261223; execution
> `bdce7faebfe84f179964dc48ca1b7db2`) firing on schedule — the next link
> after the 12-22 brief's fourth-consecutive-clean record (the 18/19 chain
> repairs are historical; both briefs exist on record). Board at write time:
> master `c2e6cb3` == origin/master, **0 open PRs** (Gitea API-verified),
> remote heads = master ONLY, main checkout clean, **0 worktrees**, **0
> lanes**, **0 live children**, cap 3 with 0 used. **v0.1.0** annotated tag
> `cd9bba88` on origin (GITEA-ONLY — never push the tag object to github).
> PLAN.md tail = the 01:5xZ #124-battery entry (last-at-EOF; no entries since
> — no user steer landed after 2026-12-22 14:00Z in PLAN.md or the watchdog
> action log, both checked this run). Host: read-only probe 13:51Z — serving
> UP + healthy (inferzero .04 fc1d1a84, n_ctx 262144, pid 206306 unchanged —
> up ~36h since the #124-window restart), load 0.12, 275G free / 43%.
> Previous briefs on record: 2026-12-10, -12, -16, -17, -18, -19, -20, -21,
> -22.

## 0. Headline

**A quiet board day with one live front: upstream #124 moved — and it moved
toward our serving config.** No lanes ran, no PRs opened, no user directives
landed since yesterday's brief (verified in PLAN.md + the watchdog action
log); the project board is released, serving, measured, idle. Meanwhile the
inferzero #124 thread ("Arc Pro B50: the shared GEMM layer and speed") became
actively hot overnight: community B50 owner **catduckgnaf** (Fedora 45 /
Xeon / container — a different machine; our posting identity is Mo1sture,
confirmed by comment authorship) independently converged on the SAME
measurement surface we use (UD-IQ2_XXS, fast mode, single B50), and new
releases **2026.12.23.01 / .23.02** shipped with three new prefill opt-ins —
`ARC_MOE_SEG=1` + `ARC_HC_UPMIX=16` + `ARC_MOE_WY=4` — measured at
**+7.0% at 4K / +9.7% at 16K prompt, same logits, generation unchanged**
(A-B-B-A, fastest-of-three methodology). rizagp's answer: "this is the kind
of result that moves a default" — he is verifying them on the B580 and they
**may become B-series defaults** with catduckgnaf's numbers in
docs/before-after.md. Our serving runs .04 — two-to-three releases behind —
so a **serving-upgrade A/B (.04 → .23.02+ / the three knobs on our config)**
is now the natural next measurement candidate (user-steered; NOT dispatched —
roadmap empty, DO-NOT-DISPATCH marker stands, and the cron session cannot run
multi-hour lanes anyway). The #124 reply draft awaiting your sign-off is
still valid and still the only UD-IQ2_XXS single-card .22.03 data point —
with one freshness caveat (§d.1). Everything else: unchanged, parked,
recorded.

## (a) Decisions + landings since the 2026-12-22 brief

**Repo board: NONE.** Master unchanged at `c2e6cb3` (the 12-22 brief commit);
0 open PRs; 0 worktrees; 0 children; PLAN.md decision log tail = the 01:5xZ
#124-battery entry; the watchdog action log's last entry = its 20:20 PST
12-22 passive tick (idle-clean, board unchanged since the 13:58Z brief run).
No user steer landed after 2026-12-22 14:00Z — checked both sources this run.
The v0.1.0 release, the T2 closure, the serving switch, the tuning campaign,
the ctx-256K trade, and the disk P1 reclaim all predate yesterday's brief and
are recorded there (§a items 1-11).

**Upstream #124 — the live front (chronological; all times UTC):**

1. **12-22 01:57Z — catduckgnaf ran the .22.03 opt-in battery independently**,
   on 4×B50 TP-split with Q4_K_M (`--gpus 4`, split over 4 GPUs): tg128 ~+1%
   with qin/swq (median step 15.0→14.8 ms; first-run kernel-build caveat
   labeled), QSA_SLM ~3% SLOWER at 33.9K (qsa_select 22.05→22.75 ms/GPU).
   Different config from ours (their multi-GPU Q4_K_M vs our single-card
   UD-IQ2_XXS) — same release, same knobs, same "nothing big here" conclusion
   at gen; complementary, not contradictory. (Comment 7933710578.)
2. **12-22 11:31-13:04Z — the 3,200-target question + the default-mode
   XMX-attention finding.** catduckgnaf asked whether the 3,200 tok/s 4K
   target assumed IQ4_XS experts streaming (19.1 GiB file > 16 GB card);
   rizagp answered (12-23 01:19Z): it was scaled from the B60's 4,000 where
   they fit — **sweep on UD-IQ2_XXS, experts resident, fast mode; "that's the
   number the target is checked against."** Meanwhile catduckgnaf's .22.07
   standard-set logs surfaced a source-level finding: **default mode has NO
   XMX prompt attention on B50** — the int8 KV cache's 4-scales-per-row
   (`kv8_sb()=4`) makes `attn_x.cl` refuse the build ("at most 4 q heads per
   sub-group"), so default falls back to plain `attn_q8`; fast mode builds it.
   That fallback is "most of" their measured +89-90% fast-vs-default prompt
   gap (775→1461 / 741→1412 tok/s on IQ4_XS) — an independent corroboration
   of our +78.8% pp4096 fast-mode measurement on .04 from a different card
   config, quant, and release. They also flagged a benign self-check false
   positive ("attn_fx differs from attn_q8 by 1.73e+00 … please report" —
   the check builds SB=1 scales and compares against the SB=4 kernel).
3. **12-22 16:44Z — catduckgnaf's single-card B50 target table (IQ2_XXS,
   .22.04)**: 4K prompt 1,060-1,084 tok/s vs the 3,200 target (far below —
   their profile puts `hc_gemm_f32` at 39.2% of prompt time at 8% of
   bandwidth, the outlier kernel); generation 56-57 vs the 52 target (ABOVE);
   code-with-MTP 86-93 vs the 74 target (ABOVE, 72.5% draft acceptance).
   Sweeps: tuned work-group set +3.5%/+3.1% in default mode (nothing in
   fast); MoE qin +1.0%/+0.4% in fast mode on .22.04 (ours measured
   -0.8/-0.9% on .22.03 — different release, both small, both recorded).
4. **12-23 07:28Z — THE SWEEP: release 2026.12.23.01, UD-IQ2_XXS, fast
   mode, single B50** (driver 26.44.40734.8): **`ARC_MOE_SEG=1` alone
   +4.2% at 4K / +6.4% at 16K; the three together (`+ ARC_HC_UPMIX=16
   ARC_MOE_WY=4`) +7.0% at 4K / +9.7% at 16K; generation unchanged (58.0-58.5
   both arms); same logits.** SEG's condition (rizagp, 07:40Z): every expert
   on the GPU + its 48-143 MiB only from free room, "so it never costs
   context." Still ~1,700-1,780 vs the 3,200 target — "the rest has to come
   from the kernels" (the per-kernel variant sweep rizagp is building;
   his profile analysis: moe_gateup/moe_down at 8% XMX peak, hc_upmix 7%,
   decode_w8 17% of the 4K prompt — those four are 57% of prompt time).
5. **12-23 07:40Z — rizagp: "this is the kind of result that moves a
   default."** The three are being run on his B580 (same GPU kind as B50);
   "where they hold with equal logits they become the B-series' defaults,
   with your B50 numbers and name in docs/before-after.md." He asked for the
   one missing row: default mode + the three together.
6. **12-23 13:04Z — that row arrived: release 2026.12.23.02, default mode,
   the three together**: 4K +2.9% (828/824/813 → 847/853/843/839), 16K none
   (honestly flagged: "another job was using the disk, and the runs moved by
   more than the difference" — retracted as unjudgeable, B580 is the better
   judge); gen 47.6-47.9 unchanged; logits bit-for-bit identical. "So the B50
   agrees at 4K, with less to win than in fast mode."

**Other upstream threads (checked this run):** #253 — still silent since our
7924049177 (12-21 19:33Z); it stands. llama.cpp #34941 — silent since our
12-18 post-fix pass report (arthw's 12-17 "try latest master" ask was
answered: passes on B50 too); the ball is upstream's. #34322/#34671 —
informational only (merged upstream b13492+), no action.

## (b) Perf / verdict ledger (deltas since the 2026-12-22 brief)

- **No new internal measurements** — the ledger is unchanged by construction
  (no lanes ran). Carry-forward of record: engine anchor (llama.cpp shipping
  build, stamped) med pp512 1065.64 / tg128 47.37 (release-stamp.txt = the
  release identifier of record; old anchor 741.44/45.16 = historical lineage);
  T2 CLOSED (PERSISTS/not-adopted, #126 flag stays); XUNPACK closed
  net-negative at every NT; .22.03 opt-ins NEUTRAL on B50 (our 12-run battery).
- **Serving path (unchanged)**: inferzero .04 FAST mode on :8080 --ctx 262144
  — 106K cold 656.0 t/s / 155K cold 614.5 (graceful) / 36K 732.7 / gen@106K
  37.05; the user-chosen ctx-256K trade stands; prefix reuse remains the
  dominant production TTFT lever (cached 94-97K → 11.0s TTFT vs 125-155s
  cold).
- **NEW external data points (theirs, not ours — cross-reference only)**:
  the .23.01/.02 three-knob sweep (+7.0%/+9.7% fast-mode prompt at 4K/16K,
  +2.9% default 4K, gen neutral, same logits) and the default-mode XMX
  attention-absent finding (explains most of the fast-vs-default prompt gap
  at the source level). Neither touches our stamped numbers; both inform the
  §d.3 serving-upgrade candidate.
- **Host**: 275G free / 43% (vs 278G at yesterday's stamp — ~3G of serving
  log/session-cache churn; no action). Load 0.12, RAM 12G available, serving
  pid 206306 up ~36h.

## (c) Plain-English status

Nothing happened in the project itself overnight — and that's the correct
state: the kernel road is closed, v0.1.0 shipped, serving runs your chosen
256K trade point, and every remaining lever is a user decision. What DID
happen is that the upstream inferzero thread about your exact card became the
most active it's been: another B50 owner (catduckgnaf, running Fedora on a
Xeon box with the card in a container) has been independently testing the
same model and mode you run, and the vendor (rizagp) responded to his sweeps
by shipping two new releases yesterday-today. The headline: three new
settings — a segmented MoE path plus two small kernel tweaks — measured
together give +7% faster 4K prompts and +10% faster 16K prompts on a B50 in
fast mode, with identical outputs and no generation change, and rizagp says
that's "the kind of result that moves a default" — he's verifying on his B580
and they may become the factory defaults for the whole B-series. He also
settled the long-running question of the 3,200 tok/s target: it was scaled
from a bigger card, and the number that actually gets checked is exactly
your configuration (UD-IQ2_XXS, experts resident, fast mode) — where the
community tester measures ~1,700-1,780 today, with the vendor's own profile
pointing at which kernels hold the rest (the hc_* prompt kernels at 7-8% of
peak). Two side findings worth knowing: their logs independently confirmed
our fast-mode advantage at the source level (default mode's int8 KV cache
can't build the XMX prompt-attention kernel on B50 at all — that fallback is
most of the fast-vs-precise gap we measured at +78.8%), and their default-
mode row for the new trio came back +2.9% at 4K only, honestly retracted at
16K because disk noise swamped the difference. Net for you: your serving is
two-to-three releases behind, the new knobs are measured-good on your card
class, and the natural next experiment is a serving-upgrade A/B — which
waits on your word (and ideally on rizagp's B580 verdict, so we test the
defaults rather than chase them). Your drafted reply to the vendor's .22.03
test request is still unposted and still worth posting; the thread has moved
on around it, which is context, not a reason to skip (§d.1).

## (d) Recommendations awaiting ratification (answer in terse codes)

1. **#124 reply sign-off**: post docs/INFERZERO-124-MOE-OPTINS-DRAFT.md
   verbatim (the .22.03 qin/swq/QSA_SLM NEUTRAL battery, 12 quiet-window
   runs, UD-IQ2_XXS single-card). **FRESHNESS CAVEAT (new since yesterday)**:
   the thread moved on — catduckgnaf independently answered parts of the same
   ask on 4×B50/Q4_K_M (12-22 01:57Z) and the discussion is now on .23.x +
   the three new knobs. Our draft remains the ONLY UD-IQ2_XXS single-card
   .22.03 data set (the surface rizagp now uses), and the ask was never
   formally closed — posting is still informative, optionally with a one-line
   acknowledgment that the thread has moved (would require re-sign-off of the
   amended text). **RECOMMEND: post as drafted** (the verbatim-extraction
   posting mechanics stay intact; staleness is mild — the data answers the
   question asked).
2. **Anchor re-decision ratification**: adopt the Gate-C re-anchor (pp512
   1065.64 / tg128 47.37) as the anchor of record, retiring 741.44/45.16 to
   historical status. Effectively EXECUTED already via #127 (release notes +
   OPERATOR §4.1 cite the stamped anchor; old anchor kept as lineage).
   **RECOMMEND: ratify** (formality; keeps the decision log clean).
3. **Serving-path follow-ups** (user-steered; none armed): (a) S2 alternative
   `--chunk 8192` (+23.7% cold prefill, gen -9% guard fail); (b) S2b
   `--chunk 4096` middle cell; (c) deeper gen A/B; (d) serving-depth MTP A/B
   (the only orthogonal tg lever left); **and NEW (e) serving-upgrade A/B —
   inferzero .23.02+ (or latest) ± the three knobs (`ARC_MOE_SEG=1
   ARC_HC_UPMIX=16 ARC_MOE_WY=4`) on our serving config (UD-IQ2_XXS, fast
   mode, ctx 262144)**. Rationale for (e): measured +7-10% prompt on B50 fast
   mode at 4K/16K; possible B-series defaults after rizagp's B580 verification
   (testing the defaults beats chasing them — a reason to WAIT a day or two,
   not to skip); our serving is .04. Caveats to record with (e): the knob
   gains were measured at 4K/16K on a 32K-class plan — behavior at our 262K
   plan size is unmeasured, and SEG's 48-143 MiB needs free VRAM (our GPU
   residency is 14.38 GiB at ctx 262144 — headroom must be verified before
   enabling); a .04→.23.02 release upgrade is its own A/B axis (the 01:5xZ
   entry recorded the same for .22.03); needs a quiet GPU window + your
   approval. **RECOMMEND: hold (e) until (i) you say the word and (ii)
   optionally rizagp's B580 outcome is known; (a)-(d) unchanged — none of
   them beat (e) for expected value right now.**
4. **Disk P2-P5**: parked (~105G more reclaimable). **RECOMMEND: leave
   parked** (275G free; hygiene, not urgency).
5. **BIOS PL1 15W persistence**: host has been up 2d16h since the 12-20
   reboot; bands remain excellent (serving steady, load 0.12). **RECOMMEND:
   no action** unless you want reboot-proof tuning.
6. **Quality axis** (per-tier PPL): still parked (8a). **RECOMMEND: stays
   parked** while serving is the focus.

## (e) Queue state — what waits on whom

- **IN FLIGHT**: nothing. Board at `c2e6cb3`: 0 open PRs / 0 worktrees / 0
  lanes / 0 children; cap 3 with **0 used**.
- **ROADMAP**: EMPTY — DO-NOT-DISPATCH without a user word (standing marker;
  roadmap of record docs/ROADMAP-20261216.md). No dispatch this run: correct
  under the marker + the delegate-from-cron-synchronous constraint.
- **Waits on user**: the §d items 1-6 (all with recommended defaults); the
  new (e) serving-upgrade candidate inside §d.3.
- **Waits on upstream**: #253 (our 7924049177 stands; silent since 12-21);
  llama.cpp #34941 (our 12-18 pass report is the last word; ball upstream);
  rizagp's B580 verification of the three knobs (informs §d.3(e) timing —
  worth checking before any upgrade lane dispatch).
- **Off-roadmap (measured closes, do NOT re-tread)**: carry the 12-22 list
  (single-stream op micro-opt, graphs, the 85 t/s chase, W4 beyond the
  frontier, MTP-on throughput, B=1 architectural rethink, persistent MoE op
  at B>1, F-EP2, T2-alone, the T2 STACK, XUNPACK, .22.03 MoE opt-ins pending
  the reply post, the 12-12 host-tuning era) **plus NEW cross-references
  (theirs, not lanes)**: catduckgnaf's attn_x SB!=1 default-mode finding
  (theirs to file — we run fast mode; no action), their hc_gemm_f32
  39%-at-8%-bandwidth profile (the vendor's per-kernel sweep owns it), their
  --grf tuned-WG-set result (default-mode-only +3.5%/+3.1%; we run fast
  mode where nothing won — noted, not actionable).
- **Sibling cross-reference**: code-chunker-protector lanes (sibling session;
  wave-13 phase-3 transcripts aged out of the monitor window 20:20Z —
  sibling-orchestrator-owned, DO-NOT-ADOPT); dockerd idle on 5.45.

## (f) Orchestration

- **Watchdog `e0d367e29d15`**: healthy — last run 05:38 PST ok, dispatch on
  time, next 06:08 PST; the 12-21 14:05 PST repetition-loop failure self-
  healed (no reconfigure/pause). Action log current through its 20:20 PST
  12-22 tick (idle-clean; its DO-NOT-REPROCESS markers stand; this brief run
  appends its own entry last-at-EOF per the bidirectional-coordination rule,
  with the newline-prefix guard + header-count verification).
- **THE BRIEF-CHAIN**: 20261223 fired ON SCHEDULE (this run). The **20261224
  successor** is created this run with the verified recipe (ISO schedule +
  --repeat 1 + --deliver origin) and GATE-VERIFIED: the three-field check
  (deliver=origin + non-null origin block + failure_deliver null/absent —
  the proven template is the 43543fb89678/c1a49de6c91c record shape) AND the
  formal cron/scheduler_preflight.py::_preflight_check_delivery under
  hermes-agent/venv/bin/python3.11 — result recorded in the action log. The
  create-time fabrication trap (20261218/19 failure mode) is checked, not
  assumed; the chain is covered through 20261224. Historical note: the
  18/19 records retain last_status=blocked_config from the delivery-field
  incidents; both briefs exist on record and the 20-22 chain fired clean.
- **Public mirror**: scripts/censor_public.sh re-runs after this brief's
  master push (the new public tip is reported in the delivery message).
  NEVER push master to github; only the regenerated `public` branch. Tag
  v0.1.0 stays GITEA-ONLY.
- **Heartbeat**: off (user directive — completion-message-driven). The cron
  watchdog is the session-death backstop.
- **Parent session**: local-14167c89 was the last interactive actor (disk-lane
  verification 03:28Z 12-22, then the 13:58Z brief run). No session-death
  event observed; this brief run is a routine checkpoint, not a takeover.
- **Host state** (read-only probe 13:51Z this run; no measurement lane live,
  no GPU workloads): serving UP + healthy — /health ok, n_ctx 262144, model
  UD-IQ2_XXS part-1, **pid 206306 unchanged** (up since the 12-22 01:47Z
  #124-window restart; argv confirms `--ctx 262144 --think-budget 8192
  --session-cache-gb 8 --no-webui` on :8080, engine .04 fc1d1a84 from
  ~/inferzero-xunpack-20261221/); load 0.12/0.10/0.09, RAM 12G available,
  disk 275G free / 43% (205G used — ~3G serving-log/session-cache churn since
  yesterday's stamp; no action). No lane processes (bracket-checked). Benign
  residue (recorded 02:05Z 12-22): the blocked-wrapper chain from the
  moe-window restart — harmless, optional explicit-PID cleanup, parent-owned.
  BIOS PL1/powercap not guest-verifiable.
- **hermes-instance repo (~/.hermes)**: not committed this run (working tree
  holds cron runtime churn only) — deferred to the next session-boundary
  actor to avoid racing the scheduler's jobs.json writes.

## (g) Plain-English bottom line

Quiet board day: nothing landed, nothing stalled, nothing queued — the
project sits released (v0.1.0), serving (your 256K trade point), and
measured. The action is upstream: a community B50 tester and the vendor just
validated three new settings that make B50 prompts 7-10% faster in fast mode
with identical outputs, and the vendor says they may become B-series
defaults — which turns "upgrade the serving engine" into a real, measured
candidate for your card (§d.3e, waits on your word + ideally the vendor's
B580 confirmation). Your drafted reply to the vendor's earlier test request
is still worth posting (§d.1, with a freshness caveat). Answer in terse codes
(e.g. "1 post 2 ratify 3 hold 4-6 defer").

---
Brief generated by the 05:50 PST one-shot (`43543fb89678`, execution
`bdce7faebfe84f179964dc48ca1b7db2`) ON SCHEDULE. Board state at write time
is the source of truth; the PLAN.md decision log carries the authoritative
decision record (tail = the 01:5xZ #124-battery entry, last-at-EOF — no
entries since yesterday). The 20261224 successor is created + verified this
run (see (f)).