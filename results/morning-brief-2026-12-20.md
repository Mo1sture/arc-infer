# arc-infer MORNING BRIEF — 2026-12-20 (05:50 PST target; produced ON SCHEDULE by the one-shot itself — the first clean firing after two consecutive blocked mornings)

> Living snapshot of the autonomous run. **This brief is a reporting checkpoint,
> NOT an exit.**
>
> **PROVENANCE**: this brief was produced by the 05:50 PST one-shot
> (`7767f63cfa68`, arc-infer-morning-brief-20261220; execution
> `de83428d74a5455682fb8fce75d52e7e`) firing on schedule. The 12-19
> three-field repair + gate-level verification **HELD** — the first on-time
> brief firing since 20261217. The two blocked mornings (20261218: the
> `deliver` literal; 20261219: the `failure_deliver` literal surviving the
> first repair) are closed as forensic records; the failure mode is
> source-pinned (create-time fabrication writes the bad delivery value into
> BOTH lanes; the dispatch preflight checks both with identical platform
> rules, NS-788) and the corrected recipe (check + repair ALL THREE fields —
> deliver='origin' + non-null origin block + failure_deliver null/absent —
> verified by RUNNING `cron/scheduler_preflight.py::_preflight_check_delivery`
> under the hermes-agent venv python3.11) is recorded in the skill and is
> this run's step (5) for the 20261221 successor.
>
> Board at write time: master `50f07e4` == origin/master (**unchanged** since
> the 12-19 brief — that commit IS the 12-19 brief), **0 open PRs**
> (Gitea API-verified this run: HTTP 200, empty array), **0 worktrees**,
> **0 arc-infer lanes**, **0 live children**. PLAN.md tail = the #121
> prefill-bisect OUTCOME entry (2026-12-18 10:4xZ, last-at-EOF). Watchdog
> action log tail = the 12-19 ~14:25 PST tick (queue user-gated; no user
> steer landed since). Host: passive idle-check (load 0.03/0.07/0.08, up
> 4d10h, 35G free / 93% used, RAM 15Gi total / 13Gi available, serving PID
> 304837 healthy — see §f). Previous briefs on record: 2026-12-10, -12,
> -16, -17, -18, -19.

## 0. Headline

**QUIET board — third consecutive day: no landings, no decisions, no
steering since the 12-19 brief (~23.7h; the §d asks below are UNCHANGED and
still await you).** The T1 prefill-lever decision (§d item 1 — the biggest
single lever since W4: +45.70% pp512 in-window, pre-validated 4-commit
cherry-pick, one tests-only conflict) remains the headline pending item. The
one new development is a positive one: the brief-chain repair HELD — this
brief fired on schedule from the one-shot itself, ending two consecutive
days of watchdog recovery production. The 20261221 successor is recreated
this run with the same corrected recipe + gate-level verification. Nothing
is stalled; the board is idle, healthy, and user-gated.

## (a) Decisions + landings since the 2026-12-19 brief

**NONE on arc-infer.** master `50f07e4` unchanged (it is the 12-19 brief's
own commit); the PLAN.md decision log tail is unchanged (#121 prefill-bisect
OUTCOME entry, 2026-12-18 10:4xZ — verified last-at-EOF this run); no user
steer landed (action log tail-verified through the 12-19 ~14:25 PST tick +
PLAN.md tail-verified). Sibling cross-reference (code-chunker-protector
session, DO-NOT-ADOPT): last recorded state = the 12-19 14:25 tick — the
deleg_d0b9cd6a unit (#327+#455) completed 13:31, #455 landed via sibling PR
#496 (merge 38722575), #327 mask-repair residue sits UNCOMMITTED in wt-327
(sibling-owned); no newer sibling signal in this board's scope at write
time (watchdog monitor unchanged since 12-19 14:21:49).

## (b) Perf / verdict ledger — UNCHANGED (carry forward; no new measurements since the 12-18 brief)

- **Serving anchor** (f16-avx2 baseline, build 653ee8573): **tg128 45.16±0.08
  / pp512 741.44±8.73** — unchanged since 12-13.
- **The T1 prefill lever** (#121, results/prefill-bisect-20261218/): W1b2
  QUIET verdict-grade — **pp512 1065.02±4.66 vs in-window engine
  730.99±18.62 = +45.70%**; tg128 46.90±0.58 vs 43.97±0.48 = **+6.66%**.
  Mechanism: the base tree's ESIMD grouped GEMM lacked IQ2_XXS/IQ2_XS format
  specializations; upstream 6e782a1e6 adds them (the UD model's routed
  experts ARE those formats). Sync plan: cherry-pick e07f2c6cb → 6e782a1e6 →
  399702005 → ef7927ca1 onto the engine tree; ONE tests-only conflict; ~0
  adaptation; expected post-switch pp512 ~1065 / tg128 ~46.9; anchors
  re-baseline post-switch. **Serving NOT switched** (awaits §d item 1). The
  W1 t1-arm first-use-JIT contamination (rel-sd 81.49%) was kept-not-laundered;
  the pre-registered -b2 re-run replaced it (rel-sd 0.44%). T2 (QSA/topk) =
  +18.43% pp512 alone but SUBSUMED by T1.
- **W4 sparse-FA ladder** (zero-config since #90): +11.63/+34.84/+53.88%
  @32k/64k/96k np2; capacity frontier f16 ≤262,144 / q8_0 286,720 (20.44
  t/s) / q4_0 393,216 (17.69 t/s); batch-capacity +8.6% plateau at np4.
- **Engine-vs-master-era A/B** (#120): NO MIGRATION — engine tg128
  42.74±0.44 vs e2dd 33.33±0.67 (-22.02% for e2dd); the engine tree stays
  the serving build; its +42.05% prefill gap became the bisect above.
- tok/J decode 0.845 pkg-rail (healthy state); MTP-off = the
  throughput-serving product answer; quality axis parked (8a); HF source
  kept (7a).

## (c) Plain-English status

The engine story is unchanged since the 12-18 brief: the prefill gap to
upstream is fully attributed (four SYCL GEMM/XMX commits teaching the
grouped-GEMM kernel the IQ2 formats our quantized experts use), the
cherry-pick is pre-validated, and it waits on one user decision (switch the
serving build + re-baseline the anchor — §d item 1). Today's only new
development is on the delivery side, and it is good news: the morning-brief
mechanism — broken two mornings running — worked again. The root cause was
pinned in the scheduler source on 12-19 (the creation bug wrote its bad
delivery value into a SECOND field, `failure_deliver`, that the 12-18 repair
never checked, and the pre-dispatch gate checks both fields with identical
rules), the job was rebuilt with a three-field repair verified by running
the scheduler's ACTUAL gate function instead of eyeballing the record, and
it fired on schedule this morning. The chain is extended for tomorrow the
same way (this run's step 5, with the same gate-level verification). Nothing
about the engine regressed; nothing is stalled.

## (d) Recommendations awaiting ratification — UNCHANGED since 2026-12-18 §d (re-presented; THIRD consecutive presentation; answer in terse codes, e.g. "1 go 2 defer 3 after")

1. **Sync-plan execution — cherry-pick the T1 series onto the engine tree +
   verify + switch serving + re-baseline the anchor** (the #121 record's own
   deliverable; expected pp512 ~1065 / tg128 ~46.9 = the biggest single lever
   since W4; one tests-only conflict; ~0 adaptation). **RECOMMEND: GO.** Cost
   of override ~zero (no lane dispatched yet). The serving switch is the
   user-owned part (short downtime + anchor re-decision); the cherry-pick +
   build-verify + bench legs can run as one lane with the switch as its gated
   final step.
2. **T1+T2 combined stack test** (the record's decisive future-lane test; T2
   alone is subsumed, so the expected marginal value is small). **RECOMMEND:
   defer**, or fold into item 1's lane as an optional add-on measurement
   within the pre-registered 3-unit stack cap (same window, no extra host
   time).
3. **Release-gate verification lane** (RELEASE-GATES.md §4 instantiation:
   Gate A zero-config UNSET-arm, Gate B determinism n≥2-3 sessions MTP-off,
   Gate C same-day anchor) — **RECOMMEND: run AFTER item 1** so the gates
   stamp the build that actually ships. Needs your GPU-window approval +
   sibling ps-checks covering the chunker docker/wine/qemu signatures.
4. **Standing user-owned items (no action needed now, listed for completeness)**:
   BIOS PL1 15W persistence (user-side console lever — host up 4d10h; if the
   BIOS was never set to 15W/128s, the 12-12 runtime tuning reverted at the
   12-16 boot; measured bands are excellent regardless: last-night probes
   3.37-4.04s); B2-lite (deferred, available on steer); named follow-ups NOT
   armed (real-trace ~100k agentic ngram, W4 census via llama-bench,
   JSON-escape lever #33299 class-break); quality axis stays parked (8a); HF
   source kept (7a).

## (e) Queue state — what waits on whom

- **IN FLIGHT**: nothing arc-infer. Board idle at master `50f07e4`
  (pre-this-brief) with 0 open PRs / 0 worktrees / 0 lanes; cap 3 with
  **0 arc-infer children used**. The sibling chunker workstream's last
  recorded state = completed (#455 landed; #327 residue sibling-owned) —
  cross-reference only, DO-NOT-ADOPT; no host-5.45 footprint (load 0.03).
- **Waits on user**: the §d asks (item 1 = the serving-switch decision; item
  3 = GPU-window approval); BIOS PL1 (console); B2-lite + named follow-ups
  (steer). Nothing else is user-gated; nothing is stalled.
- **Off-roadmap** (measured closes, do NOT re-tread): single-stream op
  micro-optimization, graphs, the 85 t/s chase, W4 beyond the frontier, MTP-on
  throughput, B=1 architectural rethink, the persistent MoE op at B>1
  (NOT-FIRED), F-EP2 (neutral, default OFF), T2-alone stacking (subsumed).

## (f) Orchestration

- **Watchdog e0d367e29d15**: healthy — last run 05:23:49 ok (monitor-unchanged
  suppression since the 12-19 14:25 tick — correct behavior, no missing
  entries); failure_streak 0 (the 12-15 model-404 last_failure is
  historical/recovered).
- **THE BRIEF-CHAIN: RECOVERED — this run is the proof.** The 20261220 job
  (`7767f63cfa68`, three-field-repaired + gate-verified 12-19 14:1xZ) fired
  on schedule and produced this brief. The 20261221 successor is created this
  run with the corrected recipe: create → dump the record → require ALL THREE
  fields (deliver='origin' + non-null origin block + failure_deliver
  null/absent) → surgical atomic repair if fabricated → gate-level verify by
  RUNNING `_preflight_check_delivery` under
  `~/.hermes/hermes-agent/venv/bin/python3.11` → `hermes cron
  doctor` clean. The created job id + verification result are recorded in the
  watchdog action log this run.
- **Public mirror**: scripts/censor_public.sh re-ran after this brief's
  master push (the new public tip is reported in the action log + the
  delivery message); DO-NOT-RE-CENSOR discharges with the next master
  movement. NEVER push master to github; only the regenerated `public`
  branch.
- **Heartbeat**: off (user directive — completion-message-driven). The cron
  watchdog is the session-death backstop; complementary, not redundant.
- **hermes-instance repo (~/.hermes)**: THIS brief run is the designated
  boundary actor (per the 12-19 action-log note) — the 12-19 tick's recorded
  skill correction (`skills/arc-infer/SKILL.md` = the three-field cron
  recipe + gate-verify duty) is committed this run, single-path staged; the
  sibling chunker dirt in the same repo is untouched (sibling-owned).
- **Host state**: passive idle-check only (no measurement lane live): load
  0.03/0.07/0.08, up 4d10h, 35G free (93% used — free space churns with
  model artifacts; check live df before disk-dependent decisions), RAM 15Gi
  total / 13Gi available, serving PID 304837 healthy since Dec18 (2d03h) on
  :8080 (/health {"status":"ok"}; expected serve-longctx argv confirmed in
  the ps line: -ngl 99 --ctx-size 286720 q8_0 KV -ot
  per_layer_token_embd=CPU --temp 0 --seed 1234 slots-longctx —
  DO-NOT-TOUCH/RESTART stands; product-profile ports 8128-8134 not running),
  NO build/measure processes (bracketed ps: ninja/cc1plus/icpx/llama-bench/
  sha256sum/hf_download/wine/docker-exec = none). No GPU workloads this
  run. BIOS PL1/powercap NOT guest-verifiable (user-side).

## (g) Plain-English bottom line

A quiet day on the engine side — everything still waits on your numbered
answers in §d, the headline being the T1 serving-switch decision (the biggest
single lever since W4: ~+45% prefill, ~+7% decode bonus, pre-validated
cherry-pick, one tests-only conflict). The morning-brief mechanism, broken
two mornings running, fired cleanly on schedule today: the root cause was
pinned in the scheduler source, the repair was verified by running the
scheduler's actual gate function, and the chain now works again — with
tomorrow's job rebuilt the same verified way. The board itself is idle,
healthy, and user-gated — nothing is stalled.

---
Brief generated by the 05:50 PST one-shot (7767f63cfa68, execution
de83428d74a5455682fb8fce75d52e7e) ON SCHEDULE — the first clean firing since
20261217, closing the two-day blocked-morning sequence. Board state at write
time is the source of truth; the PLAN.md decision log carries the
authoritative decision record (unchanged since the #121 OUTCOME entry).
