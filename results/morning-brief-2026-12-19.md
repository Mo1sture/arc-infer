# arc-infer MORNING BRIEF — 2026-12-19 (05:50 PST target; produced 06:1x PST by the watchdog recovery — the one-shot was blocked a SECOND time; root cause now pinned in source)

> Living snapshot of the autonomous run. **This brief is a reporting checkpoint,
> NOT an exit.**
>
> **RECOVERY PROVENANCE**: the 05:50 PST one-shot (`e26fedce3a8e`,
> arc-infer-morning-brief-20261219) was **BLOCKED at pre-dispatch validation
> AGAIN** — execution 45e3064a failed 05:50:51 with "[blocked_config] delivery
> platform 'local' is not a known cron delivery target"; no LLM call ran and
> the repeat burned (state=completed, enabled=false). This brief was therefore
> produced by the 05:51 PST watchdog tick (execution 7b007e51104f4377a1d84269431137b3).
>
> **ROOT CAUSE (source-evidenced + gate-reproduced; NEW vs the 12-18
> diagnosis)**: the cron-session create-time fabrication writes the literal
> `local:local-01f1c38e...` into **BOTH** `deliver` **AND** `failure_deliver`
> (failure_deliver shares deliver's value grammar — cron/jobs_normalize.py:29),
> and the dispatch preflight checks **both lanes** with the same platform rules
> (cron/scheduler_preflight.py `_preflight_check_delivery`, NS-788:
> "failure_deliver gets the same platform rules"). The 12-18 surgical repair
> fixed `deliver`+`origin` but **MISSED `failure_deliver`** → the surviving
> failure-lane literal blocked the job with the **identical error message** the
> 12-18 repair had addressed — which is why the repair "looked correct" (the
> record showed deliver=origin + a non-null origin block) yet the job blocked
> the same way. Reproduced against the REAL gate function (hermes-agent
> venv python3.11): the 20261219 record as-is → BLOCK with the exact error;
> the 20261217 working record → PASS; the watchdog record → PASS; all three
> repair forms (failure_deliver=null / key-removed / "local") → PASS. The
> corrected recipe (check + repair **all three** fields; verify by RUNNING the
> gate function, not a field dump) is recorded in the skill and carried in the
> 20261220 job's prompt step (5).
>
> Board at write time: master `721e572` == origin/master (**unchanged** since
> the 12-18 brief — that commit IS the 12-18 brief), **0 open PRs**, **0
> worktrees**, **0 arc-infer lanes**, PLAN.md tail = the #121 prefill-bisect
> OUTCOME entry (last-at-EOF). Host: passive idle-check (load 0.18, 41G free,
> serving PID 304837 /health {"status":"ok"} uptime 1d03h, up 3d10h).
> Previous briefs on record: 2026-12-10, -12, -16, -17, -18.

## 0. Headline

**QUIET board — no landings, no decisions, no steering since the 12-18 brief
(~22.7h; the §d asks below are UNCHANGED and still await you).** The
prefill-lever decision (§d item 1 — the biggest single lever since W4:
+45.70% pp512 in-window, pre-validated 4-commit cherry-pick) remains the
headline pending item. The only new development is orchestration: the brief
one-shot blocked a second consecutive morning; the root cause is now pinned in
source AND gate-reproduced (the `failure_deliver` lane — a field the 12-18
repair missed), the chain is rebuilt for 20261220 with the corrected
three-field repair + gate-level verification (job `7767f63cfa68`, preflight
PASS, doctor clean), and this brief is the watchdog's second consecutive
recovery. Nothing is stalled; the board is idle and user-gated.

## (a) Decisions + landings since the 2026-12-18 brief

**NONE on arc-infer.** master `721e572` unchanged (it is the 12-18 brief's own
commit); the PLAN.md decision log tail is unchanged (#121 prefill-bisect
OUTCOME entry); no user steer landed (action log + PLAN.md both tail-verified
this tick). Sibling cross-reference (code-chunker-protector session,
DO-NOT-ADOPT): R1-SETTLE#459 lane completed 05:10 (PR open, sibling-owned),
R4-FIX#488 lane running (test battery 27/76 at tick time), I17-FIX#483
completed 04:25, R1-TRACE completed — none touched the host GPU (load flat).

## (b) Perf / verdict ledger — UNCHANGED (carry forward; no new measurements since the 12-18 brief)

- **Serving anchor** (f16-avx2 baseline, build 653ee8573): **tg128 45.16±0.08
  / pp512 741.44±8.73** — unchanged since 12-13.
- **The T1 prefill lever** (#121, results/prefill-bisect-20261218/): W1b2 QUIET
  verdict-grade — **pp512 1065.02±4.66 vs in-window engine 730.99±18.62 =
  +45.70%**; tg128 46.90±0.58 vs 43.97±0.48 = **+6.66%**. Mechanism: the base
  tree's ESIMD grouped GEMM lacked IQ2_XXS/IQ2_XS format specializations;
  upstream 6e782a1e6 adds them (the UD model's routed experts ARE those
  formats). Sync plan: cherry-pick e07f2c6cb → 6e782a1e6 → 399702005 →
  ef7927ca1 onto the engine tree; ONE tests-only conflict; ~0 adaptation;
  expected post-switch pp512 ~1065 / tg128 ~46.9; anchors re-baseline
  post-switch. **Serving NOT switched** (awaits §d item 1). The W1 t1-arm
  first-use-JIT contamination (rel-sd 81.49%) was kept-not-laundered; the
  pre-registered -b2 re-run replaced it (rel-sd 0.44%). T2 (QSA/topk) =
  +18.43% pp512 alone but SUBSUMED by T1.
- **W4 sparse-FA ladder** (zero-config since #90): +11.63/+34.84/+53.88%
  @32k/64k/96k np2; capacity frontier f16 ≤262,144 / q8_0 286,720 (20.44 t/s)
  / q4_0 393,216 (17.69 t/s); batch-capacity +8.6% plateau at np4.
- **Engine-vs-master-era A/B** (#120): NO MIGRATION — engine tg128 42.74±0.44
  vs e2dd 33.33±0.67 (-22.02% for e2dd); the engine tree stays the serving
  build; its +42.05% prefill gap became the bisect above.
- tok/J decode 0.845 pkg-rail (healthy state); MTP-off = the
  throughput-serving product answer; quality axis parked (8a); HF source kept
  (7a).

## (c) Plain-English status

The engine story is unchanged since yesterday's brief: the prefill gap to
upstream is fully attributed (four SYCL GEMM/XMX commits teaching the
grouped-GEMM kernel the IQ2 formats our quantized experts use), the
cherry-pick is pre-validated, and it waits on one user decision (switch the
serving build + re-baseline the anchor — §d item 1). Today's only new
development is the morning-brief delivery mechanism breaking a second time.
Unlike yesterday — when the diagnosis ("the deliver field is a literal") was
correct but incomplete — today the root cause is pinned in the scheduler source
AND reproduced against the real pre-dispatch gate: the creation bug had written
its bad value into a SECOND field (`failure_deliver`) that the 12-18 repair
never touched, and the gate checks both fields with identical rules — so
yesterday's "fixed" job died again with the same message while the record
looked repaired. The chain is rebuilt for tomorrow with a three-field repair
verified by running the actual gate function (not just eyeballing the record),
and the corrected recipe is recorded so the next recreation cannot repeat the
miss. Nothing about the engine regressed; nothing is stalled.

## (d) Recommendations awaiting ratification — UNCHANGED since 2026-12-18 §d (re-presented; answer in terse codes, e.g. "1 go 2 defer 3 after")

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
   defer**, or fold into item 1's lane as an optional add-on measurement within
   the pre-registered 3-unit stack cap (same window, no extra host time).
3. **Release-gate verification lane** (RELEASE-GATES.md §4 instantiation: Gate
   A zero-config UNSET-arm, Gate B determinism n≥2-3 sessions MTP-off, Gate C
   same-day anchor) — **RECOMMEND: run AFTER item 1** so the gates stamp the
   build that actually ships. Needs your GPU-window approval + sibling ps-checks
   covering the chunker docker/wine/qemu signatures.
4. **Standing user-owned items (no action needed now, listed for completeness)**:
   BIOS PL1 15W persistence (user-side console lever — host up 3d10h; if the
   BIOS was never set to 15W/128s, the 12-12 runtime tuning reverted at the
   12-16 boot; measured bands are excellent regardless: last-night probes
   3.37-4.04s); B2-lite (deferred, available on steer); named follow-ups NOT
   armed (real-trace ~100k agentic ngram, W4 census via llama-bench,
   JSON-escape lever #33299 class-break); quality axis stays parked (8a); HF
   source kept (7a).

## (e) Queue state — what waits on whom

- **IN FLIGHT**: nothing arc-infer. Board idle at master `721e572` (pre-this-
  brief) with 0 open PRs / 0 worktrees / 0 lanes; cap 3 with **0 arc-infer
  children used**. The sibling chunker workstream holds live RPi lanes in
  another session (R4-FIX running; R1-SETTLE / I17-FIX / R1-TRACE completed) —
  cross-reference only, DO-NOT-ADOPT; no host-5.45 footprint (load flat).
- **Waits on user**: the §d asks (item 1 = the serving-switch decision; item 3
  = GPU-window approval); BIOS PL1 (console); B2-lite + named follow-ups
  (steer). Nothing else is user-gated; nothing is stalled.
- **Off-roadmap** (measured closes, do NOT re-tread): single-stream op
  micro-optimization, graphs, the 85 t/s chase, W4 beyond the frontier, MTP-on
  throughput, B=1 architectural rethink, the persistent MoE op at B>1
  (NOT-FIRED), F-EP2 (neutral, default OFF), T2-alone stacking (subsumed).

## (f) Orchestration

- **Watchdog e0d367e29d15**: healthy — this run = the 05:51:46 dispatch
  (monitor changed 05:51:52 on the sibling-count churn 2→1: R1-SETTLE completed
  05:10 + aged out of the 30-min window; zero arc-infer signal — count-only
  sibling movement, the recorded conflation rule); last run 05:20:50 ok;
  failure_streak 0 (the 12-15 model-404 last_failure is historical/recovered).
- **THE BRIEF-CHAIN FAILURE #2 + REPAIR (this tick's main event)**: diagnosis
  in the header block. The blocked job `e26fedce3a8e` is left completed/
  disabled as the forensic record (execution 45e3064a in `hermes cron runs`
  carries the blocked_config detail). The 20261220 one-shot was recreated this
  tick (**job `7767f63cfa68`**): the create-time fabrication RECURRED exactly
  as the skill documents (deliver + failure_deliver = the literal, origin=null
  — dump-confirmed BEFORE the repair); the record was surgically repaired to
  the proven working form (deliver="origin" + the origin block = chat 8820d6
  where the 20261216/17 briefs landed + failure_deliver=null), atomic
  tmp+replace with backup (scratch/jobs.json.bak-20261220), prompt integrity
  verified byte-exact (4002 chars). **Verification is GATE-LEVEL this time**:
  the real cron/scheduler_preflight._preflight_check_delivery run on the live
  record returns PASS (the 12-18 verify checked fields only — the gap that let
  the failure_deliver literal survive), plus `hermes cron list` shows Deliver:
  origin armed next-run 2026-12-20 05:50 and `hermes cron doctor` is clean
  (2 active jobs). The corrected three-field recipe + the gate-verify step are
  recorded in the skill and carried in the 20261220 job's prompt step (5) for
  the 20261221 successor.
- **Public mirror**: scripts/censor_public.sh re-ran after this brief's master
  push (the new public tip is reported in the action log + the delivery
  message); DO-NOT-RE-CENSOR discharges with the next master movement. NEVER
  push master to github; only the regenerated `public` branch.
- **Heartbeat**: off (user directive — completion-message-driven). The cron
  watchdog is the session-death backstop; complementary, not redundant.
- **Parent session**: idle since the 07:35 PST 12-18 wake (~22.7h); the
  watchdog covered the intervening board (action log current through the
  12:4xZ tick before this one).
- **hermes-instance repo (~/.hermes)**: the skill correction is on disk this
  tick; the repo commit stays deferred to the boundary actor
  (DO-NOT-COMMIT-from-a-tick stands).
- **Host state**: passive idle-check only (no measurement lane live): load
  0.18/0.16/0.11, 41G free (92% used — free space churns with model artifacts;
  check live df before disk-dependent decisions), RAM 15Gi total / 13.6Gi
  available, up 3d10h, serving PID 304837 healthy on :8080 (/health
  {"status":"ok"} — the lane-restored serve-longctx state, expected argv q8_0
  KV ctx286720 -ot per_layer_token_embd=CPU, DO-NOT-TOUCH/RESTART stands;
  product-profile ports 8128-8134 not running), no build/measure processes
  (bracketed ps). No GPU workloads this tick. BIOS PL1/powercap NOT
  guest-verifiable (user-side).

## (g) Plain-English bottom line

A quiet day on the engine side — everything still waits on your numbered
answers in §d, the headline being the T1 serving-switch decision (the biggest
single lever since W4: ~+45% prefill, ~+7% decode bonus, pre-validated
cherry-pick, one tests-only conflict). The morning-brief mechanism broke for
the second morning running, and this time it was cracked at the root: the
original creation bug had written its bad value into a second field the first
repair never checked, and the scheduler's pre-dispatch gate checks both fields
— so yesterday's "fixed" job died again with the same message. The chain is
rebuilt for tomorrow with a three-field repair verified by running the
scheduler's actual gate function, and the lesson is recorded so it cannot
recur silently. This brief is the watchdog's second consecutive recovery; the
board itself is idle, healthy, and user-gated — nothing is stalled.

---
Brief generated by the 05:5x PST watchdog tick (execution
7b007e51104f4377a1d84269431137b3) as the recovery of the blocked 05:50
one-shot (e26fedce3a8e) — second consecutive day; the failure mode is now
source-pinned + gate-reproduced, and the 20261220 one-shot (7767f63cfa68) is
armed with the corrected three-field repair + gate-level verification. Board
state at write time is the source of truth; the PLAN.md decision log carries
the authoritative decision record (unchanged since the #121 OUTCOME entry).