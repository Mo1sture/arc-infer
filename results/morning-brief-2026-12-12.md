# arc-infer MORNING BRIEF — 2026-12-12 (05:50 PST / 13:50Z)

> Living snapshot of the autonomous run. **This brief is a reporting checkpoint,
> NOT an exit** — pipeline continuation stays with the parent session + the
> change-gated watchdog. Board at write time: master `8935534`, **0 open PRs**,
> **0 lanes in flight**, queue **EMPTY**, host idle + genuinely quiet
> (sha256-1GB probe 5.384 s, load 0.08, 62 G free).

## 0. Headline

**The W4 extension lane landed and merged overnight: the sparse-FA batch win
GROWS with context.** Verdict-grade, zero-config shipping state:

| context (np2) | aggregate throughput gain | verdict |
|---|---|---|
| 32k | **+11.63%** | VERDICT-GRADE-POSITIVE (reproduces #82's +13.44% band) |
| 64k | **+34.84%** | VERDICT-GRADE-POSITIVE |
| 96k | **+53.88%** | VERDICT-GRADE-POSITIVE — **the largest measured win in the project's history** |

It ships **zero-config** because the user ratified the W4 master-enable flip
(`GGML_SYCL_SPARSE_FA` default OFF→ON, PR #90) the same morning. The frontier is
now measured (not extrapolated): the engine can serve 2 parallel streams at 64k
or 96k, 4 at 32k, and a single stream at 140k — and the 16 GB boundary is a hard
wall (2×140k does not fit). **The queue is now EMPTY**; the board is idle and
awaits the next steering decision (options 2–5 below).

## (a) Decisions recorded since the 2026-12-12 phase boundary (04:2xZ)

The boundary master was `4292d43` (PR #89 W4-ADOPT-VERIFIED merged). Two
decision-log entries landed after it (PLAN.md lines 1780 + 1806, last-at-EOF):

1. **2026-12-12 07:5xZ — POST-BOUNDARY STEERING (user, clarify form):**
   - **Next phase = OPTION 1** — the W4 EXTENSION lane (64k–140k batch +
     np8+/higher-concurrency stacking). Milestone options 2–5 not selected this
     turn (they remain open — see §d).
   - **W4 MASTER-ENABLE RATIFIED YES** — flip `GGML_SYCL_SPARSE_FA` to
     default-on (zero-config). This resolves the residual opt-in dependency
     surfaced at #84 and **supersedes #84's "serving sets the master" scope**:
     zero-config is now the shipping default.
2. **2026-12-12 10:3xZ — W4 EXTENSION lane LANDED** (frontier mapped +
   verdict-grade A/B). PR #91 opened by the child, then **parent-verified and
   merged** at 10:23:32Z (merge commit `8935534` = current master =
   origin/master, fetch-verified). The watchdog independently spot-checked via a
   DIFFERENT route (own csv-module re-derivation from the committed
   `cell_index.csv`) — all 5 cells matched digit-exact, no double-processing.

### #90 — the master-enable flip (merged `e9362af`)
- 2-line delta in `ggml/src/ggml-sycl/ggml-sycl.cpp` (:163 static-init + :502
  env-fallback). Complete eligibility-gate chain traced pre-landing: **master =
  FIRING gate** (`sparse_fa_enabled()`), **T-knob = VARIANT selector** (default
  ON since #84), DEBUG = diagnostic-only log guard; full knob census = 4 knobs,
  **no third default-off gate**.
- Zero-config behavior verification: **Z1 FIRES** (master+T unset → fa_total=300,
  ns2=150 = the #89-A1 value) / **Z2 explicit-off SILENT** (fa_total=0) /
  Z1==Z2 tokens_sha match (on-vs-off consistency). Probes QUIET 5.27–6.06.
  Gates ALL PASS. Record: `results/sparse-fa-w4-master-flip/`.
- This flip adds **no new rate claims** — it is configuration-scope adoption
  (zero-config reachability) + mechanism proof. The speed numbers remain #82's
  and #91's verdict-grade measurements.

## (b) Perf / verdict ledger — post-boundary additions

### W4-ext campaign (`results/sparse-fa-w4-ext/`)
Window-quality stamps: **QUIET acquisition 08:36:56Z; ALL rate arms QUIET
5.26–5.71 s; control anchor 44.72 (inside the #79 quiet band 44.02–44.97);
sibling=no/no every arm; drift 0.11–0.41%; zero violators, zero re-runs;
tokens_sha identity in every cell** (e1fa852d239a86bf = #82 continuity).

| cell | geometry | off→on (agg t/s) | drift | delta | verdict |
|---|---|---|---|---|---|
| C_cont | 32k×2 | 19.62→21.91 | 0.11% | **+11.63%** | VERDICT-GRADE-POSITIVE (PIT-CHECK reproduces #82 C3 +13.44% band; sha 4/4 continuity) |
| C_ext1 | 64k×2 | 15.37→20.72 | 0.27% | **+34.84%** | VERDICT-GRADE-POSITIVE (census FIRED ns2=150/300) |
| C_int | 96k×2 | 13.20→20.31 | 0.41% | **+53.88%** | VERDICT-GRADE-POSITIVE (counter-hypothesis did NOT cancel the win) |
| C_stack4 | 8k×4 | 35.96→35.90 | 0.29% | −0.17% | VERDICT-GRADE-NEUTRAL (gather-tax crossover; FIRES) |
| C_stack8 | 8k×8 | 35.63→35.90 | 0.29% | +0.76% | NEUTRAL + **FIRES-AT-NS8 resolved** (short-census INERT was a slot-trickle artifact; long census logs 430 full 8-stream steps) |

- **Frontier (measured, not extrapolated):** servable total-KV budget
  **> 196,608 and ≤ 262,144 tokens**. Servable: 32k×2, 32k×4, 64k×2, 96k×2,
  140k×1, 8k×8, 8k×4. **Honest closes:** 140k×2 (the mission's headline batch
  cell — the device cannot hold two 140k caches on 16 GB; 140k remains
  single-stream-servable), np4+ at 64k+, all np8 at grid ctx, all np16.
- **Product statements (same-window, np2):** 64k-ON (20.718) > 32k-OFF (19.624)
  by +5.6%; 96k-ON (20.309) > 32k-OFF by +3.5% — with W4 ON, serving 64k/96k
  delivers MORE aggregate throughput than serving 32k without it. Context-scaling
  penalty cut ~3.9× by W4 (OFF 32k→96k = −32.7%; ON = −8.4%).
- **Capacity finding:** np8 **plateaus** np4 (−0.9% same-window) — the +8.6%
  batch-capacity finding (single→4 streams) **stops at 4**.
- **Exit anchor: UNCHANGED** (~45 t/s single-stream). W4 is orthogonal — it
  extends a batch component; single-stream is untouched (W1 closed that class:
  decode is not KV-bound single-stream).

### Cumulative verdict-grade ledger (context, pre-boundary, all merged)
- Composite all-on **+8.7%** (BELOW-50 band); F-EP2 **~NEUTRAL CLOSED**;
  quality-axis **CLOSED-STRUCTURAL @ 80.12%** (Δ' +12.55%, coverage refuted as
  limiter); W4 adopted @32k **+13.44/+18.75%** → now **extended +11.63/+34.84/
  +53.88** at 32k/64k/96k np2 (zero-config). MTP-off = throughput-serving
  product answer. Graph-capture REFUTED (KEEP-OFF).

## (c) Lanes

- **In flight: NONE.** 0 live children (cap 3). Last child transcript 10:22Z =
  the w4-ext lane completing. No host GPU/build jobs running.
- **Landed post-boundary (both merged, window-quality stamped above):**
  - **#90** master-flip — mechanism/verification lane, probes QUIET 5.27–6.06.
  - **#91** w4-ext — verdict-grade campaign, QUIET 5.26–5.71 all arms, zero
    violators, independently re-verified twice (parent + watchdog, different
    routes).

## (d) Recommendations awaiting user ratification / steering

**The queue is EMPTY. Per the recorded discipline, no lane dispatches without a
user/parent steering decision.** Nothing is auto-fired. Open items:

- **Option 2 — host-side tuning** (the user's KVM-host lever: governor / clock /
  quota / core-pin). The *demonstrated* lever on the dispatch-bound regime (the
  2026-12-11 01:3xZ restructure lifted quiet arms above the old machine-best) and
  it would **stabilize the oscillating measurement windows**. User-side action on
  the KVM host — no dispatch lane needed.
- **Option 3 — quality-axis extra tiers + per-tier PPL** (unblocked by #86):
  optional product-selection data. CPU-saturating lane.
- **Option 4 — discovery / vetting:** fill the 50 UNMEASURED role classes with
  optime rows (the method that found the 1319× bf16-GEMV dispatch-gap class;
  upstream llama.cpp#34322 filed, awaiting). Low-contention knowledge-gap lane.
- **Option 5 — architectural:** the ~124 t/s roofline class needs dispatch
  elimination; graph capture measured neutral here, so a persistent-kernel /
  batch-first redesign = a **NEW project shape** — only worth it if the product
  target ever moves above ~45 t/s single-stream. A scope decision, not a lane.
- **Housekeeping (propose-only, never assumed):** ~50 historical remote branches
  (`docs/*`, `results/*`, `feature/*`, …) + matching local branches from
  pre-discipline merges — all merged, **none stranded** (no local-only WIP).
  Cleanup needs user OK.

Posture for the user (non-binding): with option 1 landed and the board idle, the
lowest-friction next steps are **option 2** (your own host lever, zero dispatch)
and/or **option 4** (a discovery lane that fills the knowledge-gap list with
minimal contention). Options 3/5 are product/scope choices. The standing
recommendation is to let you steer before any dispatch — the watchdog and parent
both hold DO-NOT-REDISPATCH markers until then.

## (e) Queue / board / orchestration state

- **Gitea:** 0 open PRs; master `8935534` = origin/master (fetch-verified). #90
  + #91 merged today. Default branch master.
- **Worktrees:** master only (no lane worktrees); `git status` clean.
- **Delegation:** 0 live children; last transcript 10:22Z (w4-ext, complete).
- **Host gpu-host** (read-only probe 13:51Z): **idle** — load
  0.08/0.11/0.09, ZERO lane procs (bracketed ps), xe bound (count 1), renderD128
  + card1 present, no wedge, 62 G free / 88% used. **A genuine quiet window is
  available right now** (probe 5.384 s, well under the 6.2 s bar).
- **Watchdog:** re-armed during the steering turn; ticks recorded 10:3xZ + 11:0xZ
  (PASSIVE spot-checks only). Change-gated — silent on an idle board (expected).
  The cronjob tool is not available from this cron session to list jobs, so this
  trusts the action-log record: `~/.hermes/scripts/arc-infer-watchdog-actionlog.md`
  (current through the 11:0xZ tick).
- **Heartbeat sleeper:** NOT armed (user directive: completion-message-driven).
  With the queue empty there is nothing to heartbeat — the watchdog covers
  session death.
- **Morning-brief one-shot** `611bee146b23` fired 13:50Z = this job.

## Provenance

Brief written 2026-12-12 ~13:5xZ by the scheduled morning-brief cron job
(reporting checkpoint; direct master commit allowed for this artifact). Sources:
`docs/PLAN.md` decision log (entries at lines 1690–1832),
`results/sparse-fa-w4-ext/README.md`, `results/sparse-fa-w4-master-flip/README.md`,
`git log 4292d43..8935534`, Gitea API (0 open PRs), the watchdog action log, and
a read-only host probe. No lanes dispatched, no PRs merged, no host writes from
this job.
