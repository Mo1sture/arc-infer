# campaign-allover — ALL-ON composite verdict-grade campaign: RECORD

> **Plain-English summary (the user reads this in the morning).** This campaign
> answered the Phase 2 exit-anchor question: *where does the engine ACTUALLY
> stand vs the stock pinned baseline with every landed lever ON in one build?*
> **The answer, verdict-grade in a fully quiet window (run-20261210T075500Z,
> 07:55–08:11Z Dec 10, all 30 window probes 5.29–5.70 s):**
>
> - **The composite headline (legA1, stock → all-on): 40.89 → 44.43 t/s =
>   +8.7% VERDICT-GRADE.** Every landed lever on, one build, one quiet window,
>   3+3 mirrored arms, drift 3.0%, treat arms entirely outside the control
>   bracket, both passes agreeing.
> - **The same-binary zero-confound split (legA3): +11.3%** — the two runtime
>   knobs (router-fused + TOP_K_MASK) carry the ENTIRE composite. The
>   tree-delta + F-EP1 bracket (legA2) reads **−2.3% = flat/noise**, and the
>   additivity check is EXACT: (1−0.023)×(1+0.113) = +8.7% = legA1. No
>   tree-delta confound blow-up.
> - **The serving legs say MTP is a NET NEGATIVE on the composite build:**
>   legB1 MTP_DV fusion prize **−4.7%** (vs the +4.1% prior on the item-3-era
>   build) and legB2 MTP-on vs no-MTP **−11.5%** (vs the −4.4% prior) — the
>   value question reads MORE negative on all-on, verdict-grade, drift ≤1.8%.
> - **tok/J:** all-on bench arms 2.01–2.09 tok/J vs stock 1.89–1.92 (+~8%,
>   proportional to the t/s gain at similar pkg W); serving arms 1.48–1.85.
> - **DECISION BAND (transcribed from verdict.json — the parser reports, the
>   USER decides):** `all_on_mean_tg128 = 44.43` → parser class
>   **`BELOW-50-60-CLASS (further kernel work needed)`** — i.e. the <50 band
>   of PROTOCOL §6 ("below class → further kernel work needed; record +
>   defer"). The all-on build stands at ~44.4 t/s: below the 50–60 band, far
>   below the ~85 (2× incumbent) exit-anchor class. The engine did NOT reach
>   the exit anchor with the landed levers; the composite is a real, measured
>   +8.7%, but the bar needs different-arithmetic work (F-EP2-class) and/or
>   the batch-serving regime — the user's call per §6.
>
> **How the night went (three runs, all honest):** the user-created quiet
> window (neighbor VM paused ~06:55Z) was real but INTERMITTENT against the
> live chunker workstream's host activity. Run-1 executed the full 14-arm
> matrix with the anchor passing (40.72) but two serving-leg probe flickers
> (6.21/6.13 s vs the 6.2 s ceiling) → window MARGINAL → parser DEFERRED.
> Run-2 (re-gate) hit a transient degradation mid-run (6.95 s + 9.59 s
> probes) + control drift 10.7–15.9% over the 10% gate → DEFERRED. Run-3
> (re-gate, after live probes re-read 5.26–5.37 s) ran fully quiet →
> **COMPLETE, all five legs VERDICT-GRADE**. No degraded data was ever
> stamped as a verdict; the two DEFERRED runs are committed as valid records
> with their report-only numbers, and all three runs tell ONE consistent
> story (§5).

---

## 1. Execution record (PROTOCOL §7)

| phase | what | result |
|---|---|---|
| Phase 0 preflight | engine tree (4 lever-commit ancestors 848682f12/1ca329986/324f4e7c2/3f185857e on feature/kernel-sparsefa @ 848682f12), stockpin 0570c9701 + finished build, engine build currency (binaries 04:30Z > newest source 04:28Z), model sha256 `514843cfeff9b3d6` ✓, knob strings in BUILD TREE (top-k-mask ×13 in build.make; GGML_SYCL_TOP_K_MASK / GGML_SYCL_MTP_DV / GGML_ROUTER_FUSED all found), energy rails readable, **CMakeCache GGML-option diff EMPTY in all 3 runs (identical build configs — confound #2 resolved)** | PASS (manual per §7 steps 1–7; step 8 census SKIPPED — window already open at launch time, census is diagnostic-never-a-gate) |
| Phase 1 gate dry-run | real launcher gate loop vs committed fake probe logs: quiet → `OPEN rc=0` (6.8 s MARGINAL first probe correctly resets the streak); degraded → `DEFERRED rc=2` | PASS — reproduces `dryrun/GATE_DRYRUN_LAUNCHER.txt`; parser `--selftest` 4/4 PASS re-run same session |
| Phase 2 launch ×3 | detached (`setsid nohup`), oneAPI setvars sourced in the launching shell (see §7 operator note), fresh `OUT=` per run, `REPS=3`, budgets 180/180/90 probes @ 60 s | run-1 07:15:38Z, run-2 07:33:57Z, run-3 07:55:00Z |
| Phase 3 outcomes | run-1 `rc=2` (MARGINAL flicker) · run-2 `rc=2` (transient DEGRADED + drift-gate fail) · run-3 **`rc=0` COMPLETE** (QUIET, 5/5 legs VERDICT-GRADE) | the decision number exists: run-3 |

Window timeline (all three runs, from the committed probes.csv files):
user-created quiet window opened ~06:55Z (parent probe 5.63 s; W2-amendment
campaign ran 06:56–07:00Z inside it). Run-1 gate opened 07:17:58Z (probes
5.81/5.40); bench leg fully quiet (5.32–5.80); serving-leg flickers 6.21/6.13
at 07:29–07:31Z → MARGINAL. Between runs: live probes 5.84/5.75/5.38 (07:33Z)
then 5.29–5.37 ×5 (07:54Z). Run-2 ran 07:35–07:51 with a transient blip
(E0-1-post 6.95 @ 07:39; nomtp-2-pre 9.59 @ 07:51 — the shared-box chunker
workstream's host activity, exactly the risk the task context flagged; the
gates absorbed it). Run-3 ran 07:55–08:11 fully quiet (30/30 probes
5.29–5.70 s) → the verdict-grade record.

## 2. VERDICT-GRADE record: run-20261210T075500Z (the decision numbers)

Stack stamp (stack.txt): engine `848682f12` = b12992-10-g848682f12 (branch
feature/kernel-sparsefa; contains W2/W3/item-3/F-EP1), stock `0570c9701` =
b12992-1-g0570c9701, model sha `514843cfeff9b3d6`, kernel 7.0.0-48-generic,
compute-runtime 1.34.0-1~26.04~ppa1, both sides' binary+lib shas in
bin_sha256.txt. Bench convention `-ngl 99 -fa 1 -p 512 -n 128 -r 3` (fa_on/
W0-control); decision metric tg128, pp512 secondary. Window class QUIET
(gate ceiling 6.2 s; anchor floor 34.9 t/s; abort floor 15; drift max 10%).

### 2.1 Bench arms (all rc=0; window class per arm = QUIET — every probe 5.29–5.70 s)

| arm | side | env | tg128 | pp512 | probes pre/post | tok/J (pkg) |
|---|---|---|---|---|---|---|
| S-1 (anchor ≥34.9 ✓) | S stock | — | **40.19** | 703.44 | 5.32/5.38 | 1.893 |
| E1-1 | E1 all-on | ROUTER_FUSED=1 TOP_K_MASK=1 | **44.31** | 720.72 | 5.38/5.30 | 2.013 |
| S-2 | S stock | — | **41.42** | 721.29 | 5.44/5.32 | 1.902 |
| E0-1 | E0 knobs-off | ROUTER_FUSED=0 TOP_K_MASK=0 | **40.58** | 726.99 | 5.48/5.48 | 1.873 |
| E1-2 | E1 all-on | (as E1-1) | **44.41** | 751.02 | 5.54/5.55 | 2.089 |
| E0-2 | E0 knobs-off | (as E0-1) | **39.28** | 724.90 | 5.57/5.51 | 1.775 |
| S-3 | S stock | — | **41.06** | 676.99 | 5.62/5.42 | 1.915 |
| E1-3 | E1 all-on | (as E1-1) | **44.58** | 725.02 | 5.48/5.29 | 2.065 |

### 2.2 Serving arms (all-on build; bounded-gen protocol; request body stamped
on every arm: fixed 33-word prompt, n_predict=256, temp=0, seed=1234,
cache_prompt=false; REPS=3; window class per arm = QUIET)

| arm | MTP_DV | t/s | acceptance (A/G) | probes pre/post | tok/J (pkg) |
|---|---|---|---|---|---|
| mtpdv1-1 | 1 | 37.534 | 0.58298 (137/235) | 5.70/5.40 | 1.485 |
| mtpdv0-1 | 0 | 39.223 | 0.56485 (135/239) | 5.43/5.41 | 1.585 |
| nomtp-1  | (inert) | 42.648 | — | 5.43/5.34 | 1.846 |
| mtpdv0-2 | 0 | 39.276 | 0.56485 (135/239) | 5.44/5.32 | 1.529 |
| mtpdv1-2 | 1 | 37.295 | 0.58298 (137/235) | 5.35/5.33 | 1.481 |
| nomtp-2  | (inert) | 41.907 | — | 5.55/5.41 | 1.665 |

Acceptance identical across passes per arm (0.58298 / 0.56485) — the
temp=0/seed=1234 bounded-gen protocol is deterministic as designed. V-D
output preservation (mtpdv1 vs nomtp content): DIFFER both passes (first
divergence char 143) — hypothesis check recorded either way, not a gate
(same result as run-1; consistent).

### 2.3 Legs — ALL FIVE VERDICT-GRADE (window QUIET; gates: floor ✓ drift ✓
window ✓ anchor ✓; parent-side re-verification: every ratio below recomputes
exactly from the committed arm values)

| leg | ctrl mean | treat mean | ratio | drift | separation diagnostics |
|---|---|---|---|---|---|
| **legA1 S-vs-E1 (COMPOSITE HEADLINE)** | 40.89 | 44.43 | **+8.7%** | 3.0% | treat outside ctrl bracket ✓; direction agree ✓; spread 3.0 pp |
| legA2 S-vs-E0 (tree-delta + F-EP1, two-build) | 40.89 | 39.93 | **−2.3%** | 3.0% | direction split (pass ratios straddle zero), spread 6.1 pp — FLAT/noise |
| legA3 E0-vs-E1 (SAME BINARY, zero confound) | 39.93 | 44.43 | **+11.3%** | 3.3% | treat outside ctrl bracket ✓; direction agree ✓; spread 3.9 pp |
| legB1 mtpdv0-vs-mtpdv1 (fusion prize) | 39.25 | 37.41 | **−4.7%** | 0.1% | treat outside bracket ✓; direction agree ✓; spread 0.7 pp |
| legB2 nomtp-vs-mtpdv1 (MTP value; prior −4.4%) | 42.28 | 37.41 | **−11.5%** | 1.8% | treat outside bracket ✓; direction agree ✓; spread 1.0 pp |

**Additivity check (PROTOCOL §3.1): EXACT.** legA1 (+8.7%) =
(1 + legA2 −0.023) × (1 + legA3 +0.113) composition — the composite is fully
explained by the same-binary runtime-knob split plus a flat tree-delta
bracket. No tree-delta confound (confound #1 bounded as designed); F-EP1's
own prior (+1.8%, its era/build) is not contradicted — legA2's −2.3% is
within arm-to-arm noise (direction split across passes) and the bracket's
job is to BOUND, which it did.

pp512 secondary (expected-NEUTRAL prefill diagnostic): S 676.99–721.29, E0
724.90–726.99, E1 720.72–751.02 — no large systematic move (all four levers
are decode-path; S-3's 676.99 is the low outlier within stock's own spread)
→ no confound flagged.

### 2.4 Decision-band transcription (PROTOCOL §6 — the parser reports, the USER decides)

From `verdict.json`: `verdict=COMPLETE`, `campaign_window=QUIET`,
`all_on_mean_tg128=44.43`, `decision_class="BELOW-50-60-CLASS (further kernel
work needed)"`, `graded_legs=[all 5]`.

- 44.43 t/s → the **< 50 band**: "below class → further kernel work needed;
  record + defer." NOT the ≥85 exit-anchor class (composite did not 2× the
  incumbent), NOT the 50–60 band either (that band's decision material —
  F-EP2-class different-arithmetic work + batch-serving sparse FA — remains
  the forward path per §6; the single-stream sparse-FA envelope is measured
  NEUTRAL, results/kernel-sparsefa-impl/ §3.4).
- Serving-posture reading (leg B): with legB1 −4.7% AND legB2 −11.5%
  verdict-grade on the composite build, **MTP is a net negative in this
  protocol on all-on** — the fusion no longer pays for itself once
  router-fused + TOP_K_MASK are on (the +4.1% fusion prior was measured
  WITHOUT those levers), and the MTP-vs-no-MTP gap widened from the −4.4%
  prior to −11.5%. The open product question now has a measured answer
  pointing at MTP-OFF for the composite serving posture (consistent with the
  determinism product-answer: MTP-off is also the only stable-determinism
  cell, SERVING.md §6.1). USER DECISION per §6 — recorded, not decided here.
- Era note: tonight's stock-arm absolutes (40.19–41.42) sit ABOVE the 12-08
  quiet-band (34.87–36.98) — the neighbor-VM-paused window is quieter than
  that era. Absolutes are era-dependent; the verdict-grade quantities are the
  same-window A/B ratios (+8.7% etc.), which is what §6's bands read.

## 3. What the numbers mean vs the levers' priors (cross-check, PROTOCOL §1)

| lever | prior (own record) | this campaign's reading |
|---|---|---|
| router-fused + TOP_K_MASK (runtime knobs) | +7.4% / +4.66% (W2 quiet re-stamp) individually | **legA3 +11.3% combined, same-binary, verdict-grade** — coherent with the two priors composing (~+12.4% multiplicative), slightly under |
| F-EP1 (compile-time) | +1.8% verdict-grade | legA2 bracket −2.3% = flat (bounded, not isolated — no knob) |
| tree-delta beyond levers | confound #1 | bracketed flat; additivity EXACT → no blow-up |
| MTP_DV fusion (serving) | +4.1% (item-3-era build) | **−4.7% on all-on build** — the fusion prize does not survive the other levers |
| MTP vs no-MTP (serving) | −4.4% (item-3-era) | **−11.5% on all-on build** — widened |

## 4. DEFERRED records (valid stamped outcomes — never degraded-stamped)

### run-20261210T071434Z (rc=2; window MARGINAL from two probe flickers)
All 14 arms rc=0, anchor PASSED (S-1 tg128=40.72 ≥ 34.9), bench leg fully
quiet (18/18 probes 5.32–5.80 s). Serving-leg flickers `mtpdv0-2-pre=6.21 s`
(0.01 over the ceiling) and `mtpdv1-2-post=6.13 s` at 07:29–07:31Z → parser
worst-class-wins → campaign window MARGINAL → all legs DEFERRED. Report-only
numbers (consistent with run-3's story): legA1 +10.0% (drift 4.5), legA2
+0.6%, legA3 +9.4%, legB1 −5.4%, legB2 −12.7%; tok/J bench 1.77–2.20,
serving 1.48–1.83; V-D DIFFER both passes; acceptance identical to run-3
(0.58298/0.56485 — cross-window determinism corroboration). Full evidence +
arm table in the run dir + its commit message.

### run-20261210T073357Z (rc=2; window DEGRADED — transient host load mid-run)
All 14 arms rc=0, anchor PASSED (S-1 39.40), but `E0-1-post=6.95 s` (MARGINAL)
and `nomtp-2-pre=9.59 s` (DEGRADED band >8.0) at 07:39/07:51Z + control drift
10.7–15.9% over the 10% gate (the degradation swung the S controls: 39.40/
36.30/…) → all legs DEFERRED. Report-only: legA1 +12.6%, legB1 −4.4%, legB2
−8.2% (degraded windows amplify — the S2-lesson direction; kept as evidence
of exactly why quiet-only gates exist). This run is the flicker-vs-closure
discrimination data: the blip was TRANSIENT (07:54Z live probes re-read
5.26–5.37 s → run-3 launched and landed the verdict-grade window).

## 5. Cross-run consistency (the honesty check)

| leg | run-1 (MARGINAL, report-only) | run-2 (DEGRADED, report-only) | **run-3 (QUIET, VERDICT-GRADE)** |
|---|---|---|---|
| legA1 composite | +10.0% | +12.6% | **+8.7%** |
| legA3 runtime knobs | +9.4% | (drift-gated) | **+11.3%** |
| legB1 MTP_DV | −5.4% | −4.4% | **−4.7%** |
| legB2 MTP value | −12.7% | −8.2% | **−11.5%** |

The three runs agree on the story within band: composite ≈ +9–12% (the
verdict-grade +8.7% is the number of record), runtime knobs carry it, MTP
negative on serving. The degraded run-2's inflated legA1 (+12.6%) is the
contention-amplification signature the quiet-only rule exists to exclude —
visible here, exactly as the W2-amendment lesson predicted.

## 6. Evidence index (per run dir: run-20261210T071434Z/, run-20261210T073357Z/, run-20261210T075500Z/)

- `verdict.json` / `verdict.txt` — parser output (stamped verdict; bands,
  gates, per-arm data incl. energy samples, legs, tok/J, V-D, acceptance)
- `stack.txt` — tree pins, model sha, kernel/CR versions, gate config, arm
  envs, serving request body + server config (run-3's carries both stamps)
- `bin_sha256.txt` — both sides' llama-bench/llama-server/libggml-sycl shas
- `cmake_diff.txt` — EMPTY = identical GGML/CMAKE_BUILD_TYPE options (confound #2)
- `arm_index.csv` — 14 arms: label/side/rc/ts/probes/wall/env
- `probes.csv` — full probe timeline (gate/campaign/arm/serving labels)
- `bench-{S,E0,E1}-{1,2,3}.log` — raw llama-bench logs (8 arms)
- `server-{mtpdv0,mtpdv1,nomtp}-{1,2}.log` + `gen-*-*.json` — serving arms
  (6 arms × 3 bounded generations)
- `*.energy.csv` — 1 Hz energy1(card)/energy2(pkg) samplers (14 arms → tok/J)
- `campaign.log`, `launch-driver.log` — driver timelines
- `done`, `rc`, `done-served`, `served.rc` — terminal markers (rc: 2/2/0)
- `mtpdv*.pid`, `nomtp*.pid` — explicit-PID server stops (shared-box rule)

Prior-citation anchors (read-only records): results/kernel-mtpdv-impl/
(leg1 +4.1% / leg2 −4.4% priors), results/2026-12-08-quiet-window-baseline/
(stock-pin 34.87–36.98 band + ≥34.9 anchor floor), results/kernel-fep1/
(+1.8%), results/kernel-sparsefa-impl/ + amendment PR #59 (W2 +4.66% quiet
verdict-grade), results/2026-12-09-engine-op/ + quiet-campaign §4
(router-fused +7.4%).

## 7. Operator notes + package observations (recorded, no merged-file edits)

1. **setvars is caller-side for the launcher**: `campaign_allover_launch.sh`
   does not source oneAPI setvars itself — its preflight calls `sycl-ls` and
   the bench arms inherit `LD_LIBRARY_PATH` from the calling shell (the
   run_baseline.sh / fep1_perf_ab.sh convention; the serving-legs script
   sources setvars internally, so only the launcher + preflight depend on the
   caller). The GATE_DRYRUN path exits before preflight, so the dry-run could
   not catch this. Operator fix used for all 3 runs: source setvars wrapped
   `set +u/-u` in the launching ssh shell before `setsid nohup`. Recorded for
   the parent; a future minimal package fix would be a 3-line source at the
   top of the launcher (clearly-labeled commit per the ownership rules) —
   NOT applied here (cite-don't-rewrite; the operator-side path is proven).
2. **The quiet-only rule worked exactly as designed under a real flicker**:
   two runs absorbed transient host blips (the live chunker workstream on the
   shared box) as DEFERRED instead of stamping inflated numbers, and the
   third run landed the verdict-grade window minutes after the blip passed.
   The 6.2 s ceiling caught a 6.21 s reading — the gate is tight, as
   pre-registered.
3. **Fresh-run guard + fresh OUT= per run** protected all three evidence
   trees (PROTOCOL §7 Phase 4 pattern proven in operation).
