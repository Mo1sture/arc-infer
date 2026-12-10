# campaign-allover — ALL-ON composite verdict-grade campaign: RECORD

> **Plain-English summary (the user reads this in the morning).** This campaign
> answers the Phase 2 exit-anchor question: *where does the engine ACTUALLY
> stand vs the stock pinned baseline with every landed lever ON in one build?*
> Protocol of record: `PROTOCOL.md` (merged, PR #58, dry-run-validated). Two
> runs are recorded here:
>
> - **run-20261210T071434Z** — executed inside the user-created quiet window
>   (neighbor VM paused for the night, opened ~06:55Z). ALL 14 arms completed
>   rc=0, the stock anchor PASSED (40.72 t/s ≥ 34.9), but TWO sha256 probe
>   flickers during the serving leg (6.21 s and 6.13 s vs the 6.2 s quiet
>   ceiling) classified the campaign window **MARGINAL** — so the parser, per
>   the quiet-only rule, stamped every leg **DEFERRED** (rc=2). The data is
>   complete and internally consistent (drift ≤ 4.5%, all separation
>   diagnostics clean) but is **report-only, not verdict-grade** — a flickered
>   window gets reported as such, not hidden, and never degraded-stamped.
> - **run-20261210T073357Z** — the protocol-sanctioned re-gate (fresh `OUT=`,
>   PROTOCOL §7 Phase 4: "re-gate in the next window"), launched ~10 min after
>   run-1 finished while live probes still read QUIET (5.38–5.84 s). Status
>   recorded below when it completes.
>
> **The measured picture from run-1 (report-only until a quiet-window run
> grades):** the all-on composite decode rate is **44.40 t/s mean vs 40.37 t/s
> stock (+10.0%)**, and the SAME-BINARY zero-confound lever split attributes
> essentially ALL of it to the two runtime knobs (**legA3 +9.4%**: router-fused
> + TOP_K_MASK), with the tree-delta + F-EP1 bracket **legA2 +0.6% (flat)**.
> Serving legs re-ask the MTP questions on the composite build: **legB1
> −5.4%** (MTP_DV fusion prize NEGATIVE here, vs the +4.1% prior on the
> item-3-era build) and **legB2 −12.7%** (MTP-on vs no-MTP, vs the −4.4%
> prior) — the MTP value question reads MORE negative on the all-on build.
> tok/J: bench arms 1.77–2.20 (all-on E1 2.09–2.20 vs stock 1.77–2.03);
> serving arms 1.48–1.83. **Decision band (transcribed from verdict.json,
> the parser reports — the USER decides):** `all_on_mean_tg128 = 44.4` → the
> **< 50 band** ("further kernel work needed; record + defer") per PROTOCOL
> §6 — IF this were verdict-grade. It is not (MARGINAL window): the stamped
> verdict is **DEFERRED**, and the re-gate run determines whether a
> verdict-grade number exists for this window.

---

## 1. What ran (PROTOCOL §7 execution record)

| phase | what | result |
|---|---|---|
| Phase 0 preflight | engine tree (4 lever-commit ancestors 848682f12/1ca329986/324f4e7c2/3f185857e on feature/kernel-sparsefa @ 848682f12), stockpin 0570c9701 + finished build, engine build currency (binaries 04:30Z > newest source 04:28Z), model sha256 `514843cfeff9b3d6` ✓, knob strings in BUILD TREE (top-k-mask ×13 in build.make; GGML_SYCL_TOP_K_MASK / GGML_SYCL_MTP_DV / GGML_ROUTER_FUSED all found), energy rails readable, **CMakeCache GGML-option diff EMPTY (identical build configs — confound #2 resolved)** | PASS (manual, per §7 steps 1–7; step 8 census SKIPPED — window was already open, census is diagnostic-never-a-gate and the box had no slack) |
| Phase 1 gate dry-run | real launcher gate loop vs committed fake probe logs: quiet sequence → `OPEN rc=0` (6.8 s MARGINAL first probe correctly resets the streak); degraded sequence → `DEFERRED rc=2` | PASS — reproduces `dryrun/GATE_DRYRUN_LAUNCHER.txt` |
| Phase 2 launch | detached (`setsid nohup`, setvars sourced in the launching shell — the launcher relies on the caller's oneAPI environment for `sycl-ls` + `LD_LIBRARY_PATH`, the run_baseline.sh convention), `OUT=~/arc-infer-allover/run-<ts>`, `WINDOW_BUDGET=180 @ 60 s` (≈3 h generous budget per the overnight-window context), `REPS=3` | launched 07:15:38Z |
| Phase 3 window | gate opened 07:17:58Z after 2 consecutive QUIET probes (5.81, 5.40 s); anchor S-1 tg128 **40.72 ≥ 34.9 → ANCHOR-OK**; all 8 bench arms rc=0 (probes 5.32–5.80 s); serving legs rc=0 for all 6 arms | window QUIET for the bench leg; two serving-leg probe flickers (see §3) |
| Phase 4 outcome | `rc=2` — parser: `verdict=DEFERRED, reason="no leg reached verdict-grade-in-quiet (window class MARGINAL)"` | honest stamped record |

Operator note (recorded, not a package edit): `campaign_allover_launch.sh`
does not source oneAPI setvars itself — its preflight calls `sycl-ls` and the
bench arms inherit `LD_LIBRARY_PATH` from the calling shell. The GATE_DRYRUN
path exits before preflight, so the dry-run could not catch this; the
operator-side fix (source setvars wrapped `set +u/-u` in the launching shell,
exactly as the task context and every prior campaign script do) is what was
done here. Noted for the parent; no merged-package file was modified.

## 2. Arm results — run-20261210T071434Z (all rc=0; window class MARGINAL → legs DEFERRED)

Bench arm convention: `-ngl 99 -fa 1 -p 512 -n 128 -r 3` (fa_on/W0-control);
decision metric **tg128**, pp512 secondary (expected-NEUTRAL prefill diagnostic).

| arm | side | env | tg128 | pp512 | probes pre/post | tok/J (pkg) |
|---|---|---|---|---|---|---|
| S-1 (anchor) | S stock | — | **40.72** | 700.25 | 5.75/5.43 | 2.028 |
| E1-1 | E1 all-on | ROUTER_FUSED=1 TOP_K_MASK=1 | **44.48** | 717.26 | 5.38/5.32 | 2.195 |
| S-2 | S stock | — | **41.11** | 726.45 | 5.56/5.32 | 1.948 |
| E0-1 | E0 knobs-off | ROUTER_FUSED=0 TOP_K_MASK=0 | **40.73** | 716.50 | 5.46/5.37 | 1.886 |
| E1-2 | E1 all-on | (as E1-1) | **44.09** | 743.74 | 5.59/5.45 | 2.093 |
| E0-2 | E0 knobs-off | (as E0-1) | **40.47** | 726.62 | 5.55/5.64 | 1.899 |
| S-3 | S stock | — | **39.29** | 730.30 | 5.58/5.55 | 1.770 |
| E1-3 | E1 all-on | (as E1-1) | **44.62** | 738.67 | 5.80/5.32 | 2.113 |

Serving arms (all-on build, bounded-gen protocol, request body stamped:
fixed 33-word prompt, n_predict=256, temp=0, seed=1234, cache_prompt=false;
REPS=3):

| arm | MTP_DV | t/s | acceptance (A/G) | probes pre/post | tok/J (pkg) |
|---|---|---|---|---|---|
| mtpdv1-1 | 1 | 37.484 | 0.58298 (137/235) | 5.55/5.36 | 1.538 |
| mtpdv0-1 | 0 | 39.096 | 0.56485 (135/239) | 5.60/5.48 | 1.570 |
| nomtp-1  | (inert) | 42.522 | — | 5.56/5.80 | 1.697 |
| mtpdv0-2 | 0 | 39.361 | 0.56485 (135/239) | **6.21**/5.37 | 1.504 |
| mtpdv1-2 | 1 | 36.704 | 0.58298 (137/235) | 5.44/**6.13** | 1.476 |
| nomtp-2  | (inert) | 42.410 | — | 5.96/5.38 | 1.825 |

Legs (parser-computed; window MARGINAL → all DEFERRED; numbers report-only):

| leg | ctrl mean | treat mean | ratio | drift | separation diagnostics |
|---|---|---|---|---|---|
| **legA1 S-vs-E1 (COMPOSITE HEADLINE)** | 40.37 | 44.40 | **+10.0%** | 4.5% | treat outside ctrl bracket [39.29, 41.11] ✓, both passes agree (+9.2/+7.2), spread 2.0 pp |
| legA2 S-vs-E0 (tree-delta + F-EP1, two-build) | 40.37 | 40.60 | **+0.6%** | 4.5% | treat INSIDE ctrl bracket, direction split — FLAT |
| legA3 E0-vs-E1 (same binary, zero confound) | 40.60 | 44.40 | **+9.4%** | 0.6% | treat outside ctrl bracket [40.47, 40.73] ✓, both passes agree (+9.2/+8.9), spread 0.3 pp |
| legB1 mtpdv0-vs-mtpdv1 (fusion prize) | 39.23 | 37.09 | **−5.4%** | 0.7% | treat outside bracket ✓, both passes agree (−4.1/−6.8) |
| legB2 nomtp-vs-mtpdv1 (MTP value; prior −4.4%) | 42.47 | 37.09 | **−12.7%** | 0.3% | treat outside bracket ✓, both passes agree (−11.8/−13.5) |

Additivity check (PROTOCOL §3.1): legA1 (+10.0%) ≈ legA2 (+0.6%) + legA3
(+9.4%) composition — NO tree-delta confound blow-up; the composite is
explained by the runtime-knob split plus a flat tree-delta bracket.
V-D output preservation (mtpdv1 vs nomtp content): DIFFER both passes
(first divergence char 143) — hypothesis check recorded either way, not a gate.
Acceptance identical across passes per arm (0.58298 / 0.56485) — the
bounded-gen protocol is deterministic at temp=0/seed=1234 as designed.

## 3. The window flicker (what exactly happened — reported, not hidden)

Probe timeline (probes.csv, full file committed): gate probes 5.81/5.40 →
WINDOW OPEN 07:17:58Z. Bench leg: ALL 18 probes 5.32–5.80 s (QUIET). Serving
leg: `mtpdv0-2-pre = 6.21 s` and `mtpdv1-2-post = 6.13 s` — the 6.21 exceeds
the 6.2 s QUIET_HI ceiling by 0.01 s → parser worst-class-wins classifies the
campaign window **MARGINAL** (6.2–8.0 band) → every leg's `window_quiet` gate
= false → DEFERRED (never a degraded stamp; PROTOCOL §4/§5). The 6.13 reading
is inside the quiet band but corroborates a transient host blip in that
~90-second stretch (07:29–07:31Z) — plausibly the live chunker workstream's
CPU activity on the shared box (the task context warned builds can re-degrade
the window at any moment; the gates absorbed it exactly as designed).
Immediately after the campaign, three live probes read 5.84/5.75/5.38 s —
QUIET again. This is the flicker-vs-window-close discrimination the
re-gate exists for.

## 4. run-20261210T073357Z — the re-gate (status recorded when complete)

Launched 07:33:57Z per PROTOCOL §7 Phase 4 with a fresh `OUT=` (the
fresh-run guard protects run-1's evidence), same env (WINDOW_BUDGET=180 @
60 s, REPS=3), setvars sourced in the launching shell. Outcome + verdict
transcription to be appended here from `run-20261210T073357Z/verdict.json`
when the run finishes (COMPLETE → decision band transcribed per §6; rc=2 →
this record stands as DEFERRED with both runs' evidence committed).

## 5. Evidence index (run-20261210T071434Z/)

- `verdict.json` / `verdict.txt` — parser output (the stamped verdict; bands,
  gates, per-arm data, legs, tok/J, V-D, acceptance)
- `stack.txt` — tree pins (engine 848682f12 = b12992-10-g848682f12; stock
  0570c9701 = b12992-1-g0570c9701), model sha, kernel/CR versions, gate config,
  arm envs, serving request body
- `bin_sha256.txt` — both sides' llama-bench/llama-server/libggml-sycl shas
- `cmake_diff.txt` — EMPTY = identical GGML/CMAKE_BUILD_TYPE options (confound #2)
- `arm_index.csv` — 14 arms: label/side/rc/ts/probes/wall/env
- `probes.csv` — full probe timeline (gate/campaign/arm/serving labels)
- `bench-{S,E0,E1}-{1,2,3}.log` — raw llama-bench logs (8 arms)
- `server-{mtpdv0,mtpdv1,nomtp}-{1,2}.log` + `gen-*-*.json` — serving arms
  (6 arms × 3 bounded generations, request-body protocol stamped in the logs)
- `*.energy.csv` — 1 Hz energy1(card)/energy2(pkg) samplers (14 arms → tok/J)
- `campaign.log`, `launch-driver.log` — driver timeline
- `done`, `rc` (=2), `done-served`, `served.rc` — terminal markers
- `mtpdv*.pid`, `nomtp*.pid` — explicit-PID server stops (shared-box rule)

Prior-citation anchors (read-only records): results/kernel-mtpdv-impl/
(leg1 +4.1% / leg2 −4.4% priors), results/2026-12-08-quiet-window-baseline/
(stock-pin 34.87–36.98 band + the ≥34.9 anchor floor), results/kernel-fep1/
(+1.8%), results/kernel-sparsefa-impl/ + amendment (W2 +4.66% quiet
verdict-grade after the degraded-window re-stamp).
