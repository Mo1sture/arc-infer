# results/prefill-bisect-20261218/ — upstream prefill-gain commit-bisect: the engine-ab follow-up lane

**Record**: quantifying the +42.05% upstream SYCL prefill gain measured by the
engine-ab lane (engine tree 727.10 +/- 22.40 vs master-era e2dd959de 1032.88
+/- 3.20, same QUIET window, UD serving model) down to specific upstream
commits, testing cherry-pickability onto the engine tree, and delivering the
upstream-sync lever report + plan the engine-ab record asked for ("a commit-
bisect lane over the SYCL prefill changes would quantify the lever and feed
the engine tree's upstream-sync plan"). MEASURE + RECOMMEND ONLY — the serving
build was NOT switched; the serving tree's binaries/build dir were NOT
modified (verified: bench sha256 0a58d1fe... unchanged across the lane).

STATUS: <FILLED AT LANE CLOSE — in-flight>

## 1. The range this lane bisects (base resolution)

- **B = `0570c970176489f4e89d9168822e1b0516a349d0`** — "docs : add kernel
  routing guidance to the Loom kernel style guide (#33569)" — the first
  NON-local commit in `git log gate-up-merge` AND the merge-base of
  gate-up-merge and e2dd959de (verified `git merge-base`).
  `git describe` = `b12992-1-g0570c9701` — RESOLVES the engine-ab record's
  "b12992-era" label (the engine tree's upstream-base build era).
- Target = `e2dd959dea2a65f86019e6e99ad0c593d58eded1` =
  `tags/b13258-151-ge2dd959de` ("sycl: bring scalar transpose to SYCL
  (#34236)") — resolves the "b13258-151" label.
- Range **B..e2dd959de = 416 commits**; **26 touch ggml/src/ggml-sycl/**
  (the bisect population; ranked lists in raw/investigation/:
  sycl_commits.txt, sycl_commits_numstat.txt, suspect_ranking.txt,
  sycl_topo_order.txt).

## 2. Method (per PRE-REGISTRATION.md, committed pre-data at e7f65a4)

- Suspect ranking inputs: message keywords, hot-path diff size within
  ggml-sycl, engine-local overlap (conflict surface), and FIRING analysis
  (does the path activate for Qwen4-35B-A3B-UD-IQ2_XXS at the anchor geometry,
  zero-config?).
- Dependency-closed stacks tested as units where `git merge-base --is-ancestor`
  shows the commits cannot be picked individually out of chain order (recorded
  deviation, pre-registered §3).
- Cherry-pick -x onto scratch worktrees of gate-up-merge (3fa2d131d), own
  build dirs, engine-flag replication (F16=ON verified per build — the
  silent-FP32 trap), llama-bench target only, nice -n 10 -j3 with the server
  UP; builds serialized against measurement windows (the sha256 probe is
  CPU-bound).
- Every window: engine baseline arm re-benched IN-WINDOW (same-window rule),
  trivial-kernel preflight, 2-consecutive-QUIET acquisition, 3-pre + 2-post
  probes per arm, sibling ps-stamps, honest class stamps.
- Verdict classes: LEVER (pp512 >= +10% vs in-window engine baseline, QUIET
  grade, tg128 within -5%) / SUB-LEVER (+5..+10%) / NOT-LEVER (< +5%) / MIXED
  (pp up, tg down > 5%) / BLOCKED (conflict beyond the 45-min-per-fileset
  adaptation budget — conflict detail + estimate required).

## 3. Per-unit results

<FILLED AS WINDOWS COMPLETE — table: unit, commits, apply result
(clean/conflict+resolution), build provenance, pp512/tg128 vs in-window
engine baseline, window class, verdict>

## 4. Aggregate: what fraction of the +42% the units recover

<FILLED — recovery ledger vs the in-window e2dd reference arm>

## 5. Upstream-sync plan (the deliverable)

<FILLED — cherry-pick order, conflicts + adaptation estimates, expected
pp/tg effect, risks (engine-local divergence in ggml-sycl expert paths),
what a real migration would require>

## 6. Anomalies + honest closes

<FILLED AS-AS, never laundered>

## 7. Artifacts

- Host: ~/upstream-reverify/prefill-bisect/ (investigation/,
  per-unit pick-logs + build logs, window trees w1/w2/..., stack stamps).
- Repo: this directory (README.md, PRE-REGISTRATION.md, raw/) + the
  docs/PLAN.md OUTCOME entry at EOF.
