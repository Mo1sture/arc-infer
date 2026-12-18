# PRE-REGISTRATION — upstream prefill-gain commit-bisect (engine tree vs e2dd959de)

Ceremony: these rules are committed BEFORE any measurement data arrives (the
batch-first / engine-ab / RELEASE-GATES §0 pre-registration discipline). Any
rule change AFTER data exists is a NEW commit citing the reason, never an edit
of this file.

Lane: results/prefill-bisect-20261218 — 2026-12-18, host gpu-host (B50),
user-authorized serving downtime (dispatch directive on the engine-ab named
follow-up; per-window downtime budget <= 5 min target, <= 6 min hard with
honest stamping). MEASURE + RECOMMEND ONLY: the serving build is NOT switched,
the serving tree's binaries/build dir are NOT modified.

## 0. Mission + the range this lane bisects

The engine-ab record (results/engine-ab-20261218/, merged b41e65f) measured a
same-window split: engine tree (gate-up-merge @ 3fa2d131d) pp512 727.10 +/-
22.40 vs master-era e2dd959de pp512 1032.88 +/- 3.20 = **+42.05% prefill**
(and -22.02% decode, the primary, which keeps the engine tree as serving).
This lane quantifies the prefill gain down to specific upstream commits and
produces the upstream-sync lever report + plan the record asked for.

**Base resolution (investigated pre-data, host git):**

- B = `0570c970176489f4e89d9168822e1b0516a349d0` — "docs : add kernel routing
  guidance to the Loom kernel style guide (#33569)" — the first NON-local
  commit in `git log gate-up-merge` and the merge-base of gate-up-merge and
  e2dd959de. `git describe` = `b12992-1-g0570c9701` — this RESOLVES the
  engine-ab record's "b12992-era" label (the build-id era of the engine tree's
  upstream base).
- Target = `e2dd959dea2a65f86019e6e99ad0c593d58eded1` =
  `tags/b13258-151-ge2dd959de` ("sycl: bring scalar transpose to SYCL
  (#34236)") — resolves the "b13258-151" label.
- Authoritative range: **B..e2dd959de = 416 commits**, of which **26 touch
  ggml/src/ggml-sycl/** (the bisect population; full list + numstat ranking +
  topo order in raw/investigation/).

## 1. The bench recipe (byte-identical to the engine-ab anchor)

    llama-bench -m ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
        -ngl 99 -fa 1 -p 512 -n 128 -r 3

NO `-ot`, NO -c/-ctk/-ctv overrides, NO env knobs (zero-config = the serving
posture), ONE setvars'd parent shell (nounset-guard pattern), per-binary
RUNPATH library isolation (each build dir resolves its OWN libggml-sycl —
verified by readelf/ldd per build, recorded in stack.txt). The instrument
prints ONE aggregated line per test for `-r 3` (mean +/- rep-to-rep sd); the
printed MEAN is the verdict quantity.

## 2. Pre-registered decision rules (BEFORE data)

Verdict quantity per arm: pp512 mean (and tg128 mean as the guard). Deltas are
WINDOW-REFERENCED: every suspect arm is benched in a window that ALSO benches
the ENGINE baseline arm (the serving tree's existing llama-bench — no rebuild),
and

    delta_pp% = (suspect_pp512 - engine_pp512_inwindow) / engine_pp512_inwindow * 100

Classes (mission-suggested thresholds, adopted with the sub-lever band made
explicit so no post-hoc banding is possible):

- **LEVER**: delta_pp >= +10% AND the suspect arm is QUIET-grade (all 5 probes
  <= 6.2s, zero band excursions) AND tg128 within -5% of the in-window engine
  baseline (tg128_suspect >= 0.95 * tg128_engine). A cherry-pickable prefill
  lever for the upstream-sync plan.
- **SUB-LEVER** (+5% <= delta_pp < +10%): below the lever bar — recorded,
  stack-candidate, NEVER a standalone recommendation.
- **NOT-LEVER**: delta_pp < +5% (null within noise).
- **MIXED**: delta_pp >= +5% AND tg128 down > 5% — prefill gain at decode
  cost; the serving tree is decode-primary, so MIXED is recorded + reported,
  recommended only with an explicit adaptation note.
- **BLOCKED**: cherry-pick conflict beyond the adaptation budget (below) —
  conflict detail + adaptation estimate REQUIRED as the deliverable for that
  suspect (no build, no bench; the conflict data IS the finding).
- Window honesty: classes recorded AS-RUN. A MARGINAL/DEGRADED suspect arm
  caps its verdict at REPORT-ONLY for that leg (the delta is still reported —
  same-window attribution holds — but the class stamp caps the claim).
- Arm failure: rc != 0 => ONE pre-registered re-run (suffix -b2, replaces its
  base in the final set). Both rc != 0 => rc=2 DEFERRED (valid stamped
  outcome). Device-suspect (preflight fail / wedge signature) => rc=4 +
  restart + report. Exit codes: 0 ran / 2 DEFERRED / 3 standing band
  violation / 4 device-suspect (house convention).

**Cherry-pick adaptation budget** (BLOCKED class boundary): manual hunk
resolution <= 45 min per conflict file-set; resolution must preserve the
upstream commit's semantics (adapt the ENGINE side around it, never silently
drop upstream hunks). Every resolved conflict is recorded (hunks, resolution,
resulting SHA mapping upstream -> cherry-picked). Beyond budget or
semantically ambiguous => BLOCKED + adaptation estimate (file/hour-level).

**Stack-test cap**: <= 3 stack builds total (T1, T2, T3 as pre-registered
below — the cap counts BUILD UNITS, and T1/T2/T3 ARE the three).

**Bisect-fallback cap**: if the stack units under-explain the gain
(combined recovered delta < 50% of the in-window +42% reference), a real
midpoint bisect over the 26 SYCL-touching commits with pp512 as the metric is
authorized: <= 6 midpoints, each a full-ish build (~35 min), run ONLY while
the timebox permits; on exceedance, honest-close with partial results (the
narrowed range + what was tested + what remains — never laundered).

## 3. The suspect plan (pre-registered units + source-evidenced exclusions)

Ranking inputs (host git, raw/investigation/): message keywords, hot-path
diff size within ggml-sycl, engine-local overlap (conflict risk), and
FIRING analysis (does the path even activate for Qwen4-35B-A3B-UD-IQ2_XXS at
this geometry, zero-config?). Dependency-verified ancestry within the range
(`git merge-base --is-ancestor`): e07f2c6cb -> 6e782a1e6 -> {399702005,
ef7927ca1} chain — the GEMM commits CANNOT be tested individually out of
chain order (missing headers/symbols), which is why the prime suspect is
tested as a dependency-closed STACK first and narrowed only if it is a LEVER
(recorded deviation from strict individual-first, per "adapt on evidence").

**Tested units (builds):**

- **T1 = GEMM/XMX series stack** [e07f2c6cb (XMX compat layer), 6e782a1e6 (XMX
  2/4 complete type support, +2199/-456, 156 IQ2/Q2_K-class refs), 399702005
  (per-dpas-width device image — the Xe2/16-wide split B50 needs), ef7927ca1
  (grouped_gemm_core k-loop sharing)] cherry-picked -x in topo order onto
  gate-up-merge. Prime suspect: the ESIMD grouped-GEMM family is the MoE
  prefill matmul path for a 2-bit-expert model; the engine tree never touched
  fused-gemm*/layout/esimd/xmx-compat (clean surface) but DID touch
  common.hpp/ggml-sycl.cpp/mmvq.cpp/vecdotq.hpp (INT2 DPAS + F-EP local work)
  — conflicts expected exactly there; the engine's knob-gated-OFF INT2 DPAS
  expert path and upstream's type-support work overlap in problem domain.
- **T2 = QSA/top-k cluster** [d521ac526 (qwen4exp QSA selection through K/V
  row lists + ggml_internal_top_k_rows), fd214da4e (sycl top_k mask), 7dcd1aff8
  (sycl top_k_rows)] — the engine carries a DIFFERENT local TOP_K_MASK kernel
  (848682f12) and local qwen4exp rewrites (3fa2d131d, f847b39b1) => add/add +
  edit conflicts expected (BLOCKED-candidate class; the conflict record is a
  deliverable either way). Note: e2dd's SYCL has no FA-rows support (probe
  llm_fused_op_flash_attn_kv_rows_probe unregistered) so the row-list path may
  be probe-dormant — recorded pre-data as a hypothesis, settled by measurement.
- **T3 = residual stack** (DECIDED AFTER T1/T2 results, from the eligible
  remainder below ONLY — no speculative commits): candidates [d6affb538
  (lightning-indexer VEC/XMX — its fused-gemm.cpp/xmx.hpp hunks ride the
  series; the indexer op itself is knob-dormant), e2dd959de (scalar transpose
  to SYCL — the range endpoint), fdbe49388 (element_wise sigmoid/silu/hardswish
  — SiLU is a prefill hot path), 309dc3403 (weight scales in MUL_MAT/
  MUL_MAT_ID — firing gated on UD tensors carrying weight-scale srcs),
  cc08aba60 (multi-token MMVQ — firing gated on ne12 <= 8)].

**Source-evidenced exclusions (no build; evidence recorded in raw/):**

- d6affb538 STANDALONE: GGML_SYCL_LIGHTNING_INDEXER default 0 (e2dd
  ggml-sycl.cpp:453) + the e2dd anchor arm ran with it 0 + qwen4exp scores
  with plain ops (source comment) => the indexer path is dormant at zero-config
  on this model; only its shared fused-gemm/xmx hunks can matter (T3/T1 route).
- 692475695 (Inkling 2 fusions, +1191): model-family fusion (new inkling2.cpp
  + fusion-detection hook); qwen4exp is not an Inkling2 graph and qwen4exp
  emits no topk-moe ops (0 refs in engine qwen4exp.cpp) => inert for this
  model (fusion-predicate check recorded pre-build).
- e578dffa8 (indexed bias FLASH_ATTN_EXT): indexed bias is consumed by the
  deepseek41/deepseek4/dflash/baichuan/bloom families; qwen4exp passes no FA
  bias (its bias refs are ssm_dt/scale_bias) => inert.
- 602843bab (NVFP4 decode-only): the model is IQ2_XXS (no NVFP4 tensors) and
  the commit is decode-scoped => inert for pp512.
- 0f8f3d7b9 (GROUP_NORM batched), 330962f16 (CONV_2D_DW BF16 crash): other
  model families' ops => inert (emission check recorded).
- Correctness/type-plumbing non-speed class: 6dfe9daa3, dee6fc6a4, f7c9e791e,
  df459bc3f, e571a692a, 4f96610ea, dc93509ad, 77e37107f, 3f4c934b9, 123d31f78
  (memory-report policy) — recorded as excluded-with-class unless T1-T3
  under-explain AND the bisect fallback fires (in which case they re-enter as
  bisect population members, not as individual suspects).
- The remaining ~390 non-sycl range commits are OUT OF SCOPE for this lane by
  the mission's framing ("SYCL prefill changes"); if T1-T3 + the bisect
  fallback under-explain the gain, that fact is the honest-close finding
  (the lever is emergent/outside the sycl-touching set) — recorded, not
  laundered into a guess.

## 4. Window discipline (the Gate C instantiation, docs/RELEASE-GATES.md §3)

- Probe battery (canonical): `/usr/bin/time -f "%e" bash -c "head -c 1G
  /dev/urandom | sha256sum >/dev/null"`; bands QUIET <= 6.2s / MARGINAL <=
  12s / else DEGRADED (non-numeric reading = DEGRADED, never laundered).
- Acquisition: poll ~25s cadence until 2 CONSECUTIVE QUIET with sibling clear;
  deadline = stop + 12 min; on deadline PROCEED best-available with an HONEST
  class stamp (acquisition stamps are NOT campaign truth — per-arm stamps are).
- Per-arm stamps: 3 pre + 2 post probes per arm + sibling ps-stamps at every
  boundary (bracket patterns covering the arc-infer signatures AND the chunker
  workstream's: docker/wine/qemu/ninja/cmake/make/llama-*/quantize/imatrix/
  chunk*; self-exclusion — stamps taken when this lane's bench is not running).
  sibling_active stamped per arm; elevated probes get three-way attribution
  (sibling-native / host-neighbor / clean-lane) + guest swap columns checked.
- Trivial-kernel preflight (real model, `-p 0 -n 8 -r 1`, cap 300s) after the
  stop and before the arms — the wedge-class guard (binding/enumeration prove
  ALIVE, not EXECUTING).
- Windows batch <= 3 bench arms (baseline engine arm + suspects), downtime
  target <= 5 min, hard <= 6 min with honest stamping; builds run BETWEEN
  windows with the server UP (nice -n 10, -j3; the 2026-12-18 precedent: a
  35.6-min build ran alongside serving fine) — a build is NEVER active during
  an acquisition/bench window (the sha256 probe is CPU-bound; -j3 compile load
  would void QUIET acquisition — serialized, not co-scheduled, this lane).
- Violator re-run budget: ONE pre-registered re-run per violator arm (suffix
  -b2), max 2 re-runs per window; standing violation => rc=3, never laundered.
- Serving stop/restart: the proven template (~/upstream-reverify/
  control-prefix-r1.sh + the engine-ab driver pattern: pidfile SIGTERM wait
  loop, renderD128-free confirmation, screen quit+wipe, EXIT-TRAP restart
  guard, launch-longctx-max.sh, health-wait <= 300s). DONE criterion per
  window: /health 200 body {"status":"ok"} + pidfile updated + the lane's
  smoke check. If the server cannot be restored: STOP-AND-REPORT (not a
  footnote).

## 5. Build discipline (scratch worktrees)

- Worktree per unit: ~/llama-eng-ab/<unit> from gate-up-merge
  (3fa2d131d), OWN build dir each; cherry-pick -x in topo order; apply result
  (clean/conflict + detail + resolution + SHA mapping) recorded per commit.
- Configure: setvars nounset-guard BEFORE cmake (`set +u; source
  /opt/intel/oneapi/setvars.sh; set -u` — the three-prior-lanes trap),
  -DCMAKE_BUILD_TYPE=Release, icx/icpx 2026.1 (the engine CMakeCache
  compilers), and the engine build's effective flag set: GGML_SYCL=ON
  GGML_SYCL_F16=ON (the silent-FP32 trap — verified in every scratch
  CMakeCache before trusting numbers) GGML_SYCL_DNN=ON GGML_SYCL_GRAPH=ON
  GGML_SYCL_HOST_MEM_FALLBACK=ON GGML_SYCL_SUPPORT_XMX=ON
  GGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON GGML_SYCL_TARGET=INTEL GGML_CPU=ON
  GGML_NATIVE=ON GGML_OPENMP=ON GGML_BUILD_TESTS=OFF
  GGML_BUILD_EXAMPLES=OFF. Target: llama-bench ONLY. Build: nice -n 10, -j3,
  server UP. ccache warm (tonight's builds populated it; max 5G) —
  incremental picks expected in minutes, not 35.
- Provenance per build in stack.txt: worktree SHA, cherry-pick SHA mapping,
  binary sha256 + the run's own `build:` stamp line, libggml-sycl sha256,
  CMakeCache F16/XMX verification. Scratch worktrees removed after each unit's
  bench (logs + stamps + binary shas kept in host artifacts).
- Disk: 41G free at lane start; each unit ~0.7G (worktree+build) — removal
  after benching keeps the footprint bounded; df checked before each build.

## 6. Baseline arms + the in-window reference

- Lane-start window W0: ENGINE arm (serving tree's existing llama-bench, Dec-16
  snapshot bytes — NOT rebuilt, NOT touched) + E2DD arm (existing worktree
  binary ~/llama-e2dd959de/build-sycl/bin) + T1 if built by then
  (<= 3 arms). W0 confirms the +42% reference reproduces in-window tonight and
  seeds every later window's same-window baseline.
- Every later window re-benches the ENGINE baseline arm (same-window rule);
  cross-window/cross-era absolutes are REFERENCE only (the 741.44 Dec-13
  anchor, the 727.10/1032.88 engine-ab cells) — never mixed into verdicts.
- Optional T0 reference (budget permitting, never a verdict arm): the
  stockpin base-tree build (~/llama.cpp_stockpin @ 0570c9701,
  Dec-9 build, flags verified matching) — isolates how much of the engine
  arm's pp512 is base-era vs local work. Stamped REPORT-ONLY if benched in a
  different window than its comparison.

## 7. Artifacts

- Host: ~/upstream-reverify/prefill-bisect/ (investigation/,
  per-unit logs: cherry-pick apply records, build logs, arm logs, probes.log,
  sibling_stamps.log, window_class.txt, arm_index.csv, stack.txt with every
  build's provenance, window driver + logs).
- Repo: results/prefill-bisect-20261218/{README.md (the lever report +
  upstream-sync plan), PRE-REGISTRATION.md (this file), raw/ (host tree
  copies)} + the docs/PLAN.md OUTCOME entry appended at EOF (house style).

## 8. Deliverable (the verdict shape)

Per unit: apply result (clean/conflict + detail), build provenance, pp512 /
tg128 deltas vs the IN-WINDOW engine baseline, window class per arm, verdict
class per §2. Aggregate: what fraction of the in-window +42% reference each
unit recovers; the upstream-sync plan = which commits to cherry-pick (order),
which conflicted + adaptation estimate, expected pp/tg effect, risks (engine
local divergence in the ggml-sycl expert paths), and what a real migration
would require. Anomalies reported as-is, never laundered.
