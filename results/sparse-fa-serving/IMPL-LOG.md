# IMPL-LOG — sparse-fa-serving lane

Decision log for this lane. D-numbers are lane-local (D0, D1, …), distinct
from sibling lanes' D-logs (cited ones carry their record path).

## D0 — 2026-12-10 lane open (skeleton)

- Worktree `~/arc-infer-wt/sparse-fa-serving`, branch
  `sparse-fa/batch-serving` off master `8ef0dcb`, verified clean/untouched.
- Mission: deliverables (a) batch-serving measurement, (b) W4 re-open gate
  verdict, (c) W5 coordination assessment, (d) measurement plan +
  pre-registration. See README.md.
- Work-style mandate: skeleton commit first; grow in small commits; never
  one huge response; if output degenerates, checkpoint + end cleanly.
- Tree pin (to be confirmed in D1 pre-registration): engine tree
  `~/llama.cpp_mainline` — master pin per dispatch brief = 848682f12
  (mainline incl. W2 TOP_K_MASK); R12 drift note: older designs pinned
  c0589dc8c; F-EP2 branch fep2-codebook-dot @ b2f3b8b0d = default-OFF, not
  needed by this lane.

## D1 — 2026-12-11T05:2xZ PRE-REGISTRATION (before any campaign data)

Full plan + frozen decision rules: `PLAN.md` (this dir). Summary of the
load-bearing pre-registrations:

- **Tree pin**: host `~/llama.cpp_mainline` @ `b2f3b8b0d` (branch
  fep2-codebook-dot = 848682f12 W2 + F-EP2 default-OFF 1-line), verified
  live 05:14Z; every arm sets `GGML_SYCL_FEP2=0` explicitly (env-dominance
  precedent F1-retry D13); binary shas stamped per phase.
- **Structural hypothesis (the lane's core question)**: fattn-sparse.cpp:214
  gates the sparse path to `Q->ne[1] == 1`; concurrent-batch decode ubatches
  carry T = n_slots tokens (server-context.cpp:1620). Census discriminates
  **H1-INERT** (batch regime structurally unreachable by the current op
  contract) vs **H2-FIRES** (per-slot T=1, possibly serialized). Census is
  window-INDEPENDENT mechanism evidence — it lands even if no window ever
  arrives, and it is the load-bearing input to the W4 gate.
- **Arm grid**: C0(1×8k W1-continuity) C1(2×8k) C2(4×8k primary) C3(2×32k)
  C4(4×32k stretch, pit-check-gated, DROP-on-OOM); 140k×≥2 slots =
  VRAM-INFEASIBLE f16 (≥17.7 GiB est. vs 16 GB) — recorded as a serving-
  capacity finding, citing W1's 140k single-stream NEUTRAL.
- **Window protocol**: W2-amend probe-gated acquisition (2 consecutive
  ≤6.2 s, 120 s cadence); hunt horizon **120 min** pre-registered with
  rationale (dips stochastic+clustered; F1-retry 0/90min is a real outcome;
  no re-hunts beyond this campaign); deadline ≤8.7 ⇒ report-only, ≤12 ⇒
  report-only degraded-stamped (+15 min stable-hunt), else **DEFER rc=3**.
- **Verdict rules (frozen)**: per-cell A-B-A; VERDICT-GRADE iff all 3 arms
  QUIET (strict zero-MARGINAL rule) + drift ≤10% + per-slot ≥5 t/s; device-
  pathology abort floor 5 t/s; window-abort on 2 consecutive arm-boundary
  probes >8.7; re-run max-1 per violator (F1-retry delta); degraded
  contamination voids verdicts (r2 lesson).
- **W4 gate table pre-registered** (PLAN §6): census × perf outcomes map to
  RE-OPEN(revised scope) / DOESN'T-MATTER / RE-OPEN / UNMEASURABLE-IN-REGIME.
  No W4 kernel work without measurement evidence.
- **W5 method** (PLAN §7): citations only — R11, #34322 state verified live
  (OPEN, 0 comments, updated 2026-12-10T18:04:14Z), tree carries no bf16-gate
  fix; new batch-regime note: T>1 turns the indexer GEMVs into small GEMMs —
  bf16 dispatch behavior there UNMEASURED (open scope question, no action).
- **Outer bounds**: pitcheck ≤30m, census ≤30m, hunt ≤120m, per-cell ≤30m;
  hard-stop markers + partial-record commits at every bound.
- Host state at pre-registration: tree b2f3b8b0d clean (untracked out.txt
  only), no llama procs, df 108G free, probe 6.02 s @ 05:14Z (quiet edge),
  archgate run.3865448 @ 04:56Z = newest (post-suspension controller;
  co-tenant watch stamped per arm, not auto-voiding).

## D3 — 2026-12-11T05:33Z PITCHECK COMPLETE (all green; evidence raw/pitcheck/)

- **Preflight rc=0** (trivial SYCL kernel ran — device healthy, host-ops
  rule satisfied; B50 enumerated, driver 1.18.40196+15, 17095M gmem).
- **Geometry calibration: 5/5 match** (`calibration.csv`): stamped
  `n_ctx_slot` == target for np∈{1,2,4} × ctx∈{8k,32k}; **`-c` semantics =
  TOTAL split across slots** (n_ctx_slot = -c/-np) ⇒ campaign `-c = N×target`
  confirmed correct; `kv_unified='false'` on all geometries (default).
  **C4 (4×32k, -c 131072) loads without OOM ⇒ stretch cell FEASIBLE**
  (KV ≈3.2 GiB + body 10.78 GiB fits 16 GB). Server loads ~40 s (page-cache
  warm) — per-cell outer bounds comfortable.
- **W2 tree-sanity on this build**: knob env dump `GGML_SYCL_TOP_K_MASK: 1`
  (default ON); `-v` census re-run: 511 TOP_K_MASK mentions / 190 SYCL0
  lines / resolve line **"fused top-k mask enabled"** (fused emission
  survives ⇒ W2 kernel active; `w2_census_spot_v.excerpt.txt` — the 9.6M
  full log stays on host, excerpt committed). tg8 spot rate **42.54 t/s**
  (healthy/quiet class).
- **Build-version stamp finding**: bench reports `build: 5b2666507 (13003)`
  = the PRE-flip working tree (F-EP2 default-ON state); the 1-line default
  flip commit b2f3b8b0d was never rebuilt — exactly the provenance gap D1 §0
  pre-registered around. **Moot by the explicit `GGML_SYCL_FEP2=0` env on
  every arm** (env-dominance policy confirmed necessary, not cosmetic);
  env captures verify per arm.
- **Parser dry-run PASS on host** (fixture mode; same EXPECTED-vs-GOT checks
  as the RPi dry-run — both parsers incl. the inline census heredoc).
- **archgate baseline: active=no** (newest run.3865448 @ 04:56Z, stale >10
  min; no gate procs) — stamped, watch continues per arm.
- **Window note (recorded, not acted on)**: probes 5.30-5.57 s throughout
  pitcheck = QUIET band; tg8 42.54 healthy class. The box is quiet NOW. The
  campaign still runs its own pre-registered probe-gated hunt (acquisition
  stamps must come from the campaign's probe sequence; no window-shopping —
  D1 frozen rules).
- Real-server-log line format confirmed from W1-era logs
  (`realline_format.txt`: "initializing, n_slots = %d, n_ctx_slot = %d,
  kv_unified = '%s'") — the per-arm n_ctx_slot grep pattern is valid.

## D4 — 2026-12-11T05:41Z CENSUS COMPLETE — the structural finding (H1-BULK-INERT)

Phase S ran 05:37-05:41Z (inside the new quiet regime; pre-sibling — the
sibling notice arrived after, so census stamps are archgate-only, recorded
as a pre-notification artifact). Evidence: host `~/arc-infer-sparse-serving/
census/` → `raw/census/`. DEBUG=1 arms (timing DIRECTIONAL by the known
D2H-serialization; mechanism counts are the payload).

| arm | fa_lines | ratio | per-slot tps | probes (class) | n_ctx_slot |
|---|---|---|---|---|---|
| np1 (control) | **310** | 1.0 | 21.3 | 5.46/5.36 (QUIET) | 8192 |
| np2 | **40** | 1.97 | 16.5 / 4.95 | 5.45/5.35 (QUIET) | 8192 |
| np4 | **40** | 3.912 | 4.50/1.08/10.31/1.73 | 5.50/6.24 (QUIET/MARGINAL) | 8192 |

- **Control FIRES** (310 ≈ 31 steps × 10 QSA layers; finite 2048-2050, no
  overflow) — the census is valid; single-slot decode fires the path every step.
- **The concurrent arms fire only 40 lines = 4 decode steps × 10 layers** —
  firing fraction **6.25% (np2: 40/640) / 3.1% (np4: 40/1280)** while the
  walls genuinely overlap (ratio ≈ N ⇒ true concurrency, not serialization).
- **Log-position proof of the mechanism** (np2 server.log): the 40-line FA
  cluster sits AFTER slot-0's `release: id 0 | task 0 | stop processing` line
  and BEFORE slot-1's final `print_timing`. I.e. the path fires only in the
  **solo tail** — when one slot finishes and releases, the remaining slot
  decodes alone (T=1) and the T==1 gate passes. The BULK of concurrent decode
  runs T=N batched ubatches → `Q->ne[1] != 1` → **structurally inert**.
- **Verdict: H1-BULK-INERT (MIXED)** — the batch-serving regime, the only
  regime where the design predicted a win (concurrent KV-read contention),
  is structurally unreachable by the current T==1-gated op contract: the path
  is inert for ~94-97% of concurrent decode steps. This is the H1 hypothesis
  CONFIRMED in its tail-firing form (not the pure fa=0 form).
- **Classifier amendment (pre-campaign-data, legitimate)**: the as-run inline
  verdict said "H2-CONCURRENT" (coarse rule fa>0 ∧ ratio>0.7N — it missed the
  firing-fraction dimension). Fixed `sparse_fa_batch_verdict.py`: adds
  firing-fraction = observed/(n_slots×n_predict×10) and the H1-BULK-INERT
  class; the W4 gate table maps H1-BULK-INERT → **RE-OPEN (revised scope)**
  (same outcome as H1-INERT, richer evidence). Dry-run re-PASS on the
  real-shaped fixture. The as-run host `census_verdict.txt` is kept unaltered
  (annotate-never-rewrite); the corrected verdict is a derived re-run.
- **Secondary observation (directional, DEBUG arm)**: concurrent aggregate
  t/s does NOT exceed single-stream (np2 agg 21.5 ≈ np1 21.3; np4 agg 17.6 <
  21.3) with wild per-slot spread (1.08-10.31) — a serving-capacity hint the
  Phase-P campaign measures without the DEBUG distortion.
- **W4 gate implication**: the gate verdict is now evidence-backed (census =
  the load-bearing input). The perf campaign still runs to (a) confirm the
  dilution at the aggregate level, (b) produce the batch-regime throughput
  numbers, at whatever window grade is honestly earned.
- **D4a evidence-integrity fix (2026-12-11 ~05:5xZ, post-census)**: the
  derived `census_index.csv` was CORRUPTED by the classic
  `grep -c X || echo 0` double-output bug — when the OVERFLOW count is 0,
  `grep -c` prints "0" AND exits 1, so `|| echo 0` appended a second "0" and
  the variable held "0\n0", splitting each CSV row mid-field after
  `overflow` (so `concurrency_ratio` parsed as null). The census RESULT is
  unaffected (fa_lines + the per-arm `*_summary.json` are ground truth and
  carry the true ratio; the classifier landed H1-BULK-INERT via the fa>0
  fallback branch). Fixed: (1) script `grep -c ... || echo 0` sites →
  `$(grep -c ...); x=${x:-0}` (census fa/ovf, W2-spot tk/tksycl, hunt-probe
  count); (2) regenerated `census_index.csv` from source (summary JSON +
  server logs) — ratios restored to 1.97/3.912, corrupt version kept as
  `census_index.csv.corrupt.bak`, corrected parser re-run confirms
  H1-BULK-INERT with ratio detail. Annotate-never-rewrite: the as-run
  artifacts + the bug + the fix are all recorded; no verdict changed.

## D5 — 2026-12-11 ~05:4xZ REGIME-CHANGE ADDENDUM (parent steering; record obligation)

Parent-verified window-regime change, carried per the dispatch obligation
(future readers of results/2026-12-11-new-era-baseline/ need it):

- **The user SUSPENDED the other KVM VMs ~05:2xZ.** Parent idle probes
  immediately after read **5.37 / 5.39 / 5.80 s = three consecutive ≤6.2 = a
  genuine QUIET window** by the band rule (05:33-05:35Z).
- **Amendment to the baseline record's floor claim**: the 6.5-8.5 s "idle
  floor / residual KVM-host sharing tax" characterized in
  results/2026-12-11-new-era-baseline/ was **NEIGHBOR-VM TAX — suspendable,
  not inherent host overhead**. The era-B floor band is a co-tenancy artifact,
  not a hardware ceiling; with the neighbor VMs suspended the box reaches the
  QUIET band directly.
- **This lane's corroborating stamps (authoritative for this lane's arms)**:
  pitcheck probes 5.30-5.57 s (05:26-05:33Z), census 5.35-5.50 s + one 6.24
  (05:37-05:41Z) — all inside the new regime. The census np4 post-probe 6.24 s
  (MARGINAL) is the first sign of oscillation at the boundary.
- **Sibling notice**: an F1-retry lane (same-binary fep2_knob_ab.sh knob A/B,
  ~10 min if it fires) is dispatched as cap slot 2 INTO this window. Co-tenant
  watch extended: `sibling_active` stamped per arm (pgrep `[k]nob_ab|[f]ep2`,
  bracket patterns) alongside archgate; overlap recorded, not auto-voiding —
  the 6.2 bar + class stamps decide (the skill's co-scheduling protocol: let
  probes arbitrate, no lockfile).
- **Hunt-horizon posture**: a shorter bound is now defensible; do NOT
  over-wait into a closing window (the suspension may be lifted). The
  pre-registered 120-min horizon is kept (frozen D1) but is only a CAP —
  acquisition fires on the first quiet pair, and the campaign launches
  immediately while the window is open rather than waiting out any horizon.