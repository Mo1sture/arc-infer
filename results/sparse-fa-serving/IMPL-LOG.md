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

## D6 — 2026-12-11T05:57Z campaign ACQUIRED quiet window; C0 landed (verdict-grade)

Hunt acquired a QUIET window at **05:54:30Z** (2 consecutive ≤6.2 after the
sibling F1-retry lane finished; probes 5.33/5.32/5.28 — the new regime from
D5). window_class_trigger=QUIET. Cell order C0→C2→C3→C4→C1 (D1 priority).

**C0 (1×8k, W1-continuity anchor) — VERDICT-GRADE, evidence raw/p-c0/:**

| arm | SPARSE_FA | agg t/s | probes (class) | tokens_sha |
|---|---|---|---|---|
| off_a1 | 0 | 33.97 | 5.33/5.34 QUIET | e5f40967a8ea44f6 |
| on_b | 1 | 31.56 | 5.32/5.30 QUIET | e5f40967a8ea44f6 |
| off_a2 | 0 | 33.31 | 5.28/5.43 QUIET | e5f40967a8ea44f6 |

A-mean 33.64, **delta −6.2%, drift 1.96%** ⇒ all-QUIET + drift≤10 + slots≥5
⇒ **VERDICT-GRADE; RESOLVABLE-LOSS** (sparse ON ~6% SLOWER at 8k
single-stream). tokens_sha IDENTICAL across all 3 arms ⇒ W3 determinism
holds with the path on (same tokens, timing-only difference).

- **Contrast with W1 (the refinement, not a contradiction)**: W1's 8k row was
  +0.9% (verdict-grade neutral) but in a CONTENDED window (~19 t/s era). C0
  is −6.2% in a QUIET window (~33 t/s, new regime). Reading: the sparse
  gather's per-token overhead (index compaction + gather indirection) is
  NOT recovered at 8k single-stream — KV reads are a small fraction of the
  token budget there (W1's core finding) — so when the host is not
  dispatch-starved (quiet window), the overhead is EXPOSED as a small loss;
  in a contended window the host-dispatch noise swamps it to ~neutral. This
  is exactly the W2-amendment lesson ("overhead-class effects are what bad
  windows inflate") applied to sparse-FA: its single-stream cost is
  window-dependent, and the honest quiet-window number is a slight LOSS,
  not W1's contended-window neutral.
- **Scope**: C0 is the single-stream continuity anchor, NOT the batch
  deliverable. It frames the batch cells (C2-C4): if sparse is already a
  slight loss single-stream and fires on only ~3-6% of concurrent decode
  steps (census D4), the batch-regime A/B delta is expected ≈0-to-slightly-
  negative — the structural finding (H1-BULK-INERT) predicts no batch win.
  The campaign measures it honestly at whatever window grade is earned.
- archgate=no/no, sibling_active not yet stamped on C0 arms (sibling had
  finished before C0; the co-tenant stamp ran archgate-only pre-fix-deploy —
  the fixed script with sibling stamps deploys at the next phase boundary;
  C2+ arms carry it once redeployed). NOTE: the campaign is running on the
  script deployed at launch (05:48) — the grep-c fix + sibling stamp are in
  the repo now but NOT hot-swapped into the running campaign (no mid-run
  overwrite); they apply to any re-run. C0/C2 data integrity is unaffected
  (the row-generator reads summary JSON, not grep -c).
- **D6 correction (same session)**: the sibling-stamp note above was WRONG —
  the co-tenant stamp DID carry `sibling_active` in the running campaign
  (deployed at the 05:48 launch, before this note). Verified: campaign-start
  stamped `sibling_active=yes` (sib_procs=fep2_knob_ab_r2.sh running at
  05:50), and the C0 arms correctly stamped `sibling_active=no` (sib_procs=
  none — the sibling had finished by 05:54). No data impact; the stamps are
  correct, only this note misdescribed them.

## D7 — 2026-12-11T06:0xZ run-1 ABORT on a MISFIRED gate + fix + re-launch

**Run-1 aborted at C2's first arm (off_a1) on the D1 device-pathology floor
— a MISFIRE on a healthy reading.** The C2 off_a1 arm (4×8k concurrent,
sparse OFF) was HEALTHY: **agg 36.36 t/s, ratio 3.946 (true 4-way
concurrency), all 4 slots rc=0 / pred_n=128 complete, probes 5.33/5.34 QUIET,
tokens_sha identical to C0 (determinism)** — but slot 3's 3.76 t/s tripped the
"per-slot <5" floor. 4-slot concurrent serving LEGITIMATELY has low per-slot
variance (the device is shared across 4 sequences; the census np4 arm already
showed per-slot 1.08 t/s). The D1 floor was single-stream intuition (W1's
verdict-grade rows ~8-19 t/s single-stream) misapplied to the batch cells —
the pre-registered **"misfiring gate burns a scarce quiet window"** pitfall,
and it burned run-1's window (post-abort probe 5.62 s = still QUIET).

**Positive finding inside the misfire (batch-serving capacity data):** C2
off_a1 = 4 concurrent 8k-ctx streams delivering **agg 36.36 t/s > C0's
single-stream 33.6** — concurrent batching DOES raise AGGREGATE throughput
(the per-token weight read amortizes across sequences), even though per-slot
rates vary (16.05/5.59/10.96/3.76). This is the serving-capacity signal the
lane exists to measure; run-1 captured it on the sparse-OFF arm before the
abort.

**Fix (D7 amendment, pre-re-launch — legitimate, data-revealed):**
1. Abort rule: device-pathology floor is now **AGGREGATE < 5 t/s = device
   stall**, NOT per-slot <5 (script campaign phase).
2. Parser grade validity: `slots_ok` = aggregate present and >0, NOT
   min-per-slot ≥5 (batch cells grade on QUIET + drift + valid agg; device
   pathology is the abort rule's job). Fixture dry-run re-PASS (C2/C3/C1/census/
   gate all unchanged).
3. The census (D4) and W4 gate (RE-OPEN revised scope) are UNAFFECTED — the
   gate is locked by the census (H1-BULK-INERT), which needs no perf cells.

**Re-launch (window-consistent, no clobber):** run-1 evidence preserved
(`campaign/ → campaign-r1-misfire/`, `p-C2/ → p-C2-r1-misfire/`; `p-C0/`
kept — C0 is landed verdict-grade). Re-launch `CELLS="C2 C3 C4 C1"` (C0 not
re-measured — it is landed; saves scarce window) into a fresh campaign/ +
p-C2/.. so the batch A-B-A is single-window-consistent (no window-mixing
with run-1's C2 off_a1). The re-launch re-hunts (probe-gated, D1 rules):
acquires if the window is still quiet (sibling done, VMs suspended — likely),
else honest DEFER rc=3. Deliverable (a) needs the batch A/B (sparse on-vs-off
in the concurrent regime) — C0 + census alone give the structural answer but
not the empirical batch delta; the re-launch lands it if the window holds.

## D8 — 2026-12-11T06:10Z r2 ACQUIRED quiet window; C2 (batch 4×8k) = VERDICT-GRADE NEUTRAL

Re-launch (fixed abort rule) acquired a QUIET window at **06:05:43Z** (probes
5.34/5.31 — new regime holds; sibling done, VMs suspended). The aggregate-
based pathology floor did NOT misfire (C2 off_a1 per-slot 3.78 passed; agg
36.672 > 5). Cell order C2→C3→C4→C1 (C0 landed in run-1, not re-measured).

**C2 (4×8k concurrent — the PRIMARY batch-contention cell) — VERDICT-GRADE,
evidence raw/p-c2-r2/:**

| arm | SPARSE_FA | agg t/s | per-slot tps | ratio | probes (class) | tokens_sha |
|---|---|---|---|---|---|---|
| off_a1 | 0 | 36.672 | 5.61/11.04/16.24/3.78 | 3.947 | 5.31/5.39 QUIET | e5f40967a8ea44f6 |
| on_b | 1 | 36.173 | 5.57/15.96/10.89/3.75 | 3.946 | 5.35/5.47 QUIET | e5f40967a8ea44f6 |
| off_a2 | 0 | 36.483 | 5.59/16.17/10.97/3.75 | 3.947 | 5.58/5.32 QUIET | e5f40967a8ea44f6 |

A-mean 36.578, **delta −1.11%, drift 0.52%** ⇒ all-QUIET + drift≤10 + valid
agg ⇒ **VERDICT-GRADE; NEUTRAL** (parser-confirmed). tokens_sha IDENTICAL
across all arms + across C0 (run-1) ⇒ W3 determinism holds in the batch
regime with the path on.

- **This is the empirical confirmation of the census (D4).** The batch-
  serving regime — the only regime where the design predicted a win
  (concurrent KV-read contention) — measures **NEUTRAL** for sparse FA,
  exactly as H1-BULK-INERT predicts: the path fires on only ~3-6% of
  concurrent decode steps (the rest are T>1 batched, structurally inert), so
  its KV-read reduction cannot convert to batch throughput. The "unmeasured
  long-context prize" is measured: **it does not exist with the current
  T==1-gated op contract** — not refuted-as-small, but unreachable-in-regime.
- **Batch-serving capacity finding (the real serving signal):** 4 concurrent
  8k-ctx streams deliver **agg ~36.5 t/s > C0 single-stream 33.6 t/s** (+8.6%
  aggregate from 1→4 streams) — concurrent batching DOES raise aggregate
  throughput (per-token weight read amortizes across sequences), and sparse
  FA is neutral on top of it. Per-slot rates vary widely (3.75-16.24) — the
  device is shared across 4 sequences; the AGGREGATE is the serving metric.
  This is the number a batch-serving product decision needs, and it is
  orthogonal to sparse FA.
- **W4 gate: RE-OPEN (revised scope), now DOUBLY evidence-backed** — census
  (mechanism: H1-BULK-INERT, firing fraction 3-6%) + perf (C2 verdict-grade
  NEUTRAL). The gate no longer rests on the census alone. The revised-scope
  finding stands: a W4-class T>1-capable index-direct selection + gather is
  the only route into the batch regime; the current contract cannot enter it.
- C3 (2×32k) in progress at commit time; C4 (4×32k stretch), C1 (2×8k) to
  follow. Window holding (QUIET). Provenance note: C0 (run-1 window) +
  C2-C4/C1 (run-2 window) — both QUIET new-regime windows; cross-window
  comparison is same-era/same-class valid (D5 regime applies to both), noted
  per-cell in the final verdict table.

## D9 — 2026-12-11T06:33Z CAMPAIGN COMPLETE — final grid, W4 gate quadruple-backed

Run-2 completed **abort=0** at 06:33:17Z (campaign.done; whole grid inside ONE
QUIET window, probes 5.27-5.83 every arm; no orphaned procs; post-probe 5.62
QUIET). Final cell_index.csv + verdict.txt + per-arm dirs → raw/p-campaign-r2/.

**Final grid (all VERDICT-GRADE; frozen D1/D7 rules):**

| cell | geometry | verdict | delta | drift | window | provenance |
|---|---|---|---|---|---|---|
| C0 | 1×8k single | RESOLVABLE-LOSS | −6.2% | 1.96% | QUIET | run-1 (D6) |
| C2 | 4×8k batch | NEUTRAL | −1.11% | 0.52% | QUIET | run-2 (D8) |
| C3 | 2×32k batch | NEUTRAL | +0.67% | 0.58% | QUIET | run-2 |
| C4 | 4×32k batch | NEUTRAL | +0.77% | 0.20% | QUIET | run-2 |
| C1 | 2×8k batch | NEUTRAL | −3.12% | 0.46% | QUIET | run-2 |

- **Every batch geometry is NEUTRAL** (scatter ±3.2% around zero, all inside
  the frozen 5% band, drift <0.6%): the census H1-BULK-INERT structural
  finding is confirmed empirically across 2×8k / 4×8k / 2×32k / 4×32k. The
  C4 stretch cell (4×32k, 128k-token KV, max concurrency) ran without OOM
  under concurrent load (pitcheck calibration had gated it FEASIBLE; per-slot
  variance 0.85-12.6 but agg 17.1 > 5 passes the corrected aggregate rule).
- **C1's −3.12% is the largest in-band delta** — stable A arms (drift 0.46%),
  so a possible small loss at 2×8k that does NOT clear the pre-registered
  resolvable threshold (|delta| ≥ 5% ∧ > 2×drift) and is not corroborated by
  the other batch cells. Recorded honestly (README plain-English + table), not
  hidden, not laundered into a "loss" verdict — the frozen band says NEUTRAL.
- **tokens_sha IDENTICAL across every arm of every cell AND across C0**
  (e5f40967a8ea44f6) ⇒ W3 determinism holds in the batch regime with the path
  on, at every geometry. A strong correctness side-evidence.
- **Batch-serving capacity finding stands** (D8): 4×8k agg ~36.5 > single
  33.6 (+8.6% aggregate from batching, orthogonal to sparse FA). C3/C4 (32k
  ctx) agg ~17-20 (32k KV reads + 64-128k prefill cost more per stream).
- **W4 gate: RE-OPEN (revised scope), QUADRUPLE evidence-backed** — census
  mechanism (H1-BULK-INERT) + 4 verdict-grade NEUTRAL perf cells. The verdict
  parser's gate line: "perf half: 4 verdict-grade cells". The gate no longer
  rests on any single input.
- **Deliverable status**: (a) batch-serving measurement = DONE (structural
  census + 4-cell verdict-grade A/B, all NEUTRAL); (b) W4 re-open gate =
  DONE (RE-OPEN revised scope, evidence-backed); (c) W5 assessment = DONE
  (W5-ASSESSMENT.md, citations + batch-regime scope note); (d) plan +
  pre-registration = DONE (PLAN.md D1, frozen, survived two honest
  amendments D4a/D7). The "unmeasured long-context prize" is measured: it
  does not exist with the current T==1-gated op contract.


## D10 — 2026-12-11T06:4xZ LANDING: PR #77, host end-state, co-tenant stamps

- **PR #77 OPENED** (http://gitea-host:3000/admin/arc-infer/pulls/77; head
  sparse-fa/batch-serving ← base master; parent verifies + merges, lane does
  not merge). PLAN.md decision entry appended + verified LAST; record complete.
- **Host end-state (2026-12-11T06:38Z)**: ZERO orphaned lane procs (campaign
  exited clean at campaign.done; the only live llama-bench at check time is the
  SIBLING F1-retry lane's, path ~/arc-infer-fep2/ — not this lane's, untouched).
  df / = 108G free (78% used, unchanged — no disk pressure). Evidence tree
  ~/arc-infer-sparse-serving/ = 18M (pitcheck + census + p-C0 + campaign-r1-misfire
  + campaign[p-C1..C4] + r2 logs); repo copy in raw/ is the record.
- **Co-tenant stamps (the discipline payoff)**: archgate_active=NO on every
  stamp (the chunker suspension HELD — newest run dir run.3865448 @ 04:56Z is
  pre-campaign; no new archgate activity during the lane). sibling_active=YES
  on 21/33 stamps (the F1-retry lane ran concurrent 05:44-06:38 — recorded, NOT
  auto-voiding, per the co-scheduling protocol). **Robustness**: every verdict
  cell achieved QUIET/QUIET probe classes (cell_index.csv: C1-C4 all QUIET,
  probes 5.27-5.83) + drift <0.6% + same-window A-B-A ⇒ the sibling co-tenancy
  did not differentially touch the on/off arms; the class stamps arbitrate
  clean (the 6.2 bar + per-arm class discipline worked as designed).
- **Cleanup recipe** (optional, minor — evidence is the repo copy): host
  ~/arc-infer-sparse-serving/*.tar.gz (p-C1..C4 evidence-copy artifacts, the
  extracted dirs + repo raw/ are authoritative) + /tmp/sfsv_fix_host +
  /tmp/sfsv_fixture* (parser dry-run fixtures) are removable. The host
  ~/arc-infer-sparse-serving/ tree itself is EVIDENCE (primary); keep or remove
  after the PR merges (repo raw/ preserves the record). No process cleanup
  needed (lane exited clean).
- **Deliverables final status**: (a) batch-serving measurement DONE
  (census H1-BULK-INERT + 4-cell verdict-grade A/B all NEUTRAL + C0 single-
  stream loss); (b) W4 re-open gate DONE (RE-OPEN revised scope, quadruple
  evidence-backed); (c) W5 assessment DONE (W5-ASSESSMENT.md); (d) plan +
  pre-registration DONE (D1 frozen, survived D4a/D7 honest amendments). The
  lane is COMPLETE; PR #77 awaits parent verify+merge.
