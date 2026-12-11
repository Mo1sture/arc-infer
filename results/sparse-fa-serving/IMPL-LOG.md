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