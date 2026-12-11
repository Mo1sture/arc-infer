# IMPL-LOG — sparse-fa-w4-impl lane

Lane journal for the W4-class T>1-capable (multi-stream) sparse-FA
selection+gather implementation. D-numbers are lane-local (D0, D1, …),
distinct from sibling lanes' D-logs (cited ones carry their record path).

## D0 — 2026-12-11T08:0xZ lane open (skeleton; watchdog dispatch under the pre-registered backstop)

- Dispatched ~07:57Z by the external watchdog under the PRE-REGISTERED
  recommended-path backstop (imatrix-vs-W4-impl sequencing: recorded lean =
  W4-impl; parent quiet since 07:19Z; board idle). Decision + rationale
  recorded in docs/PLAN.md decision log (this branch's EOF entry, verified
  LAST). **imatrix stays QUEUED BEHIND this lane** (CPU-saturating; would
  consume the quiet window WI-2(c) must probe-poll).
- Worktree `~/arc-infer-wt/sparse-fa-w4-impl`, branch
  `sparse-fa/w4-impl`, base a45c14d (= master, the #81 merge), verified clean.
- Mission: execute the design of record (results/sparse-fa-w4-design/, PR
  #81) — Strategy A: reuse W2 TOP_K_MASK selection as-is + extend
  fattn-sparse.cpp gather PER-STREAM + re-dispatch the UNCHANGED VEC
  single-query kernel. Pre-registered gates WI-0..WI-4 IN ORDER; WI-0 census
  kill-switch FIRST; WI-2 mandatory graph-context validation (the F-EP2
  phase); verdict-grade negative closes honestly.
- Host state at open (verified): load 0.11, NO sibling procs (the two active
  measurement lanes finished/aged out), df / 108G free, tree
  ~/llama.cpp_mainline @ b2f3b8b0d clean (W2 848682f12 + W3 1ca329986 within).
  The quiet window's status is UNKNOWN (last genuine acquisition 06:43Z,
  probes 5.27-5.97s) — probe-gate everything, never assume.
- Pre-registration ceremony honored: the gate matrix + the WI-0(b) bar
  operationalization + the WI-2(c) campaign rules are frozen in README.md in
  this FIRST commit, BEFORE any lane data exists.
- Work-style mandate: skeleton commit first (this); record grows in many small
  commits; push every commit; checkpoint-and-exit on degeneration.

## D1 — 2026-12-11T08:1xZ implementation staged + tooling complete (WI-0 census pending build)

- **Strategy A implementation staged** (results/sparse-fa-w4-impl/patch/):
  fattn-sparse.cpp.new (the full new source; diff w4_fattn_sparse.diff 440
  lines) + the ggml-sycl.cpp knob patch (3 hunks: GGML_SYCL_SPARSE_FA_T
  default OFF = the WI-4 adoption hold). Design of the extension:
  - **Gate**: the T-gate (:214 Q->ne[1]!=1) STAYS; the stream gate SPLITS —
    ns=1 takes the ORIGINAL gate (byte-identical ns=1 path = the WI-3
    regression gate), ns>1 takes the W4 ms gate (knob-gated; Q/V/K/mask
    stream-dim consistency + mask nb[0] contiguity defensive check).
  - **Per-stream compaction** (sparse_fa_compact_mask_ms): the W3 3-pass
    index-order scan generalized PER STREAM (item space = ns×chunks; each
    stream scans its own mask column mask[c,0,0,s] at stride nb[3];
    per-stream clamped count + overflow flag + total; no atomics; per-stream
    ascending-index determinism — the W3 contract generalized, no cross-stream
    coupling).
  - **Per-stream gather** (sparse_fa_gather_rows_ms / _mask_ms): K/V gathered
    into a stacked head-major stream-contiguous scratch
    ((h*ns+s)*n_kv_g + j) — re-dispatch strides nb[2]=ns*n_kv_g*row,
    nb[3]=n_kv_g*row (head-major variant of the design §3.3 sketch's
    stream-major formula — equivalent under consistent strides, matches the
    existing gather's head-major convention; recorded deviation). Mask gathered
    per-stream columns (finite for gathered slots, -inf padding).
  - **Re-dispatch**: shallow-copy retarget at the stacked scratch +
    op_params[4]=0 re-entry guard + ggml_sycl_flash_attn_ext re-entry — the
    UNCHANGED dense kernel on the gathered shape Q=[d,1,n_head,ns],
    K_g=[d,n_kv_g,n_head_kv,ns], M_g=[n_kv_g,1,1,ns] (the VEC single-query
    branch keys on per-stream Q->ne[1]==1 and loops ne[3] internally — the
    dense concurrent path runs it with ns streams today).
  - **Debug/census line** (ns>1): [FA-SPARSE] ... ns=N finite=[c0,c1,...] +
    per-stream ovf reports (the WI-2a firing-census instrument); the ns=1 line
    format UNCHANGED (W1 parsers keep working).
- **Source verification this session** (read-only ssh, tree b2f3b8b0d):
  - **n_kv_max hint semantics** (qwen4exp.cpp:1007): build_attn_mha receives
    **n_sel (~2051)** as the hint — NOT the context length. => n_kv_g =
    pad(n_sel+256, 256) = 2560; the MIN_RATIO floor 2×2560 = 5120 <= K->ne[1]
    fires at 8k/32k and is inert at 2k — matches the design's engagement floor
    ("5120-cell floor", "8k/32k fire, 2k inert by design"). The per-stream
    generalization is sound: the hint bounds EVERY stream's column finite
    count (each token selects ~n_sel cells from its own stream's space).
  - **Mask layout** (build_attn_qsa:1003 ggml_reshape_4d): the [n_kv, T/ns,
    1, ns] mask is a C-CONTIGUOUS reshape view of the [n_kv, n_tokens] sel —
    per-stream columns are contiguous f16 blocks at nb[3] stride (nb[0]=2).
    The ms gather's contiguous per-column scan is layout-correct; the gate
    carries a defensive nb[0] check (non-contiguous layout => dense fallback).
  - **build-sycl binaries are STALE** vs b2f3b8b0d (llama-server mtime Dec 10
    04:30, llama-bench Dec 10 23:14 — both PREDATE the 02:51Z commit): the
    WI-0 census therefore runs on build-optime (stock + env-guarded optime
    patch = documented no-op; sha-stamped), NOT the stale binaries. Recorded
    because it revises the serving-lane stack-stamp assumption.
- **Tooling complete** (all bash -n clean; verdict parser SELFTEST-PASS):
  w4_build_optime.sh (running — census instrument build), w4_w0_census.sh
  (phase A SCHED_DEBUG graph census np1/2/4@8k + phase B optime op-budget
  split np2/4 × 8k/32k), w4_op_aggregate.py (class split: FA_KV / INDEXER /
  MOE / OTHER; decode-interval discrimination by FA s0ne[1]==1; WI-0(b) bar
  hint vs the frozen 6.25%/4% classes), w4_w2_campaign.sh (WI-2c: probe-gated
  A-B-A, C3 C4 C1 C2 order, all-arms-QUIET rule, aggregate abort floor, C3
  on_b2 determinism piggyback), w4_w2_verdict.py (frozen rules + selftest),
  w4_w12_session.sh (WI-2a firing census + WI-1/WI-2b in-graph optime A/B +
  dense cross-check; dense baseline reuse of WI-0 phase-B arms recorded w/
  the SPARSE_FA=0 bit-identical equivalence argument), w4_w3_det.sh (WI-3
  on-vs-on identity + off baseline), w4_deploy.sh (baseline-sha guard + apply
  + dual rebuild + ns=1 smoke firing check as the device preflight).
- **Consolidation decision (recorded)**: WI-1 and WI-2(b) share ONE instrument
  session (the in-graph optime A/B) — WI-1 frames the numbers as the CEILING,
  WI-2(b) as the in-graph inversion check; WI-0 phase-B dense arms double as
  the WI-2b dense baseline (SPARSE_FA=0 code path bit-identical stock + one
  dense cross-check arm per 8k cell on the W4 build). Rationale: same binary
  instrument, serialized-drain scale, ~40 min saved; both gate verdicts are
  still committed separately in order.
- **Build status**: build-optime compiling (started 08:03:46Z, configure RC=0;
  full SYCL build ~30-60 min class). Tree carries the optime patch (env-guarded
  no-op — stamped). Next on build completion: WI-0 census (phases A+B) =>
  WI-0 verdict commit => w4_deploy (W4 build) => WI-1/WI-2 session =>
  WI-2c campaign (probe-gated) => WI-3 => record + PR.

## D2 — 2026-12-11T08:4xZ build done + setvars trap caught live + WI-0 census launched

- **build-optime COMPLETE rc=0** (08:03:46Z → 08:39:10Z, 35 min; build 13003
  commit b2f3b8b0d + optime patch; server sha f7eff6453b2556c2). Census runs
  on THESE binaries (build-sycl's are stale vs b2f3b8b0d — D1 finding).
- **Window status probe (08:43Z)**: 5.31s = QUIET — the secured quiet window
  STILL HOLDS (neighbor-VM suspension intact). The 08:14Z readings (11.1/11.6s
  DEGRADED) were inflated by the lane's OWN 3-job icpx build — the
  attribute-sustained-host-load discipline paid off (the degraded reading was
  expected under my own CPU-heavy job; patience + evidence-logging, not
  steering). The window may close at any time — the WI-2c campaign is
  probe-gated and will acquire whatever genuine window exists, or DEFER rc=3.
- **setvars trap (discovered live, fixed, all four host scripts)**: launching
  the WI-0 census produced `BIN_DIR=bin64` in the start log — oneAPI
  `setvars.sh` EXPORTS `BIN_DIR=bin64` and CLOBBERS the variable AFTER the
  top-of-script `${BIN_DIR:-default}` read (the server path would have
  failed at runtime: `bin64/llama-server` relative). Two contaminated
  launches happened (first instance logged the clobbered value; a second
  briefly collided on the same OUT dir — killed by explicit PID, OUT
  discipline honored). Fix: capture-before (`W4_BIN_OVERRIDE="${BIN_DIR:-}"`
  pre-setvars) + reassign-after (`BIN_DIR="${W4_BIN_OVERRIDE:-default}"`
  post-setvars) in w4_w0_census.sh / w4_w2_campaign.sh / w4_w3_det.sh /
  w4_w12_session.sh; the BIN/BIN_W4/BIN_OPT names are safety-captured too
  (setvars clobber set not fully enumerated — treat oneAPI setvars as
  polluting conventional var names). Same class as the set -u trap: an
  environment hazard that silently falls through to wrong values.
- **WI-0 census LAUNCHED clean** (08:45:50Z, OUT=~/arc-infer-w4/w0-census3,
  start log shows the resolved BIN_DIR ✓): phase A (SCHED_DEBUG=2 graph census
  np1/2/4 @8k) + phase B (optime op-budget split np2/4 × 8k/32k), serialized
  ~25-35 min expected. The contaminated OUT dirs (w0-census, w0-census2) are
  left as host-side debris (not evidence; the record cites w0-census3 only).

## D3 — 2026-12-11T09:0xZ WI-0 verdict: GO — the kill-switch did not fire; the design's ns×C growth prediction is measured and confirmed

- Census complete 08:45:50-08:59:30Z (all arms rc=0, QUIET probes 5.31-5.47s,
  no siblings). Verdict + full evidence in README §WI-0-verdict; repo copy
  raw/w0-census/ (host full logs cited by path).
- **(a) GO**: TOP_K_MASK fires at T>1 in production (640-3360 dispatches/arm
  incl. T>1 dst shapes — the design's §2.2 UNVERIFIED note closed).
- **(b) GO**: FA_KV share np2@8k 4.00% -> np4@8k 6.50% -> np2@32k 12.19% —
  the frozen 6.25% bar is cleared by measured cells; the ns×C growth the
  GO-MARGINAL class required IS measured (monotonic); the ceiling prize
  (0.8x×share) ~5.2-9.8% at the feasible cells = the design's band analysis.
  Serialized-drain scale caveat: the per-op floor inflates many-call classes
  more than FA (10 calls/step) => measured shares are CONSERVATIVE.
  np4@32k arm DEGRADED (starvation at 4×32k serialized: per-slot tps
  7.87/0.30/0.48/0.30, 0 sustained conc intervals) — recorded, not used for
  the bar; the E2E campaign covers np4@32k at production scale.
  W5 side effect: the T>1 INDEXER class is 3.2-4.2% — does NOT cap the prize;
  the budget is dominated by SSM/hc OTHER (~56-62%) + MoE (~27-32%).
- **(c) design §2.1 HOLDS for the DOMINANT class**: the (1,ns) stream-split
  Q=[256,1,16,ns] composition is the bulk of concurrent FA calls (100% of
  np4@8k's) — the stream-gate relaxation targets exactly the production shape.
  **NEW finding**: a (T,1) single-stream composition also occurs (mixed
  ubatches, 20 calls/arm at np2 cells) — stays DENSE under the T-gate (design
  §3.2 as written); firing-contract REVISED to "~100% of (1,ns)-composition
  concurrent steps" (WI-2(a) quantifies the realized fraction).
- Method limitations recorded: SCHED_DEBUG=2 server dump EMPTY (the server's
  common log callback filters DEBUG; the W0/W2 method worked on llama-bench
  which doesn't install it) — the op-level census substitutes as the
  graph-class stamp; K/V/mask shapes remain source-derived + WI-2(a)-verified
  (the one-shot shape-diag build skipped to protect the window timeline —
  the cover is recorded in README §WI-0(c)).
- Aggregator schema discovery (v1->v3, annotate-never-rewrite): s0 names carry
  spaces ("Qcur-3 (view) (permuted)") — v1's \S+ missed every FA line; the
  interval rule needed total-tokens=ne[1]*ne[3] (the (1,ns) class has ne[1]=1
  — v2's ne[1]==1 rule mislabeled it solo); QSA names are
  blk.N.indexer.{k,q}_proj (not index_[kq]_proj). The as-run aggregate.txt
  files keep the v1 output; aggregate_v3.txt are the corrected derived copies.
- **Next**: w4_deploy (apply the staged patch + dual rebuild + ns=1 smoke) =>
  WI-1/WI-2(b) session (W4 optime arms at the clean-baseline cells) => WI-2(c)
  campaign hunter (probe-gated; the window was QUIET through the census and
  read 6.26s MARGINAL at 08:58 — degrading or stochastic dip; the hunter
  acquires whatever genuine window exists or DEFERs rc=3) => WI-3 => PR.

## D4 — 2026-12-11T09:1xZ W4 deploy done + smoke incident (bench-call artifact, gate CORRECT) + session launched

- **w4_deploy COMPLETE** (09:02-09:06Z): baseline sha guard passed (tree
  fattn-sparse.cpp = b01c6a0fba8424ab = the .orig baseline), knob patch
  applied (first attempt caught a diff-header issue — the orig/new filenames
  made git apply target a nonexistent path; regenerated with a/ b/ labels,
  zero waste), fattn-sparse.cpp replaced (sha 4b01cea1a31ec646), dual rebuild
  rc=0. Tree now carries BOTH patches (optime env-guarded no-op + W4) — the
  W4 build (build-sycl) and the W4+optime build (build-optime) share the tree;
  stamped in every stack.
- **Smoke incident (annotate-never-rewrite)**: the deploy's ns=1 smoke
  (`llama-bench -p 0 -n 8` then `-p 8064 -n 4`) recorded SMOKE-FAIL (0
  [FA-SPARSE] lines) — DIAGNOSIS: an invocation artifact, NOT a regression.
  Evidence: (1) the STOCK build-optime binary (the same code the census ran,
  which fired 150 lines server-side at 08:46Z) ALSO reads 0 lines on the
  bench invocation — W4 is behaviorally neutral there; (2) the bench's
  context sizing lands below the 5120-cell engagement floor => the gate
  CORRECTLY rejects (n_kv_max=n_sel hint => n_kv_g=2560 => 2×2560=5120 floor;
  a 2048-class KV dimension fails it by design); (3) `-c` is not a llama-bench
  flag on this tree (rc=1 usage dump) — the bench context auto-sizes;
  (4) the W4 build reads the new knob (GGML_SYCL_SPARSE_FA_T: 0 logged) and
  both libs carry the W4 strings (verified: GGML_SYCL_SPARSE_FA_T + FA-SPARSE
  present in both libggml-sycl.so builds). The PROPER ns=1 firing check is
  server-based (the census pattern) = the session's phase-1 arm (WI-2a firing
  census), which is the first-decode verification protocol's instrument.
  The bench-vs-server firing difference is recorded as a method note (the
  serving lane's SPARSE_FA cells were always server-based — consistent).
- **WI-1/WI-2 session LAUNCHED** (09:10:37Z, OUT=~/arc-infer-w4/w12-session,
  CELLS="np2_8k np4_8k np2_32k" — np4_32k skipped: the serialized instrument
  degraded at 4×32k in WI-0; the E2E campaign covers it at production scale):
  phase 1 = WI-2(a) firing census (np2@8k server, SPARSE_FA=1 T=1 DEBUG=1 —
  expect [FA-SPARSE] ns=2 lines on concurrent steps + ns=1 solo-tail lines +
  per-stream finite [~2048,2051] no-overflow); phase 2 = W4 optime arms per
  cell (WI-1 ceiling + WI-2b in-graph inversion check vs the WI-0 dense
  baselines 3.545/6.631/12.558 ms/step) + dense xcheck arms on the 8k cells
  (the W4 build's SPARSE_FA=0 path vs the WI-0 stock baseline — binary
  equivalence spot-check).
- **Window trend (stamped for the campaign decision)**: probes 5.31 (08:43)
  -> 6.26 (08:58) -> 7.06/7.42 (09:07) — DEGRADING (MARGINAL band). The
  hunter will acquire QUIET only if the window recovers; else STABLE
  report-only at deadline or DEFER rc=3 (all pre-registered, all valid).
  UPDATE: the session arms then read 5.28-5.67s (QUIET) through 09:20 — the
  09:07 dip was stochastic/transient; the window is HOLDING.

## D5 — 2026-12-11T09:2xZ WI-2(a) PASS + WI-2(b) op-level positive at 32k (no F-EP2 inversion) + WI-1 ceiling landed; campaign launching

- Session complete 09:10:37-09:20:30Z (all arms rc=0, QUIET probes, no
  siblings). Full verdict tables in README §WI-1/WI-2(a)/(b); evidence
  raw/w12-session/ (host full logs cited by path).
- **WI-2(a) PASS — the structural win**: 150 [FA-SPARSE] ns=2 lines (~every
  (1,ns)-composition concurrent step x 10 QSA layers) vs the 40-line
  solo-tail-only OFF pattern (6.25% -> ~100% of the dominant class); per-stream
  finite [2048,2050]/[2049,2049] IN BAND; n_kv_max=2051 (the source-verified
  hint semantics confirmed in production); n_kv_g=2560; 0 overflow; ns=1
  solo-tail format unchanged. The firing empirically verifies the K/V/mask
  shape contract (the WI-0(c) cover's detection path, exercised cleanly).
- **WI-2(b) op-level positive at 32k**: FA_KV ms/step np2@32k 12.558 -> 4.517
  (**-64.0% — the gathered path WINS IN-GRAPH; the F-EP2 inversion did NOT
  occur at the op level**); np4@8k 6.631 -> 6.698 (+0.6% NEUTRAL); np2@8k
  3.545 -> 4.348 (+22.6% LOSS — the C0-pattern overhead-exposed-at-marginal-
  saving cell the design predicted, R-W3). Binary equivalence verified
  (W4-build dense xcheck vs WI-0 stock: +0.2%/+0.4% — the 32k win is ~160x
  the equivalence band). FA ops/step stays 10 on the W4 arms (the gather runs
  inside the FA op dispatch — the no-graph-change contract, production-
  verified). Thin-sample caveat stamped (decode_conc n=16/7/4 at census
  scale; the -64% is beyond plausible variance at n=4).
- **WI-1 ceiling landed (ceiling framing only)**: np2@32k ~8.0 ms/step saving
  (~8% of the serialized step budget); E2E translation explicitly NOT assumed
  — WI-2(c) decides the product number.
- **WI-2(c) campaign LAUNCHING** (~09:25Z, OUT=~/arc-infer-w4/w2-campaign,
  frozen rules: probe-gated QUIET<=6.2 x2 @120s, 120-min box -> STABLE<=12s
  report-only or DEFER rc=3; C3 C4 C1 C2 order; A-B-A OFF=SPARSE_FA0+T0 vs
  ON=SPARSE_FA1+T1; W0-class tg-control anchor preflight; all-arms-QUIET
  stricter rule + replacement-sample protocol; AGGREGATE abort floor 5 t/s;
  C3 on_b2 determinism piggyback; n_predict=128 serving-lane-comparable).
  The window read QUIET through the session — acquisition is plausible; if
  the neighbor-VM suspension lifts mid-campaign, the per-arm stamps catch it
  and the verdict demotes/DEFERs per the frozen rules.

## D6 — 2026-12-11T10:0xZ WI-2(c) VERDICT-GRADE POSITIVE — C3 +13.44% / C4 +18.75% at 32k, neutral at 8k; WI-3 launched

- Campaign complete 09:25:07-09:58:51Z: QUIET acquisition at 09:28:18Z
  (window_class_trigger=QUIET), ALL 13 arms QUIET (5.27-5.74s — zero
  violators, zero replacement-samples needed), control anchor tg128=44.63
  HEALTHY (inside the true-quiet band 44.02-44.97), drift <=1.3%, abort=0,
  rc=0. Verdict parser (frozen rules + SELFTEST-PASS) computed the cell
  verdicts + the rollup; evidence raw/w2-campaign/ (host full logs by path).
- **VERDICT: C3 (np2@32k) +13.44% and C4 (np4@32k) +18.75% VERDICT-GRADE
  POSITIVE; C1 (np2@8k) -3.07% and C2 (np4@8k) -0.74% VERDICT-GRADE NEUTRAL
  (inside the frozen 5% band).** The design's conditional-win zone materialized
  exactly as pre-registered; the ctx-conditional serving answer (§7(c)
  decision class) is measured: W4 ON for long-ctx, OFF harmless at short-ctx.
- **Determinism in-campaign**: tokens_sha IDENTICAL across every arm
  (e1fa852d239a86bf) — including the C3 on_b2 piggyback (second ON session:
  22.671 vs 22.422 t/s, sha identical) — the same-config repetition identity
  holds at the campaign cell; on-vs-off sha MATCHED in all four cells (the
  W1 §3.5 near-tie class did not materialize at n_predict=128 — recorded as
  measured; the formal match-rate gate is WI-3's dedicated session).
- **Cross-lane attribution**: serving-lane C3/C4 (path bulk-inert) +0.67/+0.77%
  vs this lane's C3/C4 (W4 firing on every (1,ns) step) +13.44/+18.75% — the
  delta is attributable to the W4 firing (ns=1 path bit-identical code).
- **Per-slot note**: the win concentrates in the compute-dominant slot; the
  serving lane's C4 starvation pattern (OFF arms 2.46/0.85/1.26/12.45) is
  RESOLVED in the ON arm (fast slot 2.46 -> 15.61 t/s). Aggregate convention
  = the frozen verdict basis; per-slot spread stamped as scheduling noise.
- **Conversion-band ledger (honest)**: the measured E2E EXCEEDS the design's
  conservative low-single-digit 32k band — the serialized-scale op instrument
  over-stated the dense baseline relative to production (the ~8% op-level
  ceiling was a serialized-budget fraction). Recorded as measured > predicted,
  mechanism-as-designed; the design's band stands as the pre-data statement
  (no post-hoc band editing — the supersession is stated explicitly).
- **WI-3 session LAUNCHED** (10:00:43Z, OUT=~/arc-infer-w4/w3-det): np2@8k
  (the W4 path fires on CONCURRENT steps — the script was fixed from np1
  mid-flight: np1 would never exercise the W4 path; annotate-never-rewrite),
  2 ON sessions (repetition identity) + 1 OFF session (baseline + match-rate),
  n_predict=64, DEBUG=1 ON sessions (firing evidence per session).
- **WI-4**: the adoption hold is in effect — GGML_SYCL_SPARSE_FA_T ships
  default OFF (merge-before-adoption); the default flips only on a sustained
  verdict-grade positive + the user/parent adoption decision (the morning
  brief is the first ratification point).

## D7 — 2026-12-11T10:1xZ WI-3 PASS + WI-4 hold recorded — LANE COMPLETE, PR opened

- **WI-3 session** (10:00:43-10:04:59Z, OUT=~/arc-infer-w4/w3-det,
  repo raw/w3-det/): np2@8k, n_predict=64, all probes QUIET (5.30-5.71).
  Script fix mid-flight (annotate-never-rewrite): the determinism sessions
  must be MULTI-STREAM (np2) — np1 would never fire the W4 path (the path
  fires on CONCURRENT steps); the script was parameterized NP=2 + the server
  ctx scaled (NP×8192) before launch.
- **Result — PASS**: on_s1 == on_s2 == off_s1 == deeed9481c86d0ea (3/3
  sessions identical) + the campaign piggyback (C3 on_b == on_b2,
  e1fa852d239a86bf) = **4/4 identical across two geometries**. The ON
  sessions' [FA-SPARSE] excerpts (ns=2, finite=[2048,2050]) confirm the W4
  path FIRED inside the identity sessions — the determinism contract was
  tested on the new code, not the old path. On-vs-off 100% match at the
  tested scales (the W1 §3.5 near-tie caveat stays pre-registered as a
  standing caveat — recorded as measured, not as a permanent guarantee).
- **ns=1 backward compat**: PASS (structural: the ns=1 branch is the original
  body — diff review; empirical: xcheck binary equivalence +0.2/+0.4%, census
  pattern reproduction of the serving lane's 40-line signature, OFF-arm sha
  consistency).
- **Cross-lane sha note (method)**: the serving lane's arms carry
  e5f40967a8ea44f6 vs this lane's e1fa852d239a86bf — binary-generation gap
  (their Dec-10 stale build vs this lane's b2f3b8b0d+W4). The WI-3 contract
  is per-build-state; it holds 4/4 within this lane's build state. The
  cross-lane comparison is INCONCLUSIVE-by-tree-gap, not a regression signal.
- **WI-4**: recorded (not taken by this lane) — the knob ships default OFF;
  the flip conditions are pre-registered (sustained verdict-grade positive +
  user/parent adoption; the morning brief is the first ratification point).
  The recommendation material (ctx-conditional serving profile: ON long-ctx /
  OFF-or-ON short-ctx, MIN_RATIO keeps sub-5120-cell dense by construction)
  is in the README + PR description for the parent/user.
- **LANE COMPLETE**: all five gates executed in order with committed verdicts
  (WI-0 GO, WI-1 ceiling, WI-2(a) PASS + (b) positive + (c) VERDICT-GRADE
  POSITIVE, WI-3 PASS, WI-4 hold). Record complete (README + IMPL-LOG +
  raw/ ×4 + patch/). PR #82 opened (not merged — the parent verifies+merges): http://gitea-host:3000/admin/arc-infer/pulls/82
  Host end-state: no orphaned procs (all sessions stopped by the scripts'
  stop_pid), builds left in place for the parent's verification, scripts in
  ~/arc-infer-campaign/, evidence in ~/arc-infer-w4/.