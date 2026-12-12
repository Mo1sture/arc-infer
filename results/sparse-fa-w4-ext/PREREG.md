# W4-EXT PRE-REGISTRATION (frozen BEFORE campaign data — decision rules)

Committed before any A/B rate data arrives (pre-registration ceremony).
Parent tripwires defer to these rules. Amendments after data require an
annotate-in-place addendum (never a rewrite).

## 1. Phase order + save points

1. skeleton commit (record dir, scripts) — DONE at D0
2. frontier math (FRONTIER-MATH.md) — committed pre-sweep
3. this pre-registration — committed pre-sweep
4. frontier sweep (w4ext_frontier.sh) -> frontier map of record
   - PIT-CHECK 1: cell selection recomputed from frontier_index.csv by the
     verdict parser (script, not eyeballs); map committed before campaign.
5. A/B campaign (w4ext_campaign.sh) on selected cells
   - PIT-CHECK 2 (instrument validation, C_cont cell): zero-config 32k np2
     delta must land near #82 C3's +13.44% band (within noise, >= +5%);
     grossly off (< +5%) => instrument suspect => diagnose BEFORE spending
     big cells (knob plumbing, env capture, prompt geometry).
   - PIT-CHECK 3 (per cell, post-census): cen_treat census FIRED gate
     (ns=$NP lines >= 50) evaluated before that cell's rate arms are
     counted; INERT => cell verdict capped MECHANISM-INERT (rate arms still
     run + recorded).
6. verdict + record + PR (not self-merged)

## 2. Frontier classes (sweep)

- FEASIBLE: rc_load=0 + /health 200 + mini-gen rc=0 (concurrent decode
  EXECUTES at the geometry — the wedge-class lesson: alive != executing).
- INFEASIBLE: load failure (mode recorded from server.log tail — the honest
  product answer "what the engine can serve").
- DEGRADED: load ok but mini-gen fails — wedge-suspect class, investigated
  before reuse.
- UNTESTED: deadline/partial — honest, never laundered.

## 3. Campaign cell selection (priority, pre-registered)

Selection input: frontier_index.csv FEASIBLE cells only. Execution order:

| prio | cell | geometry | purpose |
|---|---|---|---|
| P0 | C_cont | 32k x 2 | instrument validation vs #82 C3 (+13.44% band) + determinism piggyback (on_b2) |
| P1 | C_ext1 | 64k x 2 | primary extension cell (focus band 64k-140k) |
| P2 | C_ext2 | 140k x 2 | headline cell (kernel FIRES at 140k per W1; only if F140_2 FEASIBLE) |
| P3 | C_stack | np8 at largest feasible np8 total (else np4@64k) | np8+/higher-concurrency stacking on the +8.6% batch-capacity finding |
| P4 | C_int | 96k x 2 | interpolation (only if F96_2 FEASIBLE) |

Time-pressure rule: a cell runs iff estimated_time <= 0.9 x remaining_time_to_HARD_STOP,
where estimated_time = 5 arms x (prefill_tokens / 500 tok/s + 90 s)
(prefill rate class measured on this box: #82 C3/C4 walls imply ~500-570
tok/s aggregate). Dropped cells are stamped DEFERRED-TIME (honest partial;
the record states which cells ran and which did not). Drop order = reverse
priority (P4 first). Cross-cell aggregate comparisons (stacking ledger) are
REPORT-ONLY directional (different prefill loads) — stamped as such.

## 4. Per-cell arm plan (pre-registered)

1. cen_treat: TREAT zero-config + GGML_SYCL_SPARSE_FA_DEBUG=1, n_predict=16,
   full-ctx prompt -> census gate: [FA-SPARSE] lines with ns=$NP >= 50
   = FIRED (np2 expectation ~150 = 15 steps x 10 layers, #89 A1 pattern);
   0 = INERT; else PARTIAL (recorded).
2. cen_ctrl: CTRL (GGML_SYCL_SPARSE_FA=0) + DEBUG=1, n_predict=8, full-ctx
   prompt -> gate SILENT: fa_total == 0 (#90 Z2 pattern).
3. off_a1 / on_b / off_a2: rate arms, n_predict=128, DEBUG unset (clean
   timing), A-B-A. TREAT = zero-config (both sparse knobs UNSET, FEP2=0);
   CTRL = GGML_SYCL_SPARSE_FA=0 explicit. Env exported INSIDE the launcher;
   per-arm /proc/PID/environ capture proves the effective knob state
   (the missing-export trap).
4. on_b2 piggyback on C_cont only (determinism identity n>=2, #82 WI-3).
5. Power watcher: 1 Hz sysfs energy1 (card) + energy2 (pkg) sampling during
   every arm; tok/J = total predicted tokens / delta(pkg energy, J) over the
   arm wall — REPORT-ONLY (does not gate).

## 5. Verdict gates (frozen pre-data)

VERDICT-GRADE for a cell requires ALL of:
- (i) EVERY rate arm post-probe QUIET (<= 6.2s; ZERO MARGINAL tolerance —
  the user-set stricter rule);
- (ii) drift = |off_a1 - off_a2| / mean(A) x 100 <= 10%;
- (iii) W0 control anchor tg128 >= 34.9 t/s (healthy class; quiet class
  42-44; the anchor carries the SAME metric class as the campaign — tg-rate
  anchor for the tg-rate gate);
- (iv) census FIRED on cen_treat + SILENT on cen_ctrl (mechanism verified
  at the cell's geometry);
- (v) rc_load=0 AND rc_client=0 on every arm.

Delta classes on AGGREGATE t/s (the frozen verdict basis, #82 precedent):
- VERDICT-GRADE-POSITIVE: delta >= +5%
- VERDICT-GRADE-NEUTRAL: -5% < delta < +5% (the frozen neutral band)
- VERDICT-GRADE-NEGATIVE: delta <= -5% (resolvable-loss class — recorded
  honestly; closes the extension question in that cell's direction)
- delta = (on_b - mean(off_a1, off_a2)) / mean(off_a1, off_a2) x 100

Violator protocol: a violating arm re-runs ONCE (label _r2 suffix); the
replacement sample is used ONLY if its own post-probe is QUIET-class; a
standing violation => the cell is DEFER-stamped (never laundered).

Determinism: tokens_sha identity across off_a1/on_b/off_a2 within a cell =
W3 identity holds at that cell; mismatch => recorded + cell determinism
class stamped (noisy-gate caveat, #82 WI-3 precedent — does not void the
rate verdict alone).

rc semantics (campaign): 0 = campaign ran (>=1 cell with verdict-grade
inputs; per-cell classes in the verdict output; PARTIAL marker if time-dropped
cells remain) | 2 = preflight/control failure (device/protocol) | 3 = DEFER
(no QUIET window by deadline AND no stable probe by the stable deadline, OR
standing violators across ALL cells) | 4 = WEDGE-ABORT (device dead).

## 6. Window discipline (standing, per the skill)

- Acquisition: sha256-1GB probe every POLL_S=120s until 2 consecutive
  <= 6.2s (QUIET); WAIT_MINUTES deadline -> best STABLE window (<= 12.0s,
  class stamped STABLE-REPORT-ONLY, verdicts capped REPORT-ONLY) or DEFER
  rc=3. Honest, never laundered.
- Probe before/after EVERY arm; per-arm class-POST stamps = campaign truth
  (acquisition stamps != campaign truth; mid-campaign decay is recurring).
- Sibling mesh: bracket patterns [i]matrix|[c]onvert_hf|[l]lama-|[s]parse_fa
  |[f]ep2_e2e|[f]ep2_knob|[k]nob_ab|[w]4_ before every arm + probe burst,
  self-exclusion (driver pid + own recorded server pids); stamp
  sibling_active=yes/no per arm. Overlap recorded, not auto-voiding.
- Batch abort floors AGGREGATE-based (D7 lesson): abort remaining arms iff
  a completed arm's AGGREGATE t/s < 5 (device stall); per-slot floors NOT
  used (healthy concurrent readings legitimately have per-slot < 5).
- Per-cell outer bound: 2x estimated arm time, min 30 min (CELL_BOUND_MIN).
- HARD_STOP epoch (default 2026-12-12T13:00:00Z): arms START only before
  it; in-flight arms complete; PARTIAL stamp (the record must be readable
  cold by the 05:50 PST morning-brief checkpoint).
- Wedge guard: D-state process + frozen server log + never-healthy for
  minutes -> abort fail-fast rc=4. TIMEOUT-class wedge: NO unbind/bind
  stacking (guest recovery futile — D-state holds the device fd); recommend
  host-side QEMU power cycle in the report.

## 7. Honest conversion band + stacking ledger (pre-data statement)

- Hypothesis under test: the KV-bound share grows with ctx (#82 WI-0(b):
  FA_KV 4.00/6.50/12.19% at np2@8k / np4@8k / np2@32k; the ns x C growth
  prediction was confirmed monotonic) -> at 64k-140k the share plausibly
  reaches the 20-50% class and the W4 win MAY EXCEED #82's +13-18% @32k band.
- Counter-hypothesis (W1, recorded): the indexer's own full-cache scoring
  pass is NOT removed by sparse attention — at 140k single-stream it
  dominated (sparse FA +2.2% only, inside drift). In the batch regime the
  indexer cost grows with ctx; whether the batch KV saving outruns it is
  EXACTLY what this lane measures. Both outcomes close the extension
  question honestly (positive = extend the anchor; neutral/negative =
  honest band / closed question).
- This lane extends the BATCH component ONLY: the single-stream ~45 t/s
  exit anchor is orthogonal (W1: decode is not KV-bound single-stream);
  no new exit-anchor claim from this lane alone. Stacking ledger: adds to
  #82's 32k batch wins (+13.44/+18.75%) + the batch-capacity +8.6% finding.
- No extrapolation beyond the frontier: measured cells only; the frontier
  map bounds the claim.

## 8. Provenance + OUT discipline

- Host working dir: ~/arc-infer-w4-ext/ (own tree — never a sibling's
  evidence tree). Fresh OUT per attempt: OUT-frontier-<n>, OUT-campaign-<n>;
  previous attempts archived/renamed, never clobbered; archived attempts
  cited in the record.
- Detached launches: setsid nohup ... >log 2>&1 </dev/null & with the launch
  ssh wrapped in timeout 25; verification in a SEPARATE ssh call.
- Raw evidence copied into the record's raw/ as the lane progresses (branch
  = source of truth; a lost session must be recoverable from git alone).
- CSV parsing: position-based with stable front fields (the #89/#90 schema
  quirk — a sibling column could contain comma-joined pids); tps numbers via
  leading-numeric extraction (the +/- dev tail breaks arithmetic).
