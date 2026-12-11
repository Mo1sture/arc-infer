# DECISION RULES — quality-axis imatrix checkpoint-retry (PRE-REGISTERED 2026-12-11, committed BEFORE any new host compute)

Branch `quality-axis/imatrix-retry`. These rules bind the lane; deviations are
recorded, not silent. D-numbers are cited by every downstream stamp.

## D1 — Resume point + coverage target

- Resume point: the preserved checkpoint `~/models/converter/t2/imatrix_t2.gguf`
  (sha 4b11d51e…, 389,436,512 B, chunk_count=10) — READ-ONLY input; the retry
  writes its own rolling file `t2r/imatrix_t2r.gguf` + `.at_N` snapshots.
- Exact C0 = max dense-tensor `.counts` value in the checkpoint (census, D9
  instrument), measured BEFORE the resume launch and committed.
- Seam model (source-derived, round-to-nearest save trigger): the `.at_10`
  snapshot = 9 complete windows (corpus 2-10) + p0 tokens of corpus window 11,
  p0 = C0 − 9×2048, expected band [1024, 1280).
- **Resume offset S = 12** (first window AFTER the seam window). Seam policy:
  window 11 stays partial (p0 tokens), never reprocessed → no double-count;
  the partial is a recorded coverage gap. Window 1 stays excluded (reproducible
  spin pathology, merged-record scope). Window 0 not in the checkpoint (sunk
  attempt-1) → final target = windows 2-82 minus seam/skip imperfections ≈
  81/83 = 97.6% nominal; the verdict quotes the MEASURED C_final, never the
  nominal number.
- Contradiction branches (pre-registered): census C0 outside the seam band →
  re-derive S = (first window after the measured frontier) + record deviation;
  census shows the checkpoint structurally unusable (GGUF parse fail / counts
  inconsistent) → from-scratch fallback `--chunk 2` (81 windows, +~1.2h, same
  nominal coverage) — recorded.

## D2 — Accumulation parameters (per leg)

`llama-imatrix -m t2r/full-q8.gguf -f imatrix_corpus.txt -o t2r/imatrix_t2r.gguf
--in-file <current-file> --chunk <S_leg> --chunks -1 -c 2048 -b 512 -ub 256
-t 3 -ngl 0 --no-ppl --save-frequency 1 --output-frequency 1`

- Corpus sha256 verified at every launch (56f1b8cc088c771ccb4f099b75c344feb101
  2084c0583a8ae83624786edf2ff9); model = re-converted full Q8_0 (D4).
- Launch-verification lines (parser dry-run against the attempt-2 log formats
  BEFORE launch, D12): "loading imatrix from '<file>'", "removing initial N
  chunks (M tokens)", "computing over 71 chunks, n_ctx=2048, batch_size=512,
  n_seq=1" (S=12 leg). Any missing line = misconfiguration → fix before trusting.
- Save-freq 1 = per-window-crossing saves (rolling + `.at_N` together);
  keep-latest-3 snapshot pruning by the watchdog (logged deletions).

## D3 — Spin-pathology handling = WATCHED-CONTINUATION-WALK

- Watchdog: 60 s loop sampling /proc/PID/task/*/stat utime deltas over 30 s
  windows + `.at_N` mtimes + log size + df/swap/load/rss (watch log).
- SPIN candidate := (max task utime Δ ≥ 2500 ticks/30 s) AND (every other task
  Δ ≤ 100 ticks) AND (no `.at_N` mtime change ≥ 40 min) AND (no log growth).
  Declaration := 2 consecutive candidate samples 60 s apart. Thresholds chosen
  from the recorded healthy/spin distributions (healthy: workers burst ≥17% ≈
  ≥500 ticks/30 s; spin: workers +0/+14/+0/+0); false-positive cost = one window
  of reprocessing (bounded, seam-recorded), false-negative cost = hours of spin.
- Kill ceremony (explicit PIDs only, NEVER pkill -f; bracket pgrep
  `[l]lama-imatrix` to resolve; wrapper PIDs first, alive-check after):
  1. census latest `.at_N` → C1; k_i = floor((C1 − C_leg_start)/2048)
     (SELF-REFERENTIAL per leg: C_leg_start = census of the file this leg
     loaded — no cross-leg contiguity assumption);
  2. spinning window = R_i + k_i (source-derived: with save-freq 1 the latest
     save is the in-progress window's ~50% crossing, so k_i full windows are
     captured and window R_i+k_i is half-captured);
  3. write walk.N.log (position, C0/C_leg/C1, thread samples, timestamps,
     kill PIDs, prune log) + commit;
  4. relaunch `--chunk (R_i + k_i + 1) --in-file <latest .at_N>` (skip the
     in-progress window → seam, recorded; no double-count);
  5. prune `.at_N` older than latest 3.
- Walk cap: **≥ 4 walk events → stop-and-use-partial** at the then-current
  coverage (D5) — further walks mean the corpus positions are systematically
  hostile and the honest outcome class applies.
- Every walk event is committed as evidence (walk.N.log + record stamp).

## D4 — Re-conversion + verification

- Same pinned tree (0570c9701) + conv-venv (py3.14.4, torch 2.15.0+cpu /
  transformers 5.27.0 — reused as-is, no reinstalls), `--outtype q8_0`, FULL
  single-file (no --no-ple/--ple-only), output `t2r/full-q8.gguf`.
- Disk guard ≥ 62G free pre-check (measured 107G at lane start).
- Verify: size ∈ [56e9, 64e9] B (driver sanity) + 912 tensors (header check) +
  metadata diff vs t2/t2_header_info.txt (recorded). Byte-size IDENTITY vs the
  original 59,979,714,944 B = determinism evidence → the checkpoint's stats
  provenance is valid against the re-converted file (recorded either way);
  size differs → record + proceed (the imatrix is valid for the file it was
  computed on; the partial's provenance caveat is stamped).

## D5 — Stop rules (all stop rules feed the honest partial outcome)

- (a) natural completion: rc=0 + final geometry/pass evidence → success;
- (b) walk cap (D3: ≥4 events) → stop-and-use-partial at latest save;
- (c) outer bound: no completion by imatrix-phase start + 14 h →
  stop-and-use-partial at the next `.at_N` boundary (kill → use latest save;
  with save-freq 1 any moment is ≤1 window from a save);
- (d) disk: df < 20G during the imatrix phase → stop-and-use-partial (saves
  are small; a trigger means co-tenant drift — no deletions authorized, D7);
- (e) process death/crash → relaunch from the latest save with the D3 formula
  (max 2 unplanned relaunches per leg, then stop-and-use-partial);
- ANY partial stop PROCEEDS to quantize+gates+S5 at the reached coverage —
  the valid-outcome provision; the verdict scopes to measured coverage (D8).

## D6 — Checkpoint cadence (repo + host)

- Repo: commit+push at skeleton / rules / census-C0 / convert-verified /
  imatrix-launch / each walk event / each leg relaunch / imatrix-complete+
  final-census / quantize+gates / S5 / verdict+finalization / PR.
- Host: markers t2r/{conv_full,imatrix_resume,quant-chain,s5}.*.done|fail +
  walk.N.log + logs/watch_*.log (60 s df/swap/load/rss samples) — the lane
  survives session loss via markers (merged-run orchestrator pattern).

## D7 — Disk guard + no emergency lever

- Pre-registered trajectory in README.md (peak ≈ 28.5G free at Q1; guards:
  convert ≥62G pre-check, Q1 ≥24G driver guard kept, imatrix phase <20G → stop).
- NO emergency-lever authorization this run (the merged run's VAL-duplicate
  lever is spent; measured headroom suffices). A real pinch → stop-and-use-
  partial + record + ask; deletions of shared state need fresh ratification.
- dfwatch: 60 s samples into logs/watch_*.log during every write phase.

## D8 — Verdict-close criteria (pre-registered interpretation bands)

- S5 protocol = tier-1/merged-identical: fixture ppl_sample.txt sha bb6b5357…
  (runtime-verified), 2×512 chunks, `-c 512 -b 512 -fa off`,
  `-ot per_layer_token_embd=CPU`, `-ngl 0` CPU arms, eval_harness ppl + compare
  (tol 0.02 = same-artifact parity gate; the cross-artifact delta is interpreted
  here per the tier-1 §8 / merged-record precedent — a FAIL compare verdict IS
  the quality finding). Arms: T2R (new pair part-1) + UD control (same window).
  VRAM window gate + bounded per-arm retry (3) carried from the merged driver.
- UD-control validity: 1.1028-1.1039 class (merged-run reproduction band);
  outside → window/protocol note + arm re-run before any verdict.
- Δ' := (PPL_T2R − PPL_UD) / PPL_UD. **Bands**:
  - Δ' ≤ +3.0% → **CLOSED-YES** (high-coverage imatrix materially closes the
    +12.2% no-imatrix delta);
  - +3.0% < Δ' ≤ +8.0% → **PARTIAL-CLOSE** (bounded improvement; coverage-
    scoped verdict, residual attributed);
  - Δ' > +8.0% → **CLOSED-STRUCTURAL** (coverage REFUTED as the limiter —
    decisive negative answer: residual = source-chain requant loss + type-mix
    non-identity, the merged record's attributions (2)/(3); this CLOSES the
    reopen question, distinct from the 12.3% run's open state);
  - **INCONCLUSIVE** only if: stop-and-use-partial below 50% measured coverage,
    or S5 arms fail beyond the bounded retries, or the UD control is invalid.
- Secondary metrics (recorded, not gating): cross-chunk spread vs 0.0400 (12.3%
  T2) / 0.087 (tier-1 no-imatrix) / 0.0006-0.0011 (UD); per-chunk PPLs; the
  uniformity signal (spread halving) replication at higher coverage.
- Anchors: tier-1 1.2379 (cross-window, +12.2% prior); 12.3% T2 1.2448
  same-window Δ+12.76% (merged); UD same-window 1.1039 (merged) / 1.1028-1.1032
  (recorded refs).
- Every verdict stamp carries: measured C_final coverage (+ window ledger:
  complete / seam-partial / skipped), the D6 partial-corpus caveat as scoped,
  and the blk.40 outcome (D9).

## D9 — VALIDITY-FLOOR verification (census instrument + blk.40 question)

- Instrument: retry/scripts/imatrix_census.py — GGUF header/counts reader
  (stdlib struct; pattern from gguf_model_info.py) reporting: KV
  (imatrix.chunk_count/chunk_size/datasets), per-tensor counts (dense token
  counts; expert per-expert counts), blk.40.{ffn_gate,ffn_up,ffn_down}_exps
  routed-expert census, partial-data percentages. Dry-run against the
  checkpoint BEFORE the resume launch (C0 measurement = D1 input).
- blk.40 prediction (source+probe-log derived): counts 0/absent at ANY coverage
  (NextN structural exclusion — "unused tensor ... -- ignoring" at model load).
  Outcomes: (a) confirmed → record the mechanism correction (coverage-floor
  claim → structural exclusion; t2fix override load-bearing at all coverages);
  (b) refuted (counts > 0) → the coverage-floor mechanism was real →
  types_parity.txt (no override) becomes viable at high coverage (D10).
- Census outputs committed as evidence (census_c0.*, census_final.*).

## D10 — Quantize type-file decision (census-decided, no bail gamble)

- Post-final-census, BEFORE Q1: blk.40 unrouted (expected) →
  `types_parity_t2fix.txt` (3/123 expert tensors at Q2_K; deviation recorded,
  merged-run precedent); blk.40 routed → `types_parity.txt` (full IQ2 family,
  zero deviations).
- Q1: df ≥ 24G guard; rc=0 + Q1v 912-tensor header verify required; the
  imatrix-completeness guard bailing = a census miss → stop-and-record (the
  type-file choice was census-made; no speculative second cycle).

## D11 — Host discipline (CPU-saturating lane)

- Owns host CPU until lane end; board verified clear at start (bracket-pattern
  ps: `[l]lama-imatrix|[l]lama-server|[s]parse_fa|[k]nob_ab|[f]ep2|[w]4_|[c]c1plus|[n]inja`);
  re-checked at every launch (sibling mesh discipline, stamped sibling_active).
- Explicit PIDs only (bracket pgrep; wrapper-first kill order; alive-check);
  NEVER pkill -f remotely.
- Detached launches: `timeout 25 ssh ... 'setsid nohup ./x.sh >log 2>&1
  </dev/null &'` + verify in a SEPARATE ssh call; no orphaned procs at lane
  end + cleanup recipe recorded in the finalization stamp.
- oneAPI setvars wrapped in `set +u`/`set -u` in every driver that sources it
  (quantize/S5 legs source setvars for the build-sycl binaries).
- Window/probe stamps: sha256-1GB probe at launch + S5 (informational; the
  lane's own load elevates probes by design — stamped consumed-by-lane).

## D12 — Parser discipline

- Leading-numeric regex for every parsed rate (sed 's/[^0-9.].*//'); df via
  `df -BG --output=avail | tr -dc '0-9'`; no ± tails into arithmetic.
- Parsers dry-run against the REAL log lines captured 2026-12-11
  (t2/imatrix_skip.attempt2-spin.log formats): pass line
  `0.07.03.420.206 I compute_imatrix: 421.88 seconds per pass - ETA 9 hours
  29.53 minutes`; geometry `computing over 81 chunks, n_ctx=2048,
  batch_size=512, n_seq=1`; skip line `removing initial 2 chunks (4096
  tokens)`; save warning `has partial data (96.09%)`. Dry-run evidence
  committed before launch.

---

# Pre-registration addendum 2026-12-11 ~19:15Z (D13) — fallback-toolchain control validation
# (pre-committed BEFORE any fallback outcome data exists; incident-driven)

D13 (fallback toolchain = stockpin-tree CPU-only build, Fallback-B'''): if the
remaining chain runs on build-cpu (same tree/commit 0570c9701, GGML_SYCL=OFF,
launched because the device wedge blocks every build-sycl binary — SYCL init
throws without a healthy L0 device state, verified 19:05-19:09Z):
  (a) BOTH S5 arms (T2R + UD control) re-measure on the SAME toolchain
      (internally consistent same-window delta — D9's control requirement is
      unchanged and now also serves as the toolchain-deviation validator);
  (b) control-class validation: if |UD_new − 1.1032| ≤ 2σ (0.0486) → the CPU
      build is numerically neutral for PPL → verdict stands with the deviation
      stamp (build config only); if OUTSIDE 2σ → verdict still reported, but
      CLOSED-YES additionally requires the control to validate (stricter), and
      the control-shift magnitude is stamped next to the delta;
  (c) the banked 50.0% partial (stockpin build-sycl produced) merges into the
      CPU-build continuation via the GGUF imatrix format — the load-compat
      probe (imatrix --in-file at_42 reaching "computing over") must pass
      BEFORE the continuation starts; a merge-format failure → Fallback-C.
  (d) resume timing: the decision point is NOT a fixed clock — it fires as
      soon as build-cpu is probed-good AND the device is still blocked
      (each idle hour costs coverage; an early resume still fits the D5c
      outer bound at 30% spin rate; the outer bound itself is NOT amended).
