# Quality-axis imatrix CHECKPOINT-RETRY — resume the 12.3% partial toward closure of the +12.76% verdict

Status: **IN PROGRESS** (branch `quality-axis/imatrix-retry`, worktree
`~/arc-infer-wt/quality-axis-imatrix-retry`; host jobs under
`~/models/converter/t2r/` on gpu-host; extends the MERGED record at
`results/converter-quality-axis/README.md` — append-only, merged history untouched).

## Mandate

The merged quality-axis record (PR #67) closed its run with the +12.76% same-window
PPL delta **NOT closed at 12.3% corpus coverage** (verdict left OPEN at partial
imatrix coverage; user decision #3 of the 2026-12-10T16:1xZ interview accepted the
partial as an honest record and pre-approved a checkpoint retry as the later option).
This lane resumes imatrix accumulation from the saved checkpoint to a higher-coverage
target, requantizes + re-gates + re-measures PPL, and either CLOSES the verdict at the
coverage actually reached or records an honest INCONCLUSIVE (the task's valid-outcome
provision, inherited from the original mandate).

## Ground truth established BEFORE any new compute (record reading + source verification)

### (a) TRUE coverage state — reconciling the 12.3% vs 97.6% references

The merged record references both numbers; they are NOT in conflict once the attempt
structure is reconstructed:

- **Attempt-1** (2026-12-10 10:26Z): full 83-window run from scratch. Window 0 =
  389.34 s (fast class); window 1 = the reproducible single-thread-spin pathology
  (ground 2:49:44 uncompleted; killed 13:16:20Z by the pre-registered pit check).
- **Attempt-2** (13:16:26Z): skip-restart `--chunk 2` → target windows 2..82 =
  **81/83 = 97.6%** — this was the TARGET, runtime-verified ("removing initial 2
  chunks (4096 tokens)" + "computing over 81 chunks").
- Attempt-2 **died at the SECOND spin position (~window 12)** — stop-and-use-partial
  15:47:11Z (rules v3.3 band (3) EXECUTED). The preserved rolling imatrix was
  cmp-byte-identical to the `.at_10` save (389,436,512 B; KV self-describes
  `imatrix.chunk_count=10, imatrix.chunk_size=2048`) — **the 10-chunk checkpoint**.
- **The merged +12.76% verdict used the 10-chunk partial (12.3%)**: Q1 attempt-1
  bailed on it (blk.40 imatrix-completeness guard), Q1 attempt-2 passed with the
  `types_parity_t2fix.txt` Q2_K override, and the whole gate+S5 chain ran on it.
  The 97.6% figure is attempt-2's design target, never accumulated coverage.
- **Checkpoint identity**: `~/models/converter/t2/imatrix_t2.gguf`, sha256
  `4b11d51e8e5fdbfa2e382b0f939f7e01a64eee57adaa1705506637ea73598df9` (re-verified
  on host 2026-12-11T12:1xZ), 389,436,512 B, mtime Dec 10 14:25 = the `.at_10`
  save time. The `.at_5`/`.at_10` snapshots were deleted post-chain (ledger); the
  rolling file IS the checkpoint and is the resume point.
- Coverage arithmetic correction (source-derived, to be confirmed by census — D9):
  the save trigger uses `rows_to_chunks = (n + chunk_size/2) / chunk_size`
  (ROUND-TO-NEAREST, imatrix.cpp:556), so the `.at_10` snapshot fired at the first
  microbatch crossing the round-to-nearest band — i.e. it contains 9 COMPLETE
  windows (corpus 2-10) + p0 tokens of window 11 with p0 = C0 − 9×2048 ∈ [1024,
  1280), NOT a clean 10×2048 = 20,480 tokens. The merged record's "12.3%"
  (10/81) is therefore a ~0.1-1.2pp overstatement of true token coverage
  (9.06-9.6 windows ≈ 11.2-11.9% of the 81-window target); the exact C0 is
  measured by census before resume (D1) and the verdict scopes to the MEASURED
  number, not the estimate.

### (b) The pipeline (unchanged shape, retry-scoped)

1. Re-convert the FULL Q8_0 intermediate (the original `t2/full-q8.gguf`,
   59,979,714,944 B, was deleted post-chain per the merged ledger) — same pinned
   tree (0570c9701) + conv-venv (py3.14.4, torch-CPU/transformers, reused as-is),
   `--outtype q8_0`, no `--no-ple/--ple-only`, output to the FRESH `t2r/` dir.
2. Resume imatrix accumulation from the checkpoint (`--in-file` + `--chunk`,
   semantics verified in source — see (c)) with a per-window save cadence and a
   spin-pathology walk (D2/D3).
3. Census the final imatrix (exact per-tensor counts; blk.40 verification — D9).
4. Quantize (type-file choice census-decided — D10) → split (`val_split_ple.py`)
   → gates (gate#1 `gguf_validate.py` + gate#2 `vet_dispatch_coverage.py` against
   the staged optime rate rows) → S5 PPL (T2R arm + UD same-window control,
   tier-1-identical protocol) → verdict per the pre-registered bands (D8).

### (c) Resume-lever semantics — VERIFIED against the pinned source (b12992-1-g0570c9701)

The merged record left `--in-file partial.gguf --chunk N` as "verify semantics
before use". Verified 2026-12-11 in `~/llama.cpp_stockpin/tools/imatrix/imatrix.cpp`
(line cites are to that tree):

- **`--chunk N`** (i_chunk): erases the first N×n_ctx tokens post-tokenization
  (imatrix.cpp:1440-1446, log line "removing initial N chunks (M tokens)"); guard
  requires (N+2)×n_ctx < token count. Attempt-2 runtime-verified it.
- **`--in-file F`** (common/arg.cpp:1814-1824, imatrix example only): loaded by
  main() BEFORE corpus processing (imatrix.cpp:1875-1882 loop over
  `params.in_files` → `load_imatrix`).
- **Merge semantics are exact for GGUF-format files**: `load_imatrix` GGUF path
  (imatrix.cpp:1094-1130) — "GGUF format: raw sums and counts, accumulate
  directly": `values[j] += entry.sums[j]`, `counts[j] += entry.counts[j]`,
  activations merged likewise; size mismatches are hard errors. The checkpoint is
  GGUF format (v3, 2532 stats tensors per the SPIN_NOTE), so resume accumulation
  is a statistically exact weighted-sum merge — no normalization loss.
- **chunk_count KV semantics**: `m_last_chunk = rows_to_chunks(max_count, 2048)`
  where max_count is over ALL per-tensor counts; dense tensors accrue
  `ggml_nrows(src1)/n_mat` per batch = one row per token processed, so
  `imatrix.chunk_count = round(total_tokens/2048)` — a token-consumption counter,
  NOT a window-index. Expert-tensor counts (per-expert routed rows, 256 experts /
  top-8 / ffn 512 per the model header) stay far below the dense total and never
  dominate the max.
- **Per-tensor counts are PERSISTED** in the GGUF (`<name>.counts` F32 tensors,
  imatrix.cpp:966-985) → the coverage frontier of any saved imatrix is MEASURED
  exactly, killing the "unit↔window mapping uncertainty" that made the merged run
  reject the continuation-walk. The census tool (retry/scripts/imatrix_census.py)
  is the instrument.
- **Save cadence**: `(m_last_chunk % freq)/chunk_step == 0` fires on round-to-
  nearest crossings (imatrix.cpp:675-683, 744-752); snapshot naming `<out>.at_N`
  (imatrix.cpp:880-883). With `--save-frequency 1 --output-frequency 1` a save
  fires at EVERY window's ~50% crossing → the frontier is never more than one
  window stale → walk-restart offsets become exact (D3) and stop-and-use-partial
  is available at any moment from the latest `.at_N`.
- **Post-load `m_last_chunk`** is recomputed from the loaded counts
  (imatrix.cpp:1144-1154) → resume legs continue the chunk numbering (saves land
  at `.at_11`, `.at_12`, ... on top of the checkpoint's 10).

### (d) Spin-pathology class (the hazard this lane must survive)

Reproducible single-thread-spin at specific corpus positions: window 1 (3
processes: probe + attempt-1 + the 12-09 probe) and ~window 12 (attempt-2).
Signature (SPIN_NOTE.txt + README execution notes): main thread ~95-100% CPU
user-space pinned on one core, ALL worker threads futex-sleeping (+0/+14/+0/+0
ticks per 30 s), zero saves/IO/pass-lines, 26× non-proportional vs the same-size
window-0 input; load ~1 (vs 2.5-3 healthy). NOT co-tenant (steady all day), NOT
corpus-content verdict (host-budget pathology class; upstream-note candidate).
This lane's handling = the watched-continuation-walk (D3): per-thread utime-delta
watchdog, 2-consecutive-sample declaration, explicit-PID kill, census the latest
save, relaunch skipping the in-progress window (seam recorded), capped at 4 walk
events before stop-and-use-partial.

### (e) VALIDITY-FLOOR finding — mechanism correction candidate (census-pending)

The merged record's Q1-attempt-1 analysis attributed blk.40's missing imatrix to
"never routed in windows 2-11 ... 12.3% coverage is a VALIDITY floor". The probe
log (t2/imatrix_probe.log, model-load phase, BEFORE any chunk processed) shows
the imatrix tool marking **every blk.40 tensor "unused tensor ... -- ignoring"**
(attn_q/k/v, all three ffn_*_exps, indexer.*, hc_*): blk.40 is the NextN/MTP layer
(`qwen4exp.nextn_predict_layers = 1`; 41 blocks = blk.0-40 trunk+MTP) and the
imatrix computation graph excludes it STRUCTURALLY — coverage-independent.
Prediction (D9): at 97% coverage blk.40 expert counts remain 0/absent → the
`t2fix` Q2_K override stays load-bearing at ANY coverage and the merged record's
"coverage floor" mechanism is corrected to "structural NextN exclusion" (append-only
amendment candidate; the override decision itself stands either way). The census
decides; both branches are pre-registered.

## Host state at lane start (2026-12-11T12:1xZ, measured)

- df: 107G free (501G vol, 78% used) — above every pre-registered guard (D7).
- No arc-infer processes running (bracket-pattern ps; board clear per the brief —
  W4-impl merged #82, quiet-suite done; this lane owns the host CPU).
- Checkpoint intact (sha re-verified); corpus intact (479,105 B, sha
  56f1b8cc… verified by drivers at launch); HF source intact (106G, 33 shards);
  conv-venv py3.14.4 intact; tools staged under t2/tools/ (version-aligned to the
  merged branch — reused); optime rate rows present (agg_UD/VAL.csv).
- Prior artifacts NOT touched: ~/models/converter/{imatrix_probe.fail,.log,
  run_imatrix.out,.sh} (Dec-9 probe era) and t2/ (merged-run evidence + checkpoint
  + T2 split pair) — all read-only inputs; this lane writes only t2r/.
- Window/probe stamp: sha256-1GB probe stamped at launch + S5 (informational —
  CPU arms are window-robust; the lane's own -t 3 load will elevate probes by
  design: the CPU-saturating lane CONSUMES quiet windows; a later GPU lane gets
  the host back at lane end — stamped for the record per the brief).

## Disk ledger (pre-registered trajectory; live df watched every 60 s in write phases)

| event | free after (projected) | note |
|---|---|---|
| lane start (measured) | 107G | no emergency-lever authorization needed or exercised (D7) |
| re-convert full-q8.gguf | ~51G | −55.9 GiB (59,979,714,944 B class); guard ≥62G pre-check PASSED at 107G |
| imatrix resume saves | ~49.5G | keep-latest-3 `.at_N` + rolling ≈ 1.5 GiB steady (watchdog prunes, logged) |
| Q1 quantize output | ~28.5G at peak | +21.0 GiB beside the 55.9 GiB input; driver guard ≥24G — headroom ~4.5G, NO deviation expected |
| Q2 delete full-q8 | ~84G | +55.9 GiB back |
| Q3 split pair | ~63G | +21.0 GiB (T2R artifact identity) |
| post-S5 delete full-quant | ~84G | end-state df ~84G; t2r/ persistent ≈ 22G |

## Plan of stages (markers under host t2r/; every stage idempotent-per-marker)

| stage | script | marker | status |
|---|---|---|---|
| C0 census of checkpoint + blk.40 baseline | scripts/imatrix_census.py | evidence/census_c0.* | PENDING |
| re-convert full Q8_0 + verify | scripts/run_convert_t2r.sh | conv_full.done | PENDING |
| imatrix resume + walk loop | scripts/run_imatrix_resume.sh | imatrix_resume.done | PENDING |
| final census + coverage ledger | scripts/imatrix_census.py | evidence/census_final.* | PENDING |
| quantize (census-decided type-file) + split + gates | scripts/run_quantize_t2r.sh | q*.done | PENDING |
| S5 PPL (T2R + UD same-window) | scripts/run_s5_t2r.sh | s5.done | PENDING |
| verdict per D8 bands + record finalization | (this file + main README append) | — | PENDING |

## Results (fill as stages complete)

### C0 census — MEASURED 2026-12-11T12:2xZ (evidence/c0: evidence/evidence_c0.json)

- Checkpoint exact state: **C0 = 19,456 tokens** (max dense count; source tensor
  blk.0.hc_attn_down_inject.weight; dense spread [19200, 19456]; expert max single
  14,023) = **9 complete windows (corpus 2-10) + 1,024 tokens of window 11 = an
  exact 50% seam** — the D1 round-to-nearest band model confirmed EXACTLY
  (`seam_p0_if_9full = 1024, band_ok = True`; the `.at_10` save fired at the first
  microbatch entering the [9.5×2048, 10.5×2048) band). **S = 12 validated**;
  window 11 stays a recorded 50% partial (no double-count).
- KV: general.type=imatrix, chunk_count=10, chunk_size=2048,
  datasets=[imatrix_corpus.txt] ✓.
- **blk.40 baseline: ABSENT — 0 tensors in the file** (not zero-count entries:
  structurally excluded from m_stats at model load — the D9 prediction's baseline
  half; the final census tests whether coverage changes it).
- Expert routing at 12.3%: 238-256 of 256 experts routed per role in blk.0-39
  (lowest = blk.37 at 92.97%) — the merged record's "never routed" narrative
  applied ONLY to structural blk.40; blk.0-39 expert coverage was never the gap.
- True coverage of the merged verdict's artifact, restated exactly: 19,456/169,984
  = **11.45% of the corpus** (9.5 windows), vs the record's estimated "12.3%"
  (10/81) — the correction is stamped here (append-only; merged record untouched).

### Lane launch — 2026-12-11T12:26Z

- chain_t2r.sh detached (timeout-25 + setsid nohup + separate-call verify):
  convert (pid 117948 verified running, n_tensors=912/60.0G self-report matching
  the original conversion, ~70-85 MB/s) → orchestrator auto-chains on success.
- Sibling check at launch: board clear (no measurement-lane procs; the W4-impl
  campaign closed with PR #82). df 106-107G. Window probe: lane is CPU-saturating
  by design — probes during the lane read elevated = consumed-by-lane (stamped).
- C0 census + parser dry-run (D12: pass-rate/geometry/skip/df parsers ALL PASS
  against the real attempt-2 log lines) completed BEFORE launch; census u64-dims
  fix committed (first dry-run desynced on u32 — the two proven parsers in this
  tree read dims as u64; fixed + guards added).
- Convert PASS 12:44:26Z: **59,979,714,944 B == byte-identical size to the
  original** (D4 determinism → the checkpoint's stats provenance is valid
  against this file), 912 tensors, metadata IDENTICAL to the merged-run header.
- Leg 1 launch verified 12:44:29Z (all D2 lines: "loading imatrix from
  '<checkpoint>'" / "removing initial 12 chunks (24576 tokens)" / "computing
  over 71 chunks, n_ctx=2048"; orchestrator load-census C_leg_start=19,456
  agrees with the independent C0 measurement).
- **Window 12 — the known pathology position — PASSED** (12:50:31Z): `.at_11`
  save fired; pass line **384.20 s** (fast class; ETA 7h34m → ~20:25Z projected);
  live-save census arithmetic EXACT (C = 21,504 = 19,456 + 2,048; chunk_count
  KV = 11; blk.40 still absent). The window-12 spin in attempt-2 was therefore
  STOCHASTIC at that position, not deterministic — the walk machinery stays
  armed (D3) but the corpus positions are not uniformly hostile.
- Tail watcher live 12:48:00Z (chain_t2r_tail.sh pid 123207: waits
  imatrix_resume.done → quantize → S5 — the post-imatrix chain is
  session-loss-proof).
- **SPIN-SKIP EVENT — window 16 (13:51:40Z), leg 1 → leg 2**: the third observed
  pathology position. Full evidence + timeline + intervention rationale:
  `evidence/spin-skip-window16.md`. Summary: 41 min on window 16 (6.3× class),
  main R/wchan=0 at 80-81% of one core + all workers futex-frozen (+0/+0 ticks);
  the orchestrator's own detector logged 3 samples and MISSED on the registered
  83% rate margin (2407-2430 vs 2490-2492 — documented); manual explicit-PID
  kill (TERM ignored — class behavior) → the pre-registered D5e crash path
  executed the restart 100% mechanically: `crash-relaunch 1/2 from at_14
  (C1=27,648, k=4) → LEG 2 --chunk 17` (verified: removing-17-chunks/34816-tokens
  + computing-over-66-chunks lines). Window 16 = full spin-SKIP (0% — zero
  disk-visible tokens; not a seam). Coverage projection: 162,816 tokens =
  **95.78% of corpus** if leg 2 completes clean. Pathology tally: 3 of ~17
  positions ≈ 18% stochastic recurrence (window 12 passed clean at 384.20 s
  this run — positions are not deterministically hostile).
- **SPIN-SKIP #2 — corpus window 18 (14:28:14Z), leg 2 → leg 3**: full evidence
  `evidence/spin-skip-window18.md`. 3 consecutive confirming polls (main
  78-80.5% R/wchan=0 + workers 0/0 frozen), window at 4.7× class at eligibility
  → manual explicit-PID kill (TERM worked this time, rc=-15) → D5e crash path:
  `crash-relaunch 1/2 from at_15 (C1=29696, k=1) → LEG 3 --chunk 19` (verified:
  38912-tokens-removed / 64-chunk geometry; child 168883 healthy). Window 18 =
  full skip (0%). Coverage projection 160,768 = **94.58%**. This-run skip rate
  2/7 positions ≈ 29% (above the historical ~12% — outer-bound risk real;
  amendment v2 compresses kill latency to ~10-15 min/spin: decisive in-poll
  30 s×2 signature + no-progress ≥8 min replaces the 2-poll wait — see the
  evidence file §Design findings, incl. the inert-D5e-cap documentation).
- **SPIN-SKIP #3 — corpus window 24 (15:16:55Z), leg 3 → leg 4**: FIRST kill
  under amendment v2 (decisive in-poll signature → kill within poll). Evidence:
  `evidence/spin-skip-window24.md`. Signature observed 15:06 (ineligible:
  no-progress 4.5 < 8 min) + 15:15 (eligible: 14.9 min) → kill 15:16:34 →
  D5e: `crash-relaunch 1/2 from at_20 (C1=39936, k=5) → LEG 4 --chunk 25`
  (verified: 51200-tokens-removed / 58-chunk geometry). Window 24 = full skip.
  Coverage projection 158,720 = **93.37%**. This-run skip tally 3/10 = 30% —
  ETA at that rate ~01:30Z (inside the 02:44Z outer bound BECAUSE of v2's
  ~15-min/skip latency vs v1's ~30-40). Signature specificity 3/3 spins vs
  0 healthy-poll occurrences (workers ≥14% active in every healthy sample).
- **SPIN-SKIP #4 — corpus window 30 (16:01:37Z), leg 4 → leg 5**: evidence
  `evidence/spin-skip-window30.md`. Amendment-v2 kill at eligibility (signature
  15:51 observation / 16:00 eligibility, no-progress 11.2 min) → D5e
  `crash-relaunch 1/2 from at_25 (C1=50176, k=5) → LEG 5 --chunk 31` (verified
  52-chunk geometry). Coverage projection 156,672 = **92.16%**. Tally 4/13 =
  31%; ETA ~00:35Z inside the bound with ~2h margin; detection latency 11 min
  (v2 working as designed); signature specificity 4/4 vs 0 healthy polls.
- **SPIN-SKIP #5 — corpus window 34 (16:32:44Z), leg 5 → leg 6**: evidence
  `evidence/spin-skip-window34.md`. Kill at eligibility (3rd decisive
  observation; 11.0 min no-progress) → D5e `crash-relaunch 1/2 from at_28
  (C1=56320, k=3) → LEG 6 --chunk 35` (verified 48-chunk geometry). Projection
  154,624 = **90.96%**. Tally 5/16 = 31%; spacing ~1 per 4-5 windows; ETA
  ~00:25Z inside bound. **Position-parity observation**: all 5 this-run spin
  positions EVEN (+ historical w12; only w1 odd) — 6/7 even, upstream-note
  material, not actionable here (parity-skip would halve coverage).
- **SPIN-SKIP #6 — corpus window 43 (17:35:03Z), leg 6 → leg 7**: evidence
  `evidence/spin-skip-window43.md`. First-observation eligibility (9.0-min
  detection latency, best of run) → D5e `crash-relaunch 1/2 from at_36
  (C1=72704, k=8) → LEG 7 --chunk 44` (verified 39-chunk geometry). Projection
  152,576 = **89.76%**; mid-run bank 72,704 tokens (42.8%) at 17:35Z. Tally
  6/21 = 29%; ETA ~00:25Z (2.3h margin). **Parity observation RETIRED** (w43
  odd — small-sample artifact; no action was ever taken on it).
- **SPIN-SKIP #7 — corpus window 49 (18:19:46Z), leg 7 → leg 8**: evidence
  `evidence/spin-skip-window49.md`. First-observation eligibility → D5e
  `crash-relaunch 1/2 from at_41 (C1=82944, k=5) → LEG 8 --chunk 50` (verified
  33-chunk geometry). Bank 82,944 (48.8%); projection 150,528 = **88.55%**;
  tally 7/24 = 29%; ETA ~00:20Z.
- **SPIN-SKIP #8 — corpus window 51 (18:37:18Z), leg 8 → leg 9**: addendum to
  `evidence/spin-skip-window49.md`. Ineligible-observation + eligibility polls
  (18:27/18:34) → kill → D5e `crash-relaunch 1/2 from at_42 (C1=84992, k=1) →
  LEG 9 --chunk 52` (verified 31-chunk geometry). Bank **50.0%** (halfway);
  projection 148,480 = **87.35%**; tally 8/27 = 30%; spacing tightened to ~2
  windows — ETA ~00:20-01:10Z band, outer bound arbitrates honestly if worse.
- **CRASH #1 — leg 9 SYCL abort (~18:45:30Z), environmental**: evidence
  `evidence/crash-1-leg9-sycl-abort.md`. The F-EP2 **r5 sibling lane arrived**
  (llama-server -ngl 99 UD model :8205 + icpx builds ~95%×2) AFTER this lane's
  dispatch; its GPU activity broke the build-sycl binary's SYCL context-health
  query at `-ngl 0` (merged-record incident class) → ggml_abort rc=-6 at window
  52. Orchestrator D5e recovered automatically: `crash-relaunch 1/2 from at_42
  (k=0) → LEG 10 --chunk 53` (w52 = crash-SKIP, formula-consistent). Bank
  unchanged 84,992 (50.0%); projection 146,432 = **86.14%**; loss tally 9/29.
  Mesh discipline: sibling_active=yes stamped from here (overlap recorded, no
  auto-void, no yield — this lane holds the CPU per its brief); crash-recurrence
  contingency documented (env-isolation via orchestrator restart, or outer-bound
  arbitration) — NOT exercised.
- **HOST INCIDENT — GPU wedge → D-state recovery hangs → LANE PAUSED at the
  50.0% bank (18:45-19:07Z)**: FULL record `evidence/incident-gpu-wedge-20261211.md`.
  Summary: the r5 sibling lane's GPU activity + this lane's leg-9 crash chain-wedged
  the xe device (~18:49 dmesg: job timeout → "declared wedged") → all platform
  enumerations fail → the -ngl arg handler kills every new child at parse time →
  a 32s/cycle CRASH LOOP (legs 11-29) that skipped 19 windows (w53-71, loop
  artifacts) before the 18:57:57 explicit-PID pause (0 procs confirmed). The
  recorded unbind/bind recovery: unbind applied (device detached) but its
  teardown HUNG in D-state behind the r5 server's own D-state dma_fence_wait
  (one deadlock chain; the bind attempt hung too — 4 D-state procs). GPU-free
  execution probes ALL fail (SYCL init throws without a healthy/absent-clean L0
  state — the -ngl-0 lane was never actually GPU-free on this binary family).
  llama-quantize WORKS (pure-CPU path) → the fallback finalize path is viable.
  Bank: 84,992 tokens (50.0%, 42 windows) quantize-ready; full-q8 intact;
  state.json s_leg=72 (loop artifacts — reset to 53 on resume). Decision
  framework pre-committed in the evidence file: recovery watch (~10-min polls) →
  on recovery: resume with s_leg reset + a stall-based crash-loop guard patch;
  decision point ~01:00Z → Fallback-B' (quantize-at-50% + alt-tree CPU S5, all
  deviations stamped) or Fallback-C (honest blocked record, verdict stays OPEN).
  Escalation: host power cycle is the user-level unlock if still wedged at lane end.
- final census / coverage ledger: TBD
- blk.40 verification outcome: TBD
- gates: TBD
- PPL table + delta verdict (D8 bands) + coverage scope: TBD

## Evidence index

- `DECISION-RULES.md` — the pre-registered D1-D12 rules (committed BEFORE any new host compute)
- `evidence/` — census outputs, walk-event logs, final coverage ledger (added as produced)
- `scripts/` — retry drivers (committed with the rules; host copies md5-verified at deploy)
- upstream record: `results/converter-quality-axis/README.md` (merged; append-only at lane end)

### Resume on the fallback toolchain (2026-12-11 19:44-19:48Z) — incident recovery executed

- 19:40:08Z build-cpu complete (stockpin tree 0570c9701, GGML_SYCL=OFF — same
  commit as the merged-run toolchain, build-config-only deviation; 4 targets).
- D13(c) gates ALL PASS (19:44Z): merge-compat probe (banked at_42 loads in the
  CPU build + `--chunk 53` semantics verified: "removing initial 53 chunks
  (108544 tokens)" + model loads — qwen4 tokenizer present by tree identity);
  quantize dry-run 880 ms with the real bank + t2fix type-file; perplexity
  binary self-reports `build 12993, commit 0570c9701`.
- 19:47:57Z state surgery (resume_surgery.py): s_leg 72→53 — windows 53-71 were
  skipped by the 32s-cycle arg-parse crash loop (environment failure, never
  processed; NOT legitimate skips); bank reloaded at at_42 (C1=84,992 = 50.0%);
  stall guard armed. First surgery attempt aborted safely on an over-strict
  assert (c_leg is not a state key — bank truth is c_leg_start + file); fixed
  and re-run clean.
- Housekeeping found during resume: the chain-launched tail instance (123205/7,
  spawned ~12:44 by chain_t2r.sh itself) had SURVIVED the 18:57 pause kill (it
  was not in the kill list built from a truncated ps view) — killed explicitly;
  the T2R_BIN-env'd tail (427061/3) retained. Single tail confirmed.
- 19:48:02Z LEG 31 launched: `--chunk 53 --in-file at_42`, child 427771 on
  build-cpu/llama-imatrix, df=49G; model-load RSS ramp verified at +30 s.
- Toolchain deviation stamp (D13): remainder of the chain (imatrix continuation,
  quantize, split, gates, S5 both arms) runs on build-cpu; the banked 50.0%
  partial is build-sycl output merged via the GGUF imatrix format (probe-
  verified); S5 UD-control re-measurement on the same toolchain doubles as the
  control-class validator (D13(b)).
- Projection: 30 windows (w53..w82) × ~6.5 min + ~30% spin-skip rate ≈ 4.5-5 h
  → completion ~00:30-01:30Z, inside the unamended D5c outer bound (02:44Z).
  Bound-stop at 02:44Z would still land ~85%+ coverage (honest scoped verdict).

### Host restart recovery + guard false-stop + Path-B resume (2026-12-11 20:11-20:18Z)

- **20:11Z host restart** (abrupt — the prev-boot journal ends at 20:10:32 with
  no shutdown sequence: hypervisor-level reset or panic-without-flush; cause
  UNVERIFIED from inside the guest). Side effects, all in the lane's favour:
  the D-state hangs (r5 server + my unbind/bind writers) cleared, and the
  wedged device RECOVERED — renderD128 back, enumeration probe passes
  (B50 16303 MiB, 15999 free at 20:14Z). The restart is the definitive wedge
  reset (better than the hung unbind/bind path).
- Bank at_42 + surgery state survived on disk; lane procs died with the host.
- 20:14Z restart attempt #1 (direct orchestrator from a bare ssh shell): legs
  32-34 crashed **rc=127 ×3** — the build-sycl llama-imatrix links the oneAPI
  runtime and launch_t2r_imatrix.sh sources setvars; my direct restart
  bypassed the launcher (OPERATOR ERROR, not environment). The stall guard
  did its job: 3 consecutive fast no-progress relaunches → partial-stop at
  at_42 (50.0%) + .done marker 20:15:57 (vs the incident's 19-window loop —
  the guard earned its place).
- 20:16Z decision (Path B): the guard trip was a fixable operator-error false
  stop, the board is clear post-restart (sibling-check: none), the device is
  healthy, and restart math fits the unamended bound even at a 50% skip rate
  (30 windows ≈ 3.3-5.5 h vs 6.4 h remaining). Executed: tail killed BEFORE
  it could fire quantize off the premature marker (race-safe ordering),
  marker removed, surgery #2 (s_leg 55→53 — w53/w54 were env-crash skips,
  never processed), orchestrator restarted **via the proven launcher**
  (setvars) + fresh tail (drivers self-source setvars — audit confirmed).
- 20:17:19Z LEG 35 `--chunk 53` from at_42; child 5533 on **build-sycl**
  (exact merged-protocol toolchain — D13 fallback withdrawn post-restart);
  Dl state = model load; rc=127 count in the new log: 0; df=48G.
- Projection unchanged: completion ~00:30-01:30Z inside the 02:44Z bound;
  bound-stop remains the honest backstop at whatever coverage is reached.

### Progress stamp — 2026-12-11 23:56Z (post-restart accumulation)

- Bank: at_59, C1 = 119,808 = **70.5%** of 169,984 (started this leg
  sequence at at_42/50.0%).
- Windows processed since the 19:48Z build-cpu resume + 20:17Z build-sycl
  restart: w53,55,56,58,60,61,62,63,64,65,66,68,69,70,71,72,73 = 17.
- Spin-skips since restart: w54, w57, w59, w67 = 4 (evidence files each;
  rate 4/21 = 19% — in line with the 29% historical rate).
- Leg-37/38/39 sequence healthy: workers active 10-14% per 20s sample,
  main 24-31% (spin signature = main ≥78% pinned + workers frozen + no
  progress ≥8 min — detected and killed per D5e-amendment-v2 each time).
- Host notes: 9 GB RAM box — slow windows (10-15 min) track page-cache
  state (main-thread D-state during compute = I/O wait); load ~2.4 on
  3 vCPUs is this lane (board otherwise clear post-restart).
- Projection: remaining w74..w82 = 9 windows; at the observed rate ≈
  7-8 processed → final ≈ 77-79% coverage by ~02:00Z, inside the
  unamended 02:44Z bound; bound-stop at ≥50% remains verdict-eligible.

### FINAL VERDICT — 2026-12-12 02:50Z: CLOSED-STRUCTURAL @ 80.12% coverage

The question the merged record left open ("does the +12.2%-class converter
quality delta close with higher-coverage imatrix?") is **answered: NO —
closed as STRUCTURAL**, at 6.7× the coverage the merged verdict was scoped
to. Full chain completed naturally (no bound-stop needed):

- **Imatrix**: mode=complete 01:14:04Z, C_final=136,192 tokens = **80.12%**
  of the corpus (natural completion, rc=0; both final windows clean).
- **Requantize**: Q1 rc=0 02:37:31Z (wall 4360 s, output 22,534,164,768 B),
  Q1v PASS 912 tensors; type file = census-decided `types_parity_t2fix.txt`
  (D10); imatrix = `imatrix_t2r_final.gguf` (the 80.12% bank).
- **Split**: `Qwen4-35B-A3B-CONV-T2R-IQ2_XXS-00001-of-00002.gguf`
  (11,013,906,720 B) + `...-00002-of-00002.gguf` (11,520,258,240 B).
- **Gates**: gate1 (gguf_validate) 19/19 pass, valid=True; gate2
  (vet_dispatch_coverage, optime rates) **PASS-CONDITIONAL, GAP=0,
  GAP-RISK=0** — same tool+rates class as the merged run.
- **S5** (window_class=quiet, VRAM gate instant, both arms PASS
  attempt-1): PPL T2R = **1.2424 ± 0.04942** vs UD control = **1.1039 ±
  0.02467** → Δ' same-window = **+12.55%**. UD control matches the merged
  same-window UD reference (1.1039) exactly — control class validated.
- **D8 band verdict** (verdict_calc, pre-registered rules): Δ' > +8.0% and
  coverage ≥ 50% → **CLOSED-STRUCTURAL** (coverage refuted as limiter).
  Evidence: `evidence/verdict_d8_final.json`.
- **Delta trajectory** (the closure argument): +12.2% (tier-1 no-imatrix,
  cross-window) → +12.76% (merged, 12.3%/11.45% coverage, same-window) →
  **+12.55%** (this retry, 80.12% coverage, same-window) = **−0.21 pp
  change = noise**. 6.7× coverage moved the delta by less than its own
  measurement noise → the delta is structural (type-selection / converter
  artifact class), not an imatrix-coverage artifact. The merged verdict's
  "NOT closed at 12.3%" is now closed: NOT closed BY coverage, at any
  coverage the corpus can reach.
- **Validity-floor verification at higher coverage** (mission requirement):
  blk40=false in the 80.12% census → blk.40 experts STILL unrouted at 6.7×
  the coverage where the floor was first found → census decision
  `types_parity_t2fix.txt` → final-artifact histogram shows **Q2_K × 3**
  (blk.40's expert tensors) = the floor override is applied and the finding
  persists. The floor is a structural property of the corpus/routing, not a
  coverage shortfall.
- **Reading notes / corrections** (stamped, append-only):
  - `compare_t2r_vs_ud.json` status "FAIL" = the harness's generic 2%
    artifact-tolerance check — NOT the D8 band; do not misread.
  - That JSON's stamp `llama_cpp_pin: b12992-11-gb2f3b8b0d` (mainline HEAD)
    is a harness git-describe path bug (cosmetic): the entire final chain
    ran **stockpin tree 0570c9701 build-sycl** (verified: driver default
    BIN with no T2R_BIN on the tail env, quantize ps/q1.log paths). Numbers
    unaffected; verdict fully comparable to the merged anchors.
  - Bank provenance: the final bank (at_42..at_67) is 100% build-sycl
    produced — the build-cpu fallback era (19:48-20:11Z) saved no windows
    (w53 was mid-compute at the restart kill; leg 35 re-saved at_43 on
    build-sycl at 20:22:51Z). D13 fully withdrawn; no toolchain-deviation
    caveat applies to the verdict.
- **Final spin tally**: 12 skips total (7 pre-incident: w16,18,24,30,34,43,
  49; 5 post-restart: w54,57,59,67,80 — evidence file each). Post-restart
  rate 5/28 = 18% (below the 29% historical). Stall guard: armed after the
  incident, false-stopped once on the rc=127 operator error (documented),
  then correctly inert through 40 healthy legs.
- **Driver fix during finalization**: `run_quantize_t2r.sh` TYPES_FILE was
  missing the `/t2` segment (first tail fire at 01:17Z failed on it — the
  census decision itself was correct); fixed, re-fired 01:24:51Z, chain
  completed unattended thereafter.
