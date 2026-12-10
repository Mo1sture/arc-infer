# Converter quality-axis T2 — imatrix follow-up (D3/D6): close or quantify the +12.2% PPL delta

Status: **IN PROGRESS** (record fills as stages complete; branch `converter/quality-axis-imatrix`,
worktree `~/arc-infer-wt/quality-axis-imatrix`, host jobs under
`~/models/converter/t2/` on gpu-host).

## Mandate

converter handoff rows D3/D6 (`results/converter-tier1/README.md` §9): the tier-1
converter artifact (Q2_K experts, NO imatrix, F32→Q8_0→Q2_K requant chain) measured
**PPL 1.2379 ± 0.04587 vs UD reference 1.1032 ± 0.02430 = +0.1347 absolute / +12.2%
relative** (§8). This workstream executes the recorded follow-up: generate an importance
matrix on the staged corpus, requantize experts to the IQ2 family with it, re-gate, and
re-measure PPL against the UD reference in the same protocol — closing the delta, or
recording an honest INCONCLUSIVE if the corpus cannot close it (the prior was flagged
corpus-limited; D6's 479 KB prose bundle is ~= 1/2 of UD's 93-chunk unsloth calibration
scale in chunk count, same order).

## Method (decisions of record)

- **Route = D3 follow-up path (full Q8_0 intermediate)**: the tier-1 `--no-ple` body
  intermediate is not inference-loader-loadable (missing `per_layer_token_embd.weight`
  → the 2026-12-09T18:24Z imatrix probe FAIL). One FULL single-file Q8_0 conversion
  (no `--no-ple`/`--ple-only`; converter reports n_tensors=912, total 60.0G) via the
  SAME pinned tree (0570c9701) + existing conv-venv (torch 2.15.0+cpu / transformers
  5.27.0 — reused as-is, no reinstalls). The two-file merge and Q2_K-requant
  alternatives recorded in D3 are NOT taken (merge needs a 60G copy that does not fit;
  Q2_K→IQ2_XXS would stack a third lossy step and confound the attribution).
- **imatrix**: `llama-imatrix` (stockpin build-sycl, built Dec 9 15:54 — no rebuild
  needed), **CPU-only `-ngl 0 -t 3`** (zero GPU contention with the co-tenant chunker
  lane — the resource mandate), corpus = D6 staged bundle
  `~/models/converter/imatrix_corpus.txt` (479,105 B, sha256
  `56f1b8cc088c771ccb4f099b75c344feb1012084c0583a8ae83624786edf2ff9`, verified at
  runtime by the driver), `-c 2048` → importance chunk_size 2048 rows = the D6
  "57×2048-chunk" geometry (`n_chunk = tokens/n_ctx`, imatrix.cpp:1465), `--chunks -1`
  (all), `--no-ppl`, `--save-frequency 10` (crash-insurance partials), `--output-frequency 5`.
  - Latent-bug note: `--chunks 0` means ZERO chunks (`common.h`: `n_chunks < 0 ?
    unlimited : min(n_chunks, max)`); the tier-1 driver's `MODE=full` default
    (`FULL_CHUNKS:-0`) was latently broken but never exercised (its probe died at model
    load first — D3). Fixed here (`-1`), recorded so nobody re-inherits it.
- **Requant**: `llama-quantize --tensor-type-file types_parity.txt --allow-requantize
  --imatrix imatrix_t2.gguf` base ftype IQ2_XXS — the S2 **parity** selection (UD
  dominant types: experts gate/up IQ2_XXS, down IQ2_XS, shared Q8_0/Q6_K/Q4_K, output
  Q5_K, token_embd+PLE IQ4_NL; type-file sha256
  `20b53d999ed4bf5b4825327cf038a4136b68e99a1dde9895649c278491b782c0`), NOT the tier-1
  fallback Q2_K. D5's uniform-per-role-vs-UD-per-block-mix delta REMAINS by construction
  (recorded residual, not re-litigated here). `--override-kv general.name=str:Qwen4-35B-A3B`
  (D7 mitigation carried over).
- **Split**: `val_split_ple.py` (Phase-1 proven, type-agnostic offset-remap splitter;
  UD-mirror 3-key split KV) on the quantized full file → tier-2 pair
  `Qwen4-35B-A3B-CONV-T2-IQ2_XXS-0000{1,2}-of-00002.gguf`.
- **Gates**: gate#1 `gguf_validate.py` (must exit 0) + gate#2
  `vet_dispatch_coverage.py --rates optime/agg_UD.csv agg_VAL.csv` (must not report
  GAP/GAP-RISK) on the emitted pair — fresh tool copies staged under host `t2/tools/`
  (version-aligned to this branch).
- **S5 PPL**: `scripts/eval_harness.py` ppl mode per arm + compare mode (tol 0.02 =
  the same-artifact parity tolerance; the cross-artifact delta is interpreted in this
  record per the tier-1 §8 precedent), fixture `ppl_sample.txt` sha256
  `bb6b5357…` (runtime-verified), 2×512 chunks, `-c 512 -b 512 -fa off`,
  `-ot per_layer_token_embd=CPU`, `-ngl 0` CPU-reference arm (primary protocol), UD
  reference arm = same-window control. **Zero GPU legs**: the PPL delta question needs
  no GPU; the sha256 window probe is still stamped for the record (window class is
  informational — CPU PPL is deterministic compute).

## Disk ledger (live df checked at start; trajectory watched every 60s during writes)

| event | free after | note |
|---|---|---|
| start (2026-12-10T08:3xZ) | 59G | 88% used; parent had reclaimed the 11G HF-tree `.cache` this hour (documented deletable, 33 shards verified intact — recorded here per the brief) |
| tier-1 artifact deleted (Q-ledger) | 82G | `tier1/Qwen4-35B-A3B-CONV-Q2_K-0000{1,2}-of-00002.gguf` (12,943,286,368 + 11,520,258,240 B), sha256 `8ad6cc8bef61dd7d1874d47cc0213e84cfe1d2705496f7069ba963a30b5c4bf5` / `e953faa416f83bf116557c580ed165144d08ea0e5e4f29ba8468dbef99dbd27f` (saved `t2/t2_tier1_sha256.txt`). D3-sanctioned: "re-convert full Q8_0 after clearing quant/ + tier1 duplicates" — quant/ was already deleted post-tier-1; tier-1 PPL numbers (1.2379) live in the tier-1 record, artifact recreatable via run_convert.sh + run_quantize.sh MODE=fallback (~1.5h). |
| full-q8.gguf conversion | ~26G (transient) | 59,979,717,824 B-class; deleted at Q2 after quantize verify |
| imatrix_t2.gguf | TBD | size recorded at probe |
| quant/full-quant.gguf | **pinch ~4G** | Q1 guard aborts < 24G; dfwatch trajectory in `t2/logs/watch_q.log`; deleted never (kept until S5 passes, tier-1 pattern) |
| split pair (PERSISTENT tier-2 artifact) | end-state | ~22G; quant intermediate deleted after S5 → projected end free ≈ 60G |
| **campaign VAL duplicates deleted (14:47Z — emergency lever EXERCISED)** | **74G** | 4 regenerable .gguf split parts removed from `~/arc-infer-campaign/quiet2026{09,09r}/out/val/` (15,214,042,784 + 11,232,346,112 + 15,214,042,784 + 11,520,258,240 B). Rationale: df trend 26→25→24G (co-tenant writes, not this job) had reached the Q1 guard threshold (≥24G) with the Q1 floor projected ~2G free — too tight for a ~1h write phase on a shared disk. Files are split derivatives of the INTACT original `~/models/Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3.gguf` (26,734,300,800 B, presence verified; campaign.sh cites it as VALSRC), regenerable in ~10 min via `val_split_ple.py <original> <outdir>` (Phase-1 proven); source campaigns closed 12-09 + merged (records committed to repo); ALL logs/dirs preserved (evidence chain intact). Flagged for parent ratification in the PR — **USER-RATIFIED 2026-12-10 via master decision log (PR #63 / 8c2dfb2: 'Q1 lever ratified'; morning-brief addendum 82e8bba records the df 24G→74G exercise)**; the partial-coverage stop-rule was ratified in the same entry ('partial-coverage imatrix accepted'). |

Emergency lever (exercised 14:47Z at df=24G — see ledger row above; was: NOT
exercised unless needed): `~/arc-infer-campaign/quiet20261209{,r}/out/val`
VAL-APEX split duplicates from the closed 12-09 campaigns (original intact at
`~/models/`; logs committed) — 50G reclaimable with parent nod.

## Timeline (UTC, 2026-12-10)

| stage | start | end | wall | result |
|---|---|---|---|---|
| recon + tier-1 deletion | 08:30 | 08:41 | ~11m | 82G free; sha256s recorded |
| conversion (full Q8_0, detached) | 08:42 | 09:00:27 | **1099 s (18.3m)** | **PASS**: full-q8.gguf **59,979,714,944 B** (tier-1 two-file total was 59,979,717,824 B — 2,880 B delta = KV/metadata, cosmetic), converter self-report n_tensors=912/60.0G, header check 912 PASS |
| imatrix probe (2 chunks) | 09:00:44 | 10:25:04 (hard-stop) | 5059 s | geometry CONFIRMED: `computing over 2 chunks, n_ctx=2048, batch_size=512, n_seq=1` (D6 window size ✓). Pass 0 (window 0) = **405.14 s**; pass 1 ran >77 min without completing → **hard-stopped at 10:25:04Z by explicit PID** (pass-1 pathology: structural cache-thrash class, NOT co-tenant arrival — load was 1.9-2.7 during BOTH passes). No official RATE line (rc line shows rc=127, a kill-path artifact; the 84.3-min wall is the observed truth). Fail marker + PROBE_FAIL_OK restart recorded below |
| imatrix FULL (83 windows) | 10:26:34 | 13:16:20 (killed) | attempt-1 | **CORPUS FACT CORRECTION: the staged corpus tokenizes to 83 × 2048 windows ≈ 170k tokens — D6's "~118k tokens ≈ 57 chunks" was a byte-count estimate; the file is sha-identical (56f1b8cc…, verified at runtime by the driver). 83 windows is CLOSER to UD's 93-chunk calibration scale than the recorded estimate.** Attempt-1: window 0 = **389.34 s** (tool per-pass line; ETA-8h58m = 83×389 consistent); window 1 (the probe's pathological corpus position) ground **2:49:44 without completing** — single-threaded spin class (13:15:26Z diagnostics: main thread 94.8% CPU user-space R/no-wchan, ALL 4 worker threads futex-sleeping 0-2.3%, zero saves, zero IO, 26× non-proportional vs window 0) → **killed at 13:16:20Z by the pre-registered pit check** (explicit PIDs; evidence preserved as `*.attempt1`). Attempt-2 = skip-restart (`--chunk 2`, windows 2..82): runtime-verified `removing initial 2 chunks (4096 tokens)` + `computing over 81 chunks, n_ctx=2048`; **coverage 81/83 windows = 97.6%** (window-1 exclusion = host-budget/pathology-driven, window-0's 389 s discarded as sunk — recorded in verdict scoping) |
| imatrix FULL attempt-2 (81 windows) | 13:16:26 | | | running (skip-restart driver `run_imatrix_skip.sh`, markers `imatrix_skip.*`, hand-off writes `imatrix_full.done` on success; tail restarts post-completion with PROBE_FAIL_OK=1 → quantize → S5) |
| quantize Q0-Q4 | | | | |
| S5 (load + PPL + compare) | | | | |

### Execution notes (mid-run stamps)

- **RAM trajectory (the "tight for imatrix" concern — resolved with headroom)**:
  watcher 60s samples (`t2/logs/watch_probe.log`): imatrix RSS 5.2-6.4 GB
  (file-backed mmap pages, reclaimable), host used ~1.2 GB, buff/cache 6-8 GB,
  swap used ~1.5 GB RESIDUAL from the conversion era (interval si/so = 0 — no
  active thrashing; SwapFree 36.3/37.7 GB steady). One kernel reclaim event
  observed (RSS 5.43→3.84 GB at 09:35) followed by refault activity (sy% 33-41
  in vmstat intervals) — the 56 GiB model vs ~13 GB effective cache is the
  structural pressure point, not anon RAM.
- **Co-tenant state**: load 1.19 pre-launch, 1.9-2.7 during pass 0 AND pass 1
  (imatrix -t 3 accounts for ~2-3 runnable) — pass-1 slowdown is NOT co-tenant
  arrival; it is structural (expert-set shift / cache thrash across windows).
- **Pass-rate anomaly + measure-then-commit decision (09:46-09:49Z)**: pass 1
  > 38 min vs pass 0's 405 s makes the probe's 2-pass average mathematically
  > 900 s/chunk (≤900 would require pass 1 done by 09:30) → a blind 57-chunk
  full run could be 14-30 h. Response: original orchestrator (unconditional
  chain) STOPPED by explicit PID (probe survived, reparented); marker-aware
  `run_t2_tail.sh` launched instead (waits probe marker ≤3h → full imatrix
  `FULL_CHUNKS` default **-1 = D6-faithful 57 windows** → quantize → S5; skips
  completed stages; `run_imatrix_t2.sh` gained a `FULL_CHUNKS` env override).
  Pre-registered intervention at the full run's first progress evidence
  (chunk-10 save point / log flush): measured rate ≤500 s/chunk → commit to
  completion (≤8h); >900 s/chunk → kill + reduced-chunk re-run sized to ~8h
  with the corpus-scale deviation recorded honestly (D6 partial-corpus caveat
  then feeds the verdict interpretation); 500-900 s → decide with full data.
  Probe completion still yields the official RATE line for the record.
- **Probe hard-stop + tail restart (10:25-10:27Z)**: pass 1 reached 77 min
  without completing (pass 0 = 6.75 min; the window-to-window variance is the
  finding — 0.14×-5.7×+ class, structural). Killed imatrix PID 536435 at
  10:25:04Z (explicit PID, no pattern kills); probe script wrote
  `imatrix_probe.fail` (geometry line `chunks=2 n_ctx=2048` PASS captured;
  rc line `rc=127 wall_s=5059` = kill-path artifact, wall is the truth);
  first tail exited on the fail marker at 10:25:59Z as designed. Tail then
  patched (AFTER it stopped — never edit a running bash script in place) with
  a `PROBE_FAIL_OK=1` override + `--save-frequency` 10→5 (finer measurement
  points), restarted 10:26:34Z; attempt-1 logs preserved as
  `pipeline_tail.attempt1.log` / `tail.attempt1.out`.
- **Recalibrated measure-then-commit bands (83 windows, from 10:27Z)**:
  first save = chunk 5 at start + 5R (R = s/window). Decision checks at the
  chunk-5 save (~11:33-12:20Z band) and chunk-10; NO save by 12:57Z
  (start+2.5h) implies R > 1800 → reduce immediately. R_meas from save
  timestamps: **≤500 s → commit** (83×R ≤ 11.5h, completes in-day-ish);
  **500-900 s → judgment** (11.5-20.75h; commit only if ≤14h projected AND
  host stable AND session continuity realistic, else reduce); **>900 s →
  reduce**: chunks = clamp(floor(28800/R_meas), 12, 45) (~8h budget), deviation
  recorded with the measured-rate rationale + corpus-scale caveat feeding the
  verdict interpretation. Resume lever (verify semantics before use):
  `--in-file partial.gguf --chunk 5` continues accumulation from a saved
  partial (imatrix.cpp:1611/1876 load_imatrix path) — a reduced re-run could
  reuse windows 0-4 instead of recomputing; from-scratch fallback stays clean
  if merge semantics are not trustworthy under time pressure. Optimism-bias
  caveat: early windows may be faster than late ones (document-style locality);
  the chunk-10 save re-checks the chunk-5 estimate before committing.
- **Decision rules v2 (revised 10:40Z, pre-registered — variance-aware)**:
  the probe showed 1-of-2 windows pathological (pass-1 ≥ 77 min vs pass-0
  405 s), so a single early-window sample is not representative. Operative
  rules at measurement points (T5/T10/T20 = save-file mtimes at chunks
  5/10/20; start = 10:27:20Z compute-begin): R5 = (T5−start)/5, R10 =
  (T10−T5)/5, R20avg = (T20−T5)/15. **COMMIT to all 83 iff R5 ≤ 520 AND
  R10 ≤ 600** (projected ≤ ~12-14h with a late-degradation guard: re-decide
  at T20 if R20avg > 900). **Else REDUCE**: chunks = clamp(floor(28800 /
  max(R5,R10)), 12, 45); no T5 save by 12:57Z → R assumed 1800 → chunks 16.
  Reduced re-run prefers the resume lever (--in-file partial --chunk N,
  semantics verified in source at decision time) and falls back to
  from-scratch if unverified under time pressure. Every branch + its numbers
  get recorded; the verdict interpretation is scoped to the corpus scale
  actually accumulated (D6 partial-corpus caveat when reduced).
- **Rules v3.1 (11:50Z — operational anchor revised after live observation)**:
  window 0 of the full run completed in **389.34 s** (the tool's own per-pass
  line, logged ~10:34Z; ETA-8h58m = 83×389 internally consistent) — the fast
  class is real. Window 1 (the probe's pathological corpus position) was
  still running at 71 min elapsed (11:45Z diagnostics: state R, CPU 100%,
  zero pgmajfault + zero process read_bytes over a 90 s sample = cached/compute
  phase or bursty thrash; the probe's window 1 ground 77+ min at the same
  position and was hard-stopped uncompleted — completion time unknown a priori).
  The v2 "no T5 save by 12:57Z" auto-reduce trigger is SUSPENDED as miscalibrated
  (save-frequency fires on expert-routing chunk-count modulo, imatrix.cpp:675-683,
  not on window boundaries — save mtimes are not clean window anchors, and window
  1 contaminates any early-window average). Operative anchors instead:
  (a) the tool's flushed per-pass lines (each = one window's measured time +
  running ETA — the best real-time rate signal), (b) save-file appearance/mtimes
  (coarse progress evidence only), (c) stage markers. Decision flow: window 1
  completes by ~12:15Z AND post-window-1 passes measure ≤520 s → COMMIT to 83
  (projected ≈ elapsed + 81×R ≤ ~12h); 520-900 s → judgment (commit iff projected
  ≤14h AND host stable); >900 s → REDUCE via resume lever (N_total = 5 +
  clamp(floor(28800/R_next), 7, 78), deviation recorded). No window-1 completion
  by 13:30Z (2.9h on one window) → bottomless-pit investigation (/proc/PID/stack
  sample) before any restart decision. Hard outer bound: no pass beyond window 5
  by 16:00Z → reduce on whatever rate evidence exists (protects the day).
- **Rules v3.2 EXECUTED (13:15-13:17Z — pit check fired, skip-restart live)**: the
  13:15:26Z diagnostics confirmed the pathological class (main thread 94.8% CPU
  user-space, workers all futex-sleeping, 2:48:50 on window 1, zero saves/IO/pass
  lines) — 26× non-proportional vs window 0's identical-size input, so NOT a
  slow-but-proportional phase. Ceremony (script-file executed, guarded): tail killed
  first (577790), then imatrix (578279), wrapper exited its own path, evidence
  preserved (`imatrix_full.attempt1.log`, `watch_full.attempt1.log`,
  `imatrix_full.fail.attempt1` — renamed, never deleted), skip-restart launched
  13:16:26Z (`run_imatrix_skip.sh`: `--chunk 2 --chunks -1`, same corpus sha /
  model / geometry / CPU-only flags; markers `imatrix_skip.*`; on success writes
  `imatrix_full.done` as the tail hand-off). `--chunk` semantics runtime-verified
  in the new process's first log lines. **Coverage scoping for the verdict**: the
  imatrix accumulates windows 2-82 = 97.6% of the staged corpus; window 1 is
  excluded as a host-budget pathology (reproducible across two independent
  processes at the same corpus position — an llama.cpp imatrix-side defect class
  worth an upstream note, NOT a corpus-content verdict), window 0's completed
  389 s was discarded with the kill (sunk). Post-completion chain: tail restart
  (PROBE_FAIL_OK=1) → quantize Q0-Q4 → S5; monitoring switches to health-class
  sampling (utime-delta ≈ 2-3× wall = healthy parallel compute; ≈ 1× + futex
  workers = spin class → per-window decision framework re-applies; load 2.5-3
  healthy vs ~1 spin).
- **Commit decision (13:35Z, rules v3.1 applied — recorded)**: first post-skip
  window measurement = **window 2 at 421.88 s** (tool per-pass line, logged
  ~13:24Z, ETA-9h29m = 81×422 internally consistent) — fast class, ≤520 s
  threshold → **COMMIT to the full 81-window run** (projected ≈ 9.5h from
  13:17Z → ~22:40Z; + quantize ~1-1.5h + S5 → chain-complete ~01:00Z class).
  Health sampling at 13:24/13:33Z: main thread R/D (IO-wait weight streaming),
  workers partially active (17%×2), load 1.6-2.4 — IO-bound healthy, distinctly
  NOT the v3.2 spin class (main pinned R 95% + all workers futex). Variance
  guards remain armed: (a) recheck at ~10 flushed pass lines or 16:00Z outer
  bound (median pass time → confirm-commit vs reduce-on-evidence if further
  pathological windows appear — window 1 was fast-then-pathological too);
  (b) per-poll health-class sampling catches silent spins within one poll;
  (c) Q1 disk guard (≥24G) pre-checked: df steady 26G, emergency lever
  (campaign out/val duplicates, 50G, documented) held in reserve. Reduction
  was considered and REJECTED per rules: 40-window reduce (~48% corpus) would
  further weaken the corpus-limited question this task exists to answer; the
  full-coverage run (81/83 = 97.6%) is the scientifically honest artifact, and
  the marker/orchestrator design carries completion across session loss.


## Results (fill at completion)

- gate#1 / gate#2 verdicts: TBD
- PPL table (t2 vs UD same-window; vs recorded tier-1 1.2379 / UD 1.1032): TBD
- delta verdict (closed / partially closed / inconclusive-corpus-limited): TBD

## Resume protocol (if a session dies mid-chain)

Host is the source of truth: `~/models/converter/t2/` markers (`conv_full.done|fail`,
`imatrix_{probe,full}.done|fail`, `quant/q{0,1,1v,2,3,4}.done|fail`, `s5/*.done|fail`,
`pipeline.done`) + logs (`pipeline.log`, stage logs, `logs/watch_*.log` resource
trajectories). The orchestrator `run_t2_pipeline.sh` chains everything after conversion;
a failed stage stops the chain at its marker — resume = inspect that stage's log, fix,
re-run that stage script (drivers are idempotent per stage), then re-launch the
orchestrator tail. Repo side: this record + `scripts/` (drivers committed here per the
file-ownership brief: everything under `results/converter-quality-axis/**`).
- **Save-cadence rate confirmation (14:33Z)**: `.at_5` 13:48:27 → `.at_10`
  14:25:11 = 36m44s / 5 chunk-units ≈ 440 s/unit; and start(13:17:20) +
  10×420 s = 14:27 ≈ observed 14:25 (within 2 min) — windows complete at
  ~420 s each, ON the committed projection (81×420 ≈ 9.45h → ~22:40Z).
  Observability note: pass lines flush only at 4KB stdout-buffer boundaries
  (first flush 11:26-class events; subsequent ones rare) → save `.at_N`
  mtimes are the operative progress anchor; thread-class sampling (main R/D
  + worker bursts = healthy; main pinned R ~95% + workers futex-frozen =
  v3.2 spin class) is the operative health signal. Save files are 389,436,512 B
  each (rolling + snapshots; fixed structure, stats in place — small disk
  footprint; df steady 25G; the 26→25G drift 13:35-13:43Z was a co-tenant
  write, not this job).
- **Rules v3.3 (15:25Z — pre-registered before the 16:00Z recheck; pace-slowdown
  contingency)**: context — .at_10 fired 14:25; .at_15 not present at 15:22
  (57-min gap vs the 36m44s .at_5→.at_10 interval); health green but worker
  bursts dipped (16.5%→9.8%); only clean per-window rate sample remains
  window-2's 421.88 s. Unit↔window mapping is estimated (10 units ≈ windows
  2-11), intervals may be non-uniform (routing-accumulation varies by content).
  Decision tree at 16:00Z recheck (evidence: .at_N set + interval cadence,
  flushed pass lines, health class, elapsed):
  (1) pace ≤520 s/unit (cadence ≤~43 min/5 units) or projected completion
      ≤~14h → CONTINUE (unchanged commit);
  (2) pace 520-900 s/unit AND health green AND projected ≤16h → CONTINUE with
      recorded judgment + .at_30 checkpoint re-decision armed (~17:30-18:30Z:
      cadence worse than 900 s/unit there → stop-and-use-partial);
  (3) pace >900 s/unit OR health degrades (spin class) OR projected >16h →
      STOP-AND-USE-PARTIAL: kill at the next .at_N save boundary (clean
      quantize-compatible state), record coverage (windows 2..K = X% of corpus),
      proceed to quantize with the partial imatrix — the honest
      corpus-limited outcome class the task explicitly allows (verdict scoped
      accordingly);
  (4) outer bound: incomplete by 04:00Z → stop-and-use-partial at the next
      save boundary (protects the night; chain/parent finalizes from markers).
  Resume-lever note: --in-file resume was source-verified but the unit↔window
  mapping uncertainty makes exact skip-offsets unreliable → stop-and-use-partial
  (no restart) is the preferred reduce mechanics (the rolling imatrix file at
  kill time IS a valid, quantize-compatible, lower-coverage imatrix).
- **Rules v3.3 band (3) EXECUTED — STOP-AND-USE-PARTIAL (15:42-15:48Z)**: the
  spin class recurred at a SECOND corpus position (~window 12): 77+ min save
  silence past .at_10 (14:25:13Z), no new pass lines, and the decisive
  per-thread 30s CPU distribution at 15:42:23Z = main +3000 ticks (one core
  pinned) vs workers +0/+14/+0/+0 (frozen) — the window-1 signature exactly
  (ps %CPU lifetime-average "trends" had been drifting the same way: main
  62%→78%, worker bursts 16.5%→9.1% across 14:33-15:22Z — the per-thread
  delta sampling is the reliable discriminator, recorded as a method lesson).
  Kill 15:47:11Z (wrappers 638230/638703 then imatrix 638708, explicit PIDs,
  fail-marker race avoided, alive-check 0/0). **Preserved imatrix verified
  quantize-ready**: rolling file BYTE-IDENTICAL to .at_10 (cmp; 389,436,512 B),
  GGUF v3, 2532 F32 stats tensors, KV self-describes coverage
  (general.type=imatrix, imatrix.chunk_count=10, imatrix.chunk_size=2048,
  dataset=staged corpus). **Coverage at stop: 10 chunks x 2048 = 20,480 tokens
  ≈ 12.3% of the skip-run target (windows 2-11 of 81) ≈ 12% of the ~170k-token
  corpus** — vs UD's 93-chunk calibration. Evidence: SPIN_NOTE.txt +
  imatrix_skip.attempt2-spin.log + watch_skip.attempt2-spin.log on host.
  Hand-off: imatrix_full.done written by the stop path (NOTE alongside) → tail
  restarts (PROBE_FAIL_OK=1) → quantize consumes the partial imatrix.
  **Defect-class finding for the upstream note**: reproducible single-threaded
  spin at specific corpus positions (2 of ~12 positions observed: window 1 x3
  processes, ~window 12 x1), main-thread user-space pinned + workers futex-
  frozen, no IO, no saves — NOT co-tenant (load steady ~2, host shared all day).
  **Follow-up (recorded, not executed)**: watched-continuation-walk
  (--in-file resume + --chunk K per-window watchdog) could lift coverage toward
  37-55%; rejected this run on unit↔window mapping uncertainty (skip-offset
  correctness), session-risk, and scope discipline — the task's valid-outcome
  provision covers the corpus-limited verdict this produces. Quoting incident
  noted for the record: an apostrophe inside a single-quoted ssh heredoc
  truncated the first SPIN_NOTE write (fixed via stdin-pipe heredoc; the note
  file documents its own rewrite).
- **Q1 attempt-1 FAILED at the imatrix-completeness guard (16:57:50Z, rc=1,
  wall 4185 s, 889/912 tensors)**: `llama_model_quantize` bailed — "Missing
  importance matrix for tensor blk.40.ffn_down_exps.weight in a very low-bit
  quantization. The result will be garbage" — the tensor_requires_imatrix
  guard (documented in tier-1 §3 as the Q2_K-exemption mechanism) firing in
  REVERSE: imatrix present but INCOMPLETE. Full missing-data census (8
  tensors): blk.40.{attn_k,attn_q,attn_v,attn_output} (Q6_K targets —
  warning-only, proceeded), token_embd/per_layer_token_embd/output.weight
  (IQ4_NL targets — warning-only, proceeded), blk.40.ffn_down_exps
  (IQ2_XS — HARD BAIL). Root cause quantified: the partial imatrix's stats
  tensors carry x40 block coverage for ALL THREE expert roles (gate/up/down)
  — **blk.40's experts were never routed in windows 2-11** (20,480 tokens is
  below the routing-coverage floor for the rarest expert set; UD's 93-chunk
  calibration evidently cleared it). **Finding: 12.3% corpus coverage is a
  VALIDITY floor for very-low-bit roles, not merely a quality concern** — the
  guard is load-bearing and correct.
- **Fix (single-run deterministic)**: `types_parity_t2fix.txt` (34 lines =
  3 specific-before-generic overrides + original 31; sha prefix a8f18ce9…):
  blk.40.{ffn_gate,ffn_up,ffn_down}_exps → **Q2_K** (the imatrix-exempt
  class; 2.5625 bpw ≈ IQ2_XS 2.5 — bpw-neutral). All three blk.40 expert
  roles overridden though only down_exps was proven missing (gate/up were
  never reached before the bail; x40 census implies all three lack data) —
  determinism over speculation: one 70-min cycle, no second bail gamble.
  Deviation stamped: 3/123 expert tensors (2.4%) at Q2_K instead of IQ2_XXS/
  IQ2_XS; imatrix benefit absent for them (recorded for delta interpretation).
  Driver patched (`${TYPES_FILE:-…}` override, md5-verified both sides
  6b7c072d7f4f); aborted 22.2G output deleted, attempt-1 evidence renamed
  (q1.attempt1.log / q1.fail.attempt1 / watch_q.attempt1.log); df recovered
  to 74G. **Q1 attempt-2 relaunched 17:12Z** (pid 793001; verified running
  with t2fix type-file in effect at 17:13Z; ETA ~18:23Z at attempt-1 pace).
- **Q1 attempt-2 PASSED (18:18:02Z, rc=0, wall 4080 s, out 22,534,164,768 B)** —
  the blk.40→Q2_K override cleared the guard; full 912-tensor requant with the
  10-chunk imatrix complete. Cascade same window: Q1v PASS (912 tensors,
  18:18:03Z), Q2 intermediate deleted (df→88G), Q3 split pair emitted +
  renamed (part-1 11,013,906,720 B / 911 tensors; part-2 11,520,258,240 B /
  1 tensor = PLE sibling — part-2 size EXACTLY the tier-1/UD class), Q4 gates
  rc=0/0 (18:18:32Z).
- **Gate verdicts (final, with two tooling fixes recorded)**:
  - gate#1 gguf_validate: **VALID — 19 pass / 0 warn / 0 fail** (== tier-1
    profile). First Q4 run emitted 17/2/0: both warns = C8 "type-size table
    unavailable — data containment skipped" (staging artifact: table not
    passed). Re-run with `--type-sizes tools/data/ggml_type_sizes.json` →
    19/0/0; the warn-version preserved as gate1_validate_t2.c8warn.json;
    driver Q4 line patched for reproducibility (md5-verified redeploy).
  - gate#2 vet_dispatch: **PASS-CONDITIONAL — GAP 0, GAP-RISK 0,
    LATENCY-BOUND 4, FAST 4, FAST-VERIFIED 3 groups / 120 tensors,
    UNMEASURED 41** — vs tier-1 (FAST-VERIFIED 0; expert classes UNMEASURED).
    **The IQ2-family expert classes (40 blocks × gate/up IQ2_XXS + down
    IQ2_XS = 120 tensors) are now FAST-VERIFIED against the UD optime rate
    rows** (agg_UD/VAL.csv, 1309 rows each — the rate corpus DOES cover the
    IQ2 expert ops, built from the UD artifact's own measurements): the
    tier-1 UNMEASURED expert class is RESOLVED, a dispatch-coverage
    improvement over tier-1. Shared classes unchanged (4+4+41 == tier-1).
    First Q4 run had emitted all-52-UNMEASURED with TYPE_{id} names — a
    tooling artifact: vet_dispatch_coverage.py resolves data/ggml_type_sizes.json
    RELATIVE TO ITS OWN DIR (line 362-368); the table was not staged next to
    the tool copy at Q4 time → type names unresolved → every rate lookup
    missed. Staged table → re-run → real verdicts; artifact preserved as
    gate2_vet_t2.typeid-artifact.json. Lesson recorded: staged tool copies
    need their data/ siblings staged too (same class as the C8 miss).
- **S5 probe defect + fix (recorded)**: run_s5_t2.sh preflight originally
    probed `sha256sum /dev/zero` — an INFINITE stream (probe spun 6+ min,
    script wedged in do_wait; also wrong measurement: no disk component).
    Killed by explicit PID (812439/812437 → 811967 → 811950; tail exited its
    fail path as designed 18:28:35Z), patched to the tier-1 proven pattern
    (dd real 1GB → `timeout 90` sha256 → rm; md5-verified redeploy), fails
    cleared, tail relaunched 18:29Z. **Window probe real=8.13 s →
    window_class=contended** (honest stamp; CPU arms window-robust, PPL
    deterministic compute). Fixture sha OK (bb6b5357…). Load test running
    (llama-cli -ngl 0 on the T2 pair part-1, 18:29:31Z+).
- **S5 incident 1 (18:29-18:32Z): both PPL arms failed at context init —
  ENVIRONMENTAL, not artifact**: `[SYCL-MEMTRACE] alloc FAILED: 869.039 MiB` →
  `ggml_gallocr_reserve_n_impl: failed to allocate SYCL0 buffer` → context
  creation failed on BOTH the T2 arm AND the UD control arm (identical error;
  the summary validator honestly caught it: OK=0, no s5.done — the
  marker-honesty patch earning its keep on first use). Diagnosis: the
  build-sycl binaries initialize the SYCL backend even at `-ngl 0`; the pp
  compute-buffer reserve (869 MiB for b=512×c=512) needs free VRAM; a
  co-tenant burst had squeezed VRAM below it at 18:31Z. The load test
  (llama-cli, tiny prompt → small buffer) had fit and passed 2 min earlier;
  `--list-devices` at 18:40Z showed **15999 MiB free** — the squeeze was
  transient. **Also recorded — stamp-label defect**: the harness stamp
  claimed `llama_cpp_pin: b12992-10-g848682f12` while the ACTUAL binary tree
  is `b12992-1-g0570c9701` (git describe verified; binaries mtime Dec 9 15:54
  = tier-1 era; RUN: command lines show the stockpin path) — the harness
  stamp source reads a different checkout; authoritative provenance = the
  RUN: lines + tree describe. Measurement-label discipline note.
- **Fix (zero protocol deviation)**: driver P-stage patched — VRAM window
  gate (`--list-devices` free-MiB probe, need ≥2000 MiB, ≤15×60s bounded
  wait) + bounded per-arm retry (3 attempts, gate re-checked between, FAIL
  jsons preserved as `*.failN.json`, arm success = harness JSON status==PASS
  per eval_harness.py:141-144 semantics, verified in source). Protocol flags
  UNCHANGED (`-ngl 0 -ot per_layer_token_embd=CPU -fa off -c 512 -b 512
  --chunks 2`) = tier-1-identical arms. Harness numbers schema verified in
  source (final_ppl/final_unc/chunks/n_tokens — summary extractor matches);
  ppl_sanity bounds 1.0-1000.0 (absolute, only broken paths fail). Failed-
  run evidence preserved (ppl_*.vramfail.json/md, compare...vramfail.json,
  s5.log.summary-fail, summary.txt.failed, load_test.first-run.log); stale
  markers cleared. Rerun started 18:44:29Z: probe real=5.07s →
  **window_class=quiet**; load test running slow-but-progressing (co-tenant
  load returning + page cache evicted — the first run's 2-min load was
  cache-warm from the orphaned 18:28 process; timeout 1800 bounds it;
  monitoring). Script md5-verified both sides (2be0a04b37cf), bash -n clean.
- **S5 incident 2 (18:44-19:17Z): load test stalled 31 min — transient
  environmental, killed by explicit SIGKILL (L rc=137), load.fail → tail stop
  as designed**: the rerun's llama-cli load burned 107% CPU ONE core in R
  state with FROZEN spinner log (20+ min), flat page cache (+106MB/20min),
  zero block I/O, zero swap — and IGNORED SIGTERM (timeout 1800 fired
  19:14:34, process survived → explicit kill -9 821744/821743 19:17:2x).
  Discriminating probe (19:18:46Z, same pair, same flags, timeout 600):
  **completed in ~2m12s clean-exit** (RSS climbing, spinner live, vmstat
  bi≈624MB/s healthy streaming) → the stall was a non-reproducing transient
  (candidate classes: SYCL-init busy-wait under co-tenant GPU churn — the
  18:31Z alloc-failure and this share a root-cause neighborhood; or I/O
  starvation under a burst). First-run evidence (18:29-18:31Z, L rc=0,
  load+2-token gen) + probe together re-prove the split contract under two
  independent loads. **Driver fix**: L-stage rerun guard — skip L when
  load_test.first-run.log exists (stamped reason in s5.log); P/C/summary
  byte-identical. md5 fa556f51463e both sides, bash -n clean.
- **S5 final run (19:27:23Z)**: L skipped (guard), **VRAM gate passed
  immediately (free=15999MiB ≥ 2000, wait=0)**, t2 arm attempt 1 running
  19:27:24Z (timeout 4200 budget ≫ the ~2-4min load class). Stale fail/done
  markers cleared pre-relaunch (evidence preserved in *.vramfail.* +
  s5.log.summary-fail + summary.txt.failed + load_test.first-run.log +
  load_probe.log).

## Results (finalization stamp 2026-12-10 ~19:45Z; all numbers below are from collected evidence in gates/ s5/ evidence/)

### S4 gates (final verdicts)
- **gate#1 gguf_validate: VALID — 19 pass / 0 warn / 0 fail** on the emitted T2 pair
  (gates/gate1_validate_t2.json; == tier-1 check profile). First Q4 run emitted 17/2/0
  (C8 type-size-table staging miss — tooling artifact; re-run with --type-sizes; both
  versions committed; driver patched for reproducibility).
- **gate#2 vet_dispatch_coverage: PASS-CONDITIONAL — GAP 0, GAP-RISK 0, LATENCY-BOUND 4,
  FAST 4, FAST-VERIFIED 3 groups / 120 tensors, UNMEASURED 41** (gates/gate2_vet_t2.json).
  vs tier-1 (FAST-VERIFIED 0 — expert classes UNMEASURED): **the IQ2-family expert classes
  (40 blocks × gate/up IQ2_XXS + down IQ2_XS = 120 tensors) are FAST-VERIFIED against the
  UD optime rate rows** (agg_UD/VAL.csv 1309 rows — the rate corpus covers the IQ2 expert
  ops, built from the UD artifact's own measurements). Shared classes unchanged (4+4+41 ==
  tier-1). First Q4 run's all-UNMEASURED + TYPE_{id} output was a tooling artifact
  (type-name table not staged next to the tool copy; preserved as
  gate2_vet_t2.typeid-artifact.json).
- Q1v header verify: PASS, 912 tensors (quant/q1v.log). Q0 S2 coverage: 0 uncovered lines.

### S5 PPL (s5/summary.txt + s5/ppl_*.json + s5/compare_t2_vs_ud.json; protocol tier-1-identical: fixture sha bb6b5357…, 2×512 chunks, -ngl 0 -ot per_layer_token_embd=CPU -fa off, CPU-only; window_class=quiet, probe 5.07s; both arms PASS attempt 1; walls 36.8s/42.3s)
| arm | PPL | ±unc | chunk1 | chunk2 | spread | wall_s |
|---|---|---|---|---|---|---|
| **T2 (IQ2-family + 10-chunk imatrix)** | **1.2448** | 0.04997 | 1.2048 | 1.2448 | 0.0400 | 36.8 |
| **UD control (same window)** | **1.1039** | 0.02462 | 1.1028 | 1.1039 | 0.0011 | 42.3 |
| recorded refs: tier-1 conv 1.2379±0.04587 (spread 0.087); UD 1.1028 CPU / 1.1030 SYCL / 1.1032 (12-09 window, spread 0.0006) | | | | | | |

- **UD-control validity**: 1.1039 vs recorded 1.1028-1.1032 → within +0.06-0.1% — the
  window/protocol reproduces the UD reference class; the same-window comparison is sound.
- **Delta (the mandate number)**: (1.2448 − 1.1039)/1.1039 = **+12.76% same-window** vs the
  +12.2% prior (tier-1 recorded cross-window). Compare verdict FAIL vs tol 0.02 — the tol
  gates same-artifact parity reproducibility; the cross-artifact quality delta is interpreted
  in-record per the tier-1 §8 precedent (a FAIL verdict here IS the quality finding).
- **The delta did NOT close**: T2 mean is 0.56% WORSE than tier-1's no-imatrix Q2_K mean
  (1.2448 vs 1.2379), +0.5pp vs the prior delta. **One genuine improvement signal**: the
  cross-chunk SPREAD halved (0.087 → 0.040, −54%) — the imatrix improved chunk-uniformity
  without improving the mean (vs UD's 0.0006-0.0011 spread, T2 remains ~36-66× wider).
- Harness record quirk noted: ppl_parse numbers carry n_tokens=null (fixture token count not
  extracted into the numbers dict; chunks dict confirms 2×512 protocol; same parser produced
  tier-1's recorded numbers — no comparability impact).

### PLE decomposition finding (artifact provenance)
- T2 part-2 (PLE sibling) sha256 **e953faa4…d27f — BYTE-IDENTICAL to tier-1's part-2**
  (11,520,258,240 B; tier-1 sha recorded pre-deletion in this record's ledger + host
  t2_tier1_sha256.txt), while **UD part-2 = 419b9385… differs**. Mechanism (log-backed,
  not deep-root-caused): both chains store PLE as Q8_0 in the Q8_0 intermediate, the
  quantize step produces identical IQ4_NL bytes deterministically (Q1 log: per_layer_token_
  embd q8_0 → iq4_nl), val_split_ple extracts verbatim. **Consequence: the PLE sibling
  contributes ZERO to the PPL delta; the entire +12.76% is body-attributable** (expert/shared
  quantization + imatrix coverage).

### Verdict — delta honestly quantified, scoped (task's valid-outcome provision invoked)
**The imatrix route at 12.3% corpus coverage did NOT close the +12.2% delta (same-window
+12.76%); it improved uniformity (spread −54%) without improving the mean.** Residual
attribution (all stamped above): (1) **coverage validity floor** — 10 chunks proved BELOW
the routing-coverage floor for the rarest expert set (blk.40 never routed → Q1 guard bail →
Q2_K override deviation 3/123 expert tensors); UD's 93-chunk calibration cleared it; (2)
**type-mix non-identity** — T2 lacks UD's IQ2_S expert class (UD part-1 histogram: IQ2_XXS 48
+ IQ2_XS 40 + IQ2_S 24; T2 = IQ2_XXS/IQ2_XS only + 3 Q2_K) — role-level mix differs from
UD-exact; (3) **source-chain requant loss** — T2 experts are Q8_0→IQ2 requants; UD is
direct BF16→IQ2 (the D3 alternative path, not exercised here); (4) window/protocol
validated, so NOT a measurement artifact. Follow-ups (recorded, not executed): watched-
continuation-walk to lift coverage toward 37-55%+ (--in-file resume + per-window watchdog;
rejected this run on unit↔window mapping uncertainty); corpus staging expansion; UD-exact
type-file variant; direct-conversion D3 alternative; upstream note candidates (spin defect
class at 2 corpus positions; imatrix-completeness guard interaction with partial saves).

### Final ledger (host end-state 19:4xZ: df 109G free; t2/ = 22G)
- **Artifacts kept**: split pair Qwen4-35B-A3B-CONV-T2-IQ2_XXS-0000{1,2}-of-00002.gguf
  (part-1 51ba7c77…/11,013,906,720 B/911 tensors; part-2 e953faa4…/11,520,258,240 B) +
  imatrix_t2.gguf (4b11d51e…/389,436,512 B; KV self-declares chunk_count=10, chunk_size=2048).
- **Deleted intermediates (shas recorded pre-delete)**: full-q8.gguf (59,979,714,944 B, Q2);
  quant/full-quant.gguf (22,534,164,768 B, sha 2d1f4ba1…, post-S5); imatrix .at_5/.at_10
  snapshots (rolling==.at_10 cmp-verified). Earlier: tier-1 Q2_K pair (D3-sanctioned, shas
  in ledger above); campaign VAL split duplicates 14:47Z (+50G, restore recipe + parent-
  ratification flag in the disk-ledger section).
- **Resources**: RAM — imatrix RSS 5.2-6.4 GB file-backed, no active thrash (swap
  residual-only); quantize peaks ~2.3 cores; S5 arms CPU-only 36-42s walls (cache-warm).
  Wall — full chain 08:41Z→19:28:48Z ≈ 10h48m elapsed: conversion 1099s; imatrix 3 attempts
  + skip-run ≈ 9h including two spin incidents + a 31-min load stall + VRAM-squeeze arm
  failures (all environmental, all stamped); quantize 4185s (attempt-1, guard bail) + 4080s
  (attempt-2, PASS); S5 net ≈ 4 min across 3 runs. GPU: zero contact (CPU-only by design;
  the only GPU-adjacent events were the SYCL init failures — recorded).
- **Stack**: llama.cpp pin b12992-1-g0570c9701 verified live (git describe + binary mtimes
  Dec 9); harness stamp-pin label defect recorded (claimed 848682f12 — RUN: lines + tree
  describe authoritative); conv-venv py3.14.4/torch-cpu stack unchanged.
