# W4-EXT lane journal (small entries; annotate-never-rewrite)

## D0 — 2026-12-12T08:1xZ — lane start, ground-truth read, skeleton commit

- Read ground truth on master: #82 impl record (WI-0..WI-4, C1-C4 verdicts,
  FA_KV shares 4.00/6.50/12.19% np2@8k/np4@8k/np2@32k, batch-capacity +8.6%),
  #90 master-flip record (zero-config default-on; extension-lane interaction:
  treat=zero-config, ctrl=explicit-0), #84/#89 adopt records, W1 ladder
  (kernel fires at 140k; 140k dense KV read ~2.7 GiB/token-step),
  scripts/w4_adopt_verify.sh + w4_w2_campaign.sh + sparse_fa_batch_client.py
  (the proven mechanism), docs/MODEL.md (KV architecture facts), PLAN.md
  decision-log tail (this lane's dispatch recorded at EOF).
- Host verified at start (08:12Z): build-sycl server ee3cc12620d96091 /
  bench 52d955d26c0418 / lib f38354fdd13ecff1 (the #90 flipped build —
  verified, NOT rebuilt); xe driver bound, renderD128 present, dmesg wedge
  count 1 (historical, host idle load 0.23), 0 sibling lane processes;
  disk 62G free; power rails present (energy1=card, energy2=pkg on card1).
- Window state at dispatch: sha256-1GB probes 5.31/5.37/5.62 — QUIET band
  (3 consecutive <= 6.2). Acquisition is still probe-gated per arm (windows
  decay; per-arm stamps are the campaign truth).
- Skeleton commit: record dir + IMPL-LOG + frontier script + pre-registration
  docs to follow in small commits (work-style mandate).

## D1 — 2026-12-12T08:2xZ — frontier sweep launched; campaign driver + parser built & dry-run-validated

- Frontier sweep LAUNCHED detached 08:19:53Z (OUT host ~/arc-infer-w4-ext/OUT-frontier-1):
  15 cells (P0 preflight + 14 grid cells, ascending total-KV order), zero-config
  server env, load+health+mini-gen feasibility test per cell (the wedge-class
  lesson: alive != executing). Stack stamped: tree b2f3b8b0d dirty=3 (the W4
  working stack — undisturbed), server ee3cc12620d96091 / bench 52d955d26c0418 /
  lib f38354fdd13ecff1 (the #90 flipped build — verified, NOT rebuilt).
- First results: P0 FEASIBLE (rc 0/0, probes 5.36/5.44 QUIET, mini-gen 9.178
  t/s agg — device executes kernels), F32_2 FEASIBLE (rc 0/0, probes 5.38/5.33).
  Window QUIET throughout the sweep start (acquisition stamps != campaign
  truth — per-arm stamps continue).
- Campaign driver + verdict parser BUILT and dry-run-validated BEFORE launch:
  the parser reproduces #82's C3 arithmetic EXACTLY (+13.44% from their raw
  committed numbers) and handles the violator/replacement + TIME-DROP marker
  classes correctly on synthetic rows. Position-based parsing (the #89/#90
  schema quirk); leading-numeric tps extraction.
- Cell selector written (w4ext_select.py — PIT-CHECK 1: selection recomputed
  from frontier_index.csv by script, PREREG §3 priority P0-P4).
- Commit discipline: skeleton (7a3ab28) -> campaign+parser -> this entry;
  record grows in small commits from here.

## D2 — 2026-12-12T08:3xZ — frontier map COMPLETE (14/15 class-correct); campaign LAUNCHED

- Sweep-1 COMPLETE 08:29:53Z rc=0 (all 15 cells stamped, zero UNTESTED).
  Map of record: results/sparse-fa-w4-ext/FRONTIER-MAP.md + raw/frontier/.
  Boundary measured between 196,608 (F96_2 FEASIBLE — the ONE prediction
  uncertainty, resolved upward consistent with the LZ 17.1GB view) and
  262,144 tokens (F32_8/F64_4 INFEASIBLE). 140k x 2 INFEASIBLE (the
  headline batch cell closes honestly as not-servable at np2; 140k x 1
  FEASIBLE — single-stream 140k remains servable, W1 continuity re-stamped
  on the flipped build). All np8/np16 grid cells INFEASIBLE. Failure mode:
  memory-fit class (failed to create context at load; tails stamped).
  Window: 29/30 probes QUIET (one MARGINAL blip 6.49s on F140_2 pre —
  stamped not laundered); sibling=[] every cell; zero-config env proof in
  every envknobs column (GGML_SYCL_FEP2=0 only).
- Sweep-2 addendum (stamped lane decision — the np8+ stacking question is
  only answerable at the 8k class where the +8.6% finding lives): F08_8
  (np8@8k) + F08_4 (np4@8k) BOTH FEASIBLE 08:33Z (mini-gen executed 99.88
  / 81.033 t/s agg). Evidence raw/frontier-2/.
- PIT-CHECK 1 (script-driven selection): w4ext_select.py over both frontier
  dirs -> CELLS="C_cont:2:32768 C_ext1:2:65536 C_stack8:8:8192
  C_stack4:4:8192 C_int:2:98304" (5 cells; addendum stamped in output).
- CAMPAIGN LAUNCHED detached 08:33:44Z (OUT host ~/arc-infer-w4-ext/OUT-campaign-1,
  log campaign-1.log): probe-gated hunt (2 consec <= 6.2s @120s cadence,
  deadline 120min -> stable-fallback/DEFER rc=3; HARD_STOP 13:00Z), W0-class
  tg128 control anchor first (healthy >= 34.9), then per-cell cen_treat/
  cen_ctrl census arms + A-B-A rate arms (n_predict=128) + on_b2 piggyback
  on C_cont + 1Hz power watcher (tok/J report-only) + violator re-run
  protocol + AGGREGATE abort floor 5 + per-cell TIME-DROP rule.
  Estimated ~1.6-1.8h of arms; expected completion ~10:2xZ.
- Commits: frontier map + selector addendum rule (this entry follows).

## D3 — 2026-12-12T08:4xZ — QUIET acquisition 08:36:56Z; control 44.72; C_cont census gates PASS; rate arms tracking #82 C3

- Acquisition: QUIET at 08:36:56Z (hunt probes 5.31/5.35 — 2 consecutive
  <= 6.2; the dispatch-time window HELD). window_class_trigger=QUIET.
- Control anchor: tg128 = **44.72** (probes 5.38/5.31 QUIET) — inside the
  true-quiet operational band (44.02-44.97, #79) => gate (iii) PASS, the
  machine was genuinely idle.
- C_cont (32k np2 — PIT-CHECK 2 instrument validation) census gates:
  cen_treat **FIRED** (ns2=150 + fa_total=300 — the #89-A1/#90-Z1 pattern
  EXACTLY; sha 4f1439e9a8220728 = #90's recorded Z1/Z2 value) / cen_ctrl
  **SILENT** (fa_total=0 — the #90-Z2 pattern). Both rc 0/0, probes QUIET
  (5.29-5.45), sibling=no/no.
- Rate arms in flight: off_a1 agg 19.613 (#82 C3 off-mean was 19.765 —
  instrument continuity confirmed) / on_b agg 21.907 (#82 C3 on was 22.422,
  -2.3% = noise class); BOTH tokens_sha e1fa852d239a86bf = #82's C3 sha
  (cross-build determinism continuity for this geometry — recorded, the
  per-build-state determinism contract of #82 WI-3 is what governs).
  Per-slot skew (2.59/17.03 vs 19.27/2.64) = the #82-stamped scheduling-
  noise class; aggregate is the frozen verdict basis.
- KNOWN GAP (honest record): the wall_s CSV column is EMPTY on every arm —
  an awk quoting bug in the driver (printf \"%d\" escaped inside single
  quotes; host copy line 332 confirmed). Cosmetic stamp gap only: no gate
  reads wall_s; arm wall times are reconstructible from progress.log
  timestamps (sequential arms). Fixed in the repo script for future runs
  (the RUNNING host copy was NOT hot-edited — mid-run script edits are
  unsafe); the repo carries the fixed version + this annotation.
- tok/J basis note (report-only): the watcher brackets the WHOLE arm
  (server load + prefill + decode); batch-cell tok/J values (~0.05 class)
  are prefill-energy-dominated at n_predict=128 — stamped with the basis,
  NOT comparable to single-stream bench tok/J (~2.0 class, #78/r4).

## D4 — 2026-12-12T08:52Z — C_cont COMPLETE: PIT-CHECK 2 PASS (zero-config reproduces #82 C3)

- C_cont (32k np2) rate arms, ALL QUIET (probes 5.33-5.53), sibling=no/no,
  rc 0/0 everywhere:
  - off_a1 19.613 / off_a2 19.635 -> mean_A 19.624, drift 0.11% (bar 10%)
  - on_b 21.907 (+11.63% vs mean_A) / on_b2 22.418 (+14.24% — the
    determinism piggyback; #82's C3 piggyback was +14.7%)
  - tokens_sha e1fa852d239a86bf on ALL FOUR arms = #82 C3's recorded sha —
    W3 identity holds 4/4 AND the cross-build sha continuity holds for this
    geometry (the per-build-state contract of #82 WI-3 is what governs;
    the match is recorded as a continuity observation).
- **PIT-CHECK 2 (instrument validation) PASS**: the zero-config TREAT arm
  lands +11.63%/+14.24% against #82 C3's explicit-ON +13.44%/+14.7% — the
  knob plumbing (unset-unset + FEP2=0 pin + env capture) reproduces the
  pre-flip measurement. Cell verdict per pre-registered gates:
  VERDICT-GRADE-POSITIVE (gate i-v all PASS; control 44.72 quiet-band).
- C_ext1 (64k np2, -c 131072, prompt 65408) STARTED 08:51:55Z (est 1760s,
  remain 14885s — TIME-DROP rule will not fire). Next polls: cen arms
  (~08:56/08:59), rate arms (~09:02-09:20).

## D5 — 2026-12-12T09:0xZ — C_ext1 census FIRED at 64k; off_a1 15.386; cross-cell sha observation

- C_ext1 cen_treat **FIRED** (ns2=150/fa_total=300 — the W4 multi-stream
  path fires on the 64k extension geometry; cen_ctrl SILENT fa_total=0).
  Probes QUIET 5.34-5.36, sibling=no/no, rc 0/0.
- off_a1_C_ext1: agg **15.386** (probes 5.35/5.35) — the rate drops with
  context as the KV-bound class predicts (#82 C3 off 19.77 @32k -> C_ext1
  off 15.39 @64k). on_b/off_a2 in flight (~09:10/09:15).
- OBSERVATION (recorded, not a gate): rate-arm tokens_sha e1fa852d239a86bf
  is IDENTICAL across the 32k and 64k cells (and the 8-token class
  68d335bb90f8120d across all sweep geometries) — the repetitive BASE_TEXT
  fixture locks the greedy trajectory to the same cycle regardless of
  context length. The within-cell determinism gate (the pre-registered
  W3 identity check) is what governs; cross-cell identity is a fixture
  byproduct, consistent with W3, stamped as observed.

## D6 — 2026-12-12T09:16Z — C_ext1 VERDICT: +34.84% at 64k — VERDICT-GRADE-POSITIVE (the hypothesis confirms)

- C_ext1 (64k np2) rate arms COMPLETE, ALL QUIET (5.28-5.35), sibling=no/no,
  rc 0/0, sha e1fa852d239a86bf 3/3 (W3 identity within cell):
  - off_a1 15.386 / off_a2 15.344 -> mean_A 15.365, drift 0.27% (bar 10%)
  - on_b 20.718 -> **delta +34.84%** (>= +5% => POSITIVE class)
  - gates i-v ALL PASS (control 44.72 quiet-band; census FIRED+SILENT)
  => **VERDICT-GRADE-POSITIVE +34.84% @ 64k np2**.
- The extension hypothesis CONFIRMS: the W4 win GROWS with context —
  #82 measured +13.44% @32k; this lane measures +34.84% @64k (2.6x the
  32k win). The KV-bound-share mechanism (WI-0(b): 4.00->6.50->12.19%
  growing with ns x C) predicted exactly this direction; 64k lands far
  above the +13-18% @32k band the mission flagged as the possible upside.
- Stacking-ledger material (REPORT-ONLY directional, stamped):
  - 64k-ON (20.718) > 32k-OFF (19.624) by +5.6% — the win MORE than
    compensates the context-doubling penalty at np2: serving 64k with W4
    ON delivers MORE aggregate throughput than serving 32k without it.
  - Context-doubling cost: OFF 19.624 -> 15.365 = -21.7%; ON 22.16 (C_cont
    on-mean) -> 20.718 = -6.5% — W4 ON cuts the ctx-doubling penalty ~3.3x.
- C_stack8 (8k np8, -c 65536, prompt 8064) STARTED 09:15:17Z (est 1105s,
  remain 13483s). Then C_stack4, C_int. Expected campaign end ~10:1xZ.

## D7 — 2026-12-12T09:27Z — C_stack8 COMPLETE: +0.76% NEUTRAL + the np8 MECHANISM finding (INERT at ns=8; partial batches fire)

- C_stack8 (8k np8) rate arms COMPLETE, ALL QUIET (5.26-5.48), sibling=no/no,
  rc 0/0, sha e1fa852d239a86bf 3/3:
  - off_a1 35.683 / off_a2 35.581 -> mean_A 35.632, drift 0.29%
  - on_b 35.902 -> delta **+0.76%** (inside the +/-5% neutral band)
  - gates (i)(ii)(iii)(v) PASS; gate (iv) census: cen_ctrl SILENT but
    cen_treat **INERT-at-ns8** => per PREREG §4 PIT-CHECK 3 the cell verdict
    is capped MECHANISM-INERT (rate arms run + recorded — they did).
- THE MECHANISM FINDING (np8 regime): cen_treat ns-histogram = ns=2 x40,
  ns=3 x80, ns=4 x80, ns=5 x110, ns=6 x70, plus 40 scalar-format (no-ns)
  lines; **ZERO ns=8 lines** (fa_total=420 = the histogram exactly). The
  W4 path fired on PARTIAL batches (2-6 streams) but no full (1,8) step was
  observed in the short census (n_predict=16).
- SOURCE CHECK (read-only, tree b2f3b8b0d stack): sparse_fa_applicable
  (fattn-sparse.cpp:380+) has **NO ns cap** — ns = K->ne[3] with a uniform
  shape check (Q/V/mask ne[3]==ns) and the T-gate; the "implementation caps
  ns" hypothesis is RULED OUT at source. Remaining hypotheses (recorded,
  not resolved at this scale): (a) slot-trickle dynamics — the batch ramps
  2->6 and the census ends before 7-8 slots overlap (the ramp pattern fits;
  early slots finish their 16 tokens before late slots leave prefill);
  (b) server-side batch formation / (T,1) mixed-composition dominance at
  np8 (#82 WI-0(c) recorded the (T,1) secondary class at np2 — T-gate
  rejects those to DENSE by design).
- NAMED FOLLOW-UP (post-campaign, separate OUT, cited not clobbered): a
  longer-census probe (np8@8k zero-config DEBUG=1 n_predict=64) to resolve
  "fires at ns=8" vs "never reaches ns=8" — the firing question at full
  np8 stays OPEN until that probe runs (the INERT gate result stands as
  measured either way).
- Stacking-ledger material (REPORT-ONLY directional): np8@8k OFF agg
  35.6-35.7 vs #82's np4@8k serving-lane 4-stream agg ~36.5 (+8.6% class)
  vs the C_stack4 same-window control (in flight) — capacity PLATEAUS
  between np4 and np8 on this box (no further stacking to 8); the
  per-slot distribution at np8 is heavily skewed (5.10/2.74/2.22/.../7.61
  in off_a1) — the D7-lesson AGGREGATE basis is what kept the gates sane.
- tok/J: C_stack8 0.203-0.207 (1024 tokens/arm; higher than the 64k cells'
  0.021 — smaller prefill per delivered token; basis stamped in D3).
- C_stack4 (4k np4, -c 32768) STARTED 09:26:28Z (est 775s). Then C_int.

## D8 — 2026-12-12T09:35Z — C_stack4 COMPLETE: -0.17% NEUTRAL + ns=4 FIRES (continuity with #82 C2); np8 probe staged

- C_stack4 (8k np4) rate arms COMPLETE, ALL QUIET (5.26-5.71 — 5.71 <= 6.2
  QUIET), sibling=no/no, rc 0/0, sha e1fa852d239a86bf 3/3:
  - off_a1 36.007 / off_a2 35.904 -> mean_A 35.956, drift 0.29%
  - on_b 35.896 -> delta **-0.17%** (neutral band)
  - cen_treat **FIRED at ns=4** (100 lines >= 50 gate; fa_total=270) +
    cen_ctrl SILENT => gates (i)-(v) ALL PASS => VERDICT-GRADE-NEUTRAL.
- Cross-lane continuity: #82's C2 (np4@8k, explicit ON) measured -0.74%
  NEUTRAL; this lane's zero-config C_stack4 measures -0.17% NEUTRAL — the
  8k-np4 neutral class reproduces across builds/knob-plumbing.
- Stacking ledger UPDATE (same-window directional): np4@8k OFF 35.956 vs
  np8@8k OFF 35.632 (-0.9%) — capacity PLATEAUS (slightly degrades) from
  np4 to np8 on this box; the +8.6% batch-capacity finding (single->4
  streams) does NOT extend to 8 streams. The np8 stacking question's
  product answer: servable (8k only), no throughput stacking beyond np4,
  W4 rate-neutral at 8k.
- Census-status table across cells (the firing x rate pattern):
  np2@32k FIRED -> +11.63% | np2@64k FIRED -> +34.84% | np4@8k FIRED ->
  -0.17% | np8@8k INERT-at-ns8 (partial fires) -> +0.76% — the rate win
  tracks the KV-bound class (32k+ positive; 8k neutral = the gather-tax
  crossover #82 predicted), NOT merely "fired or not".
- FOLLOW-UP STAGED: scripts/w4ext_np8probe.sh (D7's named probe — np8@8k
  zero-config DEBUG=1 n_predict=64, resolves "fires at ns=8" vs "never
  reaches ns=8"; separate OUT-np8probe-1, cited not clobbered; hard-stop
  guarded). Launches after the campaign completes (window permitting;
  firing counts are window-independent — class stamped honestly).
- C_int (96k np2, -c 196608, prompt 98176) STARTED 09:33:56Z (est 2415s,
  remain 12365s) — the counter-hypothesis test (indexer cost growth vs KV
  saving growth in the batch regime). Expected end ~10:14Z.

## D9 — 2026-12-12T10:15Z — CAMPAIGN COMPLETE rc=0: C_int +53.88% — the win GROWS with ctx (the largest measured win in the project)

- C_int (96k np2) COMPLETE, ALL QUIET (5.28-5.50), sibling=no/no, rc 0/0:
  - off_a1 13.225 / off_a2 13.171 -> mean_A 13.198, drift 0.41%
  - on_b 20.309 -> **delta +53.88%** (VERDICT-GRADE-POSITIVE; census
    FIRED ns2=150/300 + SILENT; sha e1fa852d239a86bf 3/3)
  - The counter-hypothesis (W1 indexer-cost class) did NOT cancel the
    batch-regime win at 96k — the KV saving still dominates.
- Campaign rollup (parser output = hand arithmetic, digit-exact):
  C_cont +11.63% POSITIVE | C_ext1 +34.84% POSITIVE | C_int +53.88%
  POSITIVE | C_stack4 -0.17% NEUTRAL (ns=4 FIRES) | C_stack8 +0.76%
  NEUTRAL-rate + MECHANISM-INERT-at-ns8 (REPORT-ONLY/DEFER(census) class
  = the PREREG PIT-CHECK 3 cap — the parser's reason string "census" is
  the pre-registered gate-(iv) failure, annotated not rewritten).
  Window QUIET throughout; zero violators/re-runs; rc=0 partial=0.
- Product statements (same-window np2): 64k-ON 20.718 > 32k-OFF 19.624
  (+5.6%); 96k-ON 20.309 > 32k-OFF (+3.5%); ctx-scaling penalty OFF
  -32.7% (32k->96k) vs ON -8.4% (~3.9x cut). Stacking: capacity
  plateaus np4->np8 (-0.9% same-window OFF). Frontier: 140k x 2 +
  np8/np16 grid NOT servable (honest closes); 96k x 2 is the servable
  batch ceiling on 16 GB.
- Evidence copied to repo: raw/campaign/ (23M — full OUT tree incl.
  per-arm server logs; the record's gate arithmetic recomputes from
  cell_index.csv via w4ext_verdict.py, validated pre-launch against
  #82's committed C3 numbers).
- np8 follow-up probe LAUNCHED 10:14:30Z (OUT-np8probe-1, n_predict=64
  longer census — resolves "fires at ns=8" vs "never reaches ns=8";
  result appended as D10 on completion; the campaign verdicts do NOT
  depend on it — the INERT gate result stands as measured).

## D10 — 2026-12-12T10:2xZ — np8 probe RESOLVED: FIRES-AT-NS8 (430 lines) — the short-census INERT was a slot-trickle artifact

- Probe COMPLETE 10:16:40Z (OUT-np8probe-1, rc 0; evidence raw/np8probe/):
  np8@8k zero-config DEBUG=1 n_predict=64 -> **ns=8 census lines 430**
  (>= 50 gate; = 43 full 8-stream steps x 10 layers), fa_total=900, full
  histogram ns=2 x40 / ns=3 x80 / ns=4 x80 / ns=5 x80 / ns=6 x80 / ns=7
  x70 / ns=8 x430. Probes 5.28/5.31 QUIET, sibling=[].
- MECHANISM RESOLUTION: the W4 path FIRES at full ns=8. The campaign's
  cen_treat INERT-at-ns8 (0 lines at n_predict=16) was the hypothesis-(a)
  slot-trickle artifact — the short census ended before 7-8 slots overlapped
  (the ramp pattern 2->6 confirmed it; the longer census ramps 2->8 and the
  ns=8 phase dominates 430 lines). The hypothesis-(b) class ((T,1)
  dominance) is NOT needed to explain the data. The source check (no ns cap)
  + this probe together close the question.
- C_stack8 annotation (annotate-in-place, never rewrite): the cell's
  MECHANISM-INERT-at-ns8 stamp was the correct GATE MEASUREMENT (the short
  census observed no ns=8 steps); the follow-up probe resolves the
  ambiguity in the favorable direction — at 8k np8 the path fires, and the
  +0.76% NEUTRAL rate is the gather-tax crossover class, not a firing
  failure. The parser SUMMARY (REPORT-ONLY/DEFER(census)) stands as the
  pre-registered gate output; the annotation is the record's truth layer.
- LANE COMPLETE pending: PLAN.md decision entry + PR open (not self-merged).
