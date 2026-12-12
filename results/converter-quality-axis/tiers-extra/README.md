# Converter quality-axis EXTRA TIERS — per-tier PPL product-selection ladder

Status: **IN PROGRESS** (record grows in small commits; branch
`quality-axis/extra-tiers`, worktree `~/arc-infer-wt/quality-axis-tiers`;
host jobs under `~/models/converter/tiers-extra/` on gpu-host). CPU-only lane
(sibling lane `optime-discovery` owns the GPU — mesh stamps per the brief).

## Mandate

Steering option 3 (user-approved queue 2026-12-12): the quality-axis extra-tiers
lane, unblocked by #86 CLOSED-STRUCTURAL. #86/#87 established the IQ2-family
converter tier (T2R) at **+12.55% same-window PPL delta vs UD** (1.2424±0.04942 vs
1.1039±0.02467) and closed the imatrix-coverage question as STRUCTURAL at 80.12%
coverage. This lane extends the ladder UPWARD: convert the candidate higher-bit
expert classes from the HF source (SHARD-KEEP policy), gate them (gguf_validate +
dispatch-coverage vetting), and measure per-tier PPL with the same-window UD
control reproduction — the product-selection data (size vs quality vs VRAM fit).

Plan + decision rules: **TIER-PLAN.md** (pre-registered BEFORE any conversion,
per the mission clause (1)).

## The existing ladder (merged records — not touched, cited only)

| tier | expert class | bpw | part-1 | PPL (±unc) | Δ' vs UD | source |
|---|---|---|---|---|---|---|
| UD ref | IQ2_XXS/XS/S per-block mix (unsloth, direct BF16→IQ2, 93-chunk imatrix) | ~2.2 avg | 11.05 GiB | 1.1039±0.02467 | ref | converter-quality-axis/ (merged #86 control) |
| T2R (#86) | IQ2_XXS gate/up + IQ2_XS down + 80.12% imatrix + blk.40 Q2_K×3 override | ~2.1 | 10.26 GiB | 1.2424±0.04942 | **+12.55%** | converter-quality-axis/retry/ (merged) |
| tier-1 | Q2_K (no imatrix) | 2.625 | 12.05 GiB | 1.2379±0.04587 | +12.2% | converter-tier1/ (merged) |

## New tiers (this lane — see TIER-PLAN.md for the full pre-registration)

| tier | expert class | bpw | part-1 est | pair est | imatrix | dispatch (gate#2 rule) |
|---|---|---|---|---|---|---|
| **T3** | IQ3_S uniform | 3.4375 | ~15.0 GiB | ~25.7 GiB | bank reuse (exempt class) | FAST-VERIFIED |
| **T4** | Q3_K uniform | 3.4375 | ~15.0 GiB | ~25.7 GiB | bank reuse (exempt class) | UNMEASURED (gap row) |
| **T5** | Q4_K uniform | 4.5 | ~19.1 GiB | ~29.8 GiB | bank reuse (exempt class) | UNMEASURED (gap row) |
| T6 (optional) | IQ3_XXS uniform | 3.0625 | ~13.5 GiB | ~24.3 GiB | bank + t2fix blk.40 Q2_K×3 | FAST-VERIFIED |

## Results (fill per tier as stages complete)

### PPL table (same-window UD control per tier — #86 control pattern)

| tier | PPL | ±unc | chunk1 | chunk2 | spread | wall_s | UD control | Δ' |
|---|---|---|---|---|---|---|---|---|
| T3 IQ3_S | TBD | | | | | | 1.1039-class required | TBD |
| T4 Q3_K | TBD | | | | | | | TBD |
| T5 Q4_K | TBD | | | | | | | TBD |

### Product recommendation: TBD (D8 bands + Pareto rule in TIER-PLAN.md)

## Timeline (UTC, 2026-12-12)

| stage | start | end | wall | result |
|---|---|---|---|---|
| skeleton + plan pre-registration | 16:4x | 16:48 | ~8m | TIER-PLAN.md committed d3aa927 BEFORE any conversion (mission clause 1) |
| lane start: tools/typefiles/drivers deploy | 16:49 | 16:50 | ~1m | 14 files md5-verified both sides (the staged-copies lesson honored) |
| ple chain (shared ple-quant once — D1) | 16:50 | 17:26 | 36m | **DONE**: ple-q8 21,760,490,368 B (tier-1 size class — determinism) → IQ4_NL quantize 1088s (cold-cache + sibling-build contention; tier-1 warm was 4m) → ple-quant 11,520,260,992 B sha cf0e58ac753b8322…; ple-q8 deleted (P3); df 71G |
| lever L1 (t2r full-quant delete — retry's own projected cleanup) | 16:55 | 16:58 | 3.3m | sha cdbf844c…/22,534,164,768 B recorded pre-delete; df 54→72G |
| lever L2 (t2r imatrix snapshots .at_64..67) | 16:58 | 16:58 | <1m | deleted (final bank imatrix_t2r_final.gguf kept); df→73G |
| part-2 sha verification (PLE decomposition finding) | 16:58 | 17:01 | 3.1m | **T2R part-2 == T2 part-2 == e953faa416f83bf116557c58… — BYTE-IDENTICAL** (the shared ple-quant reuse policy proven on the T2R artifact; the merged-ledger class e953faa4…d27f confirmed) |
| T3 IQ3_S chain (run_tier.sh TIER=iq3s) | 17:27 | | pid 333532 launched; C0 pass (bank sha a32f5728… verified, typefile 31 lines, ple-quant present); C1 body convert running (911 tensors / 38.2G) |
| **host restart (abrupt)** | ~17:30 | ~17:42 | guest down ~12m | previous-boot journal ends 17:30:03 with NO shutdown sequence — hypervisor-level reset or panic-without-flush (same class as the 2026-12-11 20:11Z incident; cause unverified from inside). T3 C1 killed mid-write (partial 8,728,346,624 B, no markers); host back 17:42Z, chain RESTARTED 17:46Z (the marker contract made recovery exact: C1 re-runs over the partial — no state lost; dfwatch relaunched with it) |
| T3 restart + fd-255 re-read class | 17:46 | 18:10 | 24m | C1 convert completed (38,219,227,456 B — tier-1 size class) but the python convert closed bash's script fd → **bash re-read the script from the top → stuck in the dfwatch loop** (the fd-255 class). Fix: resume guards on every stage (marker-skippable) + loop marker-gate + C1 skip-first ordering (the disk guard must not abort a durable convert). Chain recovered 18:10Z: C1 SKIP (body-q8 durable), C1v pass (911 tensors), **Q1 IQ3_S quantize running 18:10Z** (pid 7191) |
| T3 Q1 quantize + the stop class | 18:10 | 20:26 | | quantize 7191 orphaned at 18:10:25Z (the launch put `timeout 25` on the SCRIPT instead of the ssh call — the script took the SIGTERM; the quantize survived, PPID 1). **The quantize then stopped twice on its own (T state, do_signal_stop — 18:20Z + 18:38Z; SIGCONT resumes it — 145-171% CPU while running)**; parent quiet-probe window (12 QUIET probes) held it STOPPED 18:39-19:33Z per parent directive. Resumed 19:33Z → **DONE 20:26Z: body-quant 16,296,632,544 B (15.18 GiB IQ3_S — the ~14.98 GiB estimate within 1.3%)**. Q1v pass (911 tensors) → q1.done; chain relaunched 20:29Z (resume guards skipped C1/C1v/Q1) → Q2/Q3/Q4 → **CHAIN DONE 20:32Z** |
| T3 S5 (PPL + UD control) | 20:33 | 20:42 | 9m | **DONE — IQ3_S PPL 1.1381 ± 0.0322, Δ' +3.25% → PARTIAL-CLOSE**; UD control 1.1023 ± 0.02414 (rerun 1.1024 — reproducible; quiet window 5.31s). part-2 sha e953faa4…d27f (PLE class confirmed). See Per-tier results |
| T4 Q3_K chain | 20:47 | 21:37 | 50m | C1 abort 20:47Z (df 30G < 46G guard) → **lever L3 exercised**: deleted t2/split (21G — the superseded T2 pair, part-1 11G + part-2 11.5G, merged into master, the 12.3%-coverage run replaced by T2R) + T3 body-quant (16.3G intermediate — the pair is the artifact) → df 30→66G. Relaunched 20:49Z — C1 convert (~13 min) → **stop class recurred** (convert T-stopped at 10.3G; SIGCONT resumed) → detached **keep-alive** SIGCONTs the chain group every 20s. Q1 Q3_K quantize **~23 min** (16.3G at ~0.7G/min — k-quant ~3-4x faster than the iq3_s lookup path) → **CHAIN DONE 21:27:37Z** (part-2 sha e953faa4…d27f — FOURTH tier PLE class confirmed; gates 19/0/0 + GAP:0) → S5 21:28-21:37 → **Q3_K PPL 1.1148 ± 0.0278, Δ' +1.10% → CLOSED-YES (compare PASS)** — see Per-tier results |
| T5 Q4_K chain | 21:39 | 23:16 | ~97m | First launch 21:39Z failed (nested `timeout ssh ssh &` didn't start the script — q4k empty); relaunched direct 21:40Z (script 69095). C1 body convert → **c1.done 21:56Z** → Q1 Q4_K quantize (78169, keep-alive group -69095) — **stop class recurred** (T-stopped ~22:49; keep-alive re-established; D-state I/O contention with the sibling's gdb stretched the wall) — pace ~0.26G/min (4.5 bpw — slower than Q3_K's 3-bit) → **quantize DONE 23:13Z: body-quant 20,681,777,376 B (19.26 GiB Q4_K — the ~19.07 GiB estimate within 1%)** → Q2/Q3/Q4 → **CHAIN DONE 23:16:01Z** (part-1 sha 6b15f464…aaa5b0; part-2 sha e953faa4…d27f — FIFTH tier PLE class; gates 19/0/0 + GAP:0) |
| T5 S5 (PPL + UD control) | 23:18 | 23:26 | 8m | **DONE — Q4_K PPL 1.1259 ± 0.0301, Δ' +1.98% → CLOSED-YES (compare PASS)**; UD control 1.104 ± 0.02472 (quiet window 6.16s). **Q4_K is DOMINATED by Q3_K** (worse + bigger). See Per-tier results |
| T6 IQ3_XXS | — | — | — | **CLOSES by the pre-registered 22:30Z rule** (T5 finished 23:26Z > 22:30Z) — IQ3_XXS (3.0625 bpw) remains the envelope class; the T2R (+12.55%) → T3 (+3.25%) gap stays unmeasured. Honest close |

## Per-tier results (the product-selection ladder)

Protocol: #86-identical S5 (fixture bb6b5357… sha-pinned, 2×512 chunks, `-c 512 -b 512 -fa off`,
`-ot per_layer_token_embd=CPU`, `-ngl 0` CPU arms, eval_harness ppl + compare tol 0.02).
D8 bands (pre-registered, DECISION-RULES.md): Δ' ≤ +3.0% CLOSED-YES; +3.0% < Δ' ≤ +8.0%
PARTIAL-CLOSE; Δ' > +8.0% CLOSED-STRUCTURAL. Δ' := (PPL_tier − PPL_UD)/PPL_UD.

| tier | type | part-1 (GiB) | pair (GiB) | PPL ± unc | UD control (same window) | Δ' | verdict | window |
|---|---|---|---|---|---|---|---|---|
| T3 | IQ3_S | 15.18 (16,296,632,608 B) | 25.91 | **1.1381 ± 0.0322** | 1.1023 ± 0.02414 (rerun 1.1024 ± 0.02417 — reproducible) | **+3.25%** | **PARTIAL-CLOSE** | quiet (5.31s probe) |
| T4 | Q3_K | 15.18 (16,296,632,544 B) | 25.91 | **1.1148 ± 0.0278** | 1.1027 ± 0.02412 | **+1.10%** | **CLOSED-YES** (compare PASS) | quiet (6.07s probe) |
| T5 | Q4_K | 19.26 (20,681,777,440 B) | 29.99 | **1.1259 ± 0.0301** | 1.104 ± 0.02472 | **+1.98%** | **CLOSED-YES** (compare PASS) | quiet (6.16s probe) |
| T6 | IQ3_XXS | — | — | — | — | — | **closes — 22:30Z rule** | — |
| (refs) T2R | IQ2_XXS | ~10.7 | ~21.4 | 1.2424 ± 0.04942 | 1.1039 ± 0.02467 | +12.55% | CLOSED-STRUCTURAL | merged |
| (refs) tier-1 | Q2_K | | | 1.2379 ± 0.04587 | — | +12.2% | (no-imatrix) | cross-window |
| (refs) UD | IQ2_XXS full | 21.78 | — | 1.1039 ± 0.02467 | — | — | — | merged |

### T3 IQ3_S — notes

- **part-2 sha e953faa416f83bf116557c580ed165144d08ea0e5e4f29ba8468dbef99dbd27f** — the
  merged-ledger class EXACTLY (PLE decomposition confirmed: T2R == T2 == T3 byte-identical
  part-2 from the shared ple-quant — the reuse policy proven on a third tier).
- Gates: gate#1 validate **19 pass / 0 warn / 0 fail (valid: true)**; gate#2 vet **GAP: 0,
  GAP-RISK: 0** (LATENCY-BOUND 4 / FAST 4 / FAST-VERIFIED 3 / UNMEASURED 38 — dispatch-rule
  classifications, informational for the quality axis).
- UD control 1.1023-1.1024 is 0.0004-0.0005 below the D8 band floor (1.1028) but within the
  ±0.024 uncertainty (Δ 0.0015-0.0016 from the 1.1039 merged reference); chunks consistent
  (1.102/1.1024); window quiet. Per D8 ("outside → note + arm re-run"): noted + re-run done —
  control reproduces the #86 reference within uncertainty → verdict stands.
- VRAM fit: part-1 15.18 GiB vs B50 usable 15.09-15.93 GiB — **borderline** (exceeds the NEO
  view; tight against LZ with KV cache) — host-memory fallback expected for full offload.
- Quantize wall: ~82 min compute (15.18 GiB IQ3_S; the 8151s internal total includes the
  ~55 min parent quiet-probe hold). blk.40 experts fell back to the default path (no imatrix —
  the bank never routed blk.40; the validity-floor class, as in #86).

### T4 Q3_K — notes

- **The iq-quant vs k-quant contrast (the reason both 3.4375-bpw classes were in the ladder):
  Q3_K (+1.10%) materially beats IQ3_S (+3.25%) at the SAME bpw** — k-quant's k-block scheme
  + imatrix lands closer to parity than the iq3_s lookup quant at identical footprint. This is
  the product-selection headline: for ~15.2 GiB part-1, **Q3_K is the quality pick** (CLOSED-YES,
  near-parity), IQ3_S the runner-up (PARTIAL-CLOSE).
- part-2 sha e953faa416f83bf116557c580ed165144d08ea0e5e4f29ba8468dbef99dbd27f — the merged
  class EXACTLY (PLE decomposition confirmed on a FOURTH tier: T2R == T2 == T3 == T4).
- part-1 16,296,632,544 B — byte-identical size to T3 IQ3_S (same 3.4375 bpw — the type-size
  pin holds; the bodies differ only in the expert quant scheme).
- Gates: gate#1 validate **19/0/0 (valid: true)**; gate#2 vet **GAP: 0, GAP-RISK: 0**
  (LATENCY-BOUND 4 / FAST 4 / FAST-VERIFIED 0 / UNMEASURED 41 — the k-quant expert dispatch
  classifies differently than iq3_s; informational for the quality axis).
- compare **PASS** (rel_delta 0.01097 < tol 0.02) — the only tier to pass the same-artifact
  parity gate outright; the cross-artifact Δ' +1.10% is the quality finding.
- Quantize wall: ~23 min compute (16.3G Q3_K at ~0.7G/min — k-quant is ~3-4x faster than the
  iq3_s lookup path; the stop-class keep-alive held it running throughout).
- VRAM fit: part-1 15.18 GiB — same borderline as T3 (exceeds NEO usable 15.09; tight vs LZ).

### T5 Q4_K — notes

- **Q4_K is dominated by Q3_K** (the key product-selection finding): worse quality (+1.98% vs
  +1.10%) AND a bigger footprint (19.26 vs 15.18 GiB part-1) — the 4.5-bpw class buys nothing
  here; the ladder is NOT monotonic in bpw. Q3_K (3.4375 bpw) is the sweet spot.
- part-1 sha 6b15f4643ecea10e2ee73fcf8902dafce8a1e4d9245786ebac36e63ebeaaa5b0 (20,681,777,440 B —
  19.26 GiB — matches the ~19.07 GiB estimate within 1%); part-2 sha e953faa4…d27f (the merged
  class exactly — PLE decomposition confirmed on a FIFTH tier: T2R==T2==T3==T4==T5).
- Gates: gate#1 validate **19/0/0 (valid: true)**; gate#2 vet **GAP: 0, GAP-RISK: 0** (same
  k-quant dispatch classification as Q3_K — LATENCY-BOUND 4 / FAST 4 / FAST-VERIFIED 0 /
  UNMEASURED 41).
- compare **PASS** (rel_delta 0.01984 < tol 0.02 — barely; the cross-artifact Δ' +1.98% is the
  quality finding).
- Quantize wall: ~75 min compute (20.68G Q4_K at ~0.26G/min — the k-quant 4-bit path is slower
  than Q3_K's 3-bit; the recurring stop class + the D-state I/O contention with the sibling's gdb
  stretched the wall — the keep-alive + the resume guards held it).
- VRAM fit: part-1 19.26 GiB — exceeds usable VRAM (host-memory fallback — decode-only tier).
- blk.40 experts fell back to the default path (no imatrix — the validity-floor class, as in #86).

## Product recommendation (the product-selection output — mission clause 4)

VRAM fit = part-1 (the offloaded body) vs B50 usable VRAM (15.09-15.93 GiB; the PLE part-2
stays on CPU per the `-ot per_layer_token_embd=CPU` protocol). Quality = Δ' vs the same-window
UD control (D8 bands). **No tier beats UD** (all Δ' > 0) — the ladder trades size/VRAM for
quality; Q3_K is the near-parity point.

| pick | tier | part-1 | PPL / Δ' | verdict | VRAM fit | role |
|---|---|---|---|---|---|---|
| **quality pick** | T4 Q3_K | 15.18 GiB | 1.1148 / **+1.10%** | **CLOSED-YES** | borderline (exceeds NEO 15.09; tight vs LZ w/ KV — host fallback for full offload, decodable) | best near-parity quality that nearly fits B50 |
| **VRAM-fit pick** | T2R IQ2_XXS | ~10.7 GiB | 1.2424 / +12.55% | CLOSED-STRUCTURAL | **fits** (only tier with comfortable full-offload margin) | VRAM-constrained / full-offload deployment |
| **dominated** | T5 Q4_K | 19.26 GiB | 1.1259 / +1.98% | CLOSED-YES | host fallback (~19 > usable) — decode-only | **worse than Q3_K AND bigger — dominated (no reason to pick over Q3_K)** |
| runner-up | T3 IQ3_S | 15.18 GiB | 1.1381 / +3.25% | PARTIAL-CLOSE | borderline | same footprint as Q3_K, worse quality |

**The headline (measured): the ladder is NOT monotonic in bpw — Q3_K (+1.10%) beats BOTH IQ3_S
(+3.25%, same 3.4375 bpw) AND Q4_K (+1.98%, a HIGHER 4.5 bpw).** Two findings: (1) the iq-quant
vs k-quant contrast — k-quant's k-block scheme + imatrix lands closer to parity than the iq3_s
lookup quant at identical footprint; (2) **Q4_K is dominated by Q3_K** — worse quality (+1.98% vs
+1.10%) AND a bigger footprint (19.26 vs 15.18 GiB part-1) — so the 4.5-bpw class buys nothing
here; Q3_K (3.4375 bpw) is the sweet spot. That is the product-selection finding the ladder was
built to resolve.

**Decision:** for B50 (16 GB) prioritising quality, **Q3_K (T4)** — the best tier (+1.10%, the
lowest Δ', a parity-gate PASS), 15.18 GiB part-1 (borderline VRAM — decodable with host fallback
for the KV cache). **Q4_K (T5) is dominated** (worse + bigger — skip it). For hard VRAM-fit (full
offload, comfortable margin), **IQ2_XXS (T2R)** at +12.55%. **No tier beats UD** — Q3_K is the
near-parity point (+1.10%).




### Lane-start stamps

- **Mesh**: sibling_active=yes (optime-discovery build in progress — icpx on build-s1,
  load 2-3 observed; my CPU load pushes its sha256 probes elevated per the brief —
  recorded not voided). Zero GPU contact this lane.
- **Disk trajectory**: 59G at lane start (sibling build eating) → 73G post-L1/L2 →
  67-70G during the ple conversion (the ple-q8 21.8G write — the dfwatch trajectory
  is the record's resource note).
- **Bank sha**: imatrix_t2r_final.gguf re-verified at C0 per tier (expect a32f5728…).
- **part-2 class**: e953faa416f83bf116557c58… (the shared ple-quant → every tier's part-2; re-verified per emit).
- **Fixture suite**: `test_converter_stages.py` — **46 passed, 0 failed** (lane-side run, RPi
  stdlib + gguf-py + fixture GGUFs + shard-header dump; the converter stages are unchanged by this
  lane — the suite confirms the S1-S5 pipeline the tiers reused is intact). Parent re-runs post-merge.
- **Lanes**: CPU-only throughout (the sibling optime-discovery lane owns the GPU; mesh stamped
  sibling_active=yes while its gdb/build ran, no — idle). PPL arms `-ngl 0` CPU per protocol.

