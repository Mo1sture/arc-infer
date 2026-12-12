# PR description draft — w4-ext (finalize on campaign completion)

**Title**: w4-ext: W4 extension lane — frontier map + verdict-grade A/B: +34.84% @64k np2 (the win GROWS with ctx); 140k-x2 + np8/np16 grid cells not servable on 16 GB

**Body**:

W4 EXTENSION lane (the steering decision recorded in docs/PLAN.md at e9362af):
map the feasible (ctx,np) frontier beyond 32k, then verdict-grade on-vs-off
A/B on the feasible cells, on the #90-flipped zero-config build.

## (a) Frontier map (committed BEFORE measurement — FRONTIER-MATH.md prediction, 14/15 class-correct)

Measured bracket: **servable total-KV budget > 196,608 and <= 262,144 tokens**
(KV 20-22 KiB/token class above the ~11 GiB body on 16 GB). Servable: 32k x 2,
32k x 4, 64k x 2, 96k x 2, 140k x 1, 8k x 8, 8k x 4. NOT servable (honest
closes): **140k x 2** (the mission's headline batch cell), every np4+ at 64k+,
ALL np8 at grid ctx, ALL np16. Failure mode stamped (memory-fit class:
"failed to create context" at load). Sweep rc=0, 29/30 probes QUIET,
zero-config env proof on every cell.

## (b) Verdict-grade A/B (zero-config TREAT vs explicit-0 CTRL, A-B-A, aggregate basis)

| cell | geometry | delta | verdict |
|---|---|---|---|
| C_cont | 32k x 2 | +11.63% (+14.24% piggyback) | VERDICT-GRADE-POSITIVE — PIT-CHECK 2: reproduces #82 C3 +13.44% band; sha e1fa852d239a86bf 4/4 = #82 continuity |
| C_ext1 | 64k x 2 | **+34.84%** | **VERDICT-GRADE-POSITIVE** — exceeds #82's +13-18% @32k band; the win GROWS with ctx (KV-share hypothesis confirms) |
| C_stack4 | 8k x 4 | -0.17% | VERDICT-GRADE-NEUTRAL (ns=4 FIRES 100 lines; continuity with #82 C2 -0.74%) |
| C_stack8 | 8k x 8 | +0.76% | NEUTRAL rate + MECHANISM-INERT-at-ns8 (0 ns=8 census lines; partial batches ns2-6 fire; no source cap; follow-up probe named) |
| C_int | 96k x 2 | **+53.88%** | **VERDICT-GRADE-POSITIVE** (census FIRED+SILENT; sha 3/3) — counter-hypothesis did NOT cancel the batch win at 96k |

All rate arms QUIET (probes 5.26-5.71; zero violators/re-runs); control
anchor 44.72 (quiet-band 44.02-44.97); drifts 0.11-0.41%; tokens_sha
identity per cell (e1fa852d239a86bf = #82 C3 continuity); census
FIRED+SILENT gates on 4/5 cells (C_stack8 short-census INERT-at-ns8 ->
RESOLVED by the named follow-up probe: FIRES-AT-NS8 430 lines —
slot-trickle artifact; raw/np8probe/).

## (c) Product metrics

Aggregate batch throughput + per-slot rates + tokens_sha determinism (W3
identity holds in every cell) + tok/J (report-only, whole-arm basis stamped —
prefill-energy-dominated at n_predict=128, not comparable to single-stream
bench class).

## Stacking ledger (the honest band)

- The win grows with ctx: +11.63% @32k -> +34.84% @64k -> +53.88% @96k
  (np2, verdict-grade, zero-config). 96k-ON (20.309) > 32k-OFF (19.624)
  by +3.5%; ctx-scaling penalty cut ~3.9x by W4 (-8.4% vs -32.7% OFF).
- 64k-ON (20.718) > 32k-OFF (19.624) by +5.6% — W4 ON serves 64k at MORE
  aggregate throughput than 32k without it; ctx-doubling cost cut ~3.3x by
  W4 (-6.5% vs -21.7%).
- 8k class neutral (gather-tax crossover, #82 predicted + measured).
- np8 stacking: capacity PLATEAUS np4->np8 (-0.9% same-window OFF); the
  +8.6% batch-capacity finding does not extend to 8 streams.
- 140k batch: NOT servable at np2 on 16 GB (frontier close); 140k remains
  single-stream-servable (F140_1 FEASIBLE; W1's +2.2% single-stream neutrality
  stands — this lane extends the BATCH component only).
- np8 firing: FIRES at full ns=8 (follow-up probe, 430 lines) — the 8k
  neutrality is the gather-tax crossover, not a firing failure.
- Exit anchor: unchanged (~45 t/s single-stream orthogonal); this lane
  extends the W4 batch-win component the anchor already includes.

## Provenance

Tree b2f3b8b0d (fep2-codebook-dot + W4/T-flip/master-flip stack — undisturbed);
server ee3cc12620d96091 / bench 52d955d26c0418 / lib f38354fdd13ecff1 (#90
flipped build — verified, NOT rebuilt); model 514843cfeff9b3d6. Raw evidence:
results/sparse-fa-w4-ext/raw/{frontier,frontier-2,campaign} + host OUT trees.
Gate arithmetic recomputable from committed CSVs via scripts/w4ext_verdict.py
(dry-run-validated against #82's committed C3 numbers pre-launch).

PR: NOT self-merged — parent verifies (3-dot diff, merge-tree, arithmetic
recomputation from committed raw logs, label discipline).
