# w4-remaining-cells — W4 frontier completion: verdict-grade A/B on the remaining servable cells

**Lane**: W4 remaining-cells (GPU lane) — the steering decision recorded in the
docs/PLAN.md decision log at e967e7b ("W4 remaining cells lane dispatched").
**Branch**: `w4/remaining-cells` (base e967e7b = master). Host gpu-host
(B50 16 GB, KVM guest, xe driver). Sibling lanes at dispatch: fusion stage 1
(active, testing on the shared tree) + MTP fused draft-verify.

## Mission (from the dispatch brief)

Finish the W4 frontier from #91 (results/sparse-fa-w4-ext/): verdict-grade
on-vs-off A/B on the servable cells #91 mapped but didn't measure —

1. **140k x1** — the single-stream headline cell (F140_1 FEASIBLE in the #91
   frontier sweep; the 140k batch cell closed not-servable at np2, so the 140k
   class lives here, single-stream).
2. **8k x8 / 8k x4** — the np8 cells that fit (the +8.6% batch-capacity finding
   stops at 4 streams — np8 capacity plateaus np4; verify the 8k np8 cells
   against that plateau).

## Measurement base (stamped at campaign start)

- **Tree**: `~/llama.cpp_mainline` @ `99b823190` branch `fusion/stage1` — the
  W4 flip (`f6661b76a`, default ON, #90 zero-config state) + the fusion stage-1
  commit on top (shexp router gate row + indexer q/k merge; knobs
  `GGML_SHEXP_FUSED` / `GGML_INDEXER_QK` default ON, mid-verification by the
  fusion lane).
- **Binary**: a SNAPSHOT of the tree build (`~/arc-infer-w4-rem/bin/`, the
  2026-12-12T22:29-22:36Z build) — server `a87ee1e671c85dda`, bench
  `5c7bba38b8e44d96`, lib `59c2c32dc76f8bfa` — pinned for the campaign
  (the sibling fusion lane may rebuild the shared tree mid-campaign; RUNPATH
  is absolute, so `LD_LIBRARY_PATH` prepend wins resolution).
- **Fusion pins**: `GGML_SHEXP_FUSED=0` + `GGML_INDEXER_QK=0` on EVERY arm
  (both modes) — parity with #91's PRE-fusion base (eager gate + two-GEMV
  paths), so the A/B isolates W4 on the same base that produced the #91
  frontier and the 8k numbers are directly comparable to C_stack4/C_stack8.
  The control anchor doubles as the base-parity check (#91 quiet band 44-45).
- **Model**: `Qwen4-35B-A3B-UD-IQ2_XXS` part-1 sha `514843cfeff9b3d6`
  (identical to #91).
- **Arms**: TREAT = zero-config (both sparse knobs UNSET — the #90 shipping
  default under test; `GGML_SYCL_FEP2=0` pinned); CTRL = `GGML_SYCL_SPARSE_FA=0`
  explicit. Per-arm /proc/PID/environ capture (incl. the fusion pins).
- **Gate**: QUIET window (sha256-1GB probe, 2 consecutive <= 6.2s); classes
  QUIET <=6.2 / MARGINAL <=8.7 / DEGRADED <=13.0 / CONTENDED >13.0; verdict-
  grade iff every rate arm post-probe QUIET + drift <= 10% + control anchor
  healthy + census gates + rc 0/0 (the #91 PREREG rule, unchanged).

## Record structure

| file | content | status |
|---|---|---|
| `README.md` | this index + verdicts + frontier completion | SKELETON |
| `raw/campaign/` | host OUT-remaining-1 copy (evidence) | planned |
| `scripts/w4rem_campaign.sh` | the lane campaign script (diffs vs #91 documented in-file) | committed |

## Cells + verdicts (filled as the campaign lands)

Campaign: `~/arc-infer-w4-rem/OUT-remaining-1`, launched 2026-12-12T23:56:23Z,
cells `R140_1:1:143360 R08_8:8:8192 R08_4:4:8192`, piggyback `R140_1`
(the headline cell carries the second ON arm for determinism).

| cell | geometry | off (agg t/s) | on (agg t/s) | drift | delta | verdict |
|---|---|---|---|---|---|---|
| R140_1 | 140k x 1 | pending | pending | | | |
| R08_8 | 8k x 8 | pending | pending | | | |
| R08_4 | 8k x 4 | pending | pending | | | |

## Expected answers (pre-registration, from the cited records)

- **140k x1**: W1 measured +2.2% at 140k single-stream (drift 7.6%, inside the
  A-A noise band — VERDICT-GRADE borderline: no meaningful speedup; the 140k
  dense KV read is ~87 ms/token of a ~87 ms/token budget — decode is not
  KV-bound single-stream). The W4 path FIRES at np1 on every decode step
  (the T=1 solo-tail path is the np1 path — VERIFY2 A7: 150 ns=1-format
  census lines at np1). Expected verdict: NEUTRAL, confirming the W1 answer
  on the flipped build + census FIRED at ns=1.
- **8k x8 / x4**: #91 measured C_stack4 -0.17% (FIRED) / C_stack8 +0.76%
  (FIRES-AT-NS8 per the named follow-up probe) — NEUTRAL, the gather-tax
  crossover at short ctx. Expected: neutral again, + the plateau check
  (np8 agg ~= np4 agg, the -0.9% plateau of #91 — the +8.6% capacity finding
  stops at 4 streams).
- **Frontier completion**: with these cells measured, every servable cell of
  the #91 frontier map has a verdict-grade A/B: 32k x2 (+11.63%), 64k x2
  (+34.84%), 96k x2 (+53.88%), 8k x4/x8 (neutral), 140k x1 (this lane).

## Plain-English breakdown (appended per stage)

pending