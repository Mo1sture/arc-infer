# sparse-fa-w4-ext — W4 EXTENSION lane: 64k-140k batch frontier + verdict-grade on-vs-off A/B

**Lane**: W4 extension (GPU lane) — the steering decision recorded in the
docs/PLAN.md decision log at e9362af (2026-12-12 07:5xZ entry, OPTION 1).
**Branch**: `sparse-fa/w4-ext` (base e9362af = master). **Sole host-GPU lane**
at dispatch (cap 3, 1 lane dispatched); host gpu-host (B50 16 GB, KVM
guest, xe driver).
**Measurement base**: host `~/llama.cpp_mainline/build-sycl` — the flipped
build (#90): server `ee3cc12620d96091`, bench `52d955d26c0418`, lib
`f38354fdd13ecff1` (verified at lane start 2026-12-12T08:1xZ). Tree
`b2f3b8b0d` branch `fep2-codebook-dot` + W4/T-flip/master-flip working stack
(shared state — NOT disturbed; tree used as-is per dispatch brief).

## Mission (from the dispatch brief)

ONE verdict-grade measurement campaign extending the W4 sparse-FA batch win
beyond 32k:

- (a) MAP THE FEASIBLE (ctx, np) FRONTIER FIRST — KV-memory math for ctx
  {32k anchor, 64k, 96k, 140k} x np {2,4,8} (np16 only if it fits) on 16 GB
  with the ~11 GiB model body resident. Commit the frontier map BEFORE
  measurement; infeasible cells recorded honestly (the product question is
  what the engine can actually serve).
- (b) VERDICT-GRADE on-vs-off A/B on feasible cells, focus 64k-140k (the
  kernel FIRES at 140k per the W1 ladder — results/kernel-sparsefa-impl/;
  KV-bound share grows with ctx -> the win may exceed the +13-18% @32k band
  of #82) + np8+/higher-concurrency stacking on the +8.6% batch-capacity
  finding.
- (c) PRODUCT METRICS: AGGREGATE batch throughput (total tok/s across slots)
  + per-slot rates + tokens_sha determinism across arms (W3 identity) +
  tok/J if power-rail watchers run (1 Hz sysfs energy counters).

## Knob state (as of dispatch)

BOTH defaults ON — master `GGML_SYCL_SPARSE_FA` (#90 flip, lib
f38354fdd13ecff1) + T-knob `GGML_SYCL_SPARSE_FA_T` (#84).

- **TREAT arm = ZERO-CONFIG**: both knobs UNSET; `GGML_SYCL_FEP2=0` pinned
  (F-EP2 default-off parity). Env exported INSIDE the detached launcher
  (the missing-export trap). Per-arm /proc/PID/environ capture proves the
  effective knob state.
- **CTRL arm = `GGML_SYCL_SPARSE_FA=0` explicit** (T left at its flipped
  default — inert when the master is off; #90 Z2 pattern).

## Record structure (grows in small commits)

| file | content | status |
|---|---|---|
| `README.md` | this index + verdicts + conversion band + stacking ledger | SKELETON |
| `FRONTIER-MATH.md` | KV-memory frontier math, committed BEFORE measurement | planned |
| `PREREG.md` | pre-registered decision rules (gates, thresholds, DEFER, hard-stops) | planned |
| `IMPL-LOG.md` | lane journal (stage-by-stage, small entries) | D0 |
| `raw/frontier/` | frontier sweep evidence (host OUT tree copy) | planned |
| `raw/campaign/` | A/B campaign evidence | planned |
| `raw/verdict/` | gate arithmetic recomputation inputs | planned |

Lane scripts: `scripts/w4ext_frontier.sh` (sweep) + `scripts/w4ext_campaign.sh`
(A/B campaign) + `scripts/w4ext_verdict.py` (position-based gate parser —
the #89/#90 CSV schema quirk). Host working dir: `~/arc-infer-w4-ext/`
(own tree — never a sibling's evidence tree).

## Verdicts (filled as stages land)

- Frontier map: TBD
- Per-cell verdicts: TBD
- Gate arithmetic: TBD (recomputable from committed raw logs)

## Plain-English breakdown (two-audience rule — appended per stage)

TBD
