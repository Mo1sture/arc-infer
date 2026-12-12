# Spin-skip event #6 — corpus window 43 (2026-12-11, leg 6 → leg 7) — compact record

Pattern as established (w16/w18/w24/w30/w34 evidence files):

- 17:25:30 `.at_36` (= window 42 completion; leg-6 cadence held ~6.5-7 min) —
  window 43 begins; spin from onset.
- 17:33:25 poll: **eligibility met at first observation** — decisive signature
  (main 80.7-81.4% of one core, R/wchan=0; workers 275916/275917 0/0 frozen ×2
  samples; load 1.02) + no-progress 8.5 min ≥ 8 → kill within poll (v2).
- 17:34:34 explicit-PID kill (275900): TERM ignored → KILL → delayed death.
- 17:35:03 D5e: `crash-relaunch 1/2 from at_36 (C1=72704, k=8)` →
  **LEG 7 `--chunk 44 --in-file at_36`** (35+8+1 — window 43 skipped); D2 lines
  verified (90112 tokens removed / 39 chunks); child 342040.

## Ledger

- Window 43 = spin-SKIP (0%); coverage projection 72,704 + 39×2,048 (w44-82) =
  **152,576 tokens = 89.76%** if no further skips. Mid-run status: 72,704
  tokens (42.8% of corpus) banked at 17:35Z.
- Tally: **6 skips (w16, w18, w24, w30, w34, w43) in 21 position tests = 29%**;
  spacing 2/6/6/4/9 windows. ETA ≈ 5.3 h from 17:35 → ~22:55Z imatrix + tail
  → ~00:25Z (inside the 02:44Z outer bound, ~2.3 h margin).
- **Parity observation RETIRED**: w43 is ODD — the 6/7-even pattern was a
  small-sample artifact (the README/evidence note stands as an observation,
  now corrected by this event; no parity-based action was ever taken).
- Detection latency this event: 9.0 min (onset 17:25:30 → kill 17:34:34) —
  best of the run (first-observation eligibility).
