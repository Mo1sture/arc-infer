# Spin-skip event #5 — corpus window 34 (2026-12-11, leg 5 → leg 6) — compact record

Pattern as established (w16/w18/w24/w30 evidence files; full template in
spin-skip-window24.md):

- 16:20:43 `.at_28` (= window 33 completion; leg-5 cadence held ~6.5 min) —
  window 34 begins; spin from onset (pattern: all 5 skips began at/near window start).
- 16:27:35 poll: decisive signature (main 79.3-80.2% R/wchan=0; workers 0/0 ×2) —
  no-progress 7.5 min < 8 → ineligible by 30 s (observation logged).
- 16:31:10 re-poll: eligibility met (3rd consecutive decisive observation;
  no-progress 11.0 min ≥ 8) → kill within poll (amendment v2).
- 16:32:16 explicit-PID kill (249783): TERM ignored → KILL → delayed death rc=-15.
- 16:32:44 D5e: `crash-relaunch 1/2 from at_28 (C1=56320, k=3)` →
  **LEG 6 `--chunk 35 --in-file at_28`** (31+3+1 — window 34 skipped); D2 lines
  verified (71680 tokens removed / 48 chunks); child 275900.

## Ledger

- Window 34 = spin-SKIP (0%); coverage projection 56,320 + 48×2,048 (w35-82) =
  **154,624 tokens = 90.96%** if no further skips.
- Tally: **5 skips (w16, w18, w24, w30, w34) in 16 position tests = 31%**.
  Observed spacing 2/6/6/4 windows — roughly 1 per 4-5 windows; ETA at that
  rate ≈ 6.3 h from 16:33 → ~22:55Z imatrix + tail → ~00:25Z (inside 02:44Z).
- **Position-parity observation (upstream-note material)**: every observed spin
  position in this run is EVEN (16, 18, 24, 30, 34) + the historical w12; the
  only odd one is w1 (the deterministic-class position). 6/7 even — small
  sample, possibly cache/buffer-alignment related; NOT actionable here
  (parity-skipping would halve coverage) but worth the upstream defect note.
- Detection latency this event: 11.5 min (onset 16:20:43 → kill 16:32:16);
  the quick-re-poll (vs waiting for the regular cadence) saved ~6 min —
  adopted as standard practice when a poll lands just below eligibility.
