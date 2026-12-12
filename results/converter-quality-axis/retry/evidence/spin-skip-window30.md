# Spin-skip events #4 — corpus window 30 (2026-12-11, leg 4 → leg 5)

Same established pattern as w16/w18/w24 (see spin-skip-window24.md for the full
template); compact record:

- 15:49:30 `.at_25` save (= window 29 completion; leg-4 cadence ~6.5 min/window
  held: at_21→at_25 = w25-w29) — window 30 begins; spin from window onset
  (the w16/w18/w24 pattern: spins begin at/near window start).
- 15:51:31 poll: decisive signature (main 77.7-78.9% R/wchan=0; heavy workers
  209650/209651 0/0 frozen ×2 samples; load 1.45) — no-progress 2.2 min < 8-min
  eligibility → observation logged, not killed (amendment v2 guard).
- 16:00:18 poll: eligibility met (signature 2nd consecutive observation: main
  80.1-80.8% R/wchan=0, workers 0/0; no-progress 11.2 min ≥ 8; leg age > 5 min)
  → kill within poll per amendment v2.
- 16:01:26 manual explicit-PID kill (209634): TERM ignored (class behavior),
  KILL follow-up, dead-confirmed.
- 16:01:37 orchestrator D5e: `crash-relaunch 1/2 from at_25 (C1=50176, k=5)` →
  sibling-check clear → **LEG 5 launch `--chunk 31 --in-file at_25`** (25+5+1 —
  window 30 skipped). Leg-5 D2 lines verified: `removing initial 31 chunks
  (63488 tokens)` / `computing over 52 chunks`; child 249783.

## Ledger impact

- Window 30 = spin-SKIP (0%); coverage projection 50,176 + 52×2,048 (w31-82) =
  **156,672 tokens = 92.16% of corpus** if no further skips.
- This-run skip tally: **4 skips (w16, w18, w24, w30) in 13 position tests =
  31%**. ETA arithmetic at 31%: ~36 healthy × 6.5 min + ~16 skips × ~12 min
  ≈ 7.1 h from 16:02 → ~23:05Z imatrix-complete + ~1.5 h tail → ~00:35Z,
  inside the 02:44Z outer bound with ~2 h margin.
- Detection latency observed: 11 min (w30: onset 15:49:30 → kill 16:01:26 —
  first observation poll at 2.2 min was ineligible, second at 11.2 min killed).
  The 8-min eligibility guard + 10-min poll cadence bound the cost at ~11-15
  min/spin — amendment v2 working as designed.
- Signature specificity now 4/4 spins (main ≥77.7% R/wchan=0 + all workers
  ≤7 ticks frozen) vs 0 healthy-poll occurrences (workers ≥14% active in every
  healthy sample of this run). Zero false positives so far.
