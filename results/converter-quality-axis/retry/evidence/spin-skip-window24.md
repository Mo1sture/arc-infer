# Spin-skip event — corpus window 24 (2026-12-11, leg 3 → leg 4) — THIRD skip; FIRST under amendment v2

Executed 15:16:55Z — the first kill under the committed amendment-v2 rule
(decisive in-poll signature → kill within the poll; no 2-poll wait).
Timeline (all UTC):

| time | event |
|---|---|
| 15:01:24 | `.at_20` save (= window 23 completion; leg-3 cadence stable ~6.5 min/window: at_16→at_20 = w19-w23) — window 24 begins |
| 15:06:26 | poll: **decisive signature present** (main 81-82% of one core, R/wchan=0; heavy workers 168899/168900 0/0 frozen on both 30 s samples; load 1.05) — no-progress 4.5 min < 8-min eligibility → NOT killed (v2 guard), observation logged |
| 15:15:22 | poll: **eligibility met** (signature 2nd consecutive observation: main 79.6-81.6% R/wchan=0, workers 0/0 ×2 samples; no-progress 14.9 min ≥ 8; leg age > 5 min) → kill within poll per amendment v2 |
| 15:16:34 | manual explicit-PID kill (168883): TERM ignored (class behavior — as w16), KILL follow-up, delayed death rc=-15 |
| 15:16:55 | orchestrator: `crash-relaunch 1/2 from at_20 (C1=39936, k=5)` → sibling-check clear → **LEG 4 launch `--chunk 25 --in-file at_20`** (19+5+1 — window 24 skipped) |
| 15:17 | leg-4 D2 lines verified: `removing initial 25 chunks (51200 tokens)` / `computing over 58 chunks`; child 209634 |

## Ledger impact

- **Window 24 = spin-SKIP (0%)**; coverage projection 39,936 + 58×2,048 (w25-82)
  = **158,720 tokens = 93.37% of corpus** if no further skips.
- This-run skip tally: **3 skips (w16, w18, w24) in 10 position tests = 30%** —
  the rate is running above the historical ~12-18%; ETA arithmetic at 30%:
  ~41 healthy windows × 6.5 min + ~17 skips × ~15 min ≈ 8.7 h from 15:17 →
  ~00:00Z imatrix-complete + ~1.5 h tail → ~01:30Z, INSIDE the 02:44Z outer
  bound with margin. The amendment-v2 immediate-kill path is what keeps it there
  (v1's 2-poll+40-min path would cost ~30-40 min/skip → ~02:30-03:00Z, at/over
  the bound).
- Detection-latency floor = poll cadence (~10 min): a spin starting just after a
  poll is first observable at no-progress ≥ 8 min on the following poll (~15 min
  cost); mid-interval starts cost ~8-13 min. Average ~13-15 min — accepted.
- Signature specificity holds: 3/3 spins showed main ≥78% R/wchan=0 + ALL
  workers ≤6 ticks frozen; every healthy poll this run showed workers ≥14%
  active. Zero false positives, zero missed marginal cases so far.
