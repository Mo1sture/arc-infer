# Spin-skip event #7 — corpus window 49 (2026-12-11, leg 7 → leg 8) — compact

- 18:07:44 `.at_41` (= w48 completion) — window 49 begins; spin from onset.
- 18:18:11 poll: eligibility at FIRST observation (main 80.2-80.3% R/wchan=0,
  workers 0/0 ×2, no-progress 11.1 min ≥8, load 1.08) → kill within poll (v2).
- 18:19:17 explicit-PID kill (342040): TERM ignored → KILL → delayed death.
- 18:19:46 D5e: `crash-relaunch 1/2 from at_41 (C1=82944, k=5)` →
  **LEG 8 `--chunk 50 --in-file at_41`** (44+5+1 — w49 skipped); verified
  102400-tokens-removed / 33-chunk geometry; child 385632.
- Ledger: w49 = SKIP (0%); projection 82,944 + 33×2,048 = **150,528 = 88.55%**;
  bank 82,944 (48.8% of corpus) at 18:20Z. Tally **7/24 = 29%** (spacing
  2/6/6/4/9/6). ETA ≈ 4.5h → ~22:50Z imatrix + tail → ~00:20Z (inside bound).
  Detection latency 11.5 min. Parity: w49 odd — parity hypothesis fully retired.

---
# ADDENDUM — spin-skip event #8 (window 51, leg 8 → leg 9), 18:37:18Z
- 18:25:28 `.at_42` (= w50 completion) — w51 begins; spin from onset.
- 18:27:53 poll: signature observed, no-progress 3.4 min < 8 → ineligible (logged).
- 18:34:47 poll: eligibility (2nd decisive observation, main 78.4-80.4% R/wchan=0,
  workers 0/0, no-progress 9.8 min; RSS 6.2→2.9 GB drop pattern) → kill within poll.
- 18:36:42 explicit-PID kill (385632): TERM ignored → KILL → delayed death.
- 18:37:18 D5e: `crash-relaunch 1/2 from at_42 (C1=84992, k=1)` → **LEG 9
  `--chunk 52 --in-file at_42`** (50+1+1 — w51 skipped); child 394529; geometry
  lines verified (106496 tokens removed / 31 chunks).
- Ledger: w51 = SKIP (0%); bank 84,992 = **50.0% of corpus** (halfway); projection
  84,992 + 31×2,048 = **148,480 = 87.35%**. Tally **8/27 = 30%**. Spin spacing
  recently tightened to ~2 windows (w49→w51): if the ~50% rate held, ETA ~23:40Z
  imatrix + tail → ~01:10Z (inside the 02:44Z bound); the outer bound arbitrates
  honestly if it worsens (stop-and-use-partial at reached coverage — valid outcome).
