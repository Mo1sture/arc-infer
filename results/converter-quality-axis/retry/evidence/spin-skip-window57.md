# Spin-skip window 57 — evidence (2026-12-11)

Skip #9 (after w16, w18, w24, w30, w34, w43, w49, w54). Second spin of the
post-restart build-sycl sequence (LEG 36, child 17566, launched 20:36:53Z
`--chunk 55`; w55+w56 completed and saved at_44/at_45 by 20:49-20:50Z,
then w57 spun).

## Decisive signature (D5e-amendment-v2: two samples + no-progress ≥8 min)

- Sample 1 @ 20:54:17Z (20s window): main 17566 d=1579 ticks (79% of core);
  workers 17582 d=5, 17583 d=0, 17584 d=0 — frozen.
- Sample 2 @ 20:59:46Z (clean 20s window): main 17566 **state=R, 80.3% of
  one core**; 17568 S/0%, 17582 S/2%, 17583 S/0%, 17584 S/0% — frozen.
- No progress: last save at_45 20:49Z → kill 21:00:13Z = **11.2 min**
  (≥8 min criterion). No at_46 at either sample.
- Worker cumulative cross-check: 17583 utime 9247 ticks @20:45 → 14256
  @20:59 (+50 s over 14 min — all of it pre-spin w56 compute; zero since).

## Action + relaunch geometry (verified from imatrix_resume.log)

- 21:00:13Z explicit-PID kill 17566 → 21:00:28Z `crash-relaunch 1/2 from
  imatrix_t2r.gguf.at_45 (C1=91136, k=2)`.
- `LEG 37 launch: --chunk 58 --in-file at_45` — w57 skipped at 0% coverage.
- Stall counter correctly reset (leg made progress: at_44+at_45; death >10 min).

## Coverage + rate observation

- Bank after skip: C1 = 91,136 = **53.6%** of 169,984 (at_43=87,040 after
  w53, at_44=89,088 after w55, at_45=91,136 after w56 — w54 skipped).
- Post-restart spin rate so far: 2 spins in 5 windows processed (w53✓ w54✗
  w55✓ w56✓ w57✗) = 40% — above the 29% historical rate, small-sample;
  no positional pattern (w54 = 2nd window of its leg, w57 = 3rd).
- Projection at 29-40% skip rates: final ≈ 71-77% coverage, completion
  ~00:30-01:00Z, inside the unamended 02:44Z bound.
