# Spin-skip window 59 — evidence (2026-12-11)

Skip #10 (after w16, w18, w24, w30, w34, w43, w49, w54, w57). Third spin of
the post-restart build-sycl sequence (LEG 37, child 34268, launched
21:00:28Z `--chunk 58`; w58 completed and saved at_46 at 21:06:30Z, then
w59 spun).

## Decisive signature (D5e-amendment-v2: two samples + no-progress ≥8 min)

- Pre-spin reference @ 21:09:38Z: main 22% R + workers 34284/34285 active
  19-20% — healthy compute (spin onset between 21:09 and 21:18).
- Sample 1 @ 21:18:07Z: main 34268 **R / 80% of core**; 34270/34283/34284/
  34285 all S / 0% — frozen. No at_47.
- Sample 2 @ 21:21:53Z: identical (main R/80%, all workers S/0%). No at_47.
- No progress: last save at_46 21:06:30Z → kill 21:22:17Z = **15.8 min**
  (≥8 min criterion; both samples inside the no-progress window).

## Action + relaunch geometry (verified from imatrix_resume.log)

- 21:22:17Z explicit-PID kill 34268 → 21:22:32Z `crash-relaunch 1/2 from
  imatrix_t2r.gguf.at_46 (C1=93184, k=1)`.
- `LEG 38 launch: --chunk 60 --in-file at_46` — w59 skipped at 0% coverage.
- Stall counter correctly reset (leg made progress: at_46; death >10 min).

## Coverage + rate observation

- Bank after skip: C1 = 93,184 = **54.8%** of 169,984.
- Post-restart spin rate: 3 spins / 7 windows processed (w53✓ w54✗ w55✓
  w56✓ w57✗ w58✓ w59✗) = 43% — above the 29% historical rate; small
  sample, no positional pattern (2nd/3rd/4th windows of their legs).
- Projection at 29-43% skip rates: final ≈ 68-75% coverage, completion
  ~00:35-01:30Z, inside the unamended 02:44Z bound (bound-stop would still
  be ≥50%-eligible).
