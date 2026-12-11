# Spin-skip window 54 — evidence (2026-12-11)

Skip #8 (after w16, w18, w24, w30, w34, w43, w49). First spin of the
post-restart build-sycl leg sequence (LEG 35, child 5533, launched
20:17:19Z `--chunk 53`; w53 completed and saved at_43 at 20:22:51Z,
then w54 spun).

## Decisive signature (D5e-amendment-v2: two samples + no-progress ≥8 min)

| sample (UTC)         | main 5533 utime Δ/20s | 5535 | 5547 | 6076 | 6077 |
|----------------------|-----------------------|------|------|------|------|
| 20:27:01 → 20:27:21Z | d=1587 (79.4% core)   | 0    | 4    | 0    | 0    |
| 20:36:20 → 20:36:40Z | d=1585 (79.25% core)  | 0    | 4    | 0    | 0    |

- Main thread pinned ~79% of one core across both samples (9.3 min apart),
  R-state, wchan=0 — exact match to the observed spin class (single-thread
  spin, workers futex-sleeping).
- No progress: last save at_43 20:22:51Z → kill 20:36:49Z = **13.97 min**
  (≥8 min criterion). No orchestrator progress lines since 20:22:51Z.
- rss stable 5.9 GB, load 1.06 (main-thread-only) at 20:36:22Z watcher line.

## Action + relaunch geometry (verified from imatrix_resume.log)

- 20:36:49Z explicit-PID kill 5533 (TERM) → 20:36:52Z `child exited rc=-15`.
- `crash-relaunch 1/2 from imatrix_t2r.gguf.at_43 (C1=87040, k=1)`.
- `LEG 36 launch: --chunk 55 --in-file at_43 df=48G` — w54 skipped at 0%
  coverage (recorded honestly in the skip tally).
- Stall counter correctly RESET (not fast_noprog): the leg made progress
  (at_43 saved, C1 84,992→87,040) and the death came >10 min after launch —
  spin-skip, not crash-loop.

## Coverage + projection

- Bank after skip: C1 = 87,040 = **51.2%** of 169,984.
- Remaining: w55..w82 = 28 windows. At the observed ~30% spin rate: ~20
  processed → final ≈ 87,040 + 20×2,048 = 128,000 ≈ **75.3%** (range
  65-86% by skip rate). Completion ~23:30-00:30Z, inside the unamended
  02:44Z D5c bound.
