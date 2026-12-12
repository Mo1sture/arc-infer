# Spin-skip window 80 — evidence (2026-12-12)

Skip #12 total (pre-restart: w16,18,24,30,34,43,49; post-restart: w54,57,
59,67,+this). LEG 39 child 103520 (launched 21:22:32Z `--chunk 60`; w60-w66,
w68-w79 completed and saved at_47..at_65, then w80 spun).

## Decisive signature (D5e-amendment-v2)

- Sample 1 @ 00:58:30Z: main 103520 **R / 84% of core**; 103522/103535/
  103536/103537 all S / 0% — frozen. No-progress 18.1 min at sample time
  (last save at_65 00:40:26Z) — ≥8 min criterion met on duration alone.
- Sample 2 @ 00:58:56Z: main R / 80%; workers S / 0% — signature sustained.
  (Operator note: the inline kill-condition's field parsing misfired on
  sample 2's output format and declined to auto-kill; the data showed the
  sustained signature, so the kill was issued explicitly at 00:59:21Z —
  parsing bug, not a detection ambiguity.)
- Load 1.22 (lane-only; board clear) — no environmental contention.

## Action + relaunch geometry (verified from imatrix_resume.log)

- 00:59:21Z explicit-PID kill 103520 → `crash-relaunch 1/2 from at_65`.
- `LEG 40 launch: --chunk 81 --in-file at_65` — w80 skipped at 0% coverage.

## Coverage + endgame

- Bank after skip: C1 = 132,096 = **77.7%** of 169,984.
- Remaining: w81, w82 only. Clean completion = 136,192 = **80.1%**;
  one more spin → completion at 78.0% (skips count as processed-and-
  recorded ground; mode=complete either way).
- Post-restart spin rate: 5 / 28 windows = 18% (below the 29% historical).
- Toolchain note: the final bank chain (at_42..at_65+) is 100% build-sycl
  produced — the build-cpu era (19:48-20:11Z) saved no windows (w53 was
  mid-compute at the restart kill; leg 35 re-saved at_43 on build-sycl at
  20:22:51Z). D13 fully withdrawn; the verdict is fully comparable to the
  merged-run anchors with no toolchain-deviation caveat.
