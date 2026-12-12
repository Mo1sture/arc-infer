# Spin-skip window 67 — evidence (2026-12-11)

Skip #11 total (7 pre-restart: w16,18,24,30,34,43,49; 3 post-restart:
w54,57,59; + this one). LEG 37→38→39 sequence: child 46742 (LEG 38,
launched 21:22:32Z `--chunk 60`; w60-w66 completed and saved at_47..at_53,
then w67 spun).

## Decisive signature (D5e-amendment-v2: two samples + no-progress ≥8 min)

- Sample 1 @ 22:46:29Z: main 46742 **R / 80% of core**; workers 46744/
  46758/46760/46761 S / 0-1% — frozen. (6.3 min post-last-save; under
  criterion at sample time — confirmation sample scheduled.)
- Sample 2 @ 22:50:02Z: main **R / 81%**; all workers S / 0%. No at_54.
- No progress: last save at_53 22:40:10Z → kill 22:50:26Z = **10.3 min**
  (≥8 min criterion met at sample 2).

## Action + relaunch geometry (verified from imatrix_resume.log)

- 22:50:26Z explicit-PID kill 46742 → 22:50:40Z `crash-relaunch 1/2 from
  imatrix_t2r.gguf.at_53 (C1=107520)`.
- `LEG 39 launch: --chunk 68 --in-file at_53` — w67 skipped at 0% coverage.

## Coverage + rate observation

- Bank after skip: C1 = 107,520 = **63.3%** of 169,984.
- Post-restart spin rate: 4 / 12 windows = 33% (w53✓54✗55✓56✓57✗58✓
  59✗60✓61✓62✓63✓64✓65✓66✓67✗).
- Projection at 29-36% skip rates: final ≈ 73-76% coverage, completion
  ~01:15-01:45Z, inside the unamended 02:44Z bound.
