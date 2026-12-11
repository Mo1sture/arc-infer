# 2026-12-11 new-era baseline — host baseline after the ~01:25:14Z reboot + KVM affinity restructure

**Era boundary (stamped)**: the host REBOOTED at ~01:25:14Z 2026-12-11 with the
user's KVM-host affinity restructure applied — **3 of 4 host cores are now
affinity-pinned EXCLUSIVELY to this VM (the 5.45 guest); 1 core remains
assigned to other VMs** (the host is still shared). Machine state differs from
every prior era: **absolute rates (t/s, tok/J) are NOT comparable across the
boundary**; same-window ratios remain the claim. This record is an
**era-characterization baseline, NOT verdict-grade** — an honest window-class
stamp suffices (the relaxed-window spec is the user's directive of 2026-12-11
~01:4xZ, piggyback to the F-EP2-impl remeasure mission; F1/r3 remained
primary and were never delayed by it).

**Driver**: `scripts/newera_baseline.sh` (this branch) + the repo-versioned
`scripts/run_baseline.sh` (v3: Vulkan ICD pin, GPU preflight, per-arm 1 Hz
sysfs energy2 pkg-rail sampling => tok/J on every arm).

**Suites**: (1) SYCL standard — `fa_on fa_off ctx2k energy_tg_only
energy_pp_only` (tg128 + pp512 as run_baseline.sh defines them); (2) Vulkan
tg128 arm (`fa_on` args, ICD-pinned) for the incumbent-anchor comparison.

## Era-quietness probe series (directive item 1)

<!-- FILL: the full sha256-probe series (pre/during/post, ALL readings from
     probes.log) — the before/after distribution comparison the parent owes
     the user. Window class + acquisition stamps. -->

PENDING — campaign not yet run at the time of writing (it runs after the
F1/r3 verdict or their honest DEFER; honest DEFER is the fallback).

## Results (FILL after the campaign)

<!-- FILL: per-arm tg128/pp512/tg512 rates + tok/J + stack stamps + the
     incumbent-anchor comparison line (old-era Vulkan tg128 40.15 ± 0.11 @
     1.632 tok/J, 2026-12-08 quiet window). -->

## Comparison pointers (old-era records)

- `results/2026-12-07-baseline/` (+ `results/2026-12-07-baseline.md`) — the
  first baseline (pre-quiet-era).
- `results/2026-12-08-quiet-window-baseline/` — the healthy quiet-era baseline
  (Vulkan tg128 40.15 ± 0.11 @ 1.632 tok/J incumbent anchor; SYCL arms).
- `results/2026-12-08-postreboot-baseline/` — the 12-08 post-reboot record
  (the old-era "postreboot" — distinct from THIS 12-11 reboot; its Vulkan
  5-arm raws back the incumbent anchor).
- `results/2026-12-09-quiet-campaign/` (+ `morning-brief-2026-12-10.md`,
  `raw/`) — the 12-09 quiet campaign.
- `results/campaign-allover/README.md` — the composite all-on anchor era
  (44.43 t/s tg128 reference; 12-10 morning brief addendum).
- F-EP2 r1/r2 evidence probe series: `results/fe-p2-design/evidence/
  s0-lab-ab-r1/`, `s0-lab-ab-r2/` (probe stamps + window classes), and the
  r1/r2/r3 E2E probe series under `results/fe-p2-design/evidence/e2e-r*/`
  (12-10/12-11 — spans BOTH eras; the r3/F1 stamps are post-reboot/new-era).
- 12-09/12-10 overnight contended-run records: `results/2026-12-09-quiet-
  campaign/` + the morning-brief series; F-EP2-impl lane records
  (`results/fe-p2-design/IMPL-LOG.md` D10/D11 window stamps — old-era).

## Raw evidence (FILL after the campaign)

<!-- FILL: copy of the host $OUT tree (progress.log, probes.log,
     window_class.txt, suite logs, per-arm logs + energy CSVs, stack files,
     baseline_index.csv) under this directory. -->