# Quiet-window operational baseline — 2026-12-08 (SYCL, UD-IQ2_XXS, B50)

Verdict: **operational baseline re-established in a quiet host window.** The
CPU-side suppression recorded this morning is WINDOW-TRANSIENT, not permanent
(amends results/2026-12-08-postreboot-baseline/README.md — see its AMENDMENT).
Best incumbent decode on this hardware is now measured at ~40 t/s (Vulkan) /
~35-37 t/s (SYCL); the Phase 2 "≥2× best incumbent" exit anchor is therefore
the **~70-80 t/s class** — consistent with docs/QUANT-CO-DESIGN.md §7 staging
(engine kernels on measured top-gap roles → 60-90 t/s class; roofline-modeled
ceiling ~124 t/s).

## Host-window timeline (all 2026-12-08 UTC; stack stamped below)

| window | state | evidence |
|---|---|---|
| 07:28-08:12Z | CONTENDED | sha256 1GB 16.15→9.15 s; SYCL bench tg128 5.70→6.51 (postreboot dir's SYCL campaign) |
| 15:43-15:49Z | QUIET opens | MTP probe: SYCL-server decode mtp_on 13.6 vs control 33.8 t/s (stock MTP net-negative 0.40× — consistent with healthy-era 0.44×); Vulkan 5-arm: tg128 40.15 ± 0.11 @ 1.632 tok/J, tg512 39.7-40.2, pp2048 680.8 (raw in postreboot dir, added by the companion commit) |
| 15:58-15:59Z | QUIET | quiescence probe: SYCL bench RECOVERED — tg128 36.98, pp512 688.73 (sha256 5.83 s); the bench-path collapse was window-specific |
| 16:01-16:09Z | QUIET | gated quiet campaign (this record) |

Gate design note (honest record): the v1 gate parser aborted the first launch
on a HEALTHY 35.38 t/s reading — the "± dev" tail survived into float() (launcher
bug, fixed same day; full history incl. the bogus GATE FAIL line in
`quiet1208.log`). Gate rule itself is sound: abort the campaign when the probe
arm reads < 15 t/s (contended windows never pass it).

## Numbers — quiet1208 tag, SYCL, REPS=3, 16:04:52-16:09:52Z

| arm | test | t/s ± dev | tok/J (pkg) | arm avg pkg W |
|---|---|---|---|---|
| fa_on | pp512 | 613.22 ± 144.38 | — | 21.12 |
| fa_on | tg128 | **34.87 ± 2.57** | 1.651 | 21.12 |
| fa_off | pp512 | 674.45 ± 16.68 | — | 20.95 |
| fa_off | tg128 | 33.22 ± 0.49 | 1.586 | 20.95 |
| ctx2k | pp2048 | **795.59 ± 1.59** | — | 32.88 |
| ctx2k | tg512 | 33.34 ± 1.43 | 1.014 | 32.88 |
| energy_tg_only | tg512 | 34.17 ± 1.49 | 1.109 | 30.82 |
| energy_pp_only | pp512 | 684.15 ± 11.97 | — | 15.97 |

Gate arm (REPS=1, tag *_gate): tg128 35.38 (16:02Z) / 36.98-class on relaunch
(16:04Z); quiescence probe (tag *_quiescence, 15:58Z): tg128 36.98, pp512 688.73.

vs the 2026-12-07 recorded baseline (results/2026-12-07-baseline.md): tg128
fa_on 35.8 ± 0.9 → 34.87 ± 2.57 (in band, wider σ — minor residual
interference even in a "quiet" window); fa_off 30.1 → 33.22 (above); tg512@2k
33.5 ± 1.8 → 33.34 ± 1.43 (in band); pp512 673.5 ± 7.1 → 613-684 (in band,
higher variance); pp2048 789.4 ± 1.9 → 795.59 (above). tok/J: recorded 0.96-1.18
then vs 1.01-1.65 now at equal t/s — same methodology, different power state;
flagged, not reconciled (energy-counter windows include model load).

## Best-incumbent anchor (Phase 2 exit criterion input)

- Decode: **Vulkan tg128 40.15 ± 0.11 @ 1.632 tok/J** (15:4x window) / tg512
  40.18 ± 0.14; SYCL tg128 34.87-36.98, tg512 33.3-34.2. Best incumbent ≈ 40
  t/s class → 2× ≈ **70-80 t/s class target**.
- Prefill: SYCL pp2048 795.6 / pp512 684; Vulkan pp2048 680.8 / pp512 600-612.
- Caveat: window-dependent — a contended window depresses the CPU-dispatch-bound
  SYCL bench path 5-6× while (so far as measured) leaving Vulkan untouched;
  Vulkan-in-contended-window is UNMEASURED (open question, one bounded probe
  when a bad window shows up — engine-strategy data: which paths survive).

## Methodology rules (permanent for this box)

1. Health-probe before/after every campaign: sha256 1GB (~5.8 s quiet vs
   9-16 s contended) + 1-arm bench gate (abort < 15 t/s).
2. Quiet windows exist but are UNSCHEDULABLE — the KVM host is a shared N100
   4-core box, this VM's 3 vCPUs are oversold with a home media server
   (user-confirmed 2026-12-08); no predictable quiet window.
3. /proc/cpuinfo "806.4 MHz" is a frozen vCPU artifact (unchanged across reboot
   and load) — never evidence; throughput probes are the only CPU truth.
4. Stamp every run with time + window state; same-window A/B only; never mix
   eras in one verdict or summary.

## Provenance

Host gpu-host (B50, xe). Stack (scripts/run_baseline.sh auto-stamp):
llama.cpp b12992-1-g0570c9701, compute-runtime 26.40.40196.15-1~26.04~ppa1,
Level Zero 1.34.0-1~26.04~ppa1, kernel 7.0.0-44-generic. Driver:
quiet1208_finish.sh (gated, this repo's scripts/ lineage) + run_baseline.sh v3.
GPU exclusive window user-approved 2026-12-08 ("1 now" + quiet-window capture).

## Files (this directory)

- `qwen4-35b-a3b-ud-iq2_xxs_quiet1208_sycl_*.{log,energy.csv}` + `_stack.txt`
  — the 5-arm campaign (raw + 1 Hz energy)
- `qwen4-35b-a3b-ud-iq2_xxs_quiet1208_gate_sycl_*` — gate arm artifacts (both launches)
- `qwen4-35b-a3b-ud-iq2_xxs_quiescence_sycl_*` — the 15:58Z recovery probe
- `quiet1208_summary_20261208.{md,csv}` — collect_results.py output (tag-scoped)
- `quiet1208.log` — campaign driver log (incl. v1 gate-bug history)
- `quiet_index_rows.csv` — baseline_index.csv rows (8: quiescence + 2 gate + 5 arms)
