# Post-reboot baseline record — 2026-12-08 (SYCL, UD-IQ2_XXS, B50)

Verdict: **the KVM guest reboot did NOT clear the CPU-side host degradation.**
Decode remains in the depressed 2-6x band (tg128 6.51 t/s = 18% of the healthy
35.8 baseline); prefill is less affected (pp512 60%, pp2048 73% of healthy).
Root cause stays KVM-host-side (invisible from the guest): host-level quota on
the qemu process, host governor/power cap, or neighbor-VM contention.

## Context

- 2026-12-08T07:28Z re-measure (pre-reboot, Round 6 addendum of the pathology
  investigation): idle UD tg128 5.70 ± 0.31, pp512 463.94 ± 21.36, sha256 1 GB
  = 16.15 s (64 MB/s, real 16.15 / user 8.71 — throttling signature).
- User rebooted the guest ~07:47Z ("i just ebooted the host").
- Post-reboot settled CPU probe (07:52Z): sha256 1 GB = 9.15 s real / 7.51 s
  user (116 MB/s — the real/user gap is nearly closed vs pre-reboot, i.e. the
  hard throttle signature changed), no session-scope cgroup quota
  (cpu.max = "max"), steal negligible (0.3% cumulative), load 0.65.
- /proc/cpuinfo still reports 806.400 MHz on all 3 vCPUs, pre- AND post-reboot
  and under load — confirmed frozen vCPU reporting artifact, NOT a live
  frequency reading (user + this record). Throughput probes are the only CPU
  truth on this guest.

## Provenance of this campaign (method note)

The probe launcher intended a single fa_on arm (REPS=1). The ARM_ORDER/REPS
exports were missing from the launcher script, so run_baseline.sh ran its
DEFAULTS: full 5-arm SYCL campaign, REPS=3. All arms completed rc=0 with
preflight OK and 1 Hz energy sampling active — recorded as an accidental
complete post-reboot SYCL campaign rather than discarded.

- Window: 2026-12-08T07:54:47Z → 08:12:13Z (wall 17.5 min incl. model loads)
- Stack stamp (scripts/run_baseline.sh, automatic): llama.cpp
  b12992-1-g0570c9701, compute-runtime 26.40.40196.15-1~26.04~ppa1,
  Level Zero 1.34.0-1~26.04~ppa1, kernel 7.0.0-44-generic, host ubuntuai
- Model: Qwen4-35B-A3B-UD-IQ2_XXS part-1 (21.78 GiB full-split, 56.38 B params,
  2.0625 bpw), tag `qwen4-35b-a3b-ud-iq2_xxs_postreboot`
- GPU exclusive window: user-approved 2026-12-08 (baseline re-establishment)

## Numbers (SYCL, REPS=3, tok/J = pkg-rail)

| arm | test | t/s ± dev | tok/J (pkg) | arm avg pkg W |
|---|---|---|---|---|
| fa_on | pp512 | 403.26 ± 177.95 | — | 16.94 |
| fa_on | tg128 | **6.51 ± 0.41** | 0.384 | 16.94 |
| fa_off | pp512 | 391.12 ± 94.77 | — | 18.68 |
| fa_off | tg128 | 5.84 ± 0.29 | 0.313 | 18.68 |
| ctx2k | pp2048 | 576.31 ± 47.50 | — | 25.57 |
| ctx2k | tg512 | 6.48 ± 0.07 | 0.253 | 25.57 |
| energy_tg_only | tg512 | 6.28 ± 0.10 | 0.243 | 25.81 |
| energy_pp_only | pp512 | 507.87 ± 45.24 | — | 9.98 |

## Comparison vs recorded healthy baseline (2026-12-07, results/2026-12-07-baseline.md)

| metric | healthy 12-07 | post-reboot 12-08 | ratio |
|---|---|---|---|
| tg128 fa_on | 35.8 ± 0.9 | 6.51 ± 0.41 | **0.18** |
| tg128 fa_off | 30.1 | 5.84 ± 0.29 | **0.19** |
| tg512 @ctx2k | 33.5 ± 1.8 | 6.48 ± 0.07 | **0.19** |
| pp512 | 673.5 ± 7.1 | 403.26 ± 177.95 | 0.60 |
| pp2048 | 789.4 ± 1.9 | 576.31 ± 47.50 | 0.73 |
| tok/J (tg) | 0.96–1.18 | 0.243–0.384 | 0.25–0.33 |

Reading: decode is depressed ~5x while prefill is depressed ~1.4-1.7x. The
asymmetry fits CPU-side per-token dispatch throttling — decode is a ~1,900
host-dispatch-op/token loop (Round-3 op census) on slow vCPUs, while prefill
moves to the GPU in bulk. The fa_on tg128 ±177.95 pp variance also indicates
an unstable host under load, consistent with contention rather than a fixed
clock cap.

## Valid uses / invalid uses

- VALID: same-window ratios (kernel A/B work, fusion prototypes), regression
  detection vs this record while the host stays in this state, energy-window
  methodology re-verification.
- INVALID: absolute perf claims, tok/J product targets, Phase 2 exit criteria
  (≥2x best incumbent at equal quality) — all need the healthy host.

## Not re-run (held pending user decision)

- Vulkan campaign arms (ICD-pinned) and the MTP probe (mtp_probe.sh). The
  post-reboot record is SYCL-only. Options: complete the record now on the
  degraded host, or re-run the full baseline (both backends + MTP) after the
  KVM host side is genuinely fixed. Recommendation: wait — Vulkan numbers
  under a 5x-depressed CPU add little, and the GPU window is better spent once.

## Files (this directory)

- `qwen4-35b-a3b-ud-iq2_xxs_postreboot_sycl_{fa_on,fa_off,ctx2k,energy_tg_only,energy_pp_only}.log`
  — raw llama-bench logs (REPS=3 tables + exit/wall stamps)
- `..._*.energy.csv` — 1 Hz card/pkg energy samples per arm
- `..._stack.txt` — automatic stack stamp
- `postreboot_summary_20261208.{md,csv}` — collect_results.py output (tag-scoped)
- `postreboot_index_rows.csv` — baseline_index.csv rows for this campaign

Record note: the host-side `~/arc-infer-baseline/summary_20261208.{md,csv}`
were overwritten by this tag-scoped collect run; the repo's tier-envelope
summaries (results/2026-12-08-tier-envelope/) are untouched.

## AMENDMENT (2026-12-08T16:1xZ, same day — completion campaign + quiescence probe)

The verdict above ("reboot did NOT clear the CPU-side host degradation") was
correct for the SYCL arms' window (07:54-08:12Z) but is **SUPERSEDED**: the
completion campaign (user decision "1 now") ran 15:43-15:49Z in a QUIET host
window — Vulkan tg128 40.15 ± 0.11 @ 1.632 tok/J, SYCL-server decode 33.8
t/s (MTP control) — and the 15:58Z quiescence probe showed the SYCL bench path
recovered as well (tg128 36.98, sha256 5.83 s). The degradation is
WINDOW-TRANSIENT co-tenant contention on the shared N100 KVM host, not a
permanent property of the box.

This directory now also carries the completion campaign's raw artifacts:

- `*_vulkan_*` — 5-arm Vulkan campaign (ICD-pinned, ctx2k last): tg128
  40.15 ± 0.11, tg512 39.7-40.2, pp512 582-612, pp2048 680.8; tok/J up to
  1.632 — best decode AND best tok/J recorded on this box to date
- `mtp_server_mtp_{on,off}.log` + `mtp_gen_mtp_{on,off}.json` — MTP probe
  (healthy window): draft-mtp decode 13.6 vs control 33.8 t/s = 0.40× —
  stock MTP net-negative confirmed independent of host window (healthy-era
  2026-12-07: 0.44×)
- `postreboot_finish.log` — completion driver log
- `postreboot_finish_summary_20261208.{md,csv}` — regenerated 10-arm
  tag-scoped summary (resolves the "Record note" overwrite: the host-side
  summary was transiently replaced by the quiet-tag collect; this restores
  the full postreboot-tag view)
- `postreboot_index_rows.csv` — updated to 10 rows (SYCL + Vulkan arms)

The quiet-window OPERATIONAL baseline supersedes this record's SYCL numbers:
results/2026-12-08-quiet-window-baseline/ (host-truth + methodology rules
there; docs/HOST.md carries the permanent section).
