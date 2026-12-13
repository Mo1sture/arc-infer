# 2026-12-12 host-tuning baseline — post-tuning reference (QUIET tier, verdict grade)

**Record**: the B50 engine baseline re-measured under the NEW host state (the
2026-12-12 host tuning). This is the post-tuning reference, sitting alongside
the 2026-12-11 new-era baseline as the clean-window confirmation that the
host-side changes fixed the measurement environment.

**Window class**: QUIET (verdict grade). The clean-read watch logged 12
consecutive QUIET probes (5.80-6.02s, 18:42-19:07Z) before the campaign — the
host tuning fixed the oscillating-window problem that had depressed every prior
measurement. The campaign's own probes held QUIET (5.79-5.96s) across all three
arms; `window_class.txt = QUIET`.

## Host state (the tuning applied)

- **PL1 15W runtime** (`powercap-set -p intel-rapl -z 0 -c 0 -l 15000000`); the
  BIOS is still 12W/128s until the next reboot — set the BIOS OC Tweaker → Long
  Duration Power Limit to 15W for persistence. **TAU 128s** (BIOS, up from 28s).
- **Fan added to the CPU cooler** (thermal headroom for the sustained 15W).
- **IRQ pins**: NIC (enp6s0) / xHCI / NVMe-admin / NVMe-q1 pinned to cpu0 via
  `irq-pin.service`; the managed NVMe IO queues stay driver-mapped on the trio.
- **KVM affinity restructure** (2026-12-11 era boundary): cores 1-3 exclusive to
  this VM; core 0 shared (host + co-tenant VMs 100/112).
- Governor performance + intel_pstate + boost active; no cgroup quota on VM 105.

## Driver + build pin

`scripts/newera_baseline.sh` (the new-era baseline driver), OUT =
`~/arc-infer-baseline/host-tuning-20261212` (guest scratch). Suite: SYCL fa_on
+ energy_tg_only + Vulkan fa_on, REPS=3, per-arm gated, smoke preflight first.
All three arms rc=0.

- llama.cpp pin **`b12992-11-gb2f3b8b0d`** (icx/icpx, `GGML_SYCL=ON GGML_SYCL_F16=ON`)
- compute-runtime `26.40.40196.15-1~26.04~ppa1`, Level Zero `1.34.0-1~26.04~ppa1`
- kernel 7.0.0-44-generic, host kvm-host (ASRock N100M), GPU Intel Arc Pro B50
- **NOTE**: the prior 2026-12-11 baseline was stamped on `…g5b2666507` (same
  b12992-11 base). Part of the decode lift below may be the newer tree, not
  purely host tuning — flagged as a caveat.

## Results (QUIET window)

| arm | backend | test | t/s ± dev | wall |
|---|---|---|---|---|
| fa_on (`-ngl 99 -fa 1 -p 512 -n 128`) | SYCL | pp512 | 705.29 ± 9.83 | 39s |
| fa_on | SYCL | tg128 | **40.85 ± 0.41** | — |
| energy_tg_only (`-p 0 -n 512`) | SYCL | tg512 | **40.44 ± 0.58** | 64s |
| fa_on | Vulkan | pp512 | 615.14 ± 21.46 | 35s |
| fa_on | Vulkan | tg128 | 38.25 ± 0.50 | — |

tok/J (pkg rail, decode): **~0.85** — tg512 40.44 t/s at 47.8W package over the
decode window (the last ~12.66s of the sustained high-power phase). Avg card
rail over the sustained region: 68.7W (near the 70W TBP); pkg 47.2W.

## Comparison

| metric | old quiet (pre-reboot) | prior 12-11 (STABLE, depressed) | **NEW 12-12 (QUIET)** |
|---|---|---|---|
| SYCL tg128 | 34.87-36.98 | 27.79 | **40.85** |
| SYCL tg512 | 33.3-34.2 | 25.54 | **40.44** |
| SYCL pp512 | 684-688.73 | 710.53 | **705.29** |
| Vulkan tg128 | 40.15 | 34.64 | **38.25** |

## Finding

**The decode is no longer depressed — it is above the old quiet baseline.** The
new SYCL decode (40.85 / 40.44) beats the old quiet (34.87-36.98 / 33.3-34.2)
by **+11-21%**, and the depressed prior baseline (27.79 / 25.54) by +47-58%.
The host tuning (15W + fan + IRQ pins) + the QUIET window fixed the measurement
environment — the CPU-side data pipeline is no longer the bottleneck. pp512
(705.29) tracks the prior (710.53), confirming prefill was never the issue; the
old-era "decode-depressed, prefill intact" signature is fully resolved.

## Caveats

- The ~0.85 tok/J is lower than the prior's 1.378, but the prior was the
  throttled state (only 20.16W package, masking efficiency). The healthy decode
  trades ~2.4x package power for ~2x throughput — absolute performance is much
  higher; per-token efficiency is lower because the GPU is working harder.
- The build pin differs from the prior baseline (`gb2f3b8b0d` vs `5b2666507`,
  same b12992-11 base) — part of the decode lift may be the newer tree.
- The host power state is 15W RUNTIME (BIOS still 12W until the next reboot) —
  set the BIOS to 15W for persistence.

## Raw evidence

`raw/host-tuning-20261212/` — the guest scratch scp'd in: the arm logs
(`newera_sycl_fa_on.log`, `newera_sycl_energy_tg_only.log` + `.energy.csv`,
`newera_vulkan_fa_on.log` + `.energy.csv`), the probe series (`probes.csv`,
`probes.log`), the campaign progress (`progress.log`), the window class
(`window_class.txt` = QUIET), the baseline index (`baseline_index.csv`), the
smoke preflight (`smoke.log`), the suite logs (`suite-*.log`), and the
stack/device stamps (`newera_*_stack.txt`, `newera_*_devices.txt`).

---

## Addendum (2026-12-13) — host CPU passthrough + AVX2 + F16 (new baseline: tg128 45.16 / pp512 741)

After the guest's GPU-driver-timeout boot-hang + power-cycle, the VM was switched to
`-cpu host` (N100 passthrough — the guest now reports `Intel(R) N100` + AVX2/FMA/BMI2
instead of qemu64), and the SYCL tree was cleanly rebuilt with `-march=native`
(GGML_NATIVE=ON) + **GGML_SYCL_F16=ON** (the old baseline's setting — FP16; the default
FP32 cost ~39% on pp512).

New baseline (QUIET window, build 653ee8573, B50 card1 xe):

| metric | old (qemu64) | new (host + AVX2 + F16) | Δ |
|---|---|---|---|
| tg128 | 40.85 ± 0.41 | **45.16 ± 0.08** | **+10.6%** |
| pp512 | 705.29 ± 9.83 | **741.44 ± 8.73** | **+5.1%** |

Both metrics improved. The host passthrough removed the emulation tax and AVX2 sped the
CPU dispatch path (libggml-cpu went 0 → 46,260 AVX2 instructions); F16=ON restored/improved
prefill. The mid-investigation pp512 "regression" (705→432) was purely the FP32/FP16 flag
(F16=OFF), not the build or the CPU. The decode headline is now **45.16 t/s**. Raw
artifacts: guest `~/arc-infer-baseline-f16-avx2/` (tag `f16-avx2-baseline`).
