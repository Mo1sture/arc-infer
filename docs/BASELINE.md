# Software baseline (pinned) + power methodology

Re-surveyed live on gpu-host on **2026-12-07**, after the host rebooted
(2026-12-06 01:58) and ran `apt upgrade`. All values below were queried on the
host that day — nothing drifted from the 2026-12-05 survey (docs/HOST.md), but
this file is the dated pin of record.

## Pinned stack

| Component | Version | Verified via |
|---|---|---|
| OS / kernel | Ubuntu 26.04.1 LTS, kernel 7.0.0-44-generic | `uname -r` |
| oneAPI | 2026.1 (`/opt/intel/oneapi/2026.1`); compiler icx/icpx **2026.1.1 (build 20260724)** | `icx --version` |
| Level Zero SDK | libze1 / libze-dev **1.34.0-1~26.04~ppa1** | `dpkg-query -W` |
| compute-runtime / OpenCL ICD | **26.40.40196.15-1~26.04~ppa1** (legacy ICD 24.35.30872.45 also present) | `dpkg-query -W` |
| GPU as seen by runtime | Intel(R) Arc Pro B50 Graphics, driver version 26.40.40196.15, 15.13 GiB | `clinfo` |
| llama.cpp SYCL build | pin **b12992-1-g0570c9701**, icx/icpx, `GGML_SYCL=ON GGML_SYCL_F16=ON` | `git describe`, build-sycl config |
| Tooling | `sycl-ls` at `/opt/intel/oneapi/compiler/2026.1/bin/` (after `setvars.sh`); `intel_gpu_top`, `intel_gpu_frequency`, `clinfo` on PATH; **`xpu-smi` absent** | `command -v` |

IGC ships inside the oneAPI 2026.1 compiler package (no standalone `igc` dpkg on
this host); the compiler build string above is the IGC-era pin.

Every benchmark run must stamp: llama.cpp pin, compute-runtime, Level Zero,
kernel, host, UTC timestamp (scripts/run_baseline.sh does this automatically).

## Power measurement methodology (verified 2026-12-07)

No wall meter inside the KVM guest and no `xpu-smi`; the xe driver exposes
per-rail **energy counters** in sysfs instead. Verified live — counters advance:

| Node | Meaning | Idle reading (2026-12-07) |
|---|---|---|
| `/sys/class/drm/card1/device/hwmon/hwmon0/energy1_input` | label `card` (whole-card rail) | 16.4 W |
| `/sys/class/drm/card1/device/hwmon/hwmon0/energy2_input` | label `pkg` (GPU package) | 7.5 W |
| `/sys/class/drm/card1/device/hwmon/hwmon0/power1_cap` | power cap | 70 W (= TBP; settable) |
| `/sys/class/drm/card1/device/hwmon/hwmon0/temp10..13_input` | die/board temps | — |

Units are microjoules. Method:

- power_W = Δ(energy2_input) / Δt  → use the **pkg** rail for tok/J attribution;
  record the card rail alongside for context.
- tokens-per-joule: sample `energy2_input` at window start/end; tokens from
  llama-bench output or server timing; tok/J = tokens / (ΔE / 1e6).
  Prefill and decode windows measured separately (PLAN Phase 0 requirement).
- Clock locking via `intel_gpu_frequency` — procedure to be established and
  recorded during the first campaign (untested under KVM passthrough).

**Caveat:** counters are reported through the guest's xe driver; treat absolute
watts as estimates until cross-checked against a wall-plug number from the host
owner (open item, PLAN Phase 0).

## Host state changes since the 2026-12-05 survey

- **Disk relieved:** 8.4 G free → **35 G free** (204 G used / 249 G). The user
  deleted `~/intel_ai/` (OpenVINO venv + gpt-oss IR, ~29 G). A vLLM-XPU image
  pull (~5–10 G) now fits without cleanup; OVMS images were already local.
- **Model inventory churned — the plan's primary target is gone.** All
  Qwen3.8-27B variants and Ternary-Bonsai-2-27B were removed from `~/models`,
  including `Qwen3.8-27B-GSQ-RCO-Intel-Arc-Tuned-MTP-3.2BPW.gguf` (PLAN Phase 0
  "model decision" item). Remnants: a stale HF cache lock for a
  `Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf` download (file absent — incomplete), and a
  `Qwen3.8-27B-Transquant_Uncensored.gguf` inside `~/llama.cpp_mainline/`.
- **Current inventory is Qwen4-35B-A3B-centric** (`~/models`, 109 G):
  - `Qwen4-35B-A3B-UD-IQ2_XXS` — both parts (23.4 G total)
  - `Qwen4-35B-A3B-GSQ-RCO-IQ2_S` — **part 1 of 2 only** (13.4 G; part 2 not found)
  - `Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3.gguf` (26.7 G, the Dec-5 live service model)
  - `Qwen4-35B-A3B-ngram-BF16.gguf` (40.9 G — used as `--ple` PLE weights)
  - `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (11.4 G) + `dspark-Inkling-2-Mini-Q8_0.gguf` (386 M)
- **GPU idle at survey time:** no llama-server running, renderD128 free. The
  Dec-5 captured service state (`~/.arc-infer-server.*`) still exists but its
  PID is dead; re-capture before any stop/restart window.
- **User's recent serving pattern** (shell history): Qwen4-35B-A3B UD-IQ2_XXS on
  port 8081, ctx 140k–180k, `-fa on`, `--cache-type-k/v f16`, sometimes
  `--spec-type draft-mtp --spec-draft-n-max 2`, `--ple` ngram-BF16,
  `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`. I.e. MTP
  speculation and host-offload expert/PLE patterns are already in live use on
  this card — directly relevant to Phase 1 kernel work.


## Addendum (2026-12-12) — current engine pin + host state

This file remains the dated 2026-12-07 survey of record. Since then:

- **Engine tree pin moved**: the working base is now **b12992-11-gb2f3b8b0d**
  + the W4/fusion/MTP-DV working stack (host `~/llama.cpp_mainline`, branch
  `fep2-codebook-dot` + flips) — see results/2026-12-12-host-tuning-baseline/
  for the current stamped pin (compute-runtime 26.40.40196.15, Level Zero
  1.34.0, kernel 7.0.0-44-generic unchanged).
- **Host state changed (2026-12-12 tuning)**: PL1 15W runtime + TAU 128s +
  IRQ pins + exclusive core trio — the oscillating-window problem is fixed
  (12 consecutive QUIET probes); post-tuning baseline: SYCL tg128 40.85 ± 0.41
  t/s (QUIET, verdict grade). Method + records: docs/HOST-TUNING-20261212.md,
  results/2026-12-12-host-tuning-baseline/.
- **Model inventory**: the Qwen4-35B-A3B UD-IQ2_XXS split set is the product
  artifact (served throughout); the quality-axis ladder added converter tiers
  (T2R/tier-1/T3/T4/T5 — results/converter-quality-axis/tiers-extra/).
