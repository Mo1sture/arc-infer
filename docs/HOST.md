# B50 host survey (gpu-host)

> **Partly superseded 2026-12-07** by docs/BASELINE.md (host rebooted, disk
> relieved to 35 G free, model inventory churned, GPU idle). Kept as the dated
> 2026-12-05 survey of record.

Surveyed 2026-12-05. Access: `ssh ubuntuai@gpu-host` — key auth works
(BatchMode OK), passwordless sudo, user in `video`/`render`/`docker` groups.
Password fallbacks exist in chunker-era scripts (`PE_PASS`/`PUB_X64_PASS` env
defaults) but are not needed.

## Machine

| Item | Value |
|---|---|
| Role | KVM guest (QEMU), B50 passed through at PCI 01:00.0 |
| OS / kernel | Ubuntu 26.04.1 LTS, kernel 7.0.0-44-generic (matches Intel's recommended OS for vLLM-XPU) |
| CPU / RAM | 3 vCPU / 9.1 GiB (≈6 GiB available) |
| Disk | 249 G root, **97% used — 8.4 G free** (constraint for new downloads/images) |
| GPU | Intel Arc Pro B50 (Battlemage G21), 16 GB, driver **xe**, `card1`/`renderD128` (card0 = QEMU virtual VGA) |
| Virtualization note | GPU compute in a passthrough VM; expect near-metal compute, watch submission-path overhead; no host-side power meter — use `intel_gpu_top` power sensors if exposed, methodology must be documented |

## Installed stack (verified)

- oneAPI **2026.1** at `/opt/intel/oneapi/2026.1` (compiler icx/icpx, oneDNN, ccl, dev-utilities)
- Level Zero **1.34.0** (`libze1`, `libze-dev`), compute-runtime / Intel OpenCL ICD **26.40.40196.15** (+ legacy 24.35 ICD present)
- `clinfo` sees "Intel(R) Arc(TM) Pro B50 Graphics", 15.13 GiB global device memory
- `intel_gpu_top`, `clinfo` present; `xpu-smi`, `sycl-ls` NOT on PATH (check oneAPI compiler setvars / L0 SDK samples paths when needed)
- Docker present with `openvino/model_server:latest-gpu` (1.53 GB) and `:latest` images already pulled
- llama.cpp mainline checkout at `~/llama.cpp_mainline`, pin `b12992-1-g0570c9701` (2026-12-04), **SYCL build present**: `build-sycl/` configured with `-DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DGGML_SYCL_F16=ON` (per shell history), `llama-server`/`llama-bench` family in `build-sycl/bin/`
- Ollama installed but inactive; `~/intel_ai/` holds an OpenVINO venv (`openvino_env`, 5.3 G), gpt-oss-20b-int4-ov IR (24 G), and small test/server scripts
- Chunker-era directories still on disk: `pecheck` (9.6 G), `xdgtest` (6.0 G), `pe-suite` (3.1 G), `arc-pro-re`, `archgate_test`

## Model inventory (`~/models`, 87 G)

| File | Size | Note |
|---|---|---|
| Qwen3.8-27B-GSQ-RCO-Intel-Arc-Tuned-MTP-3.2BPW.gguf | 11 G | **primary engine target** — 27B @ 3.2 bpw, Arc-tuned, MTP head included |
| Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3.gguf | 25 G | currently served by the running llama-server |
| Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf | 11 G | |
| Qwen3.8-27B-Transquant_Uncensored.gguf | 9.0 G | |
| Qwen3.8-27B-Abliterated-GSQ-Orca-IQ2_S-MTP.gguf | 9.0 G | |
| Huihui-Qwen3.8-27B-abliterated-Swift-1.5-GSQ-RCO-IQ2_XS-mtp.gguf | 8.2 G | |
| Huihui-Qwen3.8-27B-abliterated-Underdog-Saluki-Swift-1.5-IQ2-mtp.gguf | 7.7 G | |
| Ternary-Bonsai-2-27B-PQ2_0.gguf | 6.8 G | ternary 27B |
| dspark-Inkling-2-Mini-Q8_0.gguf | 386 M | companion component |

## Live service (do not disturb without agreement)

`llama-server` PID 85950, up 23.5 h at survey time, RSS ≈2.0 G, holding
`renderD128`: serving `Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3.gguf`, `--jinja
--ngl 99 --reasoning-preserve --ctx-size 50000 --host 0.0.0.0` (full cmdline in
`/proc/85950/cmdline`). Prior history shows the same box has run Qwen3.8/Bonsai
servers with `--spec-type draft-mtp --spec-draft-n-max 3 -fa on
--cache-type-k/v q8_0 --kv-unified` — MTP speculation on this card already works
via stock SYCL.

## Constraints this imposes on Phase 0/1

1. **Disk (8.4 G free)**: no new multi-GB model downloads or big docker pulls until
   cleanup (candidates: unused 27B variants, chunker-era dirs — user decision).
   OVMS image is already local; vLLM-XPU image (~5–10 G) would not fit today.
2. **RAM (≈6 G available)**: host-expert streaming / USM system allocations for
   models >VRAM are marginal here; vLLM-XPU (Python+torch) will be tight for a 27B
   service. Engine design should assume weights-in-VRAM (W3/W4 tiers) as primary.
3. **3 vCPU**: CPU-side serving overhead will cap aggregate throughput of Python
   stacks; favors a lean C++ engine (supports the thesis) but also means baseline
   campaigns must control for CPU contention.
4. **Shared GPU**: benchmark windows need the live server paused/stopped and
   restarted afterward (exact cmdline captured above).
5. **Power measurement**: inside a VM, wall-meter is not accessible; use
   `intel_gpu_top` sensor readout (verify B50 power reporting under xe) + document
   methodology as an estimate, or ask the host owner for wall-plug numbers.

## Host truth — 2026-12-08 (measured + user-confirmed; supersedes assumptions above)

- The KVM host is a **shared N100 4-core box**: this VM gets 3 vCPU, oversold
  with a home media server. **No predictable quiet window** (user-confirmed).
- Host CPU state swings 5-6× within a day, unpredictably. CONTENDED windows
  depress CPU-dispatch-bound paths hard (SYCL bench tg128 5.7-6.5 t/s = 18% of
  healthy; sha256 1GB 9-16 s); QUIET windows restore them (SYCL bench
  34.9-37.0; sha256 5.8 s). Vulkan decode measured ~40 t/s in a quiet window;
  Vulkan-in-contended-window is UNMEASURED (open question — one bounded probe
  when a bad window shows up).
- `/proc/cpuinfo` "806.4 MHz" is a **frozen vCPU artifact** (unchanged across
  reboot and load) — never evidence; throughput probes are the only CPU truth.
- Discipline (permanent): health-probe before/after every campaign (sha256
  1GB + 1-arm bench gate, abort < 15 t/s); same-window A/B only; stamp every
  run with time + window state; never mix eras in one verdict.
- Engine implication: the per-token host dispatch loop (~1,900 ops/token
  stock) is what contention bites — dispatch-light serving (router/small-op
  fusion, graph capture; kernel-backlog priorities 1-2) should hold most of
  its GPU-side rate in bad windows. That is the product truth on this box.
- Records: results/2026-12-08-postreboot-baseline/ (two-window truth +
  AMENDMENT) and results/2026-12-08-quiet-window-baseline/ (operational
  baseline).
