# GEMV/DPAS roofline results — 2026-12-07 (WIP: measurements pending host power-cycle)

arc-infer Phase 1 kernel lab: DPAS/GEMV microbenchmark harness for the dominant
decode shapes of Qwen4-35B-A3B on the B50, vs the 224 GB/s GDDR6 roofline, plus
the first runtime device-selector comparison (level_zero vs opencl).

**Status at 2026-12-08 00:15 UTC:** harness code complete and building clean
(icx 2026.1.1, zero warnings/errors); first real-silicon run blocked by a GPU
incident (below). **No performance numbers yet** — every measurement table is
PENDING. The code fix for the incident's root cause is applied and built, but
unverified on healthy hardware. Resume procedure at the bottom.

## Stack (stamp of record — measured on host pre-incident)

| Component | Value |
|---|---|
| Host / kernel | gpu-host (B50 passthrough 01:00.0, KVM guest), Ubuntu 26.04, kernel 7.0.0-44-generic, **xe** driver |
| Compiler | icx/icpx **2026.1.1** (2026.1.1.20260724), oneAPI 2026.1, `-fsycl -O3`, C++17 |
| compute-runtime | **26.40.40196.15** (libze-intel-gpu1) |
| Level Zero | SDK **1.34.0** (libze1 1.34.0-1~26.04~ppa1) |
| Device (LZ view) | "Intel(R) Arc(TM) Pro B50 Graphics", driver **1.18.40196+15**, 128 CUs, 17.1 GB gmem (UR/LZ report) |
| Device (OCL view) | same device, driver **26.40.40196.15** (NEO), 128 CUs, 16.2 GB gmem (NEO report) |
| Sub-group sizes | [16, 32] (both backends) |
| Build date | 2026-12-07 23:40 UTC (last clean build; binary 588 KB) |
| Roofline ref | 224 GB/s GDDR6 (docs/MODEL.md) |

## Methodology (as implemented in `kernel-lab/`)

- **One binary, two selectors.** Compiled once with `icx -fsycl`; run under
  `--device level_zero:gpu:0` and `--device opencl:gpu:1` (manual backend
  enumeration — version-proof after `sycl::selector` API churn in 2026.1).
- **Variants per shape:**
  - `stream` — exact GGML dequant fused into fp32-accumulating GEMV. Formats:
    Q8_0, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_S, FP32. Block structs are
    byte-identical to ggml b12992-1-g0570c9701 (static_assert-checked);
    dequant math ported from `ggml-quants.c` reference functions; IQ2/IQ3 grid
    tables extracted verbatim from `ggml-common.h` (`src/quant_tables.inc`).
    **All formats are exact-format, no surrogates** (the IQ2-family dequant
    proved portable enough — no equivalent-width surrogate needed).
  - `ceil` — identical load pattern, dequant math skipped (isolates
    dequant-math cost at the same memory pattern).
  - `int8` — Q8_0 only: int8×int8 → int32 block dots + fp32 rescale
    (activations pre-quantized per 32-block; DP4A-style path, emulated scalar
    on GPU — hardware DPAS-int8 path is a follow-up).
  - `gatherB{1,8}` — routed-expert top-8-of-256 gather over the full 256-expert
    tensor (per-token distinct expert ids; realistic decode pattern).
  - `fusedB{2,4,8}` — B tokens share one expert set; each weight block
    dequantized once, FMAd into B accumulators (MTP draft-verify
    weight-read-amortization data point).
- **Probes:** d2d / h2d-pinned / h2d-pageable / d2h memcpy, fp32 FMA compute
  ceiling, empty-kernel launch overhead (submit+wait).
- **Byte accounting:** weight bytes = exact GGML packed size per shape
  (e.g. IQ2_XXS 66 B/256 w, Q4_K 144 B/256 w, Q5_K 176 B/256 w, Q6_K
  210 B/256 w, IQ3_S 110 B/256 w, Q8_0 34 B/32 w).
- **Weights:** synthetic random, format-valid ranges, deterministic seeds
  (timing value-independent). **Correctness:** every format checked
  kernel-vs-CPU-reference (double accumulation) on identical packed bytes
  (`CHECK ... PASS/FAIL`); gather/fused checked on sampled outputs.
- **Timing:** per-rep event device time when profiling available (fallback:
  wall/reps, labeled); adaptive reps (~400 ms device time per config, `--quick`
  = 60 ms); warmup discarded; median/mean/sd/p5/p95 reported. Rotating buffer
  copies (≤32, capped 256 MB working set) defeat cross-rep cache residency for
  small matrices. Split-K (≤64) for N<16384 shapes to fill the GPU.
- **Shape registry** (docs/MODEL.md grounded): expert gate/up IQ2_XXS
  [2048→512]×8, expert down IQ2_XS [512→2048]×8, shared Q8_0 [2048↔512],
  hc_up Q4_K [256→8192], hc_down_inject Q8_0 [8192→260], ssm_out/attn_out Q6_K
  [4096→2048], qkv_gate Q4_K [2048→12288], attn_q Q6_K [2048→8192], attn_kv
  Q6_K [2048→512], router F32 [2048→256], logits Q5_K [2048→248320].
  **Tier-A comparison rows** (VAL-APEX-MiniPlus-V3 system A/B, parent scope
  addition 2026-12-07): expert IQ3_S [2048→512]/[512→2048] (dims assumed same
  family — verify against the tier GGUF header), shared_gu Q5_K, ssm_out Q5_K.

## Incident log — GPU fault → wedged device → host power-cycle required

**Timeline (UTC, 2026-12-07→08):**

1. ~23:20 first smoke run (pre-fix binary): `run_checks` passed **host
   std::vector pointers into device kernels** (UB on discrete GPU) → first
   kernel launched on a healthy device faulted. Run killed by `timeout` **while
   the faulted kernel was in flight**.
2. ~23:35+ all subsequent GPU work hangs on **both** backends — a minimal
   test (trivial memset + two tiny kernels, no host pointers) never completes;
   `sycl-ls` enumeration still fine; **no "Xe declared device wedged" dmesg
   message** (silent hang, not the classic wedge signature).
3. Documented recovery (xe unbind/bind) attempted ~23:52: **unbind stuck in
   D-state** — kernel stack: `unbind_store → device_driver_detach →
   devres_release_all → devm_memremap_pages_release → memunmap_pages`
   (GPU-SVM/pagemap teardown never quiesces on a faulted device); the follow-up
   bind queued behind it (second D-state tee).
4. `systemctl reboot -ff` and `reboot` also stuck (guest reboot path wedged;
   D-state kworker in GPU-SVM teardown; systemd itself responsive, "No jobs
   running"; device left **unbound** — GPU unusable by anyone meanwhile).
5. 00:12 parent status check: guest-side recovery exhausted; **host-side
   (QEMU/hypervisor) power cycle required**; user being notified.

**Root-cause chain:** host-pointer kernel fault → faulted device state →
process kill mid-fault → unbind hangs in pagemap teardown → reboot path wedges.

**Fix applied (built, pending verification on healthy hardware):** `run_checks`
rewritten to allocate USM device buffers for every kernel argument (weights,
activations, expert-id arrays, outputs) — the main shape loop always used
device buffers correctly; only the correctness-check path was broken.

**Lessons (pitfall list additions):**
- Never pass host pointers to device kernels in this lab (USM or bust).
- Don't kill a SYCL process while a kernel may have faulted; after any kill,
  re-validate the device with a trivial kernel before the next run.
- The unbind/bind wedge recovery **assumes a healthy, bound device** — on a
  faulted device it wedges the teardown path (GPU-SVM memunmap_pages) and makes
  things worse.
- GPU preflight must execute a trivial kernel, not just enumerate (sycl-ls
  stays happy while the device is hung).
- Diagnostic printf discipline: line-buffer stdout (`setvbuf _IOLBF`) so logs
  survive kills through pipes/tee.

## Device-selector observations (partial — enumeration + build only)

| | level_zero:gpu:0 | opencl:gpu:1 |
|---|---|---|
| Enumeration | ✓ "oneAPI Unified Runtime over Level-Zero V2, 20.1.0 [1.18.40196+15]" | ✓ "Intel(R) OpenCL Graphics (discrete), OpenCL 3.0 NEO [26.40.40196.15]" |
| Device select (manual backend enum) | ✓ | ✓ |
| Queue + enable_profiling creation | ✓ ("queue ok") | ✓ ("queue ok") |
| Kernel compile (single icx -fsycl build) | ✓ zero warnings | ✓ (same binary) |
| Kernel execution | **PENDING** (incident) | **PENDING** (incident) |
| Perf comparison | **PENDING** | **PENDING** |

Note: `sycl::selector`-style string selection no longer compiles in oneAPI
2026.1 (`selector` undeclared; API moved to `ext::oneapi::filter_selector`) —
the harness uses manual `device::get_devices()` + backend-constant matching,
which also gives clean diagnostics. Non-uniform work-groups are rejected by the
LZ target ("Non-uniform work-groups are not supported by the target device") —
all nd_ranges are padded to work-group multiples with in-kernel guards.

## Measurements — PENDING (post power-cycle)

Tables to fill: per-shape × per-variant (stream/ceil/int8/gather/fused) ×
per-selector: med/mean/sd/p5/p95 µs, GB/s vs 224 GB/s roofline, GFLOPS;
probes; correctness CHECK lines; roofline analysis; per-token traffic budget
(exact bytes from the shape registry × measured GB/s) and the engine-decision
section.

**Roofline framing correction (parent, 2026-12-07):** the 21.78 GiB llama-bench
figure is the **full-split total**; part 1 (body) = **11.06 GiB fits** the
~16.7 GiB device → body roles are GDDR6-bandwidth-bound; part 2 (PLE table,
10.7 GiB) is the host-side overflow → only PLE-gather traffic is PCIe-bound.
Device-resident measured GB/s therefore maps directly onto decode-token cost
for all non-PLE roles.

## Resume procedure (after host power-cycle)

```bash
ssh ubuntuai@gpu-host
# 1. preflight WITH a trivial kernel run (not just sycl-ls):
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
sycl-ls | grep ':gpu'          # must show both selectors
/tmp/sycl_min level_zero:gpu:0 # (rebuild if /tmp cleared: icx -fsycl) — must print all-ok
# 2. sync code (worktree kernel-lab/ -> host ~/kernel-lab/), rebuild, smoke:
~/kernel-lab/build/gemv_bench --device level_zero:gpu:0 --quick \
    --shape router_f32 --shape shared_gu_q80 --shape expert_gate_iq2xxs
# 3. full campaign both selectors (stamped logs):
~/kernel-lab/scripts/run_lab.sh
# 4. remove the temporary DBG printfs (diagnostic leftovers) after the first
#    verified run, rebuild, re-run if the numbers must come from clean logs.
```

Host artifacts pre-incident: `ubuntuai@gpu-host:~/kernel-lab/` (source +
build), `/tmp/sycl_min*` (minimal test), `/tmp/smoke_lz.csv`, `/tmp/t1.csv`,
`/tmp/t2.csv` (empty/partial smoke CSVs).