# kernel-lab — DPAS/GEMV microbenchmark harness (arc-infer Phase 1)

SYCL microbenchmarks for the dominant decode GEMV shapes of Qwen4-35B-A3B on
Intel Arc Pro B50, measuring achieved weight-streaming bandwidth vs the
224 GB/s GDDR6 roofline, plus the first runtime device-selector comparison
(`level_zero:gpu:0` vs `opencl:gpu:1`, same binary).

Results: `../results/2026-12-07-gemv-roofline.md` (raw logs:
`../results/2026-12-07-gemv-roofline/`).

## What it measures

One `icx -fsycl` binary, run under either device selector. Per shape:

| Variant  | What it is |
|----------|------------|
| `stream` | exact GGML dequant (Q8_0/Q4_K/Q5_K/Q6_K/IQ2_XXS/IQ2_XS/FP32) fused into an fp32-accumulating GEMV — the decode-shaped path |
| `ceil`   | identical load pattern, dequant math skipped (raw byte dot) — isolates dequant-math cost |
| `int8`   | Q8_0 only: int8×int8 → int32 block dots + fp32 rescale (activations pre-quantized per 32-block; DP4A-style path) |
| `gatherB{1,8}` | routed-expert top-8-of-256 gather (B tokens, per-token distinct expert ids) — realistic decode pattern over the full 256-expert tensor |
| `fusedB{2,4,8}` | B tokens share one expert set; each weight block dequantized once, FMAd into B accumulators — MTP draft-verify weight-read amortization data point |

Plus probes: d2d/h2d-pinned/h2d-pageable/d2h memcpy bandwidth, fp32 FMA
compute ceiling, empty-kernel launch overhead.

Byte accounting uses exact GGML packed sizes — block structs in
`src/quant_common.h` are byte-identical to llama.cpp b12992-1-g0570c9701
(`static_assert`-verified), dequant math is a port of `ggml-quants.c`
reference functions, IQ2 grid tables extracted verbatim from `ggml-common.h`
(`src/quant_tables.inc`).

Weights are synthetic (random, format-valid ranges; deterministic seeds) —
timing is value-independent; correctness is checked kernel-vs-CPU-reference
on the same packed bytes (`CHECK ... PASS/FAIL` lines).

## Build (on the B50 host)

```bash
ssh ubuntuai@gpu-host
mkdir -p ~/kernel-lab && # scp kernel-lab/ contents here (see scripts/run_lab.sh)
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u   # setvars+set -u pitfall
cmake -S ~/kernel-lab -B ~/kernel-lab/build -DCMAKE_CXX_COMPILER=icpx
cmake --build ~/kernel-lab/build -j3
```

## Run

```bash
# full campaign, both selectors, stamped logs (preflight + version stamps included):
~/kernel-lab/scripts/run_lab.sh            # add --quick for a short smoke run

# or manually:
~/kernel-lab/build/gemv_bench --list                      # shape registry
~/kernel-lab/build/gemv_bench --device level_zero:gpu:0 --csv out_lz.csv
~/kernel-lab/build/gemv_bench --device opencl:gpu:1  --csv out_ocl.csv
```

Options: `--quick` (short reps), `--shape NAME` (repeatable filter),
`--no-correct` (skip correctness checks), `--reps-ms N` (per-config timing
budget, default 400 ms device time), `--csv PATH`.

Output: human-readable per-config lines (`med/mean/sd/p5/p95` device-time µs,
GB/s vs roofline, GFLOPS) + CSV rows (`CSV,...`) for aggregation.

GPU preflight before any run (wedged-device guard):
`sycl-ls 2>/dev/null | grep ':gpu'` must be non-empty.

## Layout

```
kernel-lab/
  CMakeLists.txt        icpx -fsycl build
  README.md             this file
  src/gemv_bench.cpp    harness: kernels, timing, checks, probes, main
  src/quant_common.h    GGML block layouts + fp16 codec + dequant math (device-safe)
  src/quant_tables.inc  IQ2 grid/sign tables (verbatim from ggml-common.h)
  scripts/run_lab.sh    host driver: preflight, stamps, build, both selectors
```