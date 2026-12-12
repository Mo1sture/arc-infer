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

## Router-fusion prototype (kernel-fusion workstream, 2026-12-08)

`src/router_fusion.cpp` (+ `src/router_ref.h` shared reference semantics) is a
second target in the same build: the Qwen4 MoE router chain (GEMV [2048,256]
f32 + shexp [2048] → softmax → top-8 → weight-norm → sigmoid gate) on the
production shape, ×40 rotating instances (= the 40 trunk layers), in three
launch decompositions: `split_emul` (6 launches, per-node emulation),
`fused_2k` (2 launches: split-K GEMV incl. shexp row + fused tail),
`fused_1wg` (1 launch: single workgroup, whole chain in local memory).

Correctness-first: fixtures (uniform-tie / dominant / boundary near-tie) +
40 production-shape instances vs the `router_ref.h` golden (which pins the
production contract with file:line cites — llama-graph.cpp:2437-2565,
qwen4exp.cpp:1264-1272); timing is gated on ALL PASS (exit 5 otherwise).
Design of record + measured results: `../docs/KERNEL-FUSION.md`,
`../results/2026-12-08-kernel-fusion/`.

Off-host correctness (no GPU needed): `tests/run_local_tests.sh` builds +
runs the router-semantics fixture suite with any C++17 compiler.

```bash
~/kernel-lab/scripts/run_lab.sh --fusion        # build + run router_fusion on SEL_LZ
~/kernel-lab/build/router_fusion --device level_zero:gpu:0 --reps-ms 400
```

CSV rows use the `CSVFUS,` prefix (schema mirrors `CSV,`: shape,variant,
selector,device,reps,launches,instances,kind,med,mean,sd,p5,p95,wall,
weight_bytes,gbps).

## Expert-path gather increment (kernel-expert-path workstream, 2026-12-09)

Routed-expert gather GEMV work on the three production shapes
(`expert_gate_iq2xxs` / `expert_up_iq2xxs` / `expert_down_iq2xs`): ceiling
ladder probes + two candidate restructures. Record + verdict-grade A/B:
`../results/kernel-expert-path/README.md`.

| variant | what |
|---|---|
| `gatherB1ceil` / `gatherB1raw` | baseline mapping, dequant math off / ALL math replaced by trivial accumulate — separates load-pattern ceiling from compute tax |
| `gatherB1v2k` (+`ceil`/`raw` flavors) | split-K distribution: 1 quant block/thread, block-major mapping, fp32 partials + split-K reduce (reduce inside the rep bracket) |
| `gatherB1v3` / `gatherB1v3b` | dequant restructure: single uint64 grid-entry load + register extracts (v3 = bitwise-identical to baseline); v3b additionally factors the group scale out (re-associated, ~1e-7 rel) |
| `gatherB1v2kv3` / `gatherB1v2kv3b` | v2k distribution × v3/v3b blocks — the candidates (+20.9-25.5% verdict-grade, quiet window 2026-12-09) |

Correctness gates (run before timing; 16/16 PASS): v3/v2kv3 **bitwise**
equality vs the baseline/v2k kernels on identical packed bytes; v3b/v2kv3b vs
the double-accum reference (tolerance class documented in the record).

Verdict-grade A/B driver: `../scripts/expert_ab.sh` (probe-gated sha256
window stamps, 2 mirrored passes, drift gate ≤10%, parser dry-run against a
prior CSV before launch — gate-discipline rule). Lab-level product = GB/s +
µs/call; tok/J belongs to the production-integration E2E (recorded decision).

```bash
~/kernel-lab/scripts/run_lab.sh                      # full matrix incl. new arms
./build/gemv_bench --device level_zero:gpu:0 --shape expert_gate_iq2xxs --reps-ms 400
```

## Persistent-kernel prototype (stage-3 de-risk, 2026-12-12)

`src/persistent_proto.cpp` — the minimal persistent-kernel A/B for
docs/ARCHITECTURAL-RETHINK-20261212.md §5: routed-expert gather (264 MiB/tok,
41L × gate/up IQ2_XXS + down IQ2_XS top-8) + router chain ([2048,256] f32,
the +212% tax shape), per-call launch vs resident work-group-loop kernel with
a device-side atomic work queue. Rep = one token's role; the combined arm
(per-layer interleaved router+expert, 363 vs 2 launches) is the in-graph
verdict metric. Correctness gates: E bitwise vs per-call; R vs router_ref
golden (ids exact, ≤3.43e-4). Verdict: **GO** — combined 1.81×/1.83× (two
mirrored passes) ≥ 1.5× bar; router role 7.1×/6.6× (30 → 196 GB/s); expert
role 1.49× (occupancy recovery). Record: `../results/persistent-kernel-proto/`.

```bash
~/kernel-lab/scripts/persistent_ab.sh          # probe-gated 2-pass A/B (repo scripts/)
~/kernel-lab/build/persistent_proto --device level_zero:gpu:0 --list
~/kernel-lab/build/persistent_proto --device level_zero:gpu:0 --reps-ms 400 --csv out.csv
```

CSV rows use the `CSVPRE,` prefix (schema: arm,selector,device,reps,
launches/rep,kind,med,mean,sd,p5,p95,wall,weight_bytes,gbps).

## Layout

```
kernel-lab/
  CMakeLists.txt        icpx -fsycl build (gemv_bench + router_fusion)
  README.md             this file
  src/gemv_bench.cpp    harness: kernels, timing, checks, probes, main
  src/router_fusion.cpp router-chain fusion prototype (split-emul vs fused arms)
  src/persistent_proto.cpp persistent-kernel prototype (stage-3 de-risk A/B)
  src/router_ref.h      router chain reference semantics (host+device safe)
  src/quant_common.h    GGML block layouts + fp16 codec + dequant math (device-safe)
  src/quant_tables.inc  IQ2 grid/sign tables (verbatim from ggml-common.h)
  scripts/run_lab.sh    host driver: preflight, stamps, build, both selectors, --fusion
  tests/                off-host fixture tests (test_router_ref.cpp + runner)
```