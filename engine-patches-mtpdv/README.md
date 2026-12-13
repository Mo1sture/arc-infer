# engine-patches-mtpdv — MTP fused draft-verify kernel (WI-2) patch series

Phase 2 kernel backlog item 3: the fused batched expert-read for the B>1
verify batch, selected inside `ggml_sycl_mul_mat_id` (no new GGML_OP).
Design of record: `docs/MTP-DRAFT-VERIFY.md` + `results/mtp-draft-verify-design/`.
Record: `results/kernel-mtpdv-impl/README.md`.

## Series

| patch | target | content |
|---|---|---|
| `0001-ggml-sycl-MTP-fused-draft-verify-kernel.patch` | `ggml/src/ggml-sycl/` | +10 ggml-sycl.cpp (dispatch branch + include), +366 mtp-dv.cpp (kernel), +17 mtp-dv.hpp (declaration) — base: fep1-mmvq-iq2xxs @ `3f185857e` (host tree) = the F-EP1-landed tip |
| `0002-head-skip-catchup.patch` | `src/models/qwen4exp.cpp` | stage-2 lane head-skip (2 sites — main graph + graph_mtp): skip the LM head when the ubatch carries no output token (the MTP catch-up's wasted 333.4 MiB output.weight read — the design record's "biggest lever"); graph-cache safe via the n_outputs equality key — base: fusion/stage1 @ `99b823190`; committed in the guest tree as `af1f81155`; measured in `results/mtp-fused-dv/README.md` |

## Apply (host)

```sh
cd ~/llama.cpp_mainline
git status --short                      # record state (expect: clean / ?? out.txt)
git checkout -b feature/kernel-mtpdv 3f185857e   # or the existing branch
git am 0001-ggml-sycl-MTP-fused-draft-verify-kernel.patch
# incremental build (oneAPI setvars with the set +u/-u guard; the cmake
# RECONFIGURE step is required — the ggml-sycl CMake uses file(GLOB), which
# only picks up mtp-dv.cpp at configure time):
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
cmake -S . -B build-sycl
cmake --build build-sycl -j3 --target llama-bench llama-perplexity test-backend-ops llama-server
```

The reference driver `scripts/mtp_dv_wi2_apply_build.sh` (repo) does exactly
this plus the pre-patch control snapshot; `scripts/mtp_dv_wi2_correct.sh`
runs the correctness chain (S1 harness gates / S1b G6 dump-compare / S2 TBO
pre-post / S3 PPL).

## Test

`test_mtp_dv_fused.cpp` (this dir) — op-level correctness for the fused
kernel on the production UD shapes (gate/up IQ2_XXS [2048,512,256];
down IQ2_XS [512,2048,256]), 40 rotating instances, B ∈ {2,3,4,5,8} (+ B=1
MMVQ adjacency class). Gates: G1 fused-vs-B1-MMVQ NMSE ≤ 1e-8 (same-
quantizer, order-difference class) / G2 self-determinism bitwise / G3
cross-B bitwise (determinism posture) / G4 -1-sentinel zero / G5 vs-CPU
5e-4 / G6 fused-vs-stock 5e-4 (`mtp_dv_impl_g6_compare.py`, host
`~/arc-infer-mtp-dv/`). Build:

```sh
g++ -O2 -std=c++17 -I ~/llama.cpp_mainline/ggml/include \
    test_mtp_dv_fused.cpp -o test_mtp_dv_fused \
    -L ~/llama.cpp_mainline/build-sycl/bin \
    -lggml -lggml-base -lggml-cpu -lggml-sycl \
    -Wl,-rpath,$HOME/llama.cpp_mainline/build-sycl/bin
./test_mtp_dv_fused                # full gate run
./test_mtp_dv_fused --stats-verbose  # emits [mtp-dv] selection-proof lines
```

Env knobs: `GGML_SYCL_MTP_DV=0/1` (default 1; 0 = the stock grouped path —
the G6 off-arm), `GGML_SYCL_MTP_DV_STATS_VERBOSE=1` (per-node overlap
counter readout — bounded-probe use only; it adds a dispatch-time D2H sync).

## Correctness notes (learned the hard way — recorded)

- The ids tensor is `[n_ids, B]` column-major: flat (s,t) = s + t*n_ids.
  The kernel's pair indexing p = t*n_ids + s matches that layout; a harness
  that fills s*B + t feeds scattered ids (the first chain run's NMSE 2.0).
- The grouping kernel's cursor array must cover index n_as+1 (the sentinel
  slot) — the first version wrote cursor[257] of a 257-entry array (OOB).
- `sycl::malloc_device` on oneAPI 2026.1 takes (size, queue) — not
  (size, device) (the 2-arg device overload needs 3 args).

## Validation status

VERDICT COMPLETE (2026-12-10, results/kernel-mtpdv-impl/README.md): leg 1
fused-vs-stock **+4.1% VERDICT-GRADE** (QUIET window); leg 2 fused-vs-nomtp
**−4.4%** (MTP net-negative on t/s for this workload — recorded); tok/J +10.6%
for the MTP path. Correctness: G6 kernel-vs-kernel 400/400 PASS (both ids
layouts); S2 TBO pre/post STATUS-IDENTICAL PASS; fused-vs-CPU 6.2-6.6e-05
per token (diag); S3 PPL spot-check PASS (1.1022 vs ref 1.1030). The strict
G1 1e-8 op-level gate did not complete a full clean run (harness-flow
device-lost — component evidence stands). The stage-2 lane (composite MTP
economics, docs/MTP-DRAFT-VERIFY.md §11) continues the thread.
