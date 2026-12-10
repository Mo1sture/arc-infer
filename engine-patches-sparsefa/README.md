# engine-patches-sparsefa — host-tree patch series for the sparse-FA / QSA indexer work (backlog item 4)

Versioned patch series for `~/llama.cpp_mainline` (branch `feature/kernel-sparsefa`),
following the `engine-patches/` (ROUTER_FUSED 5-patch) and `engine-patches-mtpdv/`
precedents: format-patch files + README + test sources, applied to the host tree
with `git am`, rebuilt with the cmake re-configure step (the ggml-sycl CMake uses
`file(GLOB)` — new sources land only at configure time; the engine-op README's
build note).

Design of record: `docs/SPARSE-FA.md` + `results/sparse-fa-design/` (PR #52).
Implementation record: `results/kernel-sparsefa-impl/README.md`.

## Base

- Host tree tip when the series was cut: `324f4e7c2` (item-3 MTP fused
  draft-verify kernel) on F-EP1 `3f185857e` on engine-op `c0589dc8c` lineage —
  merge-order F-EP1 ✓ → item-3 ✓ → this series (last). Both prior commits stay
  intact in the base (brief coexistence rule).
- Repo-side base: master `667df6a` (the item-3 merge) = branch point of
  `feature/kernel-sparsefa`.

## Series

| patch | target | content |
|---|---|---|
| `0001-ggml-sycl-TOP_K_MASK-kernel.patch` | `ggml/src/ggml-sycl/` | W2: +13 ggml-sycl.cpp (include + dispatch case + supports_op case), +N top-k-mask.cpp (kernel), +N top-k-mask.hpp — backend-only; the op, CPU reference, graph emission (qwen4exp.cpp fused branch) and the resolve_fused_ops probe all pre-exist. Semantics = `ggml_compute_forward_top_k_mask` (ggml-cpu/ops.cpp) EXACTLY; discrete output => raw-bit data movement => bit-exact gate class. |
| `0002-fatt-sparse-sycl-deterministic-compaction.patch` | `ggml/src/ggml-sycl/fattn-sparse.cpp` | W3: index-order (stable) 3-pass compaction replaces the atomic fetch_add (determinism contract, risk R5) + loud overflow guard (clamped count + overflow/total flags + truthful DEBUG report; R4). |

(FINAL: regenerate with `git format-patch` from the host tree after the
commits land; update this table + the test notes below.)

## Apply (host)

```sh
cd ~/llama.cpp_mainline
git status --short                      # record state (expect: clean / ?? out.txt)
git checkout feature/kernel-sparsefa    # or the branch tip
git am 0001-*.patch 0002-*.patch
# incremental build (oneAPI setvars with the set +u/-u guard; the cmake
# RECONFIGURE step is REQUIRED after adding top-k-mask.{hpp,cpp} — file(GLOB)):
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
cmake -S . -B build-sycl
cmake --build build-sycl -j3 --target llama-bench llama-server llama-perplexity test-backend-ops
```

Verify the new source landed in the build graph (engine-op B.i lesson):
`grep -c "top-k-mask" build-sycl/ggml/src/ggml-sycl/CMakeFiles/ggml-sycl.dir/build.make`
(> 0 expected).

## Test

`test_top_k_mask.cpp` (this dir) — op-level BIT-EXACT correctness for the
W2 kernel: bit-level golden transcribing the CPU reference + the
`scripts/sparse_fa_mask_semantics.py` T1/T2 fixtures (production geometry
kpool=4 / n_top=min(n_pool,512) / 3-cell tail; variants normal/invisible/dup/
overlap/oob/sentinel/allinvis/randbits/noblocks/noscore/noscore_noblocks;
n_kv ∈ {512, 8192, 143360} × {F16, F32} × T=1 + T=4 broadcast-mask cases).
Gates: EXACT byte equality vs golden (discrete-output class — no fp tolerance);
`--cpu-only` cross-checks the golden against the in-tree CPU reference.

```sh
g++ -O2 -std=c++17 -I ~/llama.cpp_mainline/ggml/include \
    test_top_k_mask.cpp -o test_top_k_mask \
    -L ~/llama.cpp_mainline/build-sycl/bin \
    -lggml-base -lggml-cpu -lggml-sycl \
    -Wl,-rpath,$HOME/llama.cpp_mainline/build-sycl/bin
./test_top_k_mask               # SYCL path (sched [SYCL, CPU])
./test_top_k_mask --cpu-only    # CPU reference vs golden
```

Runner: repo `scripts/sparse_fa_impl_w2_test.sh` (preflight + build + both
modes + verdict). W3 verification: `scripts/sparse_fa_impl_w3_det.sh`
(determinism sessions per the n≥2-3 discipline) + the contract suite
`python3 scripts/sparse_fa_mask_semantics.py` (kept green, extended if the
implementation adds contract surface).

## Correctness notes (learned the hard way — recorded)

(FILL AT LAND: any kernel/compile/test findings, e.g. the W1 investigation's
llama-bench -p/-n separate-test structure finding that shaped the validation
protocol — recorded in results/kernel-sparsefa-impl/README.md §3.)