# engine-patches-fep1/ — host-tree patch series for the MMVQ IQ2_XXS dequant restructure (F-EP1)

Versioned patch series for `~/llama.cpp_mainline` on the B50 host (F-EP1 =
the production-integration step of the expert-path kernel workstream: the
verdict-grade lab v3 dequant restructure, results/kernel-expert-path/ §4
design pointers). Same convention as `engine-patches/` (engine-op step B):
repo-committed `git format-patch` files + README, applied to the host
checkout, built, validated.

## Provenance

- Base: `c0589dc8c` (b12992-6-gc0589dc8c — the engine-op series tip 5/5 on
  branch `engine-op-router-fused`; the tree of record for the expert-path RE)
- Series branch: `fep1-mmvq-iq2xxs` (host tree), 1 commit, `git format-patch`:
  - `3f185857e` ggml-sycl: MMVQ IQ2_XXS dot — uint64 grid-entry load +
    register extract (F-EP1)
- Files: `0001-*.patch` (regenerate if the series is amended; this README is
  committed alongside)
- Host tree state when applied: clean at c0589dc8c (only the user's untracked
  `out.txt`, untouched — engine-op convention). Post-apply `git status
  --short`: only `?? out.txt`.
- Build note: `vecdotq.hpp` is a header — the incremental rebuild recompiles
  every TU that includes it (mmq.cpp, mmvq.cpp, fattn-common.hpp consumers +
  the fattn template-instances), ~28 min on the B50 host with ccache cold for
  the changed header (logs/build-fep1.log, RC=0 2026-12-09T22:05:55Z). No
  cmake re-configure needed (no new files).

## Patch contents (the whole series is one logical change)

`ggml/src/ggml-sycl/vecdotq.hpp` (+15/−2, one function
`vec_dot_iq2_xxs_q8_1`): the per-32-weight-group grid access goes from 8
byte-pointer loads (`(const uint8_t *)(iq2xxs_grid + aux8[l])`, then
`grid[j]`) to ONE uint64 entry load (`iq2xxs_grid[aux8[l]]`) + 8 register
byte-extracts (`(uint8_t)((entry >> (8*j)) & 0xff)`). Value-identical on
little-endian; `gridj` keeps the uint8_t type of `grid[j]`, so the int
accumulation (`sumi += q8[j] * gridj * (±1)`, ascending l/j order) and the
group-scale chain (`d * sumi`, applied once per group) are untouched ⇒
**bitwise-exact output** — verified in production: 160/160 dump files
sha256-identical pre vs post patch (results/kernel-fep1/ §3.1).

- The in-tree precedent is the IQ2_XS dot immediately below (uint64-entry
  loads + dp4a) — same file, same pattern class.
- ONE function covers BOTH IQ2_XXS GEMV call sites: the MMVQ MoE decode path
  (via `vec_dot_iq2_xxs_q8_1_moe`, mmvq.cpp:16-19 → the production decode
  expert kernel) and the non-MoE `mul_mat_vec_q_iq2_xxs_q8_1` (mmvq.cpp:412).
- Deliberately OUT of scope (minimal-patch principle, recorded in the
  results README §1.2): `fused-gemm.cpp:475` (prefill-only XMX grouped GEMM —
  patching it would change prefill numerics outside the decode verdict) and
  `dequantize.hpp:469` (dequantize/repack — off the decode hot path).
- v3b (the lab's re-associated variant) has NO production analogue: the
  production int dot already applies the group scale once per group — the
  structure v3b approximates on the lab's fp path. Documented choice:
  bitwise-exact v3 (results/kernel-fep1/ §1.1).

## Apply (host)

```sh
cd ~/llama.cpp_mainline
git status --short                      # record state (expect: clean / ?? out.txt)
git checkout -b fep1-mmvq-iq2xxs c0589dc8c   # or the existing branch
git am engine-patches-fep1/0001-*.patch
# incremental build (oneAPI setvars with the set +u/-u guard):
bash ~/arc-infer-fep1/fep1_build.sh fep1     # targets llama-bench llama-perplexity test-backend-ops
```

## Test (host)

`test_mmvq_iq2xxs.cpp` (this dir) — op-level correctness for the production
MMVQ IQ2 expert path on the production UD shapes (gate/up IQ2_XXS
[2048,512,256] = the patched dot; down IQ2_XS [512,2048,256] = unpatched
adjacency), 40 rotating instances, BOTH backends (two schedulers with
independent backends — the [SYCL,CPU] one places the op on SYCL, a CPU-only
scheduler gives the reference run; revision-1's shared-scheduler bug is
documented in the source). Gates: NMSE ≤ 5e-4 (test-backend-ops MUL_MAT_ID
class; measured 8.0e-5/8.9e-5 — the q8_1-vs-q8_K activation-quantization
asymmetry is the expected difference class) + `--dump PREFIX` raw-output
dumps for the pre/post-patch BITWISE gate + device-time medians
(corroborating, not verdict-grade).

```sh
# build (ON the host, against build-sycl; setvars sourced so ld resolves the
# oneAPI transitive deps — LD_LIBRARY_PATH is searched by ld):
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
g++ -O2 -std=c++17 -I ~/llama.cpp_mainline/ggml/include \
    test_mmvq_iq2xxs.cpp -o test_mmvq_iq2xxs \
    -L ~/llama.cpp_mainline/build-sycl/bin \
    -lggml -lggml-base -lggml-cpu -lggml-sycl \
    -Wl,-rpath,$HOME/llama.cpp_mainline/build-sycl/bin
./test_mmvq_iq2xxs --dump dumps/<tag>    # default: SYCL+CPU cross-check
# pre/post bitwise gate: sha256-compare dumps/<pre>_* vs dumps/<post>_*
#   (strip the run prefix; ALL files must match — sycl AND cpu)
# full validation chain (S1-S4: harness / bitwise / suite / PPL):
bash ~/arc-infer-fep1/fep1_verify_chain.sh
```

## Validation status

VERDICT-GRADE PASS — see `results/kernel-fep1/README.md` (stamped record:
RE + variant choice, correctness §3, E2E tg128 A-B-A +1.8% verdict-grade +
tok/J §4, provenance stamps §3.1.1). This README is the provenance doc; the
results dir carries the measured evidence.
