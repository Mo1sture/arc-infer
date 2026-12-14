#!/usr/bin/env bash
# build_knobs_aot.sh — AOT spir64_gen bmg-g21 large-GRF build (research lever #4a,
# docs/FRESH-LEVERS-20261213.md; branch build/knobs, 2026-12-14).
#
# Question: does the AOT build (GGML_SYCL_DEVICE_ARCH=bmg-g21, the tree's
# spir64_gen path + -ze-opt-enable-auto-large-GRF-mode, ggml-sycl/CMakeLists
# lines 252-305) move decode vs the current JIT build (GGML_SYCL_DEVICE_ARCH
# empty)? Modelled +0-10% (256-register file feeds f16/bf16 to dpas with zero
# decode step, fewer ESIMD spills).
#
# Build env facts (verified 2026-12-14):
#   - intel-ocloc 26.40.40196.15-1~26.04~ppa1 installed via apt (/usr/bin/ocloc;
#     was MISSING from the oneAPI 2026.1 compiler install — icpx warned
#     "ocloc tool could not be found"; the apt pkg matches compute-runtime)
#   - llvm-foreach lives at compiler/2026.1/bin/compiler/ (NOT on the setvars
#     PATH — icpx's AOT link step invokes it; PATH extended here)
#   - bmg-g21 is a valid ocloc device (lspci: Battlemage G21 [Arc Pro B50]
#     8086:e212; ocloc device list includes bmg-g21/-a0/-a1/-b0)
#   - AOT compile smoke verified: icpx -fsycl-targets=spir64_gen with the tree's
#     exact backend options builds a device image (2026-12-14T01:00Z)
#
# Flags mirror build-sycl (the JIT control, lib sha 6cfcaf1b416650a5, tree
# 3fa2d131d) EXCEPT -DGGML_SYCL_DEVICE_ARCH=bmg-g21; tests/examples OFF to
# save time/disk (36G free). nice 19: the KV-quant sibling lane stays scheduled.
set -uo pipefail

TREE="${TREE:-$HOME/llama.cpp_mainline}"
OUT="${OUT:-$TREE/build-aot}"
DIR="$HOME/arc-infer-build-knobs"
LOG="$DIR/build-aot.log"
mkdir -p "$DIR"

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
export PATH="/opt/intel/oneapi/compiler/2026.1/bin/compiler:$PATH"

echo "=== configure $(date -u +%FT%TZ) arch=bmg-g21 out=$OUT"
cmake -S "$TREE" -B "$OUT" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/opt/intel/oneapi/compiler/2026.1/bin/icx \
  -DCMAKE_CXX_COMPILER=/opt/intel/oneapi/compiler/2026.1/bin/icpx \
  -DGGML_NATIVE=ON -DGGML_OPENMP=ON \
  -DGGML_SYCL=ON -DGGML_SYCL_TARGET=INTEL -DGGML_SYCL_F16=ON \
  -DGGML_SYCL_DNN=ON -DGGML_SYCL_GRAPH=ON -DGGML_SYCL_HOST_MEM_FALLBACK=ON \
  -DGGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON -DGGML_SYCL_SUPPORT_XMX=ON \
  -DGGML_SYCL_DEVICE_ARCH=bmg-g21 \
  -DMKL_LINK=dynamic -DMKL_SYCL_LINK=dynamic \
  -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  >> "$LOG" 2>&1
rc=$?
echo "configure rc=$rc $(date -u +%FT%TZ)"
[ "$rc" != 0 ] && { tail -5 "$LOG"; exit "$rc"; }
grep -m2 "spir64_gen AOT\|XMX dequant-GEMM sub-group" "$LOG" || true

echo "=== build $(date -u +%FT%TZ) (nice 19, -j${BUILD_JOBS:-2})"
# -j2 not -j3: the first attempt (-j3) OOM-killed mmvq.cpp.o at 01:49Z (9.1G
# box, the KV-quant lane's llama-bench holding ~3.1G; the AOT SPIR-V+ocloc
# peak of the ESIMD-heavy mmvq.cpp exceeds the remainder). ninja resumes from
# the cached objects; BUILD_JOBS=1 if OOM recurs.
nice -n 19 cmake --build "$OUT" -j "${BUILD_JOBS:-2}" >> "$LOG" 2>&1
rc=$?
echo "build rc=$rc $(date -u +%FT%TZ)"
[ "$rc" != 0 ] && { tail -8 "$LOG"; exit "$rc"; }

ls -la "$OUT/bin/llama-bench" "$OUT/bin/libggml-sycl.so.1.2.0" 2>/dev/null
sha256sum "$OUT/bin/libggml-sycl.so.1.2.0" | cut -c1-16

# quick AOT smoke (GPU, -p 512 -n 8 -r 1): proves the AOT image loads + runs
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
LD_LIBRARY_PATH="$OUT/bin:${LD_LIBRARY_PATH:-}" \
  timeout 300 "$OUT/bin/llama-bench" -m "$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf" \
  -r 1 -ngl 99 -fa 1 -p 512 -n 8 >> "$LOG" 2>&1
echo "smoke rc=$? $(date -u +%FT%TZ)"
tail -4 "$LOG"
echo "DONE $(date -u +%FT%TZ)"
