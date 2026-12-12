#!/usr/bin/env bash
# r5_build_treat.sh — CLEAN-source treat-library rebuild for F-EP2 E2E r5
# (D17 delta #4: r4's treat lib 78dd0353 was superseded by the 2026-12-11
# 09:04Z W4-era rebuild of a DIRTY tree — fattn-sparse.cpp +363 /
# ggml-sycl.cpp +75 uncommitted; the current build-sycl bin lib b8c25ded is
# NOT a clean F-EP2 product contrast). Rebuild from CLEAN b2f3b8b0d in an
# isolated worktree + build dir; the dirty mainline tree is NOT touched (the
# w4-adopt lane owns its state). Flags mirrored 1:1 from
# build-sycl/CMakeCache.txt (verified 18:2xZ). -j2 (polite: imatrix co-runs).
#
# Host-side utility (deployed to ~/arc-infer-fep2/r5_build_treat.sh; launched
# detached per host-ops). Done marker: ~/arc-infer-fep2/logs/r5-build.done (rc).
# Log: ~/arc-infer-fep2/logs/r5-build.log
set -uo pipefail
SRC="$HOME/arc-infer-fep2/r5-src"
BLD="$HOME/arc-infer-fep2/r5-build"
LOGD="$HOME/arc-infer-fep2/logs"
mkdir -p "$LOGD"
LOG="$LOGD/r5-build.log"
{
  echo "=== r5 treat build start $(date -u +%FT%TZ)"
  # 1. isolated clean worktree at b2f3b8b0d (idempotent; detached)
  if [ ! -d "$SRC" ]; then
    git -C "$HOME/llama.cpp_mainline" worktree add --detach "$SRC" b2f3b8b0d || { echo "WORKTREE-ADD-FAIL"; exit 9; }
  fi
  echo "src head: $(git -C "$SRC" rev-parse HEAD) branch: $(git -C "$SRC" branch --show-current 2>/dev/null || echo detached)"
  git -C "$SRC" status --short | head -3
  # 2. configure — flags mirrored from build-sycl/CMakeCache.txt
  set +u
  # shellcheck disable=SC1091
  source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
  set -u
  cmake -B "$BLD" -S "$SRC" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
    -DGGML_SYCL=ON -DGGML_SYCL_DNN=ON -DGGML_SYCL_F16=ON -DGGML_SYCL_GRAPH=ON \
    -DGGML_SYCL_HOST_MEM_FALLBACK=ON -DGGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON \
    -DGGML_SYCL_SUPPORT_XMX=ON -DGGML_SYCL_TARGET=INTEL \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_CONNECT=OFF -DLLAMA_USE_PREBUILT_UI=ON \
    -DLLAMA_ALL_WARNINGS=ON -DLLAMA_ALL_WARNINGS_3RD_PARTY=OFF \
    -DLLAMA_BUILD_APP=ON -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_EXAMPLES=ON \
    -DLLAMA_BUILD_IS_DEV=ON -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_USE_SYSTEM_GGML=OFF \
    > /dev/null || { echo "CONFIGURE-FAIL"; exit 8; }
  echo "configure ok $(date -u +%FT%TZ)"
  # 3. build llama-bench target only (pulls ggml-sycl lib first)
  cmake --build "$BLD" -j2 --target llama-bench || { echo "BUILD-FAIL"; exit 7; }
  echo "=== build done rc=0 $(date -u +%FT%TZ)"
  # 4. D17 #4 provenance verification stamps (recorded; gates judged off-host)
  sha256sum "$BLD/bin/llama-bench" "$BLD/bin/libggml-sycl.so.1.2.0" "$BLD/bin/libggml-sycl.so.1"
  echo "fep2-knob-string-count: $(strings "$BLD/bin/libggml-sycl.so.1.2.0" | grep -c GGML_SYCL_FEP2)"
  echo "sparse-fa-knob-string-count: $(strings "$BLD/bin/libggml-sycl.so.1.2.0" | grep -c GGML_SYCL_SPARSE_FA_T)"
  ldd "$BLD/bin/llama-bench" | grep -E "ggml-sycl|not found" | head -5
  readelf -d "$BLD/bin/llama-bench" 2>/dev/null | grep -i runpath
} > "$LOG" 2>&1
rc=$?
echo "$rc" > "$LOGD/r5-build.done"
echo "r5-build rc=$rc (log: $LOG)"
exit $rc
