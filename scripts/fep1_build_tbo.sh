#!/usr/bin/env bash
# F-EP1: build test-backend-ops against the current tree state.
# Pre-patch invocation = the suite baseline; the binary is library-agnostic
# (RUNPATH + LD_LIBRARY_PATH swap vs the control snapshot gives the
# pre/post-patch A/B without rebuilding the test TU).
set -uo pipefail
cd "$HOME/llama.cpp_mainline" || exit 9
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
TAG="${1:-tbo}"
echo "build start $(date -u +%FT%TZ) pin=$(git describe --tags 2>/dev/null) target=test-backend-ops"
cmake --build build-sycl -j3 --target test-backend-ops
rc=$?
echo "RC=$rc end=$(date -u +%FT%TZ)"
echo "$rc" > "$HOME/arc-infer-fep1/logs/build-${TAG}.done"
exit $rc
