#!/usr/bin/env bash
# F-EP1: incremental rebuild after the vecdotq.hpp patch.
# Targets: llama-bench + llama-perplexity + test-backend-ops (ggml-sycl is
# their dependency — the patched lib builds first, then dependents relink).
set -uo pipefail
cd "$HOME/llama.cpp_mainline" || exit 9
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
TAG="${1:-fep1}"
echo "build start $(date -u +%FT%TZ) pin=$(git describe --tags 2>/dev/null) branch=$(git branch --show-current) head=$(git rev-parse --short HEAD)"
cmake --build build-sycl -j3 --target llama-bench llama-perplexity test-backend-ops
rc=$?
echo "RC=$rc end=$(date -u +%FT%TZ)"
echo "$rc" > "$HOME/arc-infer-fep1/logs/build-${TAG}.done"
exit $rc
