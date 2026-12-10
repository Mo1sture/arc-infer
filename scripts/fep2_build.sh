#!/usr/bin/env bash
# fep2_build.sh — F-EP2: incremental rebuild after the codebook-dot patch.
# Targets: llama-bench + llama-perplexity + test-backend-ops (ggml-sycl is
# their dependency — the patched lib builds first, then dependents relink).
# vecdotq.hpp is a header: the rebuild recompiles every TU that includes it
# (mmq/mmvq/fattn consumers + mtp-dv) — F-EP1 precedent ~28 min ccache-cold.
# Done marker: ~/arc-infer-fep2/logs/build-<TAG>.done (rc).
set -uo pipefail
cd "$HOME/llama.cpp_mainline" || exit 9
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
TAG="${1:-fep2}"
mkdir -p "$HOME/arc-infer-fep2/logs"
echo "build start $(date -u +%FT%TZ) pin=$(git describe --tags 2>/dev/null) branch=$(git branch --show-current) head=$(git rev-parse --short HEAD)"
cmake --build build-sycl -j3 --target llama-bench llama-perplexity test-backend-ops
rc=$?
echo "RC=$rc end=$(date -u +%FT%TZ)"
echo "$rc" > "$HOME/arc-infer-fep2/logs/build-${TAG}.done"
exit $rc