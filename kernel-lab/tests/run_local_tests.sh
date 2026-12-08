#!/usr/bin/env bash
# run_local_tests.sh — off-host correctness runner for the kernel-fusion
# workstream. Builds + runs the host-only router-semantics fixture tests
# (tests/test_router_ref.cpp) with any C++17 compiler — no SYCL/GPU needed.
# The device-side counterpart (router_fusion --device ...) runs on the B50
# host via scripts/run_lab.sh --fusion.
#
# Usage: ./run_local_tests.sh   (exit 0 = all pass)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CXX="${CXX:-g++}"
BIN="$(mktemp -d)/test_router_ref"

echo "== local tests: router_ref semantics fixtures ($CXX) =="
"$CXX" -std=c++17 -O2 -Wall -Wextra -I"$HERE/../src" "$HERE/test_router_ref.cpp" -o "$BIN"
"$BIN"
rc=$?
echo "exit=$rc"
exit $rc
