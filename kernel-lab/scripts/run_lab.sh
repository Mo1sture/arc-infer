#!/usr/bin/env bash
# run_lab.sh — build + run the GEMV microbench on the B50 host under both
# device selectors, with stack version stamps (repo convention: every number
# recorded with config + driver/runtime versions). Runs ON the host.
#
# Usage: ./run_lab.sh [--quick]
# Env:   SEL_LZ (default level_zero:gpu:0), SEL_OCL (default opencl:gpu:1),
#        OUT (default <repo>/results/2026-12-07-gemv-roofline)
set -uo pipefail

QUICK="${1:-}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"          # kernel-lab/ dir
REPO="$(dirname "$HERE")"                          # repo root
OUT="${OUT:-$REPO/results/2026-12-07-gemv-roofline}"
SEL_LZ="${SEL_LZ:-level_zero:gpu:0}"
SEL_OCL="${SEL_OCL:-opencl:gpu:1}"
mkdir -p "$OUT"

# setvars.sh references unset variables: nounset inside a sourced file kills
# the script silently (error swallowed by the redirect). Drop nounset around it.
set +u
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

# --- GPU preflight (wedged-device guard) ---
if ! sycl-ls 2>/dev/null | grep -q ':gpu'; then
  echo "PREFLIGHT FAIL: no GPU in sycl-ls (device wedged/absent?)" >&2
  exit 1
fi
echo "preflight ok:"
sycl-ls 2>/dev/null | grep -i gpu

# --- version stamp ---
STAMP_FILE="$OUT/stack_$(date -u +%Y%m%dT%H%M%SZ).txt"
{
  echo "host=$(hostname) kernel=$(uname -r) date=$(date -u +%FT%TZ)"
  echo "icx=$(icx --version 2>/dev/null | head -1)"
  echo "compute-runtime=$(dpkg-query -W -f='${Version}' libze-intel-gpu1 2>/dev/null || echo '?')"
  echo "level-zero=$(dpkg-query -W -f='${Version}' libze1 2>/dev/null || echo '?')"
  echo "cmake=$(cmake --version 2>/dev/null | head -1)"
  sycl-ls 2>/dev/null | grep -i gpu
} | tee "$STAMP_FILE"

# --- build (capture warnings for the selector bake-off record) ---
BUILD="$HERE/build"
echo "== configure =="
cmake -S "$HERE" -B "$BUILD" -DCMAKE_CXX_COMPILER="$(command -v icpx)" 2>&1 | tail -3
echo "== build =="
cmake --build "$BUILD" -j3 2>&1 | tee "$OUT/build_$(date -u +%Y%m%dT%H%M%SZ).log"
if [ ! -x "$BUILD/gemv_bench" ]; then echo "BUILD FAIL" >&2; exit 1; fi

RUNOPT=""
[ "$QUICK" = "--quick" ] && RUNOPT="--quick"

# --- runs ---
for pair in "lz:$SEL_LZ" "ocl:$SEL_OCL"; do
  tag="${pair%%:*}"; sel="${pair#*:}"
  log="$OUT/run_${tag}_$(date -u +%Y%m%dT%H%M%SZ).log"
  csv="$OUT/gemv_${tag}.csv"
  echo "== run $tag ($sel) $RUNOPT -> $log =="
  timeout 1800 "$BUILD/gemv_bench" --device "$sel" --csv "$csv" $RUNOPT 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  echo "exit=$rc log=$log" | tee -a "$log"
done

echo "done — artifacts in $OUT"