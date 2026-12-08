#!/usr/bin/env bash
# run_lab.sh — build + run the GEMV microbench on the B50 host under both
# device selectors, with stack version stamps (repo convention: every number
# recorded with config + driver/runtime versions). Runs ON the host.
#
# Usage: ./run_lab.sh [--quick] [--fusion]
#   --fusion  also builds + runs the router-fusion prototype (router_fusion)
#             on SEL_LZ only (LZ won the 2026-12-07 selector bake-off; the
#             fusion A/B is same-window LZ; correctness gates timing).
# Env:   SEL_LZ (default level_zero:gpu:0), SEL_OCL (default opencl:gpu:1),
#        OUT (default <repo>/results/2026-12-07-gemv-roofline)
set -uo pipefail

QUICK=""
FUSION=0
for a in "$@"; do
  case "$a" in
    --quick) QUICK=1 ;;
    --fusion) FUSION=1 ;;
    *) echo "unknown arg: $a" >&2; exit 2 ;;
  esac
done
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

# --- GPU preflight (wedged-device guard; retries tolerate transient driver
#     states seen after xe engine resets — 2026-12-08 incident note) ---
# NOTE: no `sycl-ls | grep -q` under pipefail — grep -q exits early, sycl-ls
# gets SIGPIPE, pipefail reports failure though the GPU IS visible (observed
# 2026-12-08). Capture, then bash-pattern match.
GPU_OK=0
for i in 1 2 3 4 5; do
  LS_OUT="$(sycl-ls 2>/dev/null || true)"
  if [[ "$LS_OUT" == *":gpu"* ]]; then GPU_OK=1; break; fi
  echo "preflight attempt $i: no GPU in sycl-ls; retrying in 10s" >&2
  sleep 10
done
if [ "$GPU_OK" != 1 ]; then
  echo "PREFLIGHT FAIL: no GPU in sycl-ls after 5 attempts (device wedged/absent?)" >&2
  exit 1
fi
echo "preflight ok:"
echo "$LS_OUT" | grep -i gpu

# --- trivial-kernel run check (enumeration alone is insufficient: the device
#     can hang while still enumerable — 2026-12-07/08 incident lesson) ---
for sel in "$SEL_LZ" "$SEL_OCL"; do
  if [ -x /tmp/sycl_min ]; then
    MIN_OUT="$(timeout 90 /tmp/sycl_min "$sel" 2>/dev/null || true)"
    if [[ "$MIN_OUT" != *ALL_OK* ]]; then
      echo "PREFLIGHT FAIL: trivial kernel did not complete on $sel" >&2
      exit 1
    fi
    echo "trivial-kernel ok: $sel"
  else
    echo "WARN: /tmp/sycl_min missing — skipping trivial-kernel preflight"
  fi
done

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
[ -n "$QUICK" ] && RUNOPT="--quick"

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

# --- router-fusion prototype (kernel-fusion workstream; LZ only) ---
if [ "$FUSION" = 1 ]; then
  if [ ! -x "$BUILD/router_fusion" ]; then echo "FUSION BUILD FAIL: $BUILD/router_fusion missing" >&2; exit 1; fi
  log="$OUT/router_fusion_lz_$(date -u +%Y%m%dT%H%M%SZ).log"
  csv="$OUT/router_fusion_lz.csv"
  echo "== run router_fusion ($SEL_LZ) $RUNOPT -> $log =="
  timeout 1800 "$BUILD/router_fusion" --device "$SEL_LZ" --csv "$csv" $RUNOPT 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  echo "exit=$rc log=$log" | tee -a "$log"
  [ "$rc" != 0 ] && exit "$rc"
fi

echo "done — artifacts in $OUT"