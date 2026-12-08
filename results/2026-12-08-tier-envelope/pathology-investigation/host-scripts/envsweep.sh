#!/usr/bin/env bash
set -uo pipefail
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
BIN=$HOME/llama.cpp_mainline/build-sycl/bin
VAL=$HOME/models/Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3.gguf
run() {
  local TAG="$1"; shift
  local LOG=/tmp/envsweep_$TAG.log
  echo "=== $TAG: env $* ==="
  env "$@" "$BIN/llama-bench" -m "$VAL" -r 2 -ngl 99 -fa 1 -p 0 -n 128 > "$LOG" 2>&1
  local rc=$?
  grep -E "tg128" "$LOG" | tail -1 || { echo "  FAILED rc=$rc"; tail -4 "$LOG"; }
}
run dmmv1      GGML_SYCL_PRIORITIZE_DMMV=1
run mmidesimd0 GGML_SYCL_MMID_ESIMD=0
run mmvqwide0  GGML_SYCL_MMVQ_WIDE=0
run precbf16   GGML_SYCL_DYNAMIC_PRECISION=BF16
run xmxshapes0 GGML_SYCL_XMX_GATHER_SHAPES=0
echo ENVSWEEP_DONE
date -u +%FT%TZ
