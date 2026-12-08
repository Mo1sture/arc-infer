#!/usr/bin/env bash
set -uo pipefail
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
BIN=$HOME/llama.cpp_mainline/build-sycl/bin
VAL=$HOME/models/Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3.gguf
run() {
  local TAG="$1"; shift
  local LOG=/tmp/round2_$TAG.log
  echo "=== $TAG: $* ==="
  "$BIN/llama-bench" -m "$VAL" -r 1 -ngl 99 -fa 1 -p 0 -n 128 "$@" > "$LOG" 2>&1
  local rc=$?
  grep -E "tg128" "$LOG" | tail -1 || { echo "  FAILED rc=$rc"; tail -4 "$LOG"; }
}
run ot_exps    -ot "ffn_(gate|up|down)_exps=CPU"
run ot_xxs     -ot "blk\.(1[0-9]|2[0-9])\..*_exps=CPU"
run ot_sband   -ot "blk\.([0-9]|3[0-9])\..*_exps=CPU"
echo "=== memtrace: GGML_SYCL_MEMTRACE=1 ==="
GGML_SYCL_MEMTRACE=1 "$BIN/llama-bench" -m "$VAL" -r 1 -ngl 99 -fa 1 -p 0 -n 128 > /tmp/round2_memtrace.log 2>&1
grep -E "tg128" /tmp/round2_memtrace.log | tail -1
echo "memtrace lines: $(wc -l < /tmp/round2_memtrace.log)"; grep -icE "memcpy|transfer|H2D|D2H|host" /tmp/round2_memtrace.log || true
echo "=== sycldebug ==="
GGML_SYCL_DEBUG=1 GGML_SYCL_DEV_DEBUG=1 "$BIN/llama-bench" -m "$VAL" -r 1 -ngl 99 -fa 1 -p 0 -n 128 > /tmp/round2_sycldebug.log 2>&1
grep -E "tg128" /tmp/round2_sycldebug.log | tail -1
echo "sycldebug lines: $(wc -l < /tmp/round2_sycldebug.log)"
echo ROUND2_DONE
date -u +%FT%TZ
