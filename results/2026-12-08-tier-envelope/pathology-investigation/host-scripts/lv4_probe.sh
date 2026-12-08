#!/usr/bin/env bash
set -uo pipefail
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
BIN=$HOME/llama.cpp_mainline/build-sycl/bin
run_probe() {
  local M="$1" TAG="$2" PORT="$3"
  local LOG=/tmp/lv4_$TAG.log
  rm -f "$LOG"
  "$BIN/llama-server" -m "$M" --jinja -ngl 99 --ctx-size 512 -fa on --host 127.0.0.1 --port "$PORT" -np 1 -lv 4 > "$LOG" 2>&1 &
  local SPID=$!
  for i in $(seq 1 160); do
    grep -q "model loaded\|listening on" "$LOG" 2>/dev/null && break
    kill -0 $SPID 2>/dev/null || { echo "$TAG: DIED EARLY"; tail -8 "$LOG"; return 1; }
    sleep 2
  done
  sleep 5; kill $SPID 2>/dev/null; wait $SPID 2>/dev/null
  echo "== $TAG: log_lines=$(wc -l < "$LOG") =="
  for pat in "loading tensor" "offload" "buffer" "lazy" "per_layer" "split" "backend" "on CPU" "device 0" "sycl"; do
    echo "   [$pat]: $(grep -ci "$pat" "$LOG")"
  done
  echo "-- sample loading-tensor lines:"
  grep -i "loading tensor" "$LOG" | head -4
  echo "-- CPU/host assignment candidates:"
  grep -iE "(cpu|host).{0,60}(tensor|buffer)|(tensor|buffer).{0,40}(cpu|host)" "$LOG" | grep -viE "threadpool|n_threads|host=|127.0.0.1" | head -12
}
run_probe "$HOME/models/Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3.gguf" val 8097
run_probe "$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf" ud 8098
echo PROBE2_DONE
