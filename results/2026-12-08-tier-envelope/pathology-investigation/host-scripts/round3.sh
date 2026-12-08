#!/usr/bin/env bash
# round3.sh — op-profile comparison: VAL (existing debug log) vs UD (new debug run).
set -uo pipefail
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
BIN=$HOME/llama.cpp_mainline/build-sycl/bin
UD=$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf

echo "=== VAL profile (from round2 debug log) ==="
python3 /tmp/op_profile.py /tmp/round2_sycldebug.log 128 > /tmp/val_op_profile.txt 2>&1
head -70 /tmp/val_op_profile.txt

echo "=== UD debug run (tg128, REPS=1) ==="
GGML_SYCL_DEBUG=1 GGML_SYCL_DEV_DEBUG=1 "$BIN/llama-bench" -m "$UD" -r 1 -ngl 99 -fa 1 -p 0 -n 128 > /tmp/round3_ud_debug.log 2>&1
grep -E "tg128" /tmp/round3_ud_debug.log | tail -1 || { echo UD_BENCH_FAILED; tail -4 /tmp/round3_ud_debug.log; }

echo "=== UD profile ==="
python3 /tmp/op_profile.py /tmp/round3_ud_debug.log 128 > /tmp/ud_op_profile.txt 2>&1
head -70 /tmp/ud_op_profile.txt

echo ROUND3_DONE
date -u +%FT%TZ
