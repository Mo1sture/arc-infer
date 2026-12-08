#!/bin/bash
# usage: run_optime_bench.sh <LABEL> <model.gguf path>
# Runs tg128 bench with GGML_SYCL_OPTIME=1 against build-optime, logs to <LABEL>_run.log
set -x
LABEL=$1; MODEL=$2
OUT=~/kernel-lab/optime
cd ~/llama.cpp_mainline
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
echo "START $(date -Is) label=$LABEL model=$MODEL"
GGML_SYCL_OPTIME=1 ./build-sycl/bin/llama-bench -m "$MODEL" -r 1 -ngl 99 -fa 1 -p 0 -n 128 > "$OUT/${LABEL}_run.log" 2>&1
RC=$?
echo "RC=$RC END $(date -Is)"
touch "$OUT/${LABEL}_RUN_DONE"
exit $RC
