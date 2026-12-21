#!/usr/bin/env bash
# launch-longctx-max.sh — serve-longctx WORKING-COPY deploy, CONSOLE MODE
# (2026-12-17 r2, user request: view the console via screen -x).
# Geometry unchanged: np1 x 286,720 (q8_0 ceiling), q8_0 KV, W4 zero-config
# ON, MTP/ngram OFF, temp0/seed1234, PLE -ot CPU, bind 0.0.0.0:8080.
# DIFF vs r1: output is NOT file-redirected — it streams to the screen
# session tty AND tees (append) to the log artifact, so `screen -x` shows
# the live console. No `exec`: bash stays parent of the pipeline (session
# lifetime = server lifetime). Detach C-a d; do NOT C-a k the window.
# setvars guard = run_baseline.sh:41-45 pattern.
set -u
BIN=~/llama.cpp_mainline/build-sycl/bin
LOG=~/arc-infer-serving/server-longctx-max.log
if [ -r /opt/intel/oneapi/setvars.sh ]; then
  set +u
  source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
  set -u
fi
mkdir -p ~/arc-infer-serving/slots-longctx
"$BIN/llama-server" -m ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf -ngl 99 --ctx-size 286720 -fa on --cache-type-k q8_0 --cache-type-v q8_0 -np 1 -b 2048 -ub 512 -ot per_layer_token_embd=CPU --temp 0 --seed 1234 --slot-save-path ~/arc-infer-serving/slots-longctx --metrics --jinja --host 0.0.0.0 --port 8080 2>&1 | tee -a "$LOG"
