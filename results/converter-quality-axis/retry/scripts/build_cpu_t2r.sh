#!/bin/bash
# build_cpu_t2r.sh — CPU-only build of the STOCKPIN tree (0570c9701) for the
# incident fallback: the device wedge blocks every build-sycl binary (SYCL init
# throws without a healthy L0 device state — verified 19:05-19:09Z), while the
# CPU-config build of the SAME tree/commit is device-independent and numerically
# the same ggml-cpu path the -ngl 0 runs used. Insurance + fallback enabler.
set -uo pipefail
TREE=$HOME/llama.cpp_stockpin
OUT=$TREE/build-cpu
LOG=$TREE/build_cpu.log
mkdir -p "$OUT" && cd "$OUT" || exit 2
stamp() { date -u +%FT%TZ; }
echo "[$(stamp)] cmake configure (CPU-only: GGML_SYCL=OFF)"
cmake .. -DCMAKE_BUILD_TYPE=Release -DGGML_SYCL=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF > "$LOG" 2>&1 || { echo "[$(stamp)] CONFIGURE FAILED" >> "$LOG"; exit 1; }
echo "[$(stamp)] building targets -j2 (llama-imatrix llama-quantize llama-perplexity llama-cli)"
cmake --build . --target llama-imatrix llama-quantize llama-perplexity llama-cli -j2 >> "$LOG" 2>&1 \
    || { echo "[$(stamp)] BUILD FAILED" >> "$LOG"; exit 1; }
ls -la bin/llama-* >> "$LOG" 2>&1
echo "[$(stamp)] BUILD-CPU DONE" >> "$LOG"
