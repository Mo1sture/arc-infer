#!/usr/bin/env bash
# post-build checks for the fused/latency-roles lane:
# 1. wait for build2 to finish (make in build-sycl)
# 2. compile + run the stream-GEMV op test (SYCL + CPU reference)
# 3. run the OPTIME census on the fused build (census3)
set -uo pipefail

TREE="$HOME/llama.cpp_mainline"
BIN="$TREE/build-sycl/bin"
OUT="$HOME/arc-infer-fused-ops"
MODEL="$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
ONEAPI_LD="/opt/intel/oneapi/2026.1/lib"

log() { echo "[$(date -u +%FT%TZ)] $*"; }

log "waiting for build2 (make -j2 process)..."
while pgrep -f "make -j2" >/dev/null 2>&1; do sleep 20; done
sleep 3
tail -2 "$OUT/build2.log"
if grep -qE "Error [12]" "$OUT/build2.log" || [ ! -x "$BIN/llama-bench" ]; then
    log "BUILD FAILED — see build2.log"; exit 1
fi
log "build OK (llama-bench present)"

log "compiling op test..."
g++ -O2 -std=c++17 -I "$TREE/ggml/include" -I "$TREE/ggml/src" \
    "$TREE/../arc-infer-fused-ops/test_stream_gemv.cpp" -o "$OUT/test_stream_gemv" \
    -L "$BIN" -lggml -lggml-base -lggml-cpu -lggml-sycl \
    -Wl,-rpath,"$BIN" 2>&1 | tail -5
if [ ! -x "$OUT/test_stream_gemv" ]; then log "OP TEST COMPILE FAILED"; exit 1; fi

log "running op test (SYCL backend)..."
LD_LIBRARY_PATH="$BIN:$ONEAPI_LD" "$OUT/test_stream_gemv" 2>&1 | tail -8
rc_sycl=$?
log "op test SYCL rc=$rc_sycl"

log "running census3 (OPTIME, fused build)..."
( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD" GGML_SYCL_OPTIME=1
  timeout 900 "$BIN/llama-bench" -m "$MODEL" -ngl 99 -fa 1 -p 0 -n 128 -r 1 ) \
    > "$OUT/census-base/optime3.log" 2>&1
log "census3 rc=$?"
grep -c "OPTIME" "$OUT/census-base/optime3.log" | sed 's/^/optime lines: /'
log "post-build checks done"
