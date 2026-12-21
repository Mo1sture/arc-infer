#!/usr/bin/env bash
# t1-sync-build.sh — full serving-set build for the T1 sync lane (2026-12-21).
# Pattern: ~/upstream-reverify/prefill-bisect/build-unit.sh (2026-12-18 proven),
# scope changed: FULL build (all default targets: llama-server + libs + tools),
# NOT llama-bench-only — the serving set needs the server.
# Logs + rc marker under ~/upstream-reverify/t1-sync/.
set -u
WT=~/llama-t1-sync
OUT=~/upstream-reverify/t1-sync
mkdir -p "$OUT"
LOG="$OUT/build.log"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
log "=== t1-sync build start (wt=$WT) ==="
AVAIL=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
log "disk avail: ${AVAIL}G (guard: 8G — pre-reg §0)"
if [ "${AVAIL:-0}" -lt 8 ]; then log "FATAL: disk below 8G"; echo 3 > "$OUT/build.rc"; exit 3; fi
cd "$WT" || { log "FATAL: no worktree"; echo 3 > "$OUT/build.rc"; exit 3; }
log "worktree HEAD: $(git rev-parse HEAD) (branch $(git branch --show-current))"
git log --oneline -6 >> "$LOG" 2>&1
# setvars nounset guard (the three-prior-lanes trap) BEFORE cmake
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
export ONEAPI_ROOT="${ONEAPI_ROOT:-/opt/intel/oneapi}"
log "ONEAPI_ROOT=$ONEAPI_ROOT"
# pre-reg §2 flag set (bisect build-unit.sh verbatim; tests/examples OFF)
cmake -S . -B build-sycl \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/opt/intel/oneapi/compiler/2026.1/bin/icx \
  -DCMAKE_CXX_COMPILER=/opt/intel/oneapi/compiler/2026.1/bin/icpx \
  -DGGML_SYCL=ON -DGGML_SYCL_F16=ON -DGGML_SYCL_DNN=ON -DGGML_SYCL_GRAPH=ON \
  -DGGML_SYCL_HOST_MEM_FALLBACK=ON -DGGML_SYCL_SUPPORT_XMX=ON \
  -DGGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON -DGGML_SYCL_TARGET=INTEL \
  -DGGML_CPU=ON -DGGML_NATIVE=ON -DGGML_OPENMP=ON \
  -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  >> "$LOG" 2>&1
CRC=$?
log "configure rc=$CRC"
if [ $CRC -ne 0 ]; then log "CONFIGURE FAILED"; echo 2 > "$OUT/build.rc"; exit 2; fi
grep -E "^GGML_SYCL:|^GGML_SYCL_F16:|^GGML_SYCL_DNN:|^GGML_SYCL_GRAPH:|^GGML_SYCL_SUPPORT_XMX:|^GGML_SYCL_TARGET:|^GGML_NATIVE:|^GGML_CPU:|^CMAKE_BUILD_TYPE:|^CMAKE_CXX_COMPILER:|^LLAMA_BUILD_TESTS:|^LLAMA_BUILD_EXAMPLES:|^GGML_BUILD_TESTS:" build-sycl/CMakeCache.txt >> "$LOG" 2>&1
F16=$(grep -c "^GGML_SYCL_F16:BOOL=ON" build-sycl/CMakeCache.txt || true)
log "F16=ON check: $F16 (must be 1 - the silent-FP32 trap)"
if [ "$F16" != "1" ]; then log "FATAL: GGML_SYCL_F16 not ON"; echo 2 > "$OUT/build.rc"; exit 2; fi
grep -m1 -i "SYCL compiler" "$LOG" || log "WARN: no 'SYCL compiler' banner line found in log"
log "build start: nice -n 10 cmake --build build-sycl -j3 (FULL: all default targets)"
nice -n 10 cmake --build build-sycl -j3 >> "$LOG" 2>&1
BRC=$?
log "build rc=$BRC"
if [ $BRC -eq 0 ]; then
  log "stamps:"
  {
    echo "=== t1-sync build stamp $(date -u +%FT%TZ) ==="
    echo "worktree HEAD: $(git rev-parse HEAD)"
    git log --format="%H %s" -5
    echo "--- key binary sha256:"
    sha256sum build-sycl/bin/llama-server build-sycl/bin/llama-bench build-sycl/bin/libggml-sycl.so* build-sycl/bin/libggml-base.so* build-sycl/bin/libggml-cpu.so* build-sycl/bin/libllama.so* build-sycl/bin/libllama-common.so* 2>/dev/null
    echo "--- embedded build stamp:"
    strings build-sycl/bin/llama-bench 2>/dev/null | grep -m1 "^build: " || echo "(none)"
    echo "--- bin inventory count:"
    ls build-sycl/bin | wc -l
  } >> "$OUT/build-stamps.txt" 2>&1
  cat "$OUT/build-stamps.txt" >> "$LOG"
fi
echo $BRC > "$OUT/build.rc"
touch "$OUT/build.done"
log "=== t1-sync build done rc=$BRC"
exit $BRC