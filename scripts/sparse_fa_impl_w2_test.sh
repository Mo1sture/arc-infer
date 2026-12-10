#!/bin/bash
# sparse_fa_impl_w2_test.sh — build + run the TOP_K_MASK op-level test
# (bit-exact gate vs the CPU golden; both SYCL and CPU-only paths).
# Prereq: the W2 kernel files are applied to the tree + build-sycl rebuilt
# (cmake re-configure REQUIRED — ggml-sycl CMake uses file(GLOB)).
# Detached: setsid nohup ./sparse_fa_impl_w2_test.sh >w2t.log 2>&1 </dev/null &
set -uo pipefail
W="$HOME/arc-infer-sparsefa"
OUT="${OUT:-$W/w2}"
TREE="$HOME/llama.cpp_mainline"
BIN="$TREE/build-sycl/bin"
SRC="$W/test_top_k_mask.cpp"
mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

# trivial-kernel preflight (the wedge class): a tiny real GPU run before anything
log "preflight: trivial GPU probe (llama-bench -n 1 default ctx)"
timeout 300 "$BIN/llama-bench" -m "$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf" \
    -r 1 -ngl 99 -fa 1 -n 1 > "$OUT/preflight.log" 2>&1
rc_preflight=$?
log "preflight rc=$rc_preflight (nonzero => device suspect; the op test below will fault loudly)"

log "build test_top_k_mask"
g++ -O2 -std=c++17 -I "$TREE/ggml/include" \
    "$SRC" -o "$OUT/test_top_k_mask" \
    -L "$BIN" -lggml -lggml-base -lggml-cpu -lggml-sycl \
    -Wl,-rpath,"$BIN" > "$OUT/build_test.log" 2>&1
rc_build=$?
log "test build rc=$rc_build"
if [ "$rc_build" != 0 ]; then
    tail -30 "$OUT/build_test.log" | tee -a "$OUT/progress.log"
    touch "$OUT/w2_test.done"
    exit 1
fi

log "run CPU-only mode (golden cross-check vs the in-tree CPU reference)"
timeout 900 "$OUT/test_top_k_mask" --cpu-only > "$OUT/test_cpu.log" 2>&1
rc_cpu=$?
log "cpu-only rc=$rc_cpu: $(tail -2 "$OUT/test_cpu.log" | tr '\n' ' ')"

log "run SYCL mode (kernel vs golden — BIT-EXACT gate)"
timeout 900 "$OUT/test_top_k_mask" > "$OUT/test_sycl.log" 2>&1
rc_sycl=$?
log "sycl rc=$rc_sycl: $(tail -2 "$OUT/test_sycl.log" | tr '\n' ' ')"

{
    echo "=== W2 op-level test summary $(date -u +%FT%TZ)"
    echo "preflight_rc=${rc_preflight:-?} build_rc=${rc_build:-?}"
    echo "cpu_only_rc=$rc_cpu (0 => the in-tree CPU reference matches the golden bit-exactly)"
    echo "sycl_rc=$rc_sycl (0 => the SYCL kernel matches the golden bit-exactly)"
    echo "VERDICT: $([ "$rc_cpu" = 0 ] && [ "$rc_sycl" = 0 ] && echo PASS || echo FAIL)"
} | tee "$OUT/test_verdict.txt"
touch "$OUT/w2_test.done"
log "W2-TEST COMPLETE"
