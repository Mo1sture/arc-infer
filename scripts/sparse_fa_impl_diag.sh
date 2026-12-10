#!/bin/bash
# sparse_fa_impl_diag.sh — TEMP: build the instrumented fattn-sparse.cpp and
# probe WHICH applicable() gate rejects the QSA decode FA calls (the W1
# investigation: zero [FA-SPARSE] lines at every ctx >= 5120 with
# GGML_SYCL_SPARSE_FA=1 + DEBUG=1, rc=0 arms — the path never engages).
#
# Steps: (1) incremental build with the diag patch (diag-staging source,
# already scp'd to the tree by the caller), (2) 8k DEBUG arm -n 4,
# (3) grep [FA-SPARSE-DIAG lines -> the gate inputs are printed per call.
# The diag is one-shot (3 decode-shaped calls), DEBUG-gated, reverted-or-kept
# per the record's decision.
# Detached: setsid nohup ./sparse_fa_impl_diag.sh >diag.log 2>&1 </dev/null &
set -uo pipefail
W="$HOME/arc-infer-sparsefa"
OUT="${OUT:-$W/diag}"
TREE="$HOME/llama.cpp_mainline"
BIN="$TREE/build-sycl/bin"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

log "diag build start (incremental: fattn-sparse.cpp only)"
cd "$TREE"
cmake --build build-sycl -j3 --target llama-bench > "$OUT/build.log" 2>&1
rc=$?
log "diag build rc=$rc (lib sha: $(sha256sum "$BIN/libggml-sycl.so.1.2.0" | cut -c1-16))"
if [ "$rc" != 0 ]; then
    tail -30 "$OUT/build.log" | tee -a "$OUT/progress.log"
    touch "$OUT/diag.done"
    exit 1
fi

log "probe arm: 8k DEBUG -n 4 (SPARSE_FA=1 DEBUG=1)"
GGML_SYCL_SPARSE_FA=1 GGML_SYCL_SPARSE_FA_DEBUG=1 timeout 900 \
    "$BIN/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 -p 8064 -n 4 \
    > "$OUT/probe_8k.log" 2>&1
rc=$?
log "probe arm rc=$rc"
grep "FA-SPARSE-DIAG" "$OUT/probe_8k.log" > "$OUT/diag_lines.txt" 2>&1 || echo "NO-DIAG-LINES" > "$OUT/diag_lines.txt"
grep "FA-SPARSE]" "$OUT/probe_8k.log" | head -5 >> "$OUT/diag_lines.txt" 2>/dev/null || true
log "diag lines: $(wc -l < "$OUT/diag_lines.txt")"
cat "$OUT/diag_lines.txt" | tee -a "$OUT/progress.log"
touch "$OUT/diag.done"
log "DIAG COMPLETE"
