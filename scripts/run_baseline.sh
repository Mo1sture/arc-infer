#!/usr/bin/env bash
# run_baseline.sh — record llama.cpp incumbent baselines on the B50, with the
# stack versions stamped into every run (repo convention: numbers are recorded
# with config + driver/runtime versions). Runs ON the B50 host; GPU must be
# exclusive (scripts/server_window.sh stop).
#
# Usage: ./run_baseline.sh <model.gguf> [tag]
# Output: $OUT_DIR/<tag>_<label>.log  (raw llama-bench output, kept verbatim)
#         $OUT_DIR/baseline.csv       (version-stamped index; row format
#                                      finalized against real output on first run)
set -euo pipefail

MODEL="${1:?usage: run_baseline.sh <model.gguf> [tag]}"
TAG="${2:-$(basename "$MODEL" .gguf | tr ' /' '__')}"
BIN="${BIN:-$HOME/llama.cpp_mainline/build-sycl/bin}"
REPS="${REPS:-3}"
OUT_DIR="${OUT_DIR:-$HOME/arc-infer-baseline}"
mkdir -p "$OUT_DIR"

source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
PIN="$(git -C "$HOME/llama.cpp_mainline" describe --tags 2>/dev/null || echo unknown)"
CR="$(dpkg-query -W -f='${Version}' libze-intel-gpu1 2>/dev/null || echo '?')"
LZ="$(dpkg-query -W -f='${Version}' libze1 2>/dev/null || echo '?')"
echo "stack: llama.cpp=$PIN compute-runtime=$CR level-zero=$LZ kernel=$(uname -r) host=$(hostname) date=$(date -u +%FT%TZ)" \
  | tee "$OUT_DIR/${TAG}_stack.txt"

bench() { # <label> <extra llama-bench args...>
  local label="$1"; shift
  local log="$OUT_DIR/${TAG}_${label}.log"
  echo "== bench $label: $* ==" | tee "$log"
  "$BIN/llama-bench" -m "$MODEL" -r "$REPS" "$@" 2>&1 | tee -a "$log"
}

# Atlas-comparable core protocol (matches tokatlas/llama.cpp discussion rows):
bench sycl_fa_on  -ngl 99 -fa 1 -p 512 -n 128
bench sycl_fa_off -ngl 99 -fa 0 -p 512 -n 128
# Target-model protocol: realistic context + generation lengths
bench sycl_ctx2k  -ngl 99 -fa 1 -p 2048 -n 512
# NOTE: MTP/speculative-decode arms run through llama-server (not llama-bench):
# start server with --spec-type draft-mtp (flags per docs/HOST.md history line),
# then time streaming generation with scripts or an OpenAI-client harness —
# add once the exclusive-GPU window is agreed.

# Version-stamped index row (CSV columns finalized on first verified run)
echo "$(date -u +%FT%TZ),$TAG,$PIN,$CR,$LZ,$(uname -r),$(hostname),$OUT_DIR" >> "$OUT_DIR/baseline_index.csv"
echo "done — raw logs in $OUT_DIR"
