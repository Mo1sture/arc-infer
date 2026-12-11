#!/usr/bin/env bash
# knob_ab.sh — same-binary knob A/B (the knob's designed purpose: isolate the
# dot's E2E effect from binary-rebuild noise). Interleaved 1/0/1/0, r=3,
# probe-stamped, class honest (lands in a contended window — DIRECTIONAL
# evidence only, never verdict-grade; IMPL-LOG D11).
set -uo pipefail
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
T="$HOME/llama.cpp_mainline/build-sycl/bin"
M="$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
O="$HOME/arc-infer-fep2/logs/knob-ab.log"
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
{
  echo "knob-ab start $(date -u +%FT%TZ) binary=$T/llama-bench (post-patch 5b2666507)"
  echo "probe-pre: $(probe)s"
  for knob in 1 0 1 0; do
    GGML_SYCL_FEP2=$knob timeout 300 "$T/llama-bench" -m "$M" -r 3 -ngl 99 -fa 1 -p 0 -n 128 2>&1 | grep -a "tg128" | head -1 | sed "s/^/knob=$knob: /"
  done
  echo "probe-post: $(probe)s"
  echo "knob-ab done $(date -u +%FT%TZ)"
} > "$O" 2>&1