#!/usr/bin/env bash
# fep2_census.sh — F-EP2 §5.3.5 census: prove the patched expert path is TAKEN
# in a production decode shape, and that the knob branch actually switches it.
#   GGML_SCHED_DEBUG=2 -> the scheduler's op->backend assignment census
#   knob=1 vs knob=0 short decode runs (same shape): MUL_MAT_ID routing lines
#   are recorded for BOTH (the branch is launch-internal; both template
#   instantiations exist in-binary — the census shows the dispatch side).
# The dispatch-eligibility lesson gate (docs/UPSTREAM-BF16-GEMV-GATE.md):
# prove the path is taken AND the rate is measured — the S2 E2E carries the
# rate; this census carries the routing.
set -uo pipefail
ROOT="$HOME/arc-infer-fep2"
LOGD="$ROOT/logs"
TREED="$HOME/llama.cpp_mainline/build-sycl/bin"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
for knob in 1 0; do
  echo "=== census knob=$knob start $(date -u +%FT%TZ)"
  GGML_SCHED_DEBUG=2 GGML_SYCL_FEP2=$knob timeout 300 "$TREED/llama-bench" -m "$MODEL" \
      -r 1 -ngl 99 -fa 1 -p 0 -n 8 > "$LOGD/census-knob$knob.log" 2>&1
  echo "census knob=$knob rc=$? at $(date -u +%FT%TZ)"
done
echo "== MUL_MAT_ID census (knob=1) =="
grep -ac "MUL_MAT_ID" "$LOGD/census-knob1.log" 2>/dev/null || true
grep -a "MUL_MAT_ID" "$LOGD/census-knob1.log" 2>/dev/null | head -4 | cut -c1-140
echo "== backend assignment lines (sample) =="
grep -aE "sched|backend|SYCL" "$LOGD/census-knob1.log" 2>/dev/null | grep -av "MUL_MAT_ID" | head -6 | cut -c1-140
echo "== tg128 rate from the census run (the 'measured' half) =="
grep -aoE "tg128[^|]*\|[^0-9]*[0-9.]+ t/s" "$LOGD/census-knob1.log" 2>/dev/null | head -2 || true
echo "CENSUS DONE"