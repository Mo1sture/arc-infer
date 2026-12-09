#!/usr/bin/env bash
# val_ab_graph.sh — engine-op STEP A(ii): bounded tg128 A/B of
# GGML_SYCL_ENABLE_GRAPH on the VAL-APEX single file (IQ3_S expert tier) —
# does the UD +10.2-15.5% graph-capture evidence generalize to another
# quant tier? Same-window, back-to-back, A-B-A, REPS=1 per arm (bounded).
#
# Gate (run_baseline.sh / docs/HOST.md discipline):
#   - sha256-1GB probe stamped before/after; >8 s => CONTENDED warning
#     (arms still run back-to-back; window class is stamped on the record)
#   - abort gate: control arm tg128 < 15 t/s => numbers not comparable,
#     campaign marked ABORTED (partial data still recorded)
#
# Bench invocation copied verbatim from the pathology-investigation VAL arm
# (results/2026-12-08-tier-envelope/pathology-investigation/optime/prod_runs.sh:7):
#   llama-bench -m VAL.gguf -r 1 -ngl 99 -fa 1 -p 0 -n 128
#
# Runs ON the B50 host. Launch detached:
#   setsid nohup bash val_ab_graph.sh > val_ab_graph.log 2>&1 </dev/null &
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TREE="${TREE:-$HOME/llama.cpp_mainline}"
BIN="${BIN:-$TREE/build-sycl/bin}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3.gguf}"
OUT="${OUT:-$HOME/arc-infer-engine-slice/val_ab_graph}"
mkdir -p "$OUT"

probe() {
  /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1
}

# oneAPI setvars with the nounset guard (run_baseline.sh:41-45)
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

pin="$(git -C "$TREE" describe --tags 2>/dev/null || echo unknown)"
cr="$(dpkg-query -W -f='${Version}' libze-intel-gpu1 2>/dev/null || echo unknown)"

run_arm() { # <label> <graph 0|1> <logfile>
  local label="$1" graph="$2" logf="$3"
  local pre
  pre="$(probe)"
  echo "--- ARM $label (GGML_SYCL_ENABLE_GRAPH=$graph) start $(date -u +%FT%TZ) probe-pre=${pre}s"
  if [ "$graph" = 1 ]; then
    GGML_SYCL_ENABLE_GRAPH=1 "$BIN/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 -p 0 -n 128 > "$logf" 2>&1
  else
    "$BIN/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 -p 0 -n 128 > "$logf" 2>&1
  fi
  local rc=$?
  local post tg
  post="$(probe)"
  tg="$(grep -oE "tg128[ ]+.*" "$logf" | head -1)"
  echo "    rc=$rc end=$(date -u +%FT%TZ) probe-post=${post}s  ${tg:-NO-TG-LINE}"
  return $rc
}

echo "=== val_ab_graph: stamp host=$(hostname) date=$(date -u +%FT%TZ) pin=$pin compute-runtime=$cr model=$MODEL"
echo "=== window-probe-pre-campaign: $(probe) s"

rc1=0; run_arm ctrl-1 0 "$OUT/ctrl1.log";  rc1=$?
rc2=0; run_arm graph-1 1 "$OUT/graph1.log" || rc2=$?
rc3=0; run_arm ctrl-2 0 "$OUT/ctrl2.log";  rc3=$?

echo "=== abort-gate check (control tg128 < 15 t/s => not comparable)"
for f in "$OUT/ctrl1.log" "$OUT/ctrl2.log"; do
  grep -oE "tg128[ ]+[0-9.]+" "$f" 2>/dev/null | head -1 || echo "MISSING $f"
done

echo "=== window-probe-post-campaign: $(probe) s"
echo "=== raw logs: $OUT/{ctrl1,graph1,ctrl2}.log  (rc: $rc1/$rc2/$rc3)"
echo "DONE"