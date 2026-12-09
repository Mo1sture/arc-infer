#!/usr/bin/env bash
# graph_perf_ab.sh — tg128 A-B-A of the graph-capture env knob
# (GGML_SYCL_ENABLE_GRAPH 0/1) on UD-IQ2_XXS, probe-gated + stamped
# (docs/HOST.md discipline). Structure + gates cloned from fused_perf_ab.sh
# (incl. the 2026-12-09 tolerant tg-regex fix); knob + labels swapped.
#
# Purpose: re-measure the 12-08 kernel-fusion claim "graphs-on = tg128
# +10.2-15.5% bench-path (quiet A-B-A)" on the RECOVERED host (post 12-09
# reboot, kernel 7.0.0-48) — results/2026-12-09-quiet-campaign/ §6.4 flagged
# that claim window-inflation suspect (tonight's serving-side +1.29% and
# VAL-bench -0.3% were both neutral). Same-window A-B-A ratios are the
# evidence; absolutes carry the window stamp.
#
# Gates (identical to fused_perf_ab): controls < 15 t/s OR drift > 10% =>
# NOT verdict-grade. REPS default 3.
set -uo pipefail

TREE="${TREE:-$HOME/llama.cpp_mainline}"
BIN="${BIN:-$TREE/build-sycl/bin}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
OUT="${OUT:-$HOME/arc-infer-campaign/graph_ab_20261209}"
REPS="${REPS:-3}"
mkdir -p "$OUT"

probe() {
  /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1
}

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

pin="$(git -C "$TREE" describe --tags 2>/dev/null || echo unknown)"
cr="$(dpkg-query -W -f='${Version}' libze-intel-gpu1 2>/dev/null || echo unknown)"

run_arm() { # <label> <graph 0|1> <logfile>
  local label="$1" g="$2" logf="$3"
  local pre post tg rc
  pre="$(probe)"
  echo "--- ARM $label (GGML_SYCL_ENABLE_GRAPH=$g) start $(date -u +%FT%TZ) probe-pre=${pre}s"
  GGML_SYCL_ENABLE_GRAPH="$g" "$BIN/llama-bench" -m "$MODEL" -r "$REPS" -ngl 99 -fa 1 -p 0 -n 128 > "$logf" 2>&1
  rc=$?
  post="$(probe)"
  tg="$(grep -oE "tg128[ ]+.*" "$logf" | head -1)"
  echo "    rc=$rc end=$(date -u +%FT%TZ) probe-post=${post}s  ${tg:-NO-TG-LINE}"
  return $rc
}

echo "=== graph_perf_ab: stamp host=$(hostname) date=$(date -u +%FT%TZ) pin=$pin compute-runtime=$cr model=$MODEL kernel=$(uname -r)"
echo "=== window-probe-pre-campaign: $(probe) s"

rc1=0; run_arm graph0-1 0 "$OUT/graph0_1.log"; rc1=$?
rc2=0; run_arm graph1-1 1 "$OUT/graph1_1.log" || rc2=$?
rc3=0; run_arm graph0-2 0 "$OUT/graph0_2.log"; rc3=$?

echo "=== abort-gate check (controls < 15 t/s or drift > 10% => not verdict-grade)"
tg_of() { grep -oE "tg128[^0-9]*[0-9]+\.?[0-9]*" "$1" 2>/dev/null | head -1 | grep -oE "[0-9]+\.?[0-9]*$"; }
c1="$(tg_of "$OUT/graph0_1.log")"; g1="$(tg_of "$OUT/graph1_1.log")"; c2="$(tg_of "$OUT/graph0_2.log")"
echo "controls: ${c1:-MISSING}/${c2:-MISSING}  graphs-on: ${g1:-MISSING}"
if [ -n "$c1" ] && [ -n "$g1" ] && [ -n "$c2" ]; then
  python3 -c "
c1, g1, c2 = float('$c1'), float('$g1'), float('$c2')
mc = (c1 + c2) / 2
drift = abs(c1 - c2) / mc * 100
ratio = (g1 / mc - 1) * 100
ok = min(c1, c2) >= 15 and drift <= 10
print(f'graph A-B-A verdict: on={g1} off(ctrl)={c1}/{c2} mean_ctrl={mc:.2f} drift={drift:.1f}% graph_ratio={ratio:+.1f}% => ' + ('VERDICT-GRADE' if ok else 'NOT-VERDICT-GRADE'))"
else
  echo "MISSING arm data => NOT-VERDICT-GRADE"
fi
echo "=== window-probe-post-campaign: $(probe) s"
echo "=== raw logs: $OUT/{graph0_1,graph1_1,graph0_2}.log (rc: $rc1/$rc2/$rc3)"
[ "$rc1" -eq 0 ] && [ "$rc2" -eq 0 ] && [ "$rc3" -eq 0 ]