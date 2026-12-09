#!/usr/bin/env bash
# fused_perf_ab.sh — engine-op STEP B perf: tg128 A-B-A of the fused router
# op (GGML_ROUTER_FUSED 0/1) on UD-IQ2_XXS, same window, REPS=1 per arm,
# probe-gated + stamped (docs/HOST.md discipline). Arm-1 control < 15 t/s =>
# numbers not comparable, campaign marked ABORTED (partial data still kept).
# Bench invocation matches the step-A arms (val_ab_graph.sh / prod_runs.sh:7).
set -uo pipefail

TREE="${TREE:-$HOME/llama.cpp_mainline}"
BIN="${BIN:-$TREE/build-sycl/bin}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
OUT="${OUT:-$HOME/arc-infer-engine-slice/fused_perf}"
REPS="${REPS:-3}"   # 2026-12-09: was hardcoded -r 1; verdict-grade runs want 3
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

run_arm() { # <label> <fused 0|1> <logfile>
  local label="$1" fused="$2" logf="$3"
  local pre post tg rc
  pre="$(probe)"
  echo "--- ARM $label (GGML_ROUTER_FUSED=$fused) start $(date -u +%FT%TZ) probe-pre=${pre}s"
  GGML_ROUTER_FUSED="$fused" "$BIN/llama-bench" -m "$MODEL" -r "$REPS" -ngl 99 -fa 1 -p 0 -n 128 > "$logf" 2>&1
  rc=$?
  post="$(probe)"
  tg="$(grep -oE "tg128[ ]+.*" "$logf" | head -1)"
  echo "    rc=$rc end=$(date -u +%FT%TZ) probe-post=${post}s  ${tg:-NO-TG-LINE}"
  return $rc
}

echo "=== fused_perf_ab: stamp host=$(hostname) date=$(date -u +%FT%TZ) pin=$pin compute-runtime=$cr model=$MODEL"
echo "=== window-probe-pre-campaign: $(probe) s"

rc1=0; run_arm fused0-1 0 "$OUT/fused0_1.log"; rc1=$?
rc2=0; run_arm fused1-1 1 "$OUT/fused1_1.log" || rc2=$?
rc3=0; run_arm fused0-2 0 "$OUT/fused0_2.log"; rc3=$?

# 2026-12-09 fix: old regex "tg128[ ]+[0-9.]+" never matched llama-bench's pipe
# format ("tg128 |          7.59 ± 0.00") -> false MISSING lines. Parse tolerantly.
echo "=== abort-gate check (controls < 15 t/s or drift > 10% => not verdict-grade)"
tg_of() { grep -oE "tg128[^0-9]*[0-9]+\.?[0-9]*" "$1" 2>/dev/null | head -1 | grep -oE "[0-9]+\.?[0-9]*$"; }
c1="$(tg_of "$OUT/fused0_1.log")"; f1="$(tg_of "$OUT/fused1_1.log")"; c2="$(tg_of "$OUT/fused0_2.log")"
echo "controls: ${c1:-MISSING}/${c2:-MISSING}  fused: ${f1:-MISSING}"
if [ -n "$c1" ] && [ -n "$f1" ] && [ -n "$c2" ]; then
  python3 -c "
c1, f1, c2 = float('$c1'), float('$f1'), float('$c2')
mc = (c1 + c2) / 2
drift = abs(c1 - c2) / mc * 100
ratio = (f1 / mc - 1) * 100
ok = c1 >= 15 and c2 >= 15 and drift <= 10
print(f'mean_control={mc:.2f} drift={drift:.1f}% fused_ratio={ratio:+.1f}% => ' + ('VERDICT-GRADE' if ok else 'NOT-VERDICT-GRADE') + ' (gates: controls>=15 t/s, drift<=10%)')"
else
  echo "MISSING arm data — gate cannot evaluate"
fi

echo "=== window-probe-post-campaign: $(probe) s"
echo "=== raw logs: $OUT/{fused0_1,fused1_1,fused0_2}.log  (rc: $rc1/$rc2/$rc3)"
echo "DONE"