#!/usr/bin/env bash
# fusion_stage1_ab.sh — fusion stage 1 verdict A/B on UD-IQ2_XXS, SYCL tg128.
# Arms: A (GGML_SHEXP_FUSED=0 GGML_INDEXER_QK=0 = today's production) vs
#       B (1/1 = fusion stage 1), A-B-A, plus per-op arms (shexp-only 1/0,
#       idx-only 0/1). REPS=3 per arm, probe-gated + stamped (docs/HOST.md).
# Gates: fused ratio >= +3% tg128, controls >= 42 t/s, drift <= 10%.
# QUIET window = sha256-1GB probe <= 6.2s (all arm-boundary probes).
set -uo pipefail

TREE="${TREE:-$HOME/llama.cpp_mainline}"
BIN="${BIN:-$TREE/build-sycl/bin}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
OUT="${OUT:-$HOME/arc-infer-engine-slice/fusion_stage1}"
REPS="${REPS:-3}"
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

run_arm() { # <label> <shexp 0|1> <indexer 0|1> <logfile>
  local label="$1" shexp="$2" idx="$3" logf="$4"
  local pre post tg rc
  pre="$(probe)"
  echo "--- ARM $label (GGML_SHEXP_FUSED=$shexp GGML_INDEXER_QK=$idx) start $(date -u +%FT%TZ) probe-pre=${pre}s"
  GGML_SHEXP_FUSED="$shexp" GGML_INDEXER_QK="$idx" "$BIN/llama-bench" -m "$MODEL" -r "$REPS" -ngl 99 -fa 1 -p 0 -n 128 > "$logf" 2>&1
  rc=$?
  post="$(probe)"
  tg="$(grep -oE "tg128[^0-9]*[0-9.]*" "$logf" | head -1)"
  echo "    rc=$rc end=$(date -u +%FT%TZ) probe-post=${post}s  ${tg:-NO-TG-LINE}"
  return $rc
}

echo "=== fusion_stage1_ab: stamp host=$(hostname) date=$(date -u +%FT%TZ) pin=$pin compute-runtime=$cr model=$MODEL"
echo "=== window-probe-pre-campaign: $(probe) s"

rc1=0; run_arm base-1     0 0 "$OUT/base_1.log";     rc1=$?
rc2=0; run_arm stage1-1   1 1 "$OUT/stage1_1.log" || rc2=$?
rc3=0; run_arm base-2     0 0 "$OUT/base_2.log";     rc3=$?
rc4=0; run_arm stage1-2   1 1 "$OUT/stage1_2.log" || rc4=$?
rc5=0; run_arm shexp-only 1 0 "$OUT/shexp_only.log" || rc5=$?
rc6=0; run_arm idx-only   0 1 "$OUT/idx_only.log"  || rc6=$?

# parse tolerantly (llama-bench pipe format: "tg128 |   7.59 ± 0.00")
tg_of() { grep -oE "tg128[^0-9]*[0-9]+\.?[0-9]*" "$1" 2>/dev/null | head -1 | grep -oE "[0-9]+\.?[0-9]*$"; }
c1="$(tg_of "$OUT/base_1.log")"; f1="$(tg_of "$OUT/stage1_1.log")"
c2="$(tg_of "$OUT/base_2.log")"; f2="$(tg_of "$OUT/stage1_2.log")"
s1="$(tg_of "$OUT/shexp_only.log")"; i1="$(tg_of "$OUT/idx_only.log")"
echo "controls: ${c1:-MISSING}/${c2:-MISSING}  stage1: ${f1:-MISSING}/${f2:-MISSING}  shexp-only: ${s1:-MISSING}  idx-only: ${i1:-MISSING}"
if [ -n "$c1" ] && [ -n "$f1" ] && [ -n "$c2" ]; then
  python3 -c "
c1, f1, c2 = float('$c1'), float('$f1'), float('$c2')
mc = (c1 + c2) / 2
drift = abs(c1 - c2) / mc * 100
ratio = (f1 / mc - 1) * 100
ok = c1 >= 42 and c2 >= 42 and drift <= 10 and ratio >= 3
print(f'mean_control={mc:.2f} drift={drift:.1f}% fused_ratio={ratio:+.1f}% => ' + ('GATE-PASS' if ok else 'GATE-FAIL') + ' (gates: controls>=42 t/s, drift<=10%, ratio>=+3%)')"
else
  echo "MISSING arm data — gate cannot evaluate"
fi
if [ -n "$c1" ] && [ -n "$s1" ] && [ -n "$i1" ]; then
  python3 -c "
mc = (float('$c1') + float('$c2')) / 2
print(f'per-op vs mean control: shexp-only {((float('$s1')/mc)-1)*100:+.1f}%  idx-only {((float('$i1')/mc)-1)*100:+.1f}%')"
fi
if [ -n "$f2" ]; then
  python3 -c "
f1, f2 = float('$f1'), float('$f2')
print(f'stage1 arm repeat spread: {abs(f1-f2)/((f1+f2)/2)*100:.1f}%')"
fi

echo "=== window-probe-post-campaign: $(probe) s"
echo "=== raw logs: $OUT/*.log  (rc: $rc1/$rc2/$rc3/$rc4/$rc5/$rc6)"
echo "DONE"
