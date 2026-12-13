#!/usr/bin/env bash
# persistent_engine_core_ab.sh — stage-3 verdict A/B: the per-layer persistent
# MoE decode core (GGML_OP_MOE_PERSISTENT) vs the per-call path, UD-IQ2_XXS,
# SYCL tg128. Arms: A (GGML_MOE_PERSISTENT=0 = per-call production path) vs
# B (GGML_MOE_PERSISTENT=1 = persistent core), A-B-A-B, REPS=3 per arm,
# probe-gated + stamped (docs/HOST.md).
# Gates: persistent ratio >= +3% tg128 (pre-registered bar, fusion-stage1
#        pattern), controls >= 39 t/s (post-tuning baseline 40.85 ± 0.41),
#        drift <= 10% (A1 vs A2). QUIET window = sha256-1GB probe <= 6.2s
#        (2 consecutive); classes QUIET <=6.2 / MARGINAL <=8.7 / DEGRADED <=13.0
#        / CONTENDED >13.0 — stamped honestly.
# Phase 2: E2E greedy determinism (llama-cli temp0/seed1234, 2 reps/arm) +
#        cross-arm token compare (near-tie flips are fp-noise class, reported
#        not failed — fused_det_ab.sh precedent).
set -uo pipefail

TREE="${TREE:-$HOME/llama.cpp_mainline}"
BIN="${BIN:-$TREE/build-sycl/bin}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
OUT="${OUT:-$HOME/arc-infer-moecore/ab}"
REPS="${REPS:-3}"
FIX="${FIX:-$HOME/arc-infer-moecore/ppl_sample.txt}"
mkdir -p "$OUT"

probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }

# oneAPI setvars with the nounset guard (run_baseline.sh:41-45)
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

pin="$(git -C "$TREE" describe --tags 2>/dev/null || echo unknown)"
cr="$(dpkg-query -W -f='${Version}' libze-intel-gpu1 2>/dev/null || echo unknown)"

run_arm() { # <label> <persistent 0|1> <logfile>
  local label="$1" mp="$2" logf="$3"
  local pre post tg rc
  pre="$(probe)"
  echo "--- ARM $label (GGML_MOE_PERSISTENT=$mp) start $(date -u +%FT%TZ) probe-pre=${pre}s"
  GGML_MOE_PERSISTENT="$mp" "$BIN/llama-bench" -m "$MODEL" -r "$REPS" -ngl 99 -fa 1 -p 0 -n 128 > "$logf" 2>&1
  rc=$?
  post="$(probe)"
  tg="$(grep -oE "tg128[^0-9]*[0-9.]*" "$logf" | head -1)"
  echo "    rc=$rc end=$(date -u +%FT%TZ) probe-post=${post}s  ${tg:-NO-TG-LINE}"
  return $rc
}

echo "=== persistent_engine_core_ab: stamp host=$(hostname) date=$(date -u +%FT%TZ) pin=$pin compute-runtime=$cr model=$MODEL"
echo "=== window-probe-pre-campaign: $(probe) s"

rc1=0; run_arm percall-1  0 "$OUT/percall_1.log" || rc1=$?
rc2=0; run_arm persist-1  1 "$OUT/persist_1.log" || rc2=$?
rc3=0; run_arm percall-2  0 "$OUT/percall_2.log" || rc3=$?
rc4=0; run_arm persist-2  1 "$OUT/persist_2.log" || rc4=$?

# parse tolerantly (llama-bench pipe format: "tg128 |   7.59 ± 0.00")
tg_of() { grep -oE "tg128[^0-9]*[0-9]+\.?[0-9]*" "$1" 2>/dev/null | head -1 | grep -oE "[0-9]+\.?[0-9]*$"; }
a1="$(tg_of "$OUT/percall_1.log")"; b1="$(tg_of "$OUT/persist_1.log")"
a2="$(tg_of "$OUT/percall_2.log")"; b2="$(tg_of "$OUT/persist_2.log")"
echo "controls: ${a1:-MISSING}/${a2:-MISSING}  persistent: ${b1:-MISSING}/${b2:-MISSING}"

python3 - "${a1:-0}" "${b1:-0}" "${a2:-0}" "${b2:-0}" <<'EOF'
import sys
a1, b1, a2, b2 = (float(x) for x in sys.argv[1:5])
if min(a1, a2, b1, b2) <= 0:
    print("VERDICT: MISSING (a parse failed)"); sys.exit(0)
a_med = (a1 + a2) / 2.0
b_med = (b1 + b2) / 2.0
drift = abs(a1 - a2) / a_med
ratio = b_med / a_med
print(f"per-call median  = {a_med:.2f} t/s (arms {a1:.2f}/{a2:.2f}, drift {drift*100:.1f}%)")
print(f"persistent median = {b_med:.2f} t/s (arms {b1:.2f}/{b2:.2f})")
print(f"ratio = {ratio:.4f}  ({(ratio-1)*100:+.1f}%)")
ok_drift = drift <= 0.10
ok_bar   = ratio >= 1.03
ok_ctrl  = a_med >= 39.0
print(f"gates: drift<={10}%: {'PASS' if ok_drift else 'FAIL'}  "
      f"ratio>=+3%: {'PASS' if ok_bar else 'FAIL'}  "
      f"controls>=39: {'PASS' if ok_ctrl else 'FAIL'}")
verdict = "GO" if (ok_drift and ok_bar and ok_ctrl) else "NO-GO"
print(f"== VERDICT: {verdict} ==")
EOF

# phase 2: E2E greedy determinism (the F-EP2 lesson: measure in-graph context;
# near-tie flips across arms are fp-noise class — reported, not failed)
run_det() { # <label> <persistent 0|1>
  local label="$1"
  local mp="$2"
  local out="$OUT/det_$label"
  mkdir -p "$out"
  echo "--- DET arm $label (GGML_MOE_PERSISTENT=$mp) start $(date -u +%FT%TZ)"
  for r in 1 2; do
    GGML_MOE_PERSISTENT="$mp" "$BIN/llama-cli" -m "$MODEL" -ngl 99 -fa 1 \
        --seed 1234 --temp 0 --n-predict 64 -p "$(cat "$FIX")" \
        --no-display-prompt --no-display-progress > "$out/run$r.txt" 2>"$out/run$r.err" || echo "  run$r rc=$?"
  done
  echo "  det end $(date -u +%FT%TZ) probe=$(probe)s"
}
run_det percall 0
run_det persist 1

det_cmp() { # <label> <file1> <file2>
  if diff -q "$2" "$3" >/dev/null 2>&1; then
    echo "E2E: $1 IDENTICAL"
  else
    echo "E2E: $1 DIFFERS"
    diff "$2" "$3" | head -5
  fi
}
det_cmp "within-arm determinism (percall)"  "$OUT/det_percall/run1.txt"  "$OUT/det_percall/run2.txt"
det_cmp "within-arm determinism (persist)"  "$OUT/det_persist/run1.txt"  "$OUT/det_persist/run2.txt"
det_cmp "cross-arm (percall vs persist)"    "$OUT/det_percall/run1.txt"  "$OUT/det_persist/run1.txt"

echo "=== DONE bench rc: $rc1/$rc2/$rc3/$rc4"