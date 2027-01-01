#!/bin/bash
# M1 lab A/B: moe_one weight prefetch (-DONE_PF). base vs PF=1 vs PF=2, interleaved, drift-alternating.
# R1 = JIT-warm (labeled, excluded); R2-R4 = warm verdict rounds. RELATIVE (contended with serving).
set -u
L=~/kernel-moe-gateup-20270101
S=$L/src
M=~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
T=$L/prof-text-4k.txt
O=$L/logs/ab-onepf
mkdir -p "$O"
: > "$O/ab.status"
run() {
  local label=$1; shift
  local f="$O/$label.log"
  local t0=$(date -u +%FT%TZ)
  if [ $# -gt 0 ]; then
    ( cd "$S" && env "$@" timeout 400 ./bin/runz "$M" --text-file "$T" --prof --chunk 4096 --n 1 > "$f" 2>&1 )
  else
    ( cd "$S" && timeout 400 ./bin/runz "$M" --text-file "$T" --prof --chunk 4096 --n 1 > "$f" 2>&1 )
  fi
  echo "$label rc=$? start=$t0 end=$(date -u +%FT%TZ)" >> "$O/ab.status"
}
# R1: JIT-warm each variant once
for c in base pf1 pf2; do
  case $c in
    base) run "r1-$c" ;;
    pf1)  run "r1-$c" ARC_MOE_ONE_PF=1 ;;
    pf2)  run "r1-$c" ARC_MOE_ONE_PF=2 ;;
  esac
done
# R2-R4: warm, alternating order
for r in 2 3 4; do
  if [ $((r % 2)) -eq 0 ]; then ORDER="base pf1 pf2"; else ORDER="pf2 pf1 base"; fi
  for c in $ORDER; do
    case $c in
      base) run "r$r-$c" ;;
      pf1)  run "r$r-$c" ARC_MOE_ONE_PF=1 ;;
      pf2)  run "r$r-$c" ARC_MOE_ONE_PF=2 ;;
    esac
  done
done
echo "AB-DONE $(date -u +%FT%TZ)" >> "$O/ab.status"