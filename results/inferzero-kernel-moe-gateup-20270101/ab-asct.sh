#!/bin/bash
# M4a lab A/B: moe_rg XMX transposed activation scales (-DASCT / ARC_MOE_ASCT_X=1). base vs asct,
# interleaved drift-alternating. r1 = JIT-warm labeled/excluded; r2-r7 = warm verdict rounds.
set -u
L=~/kernel-moe-gateup-20270101
S=$L/src
M=~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
T=$L/prof-text-4k.txt
O=$L/logs/ab-asct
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
run "r1-base"
run "r1-asct" ARC_MOE_ASCT_X=1
for r in 2 3 4 5 6 7; do
  if [ $((r % 2)) -eq 0 ]; then ORDER="base asct"; else ORDER="asct base"; fi
  for c in $ORDER; do
    if [ "$c" = "base" ]; then run "r$r-$c"; else run "r$r-$c" ARC_MOE_ASCT_X=1; fi
  done
done
echo "AB-DONE $(date -u +%FT%TZ)" >> "$O/ab.status"