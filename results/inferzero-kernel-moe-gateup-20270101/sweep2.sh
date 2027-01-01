#!/bin/bash
# Sweep 2: moe_one column width (ARC_MOE_ONE = NC columns a sub-group takes) + T8, on B50.
# RELATIVE only (contended). Two passes; pass 1 JIT-warm labeled.
set -u
L=~/kernel-moe-gateup-20270101
S=$L/src
M=~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
T=$L/prof-text-4k.txt
O=$L/logs/sweep2
mkdir -p "$O"
: > "$O/sweep.status"
run() {
  local label=$1; shift
  local f="$O/$label.log"
  local t0=$(date -u +%FT%TZ)
  if [ $# -gt 0 ]; then
    ( cd "$S" && env "$@" timeout 400 ./bin/runz "$M" --text-file "$T" --prof --chunk 4096 --n 1 > "$f" 2>&1 )
  else
    ( cd "$S" && timeout 400 ./bin/runz "$M" --text-file "$T" --prof --chunk 4096 --n 1 > "$f" 2>&1 )
  fi
  echo "$label rc=$? start=$t0 end=$(date -u +%FT%TZ)" >> "$O/sweep.status"
}
CFGS="base: one16:ARC_MOE_ONE=16 one32:ARC_MOE_ONE=32 one64:ARC_MOE_ONE=64 t8on:ARC_MOE_ONE_T8=1"
for pass in 1 2; do
  for cfg in $CFGS; do
    label=${cfg%%:*}; envs=${cfg#*:}
    if [ -z "$envs" ]; then run "${label}-p${pass}"; else run "${label}-p${pass}" "$envs"; fi
  done
done
echo "SWEEP-DONE $(date -u +%FT%TZ)" >> "$O/sweep.status"