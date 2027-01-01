#!/bin/bash
# Env sweep: prompt-side expert route sensitivity on B50 (contended with serving; RELATIVE comparisons only).
# Each config: runz --text-file <4K real text> --prof --chunk 4096 --n 1. Two interleaved passes;
# pass 1 = first-use JIT warm per config (labeled, never verdict-grade), pass 2 = warm.
set -u
L=~/kernel-moe-gateup-20270101
S=$L/src
M=~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
T=$L/prof-text-4k.txt
O=$L/logs/sweep
mkdir -p "$O"
: > "$O/sweep.status"
run() {  # run LABEL [ENV=***
  local label=$1; shift
  local f="$O/$label.log"
  local t0=$(date -u +%FT%TZ)
  if [ $# -gt 0 ]; then
    ( cd "$S" && env "$@" timeout 400 ./bin/runz "$M" --text-file "$T" --prof --chunk 4096 --n 1 > "$f" 2>&1 )
  else
    ( cd "$S" && timeout 400 ./bin/runz "$M" --text-file "$T" --prof --chunk 4096 --n 1 > "$f" 2>&1 )
  fi
  local rc=$?
  echo "$label rc=$rc start=$t0 end=$(date -u +%FT%TZ)" >> "$O/sweep.status"
}
CFGS="base: rg32:ARC_MOE_RG_TM=32 rg64:ARC_MOE_RG_TM=64 noxmx:ARC_MOE_RG_XMX=0 noone:ARC_MOE_ONE=0 lean1:ARC_MOE_LEAN=1 lean0:ARC_MOE_LEAN=0 grf128:ARC_MOE_GRF=128"
for pass in 1 2; do
  for cfg in $CFGS; do
    label=${cfg%%:*}; envs=${cfg#*:}
    if [ -z "$envs" ]; then run "${label}-p${pass}"; else run "${label}-p${pass}" "$envs"; fi
  done
done
echo "SWEEP-DONE $(date -u +%FT%TZ)" >> "$O/sweep.status"