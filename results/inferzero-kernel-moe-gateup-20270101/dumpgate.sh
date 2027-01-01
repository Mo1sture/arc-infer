#!/bin/bash
# Gate 1 for the lane's bit-exact candidates: runz --dump-logits, sha256-compared.
#  base    = serving tree master build (2ea2962, unpatched)
#  br-off  = lane branch build, switch unset (default off)
#  br-on1  = lane branch build, ARC_MOE_ONE_PF=1
#  br-on2  = lane branch build, ARC_MOE_ONE_PF=2
# Same prompt/text/chunk/n everywhere. Divergence => not bit-exact => KL gate or drop.
set -u
L=~/kernel-moe-gateup-20270101
M=~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
T=$L/prof-text-4k.txt
O=$L/logs/dumpgate
mkdir -p "$O"
: > "$O/gate.status"
dump() { # dump LABEL DIR ENVS...
  local label=$1 dir=$2; shift 2
  local f="$O/$label.logits"
  local t0=$(date -u +%FT%TZ)
  if [ $# -gt 0 ]; then
    ( cd "$dir" && env "$@" timeout 500 ./bin/runz "$M" --text-file "$T" --chunk 4096 --n 8 --dump-logits "$f" > "$O/$label.run.log" 2>&1 )
  else
    ( cd "$dir" && timeout 500 ./bin/runz "$M" --text-file "$T" --chunk 4096 --n 8 --dump-logits "$f" > "$O/$label.run.log" 2>&1 )
  fi
  local rc=$?
  local h=$(sha256sum "$f" 2>/dev/null | cut -d" " -f1)
  echo "$label rc=$rc sha256=$h start=$t0 end=$(date -u +%FT%TZ)" >> "$O/gate.status"
}
dump base    ~/inferzero-master-ab-20270101/src
dump br-off  "$L/src"
dump br-on1  "$L/src" ARC_MOE_ONE_PF=1
dump br-on2  "$L/src" ARC_MOE_ONE_PF=2
echo "GATE-DUMP-DONE $(date -u +%FT%TZ)" >> "$O/gate.status"