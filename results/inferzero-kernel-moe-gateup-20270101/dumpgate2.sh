#!/bin/bash
# Gate 1 (round 2, tree now carries M1+M4a): dump-logits sha256-compared.
#  base     = serving tree master build (2ea2962, unpatched) - rerun for same-session comparison
#  br2-off  = lane branch build (M1+M4a), both switches unset
#  br2-asct = lane branch build, ARC_MOE_ASCT_X=1
# Expected: all three sha256 equal (and equal to the round-1 hash 8607ea88...76aa2 if deterministic).
set -u
L=~/kernel-moe-gateup-20270101
M=~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
T=$L/prof-text-4k.txt
O=$L/logs/dumpgate2
mkdir -p "$O"
: > "$O/gate.status"
dump() {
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
dump br2-off "$L/src"
dump br2-asct "$L/src" ARC_MOE_ASCT_X=1
echo "GATE-DUMP-DONE $(date -u +%FT%TZ)" >> "$O/gate.status"