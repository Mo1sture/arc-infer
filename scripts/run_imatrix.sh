#!/bin/bash
# run_imatrix.sh — imatrix feasibility probe + (optionally) full generation
# MODE=probe:  --chunks ${PROBE_CHUNKS:-2}, measures rate, writes rate estimate
# MODE=full:   --chunks ${FULL_CHUNKS:-0} (0=all), --output-frequency 5
# Markers: imatrix_<mode>.done / .fail ; logs imatrix_<mode>.log
set -uo pipefail
OUT=$HOME/models/converter
BIN=$HOME/llama.cpp_stockpin/build-sycl/bin
CORPUS=$OUT/imatrix_corpus.txt
MODE=${MODE:-probe}
set +u; source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; set -u
LOG=$OUT/imatrix_$MODE.log
CHUNKS=$([ "$MODE" = probe ] && echo "${PROBE_CHUNKS:-2}" || echo "${FULL_CHUNKS:-0}")
EXTRA=$([ "$MODE" = probe ] && echo "" || echo "--output-frequency 5")
echo "[$(date -u +%FT%TZ)] imatrix $MODE start chunks=$CHUNKS model=body-q8.gguf" > "$LOG"
T0=$(date +%s)
"$BIN/llama-imatrix" -m "$OUT/body-q8.gguf" -f "$CORPUS" \
    -o "$OUT/imatrix_t1.gguf" --chunks "$CHUNKS" -b 512 -ub 256 -t 3 \
    --no-ppl $EXTRA >> "$LOG" 2>&1
RC=$?
T1=$(date +%s)
WALL=$((T1-T0))
echo "[$(date -u +%FT%TZ)] rc=$RC wall_s=$WALL" >> "$LOG"
if [ $RC -ne 0 ]; then echo fail > "$OUT/imatrix_$MODE.fail"; exit 1; fi
# rate extrapolation (chunks actually processed parsed from log if present)
PROC=$(grep -oE "chunk [0-9]+/[0-9]+" "$LOG" | tail -1 | grep -oE "[0-9]+" | head -1 || echo 0)
echo "[$(date -u +%FT%TZ)] chunks_processed=$PROC wall_s=$WALL" >> "$LOG"
if [ "$MODE" = probe ] && [ "$PROC" -gt 0 ] 2>/dev/null; then
    RATE=$(python3 -c "print(round($WALL/$PROC,1))")
    echo "[$(date -u +%FT%TZ)] RATE seconds_per_chunk=$RATE  est_full_57chunks_s=$(python3 -c "print(round($RATE*57))")" >> "$LOG"
fi
echo done > "$OUT/imatrix_$MODE.done"
