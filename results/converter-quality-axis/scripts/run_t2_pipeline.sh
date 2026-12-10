#!/bin/bash
# run_t2_pipeline.sh — host-side orchestrator for the quality-axis T2 chain.
# Waits for conv_full.done (conversion launched separately), then runs in order:
#   imatrix probe (2 chunks, rate+RAM observation) -> imatrix FULL (all ~57 windows)
#   -> quantize chain (Q0..Q4: parity+imatrix requant, delete intermediate, split, gates)
#   -> S5 (CPU-only: load test + PPL t2/ud + compare).
# Any stage failure stops the chain with a marker (explicit-PID recovery from there).
# Detached launch discipline: setsid nohup; progress = marker files + pipeline.log.
set -uo pipefail
OUT=$HOME/models/converter/t2
cd "$OUT" || exit 2
LOG=$OUT/pipeline.log
stamp() { date -u +%FT%TZ; }
echo "[$(stamp)] pipeline start: waiting for conv_full.done/.fail" > "$LOG"
WAITED=0
while [ ! -f conv_full.done ] && [ ! -f conv_full.fail ]; do
    sleep 60; WAITED=$((WAITED + 60))
    if [ $WAITED -gt 14400 ]; then
        echo "[$(stamp)] pipeline ABORT: conv wait timeout 4h" >> "$LOG"; exit 1
    fi
done
if [ -f conv_full.fail ]; then
    echo "[$(stamp)] pipeline stop: conv_full.fail present" >> "$LOG"; exit 1
fi
echo "[$(stamp)] conversion done ($(stat -c %s full-q8.gguf) B) — starting imatrix PROBE" >> "$LOG"

MODE=probe ./run_imatrix_t2.sh >> "$LOG" 2>&1
if [ ! -f imatrix_probe.done ]; then
    echo "[$(stamp)] pipeline stop: imatrix probe failed (imatrix_probe.log)" >> "$LOG"; exit 1
fi
echo "[$(stamp)] probe done:" >> "$LOG"
grep -E "PROBE rate|geometry" "$OUT/imatrix_probe.log" >> "$LOG" 2>&1

MODE=full ./run_imatrix_t2.sh >> "$LOG" 2>&1
if [ ! -f imatrix_full.done ]; then
    echo "[$(stamp)] pipeline stop: imatrix full failed (imatrix_full.log)" >> "$LOG"; exit 1
fi
echo "[$(stamp)] imatrix FULL done: $(stat -c %s imatrix_t2.gguf 2>/dev/null || echo 0) B df=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')G" >> "$LOG"

./run_quantize_t2.sh >> "$LOG" 2>&1
if [ ! -f quant/q4.done ]; then
    echo "[$(stamp)] pipeline stop: quantize chain failed (quant/q*.log, last: $(ls quant/*.fail 2>/dev/null | tail -1))" >> "$LOG"; exit 1
fi
echo "[$(stamp)] quantize chain done: gates in gates/ df=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')G" >> "$LOG"

./run_s5_t2.sh >> "$LOG" 2>&1
if [ ! -f s5/s5.done ]; then
    echo "[$(stamp)] pipeline stop: s5 failed (s5/s5.log)" >> "$LOG"; exit 1
fi
echo "[$(stamp)] PIPELINE COMPLETE df=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')G" >> "$LOG"
echo done > "$OUT/pipeline.done"
