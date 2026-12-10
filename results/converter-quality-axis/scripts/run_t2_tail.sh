#!/bin/bash
# run_t2_tail.sh — marker-aware chain tail: [wait probe] -> FULL imatrix -> quantize -> S5.
# Idempotent: skips stages whose .done marker exists; clears .fail on relaunch (retry).
# FULL_CHUNKS env overrides the full-run chunk count (default -1 = all ~57 windows,
# D6-faithful); set it for a measured-then-commit reduced re-run (deviation recorded).
# Launch discipline: detached (setsid nohup); progress = markers + pipeline_tail.log.
set -uo pipefail
OUT=$HOME/models/converter/t2
cd "$OUT" || exit 2
LOG=$OUT/pipeline_tail.log
stamp() { date -u +%FT%TZ; }
echo "[$(stamp)] tail start (FULL_CHUNKS=${FULL_CHUNKS:--1})" > "$LOG"

# ---- wait for the probe stage (tail may be launched while the probe still runs) ----
W=0
while [ ! -f imatrix_probe.done ] && [ ! -f imatrix_probe.fail ]; do
    sleep 60; W=$((W + 60))
    if [ $W -gt 10800 ]; then
        echo "[$(stamp)] tail ABORT: probe wait timeout 3h" >> "$LOG"; exit 1
    fi
done
if [ -f imatrix_probe.fail ]; then
    if [ -z "${PROBE_FAIL_OK:-}" ]; then
        echo "[$(stamp)] tail stop: imatrix_probe.fail present (manual review required)" >> "$LOG"; exit 1
    fi
    echo "[$(stamp)] PROBE_FAIL_OK=1 — proceeding past probe fail marker (probe hard-stopped 2026-12-10T10:25:04Z at pass-1 77min; recorded in README)" >> "$LOG"
fi
echo "[$(stamp)] probe done; rate line: $(grep -E 'PROBE rate' imatrix_probe.log | tail -1)" >> "$LOG"

# ---- stage I-full --------------------------------------------------------------------
if [ -f imatrix_full.done ]; then
    echo "[$(stamp)] imatrix full: already done — skip" >> "$LOG"
else
    rm -f imatrix_full.fail
    MODE=full FULL_CHUNKS="${FULL_CHUNKS:--1}" ./run_imatrix_t2.sh >> "$LOG" 2>&1
    if [ ! -f imatrix_full.done ]; then
        echo "[$(stamp)] tail stop: imatrix full failed (imatrix_full.log)" >> "$LOG"; exit 1
    fi
fi
echo "[$(stamp)] imatrix full done: $(stat -c %s imatrix_t2.gguf 2>/dev/null || echo 0) B df=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')G" >> "$LOG"

# ---- stage Q (quantize chain Q0..Q4) ---------------------------------------------------
if [ -f quant/q4.done ]; then
    echo "[$(stamp)] quantize chain: already done — skip" >> "$LOG"
else
    ./run_quantize_t2.sh >> "$LOG" 2>&1
    if [ ! -f quant/q4.done ]; then
        echo "[$(stamp)] tail stop: quantize chain failed (quant/q*.log; last fail: $(ls quant/*.fail 2>/dev/null | tail -1))" >> "$LOG"; exit 1
    fi
fi

# ---- stage S5 -------------------------------------------------------------------------
if [ -f s5/s5.done ]; then
    echo "[$(stamp)] s5: already done — skip" >> "$LOG"
else
    ./run_s5_t2.sh >> "$LOG" 2>&1
    if [ ! -f s5/s5.done ]; then
        echo "[$(stamp)] tail stop: s5 failed (s5/s5.log)" >> "$LOG"; exit 1
    fi
fi
echo "[$(stamp)] TAIL COMPLETE df=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')G" >> "$LOG"
echo done > "$OUT/tail.done"
