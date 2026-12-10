#!/bin/bash
# run_imatrix_skip.sh — quality-axis T2 contingency driver (PRE-WRITTEN 12:45Z, launched
# only if the 13:30Z window-1 pit check fires): imatrix run SKIPPING corpus windows 0-1
# (--chunk 2; source-verified semantics: imatrix.cpp:1440-1446 erases the first N
# chunks' tokens, then n_chunk recomputes on the remainder).
# Rationale template (filled at launch): window 1 = reproducible pathology position
# (probe ground 77+ min uncompleted; full run >Xmin unfinished at decision time);
# window 0's 389s of work is discarded (sunk); coverage = 81/83 windows (97.6%) —
# deviation + verdict-scoping recorded in results/converter-quality-axis/README.md.
# On success ALSO writes imatrix_full.done so the marker-aware tail proceeds to
# quantize (tail restart needs PROBE_FAIL_OK=1 — probe.fail marker is historical).
set -uo pipefail
OUT=$HOME/models/converter/t2
BIN=$HOME/llama.cpp_stockpin/build-sycl/bin
CORPUS=$HOME/models/converter/imatrix_corpus.txt
MODEL=$OUT/full-q8.gguf
LOG=$OUT/imatrix_skip.log
mkdir -p "$OUT/logs"
set +u; source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; set -u
stamp() { date -u +%FT%TZ; }
dfree() { df -BG --output=avail / | tail -1 | tr -dc '0-9'; }

CSHA=$(sha256sum "$CORPUS" | cut -d' ' -f1)
case "$CSHA" in
    56f1b8cc088c771ccb4f099b75c344feb1012084c0583a8ae83624786edf2ff9) ;;
    *) echo "[$(stamp)] CORPUS SHA MISMATCH: $CSHA" > "$LOG"; exit 2 ;;
esac

echo "[$(stamp)] imatrix SKIP-restart start: --chunk 2 --chunks -1 (windows 2..82) model=full-q8.gguf c=2048 t=3 ngl=0 df=$(dfree)G" > "$LOG"

(
    while [ ! -f "$OUT/imatrix_skip.done" ] && [ ! -f "$OUT/imatrix_skip.fail" ]; do
        PID=$(pgrep -f "[l]lama-imatrix" | head -1)
        RSS=$(ps -o rss= -p "${PID:-1}" 2>/dev/null | tr -d ' ')
        echo "[$(stamp)] df=$(dfree)G swapfree_kb=$(awk '/SwapFree/{print $2}' /proc/meminfo) load=$(cut -d' ' -f1-3 /proc/loadavg) pid=${PID:-none} rss_kb=${RSS:-na}" >> "$OUT/logs/watch_skip.log"
        sleep 60
    done
) &
WATCH=$!

T0=$(date +%s)
"$BIN/llama-imatrix" -m "$MODEL" -f "$CORPUS" -o "$OUT/imatrix_t2.gguf" \
    --chunks -1 --chunk 2 -c 2048 -b 512 -ub 256 -t 3 -ngl 0 --no-ppl \
    --save-frequency 5 --output-frequency 5 >> "$LOG" 2>&1
RC=$?
T1=$(date +%s)
WALL=$((T1 - T0))
kill "$WATCH" 2>/dev/null
echo "[$(stamp)] rc=$RC wall_s=$WALL" >> "$LOG"
NCHUNK=$(sed -n 's/.*computing over \([0-9]\+\) chunks.*/\1/p' "$LOG" | tail -1)
echo "[$(stamp)] geometry chunks=${NCHUNK:-parse-fail} (expect 81 = windows 2..82)" >> "$LOG"
if [ $RC -ne 0 ]; then echo fail > "$OUT/imatrix_skip.fail"; exit 1; fi
SZ=$(stat -c %s "$OUT/imatrix_t2.gguf" 2>/dev/null || echo 0)
echo "[$(stamp)] imatrix_t2.gguf ${SZ} B df=$(dfree)G" >> "$LOG"
echo done > "$OUT/imatrix_skip.done"
# hand-off to the tail: the full-stage marker (honest deviation note alongside)
{
    echo "[$(stamp)] imatrix_full.done written by the SKIP-restart path: 81/83 windows (window 0-1 skipped — window-1 pathology, see README execution notes); imatrix_t2.gguf ${SZ} B"
} >> "$LOG"
echo done > "$OUT/imatrix_full.done"
