#!/bin/bash
# run_imatrix_t2.sh — quality-axis T2 stage I: importance matrix on the FULL Q8_0
# intermediate (D3 follow-up path, results/converter-tier1/README.md §9; corpus = D6
# staged bundle ~/models/converter/imatrix_corpus.txt, 479,105 B,
# sha256 56f1b8cc088c771ccb4f099b75c344feb1012084c0583a8ae83624786edf2ff9).
#
# CPU-ONLY by design (-ngl 0): zero GPU contention with the co-tenant chunker lane.
# Chunk geometry: -c 2048 -> importance chunk_size = n_ctx/n_parallel = 2048 rows
# (D6: corpus ~= 118k tokens ~= 57 x 2048 windows; imatrix.cpp:1465 n_chunk =
# tokens/n_ctx; log line "computing over N chunks, n_ctx=..." is the geometry anchor).
# LATENT-BUG NOTE: --chunks 0 would process ZERO chunks (common.h: n_chunks < 0 ?
# unlimited : min(n_chunks, max)); the tier-1 driver's MODE=full default
# (FULL_CHUNKS:-0) was latently broken but never exercised (its probe died at model
# load first — D3). This driver uses --chunks -1 (all) for full mode.
# MODE=probe: 2 chunks -> rate estimate + RAM/swap observation.
# MODE=full:  all chunks; probe partial moved aside first (imatrix_t2.probe-partial.gguf).
# Markers: imatrix_<mode>.done / .fail ; logs imatrix_<mode>.log ;
# resource trajectory logs/watch_<mode>.log (60s: df/swapfree/load/RSS).
set -uo pipefail
OUT=$HOME/models/converter/t2
BIN=$HOME/llama.cpp_stockpin/build-sycl/bin
CORPUS=$HOME/models/converter/imatrix_corpus.txt
MODEL=$OUT/full-q8.gguf
MODE=${MODE:-probe}
mkdir -p "$OUT/logs"
LOG=$OUT/imatrix_$MODE.log
set +u; source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; set -u
stamp() { date -u +%FT%TZ; }
dfree() { df -BG --output=avail / | tail -1 | tr -dc '0-9'; }

[ -f "$MODEL" ] || { echo "missing $MODEL" > "$LOG"; exit 2; }

# corpus integrity (D6 sha256 — never silently invent a corpus)
CSHA=$(sha256sum "$CORPUS" | cut -d' ' -f1)
case "$CSHA" in
    56f1b8cc088c771ccb4f099b75c344feb1012084c0583a8ae83624786edf2ff9) ;;
    *) echo "[$(stamp)] CORPUS SHA MISMATCH: $CSHA" > "$LOG"; exit 2 ;;
esac

if [ "$MODE" = full ] && [ -f "$OUT/imatrix_t2.gguf" ]; then
    mv "$OUT/imatrix_t2.gguf" "$OUT/imatrix_t2.probe-partial.gguf"
    echo "[$(stamp)] moved probe partial aside -> imatrix_t2.probe-partial.gguf" > "$LOG"
fi

CHUNKS=$([ "$MODE" = probe ] && echo 2 || echo "${FULL_CHUNKS:--1}")
EXTRA=$([ "$MODE" = probe ] && echo "" || echo "--output-frequency 5")
echo "[$(stamp)] imatrix $MODE start chunks=$CHUNKS model=full-q8.gguf c=2048 b=512 ub=256 t=3 ngl=0 corpus_sha=${CSHA:0:12} df=$(dfree)G" >> "$LOG"

# resource watcher (host-level trajectory for the record; bracket pgrep pattern = no self-match)
(
    while [ ! -f "$OUT/imatrix_$MODE.done" ] && [ ! -f "$OUT/imatrix_$MODE.fail" ]; do
        PID=$(pgrep -f "[l]lama-imatrix" | head -1)
        RSS=$(ps -o rss= -p "${PID:-1}" 2>/dev/null | tr -d ' ')
        echo "[$(stamp)] df=$(dfree)G swapfree_kb=$(awk '/SwapFree/{print $2}' /proc/meminfo) load=$(cut -d' ' -f1-3 /proc/loadavg) pid=${PID:-none} rss_kb=${RSS:-na}" >> "$OUT/logs/watch_$MODE.log"
        sleep 60
    done
) &
WATCH=$!

T0=$(date +%s)
"$BIN/llama-imatrix" -m "$MODEL" -f "$CORPUS" -o "$OUT/imatrix_t2.gguf" \
    --chunks "$CHUNKS" -c 2048 -b 512 -ub 256 -t 3 -ngl 0 --no-ppl \
    --save-frequency 10 $EXTRA >> "$LOG" 2>&1
RC=$?
T1=$(date +%s)
WALL=$((T1 - T0))
kill "$WATCH" 2>/dev/null
echo "[$(stamp)] rc=$RC wall_s=$WALL" >> "$LOG"

# geometry + progress extraction (leading-numeric regex only — text tails never arithmetic'd)
NCHUNK=$(sed -n 's/.*computing over \([0-9]\+\) chunks.*/\1/p' "$LOG" | tail -1)
NCTX=$(sed -n 's/.*chunks, n_ctx=\([0-9]\+\).*/\1/p' "$LOG" | tail -1)
echo "[$(stamp)] geometry chunks=${NCHUNK:-parse-fail} n_ctx=${NCTX:-parse-fail} (expect n_ctx=2048)" >> "$LOG"

if [ $RC -ne 0 ]; then
    echo fail > "$OUT/imatrix_$MODE.fail"; exit 1
fi
if [ "$MODE" = probe ]; then
    PROC=${NCHUNK:-0}
    if [ "$PROC" -gt 0 ] 2>/dev/null; then
        RATE=$(python3 -c "print(round($WALL/$PROC,1))")
        EST=$(python3 -c "print(round($RATE*57))")
        ESTH=$(python3 -c "print(round($EST/3600,2))")
        echo "[$(stamp)] PROBE rate_s_per_chunk=$RATE est_full_57chunks_s=$EST (~${ESTH}h)" >> "$LOG"
    fi
    echo "[$(stamp)] probe imatrix file: $(stat -c %s "$OUT/imatrix_t2.gguf" 2>/dev/null || echo 0) B" >> "$LOG"
fi
SZ=$(stat -c %s "$OUT/imatrix_t2.gguf" 2>/dev/null || echo 0)
echo "[$(stamp)] imatrix_t2.gguf ${SZ} B df=$(dfree)G" >> "$LOG"
echo done > "$OUT/imatrix_$MODE.done"
