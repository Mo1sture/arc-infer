#!/bin/bash
# run_s5.sh — S5 verification for the tier-1 artifact (load + stamped bench + PPL)
# Protocol pinned from results/2026-12-08-engine-slice/ (PPL: ppl_sample.txt fixture,
# 2x512 chunks, -fa off, -ot per_layer_token_embd=CPU; UD refs 1.1028 CPU / 1.1030 SYCL).
# Window discipline: host idle check + sha256 1GB health probe; GPU arms only if
# the probe is quiet; window class stamped; never exclusive claims.
# Env: MODEL_PART1 (default tier1 part-1), UD_PART1 (UD reference for same-window A/B),
#      DO_BENCH=1|0, DO_PPL=1|0, NGL (99|0)
set -uo pipefail
OUT=$HOME/models/converter
S5=$OUT/s5
BIN=$HOME/llama.cpp_stockpin/build-sycl/bin
MODEL_PART1=${MODEL_PART1:-$OUT/tier1/Qwen4-35B-A3B-CONV-Q2_K-00001-of-00002.gguf}
UD_PART1=${UD_PART1:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}
DO_BENCH=${DO_BENCH:-1}
DO_PPL=${DO_PPL:-1}
NGL=${NGL:-99}
mkdir -p "$S5"
set +u; source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; set -u
stamp() { date -u +%FT%TZ; }

echo "[$(stamp)] S5 start model=$MODEL_PART1 ngl=$NGL" > "$S5/s5.log"

# ---- preflight: host state + health probe ------------------------------------
{
  echo "== uptime =="; uptime
  echo "== long jobs (bracket patterns) =="; ps aux | grep -E "[l]lama-|[c]c1plus|[n]inja|[p]ython.*convert" | head -5
  echo "== health probe: sha256 1GB (quiet ~5-6s vs contended 9-30s) =="
  /usr/bin/time -f "real=%e" sha256sum /dev/zero 2>&1 | tail -1
} >> "$S5/preflight.log" 2>&1
PROBE=$(grep -oE "real=[0-9.]+" "$S5/preflight.log" | tail -1 | cut -d= -f2)
WINDOW=$(python3 -c "print('quiet' if float('${PROBE:-99}') < 7.0 else 'contended')")
echo "[$(stamp)] health probe real=${PROBE:-?}s -> window=$WINDOW" >> "$S5/s5.log"
echo "$WINDOW" > "$S5/window_class.txt"

# GPU arms only in a quiet window (contended -> CPU arms + note)
if [ "$WINDOW" != "quiet" ] && [ "$NGL" = "99" ]; then
    echo "[$(stamp)] contended window — GPU bench deferred; CPU PPL arm still runs" >> "$S5/s5.log"
fi

# ---- L: load test (the bench IS the load test; 'tensor not found' = split-KV defect)
# Graceful degradation: a VRAM-OOM at -ngl 99 is NOT a split-KV defect — retry -ngl 0
# and record which arm the rest of S5 uses (tier-1 body ~12.9 G vs 16 G card = tight).
L_NGL=$NGL
echo "[$(stamp)] L: load test (llama-cli 2-token gen, -ngl $L_NGL)" >> "$S5/s5.log"
timeout 900 "$BIN/llama-cli" -m "$MODEL_PART1" -ngl "$L_NGL" -p "The quick brown fox" \
    -n 2 --no-warmup -fa off > "$S5/load_test.log" 2>&1
L_RC=$?
if grep -qi "tensor.*not found\|failed.*load\|error loading" "$S5/load_test.log"; then
    L_RC=99   # split-KV / contract defect — fatal for both arms
elif [ $L_RC -ne 0 ] && [ "$L_NGL" != "0" ]; then
    echo "[$(stamp)] L: -ngl $L_NGL failed rc=$L_RC — VRAM fallback to -ngl 0" >> "$S5/s5.log"
    echo vram_fallback > "$S5/load_vram_fallback.txt"
    L_NGL=0; NGL=0
    timeout 900 "$BIN/llama-cli" -m "$MODEL_PART1" -ngl 0 -p "The quick brown fox" \
        -n 2 --no-warmup -fa off > "$S5/load_test_cpu.log" 2>&1
    L_RC=$?
fi
echo "[$(stamp)] L rc=$L_RC (arm ngl=$L_NGL)" >> "$S5/s5.log"
[ $L_RC -ne 0 ] && { echo fail > "$S5/load.fail"; exit 1; }
echo done > "$S5/load.done"

# ---- B: stamped bench (ours + UD same-window reference) ------------------------
if [ "$DO_BENCH" = "1" ] && [ "$WINDOW" = "quiet" ]; then
    for ARM in "conv:$MODEL_PART1" "ud:$UD_PART1"; do
        NAME=${ARM%%:*}; M=${ARM#*:}
        echo "[$(stamp)] B: bench arm $NAME (-ngl $NGL -fa 1 -p 512 -n 128 -r 1)" >> "$S5/s5.log"
        timeout 1200 "$BIN/llama-bench" -m "$M" -ngl "$NGL" -fa 1 -p 512 -n 128 -r 1 \
            > "$S5/bench_${NAME}_ngl${NGL}.log" 2>&1
        echo "[$(stamp)] B:$NAME rc=$?" >> "$S5/s5.log"
    done
    echo done > "$S5/bench.done"
elif [ "$DO_BENCH" = "1" ]; then
    echo "[$(stamp)] B: SKIPPED (contended window — no GPU bench; recorded)" >> "$S5/s5.log"
    echo skipped > "$S5/bench.skipped"
fi

# ---- P: PPL arms (CPU reference protocol; ours + UD same-protocol) --------------
if [ "$DO_PPL" = "1" ]; then
    for ARM in "conv:$MODEL_PART1" "ud:$UD_PART1"; do
        NAME=${ARM%%:*}; M=${ARM#*:}
        echo "[$(stamp)] P: ppl arm $NAME (-ngl 0 -fa off -ot per_layer_token_embd=CPU --chunks 2 -c 512 -b 512)" >> "$S5/s5.log"
        timeout 3600 "$BIN/llama-perplexity" -m "$M" -ngl 0 -fa off \
            -ot per_layer_token_embd=CPU --chunks 2 -c 512 -b 512 \
            -f "$OUT/ppl_sample.txt" --no-warmup > "$S5/ppl_$NAME.log" 2>&1
        PPL_LINE=$(grep -E "Final estimate|perplexity" "$S5/ppl_$NAME.log" | tail -2)
        echo "[$(stamp)] P:$NAME rc=$? $PPL_LINE" >> "$S5/s5.log"
    done
    echo done > "$S5/ppl.done"
fi
echo "[$(stamp)] S5 DONE window=$WINDOW"
echo done > "$S5/s5.done"
