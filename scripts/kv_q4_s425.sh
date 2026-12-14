#!/usr/bin/env bash
# kv_q4_s425.sh — one-off bracket-tightening cell: S425_1 (np1, c425,984, q4_0).
# The ladder bracketed the q4_0 single-stream ceiling at (393,216 FEASIBLE,
# 458,752 INFEASIBLE]; this cell tightens it to (393,216, 425,984] or raises
# the measured max to 425,984. Same FEASIBLE protocol (load rc + health + mini).
set -uo pipefail
TREE="$HOME/llama.cpp_mainline"
BIN="$HOME/arc-infer-kv-q4/bin-snapshot"
MODEL="$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
CLIENT="$HOME/arc-infer-kv/sparse_fa_batch_client.py"
OUT="$HOME/arc-infer-kv-q4/OUT-1"
PORT="8217"

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
classify() {
    awk -v v="$1" 'BEGIN{
        if (v+0 <= 6.2)       print "QUIET";
        else if (v+0 <= 8.7)  print "MARGINAL";
        else if (v+0 <= 13.0) print "DEGRADED";
        else                  print "CONTENDED";
    }'
}
sibling_check() {
    local procs
    procs="$(ps aux | grep -E "[l]lama-|[n]gram|[s]pec|[w]4|[f]ep2|[k]nob|[s]parse_fa|[i]nt2|[q]uantize|[n]inja|[c]c1plus|[c]make --build|[s]ha256" 2>/dev/null | grep -v grep | grep -v "arc-infer-kv-q4\|kv_q4" | head -2)"
    if [ -n "$procs" ]; then echo "yes($(echo "$procs" | head -1 | awk '{print $2}'))"; else echo "no"; fi
}
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
ONEAPI_LD="${LD_LIBRARY_PATH:-}"

LABEL="S425_1"; NP=1; CTXS=425984; TYPE="q4_0"; CTXARG=$((NP * CTXS))
AD="$OUT/$LABEL"; mkdir -p "$AD"
BASE_TEXT='Speculative decoding accelerates inference by drafting several candidate tokens with a small draft model and verifying them in parallel with the target model. The verification step runs one forward pass over the whole draft batch, so the cost of verifying k draft tokens is close to the cost of verifying one. Acceptance depends on how often the draft tokens agree with the target model distribution; temperature zero makes the target distribution deterministic. Sparse attention reduces the memory traffic of the attention step by gathering only the key-value rows that the indexer selects, instead of streaming the whole cache. '
BASE_LEN=${#BASE_TEXT}
reps=$(( 512 * 578 / 100 / BASE_LEN )); [ "$reps" -lt 1 ] && reps=1
python3 -c "
base = '''$BASE_TEXT'''
reps = int('$reps')
print((base * reps)[:$((512 * 578))].strip())
" > "$AD/prompt_mini.txt"

sib="$(sibling_check)"
log "CELL $LABEL START (type=$TYPE -np $NP -c $CTXARG) sibling=[$sib]"
pre="$(probe)"; echo "[$(date -u +%FT%TZ)] $LABEL probe-pre=${pre}s class=$(classify "$pre")" >> "$OUT/probes.log"
t0=$(date +%s)
env -u GGML_SYCL_SPARSE_FA -u GGML_SYCL_SPARSE_FA_T GGML_SYCL_FEP2=0 \
    LD_LIBRARY_PATH="$BIN:$ONEAPI_LD" \
    "$BIN/llama-server" -m "$MODEL" -ngl 99 -fa on -c "$CTXARG" -np "$NP" -ctk "$TYPE" -ctv "$TYPE" \
    --port "$PORT" --host 127.0.0.1 --no-webui > "$AD/server.log" 2>&1 < /dev/null &
SPID=$!
echo $SPID > "$AD/last.pid"
sleep 3
lrc=1
for i in $(seq 1 450); do
    if curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q 200; then lrc=0; break; fi
    kill -0 "$SPID" 2>/dev/null || { lrc=1; break; }
    sleep 2
done
t1=$(date +%s)
ncs="$(grep -oE 'n_ctx_slot = [0-9]+' "$AD/server.log" 2>/dev/null | head -1 | grep -oE '[0-9]+$')"
mrc=NA; agg=""
if [ "$lrc" = 0 ]; then
    python3 "$CLIENT" --url "http://127.0.0.1:$PORT/completion" --prompt-file "$AD/prompt_mini.txt" \
        --n "$NP" --n-predict 8 --out-dir "$AD" --label mini --timeout 600 > "$AD/mini_stdout.json" 2> "$AD/mini_stderr.txt"
    mrc=$?
    agg="$(python3 -c "
import json
try:
    s=json.load(open('$AD/mini_summary.json'))
    tps=[float(r.get('predicted_per_second') or 0) for r in s.get('per_slot',[])]
    print(round(sum(tps),3))
except Exception:
    print('NONE')
")"
fi
kill "$SPID" 2>/dev/null || true
for _ in $(seq 1 20); do kill -0 "$SPID" 2>/dev/null || break; sleep 1; done
kill -9 "$SPID" 2>/dev/null || true
post="$(probe)"; echo "[$(date -u +%FT%TZ)] $LABEL probe-post=${post}s class=$(classify "$post")" >> "$OUT/probes.log"
if [ "$lrc" = 0 ] && [ "$mrc" = 0 ]; then verdict=FEASIBLE
elif [ "$lrc" = 2 ] || [ "$lrc" = 1 ]; then verdict="INFEASIBLE(load rc=$lrc)"
else verdict="DEGRADED(load ok, mini rc=$mrc)"; fi
tail_err="$(grep -iE 'error|failed|unable to allocate|out of memory|OOM' "$AD/server.log" 2>/dev/null | tail -2 | tr ',' ';' | tr '\n' '|' | cut -c1-200)"
echo "$LABEL,$NP,$CTXS,$CTXARG,$TYPE,$lrc,$mrc,${ncs:-NONE},$pre,$post,$(classify "$pre"),$(classify "$post"),$sib,$((t1 - t0)),${agg:-NONE},$verdict,\"$tail_err\"" >> "$OUT/frontier_index.csv"
log "CELL $LABEL DONE rc_load=$lrc rc_mini=$mrc verdict=$verdict probes=$pre/$post wall=$((t1 - t0))s sibling=[$sib]"