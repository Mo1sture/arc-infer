#!/usr/bin/env bash
# kv_quant_rerun.sh — post-campaign re-runs (transient VRAM-release lag + contention artifact):
#   1. P0 re-run (f16 device-health preflight; first attempt hit transient OOM "4946 usable")
#   2. Q96_4 re-run (q8_0 boundary cell; first attempt "0 MiB allocated, 5112 usable" = prior
#      server's VRAM release lag, not genuine exhaustion)
#   3. T96_4 NEW cell (q4_0 4x98304=393,216 — tightens q4_0 bracket vs T64_8 INFEASIBLE)
#   4. comp-q8_0 re-run (completion; first attempt transient OOM "5019 usable")
#   5. d98304-q4_0-b2 re-run (96k q4_0 tg128=26.42 was a build-lane startup contention
#      artifact; post-probe 4.89 QUIET so no auto -b2, but the number is degraded)
# Rows: P0/Q96_4 REPLACE in frontier_index.csv; T96_4 appended; comp-q8_0.log overwritten;
# d98304-q4_0-b2 appended to arm_index.csv (-b2 replaces per verdict-parser convention).
set -uo pipefail
BIN="${BIN:-$HOME/arc-infer-kv/bin-snapshot}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
CLIENT="${CLIENT:-$HOME/arc-infer-kv/sparse_fa_batch_client.py}"
OUT="${OUT:-$HOME/arc-infer-kv/OUT-1}"
PORT="${PORT:-8215}"
QUIET_PROBE="${QUIET_PROBE:-6.2}"

mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/rerun.log"; }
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
    procs="$(ps aux | grep -E "[l]lama-|[n]gram|[s]pec|[w]4|[f]ep2|[k]nob|[s]parse_fa|[i]nt2|[q]uantize|[n]inja|[c]c1plus|[c]make --build|[s]ha256" 2>/dev/null | grep -v grep | grep -v "arc-infer-kv\|kv_quant" | head -2)"
    if [ -n "$procs" ]; then echo "yes($(echo "$procs" | head -1 | awk '{print $2}' | tr -d '\n'))"; else echo "no"; fi
}
kv_args() {
    case "$1" in
        f16)  echo "-ctk f16 -ctv f16" ;;
        q8_0) echo "-ctk q8_0 -ctv q8_0" ;;
        q4_0) echo "-ctk q4_0 -ctv q4_0" ;;
    esac
}
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
ONEAPI_LD="${LD_LIBRARY_PATH:-}"

BASE_TEXT='Speculative decoding accelerates inference by drafting several candidate tokens with a small draft model and verifying them in parallel with the target model. The verification step runs one forward pass over the whole draft batch, so the cost of verifying k draft tokens is close to the cost of verifying one. Acceptance depends on how often the draft tokens agree with the target model distribution; temperature zero makes the target distribution deterministic. Sparse attention reduces the memory traffic of the attention step by gathering only the key-value rows that the indexer selects, instead of streaming the whole cache. '
BASE_LEN=${#BASE_TEXT}
build_prompt() {
    local target="$1" outf="$2"
    local reps=$(( target * 578 / 100 / BASE_LEN )); [ "$reps" -lt 1 ] && reps=1
    python3 -c "
base = '''$BASE_TEXT'''
reps = int('$reps')
print((base * reps)[:$((target * 578))].strip())
" > "$outf"
}
LAST_PIDFILE=""
stop_pid() {
    local pid; pid="$(cat "$1" 2>/dev/null)"; [ -n "$pid" ] || return 0
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || return 0; sleep 1; done
    kill -9 "$pid" 2>/dev/null || true
}
wait_health() {
    local t=${1:-900} pidf="$2" i=0
    local logf="${pidf%last.pid}server.log" last_sz=-1 frozen=0
    while [ "$i" -lt "$t" ]; do
        if curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q 200; then return 0; fi
        local pid; pid="$(cat "$pidf" 2>/dev/null)"
        if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then return 1; fi
        if [ -n "$pid" ]; then
            local st sz
            st="$(awk '{print $3}' "/proc/$pid/stat" 2>/dev/null)"
            sz="$(stat -c %s "$logf" 2>/dev/null || echo -1)"
            if [ "$st" = "D" ] && [ "$sz" != "-1" ] && [ "$sz" = "$last_sz" ]; then frozen=$((frozen+1)); else frozen=0; fi
            last_sz="$sz"
            [ "$frozen" -ge 120 ] && return 2
        fi
        sleep 2; i=$((i+2))
    done
    return 1
}
start_server() {
    local np="$1" ctx="$2" type="$3" lg="$4" outdir="$5"
    local pidf="$outdir/last.pid"
    env -u GGML_SYCL_SPARSE_FA -u GGML_SYCL_SPARSE_FA_T GGML_SYCL_FEP2=0 \
        LD_LIBRARY_PATH="$BIN:$ONEAPI_LD" \
        "$BIN/llama-server" -m "$MODEL" -ngl 99 -fa on -c "$ctx" -np "$np" $(kv_args "$type") \
        --port "$PORT" --host 127.0.0.1 --no-webui > "$lg" 2>&1 < /dev/null &
    echo $! > "$pidf"
    LAST_PIDFILE="$pidf"
    sleep 3
    wait_health 900 "$pidf"
}
mini_agg() {
    python3 -c "
import json,sys
try:
    s=json.load(open('$1'))
    tps=[float(r.get('predicted_per_second') or 0) for r in s.get('per_slot',[])]
    print(f'{round(sum(tps),3)}')
except Exception:
    print('')
"
}
run_cell() { # <label> <np> <ctx_slot> <type>
    local label="$1" np="$2" ctxs="$3" type="$4"
    local ctxarg=$(( np * ctxs ))
    local AD="$OUT/$label"; mkdir -p "$AD"
    local sib pre post t0 t1 lrc mrc ncs agg verdict tail
    sib="$(sibling_check)"
    log "CELL $label START (type=$type -np $np -c $ctxarg [${ctxs}/slot]) sibling=[$sib]"
    pre="$(probe)"
    t0=$(date +%s)
    PF="$AD/prompt_mini.txt"; build_prompt 512 "$PF"
    start_server "$np" "$ctxarg" "$type" "$AD/server.log" "$AD"
    lrc=$?
    t1=$(date +%s)
    ncs="$(grep -oE 'n_ctx_slot = [0-9]+' "$AD/server.log" 2>/dev/null | head -1 | grep -oE '[0-9]+$')"
    mrc=NA; agg=""
    if [ "$lrc" = 0 ]; then
        python3 "$CLIENT" --url "http://127.0.0.1:$PORT/completion" --prompt-file "$PF" \
            --n "$np" --n-predict 8 --out-dir "$AD" --label mini --timeout 600 > "$AD/mini_stdout.json" 2> "$AD/mini_stderr.txt"
        mrc=$?
        agg="$(mini_agg "$AD/mini_summary.json")"
    fi
    stop_pid "$AD/last.pid"
    post="$(probe)"
    if [ "$lrc" = 0 ] && [ "$mrc" = 0 ]; then verdict=FEASIBLE
    elif [ "$lrc" = 2 ] || [ "$lrc" = 1 ]; then verdict="INFEASIBLE(load rc=$lrc)"
    else verdict="DEGRADED(load ok, mini rc=$mrc)"; fi
    tail="$(grep -iE 'error|failed|unable to allocate|out of memory|OOM' "$AD/server.log" 2>/dev/null | tail -2 | tr ',' ';' | tr '\n' '|' | cut -c1-200)"
    echo "$label,$np,$ctxs,$ctxarg,$type,$lrc,$mrc,${ncs:-NONE},$pre,$post,$(classify "$pre"),$(classify "$post"),$(echo "$sib" | tr ',' ';'),$((t1 - t0)),${agg:-NONE},$verdict,\"$tail\"" >> "$OUT/frontier_index.csv"
    log "CELL $label DONE rc_load=$lrc rc_mini=$mrc verdict=$verdict probes=$pre/$post wall=$((t1 - t0))s sibling=[$sib]"
    [ "$lrc" = 2 ] && { log "WEDGE at $label"; touch "$OUT/WEDGE-ABORT-$label"; return 4; }
    return 0
}
trap '[ -n "${LAST_PIDFILE:-}" ] && stop_pid "$LAST_PIDFILE"' EXIT

# --- frontier re-runs (replace P0/Q96_4 rows in place; append T96_4) ---
grep -v '^P0,\|^Q96_4,' "$OUT/frontier_index.csv" > "$OUT/frontier_index.csv.tmp" && mv "$OUT/frontier_index.csv.tmp" "$OUT/frontier_index.csv"
run_cell P0 1 8192 f16 || exit $?
run_cell Q96_4 4 98304 q8_0 || exit $?
run_cell T96_4 4 98304 q4_0 || exit $?

# --- comp-q8_0 re-run (overwrite log) ---
log "COMPLETION q8_0 re-run start sibling=[$(sibling_check)]"
( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD"
  timeout 300 "$BIN/llama-cli" -m "$MODEL" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 \
      -p "The capital of France is" -n 24 --temp 0 --seed 42 --no-warmup --simple-io ) > "$OUT/comp-q8_0.log" 2>&1
log "COMPLETION q8_0 re-run rc=$?"

# --- d98304-q4_0-b2 re-run (contention artifact; -b2 replaces per parser convention) ---
sib="$(sibling_check)"
pre="$(probe)"
log "ARM d98304-q4_0-b2 start probe-pre=${pre}s sibling=$sib"
t0=$(date +%s)
( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD"
  timeout 900 "$BIN/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -p 98304 -n 128 ) > "$OUT/d98304-q4_0-b2.log" 2>&1
rc=$?
t1=$(date +%s)
post="$(probe)"
tg="$(grep -oE 'tg128[ ]*\|[ ]*[0-9]+\.?[0-9]*' "$OUT/d98304-q4_0-b2.log" 2>/dev/null | head -1 | grep -oE '[0-9]+\.?[0-9]*$')"
pp="$(grep -oE 'pp98304[ ]*\|[ ]*[0-9]+\.?[0-9]*' "$OUT/d98304-q4_0-b2.log" 2>/dev/null | head -1 | grep -oE '[0-9]+\.?[0-9]*$')"
echo "d98304-q4_0-b2,q4_0,depth,$rc,$((t1 - t0)),$pre,$post,$(classify "$pre"),$(classify "$post"),$sib/$sib,no/no,${tg:-NONE},${pp:-NONE}" >> "$OUT/arm_index.csv"
log "ARM d98304-q4_0-b2 end rc=$rc tg128=${tg:-NONE} probe-post=${post}s class=$(classify "$post")"
log "RERUN COMPLETE"
echo 0 > "$OUT/rerun.done"