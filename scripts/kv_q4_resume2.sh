#!/usr/bin/env bash
# kv_q4_resume2.sh — crash-safe continuation of the kv-q4 campaign (the resume
# script was killed a second time ~08:55Z mid d140k-r1-q8_0; unknown signal,
# no OOM entry — guest memory pressure during co-scheduled 11 GiB loads).
# Skip-if-done logic makes every phase crash-safe: d140k arms skip on CSV row,
# comp on progress-line, PPL on "Final estimate", S425_1 on frontier row.
# Remaining: d140k r1-q8/q4 + r2 x3 -> comp x3 -> PPL32k x3 -> PPL140k x2
# -> S425_1 bracket-tightening cell -> ALL-PHASES-COMPLETE marker.
set -uo pipefail

TREE="$HOME/llama.cpp_mainline"
BIN="$HOME/arc-infer-kv-q4/bin-snapshot"
MODEL="$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
WIKI="$TREE/wikitext-2-raw/wiki.test.raw"
CLIENT="$HOME/arc-infer-kv/sparse_fa_batch_client.py"
OUT="$HOME/arc-infer-kv-q4/OUT-1"
PORT="8217"
POLL_S="30"
SIB_ARM_WAIT="300"
ARM_TIMEOUT="600"
ARM_TIMEOUT_LONG="1200"
ARM_TIMEOUT_PPL="2400"

mkdir -p "$OUT"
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
    if [ -n "$procs" ]; then
        echo "yes($(echo "$procs" | head -1 | awk '{print $2}' | tr -d '\n'))"
    else
        echo "no"
    fi
}
archgate_check() {
    local procs fresh
    procs="$(ps aux | grep -E "[m]ake .*\.prot|[b]ash .*\.prot|[c]url .*\.prot|archgate" 2>/dev/null | grep -v grep | head -2)"
    fresh="$(find "$HOME/.archgate" -maxdepth 1 -name 'run.*' -type d -mmin -10 2>/dev/null | head -3)"
    if [ -n "$procs" ]; then echo "yes(procs:$(echo "$procs" | head -1 | awk '{print $2}'))"
    elif [ -n "$fresh" ]; then echo "yes(fresh_run_dirs)"
    else echo "no"; fi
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

log "RESUME2 start (second continuation; skip-if-done logic; killed-at ~08:55Z resume run)"

VIOLATORS=0

run_arm() { # <label> <tier> <form> <p> <n> [b2]
    local label="$1" tier="$2" form="$3" p="$4" n="$5" b2="${6:-}"
    local logf="$OUT/$label.log" pre post tg rc t0 t1 sb sb2 ag ag2 swait=0 to
    sb="$(sibling_check)"
    while [ "$sb" != "no" ] && [ "$swait" -lt "$SIB_ARM_WAIT" ]; do
        sleep 30; swait=$((swait + 30)); sb="$(sibling_check)"
    done
    [ "$swait" -gt 0 ] && log "ARM $label: pre-arm sibling wait ${swait}s (final state $sb)"
    ag="$(archgate_check)"
    to="$ARM_TIMEOUT"; [ "$form" = d140k ] && to="$ARM_TIMEOUT_LONG"
    pre="$(probe)"
    echo "[$(date -u +%FT%TZ)] ARM $label ($tier $form -p $p -n $n) start probe-pre=${pre}s sibling=$sb archgate=$ag" >> "$OUT/probes.log"
    log "ARM $label ($tier $form -p $p -n $n) start probe-pre=${pre}s sibling=$sb archgate=$ag"
    t0=$(date +%s)
    ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD"
      timeout "$to" "$BIN/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 $(kv_args "$tier") -p "$p" -n "$n" ) > "$logf" 2>&1
    rc=$?
    t1=$(date +%s)
    post="$(probe)"
    sb2="$(sibling_check)"; ag2="$(archgate_check)"
    echo "[$(date -u +%FT%TZ)] ARM $label probe-post=${post}s sibling=$sb/$sb2 archgate=$ag/$ag2" >> "$OUT/probes.log"
    tg="$(grep -oE 'tg128[ ]*\|[ ]*[0-9]+\.?[0-9]*' "$logf" 2>/dev/null | head -1 | grep -oE '[0-9]+\.?[0-9]*$')"
    local pp
    pp="$(grep -oE "pp${p}[ ]*\|[ ]*[0-9]+\.?[0-9]*" "$logf" 2>/dev/null | head -1 | grep -oE '[0-9]+\.?[0-9]*$')"
    echo "$label,$tier,$form,$rc,$((t1-t0)),$pre,$post,$(classify "$pre"),$(classify "$post"),$sb/$sb2,${tg:-NONE},${pp:-NONE}" >> "$OUT/arm_index.csv"
    log "ARM $label end rc=$rc tg128=${tg:-NONE} pp=${pp:-NONE} probe-post=${post}s class-post=$(classify "$post") sibling=$sb/$sb2 archgate=$ag/$ag2"
    [ "$rc" != 0 ] && log "WARNING: ARM $label rc=$rc (arm log carries the failure text)"
    if [ "$(classify "$post")" != "QUIET" ] && [ -z "$b2" ]; then
        VIOLATORS=$((VIOLATORS + 1))
        log "ARM $label VIOLATOR (post $(classify "$post")) — one pre-registered re-run as $label-b2"
        run_arm "${label}-b2" "$tier" "$form" "$p" "$n" b2
        return $?
    fi
    [ "$(classify "$post")" != "QUIET" ] && VIOLATORS=$((VIOLATORS + 1))
    return $rc
}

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
        if curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q 200; then
            return 0
        fi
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
    shas=[r.get('tokens_sha','') for r in s.get('per_slot',[]) if r.get('tokens_sha')]
    print(f'{round(sum(tps),3)}|{shas[0] if shas else \"\"}')
except Exception:
    print('|')
"
}
trap '[ -n "${LAST_PIDFILE:-}" ] && stop_pid "$LAST_PIDFILE"' EXIT

run_cell() {
    local label="$1" np="$2" ctxs="$3" type="$4"
    local ctxarg=$(( np * ctxs ))
    local AD="$OUT/$label"; mkdir -p "$AD"
    local sib pre post t0 t1 lrc mrc ncs agg verdict tail
    sib="$(sibling_check)"
    log "CELL $label START (type=$type -np $np -c $ctxarg [${ctxs}/slot]) sibling=[$sib]"
    pre="$(probe)"; echo "[$(date -u +%FT%TZ)] $label probe-pre=${pre}s class=$(classify "$pre")" >> "$OUT/probes.log"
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
        agg="$(mini_agg "$AD/mini_summary.json" | tr '|' ' ' | awk '{print $1}')"
    fi
    stop_pid "$AD/last.pid"
    post="$(probe)"; echo "[$(date -u +%FT%TZ)] $label probe-post=${post}s class=$(classify "$post")" >> "$OUT/probes.log"
    if [ "$lrc" = 0 ] && [ "$mrc" = 0 ]; then verdict=FEASIBLE
    elif [ "$lrc" = 2 ] || [ "$lrc" = 1 ]; then verdict="INFEASIBLE(load rc=$lrc)"
    else verdict="DEGRADED(load ok, mini rc=$mrc)"; fi
    tail="$(grep -iE 'error|failed|unable to allocate|out of memory|OOM' "$AD/server.log" 2>/dev/null | tail -2 | tr ',' ';' | tr '\n' '|' | cut -c1-200)"
    echo "$label,$np,$ctxs,$ctxarg,$type,$lrc,$mrc,${ncs:-NONE},$pre,$post,$(classify "$pre"),$(classify "$post"),$(echo "$sib" | tr ',' ';'),$((t1 - t0)),${agg:-NONE},$verdict,\"$tail\"" >> "$OUT/frontier_index.csv"
    log "CELL $label DONE rc_load=$lrc rc_mini=$mrc verdict=$verdict probes=$pre/$post wall=$((t1 - t0))s sibling=[$sib]"
    if [ "$lrc" = 2 ]; then
        log "WEDGE-SUSPECT at $label — aborting sweep (rc=4)"
        touch "$OUT/WEDGE-ABORT-$label"; echo 4 > "$OUT/kv.done"; exit 4
    fi
    return 0
}

# --- phase A: d140k verdict set (skip rows already present) ---
for r in 1 2; do
    for tier in f16 q8_0 q4_0; do
        label="d140k-r${r}-${tier}"
        if grep -q "^${label}," "$OUT/arm_index.csv" 2>/dev/null; then
            log "SKIP $label (row present)"
            continue
        fi
        run_arm "$label" "$tier" d140k 143360 128
    done
done

# --- phase B: greedy long-ctx completion (skip on progress-line) ---
head -c 90000 "$WIKI" > "$OUT/prompt_long.txt" 2>/dev/null || true
for tier in f16 q8_0 q4_0; do
    if grep -q "COMPLETION-LONG $tier rc=" "$OUT/progress.log" 2>/dev/null; then
        log "SKIP comp-long $tier (done)"
        continue
    fi
    lf="$OUT/comp_long-$tier.log"
    sb="$(sibling_check)"
    log "COMPLETION-LONG $tier start sibling=$sb"
    ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD"
      timeout 600 "$BIN/llama-cli" -m "$MODEL" -ngl 99 -fa 1 $(kv_args "$tier") \
          -c 32768 -p "$(cat "$OUT/prompt_long.txt")" -n 24 --temp 0 --seed 42 --no-warmup --simple-io ) > "$lf" 2>&1
    log "COMPLETION-LONG $tier rc=$? — $(tail -3 "$lf" 2>/dev/null | tr '\n' ' ' | cut -c1-140)"
done

# --- phase C: PPL 32k window (skip on Final estimate) ---
for tier in f16 q8_0 q4_0; do
    if grep -q "Final estimate" "$OUT/ppl32k-$tier.log" 2>/dev/null; then
        log "SKIP ppl32k $tier (done)"
        continue
    fi
    sleep 90
    lf="$OUT/ppl32k-$tier.log"
    pre="$(probe)"
    echo "[$(date -u +%FT%TZ)] PPL32K $tier start probe-pre=${pre}s class=$(classify "$pre") sibling=$(sibling_check)" >> "$OUT/probes.log"
    log "PPL32K $tier start probe-pre=${pre}s class=$(classify "$pre")"
    ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD"
      timeout "$ARM_TIMEOUT_PPL" "$BIN/llama-perplexity" -m "$MODEL" -f "$WIKI" \
          -c 32768 -b 512 --chunks -1 --ppl-output-type 0 --no-warmup \
          -ngl 99 -fa 1 $(kv_args "$tier") ) > "$lf" 2>&1
    rc=$?
    post="$(probe)"
    final="$(grep -oE 'Final estimate: PPL = [0-9.]+ \+/- [0-9.eE+-]+' "$lf" 2>/dev/null | head -1)"
    nchunk="$(grep -cE '^\[[0-9]+\][0-9.]+,' "$lf" 2>/dev/null)"
    echo "[$(date -u +%FT%TZ)] PPL32K $tier end rc=$rc probe-post=${post}s class=$(classify "$post") chunks=$nchunk ${final:-NO-LINE}" >> "$OUT/probes.log"
    log "PPL32K $tier end rc=$rc probe-post=${post}s class=$(classify "$post") chunks=$nchunk ${final:-NO-LINE}"
done

# --- phase D: PPL 140k window (f16, q4_0) ---
for tier in f16 q4_0; do
    if grep -q "Final estimate" "$OUT/ppl140k-$tier.log" 2>/dev/null; then
        log "SKIP ppl140k $tier (done)"
        continue
    fi
    sleep 90
    lf="$OUT/ppl140k-$tier.log"
    pre="$(probe)"
    echo "[$(date -u +%FT%TZ)] PPL140K $tier start probe-pre=${pre}s class=$(classify "$pre") sibling=$(sibling_check)" >> "$OUT/probes.log"
    log "PPL140K $tier start probe-pre=${pre}s class=$(classify "$pre")"
    ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD"
      timeout "$ARM_TIMEOUT_PPL" "$BIN/llama-perplexity" -m "$MODEL" -f "$WIKI" \
          -c 143360 -b 512 --chunks -1 --ppl-output-type 0 --no-warmup \
          -ngl 99 -fa 1 $(kv_args "$tier") ) > "$lf" 2>&1
    rc=$?
    post="$(probe)"
    final="$(grep -oE 'Final estimate: PPL = [0-9.]+ \+/- [0-9.eE+-]+' "$lf" 2>/dev/null | head -1)"
    nchunk="$(grep -cE '^\[[0-9]+\][0-9.]+,' "$lf" 2>/dev/null)"
    echo "[$(date -u +%FT%TZ)] PPL140K $tier end rc=$rc probe-post=${post}s class=$(classify "$post") chunks=$nchunk ${final:-NO-LINE}" >> "$OUT/probes.log"
    log "PPL140K $tier end rc=$rc probe-post=${post}s class=$(classify "$post") chunks=$nchunk ${final:-NO-LINE}"
done

# --- phase E: S425_1 bracket-tightening cell ---
if grep -q "^S425_1," "$OUT/frontier_index.csv" 2>/dev/null; then
    log "SKIP S425_1 (row present)"
else
    run_cell S425_1 1 425984 q4_0
fi

echo "[$(date -u +%FT%TZ)] ALL-PHASES-COMPLETE violators=$VIOLATORS" | tee -a "$OUT/progress.log"
if [ "$VIOLATORS" -gt 0 ]; then
    echo 3 > "$OUT/kv.done"; exit 3
fi
echo 0 > "$OUT/kv.done"
exit 0