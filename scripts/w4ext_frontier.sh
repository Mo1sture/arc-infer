#!/bin/bash
# w4ext_frontier.sh — W4-EXTENSION lane phase (a): feasible (ctx,np) FRONTIER sweep.
#
# PURPOSE: map which (ctx_per_slot, np) cells the engine can actually SERVE on
# the 16 GB B50 with the ~11 GiB model body resident (-ngl 99), on the FLIPPED
# build (#90: lib f38354fdd13ecff1). KV allocation happens at server load, so
# load-success + health + a short concurrent mini-gen (decode-execution proof,
# the wedge-class lesson: alive != executing) = FEASIBLE; load failure with
# the server.log tail recorded = INFEASIBLE (honest; the product question is
# what the engine can serve).
#
# MECHANISM: adapted from the proven w4_w2_campaign.sh / w4_adopt_verify.sh
# (probe/classify/sibling/wedge-guard/batch-client). ZERO-CONFIG server env
# (both sparse knobs UNSET — the shipping default under test; FEP2=0 pinned).
#
# Arms: P0 preflight (np1@8k device-health) then cells in ASCENDING total-KV
# order (boundary discovery). Each cell: launch -> wait_health (wedge guard)
# -> mini-gen (512-tok prompt x np slots, n_predict=8) -> stop. Probe
# pre/post + class stamps + sibling stamps + env capture on EVERY cell.
#
# rc: 0 = sweep complete (all cells stamped) | 3 = deadline/partial (cells
# stamped UNTESTED — honest) | 4 = WEDGE-ABORT (device dead; NO unbind
# stacking — host-side QEMU power-cycle recommendation goes in the record).
#
# Detached: OUT=... setsid nohup ./w4ext_frontier.sh >frontier.log 2>&1 </dev/null &
# Env: OUT MODEL PORT CELLS WAIT_MINUTES HARD_STOP POLL_S QUIET_PROBE
set -uo pipefail
OUT="${OUT:-$HOME/arc-infer-w4-ext/OUT-frontier-1}"
TREE="$HOME/llama.cpp_mainline"
W4_BIN_OVERRIDE="${BIN_DIR:-}"            # setvars clobbers BIN_DIR — capture/reassign (proven trap)
BIN_DIR_DEFAULT="$TREE/build-sycl/bin"    # flipped build (#90); verified at lane start
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
PORT="${PORT:-8207}"
# label:np:ctx_slot  — ascending total-KV-token order (pre-registered in PREREG.md)
CELLS="${CELLS:-P0:1:8192 F32_2:2:32768 F64_2:2:65536 F32_4:4:32768 F140_1:1:143360 F96_2:2:98304 F32_8:8:32768 F64_4:4:65536 F140_2:2:143360 F96_4:4:98304 F32_16:16:32768 F64_8:8:65536 F140_4:4:143360 F96_8:8:98304 F140_8:8:143360}"
WAIT_MINUTES="${WAIT_MINUTES:-90}"        # sweep deadline -> remaining cells UNTESTED (rc=3)
HARD_STOP="${HARD_STOP:-$(date -u -d '2026-12-12T13:00:00Z' +%s)}"
POLL_S="${POLL_S:-120}"
QUIET_PROBE="${QUIET_PROBE:-6.2}"
MINI_PREDICT="${MINI_PREDICT:-8}"
BASE="$(dirname "$(readlink -f "$0")")"
CLIENT="$BASE/sparse_fa_batch_client.py"
MYPID=$$
DEADLINE=$(( $(date +%s) + WAIT_MINUTES * 60 ))
mkdir -p "$OUT"
# clean slate for knobs (the missing-export trap: export INSIDE the script)
unset GGML_SYCL_SPARSE_FA GGML_SYCL_SPARSE_FA_T GGML_SYCL_SPARSE_FA_DEBUG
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
# sibling mesh: bracket patterns per the dispatch brief; exclude own pid + own recorded server pids
sibling_check() {
    local mine; mine="$(cat "$OUT"/*/last.pid "$OUT"/last.pid 2>/dev/null | tr '\n' ',' | sed 's/,$//')"
    ps aux | grep -E "[i]matrix|[c]onvert_hf|[l]lama-|[s]parse_fa|[f]ep2_e2e|[f]ep2_knob|[k]nob_ab|[w]4_" | grep -v grep \
      | awk -v me="$MYPID" -v mine="$mine" 'BEGIN{if(mine!=""){split(mine,a,",");for(i in a)ex[a[i]]=1}} $2!=me && !($2 in ex) {print $2}' | tr '\n' ',' | sed 's/,$//'
}
LAST_PIDFILE=""
stop_pid() {
    local pid; pid="$(cat "$1" 2>/dev/null)"; [ -n "$pid" ] || return 0
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || return 0; sleep 1; done
    kill -9 "$pid" 2>/dev/null || true
}
# wedge guard (w4_adopt_verify.sh pattern): D-state + frozen log + never-healthy
# -> return 2 after ~120 frozen iterations. TIMEOUT-class wedge: do NOT stack
# unbind/bind (guest recovery futile — recorded in the skill); abort + recommend
# host-side QEMU power cycle in the record.
wait_health() {
    local t=${1:-900} pidf="$2" i=0
    local logf="${pidf%last.pid}server.log"
    local last_sz=-1 frozen=0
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
            if [ "$st" = "D" ] && [ "$sz" != "-1" ] && [ "$sz" = "$last_sz" ]; then
                frozen=$((frozen+1))
            else
                frozen=0
            fi
            last_sz="$sz"
            [ "$frozen" -ge 120 ] && return 2
        fi
        sleep 2; i=$((i+2))
    done
    return 1
}
start_server() { # <np> <ctxarg> <log> <outdir> — ZERO-CONFIG (knobs unset; FEP2=0 pinned)
    local np="$1" ctx="$2" lg="$3" outdir="$4"
    local pidf="$outdir/last.pid"
    env -u GGML_SYCL_SPARSE_FA -u GGML_SYCL_SPARSE_FA_T GGML_SYCL_FEP2=0 \
    "$BIN_DIR/llama-server" -m "$MODEL" -ngl 99 -fa on -c "$ctx" -np "$np" \
        --port "$PORT" --host 127.0.0.1 --no-webui > "$lg" 2>&1 < /dev/null &
    echo $! > "$pidf"
    LAST_PIDFILE="$pidf"
    sleep 3
    local pid; pid="$(cat "$pidf")"
    if [ -r "/proc/$pid/environ" ]; then
        tr '\0' '\n' < "/proc/$pid/environ" | grep -E "^GGML_SYCL_(SPARSE_FA|SPARSE_FA_T|SPARSE_FA_DEBUG|FEP2)" \
            | sed 's/=/=/' > "$outdir/$(basename "$lg" .log).env.txt" 2>/dev/null \
            || echo "env-capture-failed" > "$outdir/$(basename "$lg" .log).env.txt"
        # zero-config proof: SPARSE_FA/SPARSE_FA_T must be ABSENT from the captured env
        grep -q "^GGML_SYCL_SPARSE_FA=" "$outdir/$(basename "$lg" .log).env.txt" \
            && echo "WARN-MASTER-SET" >> "$outdir/$(basename "$lg" .log).env.txt"
    fi
    wait_health 900 "$pidf"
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
mini_agg() { # <summary.json> -> aggregate tps + first sha (leading-numeric safe)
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

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
BIN_DIR="${W4_BIN_OVERRIDE:-$BIN_DIR_DEFAULT}"

[ -f "$MODEL" ] || { log "FATAL: model missing: $MODEL"; exit 2; }
[ -f "$CLIENT" ] || { log "FATAL: client missing: $CLIENT"; exit 2; }

{
    echo "=== w4ext-frontier stamp host=$(hostname) date=$(date -u +%FT%TZ)"
    echo "tree_head=$(git -C "$TREE" rev-parse --short HEAD) branch=$(git -C "$TREE" branch --show-current) tree_dirty=$(git -C "$TREE" status --short | wc -l)"
    echo "server_sha=$(sha256sum "$BIN_DIR/llama-server" 2>/dev/null | cut -c1-16) bench_sha=$(sha256sum "$BIN_DIR/llama-bench" 2>/dev/null | cut -c1-16) lib_sha=$(sha256sum "$BIN_DIR/libggml-sycl.so" 2>/dev/null | cut -c1-16)"
    echo "model_sha=$(sha256sum "$MODEL" | cut -c1-16) port=$PORT"
    echo "cells=$CELLS mini_predict=$MINI_PREDICT deadline=$(date -u -d "@$DEADLINE" +%FT%TZ) hard_stop=$(date -u -d "@$HARD_STOP" +%FT%TZ)"
    echo "note=frontier sweep: KV alloc at load decides feasibility; zero-config server env; mini-gen proves decode execution"
    echo "siblings_at_start=[$(sibling_check)]"
} | tee "$OUT/stack.txt"

echo "label,np,ctx_slot,ctxarg,rc_load,rc_mini,rc_health,n_ctx_slot,probe_pre,probe_post,pre_class,post_class,sibling,wall_load_s,mini_agg_tps,mini_sha,verdict,fail_tail,envknobs" > "$OUT/frontier_index.csv"
trap '[ -n "${LAST_PIDFILE:-}" ] && stop_pid "$LAST_PIDFILE"' EXIT

run_cell() { # $1=label $2=np $3=ctx_slot $4=purpose
    local label="$1" np="$2" ctxs="$3" purpose="$4"
    local ctxarg=$(( np * ctxs ))
    local AD="$OUT/$label"; mkdir -p "$AD"
    if [ "$(date +%s)" -ge "$DEADLINE" ]; then
        log "DEADLINE reached before $label — stamping UNTESTED (honest partial)"
        echo "$label,$np,$ctxs,$ctxarg,UNTESTED,UNTESTED,UNTESTED,,,,,,,,$((0)),,UNTESTED,deadline,\"\",\"$(sibling_check | tr ',' ';')\"" >> "$OUT/frontier_index.csv"
        return 3
    fi
    if [ "$(date +%s)" -ge "$HARD_STOP" ]; then
        log "HARD-STOP reached before $label — stopping sweep (partial record)"
        touch "$OUT/HARD-STOP-$label"
        return 9
    fi
    local sib pre post t0 t1 lrc mrc ncs agg sha envk verdict tail
    sib="$(sibling_check)"
    log "CELL $label START ($purpose: -np $np -c $ctxarg [${ctxs}/slot]) sibling=[$sib]"
    pre="$(probe)"; echo "[$(date -u +%FT%TZ)] $label probe-pre=${pre}s class=$(classify "$pre")" >> "$OUT/probes.log"
    t0=$(date +%s)
    PF="$AD/prompt_mini.txt"; build_prompt 512 "$PF"
    start_server "$np" "$ctxarg" "$AD/server.log" "$AD"
    lrc=$?
    t1=$(date +%s)
    ncs="$(grep -oE 'n_ctx_slot = [0-9]+' "$AD/server.log" 2>/dev/null | head -1 | grep -oE '[0-9]+$')"
    mrc=NA; agg=""; sha=""
    if [ "$lrc" = 0 ]; then
        # mini-gen: prove concurrent decode EXECUTES at this geometry (wedge-class lesson)
        python3 "$CLIENT" --url "http://127.0.0.1:$PORT/completion" --prompt-file "$PF" \
            --n "$np" --n-predict "$MINI_PREDICT" --out-dir "$AD" --label mini \
            --timeout 600 > "$AD/mini_stdout.json" 2> "$AD/mini_stderr.txt"
        mrc=$?
        read -r agg sha < <(mini_agg "$AD/mini_summary.json" | tr '|' ' ')
    fi
    stop_pid "$AD/last.pid"
    post="$(probe)"; echo "[$(date -u +%FT%TZ)] $label probe-post=${post}s class=$(classify "$post")" >> "$OUT/probes.log"
    envk="$(tr '\n' ';' < "$AD/server.env.txt" 2>/dev/null | cut -c1-120)"
    if [ "$lrc" = 0 ] && [ "$mrc" = 0 ]; then
        verdict=FEASIBLE
    elif [ "$lrc" = 2 ] || [ "$lrc" = 1 ]; then
        verdict="INFEASIBLE(load rc=$lrc)"
    else
        verdict="DEGRADED(load ok, mini rc=$mrc)"
    fi
    tail="$(grep -iE 'error|failed|unable to allocate|out of memory|OOM' "$AD/server.log" 2>/dev/null | tail -2 | tr ',' ';' | tr '\n' '|' | cut -c1-200)"
    echo "$label,$np,$ctxs,$ctxarg,$lrc,$mrc,$lrc,${ncs:-NONE},$pre,$post,$(classify "$pre"),$(classify "$post"),$(echo "$sib" | tr ',' ';'),$((t1 - t0)),${agg:-NONE},${sha:-NONE},$verdict,\"$tail\",\"$envk\"" >> "$OUT/frontier_index.csv"
    log "CELL $label DONE rc_load=$lrc rc_mini=$mrc verdict=$verdict probes=$pre/$post wall=$((t1 - t0))s sibling=[$sib]"
    if [ "$lrc" = 2 ]; then
        log "WEDGE-SUSPECT at $label — D-state server + frozen log + never-healthy; aborting sweep (rc=4; NO unbind stacking — host-side QEMU power-cycle recommendation goes in the record)"
        touch "$OUT/WEDGE-ABORT-$label"
        exit 4
    fi
    return 0
}

log "W4-EXT frontier sweep start: cells=[$CELLS] deadline=$(date -u -d "@$DEADLINE" +%FT%TZ)"
RC=0
for spec in $CELLS; do
    IFS=: read -r label np ctxs <<< "$spec"
    run_cell "$label" "$np" "$ctxs" "frontier-feasibility"
    rc=$?
    if [ "$rc" = 3 ]; then RC=3; fi
    if [ "$rc" = 9 ]; then RC=3; log "HARD-STOP: partial sweep complete — stamping rc=3 (partial)"; break; fi
done
log "FRONTIER SWEEP COMPLETE rc=$RC (cells stamped in frontier_index.csv; UNTESTED = honest deadline partial)"
touch "$OUT/frontier.done"
echo "rc=$RC" > "$OUT/frontier.rc"
exit "$RC"
