#!/bin/bash
# w4_w12_session.sh — WI-1 (ceiling) + WI-2(a) (firing census) + WI-2(b)
# (in-graph optime A/B) session. Runs AFTER the W4 build exists.
#
# Phase 1 — WI-2(a) firing census (W4 build, DEBUG=1, OPTIME unset):
#   np2@8k short arm; expect [FA-SPARSE] ns=2 lines on EVERY concurrent decode
#   step x 10 QSA layers (the H1-BULK-INERT inverse: 3-6% -> ~100%) + finite
#   per stream in [~2048,2051] + no OVERFLOW. Also stamps the ns=1 solo-tail
#   line format unchanged (backward compat).
# Phase 2 — WI-2(b)/WI-1 in-graph optime A/B (W4+optime build, OPTIME=1):
#   per cell (np2@8k np4@8k np2@32k np4@32k): W4 arm (SPARSE_FA=1 T=1).
#   The DENSE baseline arms come from the WI-0 phase-B run (same instrument,
#   SPARSE_FA=0 code path is bit-identical stock — recorded equivalence
#   argument + one dense cross-check arm on the W4 build per 8k cell).
#   FA_KV-class per-step time dense-vs-gathered IN THE REAL GRAPH = the
#   inversion check (the F-EP2 phase: the gathered path must win IN-GRAPH).
#   WI-1 framing: the same numbers are the CEILING (never a product number —
#   the E2E verdict is WI-2(c) only).
#
# Serialized-drain scale: absolutes inflated ~1.2-2x common-mode; RATIOS/
# deltas across arms are the robust claim (the 2026-12-08 optime precedent).
#
# Detached: OUT=... setsid nohup ./w4_w12_session.sh >w12session.log 2>&1 </dev/null &
set -uo pipefail
OUT="${OUT:-$HOME/arc-infer-w4/w12-session}"
TREE="$HOME/llama.cpp_mainline"
# setvars trap: capture/reassign (oneAPI setvars exports BIN_DIR=bin64)
W4_BINW4_OVERRIDE="${BIN_W4:-}"
W4_BINOPT_OVERRIDE="${BIN_OPT:-}"
BIN_W4_DEFAULT="$TREE/build-sycl/bin"        # W4 build (knob, no optime)
BIN_OPT_DEFAULT="$TREE/build-optime/bin"    # W4+optime build (OPTIME=1 arms)
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
PORT="${PORT:-8203}"
N_PREDICT_CENSUS="${N_PREDICT_CENSUS:-16}"
N_PREDICT_OPT="${N_PREDICT_OPT:-20}"
CELLS="${CELLS:-np2_8k np4_8k np2_32k np4_32k}"
CROSSCHECK="${CROSSCHECK:-1}"                   # dense arm on the W4+optime build per 8k cell
BASE="$(dirname "$(readlink -f "$0")")"
CLIENT="$BASE/sparse_fa_batch_client.py"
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
sibling_stamp() {
    local label="$1" procs nsrv
    procs="$(pgrep -af '[s]parse_fa|[k]nob_ab|[f]ep2_e2e|[f]ep2_knob|[s]ha256|[b]aseline_s|[n]ewera|[a]rch_gate|[r]emote_runner|[i]matrix|[w]4_w2_campaign' 2>/dev/null | grep -v "w4_w12_session" | head -3)"
    nsrv="$(pgrep -c -f '[l]lama-server' 2>/dev/null)"; nsrv="${nsrv:-0}"
    local active=no
    [ -n "$procs" ] && active=yes
    echo "$(date -u +%FT%TZ) $label sibling=$active other_procs='${procs}' llama_server_count=$nsrv" >> "$OUT/siblings.log"
    echo "$active"
}
LAST_PIDFILE=""
stop_pid() {
    local pid; pid="$(cat "$1" 2>/dev/null)"; [ -n "$pid" ] || return 0
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || return 0; sleep 1; done
    kill -9 "$pid" 2>/dev/null || true
}
wait_health() {
    local t=${1:-480} pidf="$2" i=0
    while [ "$i" -lt "$t" ]; do
        if curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q 200; then
            return 0
        fi
        local pid; pid="$(cat "$pidf" 2>/dev/null)"
        if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then return 1; fi
        sleep 2; i=$((i+2))
    done
    return 1
}
start_sess_server() { # <bin_dir> <np> <ctx> <log> <outdir> <sparse> <t> <debug> <optime>
    local bindir="$1" np="$2" ctx="$3" lg="$4" outdir="$5" sp="$6" tg="$7" dbg="$8" ot="$9"
    local pidf="$outdir/last.pid"
    env GGML_SYCL_SPARSE_FA="$sp" GGML_SYCL_SPARSE_FA_T="$tg" GGML_SYCL_SPARSE_FA_DEBUG="$dbg" \
        GGML_SYCL_OPTIME="$ot" GGML_SYCL_FEP2=0 \
    "$bindir/llama-server" -m "$MODEL" -ngl 99 -fa on -c "$ctx" -np "$np" \
        --port "$PORT" --host 127.0.0.1 --no-webui \
        > "$lg" 2>&1 < /dev/null &
    echo $! > "$pidf"
    LAST_PIDFILE="$pidf"
    sleep 3
    wait_health 480 "$pidf"
}
trap '[ -n "${LAST_PIDFILE:-}" ] && stop_pid "$LAST_PIDFILE"' EXIT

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
cell_np()   { echo "$1" | cut -d_ -f1 | sed 's/np//'; }
cell_ctx()  { case "$1" in *8k) echo 8192;; *32k) echo 32768;; *) echo 0;; esac; }

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
BIN_W4="${W4_BINW4_OVERRIDE:-$BIN_W4_DEFAULT}"   # reassign AFTER setvars
BIN_OPT="${W4_BINOPT_OVERRIDE:-$BIN_OPT_DEFAULT}"

log "W4 WI-1/WI-2 session start. BIN_W4=$BIN_W4 BIN_OPT=$BIN_OPT cells=$CELLS"
{
    echo "=== w4_w12 stamp host=$(hostname) date=$(date -u +%FT%TZ)"
    echo "tree_head=$(git -C "$TREE" rev-parse HEAD) branch=$(git -C "$TREE" branch --show-current)"
    echo "tree_dirty=$(git -C "$TREE" status --short | head -8 | tr '\n' ';')"
    echo "w4_server_sha=$(sha256sum "$BIN_W4/llama-server" 2>/dev/null | cut -c1-16) opt_server_sha=$(sha256sum "$BIN_OPT/llama-server" 2>/dev/null | cut -c1-16)"
    echo "w4_lib_sha=$(sha256sum "$BIN_W4/libggml-sycl.so.1.2.0" 2>/dev/null | cut -c1-16) opt_lib_sha=$(sha256sum "$BIN_OPT/libggml-sycl.so.1.2.0" 2>/dev/null | cut -c1-16)"
    echo "model_sha=$(sha256sum "$MODEL" | cut -c1-16) n_predict_census=$N_PREDICT_CENSUS n_predict_opt=$N_PREDICT_OPT"
} | tee "$OUT/stack.txt"

# ---- Phase 1: WI-2(a) firing census ----
C="$OUT/firing_census_np2_8k"; mkdir -p "$C"
PF="$C/prompt.txt"; build_prompt "$((8192 - 32))" "$PF"
log "phase 1: WI-2(a) firing census np2@8k (W4 build, DEBUG=1, -n $N_PREDICT_CENSUS)"
sibling_stamp "census-pre"
pre="$(probe)"; echo "[$(date -u +%FT%TZ)] census probe-pre=${pre}s class=$(classify "$pre")" >> "$OUT/probes.log"
start_sess_server "$BIN_W4" 2 "$((2 * 8192))" "$C/server.log" "$C" 1 1 1 0
lrc=$?
python3 "$CLIENT" --url "http://127.0.0.1:$PORT/completion" --prompt-file "$PF" \
    --n 2 --n-predict "$N_PREDICT_CENSUS" --out-dir "$C" --label firing_census --timeout 1800 \
    > "$C/client_stdout.json" 2>"$C/client_stderr.txt"
crc=$?
stop_pid "$C/last.pid"
post="$(probe)"; echo "[$(date -u +%FT%TZ)] census probe-post=${post}s class=$(classify "$post")" >> "$OUT/probes.log"
sibling_stamp "census-post"
ns_lines="$(grep -c "FA-SPARSE.*ns=" "$C/server.log" 2>/dev/null)"; ns_lines="${ns_lines:-0}"
ns1_lines="$(grep -c "FA-SPARSE" "$C/server.log" 2>/dev/null)"; ns1_lines="${ns1_lines:-0}"
ovf="$(grep -c "OVERFLOW\|_ovf=" "$C/server.log" 2>/dev/null)"; ovf="${ovf:-0}"
{
    echo "=== WI-2(a) firing census summary"
    echo "fa_sparse_total_lines=$ns1_lines (incl. ns=1 solo-tail)"
    echo "fa_sparse_ns_lines=$ns_lines (multi-stream W4 firings)"
    echo "overflow_events=$ovf"
    echo "expect: ns= lines ~= 10 QSA layers x every concurrent decode step (the H1-BULK-INERT inverse);"
    echo "        finite per stream in [~2048,2051]; no OVERFLOW; ns=1 solo-tail format unchanged."
    grep "FA-SPARSE" "$C/server.log" 2>/dev/null | head -40
    echo "..."
    grep "FA-SPARSE" "$C/server.log" 2>/dev/null | tail -10
} > "$C/firing_summary.txt" 2>&1
log "phase 1 DONE: ns_lines=$ns_lines total=$ns1_lines ovf=$ovf -> $C/firing_summary.txt"

# ---- Phase 2: WI-2(b)/WI-1 in-graph optime A/B (W4 arms + dense cross-check) ----
echo "cell,arm,np,ctx_slot,n_predict,rc_load,rc_client,probe_pre,probe_post,pre_class,post_class,sibling,optime_lines" > "$OUT/opt_index.csv"
for cellname in $CELLS; do
    np="$(cell_np "$cellname")"; ctxs="$(cell_ctx "$cellname")"
    ctxarg=$((np * ctxs))
    label="opt_${cellname}_w4"
    AD="$OUT/$label"; mkdir -p "$AD"
    PF="$AD/prompt.txt"; build_prompt "$((ctxs - 32))" "$PF"
    log "phase 2: arm $label (W4+optime, SPARSE_FA=1 T=1, -n $N_PREDICT_OPT) — serialized-drain scale"
    sibling_stamp "$label-pre"
    pre="$(probe)"; echo "[$(date -u +%FT%TZ)] $label probe-pre=${pre}s class=$(classify "$pre")" >> "$OUT/probes.log"
    start_sess_server "$BIN_OPT" "$np" "$ctxarg" "$AD/server.log" "$AD" 1 1 0 1
    lrc=$?
    python3 "$CLIENT" --url "http://127.0.0.1:$PORT/completion" --prompt-file "$PF" \
        --n "$np" --n-predict "$N_PREDICT_OPT" --out-dir "$AD" --label "$label" --timeout 3600 \
        > "$AD/client_stdout.json" 2>"$AD/client_stderr.txt"
    crc=$?
    stop_pid "$AD/last.pid"
    post="$(probe)"; echo "[$(date -u +%FT%TZ)] $label probe-post=${post}s class=$(classify "$post")" >> "$OUT/probes.log"
    sib="$(sibling_stamp "$label-post")"
    opt="$(grep -c "\[SYCL\]\[OPTIME\]" "$AD/server.log" 2>/dev/null)"; opt="${opt:-0}"
    echo "$cellname,w4,$np,$ctxs,$N_PREDICT_OPT,$lrc,$crc,$pre,$post,$(classify "$pre"),$(classify "$post"),$sib,$opt" >> "$OUT/opt_index.csv"
    log "phase 2: $label DONE optime_lines=$opt probes=$pre/$post"
    python3 "$BASE/w4_op_aggregate.py" "$AD" "$np" "$AD/server.log" > "$AD/aggregate.txt" 2>&1 || true
    # dense cross-check on the W4+optime build (8k cells only — equivalence spot-check)
    if [ "$CROSSCHECK" = 1 ] && [ "$ctxs" = 8192 ]; then
        clabel="opt_${cellname}_dense_xcheck"
        CD2="$OUT/$clabel"; mkdir -p "$CD2"
        PF2="$CD2/prompt.txt"; build_prompt "$((ctxs - 32))" "$PF2"
        log "phase 2: cross-check arm $clabel (W4+optime build, SPARSE_FA=0 — dense baseline equivalence)"
        sibling_stamp "$clabel-pre"
        pre="$(probe)"
        start_sess_server "$BIN_OPT" "$np" "$ctxarg" "$CD2/server.log" "$CD2" 0 0 0 1
        lrc=$?
        python3 "$CLIENT" --url "http://127.0.0.1:$PORT/completion" --prompt-file "$PF2" \
            --n "$np" --n-predict "$N_PREDICT_OPT" --out-dir "$CD2" --label "$clabel" --timeout 3600 \
            > "$CD2/client_stdout.json" 2>"$CD2/client_stderr.txt"
        crc=$?
        stop_pid "$CD2/last.pid"
        post="$(probe)"
        sib="$(sibling_stamp "$clabel-post")"
        opt="$(grep -c "\[SYCL\]\[OPTIME\]" "$CD2/server.log" 2>/dev/null)"; opt="${opt:-0}"
        echo "$cellname,dense_xcheck,$np,$ctxs,$N_PREDICT_OPT,$lrc,$crc,$pre,$post,$(classify "$pre"),$(classify "$post"),$sib,$opt" >> "$OUT/opt_index.csv"
        log "phase 2: $clabel DONE optime_lines=$opt"
        python3 "$BASE/w4_op_aggregate.py" "$CD2" "$np" "$CD2/server.log" > "$CD2/aggregate.txt" 2>&1 || true
    fi
done

log "WI-1/WI-2 session COMPLETE — verdicts computed off-tree (aggregate.txt per arm + opt_index.csv)"
touch "$OUT/w12_session.done"