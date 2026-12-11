#!/bin/bash
# w4_w0_census.sh — WI-0 census gate: T>1 op-budget split + selection-firing
# verification + concurrent-decode graph-class census (window-INDEPENDENT
# mechanism evidence; the pre-registered kill-switch BEFORE any kernel work).
#
# Phase A (graph census, SCHED_DEBUG=2): np1 (positive control) / np2 / np4
#   @ 8k/slot, n_predict=16. Counts: graph-dump node lines, TOP_K_MASK node
#   lines (selection firing at T>1 — WI-0a), FLASH_ATTN_EXT node lines,
#   dumps-per-arm (graph-class node count — WI-0c), [FA-SPARSE] lines
#   (firing fraction re-stamp), n_ctx_slot.
# Phase B (optime op-budget split): np2@8k / np4@8k / np2@32k / np4@32k,
#   GGML_SYCL_OPTIME=1, SPARSE_FA=0 (the DENSE T>1 budget being split),
#   n_predict=24. Serialized-drain scale (absolutes inflated ~1.2-2x
#   common-mode; RATIOS robust — the 2026-12-08 optime precedent).
#   Aggregated by w4_op_aggregate.py into indexer-GEMM / FA-KV / MoE classes.
#
# Census binaries: build-optime (stock + env-guarded optime patch; OPTIME
#   unset => documented no-op). build-sycl binaries are STALE vs b2f3b8b0d
#   (mtimes predate the commit) — recorded, not used.
#
# Detached: OUT=... setsid nohup ./w4_w0_census.sh >w0census.log 2>&1 </dev/null &
# Env overrides: OUT MODEL PORT N_PREDICT_A N_PREDICT_B CTX_SLOT BIN_DIR
set -uo pipefail
W="$HOME/arc-infer-w4"
OUT="${OUT:-$W/w0-census}"
# setvars trap (discovered live 2026-12-11): oneAPI setvars.sh EXPORTS
# BIN_DIR=bin64 — it clobbers the var AFTER the top-of-script read. Capture
# any override BEFORE setvars, reassign BIN_DIR after (see below).
W4_BIN_OVERRIDE="${BIN_DIR:-}"
TREE="$HOME/llama.cpp_mainline"
BIN_DIR_DEFAULT="$TREE/build-optime/bin"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
PORT="${PORT:-8201}"
N_PREDICT_A="${N_PREDICT_A:-16}"
N_PREDICT_B="${N_PREDICT_B:-24}"
CTX_SLOT="${CTX_SLOT:-8192}"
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
sibling_stamp() { # $1=label -> appends to $OUT/siblings.log ; prints yes/no
    local label="$1" procs
    procs="$(pgrep -af '[s]parse_fa|[k]nob_ab|[f]ep2_e2e|[f]ep2_knob|[s]ha256|[b]aseline_s|[n]ewera|[a]rch_gate|[r]emote_runner|[i]matrix' 2>/dev/null | grep -v w4_w0 | head -3)"
    local nsrv; nsrv="$(pgrep -c -f '[l]lama-server' 2>/dev/null)"; nsrv="${nsrv:-0}"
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
# start_census_server <nslots> <ctx_total> <logfile> <outdir> <extra env assignments...>
start_census_server() {
    local np="$1" ctx="$2" lg="$3" outdir="$4"; shift 4
    local pidf="$outdir/last.pid"
    env "$@" GGML_SYCL_FEP2=0 \
    "$BIN_DIR/llama-server" -m "$MODEL" -ngl 99 -fa on -c "$ctx" -np "$np" \
        --port "$PORT" --host 127.0.0.1 --no-webui \
        > "$lg" 2>&1 < /dev/null &
    echo $! > "$pidf"
    LAST_PIDFILE="$pidf"
    sleep 3
    local pid; pid="$(cat "$pidf")"
    if [ -r "/proc/$pid/environ" ]; then
        tr '\0' '\n' < "/proc/$pid/environ" | grep -E "^GGML_" \
            > "$outdir/$(basename "$lg" .log).env.txt" 2>/dev/null || echo "env-capture-failed" > "$outdir/$(basename "$lg" .log).env.txt"
    fi
    wait_health 480 "$pidf"
}
trap '[ -n "${LAST_PIDFILE:-}" ] && stop_pid "$LAST_PIDFILE"' EXIT

# build_prompt <target_tokens> <outfile>  (W1 pattern: 5.78 B/tok)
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

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
# reassign AFTER setvars (which clobbers BIN_DIR=bin64)
BIN_DIR="${W4_BIN_OVERRIDE:-$BIN_DIR_DEFAULT}"

log "WI-0 census start. BIN_DIR=$BIN_DIR model=$(basename "$MODEL") port=$PORT"
{
    echo "=== w4_w0_census stamp host=$(hostname) date=$(date -u +%FT%TZ)"
    echo "tree_head=$(git -C "$TREE" rev-parse HEAD) branch=$(git -C "$TREE" branch --show-current)"
    echo "tree_dirty=$(git -C "$TREE" status --short | head -5 | tr '\n' ';')"
    echo "server_sha=$(sha256sum "$BIN_DIR/llama-server" 2>/dev/null | cut -c1-16) model_sha=$(sha256sum "$MODEL" | cut -c1-16)"
    echo "kernel=$(uname -r) note=census binaries=build-optime (stock+optime no-op patch); build-sycl binaries STALE vs b2f3b8b0d (not used)"
} | tee "$OUT/stack.txt"

echo "label,phase,np,ctx_slot,n_predict,rc_load,rc_client,sched_node_lines,tok_mask_node_lines,fa_node_lines,dumps,fa_sparse_lines,n_ctx_slot,concurrency_ratio,probe_pre,probe_post,probes_class,sibling" > "$OUT/w0_index.csv"

# ---------------- Phase A: graph census (SCHED_DEBUG=2) ----------------
for np in 1 2 4; do
    label="A_np${np}_8k"
    cdir="$OUT/$label"; mkdir -p "$cdir"
    ctxarg=$((np * CTX_SLOT))
    PF="$cdir/prompt_8k.txt"; build_prompt "$((CTX_SLOT - 32))" "$PF"
    log "phase A: arm $label (-np $np -c $ctxarg SCHED_DEBUG=2 SPARSE_FA=1 DEBUG=1 -n $N_PREDICT_A)"
    sibling_stamp "$label-pre"
    pre="$(probe)"; echo "$(date -u +%FT%TZ) $label probe-pre=${pre}s class=$(classify "$pre")" >> "$OUT/probes.log"
    start_census_server "$np" "$ctxarg" "$cdir/server.log" "$cdir" \
        GGML_SCHED_DEBUG=2 GGML_SYCL_SPARSE_FA=1 GGML_SYCL_SPARSE_FA_DEBUG=1
    lrc=$?
    python3 "$CLIENT" --url "http://127.0.0.1:$PORT/completion" --prompt-file "$PF" \
        --n "$np" --n-predict "$N_PREDICT_A" --out-dir "$cdir" --label "$label" --timeout 1800 \
        > "$cdir/client_stdout.json" 2> "$cdir/client_stderr.txt"
    crc=$?
    stop_pid "$cdir/last.pid"
    post="$(probe)"; echo "$(date -u +%FT%TZ) $label probe-post=${post}s class=$(classify "$post")" >> "$OUT/probes.log"
    sib="$(sibling_stamp "$label-post")"
    sl="$cdir/server.log"
    node_lines=$(grep -c "node #" "$sl" 2>/dev/null); node_lines="${node_lines:-0}"
    tkm_lines=$(grep -c "TOP_K_MASK" "$sl" 2>/dev/null); tkm_lines="${tkm_lines:-0}"
    fa_lines=$(grep -c "FLASH_ATTN_EXT" "$sl" 2>/dev/null); fa_lines="${fa_lines:-0}"
    dumps=$(awk '$1=="node" && $2=="#" && $3=="0"' "$sl" 2>/dev/null | wc -l); dumps="${dumps:-0}"
    fasparse=$(grep -c "\[FA-SPARSE\]" "$sl" 2>/dev/null); fasparse="${fasparse:-0}"
    ncs="$(grep -oE "n_ctx_slot = [0-9]+" "$sl" 2>/dev/null | head -1 | grep -oE "[0-9]+$")"
    ratio="$(python3 -c "import json;print(json.load(open('$cdir/${label}_summary.json'))['concurrency_ratio'])" 2>/dev/null || echo NA)"
    echo "$label,A,$np,$CTX_SLOT,$N_PREDICT_A,$lrc,$crc,$node_lines,$tkm_lines,$fa_lines,$dumps,$fasparse,${ncs:-NONE},$ratio,$pre,$post,$(classify "$pre")/$(classify "$post"),$sib" >> "$OUT/w0_index.csv"
    log "phase A: $label DONE node_lines=$node_lines tkm=$tkm_lines fa=$fa_lines dumps=$dumps fa_sparse=$fasparse n_ctx_slot=${ncs:-NONE} ratio=$ratio probes=$pre/$post"
done

# ---------------- Phase B: optime op-budget split ----------------
for cell in "2 8192" "4 8192" "2 32768" "4 32768"; do
    set -- $cell
    np="$1"; ctxslot="$2"
    label="B_np${np}_${ctxslot}"
    cdir="$OUT/$label"; mkdir -p "$cdir"
    ctxarg=$((np * ctxslot))
    PF="$cdir/prompt_ctx.txt"; build_prompt "$((ctxslot - 32))" "$PF"
    log "phase B: arm $label (-np $np -c $ctxarg OPTIME=1 SPARSE_FA=0 -n $N_PREDICT_B) — serialized-drain scale"
    sibling_stamp "$label-pre"
    pre="$(probe)"; echo "$(date -u +%FT%TZ) $label probe-pre=${pre}s class=$(classify "$pre")" >> "$OUT/probes.log"
    start_census_server "$np" "$ctxarg" "$cdir/server.log" "$cdir" \
        GGML_SYCL_OPTIME=1 GGML_SYCL_SPARSE_FA=0
    lrc=$?
    python3 "$CLIENT" --url "http://127.0.0.1:$PORT/completion" --prompt-file "$PF" \
        --n "$np" --n-predict "$N_PREDICT_B" --out-dir "$cdir" --label "$label" --timeout 3600 \
        > "$cdir/client_stdout.json" 2> "$cdir/client_stderr.txt"
    crc=$?
    stop_pid "$cdir/last.pid"
    post="$(probe)"; echo "$(date -u +%FT%TZ) $label probe-post=${post}s class=$(classify "$post")" >> "$OUT/probes.log"
    sib="$(sibling_stamp "$label-post")"
    opt="$(grep -c "\[SYCL\]\[OPTIME\]" "$cdir/server.log" 2>/dev/null)"; opt="${opt:-0}"
    ncs="$(grep -oE "n_ctx_slot = [0-9]+" "$cdir/server.log" 2>/dev/null | head -1 | grep -oE "[0-9]+$")"
    ratio="$(python3 -c "import json;print(json.load(open('$cdir/${label}_summary.json'))['concurrency_ratio'])" 2>/dev/null || echo NA)"
    echo "$label,B,$np,$ctxslot,$N_PREDICT_B,$lrc,$crc,optime_lines=$opt,n_ctx_slot=${ncs:-NONE},ratio=$ratio,probes=$pre/$post,sib=$sib" >> "$OUT/w0_index.csv"
    log "phase B: $label DONE optime_lines=$opt n_ctx_slot=${ncs:-NONE} ratio=$ratio probes=$pre/$post"
    # aggregate this arm immediately (evidence stays with the arm dir)
    python3 "$BASE/w4_op_aggregate.py" "$cdir" "$np" "$cdir/server.log" > "$cdir/aggregate.txt" 2>&1 || true
    log "phase B: $label aggregated -> $cdir/aggregate.txt"
done

log "WI-0 CENSUS COMPLETE (verdict computed off-tree from w0_index.csv + aggregate.txt)"
touch "$OUT/w0_census.done"