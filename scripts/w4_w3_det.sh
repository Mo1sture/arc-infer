#!/bin/bash
# w4_w3_det.sh — WI-3 determinism + contract session (W4 build).
#
# (a) tokens_sha SAME-CONFIG REPETITION IDENTITY (on-vs-on): 2-3 sessions of
#     the same W4-ON config (np1@8k, n_predict=64) — identical tokens_sha
#     across sessions is the contract (the determinism-lottery discipline,
#     results/2026-12-09-quiet-campaign §6.7: never close on one run).
# (b) on-vs-off match rate: the OFF session's tokens_sha vs the ON sessions'
#     — REPORTED with the W1 §3.5 near-tie caveat (token-level parity is a
#     noisy gate once the path fires on every step; the reliable gates are
#     structural firing + same-config identity).
# (c) ns=1 backward-compat: the OFF arm (ns=1 path fires in solo tails) —
#     its tokens_sha + the a1/a2-style repetition identity; cross-lane check
#     against the serving lane's recorded OFF-arm shas is done off-tree.
#
# Detached: OUT=... setsid nohup ./w4_w3_det.sh >w3det.log 2>&1 </dev/null &
set -uo pipefail
OUT="${OUT:-$HOME/arc-infer-w4/w3-det}"
TREE="$HOME/llama.cpp_mainline"
# setvars trap: capture/reassign (oneAPI setvars exports BIN_DIR=bin64; BIN safety-captured too)
W4_BIN_OVERRIDE="${BIN:-}"
BIN_DEFAULT="$TREE/build-sycl/bin"          # W4 build
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
PORT="${PORT:-8204}"
N_PREDICT="${N_PREDICT:-64}"
NP="${NP:-2}"                          # concurrent slots (the W4 path fires on CONCURRENT steps — np1 would never exercise it)
SESSIONS_ON="${SESSIONS_ON:-2}"              # >= 2 for the identity contract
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
start_det_server() { # <np> <ctx> <log> <outdir> <sparse> <t> <debug>
    local np="$1" ctx="$2" lg="$3" outdir="$4" sp="$5" tg="$6" dbg="$7"
    local pidf="$outdir/last.pid"
    env GGML_SYCL_SPARSE_FA="$sp" GGML_SYCL_SPARSE_FA_T="$tg" GGML_SYCL_SPARSE_FA_DEBUG="$dbg" GGML_SYCL_FEP2=0 \
    "$BIN/llama-server" -m "$MODEL" -ngl 99 -fa on -c "$ctx" -np "$np" \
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

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
BIN="${W4_BIN_OVERRIDE:-$BIN_DEFAULT}"   # reassign AFTER setvars

log "WI-3 determinism session start (W4 build sha=$(sha256sum "$BIN/llama-server" 2>/dev/null | cut -c1-16))"
{
    echo "=== w4_w3_det stamp host=$(hostname) date=$(date -u +%FT%TZ)"
    echo "tree_head=$(git -C "$TREE" rev-parse HEAD)"
    echo "server_sha=$(sha256sum "$BIN/llama-server" 2>/dev/null | cut -c1-16) model_sha=$(sha256sum "$MODEL" | cut -c1-16)"
    echo "sessions_on=$SESSIONS_ON n_predict=$N_PREDICT config=np1@8k temp=0"
} | tee "$OUT/stack.txt"

PF="$OUT/prompt_8k.txt"; build_prompt "$((8192 - 32))" "$PF"
echo "session,gate,tgate,debug,rc_load,rc_client,probe_pre,probe_post,pre_class,post_class,tokens_sha,tokens_sha_all_slots" > "$OUT/det_index.csv"

run_session() { # $1=label $2=sparse $3=t $4=debug
    local label="$1" sp="$2" tg="$3" dbg="$4"
    local SD="$OUT/$label"; mkdir -p "$SD"
    log "session $label (SPARSE_FA=$sp T=$tg DEBUG=$dbg -np $NP -n $N_PREDICT)"
    pre="$(probe)"
    start_det_server "$NP" "$((NP * 8192))" "$SD/server.log" "$SD" "$sp" "$tg" "$dbg"
    lrc=$?
    python3 "$CLIENT" --url "http://127.0.0.1:$PORT/completion" --prompt-file "$PF" \
        --n "$NP" --n-predict "$N_PREDICT" --out-dir "$SD" --label "$label" --timeout 1800 \
        > "$SD/client_stdout.json" 2>"$SD/client_stderr.txt"
    crc=$?
    stop_pid "$SD/last.pid"
    post="$(probe)"
    sha="$(python3 -c "
import json
try:
    s = json.load(open('$SD/${label}_summary.json'))
    shas = [r.get('tokens_sha','') for r in s.get('per_slot',[]) if r.get('tokens_sha')]
    print(shas[0] if shas else '')
except Exception:
    print('')")"
    sha_all="$(python3 -c "
import json
try:
    s = json.load(open('$SD/${label}_summary.json'))
    print(','.join(sorted(set(r.get('tokens_sha','') for r in s.get('per_slot',[]) if r.get('tokens_sha')))))
except Exception:
    print('')")"
    echo "$label,$sp,$tg,$dbg,$lrc,$crc,$pre,$post,$(classify "$pre"),$(classify "$post"),$sha,$sha_all" >> "$OUT/det_index.csv"
    # DEBUG=1 ON sessions also capture the [FA-SPARSE] firing lines (structural evidence)
    if [ "$dbg" = 1 ]; then
        grep "FA-SPARSE" "$SD/server.log" 2>/dev/null | head -20 > "$SD/fa_sparse_excerpt.txt" || true
    fi
    log "session $label done sha=${sha:-PARSE-FAIL} probes=$pre/$post"
}

# ON sessions (same config, repeated — the identity contract)
i=1
while [ "$i" -le "$SESSIONS_ON" ]; do
    run_session "on_s$i" 1 1 1
    i=$((i + 1))
done
# OFF session (ns=1 path + baseline shas; DEBUG=1 for the ns=1 format check)
run_session "off_s1" 0 0 1

log "WI-3 session arms complete — identity/match-rate computed off-tree from det_index.csv"
touch "$OUT/w3_det.done"