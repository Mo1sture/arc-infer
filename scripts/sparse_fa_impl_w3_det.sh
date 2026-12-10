#!/bin/bash
# sparse_fa_impl_w3_det.sh — determinism probe sessions (W3 gate + the
# determinism-lottery discipline, quiet-campaign §6.7).
#
# For a given build state and config: N_server server sessions × C completions
# each, fixed prompt (parity_prompt.txt, 7631 tok > 5120 => the sparse path
# ENGAGES at decode), greedy temp=0 seed=1234 n_predict=64 return_tokens:true.
# Records the token-sha of every completion + the cross-completion identity
# verdict. "Sessions" = separate server launches (inter-session determinism);
# completions within a session add cache_prompt=false re-decodes
# (intra-session determinism). n_samples = N_server × C >= 3 per the brief's
# W3 gate (n>=2-3 repeated sessions per build state).
#
# Usage: sparse_fa_impl_w3_det.sh <state_label> <gate:0|1> [sessions] [completions]
#   state_label: e.g. pre-w3 / final — stamps the tree head + lib sha
# Env: OUT (default ~/arc-infer-sparsefa/w3det)
set -uo pipefail
W="$HOME/arc-infer-sparsefa"
OUT="${OUT:-$W/w3det}"
TREE="$HOME/llama.cpp_mainline"
BIN="$TREE/build-sycl/bin"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
PROMPT="$W/parity_prompt.txt"
STATE="${1:?usage: sparse_fa_impl_w3_det.sh <state_label> <gate:0|1> [sessions] [completions]}"
GATE="${2:?gate 0|1}"
NSESS="${3:-2}"
NCOMP="${4:-2}"
PORT="${PORT:-8199}"
TAG="${STATE}_gate${GATE}"
OUT="$OUT/$TAG"
mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

{
    echo "=== w3_det stamp state=$STATE gate=$GATE date=$(date -u +%FT%TZ)"
    echo "tree_head=$(git -C "$TREE" rev-parse HEAD) branch=$(git -C "$TREE" branch --show-current)"
    echo "lib_sha=$(sha256sum "$BIN/libggml-sycl.so.1.2.0" | cut -c1-16) server_sha=$(sha256sum "$BIN/llama-server" | cut -c1-16)"
    echo "prompt_sha=$(sha256sum "$PROMPT" | cut -c1-16) sessions=$NSESS completions_per_session=$NCOMP"
    echo "protocol: MTP-off (no --spec-type), -fa on, greedy temp=0 seed=1234 n_predict=64 return_tokens:true cache_prompt=false"
} | tee "$OUT/stack.txt"

python3 - "$PROMPT" "$OUT/body.json" <<'EOF'
import json, sys
prompt = open(sys.argv[1], errors="replace").read()
json.dump({"prompt": prompt, "n_predict": 64, "temperature": 0, "seed": 1234,
           "cache_prompt": False, "return_tokens": True}, open(sys.argv[2], "w"))
EOF

stop_pid() {
    local pid; pid="$(cat "$1" 2>/dev/null)"; [ -n "$pid" ] || return 0
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 15); do kill -0 "$pid" 2>/dev/null || return 0; sleep 1; done
    kill -9 "$pid" 2>/dev/null || true
}
trap 'stop_pid "$OUT/session.pid"' EXIT

wait_health() {
    local t=${1:-480} i=0
    while [ "$i" -lt "$t" ]; do
        if curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q 200; then
            return 0
        fi
        local pid; pid="$(cat "$OUT/session.pid" 2>/dev/null)"
        if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then return 1; fi
        sleep 2; i=$((i+2))
    done
    return 1
}

echo "session,completion,tokens_sha,n_tokens,rc" > "$OUT/samples.csv"
for s in $(seq 1 "$NSESS"); do
    log "session $s start (SPARSE_FA=$GATE)"
    GGML_SYCL_SPARSE_FA=$GATE "$BIN/llama-server" -m "$MODEL" -ngl 99 -fa on \
        -c 16384 --port "$PORT" --host 127.0.0.1 --no-webui \
        > "$OUT/server_s$s.log" 2>&1 < /dev/null &
    echo $! > "$OUT/session.pid"
    tr '\0' '\n' < "/proc/$(cat "$OUT/session.pid")/environ" 2>/dev/null | grep -E "^GGML_SYCL_SPARSE_FA" > "$OUT/session_s$s.env.txt" || echo "env-capture-failed" > "$OUT/session_s$s.env.txt"
    if ! wait_health 480; then
        log "session $s UNHEALTHY"
        echo "$s,all,SERVER-UNHEALTHY,,1" >> "$OUT/samples.csv"
        stop_pid "$OUT/session.pid"
        continue
    fi
    for c in $(seq 1 "$NCOMP"); do
        timeout 300 curl -s "http://127.0.0.1:$PORT/completion" \
            -H "Content-Type: application/json" -d @"$OUT/body.json" \
            > "$OUT/completion_s${s}_c$c.json" 2>/dev/null
        rc=$?
        sha=$(python3 -c "
import json, hashlib
try:
    j = json.load(open('$OUT/completion_s${s}_c$c.json'))
    t = j.get('tokens')
    print(hashlib.sha256(json.dumps(t).encode()).hexdigest()[:16] if t else 'NO-TOKENS', len(t) if t else 0)
except Exception:
    print('LOAD-FAIL', 0)")
        echo "$s,$c,${sha%% *},$(echo "$sha" | awk '{print $2}'),$rc" >> "$OUT/samples.csv"
        log "session $s completion $c sha=$(echo "$sha" | awk '{print $1}')"
    done
    stop_pid "$OUT/session.pid"
done

python3 - "$OUT" <<'EOF' | tee "$OUT/verdict.txt"
import csv, sys, os
out = sys.argv[1]
shas = []
with open(os.path.join(out, "samples.csv")) as f:
    for r in csv.DictReader(f):
        if r["tokens_sha"] and not r["tokens_sha"].startswith(("SERVER", "LOAD")):
            shas.append(r["tokens_sha"])
n = len(shas)
uniq = len(set(shas))
print(f"samples={n} unique_token_shas={uniq}")
if n == 0:
    print("VERDICT: NO-DATA")
elif uniq == 1:
    print(f"VERDICT: DETERMINISTIC ({n}/{n} identical)")
else:
    print(f"VERDICT: DIVERGED ({uniq} distinct shas over {n} samples)")
EOF
log "W3-DET[$TAG] COMPLETE: $(tail -1 "$OUT/verdict.txt")"
touch "$OUT/w3_det.done"
