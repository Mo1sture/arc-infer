#!/bin/bash
# w4rem_np8probe.sh — W4-REMAINING lane: the np8 long-census probe on THIS
# lane's base (snapshot bin + fusion pins =0), resolving the short-census
# trickle artifact at np8 (the #91 OUT-np8probe-1 precedent on the pre-fusion base).
# Diffs vs w4ext_np8probe.sh: BIN_DIR=snapshot, fusion pins + LD_LIBRARY_PATH,
# OUT default, HARD_STOP default. Census logic unchanged.
#
# The campaign's cen_treat (n_predict=16) showed 0 ns=8 census lines while
# partial batches ns=2..6 fired (slot-trickle hypothesis: the batch ramps
# 2->6 and the short census ends before 7-8 slots overlap). This probe runs
# n_predict=64 (4x the decode window per slot -> full overlap far more
# likely) + per-step timing to observe whether (1,8) steps ever form.
#
# ZERO-CONFIG server (the shipping default under test), DEBUG=1 census,
# n_predict=64, np8@8k. Probe pre/post + sibling stamp + wedge guard
# (the standing mechanism). Separate OUT dir (cited, never clobbered).
#
# rc: 0 = probe ran | 2 = load/preflight failure | 4 = WEDGE-ABORT.
set -uo pipefail
OUT="${OUT:-$HOME/arc-infer-w4-rem/OUT-np8probe-1}"
TREE="$HOME/llama.cpp_mainline"
W4_BIN_OVERRIDE="${BIN_DIR:-}"
BIN_DIR_DEFAULT="$HOME/arc-infer-w4-rem/bin"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
PORT="${PORT:-8209}"
NP="${NP:-8}"; CTXS="${CTXS:-8192}"; PRED="${PRED:-64}"
HARD_STOP="${HARD_STOP:-$(date -u -d '2026-12-13T04:30:00Z' +%s)}"
BASE="$(dirname "$(readlink -f "$0")")"
CLIENT="$BASE/sparse_fa_batch_client.py"
MYPID=$$
mkdir -p "$OUT"
unset GGML_SYCL_SPARSE_FA GGML_SYCL_SPARSE_FA_T GGML_SYCL_SPARSE_FA_DEBUG
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
classify() { awk -v v="$1" 'BEGIN{if (v+0<=6.2) print "QUIET"; else if (v+0<=8.7) print "MARGINAL"; else if (v+0<=13.0) print "DEGRADED"; else print "CONTENDED"}'; }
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
wait_health() {
    local t=${1:-900} pidf="$2" i=0
    local logf="${pidf%last.pid}server.log"
    local last_sz=-1 frozen=0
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
BIN_DIR="${W4_BIN_OVERRIDE:-$BIN_DIR_DEFAULT}"
if [ "$(date +%s)" -ge "$HARD_STOP" ]; then log "HARD-STOP — probe not run"; exit 3; fi
{
    echo "=== w4ext-np8probe stamp host=$(hostname) date=$(date -u +%FT%TZ)"
    echo "lib_sha=$(sha256sum "$BIN_DIR/libggml-sycl.so" 2>/dev/null | cut -c1-16) np=$NP ctxs=$CTXS predict=$PRED port=$PORT"
    echo "siblings_at_start=[$(sibling_check)]"
} | tee "$OUT/stack.txt"
sib="$(sibling_check)"
pre="$(probe)"; echo "[$(date -u +%FT%TZ)] probe-pre=${pre}s class=$(classify "$pre")" >> "$OUT/probes.log"
PF="$OUT/prompt.txt"; build_prompt "$((CTXS - 128))" "$PF"
pidf="$OUT/last.pid"
env -u GGML_SYCL_SPARSE_FA -u GGML_SYCL_SPARSE_FA_T GGML_SYCL_FEP2=0 GGML_SHEXP_FUSED=0 GGML_INDEXER_QK=0 \
    LD_LIBRARY_PATH="$BIN_DIR:${LD_LIBRARY_PATH:-}" GGML_SYCL_SPARSE_FA_DEBUG=1 \
    "$BIN_DIR/llama-server" -m "$MODEL" -ngl 99 -fa on -c "$((NP * CTXS))" -np "$NP" \
    --port "$PORT" --host 127.0.0.1 --no-webui > "$OUT/server.log" 2>&1 < /dev/null &
echo $! > "$pidf"; LAST_PIDFILE="$pidf"
sleep 3
tr '\0' '\n' < "/proc/$(cat "$pidf")/environ" 2>/dev/null | grep -E "^GGML_(SYCL|SHEXP_FUSED|INDEXER_QK)" > "$OUT/server.env.txt" || true
wait_health 900 "$pidf"; lrc=$?
if [ "$lrc" != 0 ]; then
    log "LOAD-FAIL rc=$lrc (2=wedge-suspect)"
    [ "$lrc" = 2 ] && touch "$OUT/WEDGE-ABORT"
    stop_pid "$pidf"; post="$(probe)"; echo "[$(date -u +%FT%TZ)] probe-post=${post}s class=$(classify "$post")" >> "$OUT/probes.log"
    exit $([ "$lrc" = 2 ] && echo 4 || echo 2)
fi
python3 "$CLIENT" --url "http://127.0.0.1:$PORT/completion" --prompt-file "$PF" \
    --n "$NP" --n-predict "$PRED" --out-dir "$OUT" --label probe \
    --timeout 2400 > "$OUT/probe_stdout.json" 2> "$OUT/probe_stderr.txt"
crc=$?
stop_pid "$pidf"
post="$(probe)"; echo "[$(date -u +%FT%TZ)] probe-post=${post}s class=$(classify "$post")" >> "$OUT/probes.log"
fatot="$(grep -c '\[FA-SPARSE\]' "$OUT/server.log" 2>/dev/null || true)"; fatot="${fatot:-0}"
ns8="$(grep '\[FA-SPARSE\]' "$OUT/server.log" 2>/dev/null | grep -cE 'ns=8([^0-9]|$)' || true)"; ns8="${ns8:-0}"
nsh="$(grep -oE 'ns=[0-9]+' "$OUT/server.log" 2>/dev/null | sort | uniq -c | tr '\n' ';' | cut -c1-200)"
verdict="INCONCLUSIVE"
[ "$ns8" -ge 50 ] && verdict="FIRES-AT-NS8 (ns8=$ns8 >= 50)"
[ "$ns8" -lt 50 ] && [ "$fatot" -gt 0 ] && verdict="NS8-UNOBSERVED (ns8=$ns8; partial-firings present — trickle/batch-formation class)"
[ "$fatot" = 0 ] && verdict="TOTALY-INERT"
echo "np,ctxs,predict,rc_load,rc_client,fa_total,ns8,ns_hist,verdict,probe_pre,probe_post,sibling" > "$OUT/probe_index.csv"
echo "$NP,$CTXS,$PRED,$lrc,$crc,$fatot,$ns8,\"$nsh\",$verdict,$pre,$post,$(echo "$sib" | tr ',' ';')" >> "$OUT/probe_index.csv"
log "NP8-PROBE COMPLETE verdict=$verdict fa_total=$fatot ns8=$ns8 hist=[$nsh] probes=$pre/$post"
touch "$OUT/np8probe.done"
exit 0
