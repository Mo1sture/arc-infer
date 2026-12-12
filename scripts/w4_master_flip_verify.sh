#!/bin/bash
# w4_master_flip_verify.sh — zero-config behavior check of the GGML_SYCL_SPARSE_FA
# MASTER-enable default flip (user-ratified 2026-12-12 steering session; T-knob
# flip precedent #84, behavior verification #89 ADOPT-VERIFIED 7/7).
# MECHANISM checks only (window-independent) — NOT a rate re-measurement.
# Arms: P0 preflight | Z1 zero-config census FIRES (master UNSET) | Z2 explicit-off SILENT.
#   Z1 gate: fa_total>0 AND fa_ns2>=100 (mirrors #89 A1 gate semantics)
#   Z2 gate: fa_total==0
# Detached: OUT=... setsid nohup ./w4_master_flip_verify.sh >master_flip_verify.log 2>&1 </dev/null &
set -uo pipefail
OUT="${OUT:-$HOME/arc-infer-w4-master-flip/verify}"
TREE="$HOME/llama.cpp_mainline"
W4_BIN_OVERRIDE="${BIN:-}"
BIN_DEFAULT="$TREE/build-sycl/bin"          # flipped-default build
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
PORT="${PORT:-8206}"
BASE="$(dirname "$(readlink -f "$0")")"
CLIENT="$HOME/arc-infer-w4-adopt/sparse_fa_batch_client.py"   # proven #89 instrument copy
MYPID=$$
mkdir -p "$OUT"
unset GGML_SYCL_SPARSE_FA_T GGML_SYCL_SPARSE_FA GGML_SYCL_SPARSE_FA_DEBUG  # clean slate; arms set explicitly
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
# sibling ps-check (bracket patterns; excludes this script's own tree + recorded own-server PIDs)
sibling_check() {
    local mine; mine="$(cat "$OUT"/*/last.pid 2>/dev/null | tr '\n' ',' | sed 's/,$//')"
    ps aux | grep -E "[i]matrix|[c]onvert_hf|[l]lama-|[s]parse_fa|[f]ep2_|[k]nob_ab|[w]4_" | grep -v grep \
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
    local t=${1:-600} pidf="$2" i=0
    local logf="${pidf%last.pid}server.log"
    local last_sz=-1 frozen=0
    while [ "$i" -lt "$t" ]; do
        if curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q 200; then
            return 0
        fi
        local pid; pid="$(cat "$pidf" 2>/dev/null)"
        if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then return 1; fi
        # WEDGE GUARD (2026-12-11 incident class): D-state server + frozen log +
        # never-healthy = dead device; fail fast (rc=2) instead of burning the envelope.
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
start_server() { # <np> <ctxarg> <log> <outdir> <sparse|unset> <t|default> <debug>
    local np="$1" ctx="$2" lg="$3" outdir="$4" sp="$5" tg="$6" dbg="$7"
    local pidf="$outdir/last.pid"
    if [ "$sp" = "unset" ]; then
        # zero-config arm: master UNSET (flipped default under test); T unset unless overridden
        if [ "$tg" = "default" ]; then
            env GGML_SYCL_SPARSE_FA_DEBUG="$dbg" GGML_SYCL_FEP2=0 \
            "$BIN/llama-server" -m "$MODEL" -ngl 99 -fa on -c "$ctx" -np "$np" \
                --port "$PORT" --host 127.0.0.1 --no-webui > "$lg" 2>&1 < /dev/null &
        else
            env GGML_SYCL_SPARSE_FA_T="$tg" GGML_SYCL_SPARSE_FA_DEBUG="$dbg" GGML_SYCL_FEP2=0 \
            "$BIN/llama-server" -m "$MODEL" -ngl 99 -fa on -c "$ctx" -np "$np" \
                --port "$PORT" --host 127.0.0.1 --no-webui > "$lg" 2>&1 < /dev/null &
        fi
    else
        if [ "$tg" = "default" ]; then
            env GGML_SYCL_SPARSE_FA="$sp" GGML_SYCL_SPARSE_FA_DEBUG="$dbg" GGML_SYCL_FEP2=0 \
            "$BIN/llama-server" -m "$MODEL" -ngl 99 -fa on -c "$ctx" -np "$np" \
                --port "$PORT" --host 127.0.0.1 --no-webui > "$lg" 2>&1 < /dev/null &
        else
            env GGML_SYCL_SPARSE_FA="$sp" GGML_SYCL_SPARSE_FA_T="$tg" GGML_SYCL_SPARSE_FA_DEBUG="$dbg" GGML_SYCL_FEP2=0 \
            "$BIN/llama-server" -m "$MODEL" -ngl 99 -fa on -c "$ctx" -np "$np" \
                --port "$PORT" --host 127.0.0.1 --no-webui > "$lg" 2>&1 < /dev/null &
        fi
    fi
    echo $! > "$pidf"
    LAST_PIDFILE="$pidf"
    sleep 3
    wait_health 600 "$pidf"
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
sha_of() { # <summary.json> -> first per-slot tokens_sha
    python3 -c "
import json
try:
    s = json.load(open('$1'))
    shas = [r.get('tokens_sha','') for r in s.get('per_slot',[]) if r.get('tokens_sha')]
    print(shas[0] if shas else '')
except Exception:
    print('')"
}

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
BIN="${W4_BIN_OVERRIDE:-$BIN_DEFAULT}"   # reassign AFTER setvars

[ -f "$MODEL" ] || { log "FATAL: model missing: $MODEL"; exit 2; }
[ -f "$CLIENT" ] || { log "FATAL: client missing: $CLIENT"; exit 2; }

{
    echo "=== w4-master-flip verification stamp host=$(hostname) date=$(date -u +%FT%TZ)"
    echo "tree_head=$(git -C "$TREE" rev-parse --short HEAD) tree_branch=$(git -C "$TREE" branch --show-current) tree_dirty=$(git -C "$TREE" status --short | wc -l)"
    echo "server_sha=$(sha256sum "$BIN/llama-server" | cut -c1-16) bench_sha=$(sha256sum "$BIN/llama-bench" | cut -c1-16)"
    echo "lib_sha=$(sha256sum "$BIN/libggml-sycl.so" | cut -c1-16)"
    echo "model_sha=$(sha256sum "$MODEL" | cut -c1-16) port=$PORT"
    echo "knob_strings_exe=$(strings "$BIN/llama-server" 2>/dev/null | grep -c 'GGML_SYCL_SPARSE_FA')"
    echo "knob_strings_lib=$(strings "$BIN/libggml-sycl.so" 2>/dev/null | grep -c 'GGML_SYCL_SPARSE_FA')"
    echo "siblings_at_start=[$(sibling_check)]"
} | tee "$OUT/stack.txt"

echo "arm,np,ctxarg,prompt_n,n_predict,sparse_env,t_env,debug,rc_load,rc_client,probe_pre,probe_post,pre_class,post_class,sibling,tokens_sha,fa_total,fa_ns1,fa_ns2,finite_uniq,nkvmax_uniq,overflow_lines" > "$OUT/adopt_index.csv"

run_arm() { # $1=label $2=np $3=ctxarg $4=prompt_tokens $5=n_predict $6=sparse|unset $7=t $8=debug $9=purpose
    local label="$1" np="$2" ctx="$3" pn="$4" npr="$5" sp="$6" tg="$7" dbg="$8" purpose="$9"
    local AD="$OUT/$label"; mkdir -p "$AD"
    local sib pre post lrc crc sha fa_total fa_ns1 fa_ns2 fin uniq ovf
    sib="$(sibling_check)"
    log "ARM $label START ($purpose: -np $np -c $ctx prompt=$pn n_predict=$npr SPARSE_FA=$sp T=$tg DEBUG=$dbg) sibling=[$sib]"
    pre="$(probe)"
    PF="$AD/prompt.txt"; build_prompt "$pn" "$PF"
    start_server "$np" "$ctx" "$AD/server.log" "$AD" "$sp" "$tg" "$dbg"
    lrc=$?
    if [ "$lrc" = 2 ]; then
        log "WEDGE-SUSPECT at $label — D-state server + frozen log + never-healthy; device recovery needed — aborting campaign (rc=4, no further arms on a dead device)"
        touch "$OUT/WEDGE-ABORT-$label"
        exit 4
    fi
    python3 "$CLIENT" --url "http://127.0.0.1:$PORT/completion" --prompt-file "$PF" \
        --n "$np" --n-predict "$npr" --out-dir "$AD" --label "$label" --timeout 1800 \
        > "$AD/client_stdout.json" 2> "$AD/client_stderr.txt"
    crc=$?
    stop_pid "$AD/last.pid"
    post="$(probe)"
    sha="$(sha_of "$AD/${label}_summary.json")"
    fa_total="$(grep -c '\[FA-SPARSE\]' "$AD/server.log" 2>/dev/null || true)"; fa_total="${fa_total:-0}"
    fa_ns1="$(grep '\[FA-SPARSE\]' "$AD/server.log" 2>/dev/null | grep -c 'ns=1' || true)"; fa_ns1="${fa_ns1:-0}"
    fa_ns2="$(grep '\[FA-SPARSE\]' "$AD/server.log" 2>/dev/null | grep -c 'ns=2' || true)"; fa_ns2="${fa_ns2:-0}"
    fin="$(grep '\[FA-SPARSE\]' "$AD/server.log" 2>/dev/null | grep -o 'finite=\[[0-9,]*\]' | sort -u | tr '\n' ';' | cut -c1-120)"
    uniq="$(grep '\[FA-SPARSE\]' "$AD/server.log" 2>/dev/null | grep -o 'n_kv_max=[0-9]*' | sort -u | tr '\n' ';' | cut -c1-60)"
    ovf="$(grep -ci 'overflow' "$AD/server.log" 2>/dev/null || true)"; ovf="${ovf:-0}"
    echo "$label,$np,$ctx,$pn,$npr,$sp,$tg,$dbg,$lrc,$crc,$pre,$post,$(classify "$pre"),$(classify "$post"),$sib,$sha,$fa_total,$fa_ns1,$fa_ns2,\"$fin\",$uniq,$ovf" >> "$OUT/adopt_index.csv"
    log "ARM $label DONE rc_load=$lrc rc_client=$crc sha=$sha fa_total=$fa_total ns1=$fa_ns1 ns2=$fa_ns2 probes=$pre/$post sibling=[$sib]"
    [ "$fa_total" != 0 ] && grep '\[FA-SPARSE\]' "$AD/server.log" | head -3 > "$AD/fa_sample.txt"
    return 0
}

trap '[ -n "${LAST_PIDFILE:-}" ] && stop_pid "$LAST_PIDFILE"' EXIT

log "w4-master-flip verification start (server_sha=$(sha256sum "$BIN/llama-server" | cut -c1-16))"
run_arm P0_preflight 1 8192   512   8 unset default 1 "preflight/device-health"
run_arm Z1_zerocfg32k 2 65536 32736 16 unset default 1 "zero-config census FIRES (gate: fa_total>0 AND fa_ns2>=100)"
run_arm Z2_off32k     2 65536 32736 16 0     default 1 "explicit-off SILENT (gate: fa_total==0)"
log "w4-master-flip verification arms COMPLETE — evaluating gates"

python3 - "$OUT/adopt_index.csv" "$OUT/gates.txt" <<'PY'
import csv, sys
# POSITION-BASED parser (2026-12-12 fix): the sibling column is UNQUOTED and may
# contain comma-joined pids (header+1 fields on those rows — the schema quirk
# recorded at #89's parent verification; a DictReader parse shifts every field
# after sibling). Front fields (arm..rc_client) are stable; the trailing 6 fields
# are stable regardless of sibling comma count:
#   [-7]=tokens_sha [-6]=fa_total [-5]=fa_ns1 [-4]=fa_ns2 [-3]=finite_uniq
#   [-2]=nkvmax_uniq [-1]=overflow_lines
rows = list(csv.reader(open(sys.argv[1])))
data = [r for r in rows[1:] if r]
by_arm = {r[0]: r for r in data}
fails = []
def gate(name, cond, detail):
    print(('PASS' if cond else 'FAIL') + ' ' + name + ': ' + detail)
    if not cond: fails.append(name)
def field(r, idx):
    return r[idx] if r and idx < len(r) else '?'
p0 = by_arm.get('P0_preflight')
gate('P0', p0 is not None and field(p0,8)=='0' and field(p0,9)=='0',
     f"rc_load={field(p0,8)} rc_client={field(p0,9)} (device health)")
z1 = by_arm.get('Z1_zerocfg32k')
gate('Z1-zero-config-fires',
     z1 is not None and int(field(z1,-6))>0 and int(field(z1,-4))>=100,
     f"fa_total={field(z1,-6)} fa_ns2={field(z1,-4)} (gate fa_total>0 AND fa_ns2>=100; sha={field(z1,-7)})")
z2 = by_arm.get('Z2_off32k')
gate('Z2-explicit-off-silent',
     z2 is not None and int(field(z2,-6))==0,
     f"fa_total={field(z2,-6)} (gate fa_total==0; sha={field(z2,-7)})")
verdict = 'ALL PASS' if not fails else 'FAIL: ' + ','.join(fails)
print('GATES: ' + verdict)
open(sys.argv[2], 'w').write(verdict + '\n')
sys.exit(0 if not fails else 3)
PY
gate_rc=$?
echo "GATE_RC=$gate_rc" | tee -a "$OUT/progress.log"
if [ "$gate_rc" = 0 ]; then touch "$OUT/master_flip_verify.done"; else touch "$OUT/master_flip_verify.FAIL"; fi
exit "$gate_rc"
