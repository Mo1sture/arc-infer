#!/usr/bin/env bash
# kv_quant_ab.sh — KV cache quantization A/B (research lever #3, docs/FRESH-LEVERS-20261213.md):
# f16 vs q8_0 vs q4_0 KV cache (-ctk/-ctv) on Qwen4-35B-A3B-UD-IQ2_XXS, B50/Xe2.
#
# Mechanism (source-verified): FA_DPAS (fattn.cpp:257, guest tree 3fa2d131d) reads
# q8_0/q4_0 KV directly on Xe2 XMX — "no F16 copy of K and V"; f16 KV decode runs
# the VEC kernel (BMG D=256 single-query vector path). Flag-only A/B on a FROZEN
# binary snapshot (~/arc-infer-kv/bin-snapshot, lib sha 6cfcaf1b416650a5…) — no
# cross-binary confound. The w0 arm RE-STAMPS the window on this build (the
# 45.16 anchor was 653ee8573 pre-gate-up-merge).
#
# Phases:
#   1. smoke: DPAS kernel census (GGML_SYCL_MKL_FA_DEBUG=1) at 512 + 32k, q8_0 vs f16
#   2. acquisition: 12 CONSECUTIVE QUIET probes (sha256-1GB <= 6.2s) + sibling
#      clear at both points (ngram-spec lane co-scheduled; overlap stamped, not
#      auto-voiding — the bar decides)
#   3. w0 anchor: f16 -p 512 -n 128 (the 45.16 anchor form; floor >= 40)
#   4. verdict set: 5 rounds x [f16, q8_0, q4_0], -p 512 -n 128 -r 1 (anchor form;
#      strict rotation cancels drift; 5 samples/tier)
#   5. depth set: ctx in {32768, 65536, 98304} x [f16, q8_0, q4_0], -p ctx -n 128
#      (the A100 55%-of-f16@64K caveat — Xe2 DPAS direct read may differ)
#   6. completion: llama-cli --temp 0 -n 24 per tier (greedy divergence check)
#   7. PPL: llama-perplexity wiki.test.raw (sha 173c87a5…) -c 512 -b 512 all chunks
#      per tier (the sharper natural-language signal the int2 record flagged pending)
#   8. frontier: server load-success cells per type (w4ext pattern: load rc + health
#      + mini-gen = FEASIBLE; load fail = INFEASIBLE honest)
#
# Arm band: every final arm probe-post <= 6.2s; ONE pre-registered re-run per
# violator (-b2 label REPLACES the violator sample; max 2 total).
# rc: 0 = complete | 2 = DEFERRED (no clean window in cap) | 3 = band-violation
# standing | 4 = WEDGE-ABORT
#
# Detached: cd ~/arc-infer-kv && OUT=$HOME/arc-infer-kv/OUT-1 setsid nohup ./kv_quant_ab.sh > campaign.log 2>&1 </dev/null &
set -uo pipefail

TREE="${TREE:-$HOME/llama.cpp_mainline}"
BIN="${BIN:-$HOME/arc-infer-kv/bin-snapshot}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
WIKI="${WIKI:-$TREE/wikitext-2-raw/wiki.test.raw}"
CLIENT="${CLIENT:-$HOME/arc-infer-kv/sparse_fa_batch_client.py}"
OUT="${OUT:-$HOME/arc-infer-kv/OUT-1}"
PORT="${PORT:-8215}"
QUIET_PROBE="${QUIET_PROBE:-6.2}"
CONSEC_NEEDED="${CONSEC_NEEDED:-12}"
WAIT_MINUTES="${WAIT_MINUTES:-240}"
POLL_S="${POLL_S:-30}"
SIB_ARM_WAIT="${SIB_ARM_WAIT:-300}"
PREFLIGHT_SIB_WAIT="${PREFLIGHT_SIB_WAIT:-300}"
ARM_TIMEOUT="${ARM_TIMEOUT:-300}"
ARM_TIMEOUT_DEPTH="${ARM_TIMEOUT_DEPTH:-900}"
ARM_TIMEOUT_PPL="${ARM_TIMEOUT_PPL:-1500}"
N_ROUNDS="${N_ROUNDS:-5}"
W0_FLOOR="${W0_FLOOR:-40}"
DEPTHS="${DEPTHS:-32768 65536 98304}"
# frontier cells: label:np:ctx_slot:type — f16 re-stamps first, then per-type ascending
CELLS="${CELLS:-P0:1:8192:f16 F140_2:2:143360:f16 Q32_8:8:32768:q8_0 Q140_2:2:143360:q8_0 Q96_4:4:98304:q8_0 Q64_8:8:65536:q8_0 T140_2:2:143360:q4_0 T64_8:8:65536:q4_0 T140_4:4:143360:q4_0 T96_8:8:98304:q4_0 T64_16:16:65536:q4_0 T140_8:8:143360:q4_0}"

mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
PROBE_V=""
classify() {
    awk -v v="$1" 'BEGIN{
        if (v+0 <= 6.2)       print "QUIET";
        else if (v+0 <= 8.7)  print "MARGINAL";
        else if (v+0 <= 13.0) print "DEGRADED";
        else                  print "CONTENDED";
    }'
}
# sibling mesh: ngram-spec lane (active) + dispatch-ceiling (landed) + any build/lane
# process; SELF-EXCLUSION: argv containing arc-infer-kv or kv_quant = this lane.
sibling_check() {
    local procs
    procs="$(ps aux | grep -E "[l]lama-|[n]gram|[s]pec|[w]4|[f]ep2|[k]nob|[s]parse_fa|[i]nt2|[q]uantize|[n]inja|[c]c1plus|[c]make --build|[s]ha256" 2>/dev/null | grep -v grep | grep -v "arc-infer-kv\|kv_quant" | head -2)"
    if [ -n "$procs" ]; then
        echo "yes($(echo "$procs" | head -1 | awk '{print $2}' | tr -d '\n'))"
    else
        echo "no"
    fi
}
archgate_check() {
    local procs fresh ev
    procs="$(ps aux | grep -E "[m]ake .*\.prot|[b]ash .*\.prot|[c]url .*\.prot|archgate" 2>/dev/null | grep -v grep | head -2)"
    fresh="$(find "$HOME/.archgate" -maxdepth 1 -name 'run.*' -type d -mmin -10 2>/dev/null | head -3)"
    if [ -n "$procs" ]; then
        ev="procs:$(echo "$procs" | head -1 | awk '{print $2}' | tr -d '\n')"
        echo "yes($ev)"
    elif [ -n "$fresh" ]; then
        ev="fresh_run_dirs:$(echo "$fresh" | tr '\n' ';' | cut -c1-60)"
        echo "yes($ev)"
    else
        echo "no"
    fi
}
kv_args() { # <tier> -> bench/server cache-type args
    case "$1" in
        f16)  echo "-ctk f16 -ctv f16" ;;
        q8_0) echo "-ctk q8_0 -ctv q8_0" ;;
        q4_0) echo "-ctk q4_0 -ctv q4_0" ;;
        *)    echo "" ;;
    esac
}

# --- oneAPI setvars (nounset guard) + LD_LIBRARY_PATH pins the frozen snapshot ---
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
ONEAPI_LD="${LD_LIBRARY_PATH:-}"

pin="$(git -C "$TREE" describe --tags 2>/dev/null || echo unknown)"
head="$(git -C "$TREE" rev-parse --short HEAD 2>/dev/null || echo unknown)"
branch="$(git -C "$TREE" branch --show-current 2>/dev/null || echo unknown)"
cr="$(dpkg-query -W -f='${Version}' libze1 2>/dev/null || echo unknown)"
{
    echo "host=$(hostname) date_utc=$(date -u +%FT%TZ) tree-pin=$pin tree-head=$head tree-branch=$branch compute-runtime=$cr"
    echo "model=$MODEL"
    echo "wiki=$WIKI sha=$(sha256sum "$WIKI" 2>/dev/null | cut -c1-16)"
    echo "bin=$BIN bench_sha=$(sha256sum "$BIN/llama-bench" 2>/dev/null | cut -c1-16) lib_sha=$(sha256sum "$BIN/libggml-sycl.so.1.2.0" 2>/dev/null | cut -c1-16)"
    echo "tiers=f16 q8_0 q4_0 | verdict=-p 512 -n 128 x${N_ROUNDS} rounds | depths=$DEPTHS | w0 floor=$W0_FLOOR"
    echo "gates: VERDICT-GRADE = ${CONSEC_NEEDED}-consecutive QUIET(<=${QUIET_PROBE}s)+sibling clear both points; all-arms-QUIET band, one -b2 re-run per violator (max 2); w0>=${W0_FLOOR} AND control drift<=10%"
    echo "cells=$CELLS"
    echo "siblings_at_start=[$(sibling_check)]"
} > "$OUT/stack.txt"
log "campaign start: bin=$BIN head=$head branch=$branch (stack.txt stamped)"

# --- phase 1: smoke — DPAS census (mechanism proof) ---
sb="$(sibling_check)"
swait=0
while [ "$sb" != "no" ] && [ "$swait" -lt "$PREFLIGHT_SIB_WAIT" ]; do
    sleep 30; swait=$((swait + 30)); sb="$(sibling_check)"
done
[ "$swait" -gt 0 ] && log "preflight: sibling wait ${swait}s (final $sb)"

smoke_run() { # <label> <tier> <p> <n>
    local label="$1" tier="$2" p="$3" n="$4" lf="$OUT/smoke_$1.log"
    ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD" GGML_SYCL_MKL_FA_DEBUG=1
      timeout 300 "$BIN/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 $(kv_args "$tier") -p "$p" -n "$n" ) > "$lf" 2>&1
    local rc=$?
    local names
    names="$(grep -oE '\[FA-DISP\] #[0-9]+ [A-Z]+' "$lf" 2>/dev/null | awk '{print $3}' | sort | uniq -c | tr '\n' ' ')"
    log "smoke $label (tier=$tier -p $p -n $n): rc=$rc kernels: ${names:-NONE}"
    return $rc
}
smoke_run q8-512 q8_0 512 8; s1=$?
smoke_run f16-512 f16 512 8; s2=$?
smoke_run q8-32k q8_0 32768 4; s3=$?
if [ "$s1" != 0 ]; then
    log "PREFLIGHT FAIL (rc=4 DEVICE-SUSPECT): q8_0 smoke rc=$s1 — tail: $(tail -2 "$OUT/smoke_q8-512.log" 2>/dev/null | tr '\n' ' ' | cut -c1-160)"
    echo 4 > "$OUT/kv.done"; exit 4
fi
log "preflight OK (q8_0 rc=0; f16 rc=$s2, 32k q8_0 rc=$s3) — DPAS census above is the mechanism proof"

# --- phase 2: acquisition — 12 consecutive QUIET + sibling clear at both points ---
log "wait-phase: ${CONSEC_NEEDED} consecutive <= ${QUIET_PROBE}s + sibling clear at both points (poll ${POLL_S}s), hunt cap ${WAIT_MINUTES} min => deadline $(date -u -d "+${WAIT_MINUTES} minutes" +%FT%TZ), else DEFER rc=2"
DEADLINE=$(( $(date +%s) + WAIT_MINUTES * 60 ))
consec=0; probes_n=0; dips=0; sib_waits=0; WINDOW_CLASS=""
while :; do
    sb="$(sibling_check)"
    if [ "$sb" != "no" ]; then
        sib_waits=$((sib_waits + 1))
        if [ "$consec" -gt 0 ]; then log "sibling interruption ($sb) — consecutive count reset ($consec->0)"; fi
        consec=0
        echo "[$(date -u +%FT%TZ)] wait-sibling active ($sb) — waiting (sib_waits=$sib_waits)" >> "$OUT/probes.log"
        now=$(date +%s)
        if [ "$now" -ge "$DEADLINE" ]; then
            log "DEFERRED (rc=2): no clean opportunity within ${WAIT_MINUTES}min cap; probes=$probes_n dips=$dips sib_waits=$sib_waits"
            echo "DEFERRED" > "$OUT/deferred.txt"; echo 2 > "$OUT/kv.done"; exit 2
        fi
        sleep "$POLL_S"; continue
    fi
    p="$(probe)"; probes_n=$((probes_n + 1))
    awk "BEGIN{exit !($p <= $QUIET_PROBE)}" && dips=$((dips + 1))
    ag2="$(archgate_check)"; cls="$(classify "$p")"
    echo "[$(date -u +%FT%TZ)] wait-probe ${p}s class=$cls (consec=$consec dips=$dips/$probes_n) sibling=no archgate=$ag2" >> "$OUT/probes.log"
    log "wait-probe ${p}s class=$cls (consec=$consec dips=$dips/$probes_n) sibling=no archgate=$ag2"
    if awk "BEGIN{exit !($p <= $QUIET_PROBE)}"; then consec=$((consec + 1)); else consec=0; fi
    if [ "$consec" -ge "$CONSEC_NEEDED" ]; then
        sb2="$(sibling_check)"
        if [ "$sb2" != "no" ]; then
            log "acquisition blocked at the final sibling re-check ($sb2) — resetting, hunting again"
            consec=0; sleep "$POLL_S"; continue
        fi
        WINDOW_CLASS="QUIET"
        log "CLEAN OPPORTUNITY acquired (${CONSEC_NEEDED}-consecutive <=${QUIET_PROBE}s + sibling clear; dips=$dips/$probes_n sib_waits=$sib_waits) — launching campaign (archgate=$(archgate_check))"
        break
    fi
    now=$(date +%s)
    if [ "$now" -ge "$DEADLINE" ]; then
        log "DEFERRED (rc=2): no clean opportunity within ${WAIT_MINUTES}min cap; probes=$probes_n dips=$dips"
        echo "DEFERRED" > "$OUT/deferred.txt"; echo 2 > "$OUT/kv.done"; exit 2
    fi
    sleep "$POLL_S"
done
echo "$WINDOW_CLASS" > "$OUT/window_class.txt"

echo "label,tier,form,rc,wall_s,probe_pre,probe_post,pre_class,post_class,sibling,archgate,tg128,pp" > "$OUT/arm_index.csv"
VIOLATORS=0

run_arm() { # <label> <tier> <form: verdict|depth|w0> <p> <n> [b2]
    local label="$1" tier="$2" form="$3" p="$4" n="$5" b2="${6:-}"
    local logf="$OUT/$label.log" pre post tg rc t0 t1 sb sb2 ag ag2 swait=0 to
    sb="$(sibling_check)"
    while [ "$sb" != "no" ] && [ "$swait" -lt "$SIB_ARM_WAIT" ]; do
        sleep 30; swait=$((swait + 30)); sb="$(sibling_check)"
    done
    [ "$swait" -gt 0 ] && log "ARM $label: pre-arm sibling wait ${swait}s (final state $sb)"
    ag="$(archgate_check)"
    to="$ARM_TIMEOUT"; [ "$form" = depth ] && to="$ARM_TIMEOUT_DEPTH"
    pre="$(probe)"; PROBE_V="$pre"
    echo "[$(date -u +%FT%TZ)] ARM $label ($tier $form -p $p -n $n) start probe-pre=${pre}s sibling=$sb archgate=$ag" >> "$OUT/probes.log"
    log "ARM $label ($tier $form -p $p -n $n) start probe-pre=${pre}s sibling=$sb archgate=$ag"
    t0=$(date +%s)
    ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD"
      timeout "$to" "$BIN/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 $(kv_args "$tier") -p "$p" -n "$n" ) > "$logf" 2>&1
    rc=$?
    t1=$(date +%s)
    post="$(probe)"; PROBE_V="$post"
    sb2="$(sibling_check)"; ag2="$(archgate_check)"
    echo "[$(date -u +%FT%TZ)] ARM $label probe-post=${post}s sibling=$sb/$sb2 archgate=$ag/$ag2" >> "$OUT/probes.log"
    tg="$(grep -oE 'tg128[ ]*\|[ ]*[0-9]+\.?[0-9]*' "$logf" 2>/dev/null | head -1 | grep -oE '[0-9]+\.?[0-9]*$')"
    local pp
    pp="$(grep -oE "pp${p}[ ]*\|[ ]*[0-9]+\.?[0-9]*" "$logf" 2>/dev/null | head -1 | grep -oE '[0-9]+\.?[0-9]*$')"
    echo "$label,$tier,$form,$rc,$((t1-t0)),$pre,$post,$(classify "$pre"),$(classify "$post"),$sb/$sb2,$ag/$ag2,${tg:-NONE},${pp:-NONE}" >> "$OUT/arm_index.csv"
    log "ARM $label end rc=$rc tg128=${tg:-NONE} pp=${pp:-NONE} probe-post=${post}s class-post=$(classify "$post") sibling=$sb/$sb2 archgate=$ag/$ag2"
    [ "$rc" != 0 ] && log "WARNING: ARM $label rc=$rc (arm log carries the failure text)"
    # band rule: violator -> ONE pre-registered re-run (-b2 REPLACES)
    if [ "$(classify "$post")" != "QUIET" ] && [ -z "$b2" ]; then
        VIOLATORS=$((VIOLATORS + 1))
        log "ARM $label VIOLATOR (post $(classify "$post")) — one pre-registered re-run as $label-b2"
        run_arm "${label}-b2" "$tier" "$form" "$p" "$n" b2
        return $?
    fi
    [ "$(classify "$post")" != "QUIET" ] && VIOLATORS=$((VIOLATORS + 1))
    return $rc
}

# --- phase 3: w0 anchor (window stamp on THIS build; floor gate) ---
run_arm w0-ctrl f16 w0 512 128
W0_TG="$(grep '^w0-ctrl,' "$OUT/arm_index.csv" 2>/dev/null | head -1 | awk -F, '{print $12}')"
log "W0 anchor: ${W0_TG:-NO-LINE} t/s tg128 (healthy quiet class ~45 post host-tuning, floor >=${W0_FLOOR}; 45.16 anchor = prior build 653ee8573)"
if [ "$W0_TG" != "NONE" ] && [ -n "$W0_TG" ] && awk "BEGIN{exit !($W0_TG < $W0_FLOOR)}"; then
    log "WARNING: W0 anchor $W0_TG < $W0_FLOOR — window SUSPECT despite the probe class; verdict carries this caveat"
    echo "w0_below_floor($W0_TG)" >> "$OUT/window_class.txt"
fi

# --- phase 4: verdict set — 5 rounds x [f16, q8_0, q4_0] strict rotation ---
r=1
while [ "$r" -le "$N_ROUNDS" ]; do
    for tier in f16 q8_0 q4_0; do
        run_arm "v-r${r}-${tier}" "$tier" verdict 512 128
    done
    r=$((r + 1))
done

# --- phase 5: depth set — 32k/64k/96k x 3 tiers (A100 penalty caveat) ---
for ctx in $DEPTHS; do
    for tier in f16 q8_0 q4_0; do
        run_arm "d${ctx}-${tier}" "$tier" depth "$ctx" 128
    done
done

# --- phase 6: completion — greedy divergence check per tier ---
for tier in f16 q8_0 q4_0; do
    lf="$OUT/comp-$tier.log"
    sb="$(sibling_check)"
    log "COMPLETION $tier start sibling=$sb"
    ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD"
      timeout 300 "$BIN/llama-cli" -m "$MODEL" -ngl 99 -fa 1 $(kv_args "$tier") \
          -p "The capital of France is" -n 24 --temp 0 --seed 42 --no-warmup --simple-io ) > "$lf" 2>&1
    log "COMPLETION $tier rc=$? — $(grep -A2 'capital' "$lf" 2>/dev/null | head -3 | tr '\n' ' ' | cut -c1-140)"
done

# --- phase 7: PPL — wiki.test.raw full test set per tier ---
for tier in f16 q8_0 q4_0; do
    lf="$OUT/ppl-$tier.log"
    pre="$(probe)"; PROBE_V="$pre"
    echo "[$(date -u +%FT%TZ)] PPL $tier start probe-pre=${pre}s class=$(classify "$pre") sibling=$(sibling_check)" >> "$OUT/probes.log"
    log "PPL $tier start probe-pre=${pre}s class=$(classify "$pre")"
    ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD"
      timeout "$ARM_TIMEOUT_PPL" "$BIN/llama-perplexity" -m "$MODEL" -f "$WIKI" \
          -c 512 -b 512 --chunks -1 --ppl-output-type 0 --no-warmup \
          -ngl 99 -fa 1 $(kv_args "$tier") ) > "$lf" 2>&1
    post="$(probe)"; PROBE_V="$post"
    final="$(grep -oE 'Final estimate: PPL = [0-9.]+ \+/- [0-9.eE+-]+' "$lf" 2>/dev/null | head -1)"
    echo "[$(date -u +%FT%TZ)] PPL $tier rc=$? probe-post=${post}s class=$(classify "$post") $final" >> "$OUT/probes.log"
    log "PPL $tier end rc=$? probe-post=${post}s class=$(classify "$post") ${final:-NO-LINE}"
done

# --- phase 8: frontier sweep — server load-success cells per type ---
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
wait_health() { # <timeout_s> <pidfile> — wedge guard: D-state + frozen log -> rc 2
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
start_server() { # <np> <ctxarg> <type> <log> <outdir>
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

echo "label,np,ctx_slot,ctxarg,type,rc_load,rc_mini,n_ctx_slot,probe_pre,probe_post,pre_class,post_class,sibling,wall_load_s,mini_agg_tps,verdict,fail_tail" > "$OUT/frontier_index.csv"

run_cell() { # <label> <np> <ctx_slot> <type>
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
        log "WEDGE-SUSPECT at $label — aborting sweep (rc=4; host-side QEMU power-cycle recommendation goes in the record)"
        touch "$OUT/WEDGE-ABORT-$label"; echo 4 > "$OUT/kv.done"; exit 4
    fi
    return 0
}

RC=0
for spec in $CELLS; do
    IFS=: read -r label np ctxs type <<< "$spec"
    run_cell "$label" "$np" "$ctxs" "$type" || RC=$?
done
log "FRONTIER SWEEP COMPLETE (cells stamped in frontier_index.csv)"

if [ "$VIOLATORS" -gt 0 ]; then
    log "ARM-BAND VIOLATION STANDING: $VIOLATORS violator(s) — rc=3 (honest stamp; verdict carries the caveat)"
    echo 3 > "$OUT/kv.done"; exit 3
fi
log "CAMPAIGN COMPLETE rc=0 — window_class=$WINDOW_CLASS violators=$VIOLATORS"
echo 0 > "$OUT/kv.done"
exit 0