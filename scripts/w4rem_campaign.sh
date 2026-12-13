#!/bin/bash
# w4rem_campaign.sh — W4-REMAINING-CELLS lane: verdict-grade on-vs-off A/B on
# the servable cells #91 mapped but did not measure (140k x1 headline + 8k x8/x4).
#
# LANE DIFFS vs scripts/w4ext_campaign.sh (#91) — the ONLY changes:
# - BIN_DIR = ~/arc-infer-w4-rem/bin — a SNAPSHOT of the tree build (the
#   sibling fusion/stage1 lane may rebuild ~/llama.cpp_mainline mid-campaign;
#   the snapshot pins the measured binary state; RUNPATH absolute => LD_LIBRARY_PATH
#   prepend to win resolution).
# - GGML_SHEXP_FUSED=0 + GGML_INDEXER_QK=0 pinned on EVERY arm (both modes):
#   parity with #91's PRE-fusion base (the tree is now fusion/stage1 with both
#   knobs default ON, mid-verification by the fusion lane; =0 keeps the eager
#   gate + two-GEMV paths => the A/B isolates W4 on the #91 base).
# - OUT default + HARD_STOP default for this lane.
# - QUIET_RUNS knob (this commit, W4 follow-ups): acquisition requires QUIET_RUNS
#   CONSECUTIVE QUIET probes (default 2 = the #91/#100 behavior, unchanged);
#   the follow-up re-measures set QUIET_RUNS=12 (verdict-grade quiet = 12
#   consecutive <= 6.2s probes — the host-tuning window-persistence rule).
# Everything else (gates, arms, probe protocol, census, abort floors) unchanged.
#
# PRE-REGISTERED (results/sparse-fa-w4-ext/PREREG.md — frozen BEFORE data):
# - TREAT arm = ZERO-CONFIG: GGML_SYCL_SPARSE_FA + _T UNSET (the #90-flipped
#   shipping default under test); GGML_SYCL_FEP2=0 pinned (F-EP2 parity).
# - CTRL arm = GGML_SYCL_SPARSE_FA=0 explicit (#90 Z2 pattern).
# - Env exported INSIDE this launcher (the missing-export trap); per-arm
#   /proc/PID/environ capture proves the effective knob state.
# - Probe-gated acquisition: sha256-1GB every POLL_S until 2 consecutive
#   <= QUIET_PROBE (6.2s); WAIT_MINUTES deadline -> best STABLE window
#   (<= STABLE_PROBE 12s, REPORT-ONLY class) or DEFER rc=3.
# - Per cell: cen_treat (census FIRED gate) + cen_ctrl (SILENT gate) +
#   A-B-A rate arms (off_a1/on_b/off_a2, n_predict=N_PREDICT) + on_b2
#   piggyback on PIGGYBACK cells (determinism identity, #82 WI-3 pattern).
# - STRICter verdict rule: verdict-grade iff EVERY rate arm post-probe QUIET
#   (zero MARGINAL) + drift <= 10% + control anchor healthy + census gates +
#   rc 0/0. Violator re-run ONCE (_r2 label; replacement only if QUIET;
#   standing violation => cell DEFER-stamped, never laundered).
# - Batch abort floors AGGREGATE-based (D7 lesson): abort iff aggregate < 5.
# - Power watcher 1 Hz (energy1=card, energy2=pkg): tok/J report-only.
# - HARD_STOP epoch: arms START only before it; in-flight complete; PARTIAL.
#
# rc: 0 = campaign ran (gates evaluated; PARTIAL marker if time-dropped)
#     2 = preflight/control failure | 3 = DEFER (no window / standing
#     violators across ALL cells) | 4 = WEDGE-ABORT.
#
# Detached: OUT=... CELLS="..." setsid nohup ./w4ext_campaign.sh >campaign.log 2>&1 </dev/null &
set -uo pipefail
OUT="${OUT:-$HOME/arc-infer-w4-rem/OUT-remaining-1}"
TREE="$HOME/llama.cpp_mainline"
W4_BIN_OVERRIDE="${BIN_DIR:-}"
BIN_DIR_DEFAULT="$HOME/arc-infer-w4-rem/bin"    # SNAPSHOT of the tree build (pinned)
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
PORT="${PORT:-8208}"
CELLS="${CELLS:-}"                        # "label:np:ctx_slot ..." (selected from frontier — PIT-CHECK 1)
PIGGYBACK="${PIGGYBACK:-C_cont}"          # cells carrying the on_b2 determinism arm
WAIT_MINUTES="${WAIT_MINUTES:-120}"
STABLE_WAIT_MINUTES="${STABLE_WAIT_MINUTES:-15}"
POLL_S="${POLL_S:-120}"
QUIET_PROBE="${QUIET_PROBE:-6.2}"
QUIET_RUNS="${QUIET_RUNS:-2}"                # consecutive QUIET probes for acquisition (2 = #91/#100 default; 12 = verdict-grade follow-up rule)
STABLE_PROBE="${STABLE_PROBE:-12.0}"
N_PREDICT="${N_PREDICT:-128}"
CEN_PREDICT_TREAT="${CEN_PREDICT_TREAT:-16}"
CEN_PREDICT_CTRL="${CEN_PREDICT_CTRL:-8}"
HARD_STOP="${HARD_STOP:-$(date -u -d '2026-12-13T04:30:00Z' +%s)}"
CONTROL_REPS="${CONTROL_REPS:-3}"
ABORT_FLOOR_AGG="${ABORT_FLOOR_AGG:-5}"
CELL_BOUND_MIN="${CELL_BOUND_MIN:-60}"
PREFILL_RATE="${PREFILL_RATE:-500}"       # tok/s aggregate class for time estimates (#82 walls)
BASE="$(dirname "$(readlink -f "$0")")"
CLIENT="$BASE/sparse_fa_batch_client.py"
MYPID=$$
mkdir -p "$OUT"
unset GGML_SYCL_SPARSE_FA GGML_SYCL_SPARSE_FA_T GGML_SYCL_SPARSE_FA_DEBUG
HWMON="$(dirname "$(ls /sys/class/drm/card*/device/hwmon/*/energy2_input 2>/dev/null | head -1)")"
POWER_OK=1
{ [ -n "${HWMON:-}" ] && [ -r "${HWMON}/energy2_input" ]; } || POWER_OK=0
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
    local mine; mine="$(cat "$OUT"/*/last.pid "$OUT"/last.pid 2>/dev/null | tr '\n' ',' | sed 's/,$//')"
    ps aux | grep -E "[i]matrix|[c]onvert_hf|[l]lama-|[s]parse_fa|[f]ep2_e2e|[f]ep2_knob|[k]nob_ab|[w]4_" | grep -v grep \
      | awk -v me="$MYPID" -v mine="$mine" 'BEGIN{if(mine!=""){split(mine,a,",");for(i in a)ex[a[i]]=1}} $2!=me && !($2 in ex) {print $2}' | tr '\n' ',' | sed 's/,$//'
}
sibling_stamp() { # $1=label $2=extra -> appends siblings.log, echoes yes/no
    local procs; procs="$(sibling_check)"
    local active=no; [ -n "$procs" ] && active=yes
    echo "$(date -u +%FT%TZ) $1 sibling=$active pids='${procs}' $2" >> "$OUT/siblings.log"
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
# start_server <np> <ctxarg> <log> <outdir> <mode: treat|ctrl> <debug: 0|1>
start_server() {
    local np="$1" ctx="$2" lg="$3" outdir="$4" mode="$5" dbg="$6"
    local pidf="$outdir/last.pid"
    local envf="$outdir/$(basename "$lg" .log).env.txt"
    if [ "$mode" = "treat" ]; then
        env -u GGML_SYCL_SPARSE_FA -u GGML_SYCL_SPARSE_FA_T \
            GGML_SYCL_FEP2=0 GGML_SHEXP_FUSED=0 GGML_INDEXER_QK=0 \
            LD_LIBRARY_PATH="$BIN_DIR:${LD_LIBRARY_PATH:-}" \
            GGML_SYCL_SPARSE_FA_DEBUG="$dbg" \
            "$BIN_DIR/llama-server" -m "$MODEL" -ngl 99 -fa on -c "$ctx" -np "$np" \
            --port "$PORT" --host 127.0.0.1 --no-webui > "$lg" 2>&1 < /dev/null &
    else
        env GGML_SYCL_SPARSE_FA=0 GGML_SYCL_FEP2=0 GGML_SHEXP_FUSED=0 GGML_INDEXER_QK=0 \
            LD_LIBRARY_PATH="$BIN_DIR:${LD_LIBRARY_PATH:-}" \
            GGML_SYCL_SPARSE_FA_DEBUG="$dbg" \
            "$BIN_DIR/llama-server" -m "$MODEL" -ngl 99 -fa on -c "$ctx" -np "$np" \
            --port "$PORT" --host 127.0.0.1 --no-webui > "$lg" 2>&1 < /dev/null &
    fi
    echo $! > "$pidf"
    LAST_PIDFILE="$pidf"
    sleep 3
    local pid; pid="$(cat "$pidf")"
    if [ -r "/proc/$pid/environ" ]; then
        tr '\0' '\n' < "/proc/$pid/environ" | grep -E "^GGML_SYCL_(SPARSE_FA|SPARSE_FA_T|SPARSE_FA_DEBUG|FEP2)|^GGML_(SHEXP_FUSED|INDEXER_QK)" \
            > "$envf" 2>/dev/null || echo "env-capture-failed" > "$envf"
        if [ "$mode" = "treat" ]; then
            grep -q "^GGML_SYCL_SPARSE_FA=" "$envf" && echo "WARN-MASTER-SET" >> "$envf"
        fi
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
# power watcher (1 Hz; energy1=card energy2=pkg, uJ)
PW_PID=""
pw_start() { # $1=outfile
    [ "$POWER_OK" = 1 ] || return 0
    local f="$1"; rm -f "$f" "$f.stop"
    ( while [ ! -f "$f.stop" ]; do
        echo "$(date +%s.%N) $(cat "$HWMON/energy1_input" 2>/dev/null) $(cat "$HWMON/energy2_input" 2>/dev/null)" >> "$f"
        sleep 1
      done ) &
    PW_PID=$!
}
pw_stop() { # $1=outfile ; echoes tok/J (or NA)
    [ "$POWER_OK" = 1 ] || { echo "NA"; return; }
    local f="$1"
    touch "$f.stop"
    [ -n "$PW_PID" ] && kill "$PW_PID" 2>/dev/null
    PW_PID=""
    python3 - "$f" "${2:-0}" <<'EOF'
import sys
f, tokens = sys.argv[1], float(sys.argv[2] or 0)
try:
    rows = [l.split() for l in open(f) if l.strip()]
    rows = [(float(r[0]), float(r[1]), float(r[2])) for r in rows if len(r) >= 3]
    if len(rows) >= 2 and tokens > 0:
        dj = (rows[-1][2] - rows[0][2]) / 1e6   # pkg energy J
        dt = rows[-1][0] - rows[0][0]
        if dj > 0 and dt > 0:
            print(f"{round(tokens / dj, 3)}"); sys.exit(0)
    print("NA")
except Exception:
    print("NA")
EOF
}

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
BIN_DIR="${W4_BIN_OVERRIDE:-$BIN_DIR_DEFAULT}"

[ -f "$MODEL" ] || { log "FATAL: model missing: $MODEL"; exit 2; }
[ -f "$CLIENT" ] || { log "FATAL: client missing: $CLIENT"; exit 2; }
[ -n "$CELLS" ] || { log "FATAL: CELLS env required (frontier-selected cells — PIT-CHECK 1)"; exit 2; }

{
    echo "=== w4ext-campaign stamp host=$(hostname) date=$(date -u +%FT%TZ)"
    echo "tree_head=$(git -C "$TREE" rev-parse --short HEAD) branch=$(git -C "$TREE" branch --show-current) tree_dirty=$(git -C "$TREE" status --short | wc -l)"
    echo "server_sha=$(sha256sum "$BIN_DIR/llama-server" 2>/dev/null | cut -c1-16) bench_sha=$(sha256sum "$BIN_DIR/llama-bench" 2>/dev/null | cut -c1-16) lib_sha=$(sha256sum "$BIN_DIR/libggml-sycl.so" 2>/dev/null | cut -c1-16)"
    echo "model_sha=$(sha256sum "$MODEL" | cut -c1-16) port=$PORT power_ok=$POWER_OK hmmon=${HWMON:-none}"
    echo "cells=$CELLS piggyback=$PIGGYBACK n_predict=$N_PREDICT hard_stop=$(date -u -d "@$HARD_STOP" +%FT%TZ)"
    echo "quiet_runs=$QUIET_RUNS quiet_probe=$QUIET_PROBE poll_s=$POLL_S wait_minutes=$WAIT_MINUTES"
    echo "note=TREAT=zero-config (both sparse knobs UNSET, FEP2=0) CTRL=SPARSE_FA=0 explicit; FUSION pins SHEXP_FUSED=0 INDEXER_QK=0 every arm (#91 pre-fusion base parity); BIN=SNAPSHOT $BIN_DIR (RUNPATH pinned via LD_LIBRARY_PATH prepend); per-arm env capture; stricter all-arms-QUIET rule"
    echo "siblings_at_start=[$(sibling_check)]"
} | tee "$OUT/stack.txt"

# ---- hunt phase (probe-gated acquisition) ----
DEADLINE=$(( $(date +%s) + WAIT_MINUTES * 60 ))
STABLE_DEADLINE=$(( DEADLINE + STABLE_WAIT_MINUTES * 60 ))
consec=0; WINDOW_CLASS=""
log "campaign start: hunt ${WAIT_MINUTES}min quiet<=${QUIET_PROBE}s x${QUIET_RUNS} @${POLL_S}s, stable<=${STABLE_PROBE}s report-only else DEFER rc=3; cells=[$CELLS]"
while :; do
    if [ "$(date +%s)" -ge "$HARD_STOP" ]; then
        log "HARD-STOP reached during hunt — DEFER rc=3 (no window, no arms spent)"
        echo "DEFERRED-HARD-STOP $(date -u +%FT%TZ)" > "$OUT/deferred.txt"
        exit 3
    fi
    p="$(probe)"; cls="$(classify "$p")"
    sib_now="$(sibling_check)"
    echo "[$(date -u +%FT%TZ)] hunt-probe: ${p}s class=$cls consec=$consec siblings=[$sib_now]" >> "$OUT/probes.log"
    log "hunt-probe ${p}s class=$cls (consec_quiet=$consec) siblings=[$sib_now]"
    if awk "BEGIN{exit !($p <= $QUIET_PROBE)}"; then consec=$((consec + 1)); else consec=0; fi
    if [ "$consec" -ge "$QUIET_RUNS" ]; then
        if [ -z "$sib_now" ]; then
            WINDOW_CLASS=QUIET
            log "QUIET WINDOW DETECTED (${QUIET_RUNS}x QUIET + no sibling GPU proc) — launching campaign"
            break
        fi
        log "QUIET probes but sibling GPU proc(s) [$sib_now] resident — holding (VRAM collision class; #91 control-fail lesson)"
    fi
    now=$(date +%s)
    if [ "$now" -ge "$DEADLINE" ]; then
        if awk "BEGIN{exit !($p <= $STABLE_PROBE)}" && [ -z "$sib_now" ]; then
            WINDOW_CLASS="STABLE-REPORT-ONLY"
            log "deadline; probe ${p}s <= ${STABLE_PROBE}s => REPORT-ONLY campaign (class stamped per arm)"
            break
        fi
        if [ "$now" -ge "$STABLE_DEADLINE" ]; then
            log "DEFERRED rc=3: no quiet window within ${WAIT_MINUTES}min and no stable probe (last ${p}s class=$cls)"
            hp="$(grep -c hunt-probe "$OUT/probes.log" 2>/dev/null)"; hp="${hp:-0}"
            echo "DEFERRED-NO-WINDOW last_probe=${p}s class=$cls $(date -u +%FT%TZ) hunt_probes=$hp" > "$OUT/deferred.txt"
            exit 3
        fi
        log "deadline; probe ${p}s > ${STABLE_PROBE}s — hunting stable until $(date -u -d "@$STABLE_DEADLINE" +%FT%TZ)"
    fi
    sleep "$POLL_S"
done
echo "window_class_trigger=$WINDOW_CLASS $(date -u +%FT%TZ)" > "$OUT/window_class.txt"

# ---- control arm: W0-class window anchor (tg-class — matches the campaign metric class) ----
log "control arm: W0-class anchor (-ngl 99 -fa 1 -p 512 -n 128 -r $CONTROL_REPS; quiet class 42-44, healthy >= 34.9)"
sibling_stamp "control-pre" "anchor"
pre="$(probe)"; echo "[$(date -u +%FT%TZ)] control probe-pre=${pre}s class=$(classify "$pre")" >> "$OUT/probes.log"
t0=$(date +%s)
timeout 1800 env LD_LIBRARY_PATH="$BIN_DIR:${LD_LIBRARY_PATH:-}" "$BIN_DIR/llama-bench" -m "$MODEL" -r "$CONTROL_REPS" -ngl 99 -fa 1 -p 512 -n 128 \
    > "$OUT/bench_control.log" 2>&1
rc=$?
t1=$(date +%s)
post="$(probe)"; echo "[$(date -u +%FT%TZ)] control probe-post=${post}s class=$(classify "$post")" >> "$OUT/probes.log"
sibling_stamp "control-post" "anchor"
# leading-numeric extraction (the +/- dev tail breaks arithmetic)
ctl="$(grep -oE 'tg128[^0-9]*[0-9]+\.?[0-9]*' "$OUT/bench_control.log" 2>/dev/null | head -1 | grep -oE '[0-9]+\.?[0-9]*$')"
echo "control,anchor,$pre,$post,${ctl:-PARSE-FAIL},$((t1 - t0)),$rc" > "$OUT/control_index.csv"
log "control rc=$rc tg128=${ctl:-PARSE-FAIL} probes=${pre}/${post}s"
if [ "$rc" != 0 ] || [ -z "$ctl" ]; then
    log "PREFLIGHT-FAIL: control arm rc=$rc tg128='${ctl:-none}' — device/protocol failure, NOT running cells (evidence kept)"
    exit 2
fi
CTL_V="$ctl"
awk -v v="$CTL_V" 'BEGIN{exit !(v+0 < 34.9)}' && WINDOW_CAP="REPORT-ONLY(control ${CTL_V} < 34.9 healthy floor)" || WINDOW_CAP=""
[ -n "$WINDOW_CAP" ] && log "WINDOW-SUSPECT: $WINDOW_CAP — verdicts capped REPORT-ONLY"
echo "window_cap=$WINDOW_CAP" >> "$OUT/window_class.txt"

# ---- cells ----
echo "cell,arm,mode,np,ctx_slot,ctxarg,n_ctx_slot,prompt_n,n_predict,per_slot_tps,agg_tps,concurrency_ratio,probe_pre,probe_post,pre_class,post_class,sibling,wall_s,tokens_sha,rc_load,rc_client,tok_per_J,census_nsnp,census_fatotal,census_state,envknobs" > "$OUT/cell_index.csv"
ABORT=0
PARTIAL=0
run_arm() { # $1=cell $2=label $3=arm $4=mode $5=np $6=ctx_slot $7=predict $8=prompt_file $9=debug
    local cell="$1" label="$2" arm="$3" mode="$4" np="$5" ctxs="$6" pred="$7" pf="$8" dbg="$9"
    local ctxarg=$(( np * ctxs ))
    local AD="$OUT/$cell"; mkdir -p "$AD"
    local sib pre post lrc crc ncs agg per ratio sha envk tj nsnp fatot cstate wall t0 t1
    # GPU-free wait: a sibling llama- proc resident blocks the 11 GB model load
    # (VRAM collision class — OUT-remaining-1 control-fail lesson). Wait <= 300s.
    local gw=0
    while [ -n "$(sibling_check)" ] && [ "$gw" -lt 30 ]; do sleep 10; gw=$((gw+1)); done
    [ "$gw" -ge 30 ] && log "GPU-WAIT: sibling still resident after 300s at $label — starting anyway (honest stamp)"
    sib="$(sibling_stamp "$label-pre" "$cell")"
    pre="$(probe)"; echo "[$(date -u +%FT%TZ)] $label probe-pre=${pre}s class=$(classify "$pre")" >> "$OUT/probes.log"
    t0=$(date +%s.%N)
    pw_start "$AD/$label.pw"
    start_server "$np" "$ctxarg" "$AD/server_$label.log" "$AD" "$mode" "$dbg"
    lrc=$?
    crc=NA; agg=""; per=""; ratio="NA"; sha=""
    if [ "$lrc" = 0 ]; then
        python3 "$CLIENT" --url "http://127.0.0.1:$PORT/completion" --prompt-file "$pf" \
            --n "$np" --n-predict "$pred" --out-dir "$AD" --label "$label" --timeout 2400 \
            > "$AD/${label}_stdout.json" 2> "$AD/${label}_stderr.txt"
        crc=$?
        # per/agg/ratio/sha: whitespace-split (per uses '/' separators; '-' = empty marker)
        read -r per agg ratio sha < <(python3 -c "
import json
try:
    s=json.load(open('$AD/${label}_summary.json'))
    tps=[float(r.get('predicted_per_second') or 0) for r in s.get('per_slot',[])]
    shas=[r.get('tokens_sha','') for r in s.get('per_slot',[]) if r.get('tokens_sha')]
    per_s='/'.join(f'{t:.2f}' for t in tps) if tps else 'NA'
    agg_s=str(round(sum(tps),3)) if tps else 'NA'
    print(per_s, agg_s, s.get('concurrency_ratio','NA'), (shas[0] if shas else '-'))
except Exception:
    print('NA NA NA -')
")
        [ "$sha" = "-" ] && sha=""
        [ "$per" = "NA" ] && { per=""; agg=""; ratio="NA"; }
    fi
    t1=$(date +%s.%N)
    # tokens for tok/J = sum of predicted_n (from per-slot summary) — recompute robustly
    tj_in="$(python3 -c "
import json
try:
    s=json.load(open('$AD/${label}_summary.json'))
    print(sum(int(r.get('predicted_n') or 0) for r in s.get('per_slot',[])))
except Exception:
    print(0)
")"
    tj="$(pw_stop "$AD/$label.pw" "$tj_in")"
    stop_pid "$AD/last.pid"
    post="$(probe)"; echo "[$(date -u +%FT%TZ)] $label probe-post=${post}s class=$(classify "$post")" >> "$OUT/probes.log"
    sib2="$(sibling_stamp "$label-post" "$cell")"
    ncs="$(grep -oE 'n_ctx_slot = [0-9]+' "$AD/server_$label.log" 2>/dev/null | head -1 | grep -oE '[0-9]+$')"
    envk="$(tr '\n' ';' < "$AD/server_$label.env.txt" 2>/dev/null | cut -c1-120)"
    pn=""
    [ "$crc" = 0 ] && pn="$(python3 -c "
import json
try:
    s=json.load(open('$AD/${label}_summary.json'))
    print(s['per_slot'][0].get('prompt_n') or '')
except Exception:
    print('')
")"
    wall="$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%d", b - a}')"
    # census parse (DEBUG arms)
    if [ "$dbg" = 1 ]; then
        fatot="$(grep -c '\[FA-SPARSE\]' "$AD/server_$label.log" 2>/dev/null || true)"; fatot="${fatot:-0}"
        if [ "$np" = "1" ]; then
            # np1: the ns=1 path carries NO ns= field (the W1-W3 proven format,
            # fattn-sparse.cpp:663 vs the multi-stream :556) — every [FA-SPARSE]
            # line IS an ns=1 firing; the ns= grep below is a format artifact.
            nsnp="$fatot"
        else
            nsnp="$(grep '\[FA-SPARSE\]' "$AD/server_$label.log" 2>/dev/null | grep -cE "ns=$np([^0-9]|$)" || true)"; nsnp="${nsnp:-0}"
        fi
        cstate="$( [ "$mode" = "treat" ] && { [ "$nsnp" -ge 50 ] && echo FIRED || { [ "$nsnp" -gt 0 ] && echo PARTIAL || echo INERT; }; } || { [ "$fatot" = 0 ] && echo SILENT || echo "UNEXPECTED-fa$fatot"; } )"
        grep '\[FA-SPARSE\]' "$AD/server_$label.log" 2>/dev/null | head -3 > "$AD/${label}_fa_sample.txt"
    else
        nsnp=""; fatot=""; cstate=""
    fi
    echo "$cell,$label,$mode,$np,$ctxs,$ctxarg,${ncs:-NONE},${pn:-NONE},$pred,${per:-NONE},${agg:-NONE},$ratio,$pre,$post,$(classify "$pre"),$(classify "$post"),$sib/$sib2,$wall,${sha:-NONE},$lrc,$crc,$tj,$nsnp,$fatot,$cstate,\"$envk\"" >> "$OUT/cell_index.csv"
    log "ARM $label DONE mode=$mode rc_load=$lrc rc_client=$crc agg=${agg:-NONE} probes=$pre/$post wall=${wall}s census=[$nsnp/$fatot/$cstate] tokJ=$tj sibling=[$sib/$sib2]"
    if [ "$lrc" = 2 ]; then
        log "WEDGE-SUSPECT at $label — aborting campaign (rc=4; NO unbind stacking)"
        touch "$OUT/WEDGE-ABORT-$label"
        exit 4
    fi
    # AGGREGATE abort floor (D7 rule — device stall; NOT per-slot)
    if [ -n "$agg" ] && echo "$agg" | grep -qE '^[0-9]+\.?[0-9]*$' && awk -v a="$agg" -v f="$ABORT_FLOOR_AGG" 'BEGIN{exit !(a+0 < f+0)}'; then
        log "ABORT: $label aggregate ${agg} < ${ABORT_FLOOR_AGG} (device-stall floor) — remaining arms skipped, data kept"
        ABORT=1
    fi
    return "$lrc"
}

for spec in $CELLS; do
    [ "$ABORT" = 1 ] && { log "campaign aborted (floor) — data kept"; break; }
    IFS=: read -r cell np ctxs <<< "$spec"
    CELL_T0=$(date +%s)
    CTXARG=$(( np * ctxs ))
    PREFILL_TOK=$(( ctxs * np ))
    EST_S=$(( (PREFILL_TOK / PREFILL_RATE + 90) * 5 ))
    REMAIN=$(( HARD_STOP - $(date +%s) ))
    if [ "$EST_S" -gt $(( REMAIN * 9 / 10 )) ]; then
        log "TIME-DROP: $cell est ${EST_S}s > 0.9 x remaining ${REMAIN}s — stamping DEFERRED-TIME (pre-registered rule)"
        echo "$cell,TIME-DROP,defer,,,,$EST_S,$REMAIN,,,,,,,DEFERRED-TIME,,,,,,," >> "$OUT/cell_index.csv"
        PARTIAL=1
        continue
    fi
    CD="$OUT/$cell"; mkdir -p "$CD"
    PF="$CD/prompt.txt"
    log "CELL $cell START (np=$np ctx_slot=$ctxs -c $CTXARG prompt=$((ctxs - N_PREDICT)) n_predict=$N_PREDICT est=${EST_S}s remain=${REMAIN}s)"
    build_prompt "$((ctxs - N_PREDICT))" "$PF"
    # census arms (mechanism gates — PREREG §4)
    run_arm "$cell" "cen_treat" "cen_treat" "treat" "$np" "$ctxs" "$CEN_PREDICT_TREAT" "$PF" 1
    run_arm "$cell" "cen_ctrl"  "cen_ctrl"  "ctrl"  "$np" "$ctxs" "$CEN_PREDICT_CTRL" "$PF" 1
    # rate arms A-B-A (+ piggyback)
    PASSES="off_a1 on_b off_a2"
    echo "$PIGGYBACK" | grep -qw "$cell" && PASSES="$PASSES on_b2"
    for arm in $PASSES; do
        [ "$ABORT" = 1 ] && break
        case $arm in
            off_a1|off_a2) MODE=ctrl;;
            on_b|on_b2) MODE=treat;;
        esac
        run_arm "$cell" "${arm}_${cell}" "$arm" "$MODE" "$np" "$ctxs" "$N_PREDICT" "$PF" 0
        lrc=$?
        # violator protocol: rate-arm post-probe non-QUIET -> re-run ONCE (_r2), replacement only if QUIET
        if [ "$lrc" = 0 ]; then
            postcls="$(tail -1 "$OUT/cell_index.csv" | awk -F, '{print $16}')"
            if [ "$postcls" != "QUIET" ]; then
                log "VIOLATOR: ${arm}_${cell} post-class=$postcls — one re-run (_r2, pre-registered replacement)"
                run_arm "$cell" "${arm}_${cell}_r2" "${arm}" "$MODE" "$np" "$ctxs" "$N_PREDICT" "$PF" 0
                rlrc=$?
                rc2cls="$(tail -1 "$OUT/cell_index.csv" | awk -F, '{print $16}')"
                if [ "$rc2cls" != "QUIET" ]; then
                    log "STANDING VIOLATION at ${arm}_${cell} — cell DEFER-stamped (never laundered)"
                    echo "$cell,${arm}_${cell},DEFER,,,,,,,DEFER,,,,STANDING-VIOLATION,,,,,," >> "$OUT/cell_index.csv"
                fi
            fi
        fi
        # per-cell outer bound
        if [ $(( $(date +%s) - CELL_T0 )) -gt $(( CELL_BOUND_MIN * 60 )) ]; then
            log "cell $cell exceeded ${CELL_BOUND_MIN}min outer bound — moving on (PARTIAL)"
            PARTIAL=1
            break
        fi
    done
    log "CELL $cell complete"
done

log "campaign arms complete — verdict computation"
PARTIAL_FLAG=""
[ "$PARTIAL" = 1 ] && PARTIAL_FLAG="--partial"
python3 "$BASE/w4ext_verdict.py" "$OUT" $PARTIAL_FLAG > "$OUT/ext_verdict.txt" 2>&1
cat "$OUT/ext_verdict.txt"
[ -n "$PARTIAL_FLAG" ] && touch "$OUT/PARTIAL"
log "W4-EXT CAMPAIGN COMPLETE (window_class_trigger=$WINDOW_CLASS cap='$WINDOW_CAP' partial=$PARTIAL)"
touch "$OUT/campaign.done"
exit 0
