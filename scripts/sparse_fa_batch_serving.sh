#!/bin/bash
# sparse_fa_batch_serving.sh — batch-serving sparse-FA campaign (W4/W5 lane).
# Record: results/sparse-fa-serving/ (PLAN.md = pre-registered decision rules).
#
# Phases (pre-registration D1, frozen):
#   pitcheck  — trivial-kernel preflight, -c/-np geometry calibration (stamps
#               n_ctx_slot per geometry), W2-kernel census spot, archgate
#               baseline stamp, parser dry-run fixtures, df. NO verdict data.
#   census    — phase S structural discrimination (NO window gate): positive
#               control (1 slot, DEBUG=1, expect [FA-SPARSE] > 0) + N-slot
#               DEBUG arms (N=2,4 @ 8k/slot) with N concurrent clients.
#               Discriminates H1-INERT (T>1 blocks the path; fa_lines~0 while
#               concurrent) vs H2-FIRES (fa_lines>0; concurrency_ratio tells
#               serialized ~1.0 vs concurrent ~N). Mechanism evidence: lands
#               regardless of window class; timing from it is DIRECTIONAL.
#   campaign  — probe-gated hunt (W2-amend pattern: 2 consecutive <=QUIET_PROBE
#               at POLL_S cadence; hunt horizon WAIT_MINUTES; deadline
#               <=STABLE_PROBE report-only, else DEFER rc=3) then per-cell
#               A-B-A (SPARSE_FA 0/1/0, N concurrent clients, n_predict=128).
#               Cell order C0 C2 C3 C4 C1 (information-value priority).
#   verdict   — re-run the verdict parser over an existing OUT tree.
#
# Detached launch (host-ops): OUT_ROOT=... timeout 25 ssh ... 'setsid nohup
#   ./sparse_fa_batch_serving.sh campaign >campaign.log 2>&1 </dev/null &'
# Verify in a SEPARATE ssh call. Env overrides: OUT_ROOT MODEL PORT WAIT_MINUTES
#   STABLE_WAIT_MINUTES POLL_S QUIET_PROBE STABLE_PROBE CELLS N_PREDICT ARMS
set -uo pipefail
PHASE="${1:-pitcheck}"
OUT_ROOT="${OUT_ROOT:-$HOME/arc-infer-sparse-serving}"
TREE="$HOME/llama.cpp_mainline"
BIN="$TREE/build-sycl/bin"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
PORT="${PORT:-8198}"
WAIT_MINUTES="${WAIT_MINUTES:-120}"        # pre-registered hunt horizon (D1)
STABLE_WAIT_MINUTES="${STABLE_WAIT_MINUTES:-15}"
POLL_S="${POLL_S:-120}"
QUIET_PROBE="${QUIET_PROBE:-6.2}"          # era-B quiet ceiling (D1)
STABLE_PROBE="${STABLE_PROBE:-8.7}"        # deadline: report-only if <= this (D1)
N_PREDICT="${N_PREDICT:-128}"
CELLS="${CELLS:-C0 C2 C3 C4 C1}"
BASE="$(dirname "$(readlink -f "$0")")"
CLIENT="$BASE/sparse_fa_batch_client.py"
VERDICT_PY="$BASE/sparse_fa_batch_verdict.py"

# cell table: name -> "Nslots per_slot_ctx"  (PLAN §2; C4 stretch, pitcheck-gated)
cell_N()      { case "$1" in C0) echo 1;; C1) echo 2;; C2) echo 4;; C3) echo 2;; C4) echo 4;; esac; }
cell_CTX()    { case "$1" in C0|C1|C2) echo 8192;; C3|C4) echo 32768;; esac; }
cell_dir()    { echo "$OUT_ROOT/p-$1"; }

mkdir -p "$OUT_ROOT"
LOGF="$OUT_ROOT/$PHASE.log"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOGF"; }
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
classify() {
    awk -v v="$1" 'BEGIN{
        if (v+0 <= 6.2)       print "QUIET";
        else if (v+0 <= 8.7)  print "MARGINAL";
        else if (v+0 <= 13.0) print "DEGRADED";
        else                  print "CONTENDED";
    }'
}

# --- co-tenant stamp (PLAN §5; stamped, NOT auto-voiding) ---------------------
# archgate = chunker arch_gate harness family; sibling = the F1-retry lane
# (fep2_knob_ab.sh) dispatched into this window per parent steering 2026-12-11
# ~05:4xZ — ps-check before every arm, sibling_active stamped per arm, overlap
# recorded not auto-voiding (the 6.2 bar + class stamps decide).
archgate_stamp() { # $1=label -> appends to $2/stamps.log ; prints yes/no
    local label="$1" outdir="$2" newest procs sib
    newest="$(ls -dt "$HOME"/.archgate/run.*/ 2>/dev/null | head -1)"
    procs="$(pgrep -af '[a]rch_gate|[r]emote_runner' 2>/dev/null | head -3)"
    sib="$(pgrep -af '[k]nob_ab|[f]ep2' 2>/dev/null | head -3)"
    local active=no
    if [ -n "$newest" ]; then
        # a run dir modified within the last 10 minutes = genuine activity
        if [ -n "$(find "$newest" -maxdepth 0 -mmin -10 2>/dev/null)" ]; then active=yes; fi
    fi
    [ -n "$procs" ] && active=yes
    local sibv=no; [ -n "$sib" ] && sibv=yes
    echo "[$(date -u +%FT%TZ)] $label archgate_active=$active sibling_active=$sibv newest_run=${newest:-none} procs=${procs:-none} sib_procs=${sib:-none}" \
        >> "$outdir/stamps.log"
    echo "$active"
}

HWMON="$(dirname "$(ls /sys/class/drm/card*/device/hwmon/*/energy2_input 2>/dev/null | head -1)")"
POWER_OK=1
{ [ -n "${HWMON:-}" ] && [ -r "$HWMON/energy2_input" ]; } || POWER_OK=0

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

SAMPLER_PID=""
sampler_start() { # $1 = FULL output path for the energy csv
    [ "$POWER_OK" = 1 ] || return 0
    ( while :; do
        printf '%s %s %s\n' "$(date +%s.%N)" "$(cat "$HWMON/energy1_input")" "$(cat "$HWMON/energy2_input")"
        sleep 1
      done > "$1" ) &
    SAMPLER_PID=$!
}
sampler_stop() {
    [ -n "$SAMPLER_PID" ] || return 0
    kill "$SAMPLER_PID" 2>/dev/null || true
    wait "$SAMPLER_PID" 2>/dev/null || true
    SAMPLER_PID=""
}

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

# start_batch_server <gate> <debug> <nslots> <ctx_total> <logfile> <outdir>
# NB: never reassigns the global OUT (the 2026-12-11 pre-launch review caught
# it misrouting census/campaign index CSVs); the pid file path is explicit.
LAST_PIDFILE=""
start_batch_server() {
    local g="$1" dbg="$2" np="$3" ctx="$4" lg="$5" outdir="$6"
    local pidf="$outdir/last.pid"
    GGML_SYCL_SPARSE_FA=$g GGML_SYCL_SPARSE_FA_DEBUG=$dbg GGML_SYCL_FEP2=0 \
    "$BIN/llama-server" -m "$MODEL" -ngl 99 -fa on -c "$ctx" -np "$np" \
        --port "$PORT" --host 127.0.0.1 --no-webui \
        > "$lg" 2>&1 < /dev/null &
    echo $! > "$pidf"
    LAST_PIDFILE="$pidf"
    sleep 3
    local pid; pid="$(cat "$pidf")"
    if [ -r "/proc/$pid/environ" ]; then
        tr '\0' '\n' < "/proc/$pid/environ" | grep -E "^GGML_SYCL_(SPARSE_FA|TOP_K_MASK|FEP2)" \
            > "$outdir/$(basename "$lg" .log).env.txt" 2>/dev/null || echo "env-capture-failed" > "$outdir/$(basename "$lg" .log).env.txt"
    fi
    wait_health 480 "$pidf"
}

# orphan safety net (host-ops rule): explicit stops remain primary; this catches
# a script death mid-arm so no server holds VRAM for the next phase
trap '[ -n "${LAST_PIDFILE:-}" ] && stop_pid "$LAST_PIDFILE"' EXIT

# build_prompt <target_tokens> <outfile> [reps]  (W1 pattern: 5.78 B/tok)
BASE_TEXT='Speculative decoding accelerates inference by drafting several candidate tokens with a small draft model and verifying them in parallel with the target model. The verification step runs one forward pass over the whole draft batch, so the cost of verifying k draft tokens is close to the cost of verifying one. Acceptance depends on how often the draft tokens agree with the target model distribution; temperature zero makes the target distribution deterministic. Sparse attention reduces the memory traffic of the attention step by gathering only the key-value rows that the indexer selects, instead of streaming the whole cache. '
BASE_LEN=${#BASE_TEXT}
build_prompt() {
    local target="$1" outf="$2" reps="${3:-}"
    [ -z "$reps" ] && reps=$(( target * 578 / 100 / BASE_LEN )); [ "$reps" -lt 1 ] && reps=1
    python3 -c "
base = '''$BASE_TEXT'''
reps = int('$reps')
open('$outf', 'w').write(base * reps)
print('prompt built: reps=%d bytes=%d' % (len(base) * reps, len(base) * reps))" >/dev/null
}

stack_stamp() { # $1=phase-name $2=outfile
    {
        echo "=== sparse_fa_batch_serving stamp phase=$1 host=$(hostname) date=$(date -u +%FT%TZ)"
        echo "tree_head=$(git -C "$TREE" rev-parse HEAD) branch=$(git -C "$TREE" branch --show-current)"
        echo "kernel=$(uname -r) compute-runtime=$(dpkg-query -W -f='${Version}' libze1 2>/dev/null || echo unknown)"
        echo "model=$(basename "$MODEL") model_sha=$(sha256sum "$MODEL" | cut -c1-16)"
        echo "server_sha=$(sha256sum "$BIN/llama-server" | cut -c1-16) lib_sha=$(sha256sum "$BIN/libggml-sycl.so.1.2.0" | cut -c1-16)"
        echo "port=$PORT power=$POWER_OK ($HWMON) wait_minutes=$WAIT_MINUTES poll_s=$POLL_S quiet_probe=$QUIET_PROBE stable_probe=$STABLE_PROBE"
        echo "fep2_policy=GGML_SYCL_FEP2=0 explicit on every arm (D1 §0; env dominance, F1-retry D13 precedent)"
    } > "$2"
}

# ===========================================================================
case "$PHASE" in

pitcheck)
    OUT="$OUT_ROOT/pitcheck"; mkdir -p "$OUT"
    stack_stamp pitcheck "$OUT/stack.txt"
    log "PITCHECK start: df + trivial-kernel preflight + geometry calibration + W2 census spot"
    df -h / > "$OUT/df.txt" 2>&1
    archgate_stamp pitcheck-baseline "$OUT" | tee -a "$OUT/stamps.log"

    # (1) trivial SYCL kernel preflight (host-ops rule: RUN a kernel, not enumerate)
    log "pitcheck: trivial SYCL kernel preflight (llama-bench -r 1 -p 8 -n 1)"
    timeout 900 "$BIN/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 -p 8 -n 1 \
        > "$OUT/preflight.log" 2>&1
    rc=$?
    echo "preflight rc=$rc" | tee -a "$OUT/progress.log"
    if [ "$rc" != 0 ]; then log "PREFLIGHT-FAIL rc=$rc — device/protocol failure; evidence kept"; exit 4; fi

    # (2) geometry calibration: -c total -> stamped n_ctx_slot per (N, ctx) geometry
    log "pitcheck: geometry calibration (-c semantics: total-split vs per-slot)"
    echo "geom,np,ctx_arg,n_ctx_slot_stamped,kv_unified,stamped,load_rc" > "$OUT/calibration.csv"
    for geom in "1 8192" "2 8192" "4 8192" "2 32768" "4 32768"; do
        set -- $geom; NP=$1; TCTX=$2
        CTXARG=$((NP * TCTX))
        LABEL="cal_np${NP}_ctx${TCTX}"
        log "pitcheck: calibrating $LABEL (-np $NP -c $CTXARG, target n_ctx_slot=$TCTX)"
        pre="$(probe)"; echo "$LABEL probe-pre=${pre}s" >> "$OUT/probes.log"
        sampler_start "$OUT/$LABEL.energy.csv"
        start_batch_server 0 0 "$NP" "$CTXARG" "$OUT/server_$LABEL.log" "$OUT"
        lrc=$?
        stop_pid "$OUT/last.pid"
        sampler_stop
        post="$(probe)"; echo "$LABEL probe-post=${post}s" >> "$OUT/probes.log"
        ncs="$(grep -oE "n_ctx_slot = [0-9]+" "$OUT/server_$LABEL.log" 2>/dev/null | head -1 | grep -oE "[0-9]+$")"
        kvu="$(grep -oE "kv_unified = '[a-z]+'" "$OUT/server_$LABEL.log" 2>/dev/null | head -1)"
        ok=no; [ "$ncs" = "$TCTX" ] && ok=yes
        echo "$geom,$NP,$CTXARG,${ncs:-NONE},${kvu:-NONE},$ok,$lrc" >> "$OUT/calibration.csv"
        log "pitcheck: $LABEL load_rc=$lrc n_ctx_slot=${ncs:-NONE} target=$TCTX match=$ok probes=${pre}/${post}s"
        if [ "$lrc" != 0 ] || [ "$ok" != yes ]; then
            log "pitcheck: CALIBRATION-ISSUE $LABEL — record the mapping; campaign cells using this geometry need the adjusted -c (or are dropped if OOM/load-fail)"
        fi
    done

    # (3) W2-kernel census spot (tree sanity on THIS build: TOP_K_MASK fused active)
    log "pitcheck: W2 census spot (SCHED_DEBUG=2 tiny arm; expect TOP_K_MASK=10/dump on SYCL0)"
    GGML_SCHED_DEBUG=2 timeout 900 "$BIN/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 \
        -p 64 -n 8 > "$OUT/w2_census_spot.log" 2>&1
    tk="$(grep -c "TOP_K_MASK" "$OUT/w2_census_spot.log" 2>/dev/null)"; tk="${tk:-0}"
    tksycl="$(grep "TOP_K_MASK" "$OUT/w2_census_spot.log" 2>/dev/null | grep -c "SYCL0")"; tksycl="${tksycl:-0}"
    echo "w2_census_spot: TOP_K_MASK mentions=$tk on-SYCL0=$tksycl (expect >0; W2 e2e precedent: 10/dump on SYCL0)" \
        | tee -a "$OUT/progress.log"

    # (4) parser dry-run fixtures (real-shaped lines; the W1/W2 lesson: dry-run
    #     gate logic against real log lines BEFORE launch — a misfiring gate burns windows)
    if [ -f "$VERDICT_PY" ]; then
        log "pitcheck: parser dry-run on fixture OUT tree"
        FIX="$OUT/parser_fixture"; mkdir -p "$FIX"
        python3 "$VERDICT_PY" --fixture "$FIX" 2>&1 | tail -5 | tee -a "$OUT/progress.log"
    else
        log "pitcheck: verdict parser not present yet — dry-run deferred to census phase"
    fi

    # (5) real server-log line-format confirmation (read-only; existing W1 logs)
    grep -h -m1 "n_ctx_slot" "$HOME"/arc-infer-sparsefa/w1f/server*.log 2>/dev/null \
        | head -2 > "$OUT/realline_format.txt" || echo "no-prior-server-logs-found" > "$OUT/realline_format.txt"
    log "PITCHECK COMPLETE (see $OUT/calibration.csv + progress.log)"
    touch "$OUT/pitcheck.done"
    ;;

census)
    OUT="$OUT_ROOT/census"; mkdir -p "$OUT"
    stack_stamp census "$OUT/stack.txt"
    log "CENSUS start (phase S — mechanism evidence, NO window gate; timing DIRECTIONAL)"
    archgate_stamp census-start "$OUT"

    # positive control: 1 slot, DEBUG=1 — expect [FA-SPARSE] > 0 (W1 stage-B precedent)
    CTX_SLOT=8192
    PF="$OUT/prompt_8k.txt"; build_prompt "$((CTX_SLOT - 32))" "$PF"
    echo "label,rc_load,rc_client,fa_lines,overflow,n_ctx_slot,concurrency_ratio,archgate,probes" > "$OUT/census_index.csv"
    for np in 1 2 4; do
        label="census_np${np}"
        cdir="$OUT/$label"; mkdir -p "$cdir"
        ctxarg=$((np * CTX_SLOT))
        log "census: arm $label (-np $np -c $ctxarg, DEBUG=1, n_predict=32, $np concurrent clients)"
        pre="$(probe)"; echo "$(date -u +%FT%TZ) $label probe-pre=${pre}s class=$(classify "$pre")" >> "$OUT/probes.log"
        ag="$(archgate_stamp "$label-pre" "$cdir")"
        sampler_start "$cdir/$label.energy.csv"
        start_batch_server 1 1 "$np" "$ctxarg" "$cdir/server.log" "$cdir"
        lrc=$?
        t0=$(date +%s.%N)
        python3 "$CLIENT" --url "http://127.0.0.1:$PORT/completion" --prompt-file "$PF" \
            --n "$np" --n-predict 32 --out-dir "$cdir" --label "$label" --timeout 1200 \
            > "$cdir/client_stdout.json" 2>"$cdir/client_stderr.txt"
        crc=$?
        t1=$(date +%s.%N)
        stop_pid "$cdir/last.pid"
        sampler_stop
        post="$(probe)"; echo "$(date -u +%FT%TZ) $label probe-post=${post}s class=$(classify "$post")" >> "$OUT/probes.log"
        ag2="$(archgate_stamp "$label-post" "$cdir")"
        fa="$(grep -c "\[FA-SPARSE\]" "$cdir/server.log" 2>/dev/null)"; fa="${fa:-0}"
        ovf="$(grep -c "OVERFLOW" "$cdir/server.log" 2>/dev/null)"; ovf="${ovf:-0}"
        ncs="$(grep -oE "n_ctx_slot = [0-9]+" "$cdir/server.log" 2>/dev/null | head -1 | grep -oE "[0-9]+$")"
        ratio="$(python3 -c "import json;print(json.load(open('$cdir/${label}_summary.json'))['concurrency_ratio'])" 2>/dev/null || echo NA)"
        echo "$label,$lrc,$crc,$fa,$ovf,${ncs:-NONE},$ratio,$ag/$ag2,$pre/$post" >> "$OUT/census_index.csv"
        log "census: $label DONE fa_lines=$fa overflow=$ovf n_ctx_slot=${ncs:-NONE} ratio=$ratio probes=${pre}/${post} class=$(classify "$pre")/$(classify "$post")"
    done
    # census verdict (mechanism discrimination)
    python3 - "$OUT" <<'EOF' | tee "$OUT/census_verdict.txt"
import csv, sys, os
out = sys.argv[1]
rows = {}
try:
    with open(os.path.join(out, "census_index.csv")) as f:
        for r in csv.DictReader(f):
            rows[r["label"]] = r
except FileNotFoundError:
    print("VERDICT: NO-DATA"); raise SystemExit
def num(v):
    try: return float(v)
    except (TypeError, ValueError): return None
ctl = rows.get("census_np1")
pos = ctl and (num(ctl.get("fa_lines")) or 0) > 0
print(f"positive_control(1 slot): fa_lines={ctl.get('fa_lines') if ctl else 'MISSING'} => {'FIRES (positive)' if pos else 'NOT-FIRING (control FAIL — census void)'}")
for np in ("2", "4"):
    r = rows.get(f"census_np{np}")
    if not r: continue
    fa, ratio = num(r.get("fa_lines")) or 0, num(r.get("concurrency_ratio"))
    n = int(np)
    if not pos:
        v = "CONTROL-FAIL"
    elif fa == 0 and ratio and ratio > 0.7 * n:
        v = "H1-INERT (concurrent T>1 ubatches block the path; no [FA-SPARSE] while concurrent)"
    elif fa > 0 and ratio and ratio < 1.3:
        v = "H2-SERIALIZED (path fires per T=1 ubatch but slots tile the wall — no true concurrency)"
    elif fa > 0:
        v = "H2-CONCURRENT (path fires AND walls overlap — true concurrent KV reads)"
    else:
        v = f"INCONCLUSIVE (fa={fa} ratio={ratio}) — inspect server logs"
    print(f"np={np}: fa_lines={fa} ratio={ratio} => {v}")
EOF
    log "CENSUS COMPLETE: $(tr '\n' ' ' < "$OUT/census_verdict.txt")"
    touch "$OUT/census.done"
    ;;

campaign)
    OUT="$OUT_ROOT/campaign"; mkdir -p "$OUT"
    stack_stamp campaign "$OUT/stack.txt"
    log "CAMPAIGN start: hunt horizon ${WAIT_MINUTES}min, quiet<=${QUIET_PROBE}s x2 @ ${POLL_S}s, deadline stable<=${STABLE_PROBE}s report-only else DEFER rc=3"
    archgate_stamp campaign-start "$OUT"

    # ---- hunt phase (W2-amend pattern, frozen D1 rules) ----
    DEADLINE=$(( $(date +%s) + WAIT_MINUTES * 60 ))
    STABLE_DEADLINE=$(( DEADLINE + STABLE_WAIT_MINUTES * 60 ))
    consec=0; WINDOW_CLASS=""
    while :; do
        p="$(probe)"; cls="$(classify "$p")"
        echo "[$(date -u +%FT%TZ)] hunt-probe: ${p}s class=$cls consec=$consec" >> "$OUT/probes.log"
        log "hunt-probe ${p}s class=$cls (consec_quiet=$consec)"
        if awk "BEGIN{exit !($p <= $QUIET_PROBE)}"; then consec=$((consec + 1)); else consec=0; fi
        if [ "$consec" -ge 2 ]; then
            WINDOW_CLASS=QUIET
            log "QUIET WINDOW DETECTED — launching campaign cells"
            break
        fi
        now=$(date +%s)
        if [ "$now" -ge "$DEADLINE" ]; then
            if awk "BEGIN{exit !($p <= $STABLE_PROBE)}"; then
                WINDOW_CLASS=STABLE-REPORT-ONLY
                log "deadline; probe ${p}s <= ${STABLE_PROBE}s => REPORT-ONLY campaign (class stamped per arm)"
                break
            fi
            if [ "$now" -ge "$STABLE_DEADLINE" ]; then
                log "DEFERRED rc=3: no quiet window within ${WAIT_MINUTES}min and no stable probe by $(date -u -d "@$STABLE_DEADLINE" +%FT%TZ) (last ${p}s class=$cls)"
                hp="$(grep -c hunt-probe "$OUT/probes.log" 2>/dev/null)"; hp="${hp:-0}"
                echo "DEFERRED-NO-WINDOW last_probe=${p}s class=$cls $(date -u +%FT%TZ) hunt_probes=$hp" > "$OUT/deferred.txt"
                exit 3
            fi
            log "deadline; probe ${p}s > ${STABLE_PROBE}s — hunting stable until $(date -u -d "@$STABLE_DEADLINE" +%FT%TZ)"
        fi
        sleep "$POLL_S"
    done
    echo "window_class_trigger=$WINDOW_CLASS" > "$OUT/window_class.txt"

    # ---- cells ----
    echo "cell,arm,gate,np,ctx_slot_arg,n_ctx_slot,prompt_n,per_slot_tps,agg_tps,concurrency_ratio,probe_pre,probe_post,pre_class,post_class,archgate,wall_s,tokens_sha,rc" > "$OUT/cell_index.csv"
    ABORT=0; CONSEC_HIGH=0
    CELL_BOUND_MIN="${CELL_BOUND_MIN:-30}"   # D1 outer bound: per-cell <= 30 min
    for CELL in $CELLS; do
        [ "$ABORT" = 1 ] && { log "campaign aborted (window) — data kept"; break; }
        CELL_T0=$(date +%s)
        NP="$(cell_N "$CELL")"; TCTX="$(cell_CTX "$CELL")"
        CD="$(cell_dir "$CELL")"; mkdir -p "$CD"
        CTXARG=$((NP * TCTX))
        PF="$CD/prompt.txt"; build_prompt "$((TCTX - N_PREDICT))" "$PF"
        for pass in 1 2 3; do
            case $pass in 1) GATE=0; ARM=off_a1;; 2) GATE=1; ARM=on_b;; 3) GATE=0; ARM=off_a2;; esac
            LABEL="${ARM}_${CELL}"
            if [ -n "${ARMS:-}" ]; then case ",${ARMS}," in *",$LABEL,"*) ;; *) continue;; esac; fi
            log "cell $CELL arm $LABEL (SPARSE_FA=$GATE -np $NP -c $CTXARG n_predict=$N_PREDICT)"
            pre="$(probe)"
            ag="$(archgate_stamp "$LABEL-pre" "$CD")"
            sampler_start "$CD/$LABEL.energy.csv"
            t0=$(date +%s)
            start_batch_server "$GATE" 0 "$NP" "$CTXARG" "$CD/server_$LABEL.log" "$CD"
            lrc=$?
            python3 "$CLIENT" --url "http://127.0.0.1:$PORT/completion" --prompt-file "$PF" \
                --n "$NP" --n-predict "$N_PREDICT" --out-dir "$CD" --label "$LABEL" --timeout 2400 \
                > "$CD/client_stdout.json" 2>"$CD/client_stderr.txt"
            crc=$?
            t1=$(date +%s)
            stop_pid "$CD/last.pid"
            sampler_stop
            post="$(probe)"
            ag2="$(archgate_stamp "$LABEL-post" "$CD")"
            ncs="$(grep -oE "n_ctx_slot = [0-9]+" "$CD/server_$LABEL.log" 2>/dev/null | head -1 | grep -oE "[0-9]+$")"
            row="$(python3 - "$CD" "$LABEL" "$CELL" "$ARM" "$GATE" "$NP" "$CTXARG" "${ncs:-NONE}" "$pre" "$post" "$ag/$ag2" "$((t1 - t0))" "$lrc" "$crc" <<'EOF'
import json, sys, os
cd, label, cell, arm, gate, np, ctxarg, ncs, pre, post, ag, wall, lrc, crc = sys.argv[1:15]
def cls(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "?"
    return "QUIET" if v <= 6.2 else "MARGINAL" if v <= 8.7 else "DEGRADED" if v <= 13.0 else "CONTENDED"
try:
    tps_list, pns, shas, ratio = [], [], [], "NA"
    try:
        s = json.load(open(os.path.join(cd, f"{label}_summary.json")))
        ratio = s.get("concurrency_ratio", "NA")
        for r in s.get("per_slot", []):
            if r.get("predicted_per_second"): tps_list.append(float(r["predicted_per_second"]))
            if r.get("prompt_n"): pns.append(r["prompt_n"])
            if r.get("tokens_sha"): shas.append(r["tokens_sha"])
    except Exception: pass
    agg = round(sum(tps_list), 3) if tps_list else ""
    per = "/".join(f"{t:.2f}" for t in tps_list)
    sha = shas[0] if shas else ""
    pn = pns[0] if pns else ""
    print(f"{cell},{arm},{gate},{np},{ctxarg},{ncs},{pn},{per},{agg},{ratio},{pre},{post},{cls(pre)},{cls(post)},{ag},{wall},{sha},load={lrc};client={crc}")
except Exception as e:
    # fallback row so a probe/parse failure never corrupts the CSV (gate-misfire lesson)
    print(f"{cell},{arm},{gate},{np},{ctxarg},{ncs},?,?,?,?,?,{pre},{post},?,?,'{ag}',{wall},,ROWFAIL={e};load={lrc};client={crc}")
EOF
)"
            echo "$row" >> "$OUT/cell_index.csv"
            log "cell $CELL arm $LABEL done row=[$row]"
            # device-pathology abort (D7 AMENDMENT: the D1 per-slot <5 floor
            # MISFIRED on C2 off_a1 — agg 36.36 t/s, ratio 3.946, all slots
            # rc=0/pred_n=128 complete, but slot3 3.76 < 5 tripped it; 4-slot
            # concurrent legitimately has low per-slot variance, the census
            # already showed np4 per-slot 1.08). The pathology signal is the
            # AGGREGATE (device stall => agg <5), NOT per-slot. Misfiring gate
            # burned run-1's window (post-probe 5.62 QUIET) — the W1/W2 lesson.
            low="$(python3 -c "
try:
    v = float('$(echo "$row" | cut -d, -f9)')
    print('yes' if v < 5 else 'no')
except Exception:
    print('yes')" 2>/dev/null || echo yes)"
            if [ "$low" = yes ]; then
                log "GATE: device-pathology floor (AGGREGATE < 5 t/s = device stall; D7 amendment) violated on $LABEL — ABORT campaign (evidence kept)"
                ABORT=1; break
            fi
            # window-abort rule (D1: 2 consecutive arm-boundary probes > 8.7)
            hi="$(python3 -c "print('yes' if max(float('$pre'), float('$post')) > 8.7 else 'no')" 2>/dev/null || echo no)"
            if [ "$hi" = yes ]; then CONSEC_HIGH=$((CONSEC_HIGH + 1)); else CONSEC_HIGH=0; fi
            if [ "$CONSEC_HIGH" -ge 2 ]; then
                log "GATE: 2 consecutive arm-boundary probes > 8.7s — window gone, abort remaining cells (evidence kept)"
                ABORT=1; break
            fi
        done
        # per-cell outer bound (D1 frozen): hard-stop marker + partial-record
        # semantics — exceeding the bound aborts remaining cells, evidence kept
        cell_el=$(( $(date +%s) - CELL_T0 ))
        if [ "$cell_el" -gt $((CELL_BOUND_MIN * 60)) ]; then
            log "HARD-STOP: cell $CELL exceeded the ${CELL_BOUND_MIN}min outer bound (elapsed ${cell_el}s) — partial-record marker written; aborting remaining cells (D1 outer-bound ceremony)"
            echo "HARD-STOP cell=$CELL elapsed_s=$cell_el bound_min=$CELL_BOUND_MIN $(date -u +%FT%TZ)" > "$CD/hard_stop.txt"
            ABORT=1; break
        fi
    done
    log "CAMPAIGN ARMS COMPLETE (window_class=$WINDOW_CLASS abort=$ABORT) — running verdict parser"
    if [ -f "$VERDICT_PY" ]; then
        python3 "$VERDICT_PY" --out "$OUT" --census "$OUT_ROOT/census" > "$OUT/verdict.txt" 2>&1
        cat "$OUT/verdict.txt"
    fi
    log "probe-post-campaign: $(probe)s" | tee -a "$OUT/probes.log"
    touch "$OUT/campaign.done"
    ;;

verdict)
    OUT="${OUT:-$OUT_ROOT/campaign}"
    python3 "$VERDICT_PY" --out "$OUT" --census "$OUT_ROOT/census" | tee "$OUT/verdict_rerun.txt"
    ;;

*)
    echo "usage: $0 {pitcheck|census|campaign|verdict}" >&2; exit 2;;
esac