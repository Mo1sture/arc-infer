#!/bin/bash
# w4_w2_campaign.sh — WI-2(c): E2E batch A/B verdict-grade re-run of the serving
# lane's C1-C4 cells with the W4 multi-stream knob ON vs OFF.
#
# PRE-REGISTERED (frozen in results/sparse-fa-w4-impl/README.md before data):
# - Probe-gated acquisition: sha256-1GB probe every POLL_S until 2 consecutive
#   <= QUIET_PROBE (6.2s); deadline WAIT_MINUTES -> best STABLE window
#   (<= STABLE_PROBE=12s, class stamped honestly, REPORT-ONLY) or DEFER rc=3.
# - Cells C3 C4 C1 C2 (information-value priority: the 32k discriminating cells
#   first — the design's conditional-win zone), A-B-A per cell:
#     OFF arm: GGML_SYCL_SPARSE_FA=0 GGML_SYCL_SPARSE_FA_T=0 (production baseline)
#     ON  arm: GGML_SYCL_SPARSE_FA=1 GGML_SYCL_SPARSE_FA_T=1 (W4 full path)
#   Rationale (recorded): the serving lane's OFF arm was SPARSE_FA=0, so the C
#   cells stay cross-lane comparable; the ns=1 solo-tail path is bit-identical
#   between the serving lane's ON arm and this ON arm (same code path), so the
#   delta decomposes as W4-bulk-contribution + known-neutral solo-tail effect.
# - W0-class control arm (-p 512 -n 128 -r 3, tg-class anchor; quiet control
#   class 42-44, healthy >= 34.9) as the window-quality anchor; PREFLIGHT-FAIL
#   (rc!=0 or parse-fail) aborts the campaign (device/protocol failure).
# - Probe before/after EVERY arm + class stamps (post-arm stamps = campaign
#   truth; acquisition stamps != campaign truth). Sibling ps-check bracket mesh
#   per arm (overlap RECORDED, not auto-voiding — the bar decides).
# - STRICter verdict rule (user-set): verdict-grade iff EVERY arm post-probe
#   QUIET (<=6.2s, ZERO MARGINAL tolerance) + drift <= 10% + control healthy.
#   Violator protocol (pre-registered replacement sample): a violating arm
#   re-runs ONCE (OUT subdir _r2 suffix on the arm label); the replacement
#   sample is used ONLY if it is QUIET-class; a standing violation => the
#   verdict is NON-GRADE and the cell is DEFERRED-stamped (never laundered).
# - Batch abort floors AGGREGATE-based (D7 misfire lesson): abort remaining
#   arms iff a completed arm's AGGREGATE t/s < 5 (device stall), per-slot
#   floors are NOT used.
# - Determinism piggyback (WI-3): cell C3 carries a 4th arm (on_b2 = on_b
#   config, second session) — tokens_sha(on_b2) == tokens_sha(on_b) is the
#   same-config repetition identity contract. tokens_sha is captured per arm
#   for the on-vs-off match-rate gate (near-tie caveat pre-registered).
#
# Detached: OUT=... setsid nohup ./w4_w2_campaign.sh >w2campaign.log 2>&1 </dev/null &
# Env overrides: OUT MODEL PORT WAIT_MINUTES STABLE_WAIT_MINUTES POLL_S
#   QUIET_PROBE STABLE_PROBE N_PREDICT CELLS CELL_BOUND_MIN CONTROL_REPS
set -uo pipefail
OUT="${OUT:-$HOME/arc-infer-w4/w2-campaign}"
TREE="$HOME/llama.cpp_mainline"
# setvars trap: oneAPI setvars.sh exports BIN_DIR=bin64 — capture/reassign (see w4_w0_census.sh)
W4_BIN_OVERRIDE="${BIN_DIR:-}"
BIN_DIR_DEFAULT="$TREE/build-sycl/bin"     # W4 build (default); override for census binaries
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
PORT="${PORT:-8202}"
WAIT_MINUTES="${WAIT_MINUTES:-120}"
STABLE_WAIT_MINUTES="${STABLE_WAIT_MINUTES:-15}"
POLL_S="${POLL_S:-120}"
QUIET_PROBE="${QUIET_PROBE:-6.2}"
STABLE_PROBE="${STABLE_PROBE:-12.0}"
N_PREDICT="${N_PREDICT:-128}"
CELLS="${CELLS:-C3 C4 C1 C2}"
CELL_BOUND_MIN="${CELL_BOUND_MIN:-30}"
CONTROL_REPS="${CONTROL_REPS:-3}"
ABORT_FLOOR_AGG="${ABORT_FLOOR_AGG:-5}"        # aggregate t/s device-stall floor (D7 rule)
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
    local label="$1" outdir="$2" procs nsrv
    procs="$(pgrep -af '[s]parse_fa|[k]nob_ab|[f]ep2_e2e|[f]ep2_knob|[s]ha256|[b]aseline_s|[n]ewera|[a]rch_gate|[r]emote_runner|[i]matrix|[w]4_lab' 2>/dev/null | grep -v "w4_w2_campaign" | head -3)"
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
# start_w4_server <nslots> <ctx_total> <logfile> <outdir> <sparse_gate> <t_gate>
start_w4_server() {
    local np="$1" ctx="$2" lg="$3" outdir="$4" gate="$5" tgate="$6"
    local pidf="$outdir/last.pid"
    GGML_SYCL_SPARSE_FA="$gate" GGML_SYCL_SPARSE_FA_T="$tgate" GGML_SYCL_FEP2=0 \
    "$BIN_DIR/llama-server" -m "$MODEL" -ngl 99 -fa on -c "$ctx" -np "$np" \
        --port "$PORT" --host 127.0.0.1 --no-webui \
        > "$lg" 2>&1 < /dev/null &
    echo $! > "$pidf"
    LAST_PIDFILE="$pidf"
    sleep 3
    local pid; pid="$(cat "$pidf")"
    if [ -r "/proc/$pid/environ" ]; then
        tr '\0' '\n' < "/proc/$pid/environ" | grep -E "^GGML_SYCL_(SPARSE_FA|SPARSE_FA_T|FEP2)" \
            > "$outdir/$(basename "$lg" .log).env.txt" 2>/dev/null || echo "env-capture-failed" > "$outdir/$(basename "$lg" .log).env.txt"
    fi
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
cell_N()   { case "$1" in C0) echo 1;; C1) echo 2;; C2) echo 4;; C3) echo 2;; C4) echo 4;; esac; }
cell_CTX() { case "$1" in C0|C1|C2) echo 8192;; C3|C4) echo 32768;; esac; }

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
BIN_DIR="${W4_BIN_OVERRIDE:-$BIN_DIR_DEFAULT}"   # reassign AFTER setvars (clobbers BIN_DIR)

log "W4 WI-2(c) campaign start: hunt ${WAIT_MINUTES}min quiet<=${QUIET_PROBE}s x2 @${POLL_S}s, stable<=${STABLE_PROBE}s report-only else DEFER rc=3; cells=$CELLS n_predict=$N_PREDICT"
{
    echo "=== w4_w2_campaign stamp host=$(hostname) date=$(date -u +%FT%TZ)"
    echo "tree_head=$(git -C "$TREE" rev-parse HEAD) branch=$(git -C "$TREE" branch --show-current)"
    echo "server_sha=$(sha256sum "$BIN_DIR/llama-server" 2>/dev/null | cut -c1-16) lib_sha=$(sha256sum "$BIN_DIR/libggml-sycl.so.1.2.0" 2>/dev/null | cut -c1-16) model_sha=$(sha256sum "$MODEL" | cut -c1-16)"
    echo "kernel=$(uname -r) cells=$CELLS n_predict=$N_PREDICT abort_floor_agg=$ABORT_FLOOR_AGG control_reps=$CONTROL_REPS"
    echo "note=W4 build required (GGML_SYCL_SPARSE_FA_T knob); OFF=SPARSE_FA0+T0 ON=SPARSE_FA1+T1; stricter all-arms-QUIET rule"
} | tee "$OUT/stack.txt"

# ---- hunt phase (probe-gated acquisition) ----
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
            WINDOW_CLASS="STABLE-REPORT-ONLY"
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
echo "window_class_trigger=$WINDOW_CLASS $(date -u +%FT%TZ)" > "$OUT/window_class.txt"

# ---- control arm: W0-class window anchor (tg-class, matches the campaign metric class) ----
log "control arm: W0-class anchor (-ngl 99 -fa 1 -p 512 -n 128 -r $CONTROL_REPS; W0-quiet read 42.09 t/s, healthy >= 34.9)"
sibling_stamp "control-pre" "$OUT"
pre="$(probe)"; echo "[$(date -u +%FT%TZ)] control probe-pre=${pre}s class=$(classify "$pre")" >> "$OUT/probes.log"
t0=$(date +%s)
timeout 1800 "$BIN_DIR/llama-bench" -m "$MODEL" -r "$CONTROL_REPS" -ngl 99 -fa 1 -p 512 -n 128 \
    > "$OUT/bench_control.log" 2>&1
rc=$?
t1=$(date +%s)
post="$(probe)"; echo "[$(date -u +%FT%TZ)] control probe-post=${post}s class=$(classify "$post")" >> "$OUT/probes.log"
sibling_stamp "control-post" "$OUT"
ctl="$(grep -oE "tg128[^0-9]*[0-9]+\.?[0-9]*" "$OUT/bench_control.log" 2>/dev/null | head -1 | grep -oE "[0-9]+\.?[0-9]*$")"
echo "control,anchor,$pre,$post,${ctl:-PARSE-FAIL},$((t1 - t0)),$rc" > "$OUT/control_index.csv"
log "control rc=$rc tg128=${ctl:-PARSE-FAIL} probes=${pre}/${post}s"
if [ "$rc" != 0 ] || [ -z "$ctl" ]; then
    log "PREFLIGHT-FAIL: control arm rc=$rc tg128='${ctl:-none}' — device/protocol failure, NOT running cells (evidence kept)"
    exit 4
fi

# ---- cells: A-B-A (+ on_b2 determinism piggyback on C3) ----
echo "cell,arm,gate,tgate,np,ctx_slot_arg,n_ctx_slot,prompt_n,per_slot_tps,agg_tps,concurrency_ratio,probe_pre,probe_post,pre_class,post_class,sibling,wall_s,tokens_sha,rc" > "$OUT/cell_index.csv"
ABORT=0
for CELL in $CELLS; do
    [ "$ABORT" = 1 ] && { log "campaign aborted (window) — data kept"; break; }
    CELL_T0=$(date +%s)
    NP="$(cell_N "$CELL")"; TCTX="$(cell_CTX "$CELL")"
    CD="$OUT/$CELL"; mkdir -p "$CD"
    CTXARG=$((NP * TCTX))
    PF="$CD/prompt.txt"; build_prompt "$((TCTX - N_PREDICT))" "$PF"
    # C3 carries the determinism piggyback arm (4th pass); other cells A-B-A
    PASSES="1 2 3"; [ "$CELL" = "C3" ] && PASSES="1 2 3 4"
    for pass in $PASSES; do
        case $pass in
            1) GATE=0; TGGATE=0; ARM=off_a1;;
            2) GATE=1; TGGATE=1; ARM=on_b;;
            3) GATE=0; TGGATE=0; ARM=off_a2;;
            4) GATE=1; TGGATE=1; ARM=on_b2;;   # WI-3 on-vs-on repetition identity (second session)
        esac
        LABEL="${ARM}_${CELL}"
        log "cell $CELL arm $LABEL (SPARSE_FA=$GATE T=$TGGATE -np $NP -c $CTXARG n_predict=$N_PREDICT)"
        ag="$(sibling_stamp "$LABEL-pre" "$CD")"
        pre="$(probe)"; echo "[$(date -u +%FT%TZ)] $LABEL probe-pre=${pre}s class=$(classify "$pre")" >> "$OUT/probes.log"
        t0=$(date +%s.%N)
        start_w4_server "$NP" "$CTXARG" "$CD/server_$LABEL.log" "$CD" "$GATE" "$TGGATE"
        lrc=$?
        python3 "$CLIENT" --url "http://127.0.0.1:$PORT/completion" --prompt-file "$PF" \
            --n "$NP" --n-predict "$N_PREDICT" --out-dir "$CD" --label "$LABEL" --timeout 2400 \
            > "$CD/client_stdout.json" 2>"$CD/client_stderr.txt"
        crc=$?
        t1=$(date +%s.%N)
        stop_pid "$CD/last.pid"
        post="$(probe)"; echo "[$(date -u +%FT%TZ)] $LABEL probe-post=${post}s class=$(classify "$post")" >> "$OUT/probes.log"
        ag2="$(sibling_stamp "$LABEL-post" "$CD")"
        ncs="$(grep -oE "n_ctx_slot = [0-9]+" "$CD/server_$LABEL.log" 2>/dev/null | head -1 | grep -oE "[0-9]+$")"
        wall="$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%d", b - a}')"
        row="$(python3 - "$CD" "$LABEL" "$CELL" "$ARM" "$GATE" "$TGGATE" "$NP" "$CTXARG" "${ncs:-NONE}" "$pre" "$post" "$ag/$ag2" "$wall" "$lrc" "$crc" <<'EOF'
import json, sys, os
cd, label, cell, arm, gate, tgate, np, ctxarg, ncs, pre, post, ag, wall, lrc, crc = sys.argv[1:16]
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
    print(f"{cell},{arm},{gate},{tgate},{np},{ctxarg},{ncs},{pn},{per},{agg},{ratio},{pre},{post},{cls(pre)},{cls(post)},{ag},{wall},{sha},load={lrc};client={crc}")
except Exception as e:
    # fallback row so a probe/parse failure never corrupts the CSV (gate-misfire lesson)
    print(f"{cell},{arm},{gate},{tgate},{np},{ctxarg},{ncs},?,?,?,?,?,{pre},{post},?,?,'{ag}',{wall},,ROWFAIL={e};load={lrc};client={crc}")
EOF
)"
        echo "$row" >> "$OUT/cell_index.csv"
        log "cell $CELL arm $LABEL done row=[$row]"
        # AGGREGATE abort floor (D7 rule — device stall; NOT per-slot)
        agg_v="$(echo "$row" | awk -F, '{print $10}')"
        if echo "$agg_v" | grep -qE '^[0-9]+\.?[0-9]*$' && awk -v a="$agg_v" -v f="$ABORT_FLOOR_AGG" 'BEGIN{exit !(a+0 < f+0)}'; then
            log "ABORT: $LABEL aggregate ${agg_v} t/s < ${ABORT_FLOOR_AGG} (device-stall floor) — remaining arms skipped, data kept"
            ABORT=1
        fi
        # per-cell outer bound
        if [ $(( $(date +%s) - CELL_T0 )) -gt $((CELL_BOUND_MIN * 60)) ]; then
            log "cell $CELL exceeded its ${CELL_BOUND_MIN}min outer bound — skipping to next cell"
            break
        fi
    done
done

log "campaign arms complete — verdict computation"
python3 "$BASE/w4_w2_verdict.py" "$OUT" > "$OUT/w2_verdict.txt" 2>&1
cat "$OUT/w2_verdict.txt"
log "W2-CAMPAIGN COMPLETE (window_class_trigger=$WINDOW_CLASS)"
touch "$OUT/w2_campaign.done"