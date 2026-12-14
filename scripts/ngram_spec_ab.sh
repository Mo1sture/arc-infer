#!/usr/bin/env bash
# ngram_spec_ab.sh — ngram/prompt-lookup speculative decoding A/B (branch ngram/spec,
# 2026-12-13). Server-based bounded generations (llama-bench carries NO --spec-type in
# this tree — the WI-0 census recorded deviation; the server IS the verify-batch
# producer). Question: does the sibling Qwen3.6-35B-A3B conversion (+32-37% agentic
# coding, PR #22168 treo config) hold on B50 — a dispatch-bound machine where the
# k+1-token verify batch amortizes the ~1,900 dispatches/token?
#
# Vehicle: llama-server, one instance per arm, REPS=3 bounded generations
# (n_predict=128 — the tg128 decode class, temperature=0, seed=1234,
# cache_prompt=false; request body stamped per the MTP attribution lesson).
#
# Workload classes (stamped per leg — ngram acceptance is workload-dependent):
#   P1 prose        = the MTP campaign's 33-word instruction prompt (diverse prose —
#                     the "neutral" class; MTP-record-comparable leg)
#   P2 code/struct  = verbatim-echo code reproduction prompt (the model copies
#                     the prompt's source lines — #33299's +56% class; the
#                     sibling's winning workload; the direct conversion test)
#   P3 json         = JSON-only tool-call-style output (the "collapse" class)
#
# Configs (draft-length tuning — caveat 1 "MoEs require long drafts"):
#   ctrl  = no spec flags (the decode baseline)
#   def   = --spec-type ngram-mod (tree defaults: n_match=24 n_min=48 n_max=64 —
#           the long-draft preset; verify batch B up to 65 -> grouped-GEMM path)
#   short = --spec-type ngram-mod --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 4
#           --spec-ngram-mod-n-max 7 (B in 5..8 -> the MTP_DV fused draft-verify
#           kernel FIRES — caveat 2: verify the B>1 MMVQ fast-path gap converts;
#           the smoke arm runs MTP_DV_DEBUG=1 + STATS_VERBOSE=1 to prove firing)
#   treo  = --spec-type ngram-mod --spec-ngram-mod-n-match 48 --spec-ngram-mod-n-min 2
#           --spec-ngram-mod-n-max 128 (the PR #22168 author's +32-37% config,
#           old flags mapped: size-n 48 -> n-match 48, draft-min 2 -> n-min 2,
#           draft-max 128 -> n-max 128)
#   k4v   = --spec-type ngram-map-k4v (tree defaults: size_n=12 size_m=48 min_hits=1)
#
# Arm matrix (mirrored passes; ctrl leads each workload):
#   pass 1: p1 ctrl/def/short/treo/k4v, p2 ctrl/def/short/treo/k4v, p3 ctrl/def
#   pass 2: p2 k4v/treo/short/def/ctrl, p1 k4v/treo/short/def/ctrl   (22 server arms)
# w0 anchor (llama-bench -p 512 -n 128, no spec) FIRST stamps the window rate
# (floor W0_FLOOR=40; healthy quiet class ~45 post host-tuning).
#
# Discipline = scripts/int2_e2e_ab.sh + mtp_dv_impl_e2e.sh: probe pre/post every
# arm, QUIET<=6.2s classes, sibling clear (dispatch-ceiling lane co-scheduled —
# its llama-bench arms + gate_up script are sibling patterns; self excluded),
# 12-CONSECUTIVE-QUIET acquisition, all-arms-QUIET band => verdict-grade,
# control gates (>=15 t/s, drift <=10%), ONE pre-registered re-run per violator
# (max 2). Exit: 0 = ran; 2 = DEFERRED; 3 = arm-band violation; 4 = device-suspect.
#
# Env: OUT (default ~/arc-infer-ngram/ab), MODEL, TREE, QUIET_PROBE (6.2),
#      WAIT_MINUTES (180), POLL_S (30), GATE_TPS (15), REPS (3), N_PREDICT (128),
#      W0_FLOOR (40), SIB_ARM_WAIT (300), PREFLIGHT_SIB_WAIT (180)
set -uo pipefail

TREE="${TREE:-$HOME/llama.cpp_mainline}"
BIN="${BIN:-$TREE/build-sycl/bin}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
OUT="${OUT:-$HOME/arc-infer-ngram/ab}"
QUIET_PROBE="${QUIET_PROBE:-6.2}"
WAIT_MINUTES="${WAIT_MINUTES:-180}"
POLL_S="${POLL_S:-30}"
GATE_TPS="${GATE_TPS:-15}"
REPS="${REPS:-3}"
N_PREDICT="${N_PREDICT:-128}"
W0_FLOOR="${W0_FLOOR:-40}"
SIB_ARM_WAIT="${SIB_ARM_WAIT:-300}"
PREFLIGHT_SIB_WAIT="${PREFLIGHT_SIB_WAIT:-180}"
PORT="${PORT:-8097}"
ARM_TIMEOUT="${ARM_TIMEOUT:-600}"
GEN_TIMEOUT="${GEN_TIMEOUT:-300}"
CONSEC_NEEDED=12

# workload prompts (stamped; the acceptance class driver)
PROMPT_P1="Explain in detail how speculative decoding works in LLM inference servers, including draft models, verification, and acceptance. Be thorough and use examples."
PROMPT_P2=$'Write the Fibonacci sequence function in Python, exactly like this example:\n```python\ndef fib(n):\n    if n <= 1:\n        return n\n    return fib(n - 1) + fib(n - 2)\n```\nNow write the fib function again, exactly the same way, from memory:\n```python\ndef fib(n):\n'
PROMPT_P3='You are a precise assistant. Respond with JSON only. Example: {"tool": "get_weather", "args": {"city": "Paris", "days": 3}}. Now the same for Tokyo, 5 days:'

mkdir -p "$OUT"
: > "$OUT/probes.log"
: > "$OUT/arm_index.csv"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
classify() {
    awk -v v="$1" -v q="$QUIET_PROBE" 'BEGIN{
        if (v+0 <= q)       print "QUIET";
        else if (v+0 <= 8.7)  print "MARGINAL";
        else if (v+0 <= 13.0) print "DEGRADED";
        else                  print "CONTENDED";
    }'
}
probe_mark() { # $1=label -> appends probes.log + progress.log; sets PROBE_V
    PROBE_V="$(probe)"
    local line="[$(date -u +%FT%TZ)] $1: ${PROBE_V}s class=$(classify "$PROBE_V")"
    echo "$line" >> "$OUT/probes.log"
    echo "$line" | tee -a "$OUT/progress.log"
}

# sibling mesh: dispatch-ceiling lane (gate_up A/B: llama-bench arms + script),
# KV-quant lane (if it starts), any llama proc / build; SELF-EXCLUSION: ngram lane
sibling_check() {
    local procs
    procs="$(ps -eo pid,args --no-headers 2>/dev/null | grep -E "[l]lama-bench|[l]lama-cli|[l]lama-server|[n]inja|[c]make --build|[g]ate_up|[q]uantize|[i]matrix|[r]un_convert" 2>/dev/null | grep -v "ngram_spec_ab\|arc-infer-ngram" | head -2)"
    if [ -n "$procs" ]; then
        echo "yes($(echo "$procs" | head -1 | awk '{print $2}' | cut -c1-40))"
    else
        echo "no"
    fi
}

# oneAPI setvars with the nounset guard
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
ONEAPI_LD="${LD_LIBRARY_PATH:-}"

pin="$(git -C "$TREE" describe --tags 2>/dev/null || echo unknown)"
head="$(git -C "$TREE" rev-parse --short HEAD 2>/dev/null || echo unknown)"
branch="$(git -C "$TREE" branch --show-current 2>/dev/null || echo unknown)"
cr="$(dpkg-query -W -f='${Version}' libze1 2>/dev/null || echo unknown)"
uncommitted="$(git -C "$TREE" diff --stat 2>/dev/null | tail -1)"
{
    echo "host=$(hostname) date_utc=$(date -u +%FT%TZ) tree-pin=$pin tree-head=$head tree-branch=$branch compute-runtime=$cr"
    echo "model=$MODEL model_sha=$(sha256sum "$MODEL" | cut -c1-16)"
    echo "bin_sha llama-server=$(sha256sum "$BIN/llama-server" | cut -c1-16) libllama=$(sha256sum "$BIN/libllama.so.1.1.1" | cut -c1-16) libggml-sycl=$(sha256sum "$BIN/libggml-sycl.so.1.2.0" | cut -c1-16)"
    echo "uncommitted_diff: ${uncommitted:-clean} (gate-up-merge lane state: GGML_FUSE_GATE_UP unset = build default ON — dispatch-ceiling in-flight; SAME binary both arms => knob A/B clean)"
    echo "vehicle: llama-server (llama-bench carries no --spec-type in this tree — WI-0 recorded deviation); request_body: n_predict=$N_PREDICT temperature=0 seed=1234 cache_prompt=false; REPS=$REPS"
    echo "prompts: P1=prose(MTP-campaign 33-word), P2=code/struct(verbatim-echo reproduction — #33299 +56% class), P3=json(tool-call style — collapse class)"
    echo "configs: ctrl(no spec) def(ngram-mod 24/48/64) short(ngram-mod 16/4/7 — MTP_DV fused B<=8) treo(ngram-mod 48/2/128 — PR#22168 config) k4v(ngram-map-k4v 12/48/1)"
    echo "gates: controls>=${GATE_TPS} t/s AND drift<=10% => VERDICT-GRADE; QUIET<=${QUIET_PROBE}s; acquisition ${CONSEC_NEEDED}-consecutive QUIET + sibling clear; w0<${W0_FLOOR} => REPORT-ONLY cap"
} > "$OUT/stack.txt"
log "campaign start: bin=$BIN head=$head branch=$branch (stack.txt stamped)"

# --- preflight smoke: the SHORT config must run + draft (MTP_DV fused path proof) ---
sb="$(sibling_check)"
swait=0
while [ "$sb" != "no" ] && [ "$swait" -lt "$PREFLIGHT_SIB_WAIT" ]; do
    sleep 30; swait=$((swait + 30))
    sb="$(sibling_check)"
done
[ "$swait" -gt 0 ] && log "preflight: sibling wait ${swait}s (final $sb)"
log "preflight smoke: short config (ngram-mod 16/4/7) + MTP_DV_DEBUG=1 + STATS_VERBOSE=1, n_predict=16 (fused-kernel firing proof)"
( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD" GGML_SYCL_MTP_DV_DEBUG=1 GGML_SYCL_MTP_DV_STATS_VERBOSE=1
  cd "$TREE"
  setsid nohup "$BIN/llama-server" -m "$MODEL" --jinja -ngl 99 --ctx-size 4096 \
    --host 127.0.0.1 --port "$PORT" -fa on --cache-type-k f16 --cache-type-v f16 -np 1 \
    --spec-type ngram-mod --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 7 \
    > "$OUT/smoke-server.log" 2>&1 < /dev/null & echo $! > "$OUT/smoke.pid.raw" )
smoke_pid_raw="$(cat "$OUT/smoke.pid.raw" 2>/dev/null)"
smoke_pid=""
if [ -n "$smoke_pid_raw" ] && tr '\0' ' ' < "/proc/$smoke_pid_raw/cmdline" 2>/dev/null | grep -q llama-server; then
    smoke_pid="$smoke_pid_raw"
else
    smoke_pid="$(ps -eo pid=,args= | grep "[l]lama-server" | grep -F "$(basename "$MODEL")" | awk '{print $1}' | head -1)"
fi
[ -n "$smoke_pid" ] && echo "$smoke_pid" > "$OUT/smoke.pid"
smoke_ok=0
i=0
while [ "$i" -lt 420 ]; do
    if curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q 200; then smoke_ok=1; break; fi
    if [ -n "$smoke_pid" ] && ! kill -0 "$smoke_pid" 2>/dev/null; then break; fi
    sleep 2; i=$((i+2))
done
if [ "$smoke_ok" = 1 ]; then
    python3 -c 'import json,sys; print(json.dumps({"prompt": sys.argv[1], "n_predict": 16, "temperature": 0, "seed": 1234, "cache_prompt": False}))' "$PROMPT_P2" \
        | curl -s --max-time "$GEN_TIMEOUT" -H 'Content-Type: application/json' --data-binary @- \
            "http://127.0.0.1:$PORT/completion" -o "$OUT/smoke-gen.json"
    smoke_rc=$?
else
    smoke_rc=1
fi
[ -n "$smoke_pid" ] && { kill "$smoke_pid" 2>/dev/null; for _ in $(seq 1 10); do kill -0 "$smoke_pid" 2>/dev/null || break; sleep 1; done; kill -9 "$smoke_pid" 2>/dev/null; }
if [ "$smoke_rc" != 0 ]; then
    log "PREFLIGHT FAIL (rc=4 DEVICE-SUSPECT): smoke rc=$smoke_rc — tail: $(tail -3 "$OUT/smoke-server.log" 2>/dev/null | tr '\n' ' ' | cut -c1-200)"
    echo 4 > "$OUT/e2e.done"; exit 4
fi
grep -c "draft acceptance" "$OUT/smoke-server.log" | sed 's/^/  smoke: draft-acceptance lines: /' | tee -a "$OUT/progress.log"
grep -m2 "\[mtp-dv\]" "$OUT/smoke-server.log" | sed 's/^/  smoke: /' | tee -a "$OUT/progress.log"
grep -m1 "mtp-dv.*bail\|bail.*mtp" "$OUT/smoke-server.log" | sed 's/^/  smoke: /' | tee -a "$OUT/progress.log" || true
python3 -c "import json; d=json.load(open('$OUT/smoke-gen.json')); t=d.get('timings',{}); print('  smoke: gen t/s =', round(t.get('predicted_n',0)/max(t.get('predicted_ms',1),1)*1000,2))" 2>/dev/null | tee -a "$OUT/progress.log" || true
log "preflight OK (smoke rc=0) — fused-path proof in smoke-server.log"

# --- w0 anchor (window-rate stamp; no spec) ---
probe_mark "w0-ctrl-pre"; w0_pre="$PROBE_V"
( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD"
  timeout "$ARM_TIMEOUT" "$BIN/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 -p 512 -n 128 ) \
    > "$OUT/w0-ctrl.log" 2>&1
w0_rc=$?
probe_mark "w0-ctrl-post"; w0_post="$PROBE_V"
W0_TG="$(grep -oE 'tg128[ ]*\|[ ]*[0-9]+\.?[0-9]*' "$OUT/w0-ctrl.log" 2>/dev/null | head -1 | grep -oE '[0-9]+\.?[0-9]*$' || true)"
echo "w0-ctrl,w0,$w0_rc,$(date -u +%FT%TZ),$w0_pre,$w0_post,$(echo),sibling=$(sibling_check)" >> "$OUT/arm_index.csv"
log "W0 anchor: ${W0_TG:-NO-LINE} t/s tg128 (rc=$w0_rc, healthy quiet class ~45, floor >=${W0_FLOOR})"
if [ -n "$W0_TG" ] && awk "BEGIN{exit !($W0_TG < $W0_FLOOR)}"; then
    log "WARNING: W0 anchor $W0_TG < $W0_FLOOR — window SUSPECT despite the probe class; verdict carries this caveat + rec capped REPORT-ONLY"
    echo "w0_below_floor($W0_TG)" > "$OUT/window_class.txt"
fi

# --- wait phase: 12-consecutive-QUIET acquisition ---
log "wait-phase: ${CONSEC_NEEDED} consecutive <= ${QUIET_PROBE}s + sibling clear (poll ${POLL_S}s, cap ${WAIT_MINUTES} min) => deadline $(date -u -d "+${WAIT_MINUTES} minutes" +%FT%TZ), else DEFER rc=2"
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
            echo "DEFERRED" > "$OUT/deferred.txt"; echo 2 > "$OUT/e2e.done"; exit 2
        fi
        sleep "$POLL_S"; continue
    fi
    p="$(probe)"; probes_n=$((probes_n + 1))
    awk "BEGIN{exit !($p <= $QUIET_PROBE)}" && dips=$((dips + 1))
    cls="$(classify "$p")"
    echo "[$(date -u +%FT%TZ)] wait-probe ${p}s class=$cls (consec=$consec dips=$dips/$probes_n) sibling=no" >> "$OUT/probes.log"
    log "wait-probe ${p}s class=$cls (consec=$consec dips=$dips/$probes_n) sibling=no"
    if awk "BEGIN{exit !($p <= $QUIET_PROBE)}"; then consec=$((consec + 1)); else consec=0; fi
    if [ "$consec" -ge "$CONSEC_NEEDED" ]; then
        sb2="$(sibling_check)"
        if [ "$sb2" != "no" ]; then
            log "acquisition blocked at the final sibling re-check ($sb2) — resetting, hunting again"
            consec=0; sleep "$POLL_S"; continue
        fi
        WINDOW_CLASS="QUIET"
        log "CLEAN OPPORTUNITY acquired (${CONSEC_NEEDED}-consecutive <=${QUIET_PROBE}s + sibling clear; dips=$dips/$probes_n sib_waits=$sib_waits) — launching campaign"
        break
    fi
    now=$(date +%s)
    if [ "$now" -ge "$DEADLINE" ]; then
        log "DEFERRED (rc=2): no clean opportunity within ${WAIT_MINUTES}min cap; probes=$probes_n dips=$dips"
        echo "DEFERRED" > "$OUT/deferred.txt"; echo 2 > "$OUT/e2e.done"; exit 2
    fi
    sleep "$POLL_S"
done
echo "$WINDOW_CLASS" > "$OUT/window_class.txt"

# --- arms ---
wait_health() { # <port> <pidfile> <timeout_s>
    local port=$1 pidf=$2 t=${3:-420} i=0
    while [ "$i" -lt "$t" ]; do
        if curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$port/health" 2>/dev/null | grep -q 200; then return 0; fi
        local pid; pid="$(cat "$pidf" 2>/dev/null)"
        if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then return 1; fi
        sleep 2; i=$((i+2))
    done
    return 1
}
stop_pid() {
    local pid; pid="$(cat "$1" 2>/dev/null)"
    [ -n "$pid" ] || return 0
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 10); do kill -0 "$pid" 2>/dev/null || return 0; sleep 1; done
    kill -9 "$pid" 2>/dev/null || true
}

spec_flags_of() { # $1=config -> flag string
    case "$1" in
        ctrl)  echo "" ;;
        def)   echo "--spec-type ngram-mod" ;;
        short) echo "--spec-type ngram-mod --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 7" ;;
        treo)  echo "--spec-type ngram-mod --spec-ngram-mod-n-match 48 --spec-ngram-mod-n-min 2 --spec-ngram-mod-n-max 128" ;;
        k4v)   echo "--spec-type ngram-map-k4v" ;;
        *)     echo "BAD" ;;
    esac
}
prompt_of() { # $1=workload
    case "$1" in
        p1) echo "$PROMPT_P1" ;;
        p2) printf '%s' "$PROMPT_P2" ;;
        p3) echo "$PROMPT_P3" ;;
    esac
}

CONSEC_HEALTH_FAIL=0
run_arm() { # <label> <workload> <config>
    local label="$1" wl="$2" cfg="$3"
    local slog="$OUT/server-$label.log" pidf="$OUT/$label.pid" pidf_raw="$OUT/$label.pid.raw"
    local spec_flags pre post rc_last=0 t0 t1 rp wall
    spec_flags="$(spec_flags_of "$cfg")"
    local prompt; prompt="$(prompt_of "$wl")"
    sb="$(sibling_check)"
    local swait=0
    while [ "$sb" != "no" ] && [ "$swait" -lt "$SIB_ARM_WAIT" ]; do
        sleep 30; swait=$((swait + 30))
        sb="$(sibling_check)"
    done
    [ "$swait" -gt 0 ] && log "ARM $label: pre-arm sibling wait ${swait}s (final $sb)"
    probe_mark "$label-pre"; pre="$PROBE_V"
    log "ARM $label ($wl/$cfg: $spec_flags) start probe-pre=${pre}s sibling=$sb"
    t0=$(date +%s)
    ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD"
      cd "$TREE"
      # shellcheck disable=SC2086
      setsid nohup "$BIN/llama-server" -m "$MODEL" --jinja -ngl 99 --ctx-size 4096 \
        --host 127.0.0.1 --port "$PORT" -fa on --cache-type-k f16 --cache-type-v f16 -np 1 \
        $spec_flags > "$slog" 2>&1 < /dev/null & echo $! > "$pidf_raw" )
    rp="$(cat "$pidf_raw" 2>/dev/null)"
    if [ -n "$rp" ] && tr '\0' ' ' < "/proc/$rp/cmdline" 2>/dev/null | grep -q llama-server; then
        :
    else
        rp="$(ps -eo pid=,args= | grep "[l]lama-server" | grep -F "$(basename "$MODEL")" | awk '{print $1}' | head -1)"
    fi
    [ -n "$rp" ] || { log "ARM $label: PID resolve FAIL"; echo "$rp" > "$pidf"; rm -f "$pidf_raw"
        echo "$label,$wl,$cfg,$rc_last,FAIL,pid,$pre,-,$(( $(date +%s) - t0 ))" >> "$OUT/arm_index.csv"; return 1; }
    echo "$rp" > "$pidf"; rm -f "$pidf_raw"
    if ! wait_health "$PORT" "$pidf" 420; then
        log "ARM $label: health FAIL (wedge suspect?) — tail: $(tail -3 "$slog" | tr '\n' ' ' | cut -c1-160)"
        stop_pid "$pidf"
        probe_mark "$label-post"; post="$PROBE_V"
        CONSEC_HEALTH_FAIL=$((CONSEC_HEALTH_FAIL + 1))
        echo "$label,$wl,$cfg,FAIL,health,$pre,$post,$(( $(date +%s) - t0 ))" >> "$OUT/arm_index.csv"
        if [ "$CONSEC_HEALTH_FAIL" -ge 2 ]; then
            log "DEVICE-SUSPECT: 2 consecutive health FAILs — aborting (rc=4)"
            echo 4 > "$OUT/e2e.done"; exit 4
        fi
        return 1
    fi
    CONSEC_HEALTH_FAIL=0
    local rep
    for rep in $(seq 1 "$REPS"); do
        python3 -c 'import json,sys; print(json.dumps({"prompt": sys.argv[1], "n_predict": int(sys.argv[2]), "temperature": 0, "seed": 1234, "cache_prompt": False}))' "$prompt" "$N_PREDICT" \
            | curl -s --max-time "$GEN_TIMEOUT" -H 'Content-Type: application/json' --data-binary @- \
                "http://127.0.0.1:$PORT/completion" -o "$OUT/gen-$label-$rep.json"
        rc_last=$?
    done
    t1=$(date +%s)
    stop_pid "$pidf"
    probe_mark "$label-post"; post="$PROBE_V"
    sb2="$(sibling_check)"
    wall=$((t1 - t0))
    log "ARM $label done rc_last=$rc_last wall_s=$wall probe-post=${post}s class-post=$(classify "$post") sibling=$sb/$sb2"
    echo "$label,$wl,$cfg,$rc_last,ok,$pre,$post,$wall,sibling=$sb/$sb2" >> "$OUT/arm_index.csv"
    return $rc_last
}

# pass 1: P1 (ctrl leads), P2 (ctrl leads), P3 (ctrl + def only — collapse-class stamp)
for cfg in ctrl def short treo k4v; do run_arm "p1-$cfg-1" p1 "$cfg"; done
for cfg in ctrl def short treo k4v; do run_arm "p2-$cfg-1" p2 "$cfg"; done
for cfg in ctrl def; do run_arm "p3-$cfg-1" p3 "$cfg"; done
# pass 2 (mirrored): P2 reversed, P1 reversed
for cfg in k4v treo short def ctrl; do run_arm "p2-$cfg-2" p2 "$cfg"; done
for cfg in k4v treo short def ctrl; do run_arm "p1-$cfg-2" p1 "$cfg"; done

# --- all-arms-QUIET band (one pre-registered re-run per violator, max 2) ---
RERUNS=0
viol_list=$(awk -F, 'NR>1 && ($7+0) > '"$QUIET_PROBE"' {print $1}' "$OUT/arm_index.csv" 2>/dev/null | tr '\n' ' ')
for v in $viol_list; do
    if [ "$RERUNS" -ge 2 ]; then log "ARM-BAND: re-run budget exhausted — violation stands: $v"; continue; fi
    RERUNS=$((RERUNS + 1))
    row=$(awk -F, -v L="$v" '$1==L {print $2 "," $3}' "$OUT/arm_index.csv" | head -1)
    wl_v="${row%%,*}"; cfg_v="${row##*,}"
    log "ARM-BAND violation: $v probe-post > ${QUIET_PROBE}s — re-running ONCE ($wl_v/$cfg_v, label ${v}-b2)"
    run_arm "${v}-b2" "$wl_v" "$cfg_v"
done

# --- final binary re-stamp (sibling rebuild detection) ---
{
    echo "=== end stamp $(date -u +%FT%TZ)"
    echo "bin_sha llama-server=$(sha256sum "$BIN/llama-server" | cut -c1-16) libllama=$(sha256sum "$BIN/libllama.so.1.1.1" | cut -c1-16) libggml-sycl=$(sha256sum "$BIN/libggml-sycl.so.1.2.0" | cut -c1-16)"
    echo "tree-head=$(git -C "$TREE" rev-parse --short HEAD) branch=$(git -C "$TREE" branch --show-current)"
} >> "$OUT/stack.txt"

# --- final all-arms-QUIET band check (-b2 replaces its base; int2 pattern) ---
band_viol=$(awk -F, -v B="$QUIET_PROBE" 'NR>1 { lab=$1; if (lab ~ /-b2$/) { base=lab; sub(/-b2$/,"",base); final[base]=$7+0 } else if (!(lab in final)) final[lab]=$7+0 } END { for (l in final) if (final[l]+0 > B+0) printf "%s(%s) ", l, final[l] }' "$OUT/arm_index.csv" 2>/dev/null)
echo "=== arm_band_check: ${band_viol:-OK (every final arm QUIET)}" | tee -a "$OUT/progress.log"

echo "=== window-class-final: $WINDOW_CLASS (stamped at acquisition; per-arm class-post in probes.log)"
echo "=== raw logs: $OUT (arm_index.csv carries rc/probes/wall/sibling per arm)"
if [ -n "$band_viol" ]; then
  echo "NOT-VERDICT-GRADE-ARM-BAND (rc=3)"
  echo 3 > "$OUT/e2e.done"
  exit 3
fi
echo 0 > "$OUT/e2e.done"
echo "DONE"
