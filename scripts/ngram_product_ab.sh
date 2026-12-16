#!/usr/bin/env bash
# ngram_product_ab.sh — Lane A ngram/spec productization campaign (results/ngram-product/)
#
# Missions (docs/ROADMAP-20261216.md §A; PRE-REGISTRATION.md = the decision rules,
# committed BEFORE data):
#   S = short-ctx workload-class matrix (ctx 4096, REPS=3, n_predict=128):
#       P2 verbatim-echo re-anchor, P1 prose + warm-map re-stamp, P3 JSON collapse
#       class, P4 style-following (NEW class — prompt fixed at this commit).
#   L = long-context treo class (ctx 32k/96k/140k ladder, REPS=2, n_predict=256):
#       synthetic semi-repetitive agentic transcript (scripts/ngram_longctx_prompt.py);
#       KV/VRAM arithmetic pre-registered in PRE-REGISTRATION.md §9.
#   N = np2 verify-batch stacking (deliverable 3): does spec stack with batch mode?
#       ctx 4096 (W4-inert class) + ctx 32k (W4-firing class) + a W4-off isolate arm.
#
# Vehicle/discipline = scripts/ngram_spec_ab.sh (the merged lane's proven pattern):
# one server instance per arm (fresh ngram map = the warm-map artifact control),
# probe pre/post every arm, 2-consecutive-QUIET acquisition with a 180-min
# deadline -> best-available + HONEST stamp (bf16-lane rule 2), w0 anchor,
# wedge guard, sibling ps-check (incl. chunker signatures), per-arm class stamps
# = campaign truth. Exit: 0 ran; 2 deferred; 3 standing band violation; 4 device-suspect.
#
# Drift-gate interpretation (committed before data): the control gate's
# "rep-to-rep drift <= 10%" is computed on the STEADY set (reps 2..N mutual
# spread); the rep-1 JIT/warmup dip is a known class present in BOTH arms
# (merged record) and is REPORTED, not gated. Rationale: the merged record's
# own healthy ctrl arms show 19-25% rep-1 dips ([34.43, 43.07, 42.28]) — a raw
# all-rep gate would fail healthy arms.
#
# Env: CAMPAIGN (S|L|N|ALL), OUT, TREE, BIN, MODEL, QUIET_PROBE (6.2),
#      MARGINAL_PROBE (12.0), WAIT_MINUTES (180), POLL_S (30), REPS_S (3),
#      REPS_L (2), N_PREDICT_S (128), N_PREDICT_L (256), W0_FLOOR (40),
#      GATE_TPS (15), SIB_ARM_WAIT (300), PREFLIGHT_SIB_WAIT (180)
set -uo pipefail

CAMPAIGN="${CAMPAIGN:-S}"
TREE="${TREE:-$HOME/llama.cpp_mainline}"
BIN="${BIN:-$TREE/build-sycl/bin}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
BASE_OUT="${OUT:-$HOME/arc-infer-ngram-product}"
QUIET_PROBE="${QUIET_PROBE:-6.2}"
MARGINAL_PROBE="${MARGINAL_PROBE:-12.0}"
WAIT_MINUTES="${WAIT_MINUTES:-180}"
POLL_S="${POLL_S:-30}"
REPS_S="${REPS_S:-3}"
REPS_L="${REPS_L:-2}"
N_PREDICT_S="${N_PREDICT_S:-128}"
N_PREDICT_L="${N_PREDICT_L:-256}"
W0_FLOOR="${W0_FLOOR:-40}"
GATE_TPS="${GATE_TPS:-15}"
SIB_ARM_WAIT="${SIB_ARM_WAIT:-300}"
PREFLIGHT_SIB_WAIT="${PREFLIGHT_SIB_WAIT:-180}"
PORT="${PORT:-8098}"
ARM_TIMEOUT_S="${ARM_TIMEOUT_S:-600}"
ARM_TIMEOUT_L="${ARM_TIMEOUT_L:-1800}"
ARM_TIMEOUT_N="${ARM_TIMEOUT_N:-1200}"
GEN_TIMEOUT_S="${GEN_TIMEOUT_S:-300}"
GEN_TIMEOUT_L="${GEN_TIMEOUT_L:-1200}"
GEN_TIMEOUT_N="${GEN_TIMEOUT_N:-600}"
CONSEC_NEEDED=2
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LONGCTX_BUILDER="$SCRIPT_DIR/ngram_longctx_prompt.py"

# --- workload prompts (P1/P2/P3 verbatim from scripts/ngram_spec_ab.sh — the
# merged record's classes; P4 = the NEW style-following class, FIXED here
# before any P4 data exists per PRE-REGISTRATION.md §7) ---
PROMPT_P1="Explain in detail how speculative decoding works in LLM inference servers, including draft models, verification, and acceptance. Be thorough and use examples."
PROMPT_P2=$'Write the Fibonacci sequence function in Python, exactly like this example:\n```python\ndef fib(n):\n    if n <= 1:\n        return n\n    return fib(n - 1) + fib(n - 2)\n```\nNow write the fib function again, exactly the same way, from memory:\n```python\ndef fib(n):\n'
PROMPT_P3='You are a precise assistant. Respond with JSON only. Example: {"tool": "get_weather", "args": {"city": "Paris", "days": 3}}. Now the same for Tokyo, 5 days:'
PROMPT_P4='The following incident-report entries each follow one fixed format: SUMMARY, CAUSE, ACTION, each on its own line.

INCIDENT 001
SUMMARY: Database failover completed in 42 seconds.
CAUSE: An expired SSL certificate on the primary node.
ACTION: Rotate all certificates and add expiry monitoring.

INCIDENT 002
SUMMARY: Print queue stalled for 3 hours.
CAUSE: Unbounded log retention filled the spool disk.
ACTION: Enable log rotation and add a disk-usage alert.

INCIDENT 003
SUMMARY: User logins failed intermittently for 20 minutes.
CAUSE: A memory leak in the auth service exhausted host RAM.
ACTION: Fix connection pooling and add a load test.

INCIDENT 004'

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
classify() { # PRE-REGISTRATION.md §1: QUIET<=6.2, MARGINAL<=12, else DEGRADED
    awk -v v="$1" -v q="$QUIET_PROBE" -v m="$MARGINAL_PROBE" 'BEGIN{
        if (v+0 <= q) print "QUIET";
        else if (v+0 <= m) print "MARGINAL";
        else print "DEGRADED";
    }'
}
PROBE_V=""
probe_mark() { # $1=label -> appends probes.log + progress.log; sets PROBE_V
    PROBE_V="$(probe)"
    local line="[$(date -u +%FT%TZ)] $1: ${PROBE_V}s class=$(classify "$PROBE_V")"
    echo "$line" >> "$OUT/probes.log"
    echo "$line" | tee -a "$OUT/progress.log"
}

# sibling mesh + chunker signatures (PRE-REGISTRATION.md §13). Self-exclusion:
# this campaign's own procs. dockerd idle = boot system service, NOT sibling
# activity (attribution: chunker work = container builds / wine / qemu procs).
sibling_check() {
    local procs
    procs="$(ps -eo pid,args --no-headers 2>/dev/null | grep -E "[l]lama-bench|[l]lama-cli|[n]inja|[c]make --build|[g]ate_up|[q]uantize|[i]matrix|[r]un_convert|[k]nob_ab|[f]ep2|[s]parse_fa|[q]emu-aarch64|[w]ine64|[c]hunker|docker (exec|run|start)|[n]gram_product|[n]gram_longctx" 2>/dev/null | grep -v "ngram_product_ab\|lane-build\|arc-infer-ngram-product" | head -2)"
    if [ -n "$procs" ]; then
        echo "yes($(echo "$procs" | head -1 | awk '{print $2}' | cut -c1-40))"
    else
        echo "no"
    fi
}

# port_settle: wait until the port refuses connections (the previous server is
# fully down + released) — the n32-def attempt-2 orphan lesson (a PID-resolve
# race orphaned a server that held the port; the next arm got "couldn't bind
# HTTP server socket"). Max 60s; returns 1 on timeout (logged, not fatal).
port_settle() {
    local i=0
    while [ "$i" -lt 60 ]; do
        if ! curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$PORT/health" 2>/dev/null; then
            return 0
        fi
        sleep 2; i=$((i+2))
    done
    return 1
}

# orphan_sweep: before an arm launch, kill any SURVIVING llama-server on the
# model (explicit PIDs via bracket-pattern ps — never pkill -f) + settle. This
# makes the collision chain impossible regardless of PID-resolve races.
orphan_sweep() {
    local pids
    pids="$(ps -eo pid,args --no-headers 2>/dev/null | grep "[l]lama-server" | grep -F "$(basename "$MODEL")" | awk '{print $1}')"
    if [ -n "$pids" ]; then
        log "ORPHAN-SWEEP: killing surviving server pid(s): $(echo $pids | tr '\n' ' ')"
        for p in $pids; do kill "$p" 2>/dev/null || true; done
        sleep 5
        for p in $pids; do kill -0 "$p" 2>/dev/null && kill -9 "$p" 2>/dev/null || true; done
        port_settle || log "ORPHAN-SWEEP: port settle timed out (continuing — launch retry is the backstop)"
    fi
}

# oneAPI setvars with the nounset guard (recorded pitfall)
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
ONEAPI_LD="${LD_LIBRARY_PATH:-}"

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

spec_flags_of() { # $1=config -> flag string (merged record's flag set)
    case "$1" in
        ctrl)  echo "" ;;
        def)   echo "--spec-type ngram-mod" ;;
        short) echo "--spec-type ngram-mod --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 7" ;;
        treo)  echo "--spec-type ngram-mod --spec-ngram-mod-n-match 48 --spec-ngram-mod-n-min 2 --spec-ngram-mod-n-max 128" ;;
        k4v)   echo "--spec-type ngram-map-k4v" ;;
        *)     echo "BAD" ;;
    esac
}

tokenize_count() { # $1=prompt_file -> token count via the server /tokenize (0 on fail)
    # Robust across server-version body/response shapes: try {"content":...}
    # then {"prompt":...}; parse {"n_tokens":N} | {"tokens":[...]} | bare list.
    local py='import json,sys
def count(resp_text):
    try:
        d = json.loads(resp_text)
    except Exception:
        return 0
    if isinstance(d, dict):
        n = d.get("n_tokens")
        if n:
            return int(n)
        toks = d.get("tokens")
        if isinstance(toks, list):
            return len(toks)
        return 0
    if isinstance(d, list):
        return len(d)
    return 0
print(count(sys.stdin.read()))'
    local n
    n="$(python3 -c 'import json,sys; print(json.dumps({"content": open(sys.argv[1]).read()}))' "$1" \
        | curl -s --max-time 60 -H 'Content-Type: application/json' --data-binary @- \
            "http://127.0.0.1:$PORT/tokenize" 2>/dev/null | python3 -c "$py")"
    if [ "${n:-0}" = "0" ]; then
        n="$(python3 -c 'import json,sys; print(json.dumps({"prompt": open(sys.argv[1]).read()}))' "$1" \
            | curl -s --max-time 60 -H 'Content-Type: application/json' --data-binary @- \
                "http://127.0.0.1:$PORT/tokenize" 2>/dev/null | python3 -c "$py")"
    fi
    echo "${n:-0}"
}

# L-workload prompt: calibrate (20-block sample) -> size to ctx -> verify via
# /tokenize (shrink loop if over). Cached per ctx in $OUT. PRE-REGISTRATION §7.
build_longctx_prompt() { # $1=ctx_size $2=prompt_file  (server must be UP)
    local ctx=$1 pf=$2
    if [ -f "$pf" ]; then return 0; fi
    local sample="$OUT/.lc-sample.txt"
    python3 "$LONGCTX_BUILDER" --sample-k 20 > "$sample"
    local st per_block blocks
    st="$(tokenize_count "$sample")"
    if [ "$st" -gt 0 ]; then
        per_block=$(( st / 20 ))
        [ "$per_block" -gt 0 ] || per_block=1
        blocks=$(( (ctx - 512) * 98 / 100 / per_block ))
    else
        # /tokenize unavailable (endpoint/shape variance): char-estimate sizing
        # with a conservative margin — HONEST STAMP (estimate, not measured).
        local sc
        sc="$(wc -c < "$sample")"
        per_block=$(( sc / 20 * 10 / 36 ))   # chars/block / 3.6 chars-per-token (int math: *10/36)
        [ "$per_block" -gt 0 ] || per_block=1
        blocks=$(( (ctx - 512) * 9 / 10 / per_block ))   # target tokens (90%) / per-block est
        log "LC-PROMPT ctx=$ctx: /tokenize UNAVAILABLE — char-estimate sizing (3.6 c/tok, 90% margin) blocks=$blocks — HONEST ESTIMATE STAMP"
    fi
    [ "$blocks" -gt 0 ] || blocks=1
    log "LC-PROMPT ctx=$ctx: sample=$st tok/20blk per_block=$per_block blocks=$blocks"
    python3 "$LONGCTX_BUILDER" --blocks "$blocks" --out "$pf"
    # verify + shrink loop (max 3): final prompt must fit ctx - 300
    local i=0 actual
    if [ "$st" -gt 0 ]; then
        actual="$(tokenize_count "$pf")"
        while [ "$actual" -gt $((ctx - 300)) ] && [ "$i" -lt 3 ]; do
            blocks=$(( blocks * 95 / 100 ))
            [ "$blocks" -gt 1 ] || break
            python3 "$LONGCTX_BUILDER" --blocks "$blocks" --out "$pf"
            actual="$(tokenize_count "$pf")"
            i=$((i + 1))
        done
        log "LC-PROMPT ctx=$ctx: FINAL blocks=$blocks tokens=$actual (cap $((ctx - 300)))"
        echo "$actual" > "$pf.tokcount"
    else
        log "LC-PROMPT ctx=$ctx: FINAL blocks=$blocks (estimate — no /tokenize verify)"
        echo "est:$(wc -c < "$pf")chars" > "$pf.tokcount"
    fi
}

prompt_for() { # $1=workload (short-ctx arms)
    case "$1" in
        p1) printf '%s' "$PROMPT_P1" ;;
        p2) printf '%s' "$PROMPT_P2" ;;
        p3) printf '%s' "$PROMPT_P3" ;;
        p4) printf '%s' "$PROMPT_P4" ;;
    esac
}

CONSEC_HEALTH_FAIL=0
# --- short-ctx arm (campaigns S + N-4k). $1=label $2=workload $3=config
#     $4=np $5=ctx(server total) $6=reps $7=n_predict $8=extra_env
#     $9=slot_ctx (per-slot; DEFAULTS to $5 — measured server semantics: this
#     tree SPLITS --ctx-size across -np slots, per-slot = ctx/np (the n32
#     attempt-1 400-error evidence: "31801 tokens exceeds available 16384" at
#     --ctx-size 32768 -np 2). Long-ctx legs pass slot_ctx for prompt sizing.)
run_arm() {
    local label="$1" wl="$2" cfg="$3" np="$4" ctx="$5" reps="$6" npred="$7" extra_env="${8:-}"
    local slot_ctx="${9:-$5}"
    local slog="$OUT/server-$label.log" pidf="$OUT/$label.pid" pidf_raw="$OUT/$label.pid.raw"
    local spec_flags prompt pf
    spec_flags="$(spec_flags_of "$cfg")"
    if [ "$wl" = "L32" ]; then
        pf="$OUT/prompt-L${slot_ctx}.txt"
    else
        pf="$OUT/.prompt-$label.txt"
        prompt_for "$wl" > "$pf"
    fi
    sb="$(sibling_check)"
    local swait=0
    while [ "$sb" != "no" ] && [ "$swait" -lt "$SIB_ARM_WAIT" ]; do
        sleep 30; swait=$((swait + 30))
        sb="$(sibling_check)"
    done
    [ "$swait" -gt 0 ] && log "ARM $label: pre-arm sibling wait ${swait}s (final $sb)"
    probe_mark "$label-pre"; local pre="$PROBE_V"; local pre_class="$(classify "$pre")"
    log "ARM $label ($wl/$cfg np=$np ctx=$ctx: $spec_flags $extra_env) start probe-pre=${pre}s($pre_class) sibling=$sb"
    local t0 t1 rc_last=0
    t0=$(date -u +%FT%TZ)
    orphan_sweep   # attempt-2 lesson: no surviving server may hold the port/VRAM
    ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD" $extra_env
      cd "$TREE" || exit 1
      # shellcheck disable=SC2086
      setsid nohup "$BIN/llama-server" -m "$MODEL" --jinja -ngl 99 --ctx-size "$ctx" \
        --host 127.0.0.1 --port "$PORT" -fa on --cache-type-k f16 --cache-type-v f16 -np "$np" \
        $spec_flags > "$slog" 2>&1 < /dev/null & echo $! > "$pidf_raw" )
    # PID resolve WITH RETRY (the n32-def attempt-2 race: the server was fine but
    # the one-shot resolve ran before the process was visible — it got orphaned).
    local rp="" try=0
    while [ "$try" -lt 15 ]; do
        rp="$(cat "$pidf_raw" 2>/dev/null)"
        if [ -n "$rp" ] && tr '\0' ' ' < "/proc/$rp/cmdline" 2>/dev/null | grep -q llama-server; then break; fi
        rp=""
        rp="$(ps -eo pid=,args= | grep "[l]lama-server" | grep -F "$(basename "$MODEL")" | awk '{print $1}' | head -1)"
        [ -n "$rp" ] && break
        sleep 2; try=$((try + 1))
    done
    if [ -z "$rp" ]; then
        log "ARM $label: PID resolve FAIL"; echo "$rp" > "$pidf"; rm -f "$pidf_raw"
        echo "$label,$wl,$cfg,$np,$ctx,$reps,$npred,FAIL-PID,$pre_class,-,$pre,-,-,$t0,$(date -u +%FT%TZ),pid-resolve" >> "$OUT/arm_index.csv"
        return 1
    fi
    echo "$rp" > "$pidf"; rm -f "$pidf_raw"
    if ! wait_health "$PORT" "$pidf" 420; then
        # wedge-vs-geometry discrimination (PRE-REGISTRATION §14): a spec-related
        # error line = geometry rejection (a FINDING, not a wedge); else wedge guard.
        local geom
        geom="$(grep -i -m3 "spec\|unsupported\|invalid arg\|error" "$slog" 2>/dev/null | head -3 | tr '\n' ' ' | cut -c1-200)"
        log "ARM $label: health FAIL — log evidence: ${geom:-none}"
        stop_pid "$pidf"
        port_settle || log "ARM $label: post-fail port settle timed out"
        probe_mark "$label-post"; local post="$PROBE_V"; local post_class="$(classify "$post")"
        if [ -n "$geom" ] && grep -qi "spec" <<< "$geom"; then
            echo "$label,$wl,$cfg,$np,$ctx,$reps,$npred,GEOM-REJECTED,$pre_class,$post_class,$pre,$post,-,$t0,$(date -u +%FT%TZ),$geom" >> "$OUT/arm_index.csv"
            log "ARM $label: GEOMETRY-REJECTED (spec+np=$np unsupported?) — recorded as finding"
        else
            CONSEC_HEALTH_FAIL=$((CONSEC_HEALTH_FAIL + 1))
            echo "$label,$wl,$cfg,$np,$ctx,$reps,$npred,HEALTH-FAIL,$pre_class,$post_class,$pre,$post,-,$t0,$(date -u +%FT%TZ),wedge-guard" >> "$OUT/arm_index.csv"
            if [ "$CONSEC_HEALTH_FAIL" -ge 2 ]; then
                log "DEVICE-SUSPECT: 2 consecutive health FAILs — aborting (rc=4)"
                echo 4 > "$OUT/e2e.done"; exit 4
            fi
        fi
        return 1
    fi
    CONSEC_HEALTH_FAIL=0
    # L32 workload prompts (N-campaign 32k legs): build against the LIVE server
    # (/tokenize calibration) on first use — cached in $OUT across arms.
    # Sizing uses the PER-SLOT context (the server splits --ctx-size across -np).
    if [ "$wl" = "L32" ] && [ ! -f "$pf" ]; then
        log "ARM $label: building L32 workload prompt (calibration via /tokenize, slot_ctx=$slot_ctx)"
        if ! build_longctx_prompt "$slot_ctx" "$pf"; then
            log "ARM $label: prompt build FAILED"; stop_pid "$pidf"
            echo "$label,$wl,$cfg,$np,$ctx,$reps,$npred,PROMPT-FAIL,$pre_class,-,$pre,-,-,$t0,-,prompt" >> "$OUT/arm_index.csv"
            return 1
        fi
    fi
    # generations: serial (np=1) or concurrent pair (np=2)
    local rep
    if [ "$np" = "2" ]; then
        local wall0 wall1
        for rep in $(seq 1 "$reps"); do
            wall0=$(date +%s.%N)
            python3 -c 'import json,sys; print(json.dumps({"prompt": open(sys.argv[1]).read(), "n_predict": int(sys.argv[2]), "temperature": 0, "seed": 1234, "cache_prompt": False}))' "$pf" "$npred" \
                | curl -s --max-time "$GEN_TIMEOUT_N" -H 'Content-Type: application/json' --data-binary @- \
                    "http://127.0.0.1:$PORT/completion" -o "$OUT/gen-$label-$rep-a.json" &
            local pa=$!
            python3 -c 'import json,sys; print(json.dumps({"prompt": open(sys.argv[1]).read(), "n_predict": int(sys.argv[2]), "temperature": 0, "seed": 1234, "cache_prompt": False}))' "$pf" "$npred" \
                | curl -s --max-time "$GEN_TIMEOUT_N" -H 'Content-Type: application/json' --data-binary @- \
                    "http://127.0.0.1:$PORT/completion" -o "$OUT/gen-$label-$rep-b.json" &
            local pb=$!
            wait "$pa" "$pb"; rc_last=$?
            wall1=$(date +%s.%N)
            # BEGIN block: the script's stdin is /dev/null — a record rule never fires
            awk -v w="$(echo "$wall1 $wall0" | awk '{printf "%.3f", $1-$2}')" 'BEGIN{printf "wall_s=%s\n", w}' >> "$OUT/wall-$label-$rep.txt"
        done
    else
        for rep in $(seq 1 "$reps"); do
            python3 -c 'import json,sys; print(json.dumps({"prompt": open(sys.argv[1]).read(), "n_predict": int(sys.argv[2]), "temperature": 0, "seed": 1234, "cache_prompt": False}))' "$pf" "$npred" \
                | curl -s --max-time "${GEN_TIMEOUT_S}" -H 'Content-Type: application/json' --data-binary @- \
                    "http://127.0.0.1:$PORT/completion" -o "$OUT/gen-$label-$rep.json"
            rc_last=$?
        done
    fi
    t1=$(date -u +%FT%TZ)
    # API-error detection (curl exits 0 on HTTP 4xx/5xx bodies — the n32
    # attempt-1 lesson: 400s recorded as rc=0): a gen file containing "error"
    # marks the arm rc=3 (API error) with the body kept as evidence.
    local gf
    for gf in "$OUT"/gen-$label-*.json; do
        [ -f "$gf" ] || continue
        if grep -q '"error"' "$gf" 2>/dev/null; then
            rc_last=3
            log "ARM $label: API ERROR in $(basename "$gf"): $(head -c 160 "$gf")"
        fi
    done
    stop_pid "$pidf"
    port_settle || log "ARM $label: post-arm port settle timed out"
    probe_mark "$label-post"; post="$PROBE_V"; post_class="$(classify "$post")"
    local note="rc=$rc_last slot_ctx=$slot_ctx"
    echo "$label,$wl,$cfg,$np,$ctx,$reps,$npred,$rc_last,$pre_class,$post_class,$pre,$post,$(sibling_check),$t0,$t1,$note" >> "$OUT/arm_index.csv"
    log "ARM $label done (rc=$rc_last, class $pre_class/$post_class)"
    [ "$rc_last" = "0" ]
}

# --- long-ctx arm (campaign L). Same as run_arm but: prompt via builder +
# /tokenize verify; REPS/N_PREDICT per L; longer timeouts. $1=label $2=cfg
# $3=ctx $4=extra_env
run_arm_long() {
    local label="$1" cfg="$2" ctx="$3" extra_env="${4:-}"
    local wl="L$((ctx / 1024))k"
    local slog="$OUT/server-$label.log" pidf="$OUT/$label.pid" pidf_raw="$OUT/$label.pid.raw"
    local spec_flags pf
    spec_flags="$(spec_flags_of "$cfg")"
    pf="$OUT/prompt-L$ctx.txt"
    # launch server first (prompt calibration needs /tokenize on the live server)
    sb="$(sibling_check)"
    local swait=0
    while [ "$sb" != "no" ] && [ "$swait" -lt "$SIB_ARM_WAIT" ]; do
        sleep 30; swait=$((swait + 30)); sb="$(sibling_check)"
    done
    [ "$swait" -gt 0 ] && log "ARM $label: pre-arm sibling wait ${swait}s (final $sb)"
    probe_mark "$label-pre"; local pre="$PROBE_V"; local pre_class="$(classify "$pre")"
    log "ARM $label ($wl/$cfg ctx=$ctx: $spec_flags $extra_env) start probe-pre=${pre}s($pre_class) sibling=$sb"
    local t0 t1 rc_last=0
    t0=$(date -u +%FT%TZ)
    orphan_sweep
    ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD" $extra_env
      cd "$TREE" || exit 1
      # shellcheck disable=SC2086
      setsid nohup "$BIN/llama-server" -m "$MODEL" --jinja -ngl 99 --ctx-size "$ctx" \
        --host 127.0.0.1 --port "$PORT" -fa on --cache-type-k f16 --cache-type-v f16 -np 1 \
        $spec_flags > "$slog" 2>&1 < /dev/null & echo $! > "$pidf_raw" )
    # PID resolve WITH RETRY (the attempt-2 race class)
    local rp="" try=0
    while [ "$try" -lt 15 ]; do
        rp="$(cat "$pidf_raw" 2>/dev/null)"
        if [ -n "$rp" ] && tr '\0' ' ' < "/proc/$rp/cmdline" 2>/dev/null | grep -q llama-server; then break; fi
        rp=""
        rp="$(ps -eo pid=,args= | grep "[l]lama-server" | grep -F "$(basename "$MODEL")" | awk '{print $1}' | head -1)"
        [ -n "$rp" ] && break
        sleep 2; try=$((try + 1))
    done
    [ -n "$rp" ] || { log "ARM $label: PID resolve FAIL"; echo "$rp" > "$pidf"; rm -f "$pidf_raw"
        echo "$label,$wl,$cfg,1,$ctx,$REPS_L,$N_PREDICT_L,FAIL-PID,$pre_class,-,$pre,-,-,$t0,-,pid-resolve" >> "$OUT/arm_index.csv"; return 1; }
    echo "$rp" > "$pidf"; rm -f "$pidf_raw"
    if ! wait_health "$PORT" "$pidf" 600; then
        local geom; geom="$(grep -i -m3 "error\|fail\|memory\|allocate" "$slog" 2>/dev/null | head -3 | tr '\n' ' ' | cut -c1-200)"
        log "ARM $label: health FAIL at ctx=$ctx — evidence: ${geom:-none} (KV/VRAM wall candidate)"
        stop_pid "$pidf"
        port_settle || log "ARM $label: post-fail port settle timed out"
        probe_mark "$label-post"; local post="$PROBE_V"; local post_class="$(classify "$post")"
        echo "$label,$wl,$cfg,1,$ctx,$REPS_L,$N_PREDICT_L,LOAD-FAIL,$pre_class,$post_class,$pre,$post,-,$t0,$(date -u +%FT%TZ),$geom" >> "$OUT/arm_index.csv"
        echo "$label" >> "$OUT/load-fail-$ctx.txt"
        return 1
    fi
    CONSEC_HEALTH_FAIL=0
    # calibrate + build the workload prompt against the live server
    if ! build_longctx_prompt "$ctx" "$pf"; then
        log "ARM $label: prompt build FAILED — arm aborted"; stop_pid "$pidf"
        echo "$label,$wl,$cfg,1,$ctx,$REPS_L,$N_PREDICT_L,PROMPT-FAIL,$pre_class,-,$pre,-,-,$t0,-,prompt" >> "$OUT/arm_index.csv"
        return 1
    fi
    local rep
    for rep in $(seq 1 "$REPS_L"); do
        python3 -c 'import json,sys; print(json.dumps({"prompt": open(sys.argv[1]).read(), "n_predict": int(sys.argv[2]), "temperature": 0, "seed": 1234, "cache_prompt": False}))' "$pf" "$N_PREDICT_L" \
            | curl -s --max-time "$GEN_TIMEOUT_L" -H 'Content-Type: application/json' --data-binary @- \
                "http://127.0.0.1:$PORT/completion" -o "$OUT/gen-$label-$rep.json"
        rc_last=$?
        log "ARM $label rep=$rep rc=$rc_last (rep1=cold-map rep2+=warm-map per §10)"
    done
    t1=$(date -u +%FT%TZ)
    # API-error detection (the attempt-1 lesson: curl exits 0 on HTTP error bodies)
    local gf
    for gf in "$OUT"/gen-$label-*.json; do
        [ -f "$gf" ] || continue
        if grep -q '"error"' "$gf" 2>/dev/null; then
            rc_last=3
            log "ARM $label: API ERROR in $(basename "$gf"): $(head -c 160 "$gf")"
        fi
    done
    stop_pid "$pidf"
    port_settle || log "ARM $label: post-arm port settle timed out"
    probe_mark "$label-post"; post="$PROBE_V"; post_class="$(classify "$post")"
    echo "$label,$wl,$cfg,1,$ctx,$REPS_L,$N_PREDICT_L,$rc_last,$pre_class,$post_class,$pre,$post,$(sibling_check),$t0,$t1,prompt_tokens=$(cat "$pf.tokcount" 2>/dev/null || echo ?)" >> "$OUT/arm_index.csv"
    log "ARM $label done (rc=$rc_last, class $pre_class/$post_class)"
    [ "$rc_last" = "0" ]
}

run_campaign() { # $1=S|L|N
    local c="$1"
    OUT="$BASE_OUT/$c"
    mkdir -p "$OUT"
    : > "$OUT/probes.log"
    echo "arm,workload,config,np,ctx,reps,n_predict,rc,class_pre,class_post,probe_pre_s,probe_post_s,sibling,t0_utc,t1_utc,note" > "$OUT/arm_index.csv"
    log "=== CAMPAIGN $c start (OUT=$OUT) ==="

    # --- device enumeration (early warning only — NOT the proof; the trivial-kernel
    # preflight below is the proof per the recorded wedge-class trap) ---
    if command -v sycl-ls >/dev/null 2>&1; then
        sycl-ls 2>/dev/null | head -5 | sed 's/^/  sycl-ls: /' | tee -a "$OUT/progress.log" || true
    fi

    # --- acquisition: 2-consecutive QUIET + sibling clear, deadline -> best-available ---
    local deadline=$(( $(date +%s) + WAIT_MINUTES * 60 ))
    local consec=0 last_v="" probes_n=0 best_v="" best_class="DEGRADED"
    local got_window=0
    while [ "$(date +%s)" -lt "$deadline" ]; do
        probe_mark "acq-$probes_n"; local v="$PROBE_V"; local cl="$(classify "$v")"
        probes_n=$((probes_n + 1))
        # track best available (lowest elapsed) for the deadline path
        if [ -z "$best_v" ] || awk "BEGIN{exit !($v < $best_v)}"; then best_v="$v"; best_class="$cl"; fi
        local sb; sb="$(sibling_check)"
        if [ "$cl" = "QUIET" ]; then
            consec=$((consec + 1))
            if [ "$consec" -ge "$CONSEC_NEEDED" ] && [ "$sb" = "no" ]; then
                log "WINDOW acquired: ${consec}-consecutive QUIET (probe $probes_n, ${v}s, sibling clear)"
                echo "QUIET" > "$OUT/window_class.txt"
                got_window=1
                break
            fi
        else
            [ "$consec" -gt 0 ] && log "acquisition: streak reset at probe $probes_n (${v}s $cl)"
            consec=0
        fi
        sleep "$POLL_S"
    done
    if [ "$got_window" != "1" ]; then
        # deadline path (bf16-lane rule 2): proceed with the best available window,
        # stamp its class HONESTLY — never launder, never hide.
        log "DEADLINE reached (no ${CONSEC_NEEDED}-consecutive QUIET in ${WAIT_MINUTES}min): proceeding with best-available window ${best_v}s class=$best_class — HONEST STAMP; verdict-grade caps at REPORT-ONLY for this campaign"
        echo "$best_class" > "$OUT/window_class.txt"
        echo "deadline_proceed best=${best_v}s class=$best_class probes=$probes_n" >> "$OUT/window_class.txt"
    fi

    # --- preflight: trivial-kernel RUN (the recorded wedge-class trap: binding +
    # enumeration prove ALIVE, not that kernels EXECUTE) + spec-path smoke ---
    sb="$(sibling_check)"
    local swait=0
    while [ "$sb" != "no" ] && [ "$swait" -lt "$PREFLIGHT_SIB_WAIT" ]; do
        sleep 30; swait=$((swait + 30)); sb="$(sibling_check)"
    done
    log "preflight: trivial-kernel llama-bench run (pp32/tg32) — kernel EXECUTION proof"
    probe_mark "preflight-bench-pre"
    ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD"
      timeout 300 "$BIN/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 -p 32 -n 32 ) \
        > "$OUT/preflight-bench.log" 2>&1
    local pf_rc=$?
    probe_mark "preflight-bench-post"
    log "preflight bench rc=$pf_rc (tail: $(tail -2 "$OUT/preflight-bench.log" | tr '\n' ' ' | cut -c1-160))"
    if [ "$pf_rc" != "0" ]; then
        log "PREFLIGHT FAIL (rc=4 DEVICE-SUSPECT): trivial kernel did not run"
        echo 4 > "$OUT/e2e.done"; exit 4
    fi
    log "preflight: spec-path smoke (def preset, n_predict=16, MTP_DV debug)"
    ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD" GGML_SYCL_MTP_DV_DEBUG=1 GGML_SYCL_MTP_DV_STATS_VERBOSE=1
      cd "$TREE" || exit 1
      setsid nohup "$BIN/llama-server" -m "$MODEL" --jinja -ngl 99 --ctx-size 4096 \
        --host 127.0.0.1 --port "$PORT" -fa on --cache-type-k f16 --cache-type-v f16 -np 1 \
        --spec-type ngram-mod > "$OUT/smoke-server.log" 2>&1 < /dev/null & echo $! > "$OUT/smoke.pid.raw" )
    local smoke_pid_raw; smoke_pid_raw="$(cat "$OUT/smoke.pid.raw" 2>/dev/null)"
    local smoke_pid=""
    if [ -n "$smoke_pid_raw" ] && tr '\0' ' ' < "/proc/$smoke_pid_raw/cmdline" 2>/dev/null | grep -q llama-server; then
        smoke_pid="$smoke_pid_raw"
    else
        smoke_pid="$(ps -eo pid=,args= | grep "[l]lama-server" | grep -F "$(basename "$MODEL")" | awk '{print $1}' | head -1)"
    fi
    [ -n "$smoke_pid" ] && echo "$smoke_pid" > "$OUT/smoke.pid"
    local smoke_ok=0 i=0
    while [ "$i" -lt 420 ]; do
        if curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q 200; then smoke_ok=1; break; fi
        if [ -n "$smoke_pid" ] && ! kill -0 "$smoke_pid" 2>/dev/null; then break; fi
        sleep 2; i=$((i+2))
    done
    local smoke_rc=1
    if [ "$smoke_ok" = 1 ]; then
        printf '%s' "$PROMPT_P2" > "$OUT/.prompt-smoke.txt"
        python3 -c 'import json,sys; print(json.dumps({"prompt": open(sys.argv[1]).read(), "n_predict": 16, "temperature": 0, "seed": 1234, "cache_prompt": False}))' "$OUT/.prompt-smoke.txt" \
            | curl -s --max-time 120 -H 'Content-Type: application/json' --data-binary @- \
                "http://127.0.0.1:$PORT/completion" -o "$OUT/smoke-gen.json"
        smoke_rc=$?
    fi
    [ -n "$smoke_pid" ] && { kill "$smoke_pid" 2>/dev/null; for _ in $(seq 1 10); do kill -0 "$smoke_pid" 2>/dev/null || break; sleep 1; done; kill -9 "$smoke_pid" 2>/dev/null; }
    if [ "$smoke_rc" != 0 ]; then
        log "SMOKE FAIL (rc=4 DEVICE-SUSPECT): tail: $(tail -3 "$OUT/smoke-server.log" 2>/dev/null | tr '\n' ' ' | cut -c1-200)"
        echo 4 > "$OUT/e2e.done"; exit 4
    fi
    grep -c "draft acceptance" "$OUT/smoke-server.log" 2>/dev/null | sed 's/^/  smoke: draft-acceptance lines: /' | tee -a "$OUT/progress.log" || true
    grep -m2 "\[mtp-dv\]" "$OUT/smoke-server.log" 2>/dev/null | sed 's/^/  smoke: /' | tee -a "$OUT/progress.log" || true
    log "preflight OK (bench rc=0, smoke rc=0)"

    # --- w0 anchor (window-rate stamp; same metric class as the campaign: tg) ---
    probe_mark "w0-ctrl-pre"; local w0_pre="$PROBE_V"
    ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD"
      timeout "$ARM_TIMEOUT_S" "$BIN/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 -p 512 -n 128 ) \
        > "$OUT/w0-ctrl.log" 2>&1
    local w0_rc=$?
    probe_mark "w0-ctrl-post"; local w0_post="$PROBE_V"
    local W0_TG; W0_TG="$(grep -oE 'tg128[ ]*\|[ ]*[0-9]+\.?[0-9]*' "$OUT/w0-ctrl.log" 2>/dev/null | head -1 | grep -oE '[0-9]+\.?[0-9]*$' || true)"
    echo "w0-ctrl,w0,anchor,1,512,1,128,$w0_rc,$(classify "$w0_pre"),$(classify "$w0_post"),$w0_pre,$w0_post,$(sibling_check),$(date -u +%FT%TZ),-,$(date -u +%FT%TZ),w0=$W0_TG" >> "$OUT/arm_index.csv"
    log "W0 anchor: ${W0_TG:-NO-LINE} t/s tg128 (rc=$w0_rc, floor >=$W0_FLOOR)"
    local w0_gate="PASS"
    if [ -z "$W0_TG" ] || awk "BEGIN{exit !($W0_TG < $W0_FLOOR)}"; then
        w0_gate="FAIL-REPORT-ONLY"
        log "W0 gate FAIL (${W0_TG:-none} < $W0_FLOOR) — campaign caps at REPORT-ONLY"
    fi
    echo "$W0_TG" > "$OUT/w0_value.txt"

    # --- stack stamp (PRE-REGISTRATION §15) ---
    local pin head branch cr uncommitted
    pin="$(git -C "$TREE" describe --tags 2>/dev/null || echo unknown)"
    head="$(git -C "$TREE" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    branch="$(git -C "$TREE" branch --show-current 2>/dev/null || echo unknown)"
    cr="$(dpkg-query -W -f='${Version}' libze1 2>/dev/null || echo unknown)"
    uncommitted="$(git -C "$TREE" status --porcelain 2>/dev/null | wc -l)"
    {
        echo "host=$(hostname) date_utc=$(date -u +%FT%TZ) campaign=$c"
        echo "tree-pin=$pin tree-head=$head tree-branch=$branch uncommitted_files=$uncommitted"
        echo "kernel=$(uname -r) compute-runtime-libze1=$cr"
        echo "bin_sha llama-server=$(sha256sum "$BIN/llama-server" | cut -c1-16) llama-bench=$(sha256sum "$BIN/llama-bench" | cut -c1-16)"
        echo "lib_sha libggml-sycl=$(sha256sum "$BIN/libggml-sycl.so.1.2.0" 2>/dev/null | cut -c1-16) libggml=$(sha256sum "$BIN/libggml.so.1.2.0" 2>/dev/null | cut -c1-16) libllama=$(sha256sum "$BIN/libllama.so.1.1.1" 2>/dev/null | cut -c1-16)"
        echo "model=$MODEL model_sha=$(sha256sum "$MODEL" | cut -c1-16)"
        echo "RAM_EVENT: guest 9.4G->16G 2026-12-16 (rebooted ~03:50Z; MemTotal 15778504 kB verified; page-cache churn relaxed)"
        echo "POWER_CAP: guest /sys/class/powercap EMPTY (host PL1 not guest-visible; 03:50Z was a GUEST reboot — host runtime value unaffected unless host rebooted; BIOS 12W/128s per 2026-12-12 record; host-side tuning user-owned, unchanged)"
        echo "request_body: temperature=0 seed=1234 cache_prompt=false; n_predict per-campaign (S/N=128, L=256); REPS S=$REPS_S L=$REPS_L"
        echo "configs: ctrl(none) def(ngram-mod 24/48/64=--spec-default) treo(48/2/128) k4v(ngram-map-k4v) short(16/4/7 — not re-measured)"
        echo "workloads: P1 prose / P2 verbatim-echo / P3 JSON / P4 style-following(NEW) / L synthetic agentic transcript(PROXY — not a real agent trace)"
        echo "gates: w0>=${W0_FLOOR} (this window: ${W0_TG:-none} -> $w0_gate); ctrl>=${GATE_TPS}; steady-set drift<=10%; QUIET<=${QUIET_PROBE}s MARGINAL<=${MARGINAL_PROBE}s"
        echo "preflight: bench rc=$pf_rc smoke rc=$smoke_rc (trivial-kernel RUN proof + spec-path smoke)"
    } > "$OUT/stack.txt"
    log "stack.txt stamped (head=$head branch=$branch w0=${W0_TG:-none})"

    # --- arms ---
    case "$c" in
        S)
            run_arm p2-ctrl p2 ctrl 1 4096 "$REPS_S" "$N_PREDICT_S"
            run_arm p2-def  p2 def  1 4096 "$REPS_S" "$N_PREDICT_S"
            run_arm p2-treo p2 treo 1 4096 "$REPS_S" "$N_PREDICT_S"
            run_arm p1-ctrl p1 ctrl 1 4096 "$REPS_S" "$N_PREDICT_S"
            run_arm p1-treo p1 treo 1 4096 "$REPS_S" "$N_PREDICT_S"
            run_arm p3-ctrl p3 ctrl 1 4096 "$REPS_S" "$N_PREDICT_S"
            run_arm p3-def  p3 def  1 4096 "$REPS_S" "$N_PREDICT_S"
            run_arm p4-ctrl p4 ctrl 1 4096 "$REPS_S" "$N_PREDICT_S"
            run_arm p4-def  p4 def  1 4096 "$REPS_S" "$N_PREDICT_S"
            run_arm p4-treo p4 treo 1 4096 "$REPS_S" "$N_PREDICT_S"
            ;;
        L)
            # ladder order: 32k (W4-firing class) -> 96k -> 140k (frontier check;
            # scope-reduction ladder drops 140k first — PRE-REGISTRATION §8)
            run_arm_long l32-ctrl ctrl 32768
            run_arm_long l32-def  def  32768
            run_arm_long l32-treo treo 32768
            run_arm_long l96-ctrl ctrl 98304
            run_arm_long l96-treo treo 98304
            run_arm_long l140-ctrl ctrl 143360
            run_arm_long l140-treo treo 143360
            ;;
        N)
            # self-contained window (PRE-REGISTRATION §5): the np1 reference arms
            # run IN this campaign's window (the stacking rule's no-collapse check
            # needs a same-window np1-ctrl rate; added before any data exists).
            # Geometry amendment (attempt-1 finding, recorded in the README): this
            # tree SPLITS --ctx-size across -np slots (per-slot = ctx/np — the
            # attempt-1 n32 400s: "31801 exceeds available 16384" at --ctx-size
            # 32768 -np 2). So: n4 legs run --ctx-size 8192 (= 4096/slot, matching
            # the n1 reference geometry exactly); n32 legs run --ctx-size 65536
            # (= 32768/slot — the W4-firing class needs per-slot >= 32k; total
            # KV 2x32k sits inside the W4-ext-servable frontier).
            # Geometry check is intrinsic: n4-def launches -np 2 + spec; a rejection
            # is recorded as GEOM-REJECTED (a finding), not a crash.
            run_arm n1-ctrl      p2 ctrl 1 4096  "$REPS_S" "$N_PREDICT_S"
            run_arm n1-def       p2 def  1 4096  "$REPS_S" "$N_PREDICT_S"
            run_arm n4-ctrl      p2 ctrl 2 8192  "$REPS_S" "$N_PREDICT_S" "" 4096
            run_arm n4-def       p2 def  2 8192  "$REPS_S" "$N_PREDICT_S" "" 4096
            # 32k-per-slot legs (W4-firing class; prompt built once here, cached)
            run_arm n32-ctrl     L32 ctrl 2 65536 "$REPS_S" "$N_PREDICT_S" "" 32768
            run_arm n32-def      L32 def  2 65536 "$REPS_S" "$N_PREDICT_S" "" 32768
            run_arm n32-def-w4off L32 def 2 65536 "$REPS_S" "$N_PREDICT_S" "GGML_SYCL_SPARSE_FA=0" 32768
            ;;
        *)
            log "BAD CAMPAIGN=$c"; echo 2 > "$OUT/e2e.done"; exit 2
            ;;
    esac

    echo 0 > "$OUT/e2e.done"
    log "=== CAMPAIGN $c COMPLETE (rc=0) ==="
}

if [ "$CAMPAIGN" = "ALL" ]; then
    for c in S N L; do run_campaign "$c"; done
else
    run_campaign "$CAMPAIGN"
fi
