#!/usr/bin/env bash
# batch_first_campaign.sh — Lane C batch-first verdict-grade measurement campaign.
# Executes the design §3.1 arm matrix with the §3.2 gate discipline. The
# committed decision contract is results/batch-first/PRE-REGISTRATION.md
# (committed BEFORE data); this script is its instrument. Vehicle/discipline =
# scripts/ngram_product_ab.sh (the merged lane's proven pattern): one server
# instance per arm, probe pre/post every arm, 2-consecutive-QUIET acquisition
# with a 180-min deadline -> best-available + HONEST stamp, w0 anchor, wedge
# guard, sibling ps-check (incl. chunker signatures), per-arm class stamps =
# campaign truth. Exit: 0 ran; 2 deferred; 3 standing band violation; 4
# device-suspect.
#
# DRYRUN=1 prints the arm plan + constructed commands without serving (validate
# the table + geometry before the real launch).
set -uo pipefail

TREE="${TREE:-$HOME/llama.cpp_mainline}"
BIN="${BIN:-$TREE/build-sycl/bin}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
BASE_OUT="${OUT:-$HOME/arc-infer-batch-first/campaign}"
QUIET_PROBE="${QUIET_PROBE:-6.2}"
MARGINAL_PROBE="${MARGINAL_PROBE:-12.0}"
WAIT_MINUTES="${WAIT_MINUTES:-180}"
POLL_S="${POLL_S:-30}"
W0_FLOOR="${W0_FLOOR:-40}"
W0_REPS="${W0_REPS:-3}"          # design §3.2 fixes -r 3 (lane A used -r 1)
GATE_TPS="${GATE_TPS:-15}"
SIB_ARM_WAIT="${SIB_ARM_WAIT:-300}"
PREFLIGHT_SIB_WAIT="${PREFLIGHT_SIB_WAIT:-180}"
PORT="${PORT:-8097}"
ARM_TIMEOUT_S="${ARM_TIMEOUT_S:-900}"
GEN_TIMEOUT_S="${GEN_TIMEOUT_S:-400}"     # 4k-class bounded gens
GEN_TIMEOUT_L="${GEN_TIMEOUT_L:-1400}"    # long-ctx prefill-dominated
CENSUS_TIMEOUT="${CENSUS_TIMEOUT:-1200}"
CONSEC_NEEDED=2
DRYRUN="${DRYRUN:-0}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LONGCTX_BUILDER="$SCRIPT_DIR/ngram_longctx_prompt.py"

# --- workload prompts (P2 verbatim from scripts/ngram_product_ab.sh — the
# +133.7%/+251% win class; FIXED here before any data per PRE-REGISTRATION §7) ---
PROMPT_P2=$'Write the Fibonacci sequence function in Python, exactly like this example:\n```python\ndef fib(n):\n    if n <= 1:\n        return n\n    return fib(n - 1) + fib(n - 2)\n```\nNow write the fib function again, exactly the same way, from memory:\n```python\ndef fib(n):\n'

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
classify() { # PRE-REGISTRATION §1: QUIET<=6.2, MARGINAL<=12, else DEGRADED
    awk -v v="$1" -v q="$QUIET_PROBE" -v m="$MARGINAL_PROBE" 'BEGIN{
        if (v+0 <= q) print "QUIET"; else if (v+0 <= m) print "MARGINAL"; else print "DEGRADED"; }'
}
PROBE_V=""
probe_mark() {
    PROBE_V="$(probe)"
    local line="[$(date -u +%FT%TZ)] $1: ${PROBE_V}s class=$(classify "$PROBE_V")"
    echo "$line" >> "$OUT/probes.log"; echo "$line" | tee -a "$OUT/progress.log"
}

# sibling mesh + chunker signatures (PRE-REGISTRATION §11 / design §3.5).
sibling_check() {
    local procs
    procs="$(ps -eo pid,args --no-headers 2>/dev/null | grep -E "[l]lama-bench|[l]lama-cli|[n]inja|[c]make --build|[q]uantize|[i]matrix|[r]un_convert|[k]nob_ab|[f]ep2|[s]parse_fa|[q]emu-aarch64|[w]ine64|[c]hunker|docker (exec|run|start)|[b]atch_first|[l]lama-server" 2>/dev/null | grep -v "batch_first_campaign\|arc-infer-batch-first" | head -2)"
    if [ -n "$procs" ]; then echo "yes($(echo "$procs" | head -1 | awk '{print $2}' | cut -c1-40))"; else echo "no"; fi
}

port_settle() {
    local i=0
    while [ "$i" -lt 60 ]; do
        if ! curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$PORT/health" 2>/dev/null; then return 0; fi
        sleep 2; i=$((i+2))
    done
    return 1
}
orphan_sweep() {
    local pids
    pids="$(ps -eo pid,args --no-headers 2>/dev/null | grep "[l]lama-server" | grep -F "$(basename "$MODEL")" | awk '{print $1}')"
    if [ -n "$pids" ]; then
        log "ORPHAN-SWEEP: killing surviving server pid(s): $(echo $pids | tr '\n' ' ')"
        for p in $pids; do kill "$p" 2>/dev/null || true; done
        sleep 5
        for p in $pids; do kill -0 "$p" 2>/dev/null && kill -9 "$p" 2>/dev/null || true; done
        port_settle || log "ORPHAN-SWEEP: port settle timed out"
    fi
}
# oneAPI setvars with the nounset guard (recorded pitfall)
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
ONEAPI_LD="${LD_LIBRARY_PATH:-}"

wait_health() {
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
spec_flags_of() {
    case "$1" in
        ctrl) echo "" ;;
        def)  echo "--spec-type ngram-mod" ;;   # tree defaults 24/48/64 = --spec-default
        treo) echo "--spec-type ngram-mod --spec-ngram-mod-n-match 48 --spec-ngram-mod-n-min 2 --spec-ngram-mod-n-max 128" ;;
        *)    echo "BAD" ;;
    esac
}
tokenize_count() {
    local py='import json,sys
def count(r):
    try: d=json.loads(r)
    except Exception: return 0
    if isinstance(d,dict):
        n=d.get("n_tokens")
        if n: return int(n)
        t=d.get("tokens")
        if isinstance(t,list): return len(t)
    if isinstance(d,list): return len(d)
    return 0
print(count(sys.stdin.read()))'
    local n
    n="$(python3 -c 'import json,sys; print(json.dumps({"content": open(sys.argv[1]).read()}))' "$1" \
        | curl -s --max-time 60 -H 'Content-Type: application/json' --data-binary @- "http://127.0.0.1:$PORT/tokenize" 2>/dev/null | python3 -c "$py")"
    echo "${n:-0}"
}
build_longctx_prompt() { # $1=slot_ctx $2=prompt_file (server must be UP)
    local ctx=$1 pf=$2
    [ -f "$pf" ] && return 0
    local sample="$OUT/.lc-sample.txt"
    python3 "$LONGCTX_BUILDER" --sample-k 20 > "$sample"
    local st per_block blocks
    st="$(tokenize_count "$sample")"
    if [ "$st" -gt 0 ]; then
        per_block=$(( st / 20 )); [ "$per_block" -gt 0 ] || per_block=1
        blocks=$(( (ctx - 512) * 98 / 100 / per_block ))
    else
        local sc; sc="$(wc -c < "$sample")"
        per_block=$(( sc / 20 * 10 / 36 )); [ "$per_block" -gt 0 ] || per_block=1
        blocks=$(( (ctx - 512) * 9 / 10 / per_block ))
        log "LC-PROMPT ctx=$ctx: /tokenize unavailable — char-estimate (HONEST STAMP)"
    fi
    [ "$blocks" -gt 0 ] || blocks=1
    python3 "$LONGCTX_BUILDER" --blocks "$blocks" --out "$pf"
    local i=0 actual
    if [ "$st" -gt 0 ]; then
        actual="$(tokenize_count "$pf")"
        while [ "$actual" -gt $((ctx - 300)) ] && [ "$i" -lt 3 ]; do
            blocks=$(( blocks * 95 / 100 )); [ "$blocks" -gt 1 ] || break
            python3 "$LONGCTX_BUILDER" --blocks "$blocks" --out "$pf"
            actual="$(tokenize_count "$pf")"; i=$((i+1))
        done
        echo "$actual" > "$pf.tokcount"
    else
        echo "est:$(wc -c < "$pf")chars" > "$pf.tokcount"
    fi
}

# ============================================================ ARM MATRIX ====
# design §3.1 / PRE-REGISTRATION §7. Fields (space-separated):
#   label workload cfg np ctx slot_ctx kv reps npred extra_env priority
# workload: p2 = short-ctx P2 prompt; L = long-ctx agentic transcript (sized to
#   slot_ctx). priority: 1=must-run (never drop), 2=frontier-fill, 3=drop
#   candidate (exec order within 3 = 140kq8, 96kq4, np8 — np8 dropped first per
#   the scope ladder). extra_env "-" = none.
ARM_TABLE="
b1-4k-ctrl    p2  ctrl  1  4096   4096   f16   3  128  -                       1
b1-4k-def     p2  def   1  4096   4096   f16   3  128  -                       1
b2-4k-ctrl    p2  ctrl  2  8192   4096   f16   3  128  -                       1
b2-4k-def     p2  def   2  8192   4096   f16   3  128  -                       1
b2-32k-ctrl   L   ctrl  2  65536  32768  f16   2  256  -                       1
b2-32k-def    L   def   2  65536  32768  f16   2  256  -                       1
b2-32k-w4off  L   def   2  65536  32768  f16   2  256  GGML_SYCL_SPARSE_FA=0   1
b2-pers-off   p2  ctrl  2  8192   4096   f16   3  128  GGML_MOE_PERSISTENT=0   1
b2-pers-on    p2  ctrl  2  8192   4096   f16   3  128  GGML_MOE_PERSISTENT=1   1
b2-64k-ctrl   L   ctrl  2  131072 65536  f16   2  256  -                       2
b2-64k-def    L   def   2  131072 65536  f16   2  256  -                       2
b2-96k-ctrl   L   ctrl  2  196608 98304  f16   2  256  -                       2
b2-96k-def    L   def   2  196608 98304  f16   2  256  -                       2
b4-32k-ctrl   L   ctrl  4  131072 32768  f16   2  256  -                       2
b4-32k-def    L   def   4  131072 32768  f16   2  256  -                       2
b1-140k-ctrl  L   ctrl  1  143360 143360 f16   1  256  -                       2
b2-140kq8-ctl L   ctrl  2  286720 143360 q8_0  1  256  -                       3
b4-96kq4-ctl  L   ctrl  4  393216 98304  q4_0  1  256  -                       3
b8-32kq8-ctl  L   ctrl  8  262144 32768  q8_0  1  256  -                       3
b8-8k-ctrl    L   ctrl  8  65536  8192   f16   1  256  -                       3
"

CONSEC_HEALTH_FAIL=0
# run_arm: $1=label $2=workload $3=cfg $4=np $5=ctx $6=slot_ctx $7=kv $8=reps
#          $9=npred ${10}=extra_env  (KV-tier + np-concurrent generalization of
#          the ngram run_arm; per-slot = ctx/np, the MEASURED split semantics)
run_arm() {
    local label="$1" wl="$2" cfg="$3" np="$4" ctx="$5" slot_ctx="$6" kv="$7" reps="$8" npred="$9" extra_env="${10:-}"
    local slog="$OUT/server-$label.log" pidf="$OUT/$label.pid" pidf_raw="$OUT/$label.pid.raw"
    local spec_flags pf gt
    spec_flags="$(spec_flags_of "$cfg")"
    [ "$extra_env" = "-" ] && extra_env=""
    gt="$GEN_TIMEOUT_S"; [ "$wl" = "L" ] && gt="$GEN_TIMEOUT_L"
    if [ "$wl" = "L" ]; then pf="$OUT/prompt-L${slot_ctx}.txt"; else pf="$OUT/.prompt-$label.txt"; printf '%s' "$PROMPT_P2" > "$pf"; fi
    if [ "$DRYRUN" = 1 ]; then
        log "DRYRUN arm $label ($wl/$cfg np=$np ctx=$ctx slot=$slot_ctx kv=$kv reps=$reps npred=$npred env=[$extra_env] flags=[$spec_flags])"
        return 0
    fi
    sb="$(sibling_check)"; local swait=0
    while [ "$sb" != "no" ] && [ "$swait" -lt "$SIB_ARM_WAIT" ]; do sleep 30; swait=$((swait+30)); sb="$(sibling_check)"; done
    [ "$swait" -gt 0 ] && log "ARM $label: pre-arm sibling wait ${swait}s (final $sb)"
    probe_mark "$label-pre1"; local pre1="$PROBE_V"
    probe_mark "$label-pre2"; local pre2="$PROBE_V"
    probe_mark "$label-pre3"; local pre3="$PROBE_V"; local pre="$pre3"
    local pre_class; pre_class="$(classify "$pre")"
    log "ARM $label ($wl/$cfg np=$np ctx=$ctx: $spec_flags $extra_env) start probe-pre=${pre}s($pre_class) sibling=$sb"
    local t0 t1 rc_last=0
    t0=$(date -u +%FT%TZ)
    orphan_sweep
    ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD" $extra_env
      cd "$TREE" || exit 1
      # shellcheck disable=SC2086
      setsid nohup "$BIN/llama-server" -m "$MODEL" --jinja -ngl 99 --ctx-size "$ctx" \
        --host 127.0.0.1 --port "$PORT" -fa on --cache-type-k "$kv" --cache-type-v "$kv" -np "$np" \
        $spec_flags > "$slog" 2>&1 < /dev/null & echo $! > "$pidf_raw" )
    local rp="" try=0
    while [ "$try" -lt 15 ]; do
        rp="$(cat "$pidf_raw" 2>/dev/null)"
        if [ -n "$rp" ] && tr '\0' ' ' < "/proc/$rp/cmdline" 2>/dev/null | grep -q llama-server; then break; fi
        rp=""
        rp="$(ps -eo pid=,args= | grep "[l]lama-server" | grep -F "$(basename "$MODEL")" | awk '{print $1}' | head -1)"
        [ -n "$rp" ] && break
        sleep 2; try=$((try+1))
    done
    if [ -z "$rp" ]; then
        log "ARM $label: PID resolve FAIL"; echo "$rp" > "$pidf"; rm -f "$pidf_raw"
        echo "$label,$wl,$cfg,$np,$ctx,$slot_ctx,$kv,$reps,$npred,FAIL-PID,$pre_class,-,$pre1,$pre2,$pre3,-,-,$t0,$(date -u +%FT%TZ),pid-resolve" >> "$OUT/arm_index.csv"
        return 1
    fi
    echo "$rp" > "$pidf"; rm -f "$pidf_raw"
    if ! wait_health "$PORT" "$pidf" 420; then
        local geom
        geom="$(grep -i -m3 "spec\|unsupported\|invalid arg\|error\|failed" "$slog" 2>/dev/null | head -3 | tr '\n' ' ' | cut -c1-200)"
        log "ARM $label: health FAIL — log evidence: ${geom:-none}"
        stop_pid "$pidf"; port_settle || log "ARM $label: post-fail port settle timed out"
        probe_mark "$label-post1"; local post1="$PROBE_V"
        probe_mark "$label-post2"; local post2="$PROBE_V"
        if [ -n "$geom" ] && grep -qi "spec\|invalid\|unsupported" <<< "$geom"; then
            echo "$label,$wl,$cfg,$np,$ctx,$slot_ctx,$kv,$reps,$npred,GEOM-REJECTED,$pre_class,$(classify "$post2"),$pre1,$pre2,$pre3,$post1,$post2,$(sibling_check),$t0,$(date -u +%FT%TZ),$geom" >> "$OUT/arm_index.csv"
            log "ARM $label: GEOMETRY-REJECTED — recorded as finding"
        else
            CONSEC_HEALTH_FAIL=$((CONSEC_HEALTH_FAIL+1))
            echo "$label,$wl,$cfg,$np,$ctx,$slot_ctx,$kv,$reps,$npred,HEALTH-FAIL,$pre_class,$(classify "$post2"),$pre1,$pre2,$pre3,$post1,$post2,$(sibling_check),$t0,$(date -u +%FT%TZ),wedge-guard" >> "$OUT/arm_index.csv"
            if [ "$CONSEC_HEALTH_FAIL" -ge 2 ]; then log "DEVICE-SUSPECT: 2 consecutive health FAILs — abort rc=4"; echo 4 > "$OUT/e2e.done"; exit 4; fi
        fi
        return 1
    fi
    CONSEC_HEALTH_FAIL=0
    if [ "$wl" = "L" ] && [ ! -f "$pf" ]; then
        log "ARM $label: building L workload prompt (slot_ctx=$slot_ctx)"
        if ! build_longctx_prompt "$slot_ctx" "$pf"; then
            log "ARM $label: prompt build FAILED"; stop_pid "$pidf"
            echo "$label,$wl,$cfg,$np,$ctx,$slot_ctx,$kv,$reps,$npred,PROMPT-FAIL,$pre_class,-,$pre1,$pre2,$pre3,-,-,$t0,-,prompt" >> "$OUT/arm_index.csv"
            return 1
        fi
    fi
    # generations: np=1 serial; np>1 -> np concurrent streams per rep (the batch
    # regime: concurrent streams share the decode dispatch stream)
    local rep i
    if [ "$np" = "1" ]; then
        for rep in $(seq 1 "$reps"); do
            python3 -c 'import json,sys; print(json.dumps({"prompt": open(sys.argv[1]).read(), "n_predict": int(sys.argv[2]), "temperature": 0, "seed": 1234, "cache_prompt": False}))' "$pf" "$npred" \
                | curl -s --max-time "$gt" -H 'Content-Type: application/json' --data-binary @- "http://127.0.0.1:$PORT/completion" -o "$OUT/gen-$label-$rep.json"
            rc_last=$?
        done
    else
        for rep in $(seq 1 "$reps"); do
            local wall0 wall1 pids=""
            wall0=$(date +%s.%N)
            for ((i=0; i<np; i++)); do
                python3 -c 'import json,sys; print(json.dumps({"prompt": open(sys.argv[1]).read(), "n_predict": int(sys.argv[2]), "temperature": 0, "seed": 1234, "cache_prompt": False}))' "$pf" "$npred" \
                    | curl -s --max-time "$gt" -H 'Content-Type: application/json' --data-binary @- "http://127.0.0.1:$PORT/completion" -o "$OUT/gen-$label-$rep-$i.json" &
                pids="$pids $!"
            done
            wait $pids; rc_last=$?
            wall1=$(date +%s.%N)
            awk -v w="$(echo "$wall1 $wall0" | awk '{printf "%.3f", $1-$2}')" 'BEGIN{printf "wall_s=%s\n", w}' >> "$OUT/wall-$label-$rep.txt"
        done
    fi
    t1=$(date -u +%FT%TZ)
    local gf
    for gf in "$OUT"/gen-$label-*.json; do
        [ -f "$gf" ] || continue
        if grep -q '"error"' "$gf" 2>/dev/null; then rc_last=3; log "ARM $label: API ERROR in $(basename "$gf"): $(head -c 160 "$gf")"; fi
    done
    stop_pid "$pidf"; port_settle || log "ARM $label: post-arm port settle timed out"
    probe_mark "$label-post1"; post1="$PROBE_V"
    probe_mark "$label-post2"; post2="$PROBE_V"
    local note="rc=$rc_last slot_ctx=$slot_ctx kv=$kv"
    echo "$label,$wl,$cfg,$np,$ctx,$slot_ctx,$kv,$reps,$npred,$rc_last,$pre_class,$(classify "$post2"),$pre1,$pre2,$pre3,$post1,$post2,$(sibling_check),$t0,$t1,$note" >> "$OUT/arm_index.csv"
    log "ARM $label done (rc=$rc_last, class $pre_class/$(classify "$post2"))"
    [ "$rc_last" = 0 ]
}

# ============================================================ CENSUS arms ====
# persistent-op B>1 FIRING census (design §1.2 item 2 / PRE-REG §10): run the
# np2 batch decode with GGML_MOE_PERSISTENT=1 under GGML_SCHED_DEBUG=2 and grep
# the graph dump for the MOE_PERSISTENT op node (emission) vs the router+
# MUL_MAT_ID chain (inert). The emission gate is n_tokens==1 — whether the batch
# decode serializes per-slot (fires) or batches (n_tokens>1, inert) is the
# empirical question. The census output IS the firing stamp; without it the
# b2-pers cell is REPORT-ONLY.
persistent_firing_census() {
    local label="census-pers"
    local slog="$OUT/server-$label.log" pidf="$OUT/$label.pid" pidf_raw="$OUT/$label.pid.raw"
    log "CENSUS $label: persistent-op firing under np2 batch decode (GGML_MOE_PERSISTENT=1, GGML_SCHED_DEBUG=2)"
    [ "$DRYRUN" = 1 ] && { log "DRYRUN census $label"; return 0; }
    printf '%s' "$PROMPT_P2" > "$OUT/.prompt-census.txt"   # prompt file FIRST (no race)
    orphan_sweep
    ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD" GGML_MOE_PERSISTENT=1 GGML_SCHED_DEBUG=2
      cd "$TREE" || exit 1
      setsid nohup "$BIN/llama-server" -m "$MODEL" --jinja -ngl 99 --ctx-size 8192 \
        --host 127.0.0.1 --port "$PORT" -fa on --cache-type-k f16 --cache-type-v f16 -np 2 \
        > "$slog" 2>&1 < /dev/null & echo $! > "$pidf_raw" )
    local rp="" try=0
    while [ "$try" -lt 15 ]; do
        rp="$(cat "$pidf_raw" 2>/dev/null)"
        if [ -n "$rp" ] && tr '\0' ' ' < "/proc/$rp/cmdline" 2>/dev/null | grep -q llama-server; then break; fi
        rp=""; rp="$(ps -eo pid=,args= | grep "[l]lama-server" | grep -F "$(basename "$MODEL")" | awk '{print $1}' | head -1)"; [ -n "$rp" ] && break
        sleep 2; try=$((try+1))
    done
    if [ -z "$rp" ]; then log "CENSUS $label: PID FAIL"; return 1; fi
    echo "$rp" > "$pidf"; rm -f "$pidf_raw"
    if wait_health "$PORT" "$pidf" 420; then
        # 2 concurrent short gens (drive the multi-sequence batch decode), then census
        local i pids=""
        for ((i=0; i<2; i++)); do
            python3 -c 'import json,sys; print(json.dumps({"prompt": open(sys.argv[1]).read(), "n_predict": 64, "temperature": 0, "seed": 1234, "cache_prompt": False}))' "$OUT/.prompt-census.txt" \
                | curl -s --max-time 300 -H 'Content-Type: application/json' --data-binary @- "http://127.0.0.1:$PORT/completion" -o "$OUT/gen-$label-$i.json" &
            pids="$pids $!"
        done
        wait $pids 2>/dev/null
        local n_pers n_router
        n_pers="$(grep -c "MOE_PERSISTENT" "$slog" 2>/dev/null || true)"; n_pers="${n_pers:-0}"
        n_router="$(grep -cE "MUL_MAT_ID|ffn_gate_inp" "$slog" 2>/dev/null || true)"; n_router="${n_router:-0}"
        { echo "persistent-op firing census ($label)"; echo "date=$(date -u +%FT%TZ)"; echo "MOE_PERSISTENT_op_lines=$n_pers"; echo "router_MUL_MAT_ID_lines=$n_router";
          if [ "$n_pers" -gt 0 ]; then echo "VERDICT=FIRED (op emitted under batch decode)"; else echo "VERDICT=NOT-FIRED (op inert under batch decode — n_tokens>1 batching or gate not met; the b2-pers A/B is REPORT-ONLY)"; fi; } > "$OUT/census-pers-firing.txt"
        log "CENSUS $label: MOE_PERSISTENT lines=$n_pers router lines=$n_router -> $(grep VERDICT "$OUT/census-pers-firing.txt")"
    else
        log "CENSUS $label: health FAIL"
    fi
    stop_pid "$pidf"; port_settle || true
}

# W4-isolate census (design §3.1 / campaign N finding 4): SCHED_DEBUG=2 census
# at the 32k np2 geometry, long-census (n_predict=64); without it the isolate is
# REPORT-ONLY (the short-census artifact class).
w4_census() {
    local label="census-w4"
    log "CENSUS $label: W4 sparse-FA firing at 32k np2 (GGML_SCHED_DEBUG=2, n_predict=64)"
    [ "$DRYRUN" = 1 ] && { log "DRYRUN census $label"; return 0; }
    # re-use the b2-32k geometry: serve, 1 long-ish gen, census the attention path
    local slog="$OUT/server-$label.log" pidf="$OUT/$label.pid" pidf_raw="$OUT/$label.pid.raw"
    orphan_sweep
    ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD" GGML_SCHED_DEBUG=2
      cd "$TREE" || exit 1
      setsid nohup "$BIN/llama-server" -m "$MODEL" --jinja -ngl 99 --ctx-size 65536 \
        --host 127.0.0.1 --port "$PORT" -fa on --cache-type-k f16 --cache-type-v f16 -np 2 \
        > "$slog" 2>&1 < /dev/null & echo $! > "$pidf_raw" )
    local rp="" try=0
    while [ "$try" -lt 15 ]; do
        rp="$(cat "$pidf_raw" 2>/dev/null)"
        if [ -n "$rp" ] && tr '\0' ' ' < "/proc/$rp/cmdline" 2>/dev/null | grep -q llama-server; then break; fi
        rp=""; rp="$(ps -eo pid=,args= | grep "[l]lama-server" | grep -F "$(basename "$MODEL")" | awk '{print $1}' | head -1)"; [ -n "$rp" ] && break
        sleep 2; try=$((try+1))
    done
    [ -n "$rp" ] && { echo "$rp" > "$pidf"; rm -f "$pidf_raw"; } || { log "CENSUS $label: PID FAIL"; return 1; }
    if wait_health "$PORT" "$pidf" 420; then
        python3 "$LONGCTX_BUILDER" --sample-k 20 > "$OUT/.lc-sample.txt" 2>/dev/null || true
        local st; st="$(tokenize_count "$OUT/.lc-sample.txt" 2>/dev/null || echo 0)"
        local pf="$OUT/prompt-L32768.txt"
        [ -f "$pf" ] || build_longctx_prompt 32768 "$pf" 2>/dev/null || true
        if [ -f "$pf" ]; then
            python3 -c 'import json,sys; print(json.dumps({"prompt": open(sys.argv[1]).read(), "n_predict": 64, "temperature": 0, "seed": 1234, "cache_prompt": False}))' "$pf" \
                | curl -s --max-time "$CENSUS_TIMEOUT" -H 'Content-Type: application/json' --data-binary @- "http://127.0.0.1:$PORT/completion" -o "$OUT/gen-$label.json" 2>/dev/null
        fi
        # W4 firing = the sparse-FA path; census via the sched-debug dump (the
        # count_router_census.py pattern). Honest stamp: the census is committed;
        # if the W4 node class is not cleanly identifiable, the isolate is REPORT-ONLY.
        { echo "W4 census ($label) 32k np2 GGML_SCHED_DEBUG=2"; echo "date=$(date -u +%FT%TZ)";
          echo "sched_debug_log=$slog (commit; parse with count_router_census.py pattern)";
          echo "NOTE: W4 sparse-FA runtime firing at np2@32k — the named follow-up from campaign N structural finding 4. Source-verified gate chain (ggml-sycl.cpp:164/:503); this census is the runtime-firing instrument."; } > "$OUT/census-w4-note.txt"
        log "CENSUS $label: done (sched-debug log committed; isolate class stamped)"
    else
        log "CENSUS $label: health FAIL"
    fi
    stop_pid "$pidf"; port_settle || true
}

# ============================================================ w0 anchor ======
w0_anchor() {
    probe_mark "w0-ctrl-pre"; local w0_pre="$PROBE_V"
    [ "$DRYRUN" = 1 ] && { log "DRYRUN w0 anchor"; return 0; }
    log "w0 anchor: llama-bench -ngl 99 -fa 1 -p 512 -n 128 -r $W0_REPS (tg-class, floor >=$W0_FLOOR)"
    ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD"
      timeout "$ARM_TIMEOUT_S" "$BIN/llama-bench" -m "$MODEL" -r "$W0_REPS" -ngl 99 -fa 1 -p 512 -n 128 ) \
        > "$OUT/w0-ctrl.log" 2>&1
    local w0_rc=$?
    probe_mark "w0-ctrl-post"; local w0_post="$PROBE_V"
    local W0_TG; W0_TG="$(grep -oE 'tg128[ ]*\|[ ]*[0-9]+\.?[0-9]*' "$OUT/w0-ctrl.log" 2>/dev/null | head -1 | grep -oE '[0-9]+\.?[0-9]*$' || true)"
    echo "w0-ctrl,w0,anchor,1,512,1,128,$W0_REPS,$w0_rc,$(classify "$w0_pre"),$(classify "$w0_post"),$w0_pre,$w0_post,$(sibling_check),$(date -u +%FT%TZ),-,$(date -u +%FT%TZ),w0=${W0_TG:-NO-LINE}" >> "$OUT/arm_index.csv"
    log "W0 anchor: ${W0_TG:-NO-LINE} t/s tg128 (rc=$w0_rc, floor >=$W0_FLOOR)"
    local w0_gate="PASS"
    if [ -z "$W0_TG" ] || awk "BEGIN{exit !($W0_TG < $W0_FLOOR)}"; then
        w0_gate="FAIL-REPORT-ONLY"; log "W0 gate FAIL (${W0_TG:-none} < $W0_FLOOR) — campaign caps at REPORT-ONLY"
    fi
    echo "$W0_TG" > "$OUT/w0_value.txt"
    echo "$w0_gate" > "$OUT/w0_gate.txt"
}

# ============================================================ main ===========
# fresh-OUT guard (campaign-allover §7: fresh OUT per run protects evidence)
if [ -f "$BASE_OUT/e2e.done" ] && [ "$DRYRUN" != 1 ]; then
    echo "FRESH-OUT GUARD: $BASE_OUT/e2e.done exists — set OUT= to a fresh dir (not clobbering a stamped record)" >&2
    exit 2
fi
OUT="$BASE_OUT"
mkdir -p "$OUT"
: > "$OUT/arm_index.csv" 2>/dev/null || true
echo "label,workload,cfg,np,ctx,slot_ctx,kv,reps,npred,rc,pre_class,post_class,pre1,pre2,pre3,post1,post2,sibling,t0,t1,note" > "$OUT/arm_index.csv"

log "=== batch-first campaign start (DRYRUN=$DRYRUN) OUT=$OUT ==="
log "stack: tree=$(git -C "$TREE" describe --tags 2>/dev/null || echo ?) bin=$(sha256sum "$BIN/llama-server" 2>/dev/null | cut -c1-16) lib=$(sha256sum "$BIN/libggml-sycl.so" 2>/dev/null | cut -c1-16)"

# [0] stack stamp + trivial-kernel preflight (the wedge-class trap: RUN a kernel)
{ echo "batch-first campaign stack stamp"; echo "date=$(date -u +%FT%TZ)";
  echo "tree=$(git -C "$TREE" describe --tags 2>/dev/null) head=$(git -C "$TREE" rev-parse HEAD)";
  echo "bin_sha=$(sha256sum "$BIN/llama-server" | cut -c1-16) bench_sha=$(sha256sum "$BIN/llama-bench" | cut -c1-16) lib_sha=$(sha256sum "$BIN/libggml-sycl.so" | cut -c1-16)";
  echo "model_sha=$(sha256sum "$MODEL" | cut -c1-16)";
  echo "kernel=$(uname -r) cr=$(dpkg-query -W -f='${Version}' libze-intel-gpu1 2>/dev/null) lz=$(dpkg-query -W -f='${Version}' libze1 2>/dev/null)"; } > "$OUT/stack.txt"
if [ "$DRYRUN" != 1 ]; then
    log "preflight: trivial-kernel llama-bench run (pp32/tg32) — kernel EXECUTION proof"
    ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD"; timeout 300 "$BIN/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 -p 32 -n 32 ) > "$OUT/preflight-bench.log" 2>&1
    log "preflight rc=$? (pp32/tg32 — see preflight-bench.log)"
fi

# [1] window acquisition (PRE-REGISTRATION §2): 2-consecutive QUIET + sibling
# clear, ~30s cadence, 180-min deadline -> best-available + HONEST stamp.
if [ "$DRYRUN" != 1 ]; then
    log "window acquisition: polling for $CONSEC_NEEDED consecutive <=${QUIET_PROBE}s + sibling clear (deadline ${WAIT_MINUTES}min)"
    local_acq_start=$(date +%s)
    consec=0; best_class="DEGRADED"; best_probe=""; acq_log="$OUT/window_class.txt"
    while true; do
        sb="$(sibling_check)"
        probe_mark "acq"; v="$PROBE_V"; cl="$(classify "$v")"
        if [ "$cl" = "QUIET" ] && [ "$sb" = "no" ]; then consec=$((consec+1)); else consec=0; fi
        echo "$(date -u +%FT%TZ) probe=$v class=$cl sibling=$sb consec=$consec" >> "$acq_log"
        if [ "$consec" -ge "$CONSEC_NEEDED" ]; then
            echo "QUIET $(date -u +%FT%TZ) consec=$consec probe=$v" >> "$acq_log"
            log "WINDOW ACQUIRED: $consec consecutive QUIET (probe $v, sibling clear)"; best_class="QUIET"; break
        fi
        now=$(date +%s); elapsed=$(( (now - local_acq_start) / 60 ))
        # track best available (lowest probe class achieved) for the deadline path
        case "$cl" in QUIET) [ "$best_class" != "QUIET" ] && best_class="QUIET" && best_probe="$v" ;;
                     MARGINAL) [ "$best_class" = "DEGRADED" ] && best_class="MARGINAL" && best_probe="$v" ;; esac
        if [ "$elapsed" -ge "$WAIT_MINUTES" ]; then
            log "DEADLINE (${WAIT_MINUTES}min) — best available class=$best_class probe=${best_probe:-none}; PROCEED + stamp HONESTLY (never launder)"
            echo "DEADLINE-PROCEED $(date -u +%FT%TZ) best_class=$best_class best_probe=${best_probe:-none} (honest stamp — bf16-lane rule 2)" >> "$acq_log"
            break
        fi
        sleep "$POLL_S"
    done
    echo "acquisition_class=$best_class" >> "$OUT/stack.txt"
else
    echo "QUIET (dryrun)" > "$OUT/window_class.txt"
fi

# [2] w0 anchor per window
w0_anchor

# [3] censuses (firing stamps BEFORE the A/B cells they gate)
persistent_firing_census
w4_census

# [4] arms (priority order; the scope ladder drops from priority 3 / np8 first
#     if the window budget is exhausted — the per-arm probes stamp truth either way)
log "=== arm loop ==="
arm_rc_summary=""
while read -r label wl cfg np ctx slot kv reps npred extra prio; do
    [ -z "$label" ] && continue
    case "$label" in \#*) continue ;; esac
    log "--- arm $label (priority $prio) ---"
    if run_arm "$label" "$wl" "$cfg" "$np" "$ctx" "$slot" "$kv" "$reps" "$npred" "$extra"; then
        arm_rc_summary="$arm_rc_summary $label:ok"
    else
        arm_rc_summary="$arm_rc_summary $label:FAIL"
    fi
done <<EOF
$ARM_TABLE
EOF

log "=== campaign done:$arm_rc_summary ==="
echo "0" > "$OUT/e2e.done"
log "e2e.done rc=0 (ran; per-arm classes + honest closes are in arm_index.csv + the verdict parser)"