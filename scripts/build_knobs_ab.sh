#!/usr/bin/env bash
# build_knobs_ab.sh — build/runtime knob A/B (research lever #4, branch build/knobs,
# 2026-12-14). Three knobs on Qwen4-35B-A3B-UD-IQ2_XXS, B50/Xe2:
#   (a) AOT spir64_gen bmg-g21 large-GRF build (build-aot vs the JIT control
#       build-sycl; tree ggml-sycl/CMakeLists AOT path + auto-large-GRF mode;
#       modelled +0-10% decode — 256-reg file feeds f16/bf16 to dpas, fewer
#       ESIMD spills)
#   (b) GGML_SYCL_XMX_MAX_COLS=0 (MoE prefill; B70 measured 1122->1747 @32K,
#       issue #31068 — multi-column XMX MMVQ path off; NOTE source-verified:
#       the multi-column type list is Q2_K..Q8_0, IQ2_XXS NOT covered -> the
#       knob may be a NO-OP on this model; the 32K depth pair is the B70-
#       comparable shape)
#   (c) SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1 (+ UR_L0_ENABLE_RELAXED_
#       ALLOCATION_LIMITS=1 variant) — host-submit overhead on the N100;
#       modelled +0-5%
#
# Vehicle: llama-bench anchor form (-ngl 99 -fa 1 -p 512 -n 128 -r 3 — the
# 45.16/741.44 anchor form) for every knob arm; depth pair -p 32768 -n 128 -r 3.
# Control = build-sycl (JIT, tree 3fa2d131d, lib sha 6cfcaf1b416650a5 — same
# binary the KV-quant lane froze; w0 re-stamps the window on THIS build, the
# 45.16 anchor was 653ee8573 pre-gate-up-merge; ngram lane stamped w0 45.09 here).
#
# Discipline = scripts/int2_e2e_ab.sh + the KV-quant lane's mesh: probe pre/post
# every arm, QUIET<=6.2s classes, sibling mesh + self-exclusion (build-aot /
# build_knobs / arc-infer-build-knobs = this lane), 12-CONSECUTIVE-QUIET
# acquisition + sibling clear at both points, all-arms-QUIET band => verdict-
# grade, ONE pre-registered re-run per violator (max 2, -b2 label), control
# gates (>=15 t/s, drift <=10%, w0 floor 40). Exit: 0 ran; 2 DEFERRED;
# 3 arm-band violation standing; 4 device-suspect.
set -uo pipefail

TREE="${TREE:-$HOME/llama.cpp_mainline}"
BIN_JIT="${BIN_JIT:-$TREE/build-sycl/bin}"
BIN_AOT="${BIN_AOT:-$TREE/build-aot/bin}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
OUT="${OUT:-$HOME/arc-infer-build-knobs/ab}"
QUIET_PROBE="${QUIET_PROBE:-6.2}"
WAIT_MINUTES="${WAIT_MINUTES:-240}"
POLL_S="${POLL_S:-30}"
GATE_TPS="${GATE_TPS:-15}"
W0_FLOOR="${W0_FLOOR:-40}"
SIB_ARM_WAIT="${SIB_ARM_WAIT:-300}"
PREFLIGHT_SIB_WAIT="${PREFLIGHT_SIB_WAIT:-180}"
ARM_TIMEOUT="${ARM_TIMEOUT:-420}"
ARM_TIMEOUT_DEPTH="${ARM_TIMEOUT_DEPTH:-600}"
REPS="${REPS:-3}"
CONSEC_NEEDED=12

mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
PROBE_V=""
probe_mark() { # $1=label -> sets PROBE_V, appends probes.log + progress.log
    PROBE_V="$(probe)"
    local line="[$(date -u +%FT%TZ)] $1: ${PROBE_V}s"
    echo "$line" >> "$OUT/probes.log"
    echo "$line" | tee -a "$OUT/progress.log"
}
classify() { # $1=probe s -> QUIET | MARGINAL | DEGRADED | CONTENDED
    awk -v v="$1" 'BEGIN{
        if (v+0 <= 6.2)       print "QUIET";
        else if (v+0 <= 8.7)  print "MARGINAL";
        else if (v+0 <= 13.0) print "DEGRADED";
        else                  print "CONTENDED";
    }'
}

# sibling mesh: KV-quant lane (llama-bench/server/cli/perplexity from arc-infer-kv),
# the ne00-fix lane (make -j2 + clang -cc1 on build-sycl — its argv carries the
# build-sycl path, NOT self-excluded), any build lane, sha256 probes.
# SELF-EXCLUSION: argv containing build-aot / build_knobs / arc-infer-build-knobs.
sibling_check() {
  local procs ev
  procs="$(ps aux | grep -E "[l]lama-|[n]gram|[s]pec|[w]4|[f]ep2|[k]nob_ab|[s]parse_fa|[i]nt2|[q]uantize|[n]inja|[c]c1plus|[c]make --build|[c]lang -cc1|[i]cpx|[m]ake -j2|[s]ha256" 2>/dev/null | grep -v grep | grep -v "build-aot\|build_knobs\|arc-infer-build-knobs" | head -2)"
  if [ -n "$procs" ]; then
    ev="$(echo "$procs" | head -1 | awk '{print $2, $11, $12, $13}' | tr ' ' '_' | cut -c1-60)"
    echo "yes($ev)"
  else
    echo "no"
  fi
}
archgate_check() {
  local procs fresh ev
  procs="$(ps aux | grep -E "[m]ake .*\.prot|[b]ash .*\.prot|[c]url .*\.prot|archgate" 2>/dev/null | grep -v grep | head -2)"
  fresh="$(find "$HOME/.archgate" -maxdepth 1 -name 'run.*' -type d -mmin -10 2>/dev/null | head -3)"
  if [ -n "$procs" ]; then
    ev="procs:$(echo "$procs" | head -1 | awk '{print $2, $11, $12, $13}' | tr ' ' '_' | cut -c1-60)"
    echo "yes($ev)"
  elif [ -n "$fresh" ]; then
    ev="fresh_run_dirs:$(echo "$fresh" | tr '\n' ';' | cut -c1-60)"
    echo "yes($ev)"
  else
    echo "no"
  fi
}

# oneAPI setvars (nounset guard)
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
ONEAPI_LD="${LD_LIBRARY_PATH:-}"

pin="$(git -C "$TREE" describe --tags 2>/dev/null || echo unknown)"
head="$(git -C "$TREE" rev-parse --short HEAD 2>/dev/null || echo unknown)"
branch="$(git -C "$TREE" branch --show-current 2>/dev/null || echo unknown)"
cr="$(dpkg-query -W -f='${Version}' libze1 2>/dev/null || echo unknown)"
ocloc_v="$(dpkg-query -W -f='${Version}' intel-ocloc 2>/dev/null || echo unknown)"
aot_ev="$(grep -m2 "spir64_gen AOT\|XMX dequant-GEMM sub-group" "$HOME/arc-infer-build-knobs/build-aot.log" 2>/dev/null | tr '\n' ' ' | cut -c1-140)"
{
  echo "host=$(hostname) date_utc=$(date -u +%FT%TZ) tree-pin=$pin tree-head=$head tree-branch=$branch compute-runtime=$cr"
  echo "model=$MODEL"
  echo "bin_jit=$BIN_JIT bench_sha=$(sha256sum "$BIN_JIT/llama-bench" 2>/dev/null | cut -c1-16) lib_sha=$(sha256sum "$BIN_JIT/libggml-sycl.so.1.2.0" 2>/dev/null | cut -c1-16)"
  echo "bin_aot=$BIN_AOT bench_sha=$(sha256sum "$BIN_AOT/llama-bench" 2>/dev/null | cut -c1-16) lib_sha=$(sha256sum "$BIN_AOT/libggml-sycl.so.1.2.0" 2>/dev/null | cut -c1-16)"
  echo "ocloc=$ocloc_v aot_cmake_evidence: $aot_ev"
  echo "arms: w0(-p 512 -n 128 -r $REPS anchor form) | aot/maxcols0/immcmd/immcmdrelax x3 rounds | d32k pair | w0-2 drift"
  echo "knobs: maxcols0=GGML_SYCL_XMX_MAX_COLS=*** | immcmd=SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=*** | immcmdrelax=immcmd+UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=*** | aot=build-aot binary (spir64_gen bmg-g21)"
  echo "gates: controls>=${GATE_TPS} AND drift<=10% AND w0>=${W0_FLOOR}; QUIET<=${QUIET_PROBE}s; acquisition ${CONSEC_NEEDED}-consecutive QUIET + sibling clear; all-arms-QUIET => verdict-grade; one -b2 re-run per violator (max 2)"
} > "$OUT/stack.txt"
log "campaign start: jit=$BIN_JIT aot=$BIN_AOT head=$head branch=$branch (stack.txt stamped)"

# --- wait for the AOT build to land (the aot arm needs it; non-fatal: the
#     campaign preflight smoke decides AOT_OK either way) ---
# cap 180 min: the spir64_gen AOT link (llvm-foreach -> ocloc device-image
# merge, ~4 images/min on this box) ran ~40+ min for ggml-sycl alone — the
# 90-min cap of the first attempts nearly expired mid-link.
BUILD_LOG="$HOME/arc-infer-build-knobs/build_aot_driver.log"
BUILD_WAIT_SECONDS=$(( ${BUILD_WAIT_MINUTES:-180} * 60 ))
bwait=0
while ! grep -q "^DONE" "$BUILD_LOG" 2>/dev/null && [ "$bwait" -lt "$BUILD_WAIT_SECONDS" ]; do
    sleep 60; bwait=$((bwait + 60))
done
grep -E "^(configure rc|build rc|smoke rc|DONE)" "$BUILD_LOG" 2>/dev/null | tail -4 | sed 's/^/  build: /' | tee -a "$OUT/progress.log"

# --- preflight smoke: JIT control must run; AOT image must load (non-fatal) ---
sb="$(sibling_check)"
swait=0
while [ "$sb" != "no" ] && [ "$swait" -lt "$PREFLIGHT_SIB_WAIT" ]; do
    sleep 30; swait=$((swait + 30)); sb="$(sibling_check)"
done
[ "$swait" -gt 0 ] && log "preflight: sibling wait ${swait}s (final $sb)"

smoke() { # <label> <bin> <extra env...>
    local label="$1" bin="$2"; shift 2
    ( export LD_LIBRARY_PATH="$bin:$ONEAPI_LD" "$@"
      timeout 240 "$bin/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 -p 512 -n 8 ) > "$OUT/smoke_$label.log" 2>&1
    echo $?
}
JIT_SMOKE_RC="$(smoke jit "$BIN_JIT")"
if [ "$JIT_SMOKE_RC" != 0 ]; then
  log "PREFLIGHT FAIL (rc=4 DEVICE-SUSPECT): JIT smoke rc=$JIT_SMOKE_RC — tail: $(tail -2 "$OUT/smoke_jit.log" 2>/dev/null | tr '\n' ' ' | cut -c1-160)"
  echo 4 > "$OUT/ab.done"; exit 4
fi
AOT_SMOKE_RC="$(smoke aot "$BIN_AOT")"
AOT_OK=1; [ "$AOT_SMOKE_RC" != 0 ] && AOT_OK=0
log "preflight OK (JIT rc=0; AOT rc=$AOT_SMOKE_RC -> AOT arms $([ "$AOT_OK" = 1 ] && echo ARMED || echo SKIPPED-BUILD-FAIL))"
for f in smoke_jit smoke_aot; do
    grep -E "load time|pp512|tg8" "$OUT/$f.log" 2>/dev/null | head -2 | sed "s/^/  $f: /" | tee -a "$OUT/progress.log"
done

# --- wait phase: 12-consecutive-QUIET acquisition (verdict-grade window) ---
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
            echo "DEFERRED" > "$OUT/deferred.txt"; echo 2 > "$OUT/ab.done"; exit 2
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
        log "CLEAN OPPORTUNITY acquired (${CONSEC_NEEDED}-consecutive <=${QUIET_PROBE}s + sibling clear; dips=$dips/$probes_n sib_waits=$sib_waits) — launching campaign"
        break
    fi
    now=$(date +%s)
    if [ "$now" -ge "$DEADLINE" ]; then
        log "DEFERRED (rc=2): no clean opportunity within ${WAIT_MINUTES}min cap; probes=$probes_n dips=$dips"
        echo "DEFERRED" > "$OUT/deferred.txt"; echo 2 > "$OUT/ab.done"; exit 2
    fi
    sleep "$POLL_S"
done
echo "$WINDOW_CLASS" > "$OUT/window_class.txt"

echo "label,arm_type,bin,env,rc,wall_s,probe_pre,probe_post,pre_class,post_class,sibling,archgate,tg128,pp512" > "$OUT/arm_index.csv"
VIOLATORS=0

run_arm() { # <label> <arm_type> <bin> <env-spec> <p> <n> [b2]
    local label="$1" atype="$2" bin="$3" envspec="$4" p="$5" n="$6" b2="${7:-}"
    local logf="$OUT/$label.log" pre post tg pp rc t0 t1 sb sb2 ag ag2 swait=0 to
    sb="$(sibling_check)"
    while [ "$sb" != "no" ] && [ "$swait" -lt "$SIB_ARM_WAIT" ]; do
        sleep 30; swait=$((swait + 30)); sb="$(sibling_check)"
    done
    [ "$swait" -gt 0 ] && log "ARM $label: pre-arm sibling wait ${swait}s (final $sb)"
    ag="$(archgate_check)"
    to="$ARM_TIMEOUT"; [ "$atype" = depth ] && to="$ARM_TIMEOUT_DEPTH"
    pre="$(probe)"; PROBE_V="$pre"
    echo "[$(date -u +%FT%TZ)] ARM $label ($atype -p $p -n $n -r $REPS bin=$bin env=$envspec) start probe-pre=${pre}s sibling=$sb archgate=$ag" >> "$OUT/probes.log"
    log "ARM $label ($atype -p $p -n $n) start probe-pre=${pre}s class-pre=$(classify "$pre") sibling=$sb archgate=$ag"
    t0=$(date +%s)
    ( export LD_LIBRARY_PATH="$bin:$ONEAPI_LD"
      { echo "== effective env (arm stamp) =="; env $envspec printenv | grep -E "XMX_MAX_COLS|IMMEDIATE_COMMANDLISTS|RELAXED_ALLOCATION" | sort; }
      # shellcheck disable=SC2086
      env $envspec timeout "$to" "$bin/llama-bench" -m "$MODEL" -r "$REPS" -ngl 99 -fa 1 -p "$p" -n "$n" ) > "$logf" 2>&1
    rc=$?
    t1=$(date +%s)
    post="$(probe)"; PROBE_V="$post"
    sb2="$(sibling_check)"; ag2="$(archgate_check)"
    echo "[$(date -u +%FT%TZ)] ARM $label probe-post=${post}s sibling=$sb/$sb2 archgate=$ag/$ag2" >> "$OUT/probes.log"
    tg="$(grep -oE 'tg[0-9]+[ ]*\|[ ]*[0-9]+\.?[0-9]*' "$logf" 2>/dev/null | head -1 | grep -oE '[0-9]+\.?[0-9]*$')"
    pp="$(grep -oE "pp${p}[ ]*\|[ ]*[0-9]+\.?[0-9]*" "$logf" 2>/dev/null | head -1 | grep -oE '[0-9]+\.?[0-9]*$')"
    echo "$label,$atype,$(basename "$bin"),${envspec:-none},$rc,$((t1-t0)),$pre,$post,$(classify "$pre"),$(classify "$post"),$sb/$sb2,$ag/$ag2,${tg:-NONE},${pp:-NONE}" >> "$OUT/arm_index.csv"
    log "ARM $label end rc=$rc tg128=${tg:-NONE} pp${p}=${pp:-NONE} probe-post=${post}s class-post=$(classify "$post") sibling=$sb/$sb2"
    [ "$rc" != 0 ] && log "WARNING: ARM $label rc=$rc (arm log carries the failure text)"
    if [ "$(classify "$post")" != "QUIET" ] && [ -z "$b2" ]; then
        VIOLATORS=$((VIOLATORS + 1))
        log "ARM $label VIOLATOR (post $(classify "$post")) — one pre-registered re-run as $label-b2"
        run_arm "${label}-b2" "$atype" "$bin" "$envspec" "$p" "$n" b2
        return $?
    fi
    [ "$(classify "$post")" != "QUIET" ] && VIOLATORS=$((VIOLATORS + 1))
    return $rc
}

# --- w0 anchor (window stamp on THIS build; floor gate) ---
run_arm w0-ctrl w0 "$BIN_JIT" "" 512 128
W0_TG="$(grep '^w0-ctrl,' "$OUT/arm_index.csv" 2>/dev/null | head -1 | awk -F, '{print $13}')"
log "W0 anchor: ${W0_TG:-NO-LINE} t/s tg128 (healthy quiet class ~45; floor >=${W0_FLOOR}; 45.16 anchor = 653ee8573, ngram w0 45.09 on this build state)"
if [ "$W0_TG" != "NONE" ] && [ -n "$W0_TG" ] && awk "BEGIN{exit !($W0_TG < $W0_FLOOR)}"; then
    log "WARNING: W0 anchor $W0_TG < $W0_FLOOR — window SUSPECT despite the probe class; verdict carries this caveat"
    echo "w0_below_floor($W0_TG)" >> "$OUT/window_class.txt"
fi

# --- knob rounds (rotation cancels drift; aot skipped when the build failed) ---
round() { # $1=round no
    local r="$1"
    if [ "$AOT_OK" = 1 ]; then run_arm "aot-${r}" aot "$BIN_AOT" "" 512 128; fi
    run_arm "maxcols0-${r}" maxcols0 "$BIN_JIT" "GGML_SYCL_XMX_MAX_COLS=0" 512 128
    run_arm "immcmd-${r}" immcmd "$BIN_JIT" "SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1" 512 128
    run_arm "immcmdrelax-${r}" immcmdrelax "$BIN_JIT" "SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1 UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1" 512 128
}
round 1
# reversed pass 2 (drift cancellation)
run_arm "immcmdrelax-2" immcmdrelax "$BIN_JIT" "SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1 UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1" 512 128
run_arm "immcmd-2" immcmd "$BIN_JIT" "SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1" 512 128
run_arm "maxcols0-2" maxcols0 "$BIN_JIT" "GGML_SYCL_XMX_MAX_COLS=0" 512 128
if [ "$AOT_OK" = 1 ]; then run_arm "aot-2" aot "$BIN_AOT" "" 512 128; fi
round 3
# depth pair (B70-comparable 32K shape for the MAX_COLS question)
run_arm d32k-ctrl ctrl "$BIN_JIT" "" 32768 128
run_arm d32k-maxcols0 maxcols0 "$BIN_JIT" "GGML_SYCL_XMX_MAX_COLS=0" 32768 128
# final w0 (drift gate)
run_arm w0-ctrl-2 w0 "$BIN_JIT" "" 512 128

echo "$WINDOW_CLASS" > "$OUT/window_class.txt"
{
  echo "violators=$VIOLATORS"
  echo "aot_armed=$AOT_OK"
} > "$OUT/campaign_flags.txt"
if [ "$VIOLATORS" -gt 0 ]; then
    log "campaign complete rc=3 (band violation standing: $VIOLATORS violator sample(s) — re-runs replace)"
    echo 3 > "$OUT/ab.done"; exit 3
fi
log "campaign complete rc=0 (all final arms QUIET band, violators=0)"
echo 0 > "$OUT/ab.done"
