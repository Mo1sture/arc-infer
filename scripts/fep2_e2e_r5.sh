#!/usr/bin/env bash
# fep2_e2e_r5.sh — F-EP2 E2E r5: verdict-grade re-run with 5 CONTROL
# replicates (resolves the r4 ctrl-1 sensitivity) + the pre-registered flip
# gate (D17, results/fe-p2-e2e-r5/IMPL-LOG.md — committed BEFORE any data).
#
# Base = scripts/fep2_e2e_r4.sh (merged tightened driver — gates, W0 anchor,
# per-arm probe pre/post, energy tok/J, re-run loop, rc semantics
# BYTE-IDENTICAL where marked) + D17 deltas:
#   1. ARM SET 5+5 (11 arms): w0-ctrl anchor FIRST, then strict A-B
#      alternation ctrl-1..treat-5 (ctrl leads each pair; 5 control
#      replicates = 1/5 leverage each vs r4's 1/3 — the ctrl-1 fix).
#   2. FLIP GATE + SENSITIVITY (report-only): RECOMMEND-FLIP-ON iff
#      VERDICT-GRADE AND ratio >= +3.0% AND min one-at-a-time ctrl-exclusion
#      ratio >= +3.0% (robust — not single-arm-carried by construction).
#      Else STAYS-OFF (~neutral/negative — a VALID outcome, §7 confirmed).
#      w0 < 34.9 => window-SUSPECT caveat + flip rec capped REPORT-ONLY.
#   3. sibling mesh extended: +[i]matrix|[c]onvert|[q]uantize|[w]4|[r]un_t2r
#      (imatrix lane = the current window blocker); SELF-EXCLUSION argv
#      e2e_r5/e2e-r5/r5_launch/r5_when = this lane. Per-arm stamps unchanged
#      (arm_index.csv cols 8-9; cols 1-7 gate-parsing byte-compatible).
#   4. treat lib = CLEAN REBUILD from b2f3b8b0d (isolated worktree r5-src +
#      r5-build; r4's 78dd0353 superseded by the 09:04Z dirty-tree W4-era
#      rebuild). TREAT_DIR default = ~/arc-infer-fep2/r5-build/bin.
#      Compiled default 0 (b2f3b8b0d form) — treat/w0 export
#      GGML_SYCL_FEP2=1 explicitly (env DOMINATES; identical behavior to r4).
#   5. OUT default ~/arc-infer-fep2/e2e-r5/ (fresh; nothing clobbered).
#      D17 addendum 3 (pre-data): treat/w0/preflight arms PREPEND TREAT_DIR
#      to LD_LIBRARY_PATH — TREAT_DIR/llama-bench is the harness-identical
#      52d955d2 copy (gate-(b) revision: new-build bench 331c38ca differs
#      357 metadata bytes; the copy restores r4's identical-harness A/B
#      property) and its baked RUNPATH points at the dirty tree — the env
#      prepend routes ALL libs to the clean r5-build/bin set (ggml-sycl
#      6122ad92 @ b2f3b8b0d; ldd-verified). ctrl arm unchanged (proven).
#   6. WAIT_MINUTES default 180 (generous hunt cap; the window is the
#      bottleneck; QUIET-only, NO STABLE tier — r4 D15 #2 carried).
#
# Gates (r4-IDENTICAL, pre-registered): every control >= GATE_TPS t/s AND
# control-drift <= 10% => VERDICT-GRADE candidate; R3_TIGHT=1 adds the
# all-arms-QUIET band (EVERY arm probe-post <= QUIET_PROBE, zero MARGINAL;
# violator re-run ONCE, label -b2, pre-registered replacement, max 2 re-runs
# total; standing violation => NOT-VERDICT-GRADE-ARM-BAND rc=3).
# Exit: 0 = campaign ran (gate evaluated); 2 = DEFERRED (no clean opportunity
#       — VALID outcome); 3 = NOT-VERDICT-GRADE-ARM-BAND; 4 = DEVICE-SUSPECT.
#
# Env: REPS (3), N_CTRL (5), N_TREAT (5), OUT, CTRL_DIR, TREAT_DIR, MODEL,
#      TREE, QUIET_PROBE (6.2), WAIT_MINUTES (180), POLL_S (60), GATE_TPS
#      (15), ARM_TIMEOUT (300), R3_TIGHT (1), SIB_ARM_WAIT (300),
#      PREFLIGHT_SIB_WAIT (180), ARCHGATE_FRESH_MIN (10), FEP2_TREAT_ENV (1)
set -uo pipefail

TREE="${TREE:-$HOME/llama.cpp_mainline}"
TREAT_DIR="${TREAT_DIR:-$HOME/arc-infer-fep2/r5-build/bin}"
CTRL_DIR="${CTRL_DIR:-$HOME/arc-infer-fep2/control}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
OUT="${OUT:-$HOME/arc-infer-fep2/e2e-r5}"
REPS="${REPS:-3}"
N_CTRL="${N_CTRL:-5}"
N_TREAT="${N_TREAT:-5}"
ARM_TIMEOUT="${ARM_TIMEOUT:-300}"
QUIET_PROBE="${QUIET_PROBE:-6.2}"
WAIT_MINUTES="${WAIT_MINUTES:-180}"
POLL_S="${POLL_S:-60}"
GATE_TPS="${GATE_TPS:-15}"
R3_TIGHT="${R3_TIGHT:-1}"
SIB_ARM_WAIT="${SIB_ARM_WAIT:-300}"
PREFLIGHT_SIB_WAIT="${PREFLIGHT_SIB_WAIT:-180}"
ARCHGATE_FRESH_MIN="${ARCHGATE_FRESH_MIN:-10}"
FEP2_TREAT_ENV="${FEP2_TREAT_ENV:-1}"

HWMON="$(dirname "$(ls /sys/class/drm/card*/device/hwmon/*/energy2_input 2>/dev/null | head -1)")"
POWER_OK=1
{ [ -n "${HWMON:-}" ] && [ -r "$HWMON/energy2_input" ]; } || POWER_OK=0
E1_OK=0
[ "$POWER_OK" = 1 ] && [ -r "$HWMON/energy1_input" ] && E1_OK=1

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
classify() { # $1=probe s -> QUIET | MARGINAL | DEGRADED | CONTENDED (sparse_fa bands)
    awk -v v="$1" 'BEGIN{
        if (v+0 <= 6.2)       print "QUIET";
        else if (v+0 <= 8.7)  print "MARGINAL";
        else if (v+0 <= 13.0) print "DEGRADED";
        else                  print "CONTENDED";
    }'
}

# --- D17 sibling mesh (imatrix lane included; dispatch mandate) ---
# sibling_check: W4/W5 + F1 lanes + imatrix/quality-axis CPU lane;
# SELF-EXCLUSION: argv containing e2e_r5 / e2e-r5 / r5_launch / r5_when /
# r5-build / r5_build = this lane (the [f]ep2 pattern would otherwise
# self-match this lane's own launcher AND its r5-build paths).
# D17 addendum (pre-launch refinement): bare [c]onvert REPLACED by
# [r]un_convert + [l]lama-perplexity ADDED — the literal [c]onvert
# FALSE-POSITIVES on the imatrix lane's stuck launcher shells (pids
# 117932/123205, argv carrying the converter/t2r DIRECTORY path, children
# setsid-detached — demonstrated alive 18:40Z; the skill's mesh-deadlock
# class: "refine or the mesh-wait deadlocks => guaranteed DEFER"). The
# refinement preserves intent (run_convert workers still match; llama-imatrix
# matches [i]matrix; the orchestrator matches [r]un_t2r; quantize matches
# [q]uantize) and drops only the inert launcher shells. Prints "yes(<evidence>)"
# or "no" (evidence comma-free).
sibling_check() {
  local procs ev
  procs="$(ps aux | grep -E "[s]parse_fa_batch|[l]lama-server|[l]lama-bench|[l]lama-perplexity|[k]nob_ab|[f]ep2|[i]matrix|[r]un_convert|[q]uantize|[w]4|[r]un_t2r" 2>/dev/null | grep -v grep | grep -v "e2e_r5\|e2e-r5\|r5_launch\|r5_when\|r5-build\|r5_build\|r5-src" | head -2)"
  if [ -n "$procs" ]; then
    ev="$(echo "$procs" | head -1 | awk '{print $2, $11, $12, $13}' | tr ' ' '_' | cut -c1-60)"
    echo "yes($ev)"
  else
    echo "no"
  fi
}
# archgate_check (D13 form verbatim): gate procs + fresh ~/.archgate/run.* dirs
archgate_check() {
  local procs fresh ev
  procs="$(ps aux | grep -E "[m]ake .*\.prot|[b]ash .*\.prot|[c]url .*\.prot|archgate" 2>/dev/null | grep -v grep | head -2)"
  fresh="$(find "$HOME"/.archgate -maxdepth 1 -name 'run.*' -type d -mmin "-${ARCHGATE_FRESH_MIN}" 2>/dev/null | head -3)"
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
{
  echo "host=$(hostname) date_utc=$(date -u +%FT%TZ) tree-pin=$pin tree-head=$head tree-branch=$branch compute-runtime=$cr"
  echo "model=$MODEL reps=$REPS n_ctrl=$N_CTRL n_treat=$N_TREAT ctrl=$CTRL_DIR treat=$TREAT_DIR power=$POWER_OK ($HWMON)"
  echo "gates: controls>=${GATE_TPS} t/s AND drift<=10% => VERDICT-GRADE; QUIET<=${QUIET_PROBE}s x2 (QUIET-ONLY acquisition, no STABLE tier per D15/D17); all-arms-QUIET band R3_TIGHT=$R3_TIGHT"
  echo "flip gate (D17, report-only): RECOMMEND-FLIP-ON iff VERDICT-GRADE AND ratio>=+3.0% AND min one-at-a-time ctrl-exclusion >=+3.0%; w0<34.9 => REPORT-ONLY cap"
  echo "r5 params: WAIT_MINUTES=$WAIT_MINUTES POLL_S=$POLL_S ARM_TIMEOUT=$ARM_TIMEOUT SIB_ARM_WAIT=$SIB_ARM_WAIT PREFLIGHT_SIB_WAIT=$PREFLIGHT_SIB_WAIT"
  echo "knob policy: treat/w0 GGML_SYCL_FEP2=${FEP2_TREAT_ENV} (explicit, dominates compiled default — built lib = b2f3b8b0d clean rebuild, compiled default 0); ctrl = pre-patch lib (no knob reader, env inert)"
  echo "provenance: treat lib = CLEAN REBUILD from b2f3b8b0d (isolated r5-src worktree; r4's 78dd0353 superseded by the 09:04Z dirty-tree W4-era rebuild — D17 delta #4); ctrl lib 3d22ddd2 + bench 52d955d2 verified live pre-launch"
  echo "era: NEW ERA (2026-12-11 ~01:25:14Z reboot + affinity restructure); floor amended 05:4xZ (neighbor-VM tax suspended; floor BELOW the 6.2s bar); same-window ratios are the claim"
} > "$OUT/stack.txt"
sha256sum "$TREAT_DIR/llama-bench" "$CTRL_DIR/llama-bench" "$TREAT_DIR/libggml-sycl.so.1" "$CTRL_DIR/libggml-sycl.so.1" 2>/dev/null | tee -a "$OUT/bin_sha256.txt" >> "$OUT/stack.txt"
log "=== fep2_e2e_r5 start (D17; stack: $OUT/stack.txt)"
# arm_index.csv header — 9 cols: the 7 gate-parsed cols are BYTE-COMPATIBLE
# with the merged driver; cols 8-9 carry the sibling/archgate stamps.
echo "label,which,rc,ts,probe_pre,probe_post,wall_s,sibling,archgate" > "$OUT/arm_index.csv"

SAMPLER_PID=""
sampler_start() { # <label>
  [ "$POWER_OK" = 1 ] || return 0
  ( while :; do
      e2="$(cat "$HWMON/energy2_input" 2>/dev/null || echo 0)"
      e1="0"
      [ "$E1_OK" = 1 ] && e1="$(cat "$HWMON/energy1_input" 2>/dev/null || echo 0)"
      printf '%s %s %s\n' "$(date +%s.%N)" "$e1" "$e2"
      sleep 1
    done > "$OUT/$1.energy.csv" ) &
  SAMPLER_PID=$!
}
sampler_stop() {
  [ -n "$SAMPLER_PID" ] || return 0
  kill "$SAMPLER_PID" 2>/dev/null || true
  wait "$SAMPLER_PID" 2>/dev/null || true
  SAMPLER_PID=""
}

# --- smoke preflight (D15 #4 carried; trivial REAL kernel, 240s cap;
#     enumeration alone is NOT sufficient — wedged-device history) ---
log "preflight: sibling-gated (bounded ${PREFLIGHT_SIB_WAIT}s), then trivial kernel (llama-bench -p 0 -n 8 -r 1, treat config + GGML_SYCL_FEP2=*** 240s cap; fail => rc=4 DEVICE-SUSPECT)"
pf_swait=0
sb="$(sibling_check)"
ag="$(archgate_check)"
while [ "$sb" != "no" ] && [ "$pf_swait" -lt "$PREFLIGHT_SIB_WAIT" ]; do
  sleep 30; pf_swait=$((pf_swait + 30)); sb="$(sibling_check)"
done
echo "[$(date -u +%FT%TZ)] preflight: sibling=$sb archgate=$ag wait=${pf_swait}s" >> "$OUT/probes.log"
if [ "$sb" != "no" ]; then
  log "PREFLIGHT DEFERRED (rc=2): sibling active ($sb) beyond the ${PREFLIGHT_SIB_WAIT}s bound — no clean opportunity to preflight; relaunch when clear"
  echo "DEFERRED" > "$OUT/deferred.txt"
  echo 2 > "$OUT/e2e.done"
  exit 2
fi
( export LD_LIBRARY_PATH="$TREAT_DIR:$ONEAPI_LD" GGML_SYCL_FEP2="${FEP2_TREAT_ENV}"; timeout 240 "$TREAT_DIR/llama-bench" -m "$MODEL" -p 0 -n 8 -r 1 -ngl 99 -fa 1 ) > "$OUT/smoke.log" 2>&1
smoke_rc=$?
if [ "$smoke_rc" != 0 ]; then
  log "PREFLIGHT FAIL (rc=4 DEVICE-SUSPECT): smoke rc=$smoke_rc — device wedged/absent? tail: $(tail -2 "$OUT/smoke.log" 2>/dev/null | tr '\n' ' ' | cut -c1-160)"
  echo 4 > "$OUT/e2e.done"
  exit 4
fi
log "preflight OK (rc=0) — trivial kernel ran on the treat config; device healthy; entering wait phase"

# --- wait phase: D14-form sibling-gated QUIET-ONLY acquisition (D15 #1 carried;
#     D17 #3 extends the sibling patterns; D17 #7 raises the cap to 180) ---
log "wait-phase: QUIET-only — 2 consecutive <= ${QUIET_PROBE}s + sibling clear at both points (poll ${POLL_S}s), hunt cap ${WAIT_MINUTES} min => deadline $(date -u -d "+${WAIT_MINUTES} minutes" +%FT%TZ), else DEFER rc=2 (no STABLE tier per D15)"
DEADLINE=$(( $(date +%s) + WAIT_MINUTES * 60 ))
consec=0
probes_n=0
dips=0
sib_waits=0
WINDOW_CLASS=""
while :; do
    sb="$(sibling_check)"
    if [ "$sb" != "no" ]; then
        # sibling active: wait and retry (the probe does NOT count; the
        # consecutive count resets — a clean opportunity requires a clean pair)
        sib_waits=$((sib_waits + 1))
        if [ "$consec" -gt 0 ]; then log "sibling interruption ($sb) — consecutive count reset ($consec->0)"; fi
        consec=0
        echo "[$(date -u +%FT%TZ)] wait-sibling active ($sb) — waiting (sib_waits=$sib_waits)" >> "$OUT/probes.log"
        now=$(date +%s)
        if [ "$now" -ge "$DEADLINE" ]; then
            log "DEFERRED (rc=2): no clean opportunity within the ${WAIT_MINUTES}min cap; probes=$probes_n dips=$dips sib_waits=$sib_waits; last sibling state $sb"
            echo "DEFERRED" > "$OUT/deferred.txt"
            echo 2 > "$OUT/e2e.done"
            exit 2
        fi
        sleep "$POLL_S"
        continue
    fi
    p="$(probe)"
    probes_n=$((probes_n + 1))
    awk "BEGIN{exit !($p <= $QUIET_PROBE)}" && dips=$((dips + 1))
    ag2="$(archgate_check)"
    cls="$(classify "$p")"
    echo "[$(date -u +%FT%TZ)] wait-probe ${p}s class=$cls (consec=$consec dips=$dips/$probes_n) sibling=no archgate=$ag2" >> "$OUT/probes.log"
    log "wait-probe ${p}s class=$cls (consec=$consec dips=$dips/$probes_n) sibling=no archgate=$ag2"
    if awk "BEGIN{exit !($p <= $QUIET_PROBE)}"; then consec=$((consec + 1)); else consec=0; fi
    if [ "$consec" -ge 2 ]; then
        # final sibling re-check gates the launch itself (the window may have moved)
        sb2="$(sibling_check)"
        if [ "$sb2" != "no" ]; then
            log "acquisition blocked at the final sibling re-check ($sb2) — resetting, hunting again"
            consec=0
            sleep "$POLL_S"
            continue
        fi
        ag3="$(archgate_check)"
        WINDOW_CLASS="QUIET"
        log "CLEAN OPPORTUNITY acquired (2-consecutive <=${QUIET_PROBE}s + sibling clear; dips=$dips/$probes_n sib_waits=$sib_waits) — launching r5 campaign (archgate=$ag3)"
        break
    fi
    now=$(date +%s)
    if [ "$now" -ge "$DEADLINE" ]; then
        log "DEFERRED (rc=2): no clean opportunity within the ${WAIT_MINUTES}min cap; probes=$probes_n dips=$dips sib_waits=$sib_waits; last probe ${p}s class=$cls sibling=no archgate=$ag2"
        echo "DEFERRED" > "$OUT/deferred.txt"
        echo 2 > "$OUT/e2e.done"
        exit 2
    fi
    sleep "$POLL_S"
done
echo "$WINDOW_CLASS" > "$OUT/window_class.txt"
log "dip-hunt: probes=$probes_n dips=$dips sib_waits=$sib_waits acquired $(date -u +%FT%TZ)"

run_arm() { # <label> <ctrl|treat|w0>
    local label="$1" which="$2"
    local logf="$OUT/$label.log"
    local pre post tg rc t0 t1 bindir ldp bench_args sb sb2 ag ag2 swait=0
    # D15 #3 carried: pre-arm sibling wait (bounded; expiry => launch + stamp
    # yes — the overlap is RECORDED, not auto-voiding; the 6.2 bar decides)
    sb="$(sibling_check)"
    while [ "$sb" != "no" ] && [ "$swait" -lt "$SIB_ARM_WAIT" ]; do
        sleep 30; swait=$((swait + 30))
        sb="$(sibling_check)"
    done
    [ "$swait" -gt 0 ] && log "ARM $label: pre-arm sibling wait ${swait}s (final state $sb)"
    ag="$(archgate_check)"
    if [ "$which" = ctrl ]; then bindir="$CTRL_DIR"; ldp="$CTRL_DIR:$ONEAPI_LD"; bench_args="-p 0 -n 128"
    elif [ "$which" = w0 ]; then bindir="$TREAT_DIR"; ldp="$TREAT_DIR:$ONEAPI_LD"; bench_args="-p 512 -n 128"
    else bindir="$TREAT_DIR"; ldp="$TREAT_DIR:$ONEAPI_LD"; bench_args="-p 0 -n 128"; fi
    pre="$(PROBE_V="$(probe)"; echo "$PROBE_V")"
    echo "[$(date -u +%FT%TZ)] ARM $label ($which) start probe-pre=${pre}s bin=$bindir sibling=$sb archgate=$ag" >> "$OUT/probes.log"
    log "ARM $label ($which) start probe-pre=${pre}s sibling=$sb archgate=$ag"
    sampler_start "$label"
    t0=$(date +%s)
    if [ "$which" = ctrl ]; then
        ( export LD_LIBRARY_PATH="$ldp"; timeout "$ARM_TIMEOUT" "$bindir/llama-bench" -m "$MODEL" -r "$REPS" -ngl 99 -fa 1 $bench_args ) > "$logf" 2>&1
    else
        ( export LD_LIBRARY_PATH="$ldp" GGML_SYCL_FEP2="${FEP2_TREAT_ENV}"; timeout "$ARM_TIMEOUT" "$bindir/llama-bench" -m "$MODEL" -r "$REPS" -ngl 99 -fa 1 $bench_args ) > "$logf" 2>&1
    fi
    rc=$?
    t1=$(date +%s)
    sampler_stop
    post="$(PROBE_V="$(probe)"; echo "$PROBE_V")"
    sb2="$(sibling_check)"; ag2="$(archgate_check)"
    echo "[$(date -u +%FT%TZ)] ARM $label probe-post=${post}s sibling=$sb2 archgate=$ag2" >> "$OUT/probes.log"
    # the verdict/anchor metric is the tg128 line for EVERY arm (w0 included)
    tg="$(grep -oE 'tg128[ ]*\|[ ]*[0-9]+\.?[0-9]*' "$logf" | head -1)"
    echo "    rc=$rc wall_s=$((t1-t0)) end=$(date -u +%FT%TZ) probe-post=${post}s class-post=$(classify "$post") sibling=$sb/$sb2 archgate=$ag/$ag2 ${tg:-NO-LINE}"
    log "ARM $label end rc=$rc probe-post=${post}s class-post=$(classify "$post") sibling=$sb/$sb2 archgate=$ag/$ag2 ${tg:-NO-LINE}"
    [ "$rc" != 0 ] && log "WARNING: ARM $label rc=$rc (nonzero — arm log carries the failure text; gate set may go MISSING)"
    echo "$label,$which,$rc,$(date -u +%FT%TZ),$pre,$post,$((t1-t0)),sibling=$sb/$sb2,archgate=$ag/$ag2" >> "$OUT/arm_index.csv"
    return $rc
}

# W0-class window anchor FIRST (its tg128 rate stamps the window; healthy
# quiet class 42-44 t/s, floor >=34.9 — the window-quality companion)
run_arm w0-ctrl w0
W0_TG="$(grep -oE 'tg128[ ]*\|[ ]*[0-9]+\.?[0-9]*' "$OUT/w0-ctrl.log" 2>/dev/null | head -1 | grep -oE '[0-9]+\.?[0-9]*$' || true)"
log "W0 anchor: ${W0_TG:-NO-LINE} t/s tg128 (healthy quiet class 42-44, floor >=34.9)"
echo "$WINDOW_CLASS" > "$OUT/window_class.txt"
if [ -n "$W0_TG" ] && awk "BEGIN{exit !($W0_TG < 34.9)}"; then
  log "WARNING: W0 anchor $W0_TG < 34.9 healthy floor — window SUSPECT despite the probe class (the sha-probe measures system load, not GPU contention); verdict carries this caveat + flip rec capped REPORT-ONLY (D17 #2)"
  echo "w0_below_floor($W0_TG)" >> "$OUT/window_class.txt"
fi

# D17 delta #1: 5+5 strict A-B alternation (ctrl leads each pair)
i=1
while [ "$i" -le "$N_CTRL" ]; do
  run_arm "ctrl-$i" ctrl
  if [ "$i" -le "$N_TREAT" ]; then
    run_arm "treat-$i" treat
  fi
  i=$((i + 1))
done

# --- R3 tightened per-arm QUIET discipline (merged-driver logic BYTE-IDENTICAL;
# pre-registered IMPL-LOG D12; re-run budget max-2 total, -b2 replacement) ---
RERUNS=0
if [ "${R3_TIGHT:-1}" = 1 ]; then
  viol_list=$(awk -F, 'NR>1 && ($6+0) > '"$QUIET_PROBE"' {print $1}' "$OUT/arm_index.csv" 2>/dev/null | tr '\n' ' ')
  for v in $viol_list; do
    if [ "$RERUNS" -ge 2 ]; then log "ARM-BAND: re-run budget exhausted — violation stands: $v"; continue; fi
    RERUNS=$((RERUNS+1))
    which_v=$(awk -F, -v L="$v" '$1==L {print $2}' "$OUT/arm_index.csv" | head -1)
    post_v=$(awk -F, -v L="$v" '$1==L {print $6}' "$OUT/arm_index.csv" | head -1)
    log "ARM-BAND violation: $v probe-post=${post_v}s > ${QUIET_PROBE}s — re-running ONCE ($which_v, label ${v}-b2; pre-registered replacement)"
    run_arm "${v}-b2" "$which_v"
  done
fi

# --- gate check + D17 flip-gate/sensitivity (merged-driver logic; tolerant
# parse; the sensitivity/flip block is NEW per D17 #2 — report-only) ---
echo "=== abort-gate check (controls < ${GATE_TPS} t/s or drift > 10% => not verdict-grade; R3: + every-arm QUIET band; D17: + flip-gate sensitivity)"
band_viol=$(awk -F, -v B="$QUIET_PROBE" 'NR>1 { lab=$1; if (lab ~ /-b2$/) { base=lab; sub(/-b2$/,"",base); final[base]=$6+0 } else if (!(lab in final)) final[lab]=$6+0 } END { for (l in final) if (final[l]+0 > B+0) printf "%s(%s) ", l, final[l] }' "$OUT/arm_index.csv" 2>/dev/null)
echo "arm_band_check: ${band_viol:-OK (every final arm QUIET)}" | tee -a "$OUT/progress.log"
tg_of() { grep -oE 'tg128[ ]*\|[ ]*[0-9]+\.?[0-9]*' "$1" 2>/dev/null | head -1 | grep -oE '[0-9]+\.?[0-9]*$'; }
replaced=$(awk -F, 'NR>1 && $1 ~ /-b2$/ { sub(/-b2$/,"",$1); print $1 }' "$OUT/arm_index.csv" 2>/dev/null)
ctrls=(); treats=()
for f in "$OUT"/ctrl-*.log; do
  b=$(basename "$f" .log)
  echo "$replaced" | grep -qx "$b" && continue
  v="$(tg_of "$f")"; [ -n "$v" ] && ctrls+=("$v")
done
for f in "$OUT"/treat-*.log; do
  b=$(basename "$f" .log)
  echo "$replaced" | grep -qx "$b" && continue
  v="$(tg_of "$f")"; [ -n "$v" ] && treats+=("$v")
done
echo "controls: ${ctrls[*]:-MISSING}  treat: ${treats[*]:-MISSING}  window_class=$WINDOW_CLASS  w0=${W0_TG:-NA}"
if [ "${#ctrls[@]}" -eq 0 ] || [ "${#treats[@]}" -eq 0 ]; then
  echo "MISSING arm data — gate cannot evaluate"
else
python3 - "${#ctrls[@]}" "${ctrls[@]}" "${#treats[@]}" "${treats[@]}" "$WINDOW_CLASS" "${W0_TG:-NA}" <<'PYEOF'
import sys
a = sys.argv[1:]
nc = int(a[0]); ctrls = [float(x) for x in a[1:1 + nc]]
nt = int(a[1 + nc]); treats = [float(x) for x in a[2 + nc:2 + nc + nt]]
wc = a[2 + nc + nt]
w0 = a[3 + nc + nt] if len(a) > 3 + nc + nt else "NA"
if not ctrls or not treats:
    print("MISSING arm data — gate cannot evaluate"); sys.exit(1)
tm = sum(treats) / len(treats)
mc = sum(ctrls) / len(ctrls)
drift = (max(ctrls) - min(ctrls)) / mc * 100 if len(ctrls) > 1 else 0.0
ratio = (tm / mc - 1) * 100
ok = min(ctrls) >= 15 and drift <= 10
print(f"mean_control={mc:.2f} controls={ctrls} drift={drift:.1f}% "
      f"treat_mean={tm:.2f} ratio={ratio:+.1f}% window_class={wc} => "
      + ("VERDICT-GRADE" if ok else "NOT-VERDICT-GRADE") + " (gates: controls>=15 t/s, drift<=10%)")
if wc != "QUIET":
    print(f"NOTE: window_class={wc} — verdict-grade carries the {wc}-window caveat (W2 amplification precedent; never quote as quiet-class)")
# --- D17 #2: sensitivity + flip gate (report-only) ---
excl = []
for i in range(len(ctrls)):
    sub = ctrls[:i] + ctrls[i + 1:]
    m = sum(sub) / len(sub)
    excl.append(((tm / m - 1) * 100, i + 1))
excl.sort()
texcl = []
for i in range(len(treats)):
    sub = treats[:i] + treats[i + 1:]
    m = sum(sub) / len(sub)
    texcl.append(((m / mc - 1) * 100, i + 1))
texcl.sort()
min_excl = excl[0][0]
print("sensitivity ctrl-exclusion: " + " ".join(f"drop-ctrl{k}:{v:+.2f}%" for v, k in excl))
print("sensitivity treat-exclusion (diagnostic): " + " ".join(f"drop-treat{k}:{v:+.2f}%" for v, k in texcl))
w0_ok = w0 == "NA" or float(w0) >= 34.9
thr = ratio >= 3.0 and min_excl >= 3.0
rec = ok and thr and w0_ok
print(f"FLIP-GATE: ratio {ratio:+.2f}% >= +3.0% {'PASS' if ratio >= 3.0 else 'FAIL'}; "
      f"robust min-ctrl-exclusion {min_excl:+.2f}% >= +3.0% {'PASS' if min_excl >= 3.0 else 'FAIL'}; "
      f"verdict-grade {'PASS' if ok else 'FAIL'}; w0-anchor {'PASS' if w0_ok else 'FAIL(suspect => REPORT-ONLY cap)'} "
      f"=> {'RECOMMEND FLIP-ON' if rec else 'STAYS-OFF (~neutral/negative)'} (report-only; parent/user decides)")
PYEOF
fi

# --- tok/J per arm (merged-driver logic BYTE-IDENTICAL; energy2 pkg rail) ---
if [ "$POWER_OK" = 1 ]; then
  python3 - "$OUT" <<'PYEOF'
import sys, os, glob, re
out = sys.argv[1]
def tg(f, pat):
    try:
        m = re.search(pat + r"[^0-9]*([0-9]+\.?[0-9]*)", open(f).read())
        return float(m.group(1)) if m else None
    except Exception:
        return None
for csv in sorted(glob.glob(os.path.join(out, "*.energy.csv"))):
    label = os.path.basename(csv)[:-len(".energy.csv")]
    rows = []
    for line in open(csv):
        p = line.split()
        if len(p) == 3:
            rows.append((float(p[0]), int(p[1]), int(p[2])))
    log = os.path.join(out, label + ".log")
    tps = tg(log, r"tg128") or tg(log, r"pp512")
    if len(rows) >= 2:
        dt = rows[-1][0] - rows[0][0]
        w_pkg  = (rows[-1][2] - rows[0][2]) / 1e6 / dt if dt > 0 else 0   # µJ -> J
        w_card = (rows[-1][1] - rows[0][1]) / 1e6 / dt if dt > 0 else 0
        tokj = f"{tps / w_pkg:.3f}" if (tps and w_pkg > 0) else ""
        print(f"{label}: samples={len(rows)} wall_s={dt:.1f} W_pkg={w_pkg:.2f} W_card={w_card:.2f} tps={tps} tok/J(pkg)={tokj}")
    else:
        print(f"{label}: insufficient energy samples ({len(rows)})")
PYEOF
fi

echo "=== window-class-final: $WINDOW_CLASS (stamped at acquisition; per-arm class-post in probes.log)"
echo "=== arm_band_check (R3 D12): ${band_viol:-OK — every final arm QUIET}"
echo "=== raw logs + energy CSVs: $OUT  (arm_index.csv carries rc/probes/wall/sibling/archgate per arm)"
if [ -n "$band_viol" ]; then
  echo "NOT-VERDICT-GRADE-ARM-BAND (rc=3 DEFER semantics — D12: an arm exceeded the QUIET band and the pre-registered re-run did not clear it)"
  echo 3 > "$OUT/e2e.done"
  exit 3
fi
echo 0 > "$OUT/e2e.done"
echo "DONE"
