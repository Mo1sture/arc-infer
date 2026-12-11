#!/usr/bin/env bash
# fep2_e2e_r4.sh — F-EP2 E2E r4: verdict-grade product number under the
# tightened all-arms-QUIET discipline (D15 pre-registration, committed
# BEFORE any data: results/fe-p2-e2e-r4/IMPL-LOG.md D15).
#
# Base = scripts/fep2_e2e_ab.sh (the merged tightened driver — gates, W0
# anchor, per-arm probe pre/post, energy tok/J, re-run loop, rc semantics
# BYTE-IDENTICAL where marked) + D15 deltas:
#   1. sibling-gated QUIET-only acquisition (D14 form): 2 consecutive probes
#      <= QUIET_PROBE AND sibling clear at both points (sibling interruption
#      RESETS the consecutive count) + final sibling re-check gates the
#      launch; bounded hunt cap WAIT_MINUTES (expiry => DEFER rc=2); NO
#      STABLE tier (a STABLE window can never satisfy all-arms-QUIET — r3
#      demonstrated the rc=3 pattern; deadline => honest DEFER).
#   2. sibling mesh stamps: sibling_check = [s]parse_fa_batch|[l]lama-server|
#      [l]lama-bench (W4/W5) + [k]nob_ab|[f]ep2 (F1-retry-r2) with SELF-
#      EXCLUSION (argv e2e_r4/e2e-r4 = this lane); archgate_check = D13 form
#      (gate procs + ~/.archgate/run.* fresh-mtime <= ARCHGATE_FRESH_MIN).
#      EVERY arm stamped sibling_active + archgate_active (pre/post;
#      arm_index.csv cols 8-9 + probes.log; cols 1-7 gate-parsing untouched —
#      dry-run verified). Overlap RECORDED, not auto-voiding.
#   3. pre-arm sibling wait: bounded SIB_ARM_WAIT (poll 30s); expiry => launch
#      anyway + stamp sibling_active=yes (the 6.2 bar decides the class).
#   4. smoke preflight BEFORE the wait phase (newera pattern: trivial REAL
#      kernel, 240s cap, treat config + GGML_SYCL_FEP2=*** sibling-gated
#      bounded PREFLIGHT_SIB_WAIT); fail => rc=4 DEVICE-SUSPECT (a third
#      honest class, pre-registered in D15; distinct from rc=2/rc=3).
#   5. explicit GGML_SYCL_FEP2=*** on treat/w0 arms (env DOMINATES the
#      compiled default per RESULTS.md §7 — built lib is the 5b2666507 form,
#      compiled default 1; explicit = identical behavior + unambiguous
#      product state). ctrl arms: pre-patch lib has no knob reader (verified
#      knob-string count 0) — env inert, left unset (matches r2/r3).
#   6. stack.txt: config block PRESERVED + sha lines APPENDED (fixes the
#      merged driver's truncate-wart) + lib shas + branch stamp (provenance
#      in the evidence tree; gates untouched).
#   7. OUT default ~/arc-infer-fep2/e2e-r4/ (fresh subdir; e2e/e2e-r1-void/
#      e2e-r3/f1-retry* never clobbered).
#
# Gates (pre-registered R5/D12 — UNCHANGED): every control >= GATE_TPS t/s AND
# control-drift <= 10% => VERDICT-GRADE candidate; R3_TIGHT=1 adds the
# all-arms-QUIET band (EVERY arm probe-post <= QUIET_PROBE, zero MARGINAL;
# violator re-run ONCE, label -b2, pre-registered replacement, max 2 re-runs
# total; standing violation => NOT-VERDICT-GRADE-ARM-BAND rc=3).
# Exit: 0 = campaign ran (gate evaluated); 2 = DEFERRED (no clean opportunity
#       — VALID outcome); 3 = NOT-VERDICT-GRADE-ARM-BAND; 4 = DEVICE-SUSPECT.
#
# Env: REPS (3), MIRRORS (2), OUT, CTRL_DIR, TREAT_DIR, MODEL, TREE,
#      QUIET_PROBE (6.2), WAIT_MINUTES (90), POLL_S (60), GATE_TPS (15),
#      ARM_TIMEOUT (300), R3_TIGHT (1), SIB_ARM_WAIT (300),
#      PREFLIGHT_SIB_WAIT (180), ARCHGATE_FRESH_MIN (10), FEP2_TREAT_ENV (1)
set -uo pipefail

TREE="${TREE:-$HOME/llama.cpp_mainline}"
TREAT_DIR="${TREAT_DIR:-$TREE/build-sycl/bin}"
CTRL_DIR="${CTRL_DIR:-$HOME/arc-infer-fep2/control}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
OUT="${OUT:-$HOME/arc-infer-fep2/e2e-r4}"
REPS="${REPS:-3}"
MIRRORS="${MIRRORS:-2}"
ARM_TIMEOUT="${ARM_TIMEOUT:-300}"
QUIET_PROBE="${QUIET_PROBE:-6.2}"
WAIT_MINUTES="${WAIT_MINUTES:-90}"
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

# --- D15 sibling mesh (three-lane co-scheduling; dispatch mandate) ---
# sibling_check: W4/W5 ([s]parse_fa_batch|[l]lama-server|[l]lama-bench) +
# F1-retry-r2 ([k]nob_ab|[f]ep2); SELF-EXCLUSION: argv containing e2e_r4 /
# e2e-r4 = this lane (the [f]ep2 pattern would otherwise self-match this
# lane's launcher). Prints "yes(<evidence>)" or "no" (evidence comma-free).
sibling_check() {
  local procs ev
  procs="$(ps aux | grep -E "[s]parse_fa_batch|[l]lama-server|[l]lama-bench|[k]nob_ab|[f]ep2" 2>/dev/null | grep -v grep | grep -v "e2e_r4\|e2e-r4" | head -2)"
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
  echo "model=$MODEL reps=$REPS mirrors=$MIRRORS ctrl=$CTRL_DIR treat=$TREAT_DIR power=$POWER_OK ($HWMON)"
  echo "gates: controls>=${GATE_TPS} t/s AND drift<=10% => VERDICT-GRADE; QUIET<=${QUIET_PROBE}s x2 (QUIET-ONLY acquisition, no STABLE tier per D15); all-arms-QUIET band R3_TIGHT=$R3_TIGHT"
  echo "r4 params: WAIT_MINUTES=$WAIT_MINUTES POLL_S=$POLL_S ARM_TIMEOUT=$ARM_TIMEOUT SIB_ARM_WAIT=$SIB_ARM_WAIT PREFLIGHT_SIB_WAIT=$PREFLIGHT_SIB_WAIT"
  echo "knob policy: treat/w0 GGML_SYCL_FEP2=${FEP2_TREAT_ENV} (explicit, dominates compiled default per RESULTS.md §7 — built lib = 5b2666507 form, compiled default 1); ctrl = pre-patch lib (no knob reader, env inert)"
  echo "era: NEW ERA (2026-12-11 ~01:25:14Z reboot + affinity restructure); floor amended 05:4xZ (neighbor-VM tax suspended; floor BELOW the 6.2s bar); same-window ratios are the claim"
} > "$OUT/stack.txt"
sha256sum "$TREAT_DIR/llama-bench" "$CTRL_DIR/llama-bench" "$TREAT_DIR/libggml-sycl.so.1" "$CTRL_DIR/libggml-sycl.so.1" 2>/dev/null | tee -a "$OUT/bin_sha256.txt" >> "$OUT/stack.txt"
log "=== fep2_e2e_r4 start (D15; stack: $OUT/stack.txt)"
# arm_index.csv header — 9 cols: the 7 gate-parsed cols are BYTE-COMPATIBLE
# with the merged driver; cols 8-9 carry the D15 sibling/archgate stamps.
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

# --- smoke preflight (D15 #4; newera pattern: trivial REAL kernel, 240s cap;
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
( export LD_LIBRARY_PATH="$ONEAPI_LD" GGML_SYCL_FEP2="${FEP2_TREAT_ENV}"; timeout 240 "$TREAT_DIR/llama-bench" -m "$MODEL" -p 0 -n 8 -r 1 -ngl 99 -fa 1 ) > "$OUT/smoke.log" 2>&1
smoke_rc=$?
if [ "$smoke_rc" != 0 ]; then
  log "PREFLIGHT FAIL (rc=4 DEVICE-SUSPECT): smoke rc=$smoke_rc — device wedged/absent? tail: $(tail -2 "$OUT/smoke.log" 2>/dev/null | tr '\n' ' ' | cut -c1-160)"
  echo 4 > "$OUT/e2e.done"
  exit 4
fi
log "preflight OK (rc=0) — trivial kernel ran on the treat config; device healthy; entering wait phase"

# --- wait phase: D14-form sibling-gated QUIET-ONLY acquisition (D15 #1) ---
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
        log "CLEAN OPPORTUNITY acquired (2-consecutive <=${QUIET_PROBE}s + sibling clear; dips=$dips/$probes_n sib_waits=$sib_waits) — launching r4 campaign (archgate=$ag3)"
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
    # D15 #3: pre-arm sibling wait (bounded; expiry => launch + stamp yes —
    # the overlap is RECORDED, not auto-voiding; the 6.2 bar decides)
    sb="$(sibling_check)"
    while [ "$sb" != "no" ] && [ "$swait" -lt "$SIB_ARM_WAIT" ]; do
        sleep 30; swait=$((swait + 30))
        sb="$(sibling_check)"
    done
    [ "$swait" -gt 0 ] && log "ARM $label: pre-arm sibling wait ${swait}s (final state $sb)"
    ag="$(archgate_check)"
    if [ "$which" = ctrl ]; then bindir="$CTRL_DIR"; ldp="$CTRL_DIR:$ONEAPI_LD"; bench_args="-p 0 -n 128"
    elif [ "$which" = w0 ]; then bindir="$TREAT_DIR"; ldp="$ONEAPI_LD"; bench_args="-p 512 -n 128"
    else bindir="$TREAT_DIR"; ldp="$ONEAPI_LD"; bench_args="-p 0 -n 128"; fi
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
  log "WARNING: W0 anchor $W0_TG < 34.9 healthy floor — window SUSPECT despite the probe class (the sha-probe measures system load, not GPU contention); verdict carries this caveat"
  echo "w0_below_floor($W0_TG)" >> "$OUT/window_class.txt"
fi

run_arm ctrl-1  ctrl
run_arm treat-1 treat
run_arm ctrl-2  ctrl
if [ "$MIRRORS" = 2 ]; then
  run_arm treat-2 treat
  run_arm ctrl-3  ctrl
  run_arm treat-3 treat
fi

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

# --- gate check (merged-driver logic BYTE-IDENTICAL; tolerant parse) ---
echo "=== abort-gate check (controls < ${GATE_TPS} t/s or drift > 10% => not verdict-grade; R3: + every-arm QUIET band)"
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
python3 - "${#ctrls[@]}" "${ctrls[@]}" "${#treats[@]}" "${treats[@]}" "$WINDOW_CLASS" <<'PYEOF'
import sys
a = sys.argv[1:]
nc = int(a[0]); ctrls = [float(x) for x in a[1:1 + nc]]
nt = int(a[1 + nc]); treats = [float(x) for x in a[2 + nc:2 + nc + nt]]
wc = a[2 + nc + nt]
if not ctrls or not treats:
    print("MISSING arm data — gate cannot evaluate"); sys.exit(1)
mc = sum(ctrls) / len(ctrls)
drift = (max(ctrls) - min(ctrls)) / mc * 100 if len(ctrls) > 1 else 0.0
ratio = (sum(treats) / len(treats) / mc - 1) * 100
ok = min(ctrls) >= 15 and drift <= 10
print(f"mean_control={mc:.2f} controls={ctrls} drift={drift:.1f}% "
      f"treat_mean={sum(treats)/len(treats):.2f} ratio={ratio:+.1f}% window_class={wc} => "
      + ("VERDICT-GRADE" if ok else "NOT-VERDICT-GRADE") + " (gates: controls>=15 t/s, drift<=10%)")
if wc != "QUIET":
    print(f"NOTE: window_class={wc} — verdict-grade carries the {wc}-window caveat (W2 amplification precedent; never quote as quiet-class)")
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
