#!/usr/bin/env bash
# fp16m_e2e_ab.sh — fp16-packed 2-bit expert E2E tg128 A-B-A (2026-12-14, branch
# kernel/fp16-packed-2bit): fp16-mingled DPAS expert (GGML_SYCL_FP16M=1 — 8 2-bit
# codes per fp16 word, scale mingled into the fp16 weight operand, fp16xfp16->fp32,
# no dequant/no per-group rescale) vs the current production expert (GGML_SYCL_FP16M=***
# the standard IQ2_XXS/IQ2_XS MMVQ path). SAME BINARY both arms (knob pattern — the
# GGML_SYCL_FEP2 dispatch-level precedent): no cross-binary confound. The int2ref
# arm (GGML_SYCL_INT2=*** the PR #101 s2 int2-DPAS engine path) is report-only.
#
# Base = scripts/fep2_e2e_r5.sh discipline (probe pre/post every arm, QUIET<=6.2s
# classes, sibling mesh + self-exclusion, archgate stamps, all-arms-QUIET band
# with ONE pre-registered re-run per violator (max 2 total, -b2 label), control
# gates, flip gate). Deltas for this lane:
#   1. Acquisition: 12 CONSECUTIVE QUIET probes (<=6.2s) + sibling clear at both
#      points (the task's verdict-grade window definition; r5 used 2).
#   2. Arm set: smoke0/smoke1 (repack-cost probe, -n 8), w0 anchor (-p 512 -n 128),
#      verdict set ctrl-1..5 / treat-1..5 strict A-B alternation (-p 0 -n 128 —
#      the r5/baseline tg128 form), steady set sc-1..3 / st-1..3 (-p 128 -n 128 —
#      repack lands in pp; tg128 = steady-state decode, the "real decode" number),
#      int2ref-1..2 reference (INT2=*** the PR #101 int2-DPAS engine path, report-only).
#   3. Single binary: CTRL=TREAT=build-sycl/bin (knob-only A/B); LD_LIBRARY_PATH
#      = build-sycl/bin + oneAPI.
#   4. Flip gate (pre-registered, report-only): RECOMMEND-ON iff VERDICT-GRADE
#      AND ratio >= +3.0% AND min one-at-a-time ctrl-exclusion >= +3.0%, on the
#      STEADY set (real decode); the -p 0 set carries the first-token lazy-repack
#      cost (one-time per process) and is reported as the baseline-match number.
#      w0 < W0_FLOOR => window-SUSPECT caveat + REPORT-ONLY cap.
#   5. W0_FLOOR=40 (post host-tuning healthy class ~45; r5's 34.9 was pre-tuning).
# Gates (pre-registered): every control >= GATE_TPS t/s AND control-drift <= 10%
# => VERDICT-GRADE candidate; all-arms-QUIET band (EVERY final arm probe-post
# <= QUIET_PROBE, zero MARGINAL). Exit: 0 = ran; 2 = DEFERRED; 3 = arm-band
# violation standing; 4 = DEVICE-SUSPECT.
#
# Env: OUT, MODEL, TREE, QUIET_PROBE (6.2), WAIT_MINUTES (150), POLL_S (30),
#      GATE_TPS (15), ARM_TIMEOUT (300), N_CTRL (5), N_TREAT (5), N_STEADY (3),
#      W0_FLOOR (40), SIB_ARM_WAIT (300), PREFLIGHT_SIB_WAIT (180)
set -uo pipefail

TREE="${TREE:-$HOME/llama.cpp_mainline}"
BIN="${BIN:-$TREE/build-sycl/bin}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
OUT="${OUT:-$HOME/arc-infer-fp16m/e2e}"
QUIET_PROBE="${QUIET_PROBE:-6.2}"
WAIT_MINUTES="${WAIT_MINUTES:-150}"
POLL_S="${POLL_S:-30}"
GATE_TPS="${GATE_TPS:-15}"
ARM_TIMEOUT="${ARM_TIMEOUT:-300}"
N_CTRL="${N_CTRL:-5}"
N_TREAT="${N_TREAT:-5}"
N_STEADY="${N_STEADY:-3}"
W0_FLOOR="${W0_FLOOR:-40}"
SIB_ARM_WAIT="${SIB_ARM_WAIT:-300}"
PREFLIGHT_SIB_WAIT="${PREFLIGHT_SIB_WAIT:-180}"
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

# sibling mesh: W4/W5 + F-EP2 + RT + imatrix/quality CPU lanes; SELF-EXCLUSION:
# argv containing int2_e2e / int2-e2e / arc-infer-int2 = this lane.
sibling_check() {
  local procs ev
  procs="$(ps aux | grep -E "[s]parse_fa_batch|[l]lama-server|[l]lama-bench|[l]lama-perplexity|[k]nob_ab|[f]ep2|[i]nt2_lab|[i]matrix|[r]un_convert|[q]uantize|[w]4|[r]un_t2r|[n]inja|[c]make --build" 2>/dev/null | grep -v grep | grep -v "fp16m_e2e\|fp16-m\|arc-infer-fp16m" | head -2)"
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

# oneAPI setvars (dnnl via CPATH) with the nounset guard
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
  echo "model=$MODEL bin=$BIN arms: smoke(-n 8) w0(-p 512 -n 128) verdict(-p 0 -n 128) steady(-p 128 -n 128) fep2-ref"
  echo "gates: controls>=${GATE_TPS} t/s AND drift<=10% => VERDICT-GRADE; QUIET<=${QUIET_PROBE}s; acquisition ${CONSEC_NEEDED}-consecutive QUIET + sibling clear; flip: ratio>=+3.0% AND min-ctrl-exclusion>=+3.0% (steady set) => RECOMMEND-ON; w0<${W0_FLOOR} => REPORT-ONLY cap"
  echo "knob policy: ctrl/fp16m=*** (production default: standard IQ2 MMVQ path); treat/fp16m=1 (fp16-mingled DPAS); int2ref=int2=*** (PR #101 int2-DPAS engine path)"
  sha256sum "$BIN/llama-bench" "$BIN/libggml-sycl.so.1.2.0" 2>/dev/null
} > "$OUT/stack.txt"
log "campaign start: bin=$BIN head=$head branch=$branch (stack.txt stamped)"

# --- preflight smoke: the TREAT config must run a real kernel (repack + DPAS) ---
sb="$(sibling_check)"
swait=0
while [ "$sb" != "no" ] && [ "$swait" -lt "$PREFLIGHT_SIB_WAIT" ]; do
    sleep 30; swait=$((swait + 30))
    sb="$(sibling_check)"
done
[ "$swait" -gt 0 ] && log "preflight: sibling wait ${swait}s (final $sb)"
log "preflight smoke: GGML_SYCL_FP16M=1 -p 0 -n 8 (repack + fp16-mingled DPAS kernel + device)"
( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD" GGML_SYCL_FP16M=1
  timeout 240 "$BIN/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 -p 0 -n 8 ) > "$OUT/smoke1.log" 2>&1
smoke_rc=$?
( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD" GGML_SYCL_FP16M=***
  timeout 240 "$BIN/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 -p 0 -n 8 ) > "$OUT/smoke0.log" 2>&1
smoke0_rc=$?
if [ "$smoke_rc" != 0 ]; then
  log "PREFLIGHT FAIL (rc=4 DEVICE-SUSPECT): smoke rc=$smoke_rc — tail: $(tail -2 "$OUT/smoke1.log" 2>/dev/null | tr '\n' ' ' | cut -c1-160)"
  echo 4 > "$OUT/e2e.done"
  exit 4
fi
log "preflight OK (fp16m rc=0, ctrl rc=$smoke0_rc) — repack-cost probe: smoke0 vs smoke1 wall/tg below"
grep -E "tg8|load time|start loading" "$OUT/smoke0.log" | head -3 | sed 's/^/  smoke0: /' | tee -a "$OUT/progress.log"
grep -E "tg8|load time|start loading" "$OUT/smoke1.log" | head -3 | sed 's/^/  smoke1: /' | tee -a "$OUT/progress.log"

# --- wait phase: 12-consecutive-QUIET acquisition (task window discipline) ---
log "wait-phase: ${CONSEC_NEEDED} consecutive <= ${QUIET_PROBE}s + sibling clear at both points (poll ${POLL_S}s), hunt cap ${WAIT_MINUTES} min => deadline $(date -u -d "+${WAIT_MINUTES} minutes" +%FT%TZ), else DEFER rc=2"
DEADLINE=$(( $(date +%s) + WAIT_MINUTES * 60 ))
consec=0
probes_n=0
dips=0
sib_waits=0
WINDOW_CLASS=""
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
    if [ "$consec" -ge "$CONSEC_NEEDED" ]; then
        sb2="$(sibling_check)"
        if [ "$sb2" != "no" ]; then
            log "acquisition blocked at the final sibling re-check ($sb2) — resetting, hunting again"
            consec=0
            sleep "$POLL_S"
            continue
        fi
        ag3="$(archgate_check)"
        WINDOW_CLASS="QUIET"
        log "CLEAN OPPORTUNITY acquired (${CONSEC_NEEDED}-consecutive <=${QUIET_PROBE}s + sibling clear; dips=$dips/$probes_n sib_waits=$sib_waits) — launching campaign (archgate=$ag3)"
        break
    fi
    now=$(date +%s)
    if [ "$now" -ge "$DEADLINE" ]; then
        log "DEFERRED (rc=2): no clean opportunity within ${WAIT_MINUTES}min cap; probes=$probes_n dips=$dips"
        echo "DEFERRED" > "$OUT/deferred.txt"
        echo 2 > "$OUT/e2e.done"
        exit 2
    fi
    sleep "$POLL_S"
done
echo "$WINDOW_CLASS" > "$OUT/window_class.txt"

run_arm() { # <label> <which: ctrl|treat|sc|st|fep2|w0>
    local label="$1" which="$2"
    local logf="$OUT/$label.log"
    local pre post tg rc t0 t1 bindir ldp bench_args envs sb sb2 ag ag2 swait=0
    sb="$(sibling_check)"
    while [ "$sb" != "no" ] && [ "$swait" -lt "$SIB_ARM_WAIT" ]; do
        sleep 30; swait=$((swait + 30))
        sb="$(sibling_check)"
    done
    [ "$swait" -gt 0 ] && log "ARM $label: pre-arm sibling wait ${swait}s (final state $sb)"
    ag="$(archgate_check)"
    bindir="$BIN"; ldp="$BIN:$ONEAPI_LD"
    case "$which" in
        ctrl)  bench_args="-p 0 -n 128";   envs="GGML_SYCL_FP16M=***" ;;
        treat) bench_args="-p 0 -n 128";   envs="GGML_SYCL_FP16M=1" ;;
        sc)    bench_args="-p 128 -n 128"; envs="GGML_SYCL_FP16M=***" ;;
        st)    bench_args="-p 128 -n 128"; envs="GGML_SYCL_FP16M=1" ;;
        ref)   bench_args="-p 0 -n 128";   envs="GGML_SYCL_INT2=***" ;;
        w0)    bench_args="-p 512 -n 128"; envs="GGML_SYCL_FP16M=***" ;;
    esac
    pre="$(PROBE_V="$(probe)"; echo "$PROBE_V")"
    echo "[$(date -u +%FT%TZ)] ARM $label ($which) start probe-pre=${pre}s bin=$bindir env=$envs sibling=$sb archgate=$ag" >> "$OUT/probes.log"
    log "ARM $label ($which) start probe-pre=${pre}s sibling=$sb archgate=$ag"
    t0=$(date +%s)
    ( export LD_LIBRARY_PATH="$ldp" $envs
      timeout "$ARM_TIMEOUT" "$bindir/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 $bench_args ) > "$logf" 2>&1
    rc=$?
    t1=$(date +%s)
    post="$(PROBE_V="$(probe)"; echo "$PROBE_V")"
    sb2="$(sibling_check)"; ag2="$(archgate_check)"
    echo "[$(date -u +%FT%TZ)] ARM $label probe-post=${post}s sibling=$sb/$sb2 archgate=$ag/$ag2" >> "$OUT/probes.log"
    tg="$(grep -oE 'tg128[ ]*\|[ ]*[0-9]+\.?[0-9]*' "$logf" | head -1)"
    echo "    rc=$rc wall_s=$((t1-t0)) end=$(date -u +%FT%TZ) probe-post=${post}s class-post=$(classify "$post") sibling=$sb/$sb2 archgate=$ag/$ag2 ${tg:-NO-LINE}"
    log "ARM $label end rc=$rc probe-post=${post}s class-post=$(classify "$post") sibling=$sb/$sb2 archgate=$ag/$ag2 ${tg:-NO-LINE}"
    [ "$rc" != 0 ] && log "WARNING: ARM $label rc=$rc (arm log carries the failure text)"
    echo "$label,$which,$rc,$(date -u +%FT%TZ),$pre,$post,$((t1-t0)),sibling=$sb/$sb2,archgate=$ag/$ag2" >> "$OUT/arm_index.csv"
    return $rc
}

# W0-class window anchor FIRST (tg128 rate stamps the window; floor W0_FLOOR)
run_arm w0-ctrl w0
W0_TG="$(grep -oE 'tg128[ ]*\|[ ]*[0-9]+\.?[0-9]*' "$OUT/w0-ctrl.log" 2>/dev/null | head -1 | grep -oE '[0-9]+\.?[0-9]*$' || true)"
log "W0 anchor: ${W0_TG:-NO-LINE} t/s tg128 (healthy quiet class ~45 post host-tuning, floor >=${W0_FLOOR})"
if [ -n "$W0_TG" ] && awk "BEGIN{exit !($W0_TG < $W0_FLOOR)}"; then
  log "WARNING: W0 anchor $W0_TG < $W0_FLOOR — window SUSPECT despite the probe class; verdict carries this caveat + flip rec capped REPORT-ONLY"
  echo "w0_below_floor($W0_TG)" >> "$OUT/window_class.txt"
fi

# verdict set: strict A-B alternation (ctrl leads each pair), -p 0 -n 128
i=1
while [ "$i" -le "$N_CTRL" ]; do
  run_arm "ctrl-$i" ctrl
  if [ "$i" -le "$N_TREAT" ]; then
    run_arm "treat-$i" treat
  fi
  i=$((i + 1))
done

# steady set: -p 128 -n 128 (repack lands in pp; tg128 = steady-state decode)
i=1
while [ "$i" -le "$N_STEADY" ]; do
  run_arm "sc-$i" sc
  run_arm "st-$i" st
  i=$((i + 1))
done

# int2-DPAS reference (PR #101 engine path), report-only
run_arm int2ref-1 ref
run_arm int2ref-2 ref

# --- all-arms-QUIET band (one pre-registered re-run per violator, max 2) ---
RERUNS=0
viol_list=$(awk -F, 'NR>1 && ($6+0) > '"$QUIET_PROBE"' {print $1}' "$OUT/arm_index.csv" 2>/dev/null | tr '\n' ' ')
for v in $viol_list; do
    if [ "$RERUNS" -ge 2 ]; then log "ARM-BAND: re-run budget exhausted — violation stands: $v"; continue; fi
    RERUNS=$((RERUNS+1))
    which_v=$(awk -F, -v L="$v" '$1==L {print $2}' "$OUT/arm_index.csv" | head -1)
    post_v=$(awk -F, -v L="$v" '$1==L {print $6}' "$OUT/arm_index.csv" | head -1)
    log "ARM-BAND violation: $v probe-post=${post_v}s > ${QUIET_PROBE}s — re-running ONCE ($which_v, label ${v}-b2)"
    run_arm "${v}-b2" "$which_v"
done

# --- gate check + flip gate (report-only) ---
echo "=== abort-gate check (controls < ${GATE_TPS} t/s or drift > 10% => not verdict-grade; + every-arm QUIET band; + flip-gate)"
band_viol=$(awk -F, -v B="$QUIET_PROBE" 'NR>1 { lab=$1; if (lab ~ /-b2$/) { base=lab; sub(/-b2$/,"",base); final[base]=$6+0 } else if (!(lab in final)) final[lab]=$6+0 } END { for (l in final) if (final[l]+0 > B+0) printf "%s(%s) ", l, final[l] }' "$OUT/arm_index.csv" 2>/dev/null)
echo "arm_band_check: ${band_viol:-OK (every final arm QUIET)}" | tee -a "$OUT/progress.log"
tg_of() { grep -oE 'tg128[ ]*\|[ ]*[0-9]+\.?[0-9]*' "$1" 2>/dev/null | head -1 | grep -oE '[0-9]+\.?[0-9]*$'; }
replaced=$(awk -F, 'NR>1 && $1 ~ /-b2$/ { sub(/-b2$/,"",$1); print $1 }' "$OUT/arm_index.csv" 2>/dev/null)
collect() { # $1=glob-prefix $2=which -> tg values
  local vals=()
  for f in "$OUT"/$1-*.log; do
    b=$(basename "$f" .log)
    echo "$replaced" | grep -qx "$b" && continue
    v="$(tg_of "$f")"; [ -n "$v" ] && vals+=("$v")
  done
  echo "${vals[*]:-}"
}
ctrls="$(collect ctrl ctrl)"; treats="$(collect treat treat)"
scs="$(collect sc sc)"; sts="$(collect st st)"
int2refs="$(collect int2ref ref)"
echo "controls(-p0): ${ctrls[*]:-MISSING}  treat(-p0): ${treats[*]:-MISSING}"
echo "sc(-p128): ${scs[*]:-MISSING}  st(-p128): ${sts[*]:-MISSING}"
echo "int2ref: ${int2refs[*]:-MISSING}  window_class=$WINDOW_CLASS  w0=${W0_TG:-NA}"
echo "controls(-p0): ${ctrls[*]:-MISSING}  treat(-p0): ${treats[*]:-MISSING}  sc(-p128): ${scs[*]:-MISSING}  st(-p128): ${sts[*]:-MISSING}  int2ref: ${int2refs[*]:-MISSING}  window=$WINDOW_CLASS w0=${W0_TG:-NA}" >> "$OUT/progress.log"

python3 - "${ctrls}" "${treats}" "${scs}" "${sts}" "${int2refs}" "$WINDOW_CLASS" "${W0_TG:-NA}" "$W0_FLOOR" <<'PYEOF' | tee -a "$OUT/progress.log"
import sys
def fl(s):
    return [float(x) for x in s.split()] if s and s != "MISSING" else []
ctrls, treats = fl(sys.argv[1]), fl(sys.argv[2])
scs, sts = fl(sys.argv[3]), fl(sys.argv[4])
int2refs = fl(sys.argv[5])
wc, w0, floor = sys.argv[6], sys.argv[7], float(sys.argv[8])
def stats(ctrl, treat, tag):
    if not ctrl or not treat:
        print(f"{tag}: MISSING arm data")
        return None
    tm = sum(treat)/len(treat); mc = sum(ctrl)/len(ctrl)
    drift = (max(ctrl)-min(ctrl))/mc*100 if len(ctrl) > 1 else 0.0
    ratio = (tm/mc-1)*100
    ok = min(ctrl) >= 15 and drift <= 10
    excl = []
    for i in range(len(ctrl)):
        sub = ctrl[:i]+ctrl[i+1:]
        m = sum(sub)/len(sub)
        excl.append((tm/m-1)*100)
    min_excl = min(excl)
    print(f"{tag}: mean_ctrl={mc:.2f} ctrl={ctrl} drift={drift:.1f}% mean_treat={tm:.2f} ratio={ratio:+.1f}% "
          f"min-ctrl-exclusion={min_excl:+.2f}% => " + ("VERDICT-GRADE" if ok else "NOT-VERDICT-GRADE"))
    return dict(mc=mc, tm=tm, ratio=ratio, min_excl=min_excl, ok=ok, drift=drift)
a = stats(ctrls, treats, "p0-baseline-match (first-token lazy-repack cost included)")
b = stats(scs, sts, "p128-steady (repack in pp; real decode)")
if int2refs:
    print(f"int2ref (INT2=*** -p0): {int2refs} mean={sum(int2refs)/len(int2refs):.2f}")
w0_ok = w0 == "NA" or float(w0) >= floor
if wc != "QUIET":
    print(f"NOTE: window_class={wc} — verdict-grade carries the {wc}-window caveat")
if b:
    thr = b["ratio"] >= 3.0 and b["min_excl"] >= 3.0
    rec = b["ok"] and thr and w0_ok
    print(f"FLIP-GATE (steady set): ratio {b['ratio']:+.2f}% >= +3.0% {'PASS' if b['ratio']>=3.0 else 'FAIL'}; "
          f"robust min-ctrl-exclusion {b['min_excl']:+.2f}% >= +3.0% {'PASS' if b['min_excl']>=3.0 else 'FAIL'}; "
          f"verdict-grade {'PASS' if b['ok'] else 'FAIL'}; w0-anchor {'PASS' if w0_ok else 'FAIL(suspect => REPORT-ONLY cap)'} "
          f"=> {'RECOMMEND FLIP-ON' if rec else 'STAYS-OFF (~neutral/negative)'} (report-only; parent/user decides)")
if a:
    print(f"NOTE: p0 set ratio {a['ratio']:+.1f}% includes the one-time lazy repack in the first token (per-process); the steady set is the real-decode number")
PYEOF

echo "=== window-class-final: $WINDOW_CLASS (stamped at acquisition; per-arm class-post in probes.log)"
echo "=== arm_band_check: ${band_viol:-OK — every final arm QUIET}"
echo "=== raw logs: $OUT (arm_index.csv carries rc/probes/wall/sibling/archgate per arm)"
if [ -n "$band_viol" ]; then
  echo "NOT-VERDICT-GRADE-ARM-BAND (rc=3)"
  echo 3 > "$OUT/e2e.done"
  exit 3
fi
echo 0 > "$OUT/e2e.done"
echo "DONE"