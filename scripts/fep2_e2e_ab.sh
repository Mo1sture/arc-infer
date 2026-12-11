#!/usr/bin/env bash
# fep2_e2e_ab.sh — F-EP2 S2 verdict-grade E2E: tg128 A-B-A of the codebook-dot
# patch on UD-IQ2_XXS, QUIET-WINDOW-ONLY (fep1_perf_ab.sh arms + gates +
# tok/J, merged with the sparse_fa_w2_amend.sh probe-gated wait phase + the
# W0-class window anchor; IMPL-LOG R5/R9/R12).
#
# Arms: ctrl  = pre-patch build ($CTRL_DIR flat snapshot: binary + libs)
#       treat = post-patch build ($TREAT_DIR)
# Order (default MIRRORS=1): ctrl-1, treat-1, ctrl-2 (A-B-A); MIRRORS=2 adds
#       treat-2, ctrl-3, treat-3. W0-class anchor arm (-p 512 -n 128 -r 3)
#       runs at campaign start (healthy quiet class 42-44 t/s, floor >=34.9 —
#       the window-quality stamp companion).
# Gates (pre-registered R5): every control >= 15 t/s AND control-drift <= 10%
#       => VERDICT-GRADE; window class stamped honestly (QUIET <= 6.2s probes
#       x2 consecutive / STABLE <= 12.0s at deadline — a degraded window never
#       gets labeled quiet; amplification caveat applies to STABLE per the W2
#       precedent). Never stamp degraded as verdict.
# Exit: 0 = campaign ran (gate evaluated); 2 = DEFERRED (no window — rc=2
#       DEFERRED is a VALID outcome, retry when a quiet window appears).
# Energy: tok/J = tg128 t/s / mean pkg W over the arm window (energy2 pkg
#       rail, 1 Hz; whole-window mean includes model load — estimate,
#       quiet-campaign collect_results.py convention; F-EP1: 2.05->2.10).
#
# Env: REPS (3), MIRRORS (2), OUT, CTRL_DIR, TREAT_DIR, MODEL, TREE,
#      QUIET_PROBE (6.2), STABLE_PROBE (12.0), WAIT_MINUTES (90),
#      STABLE_WAIT_MINUTES (15), POLL_S (120), GATE_TPS (15), ARM_TIMEOUT (900)
set -uo pipefail

TREE="${TREE:-$HOME/llama.cpp_mainline}"
TREAT_DIR="${TREAT_DIR:-$TREE/build-sycl/bin}"
CTRL_DIR="${CTRL_DIR:-$HOME/arc-infer-fep2/control}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
OUT="${OUT:-$HOME/arc-infer-fep2/e2e}"
REPS="${REPS:-3}"
MIRRORS="${MIRRORS:-2}"
ARM_TIMEOUT="${ARM_TIMEOUT:-900}"
QUIET_PROBE="${QUIET_PROBE:-6.2}"
STABLE_PROBE="${STABLE_PROBE:-12.0}"
WAIT_MINUTES="${WAIT_MINUTES:-90}"
STABLE_WAIT_MINUTES="${STABLE_WAIT_MINUTES:-15}"
POLL_S="${POLL_S:-120}"
GATE_TPS="${GATE_TPS:-15}"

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

# oneAPI setvars with the nounset guard
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
ONEAPI_LD="${LD_LIBRARY_PATH:-}"

pin="$(git -C "$TREE" describe --tags 2>/dev/null || echo unknown)"
head="$(git -C "$TREE" rev-parse --short HEAD 2>/dev/null || echo unknown)"
cr="$(dpkg-query -W -f='${Version}' libze1 2>/dev/null || echo unknown)"
{
  echo "host=$(hostname) date_utc=$(date -u +%FT%TZ) tree-pin=$pin tree-head=$head compute-runtime=$cr"
  echo "model=$MODEL reps=$REPS mirrors=$MIRRORS ctrl=$CTRL_DIR treat=$TREAT_DIR power=$POWER_OK ($HWMON)"
  echo "gates: controls>=${GATE_TPS} t/s AND drift<=10% => VERDICT-GRADE; quiet<=${QUIET_PROBE}s x2, stable<=${STABLE_PROBE}s"
} > "$OUT/stack.txt"
sha256sum "$TREAT_DIR/llama-bench" "$CTRL_DIR/llama-bench" 2>/dev/null | tee "$OUT/bin_sha256.txt" > "$OUT/stack.txt"
log "=== fep2_e2e_ab start (stack: $OUT/stack.txt)"
# arm_index.csv header (R3 tightened band check parses it — D12)
echo "label,which,rc,ts,probe_pre,probe_post,wall_s" > "$OUT/arm_index.csv"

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

# --- wait phase: probe-gated window acquisition (sparse_fa_w2_amend pattern) ---
log "wait-phase: quiet <= ${QUIET_PROBE}s x2 consecutive (poll ${POLL_S}s), deadline $(date -u -d "+${WAIT_MINUTES} minutes" +%FT%TZ), stable-hunt +${STABLE_WAIT_MINUTES}min, gate ${GATE_TPS} t/s"
DEADLINE=$(( $(date +%s) + WAIT_MINUTES * 60 ))
STABLE_DEADLINE=$(( DEADLINE + STABLE_WAIT_MINUTES * 60 ))
consec=0
WINDOW_CLASS=""
while :; do
    probe_mark "wait-probe"
    p="$PROBE_V"
    cls="$(classify "$p")"
    log "wait-probe ${p}s class=$cls (consec_quiet=$consec)"
    if awk "BEGIN{exit !($p <= $QUIET_PROBE)}"; then consec=$((consec + 1)); else consec=0; fi
    if [ "$consec" -ge 2 ]; then
        WINDOW_CLASS="QUIET"
        log "QUIET WINDOW DETECTED (${consec} consecutive <= ${QUIET_PROBE}s) — launching campaign"
        break
    fi
    now=$(date +%s)
    if [ "$now" -ge "$DEADLINE" ]; then
        if awk "BEGIN{exit !($p <= $STABLE_PROBE)}"; then
            WINDOW_CLASS="STABLE"
            log "DEADLINE at stable band (${p}s <= ${STABLE_PROBE}s) — running STABLE (class stamped honestly; amplification caveat per the W2 precedent)"
            break
        fi
        if [ "$now" -ge "$STABLE_DEADLINE" ]; then
            log "DEFERRED (rc=2): no quiet/stable window by $(date -u +%FT%TZ); last probe ${p}s class=$cls — retry when a quiet window appears"
            echo "DEFERRED" > "$OUT/deferred.txt"
            echo 2 > "$OUT/e2e.done"
            exit 2
        fi
        log "deadline passed; hunting stable (<= ${STABLE_PROBE}s) until $(date -u -d "@$STABLE_DEADLINE" +%FT%TZ)"
    fi
    sleep "$POLL_S"
done
echo "$WINDOW_CLASS" > "$OUT/window_class.txt"

run_arm() { # <label> <ctrl|treat|w0>
    local label="$1" which="$2"
    local logf="$OUT/$label.log"
    local pre post tg rc t0 t1 bindir ldp bench_args
    if [ "$which" = ctrl ]; then bindir="$CTRL_DIR"; ldp="$CTRL_DIR:$ONEAPI_LD"; bench_args="-p 0 -n 128"
    elif [ "$which" = w0 ]; then bindir="$TREAT_DIR"; ldp="$ONEAPI_LD"; bench_args="-p 512 -n 128"
    else bindir="$TREAT_DIR"; ldp="$ONEAPI_LD"; bench_args="-p 0 -n 128"; fi
    pre="$(PROBE_V="$(probe)"; echo "$PROBE_V")"
    echo "[$(date -u +%FT%TZ)] ARM $label ($which) start probe-pre=${pre}s bin=$bindir" >> "$OUT/probes.log"
    log "ARM $label ($which) start probe-pre=${pre}s"
    sampler_start "$label"
    t0=$(date +%s)
    ( export LD_LIBRARY_PATH="$ldp"; timeout "$ARM_TIMEOUT" "$bindir/llama-bench" -m "$MODEL" -r "$REPS" -ngl 99 -fa 1 $bench_args ) > "$logf" 2>&1
    rc=$?
    t1=$(date +%s)
    sampler_stop
    post="$(PROBE_V="$(probe)"; echo "$PROBE_V")"
    echo "[$(date -u +%FT%TZ)] ARM $label probe-post=${post}s" >> "$OUT/probes.log"
    # the verdict/anchor metric is the tg128 line for EVERY arm (w0 included:
    # -p 512 -n 128 also emits tg128, and the 42-44 healthy class / 44.43
    # campaign anchor are tg rates; pp512 is a much higher compute-bound number)
    tg="$(grep -oE 'tg128[ ]*\|[ ]*[0-9]+\.?[0-9]*' "$logf" | head -1)"
    echo "    rc=$rc wall_s=$((t1-t0)) end=$(date -u +%FT%TZ) probe-post=${post}s class-post=$(classify "$post")  ${tg:-NO-LINE}"
    log "ARM $label end rc=$rc probe-post=${post}s class-post=$(classify "$post") ${tg:-NO-LINE}"
    echo "$label,$which,$rc,$(date -u +%FT%TZ),$pre,$post,$((t1-t0))" >> "$OUT/arm_index.csv"
    return $rc
}

# W0-class window anchor FIRST (its tg128 rate stamps the window; healthy
# quiet class 42-44 t/s, floor >=34.9 — the window-quality companion; a GPU
# contention the sha-probe can't see shows up HERE)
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

# --- R3 tightened per-arm QUIET discipline (pre-registered IMPL-LOG D12) ---
# verdict-grade requires EVERY arm (W0 + ctrl + treat) probe-post <= QUIET_PROBE.
# Violating arm -> re-run ONCE (max 2 total; the re-run REPLACES the original
# for gate computation — pre-registered replacement, both samples on record,
# NOT arm surgery). Re-run also violating OR window lost -> violation stands ->
# the gate stamps NOT-VERDICT-GRADE-ARM-BAND with rc=3 (DEFER semantics).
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

# --- gate check (tolerant parse; fep1_perf_ab.sh:52 dry-run convention) ---
echo "=== abort-gate check (controls < ${GATE_TPS} t/s or drift > 10% => not verdict-grade; R3: + every-arm QUIET band)"
# R3 band check (pre-registered D12): final set = -b2 rows REPLACE their bases
# (pre-registered replacement); violation = a final arm's probe_post > band
# (the E2E arm_index.csv is 7-col: label,which,rc,ts,probe_pre,probe_post,wall_s
# — class is DERIVED from the numeric probe value; F1's CSV carries class/tg
# columns and its own verdict logic lives in fep2_knob_ab.sh).
band_viol=$(awk -F, -v B="$QUIET_PROBE" 'NR>1 { lab=$1; if (lab ~ /-b2$/) { base=lab; sub(/-b2$/,"",base); final[base]=$6+0 } else if (!(lab in final)) final[lab]=$6+0 } END { for (l in final) if (final[l]+0 > B+0) printf "%s(%s) ", l, final[l] }' "$OUT/arm_index.csv" 2>/dev/null)
echo "arm_band_check: ${band_viol:-OK (every final arm QUIET)}" | tee -a "$OUT/progress.log"
tg_of() { grep -oE 'tg128[ ]*\|[ ]*[0-9]+\.?[0-9]*' "$1" 2>/dev/null | head -1 | grep -oE '[0-9]+\.?[0-9]*$'; }
# replacement-aware arrays: a base arm whose -b2 re-run exists is EXCLUDED (the
# re-run file matches the same glob and carries the pre-registered replacement)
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

# --- tok/J per arm (quiet-campaign convention: t/s / mean pkg W, estimate) ---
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
echo "=== raw logs + energy CSVs: $OUT  (arm_index.csv carries rc/probes/wall per arm)"
if [ -n "$band_viol" ]; then
  echo "NOT-VERDICT-GRADE-ARM-BAND (rc=3 DEFER semantics — D12: an arm exceeded the QUIET band and the pre-registered re-run did not clear it)"
  echo 3 > "$OUT/e2e.done"
  exit 3
fi
echo 0 > "$OUT/e2e.done"
echo "DONE"