#!/bin/bash
# sparse_fa_w2_amend.sh — W2 window-class amendment re-stamp (bounded ~3h box).
#
# WHY: the item-4 record (results/kernel-sparsefa-impl/README.md §4/§7) stamped
# the W2 tg128 knob A-B-A headline "+15.7% VERDICT-GRADE ... quiet probes
# 8.8-9.6s" — but 8.8-9.6s is the DEGRADED band on this box (quiet band is
# 5.3-6.2s; the W0 window that produced the 42.09 t/s control read 5.38-6.01s
# probes). The number may be window-amplified (S2 fused-router precedent:
# contended +29-34% -> honest quiet product +7.4%; graph-capture precedent:
# +10-15% refuted to -1.1% by a quiet re-measure). This script RE-STAMPS the
# headline with window discipline:
#
#   - EXACT original stage3 protocol (scripts/sparse_fa_impl_w2_e2e.sh):
#     arms off_a1(knob=0) / on_b(knob=1) / off_a2(knob=0), REPS=3,
#     `llama-bench -m MODEL -r 3 -ngl 99 -fa 1 -p 0 -n 128`, same
#     GGML_SYCL_TOP_K_MASK toggle, same parse, same verdict arithmetic
#     (delta vs A-mean, drift, VERDICT-GRADE iff both A arms >= GATE_TPS
#     and drift <= 10%). SAME BINARY as the original measurement when the
#     host tree still carries bench_sha 52d955d26c0418cd / lib_sha
#     3d22ddd2fe95bc92 (stack.txt re-stamps whatever is on disk).
#   - PLUS the W0-class control arm as the window-quality anchor:
#     `llama-bench -m MODEL -r 3 -ngl 99 -fa 1 -p 512 -n 128` (the exact W0
#     control invocation; W0 read 42.09 t/s in a quiet window, healthy band
#     >= 34.9). Stamped alongside every number.
#   - sha256-1GB probe BEFORE AND AFTER EVERY ARM (standard probe).
#
# WINDOW PROTOCOL (wait phase):
#   poll probes every POLL_S until 2 consecutive <= QUIET_PROBE (quiet band
#   ceiling) => run the campaign THERE (verdict-grade re-stamp candidate);
#   at the WAIT_MINUTES deadline => run if the latest probe <= STABLE_PROBE
#   (best STABLE window available — class stamped honestly, amplification
#   caveat applies per the S2 precedent); hunting a stable probe until
#   STABLE_WAIT_MINUTES past the deadline; if none => DEFERRED exit rc=3
#   (no campaign; re-run this script when a quiet window appears — that is
#   the ready-to-run quiet re-measure follow-up).
#
# Detached: OUT=$HOME/arc-infer-sparsefa/w2e2e-amend \
#   setsid nohup ./sparse_fa_w2_amend.sh >w2amend.log 2>&1 </dev/null &
# Verify in a SEPARATE ssh call; poll progress.log / w2_amend.done.
# Env overrides: OUT REPS QUIET_PROBE STABLE_PROBE WAIT_MINUTES
#   STABLE_WAIT_MINUTES POLL_S GATE_TPS MODEL
set -uo pipefail
W="$HOME/arc-infer-sparsefa"
OUT="${OUT:-$W/w2e2e-amend}"
TREE="$HOME/llama.cpp_mainline"
BIN="$TREE/build-sycl/bin"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
REPS="${REPS:-3}"
QUIET_PROBE="${QUIET_PROBE:-6.2}"      # quiet-band ceiling, s (W0 band 5.3-6.2)
STABLE_PROBE="${STABLE_PROBE:-12.0}"   # at deadline: run if probe <= this
WAIT_MINUTES="${WAIT_MINUTES:-110}"    # quiet-wait box from launch
STABLE_WAIT_MINUTES="${STABLE_WAIT_MINUTES:-15}"  # post-deadline stable hunt
POLL_S="${POLL_S:-120}"                # probe cadence, s
GATE_TPS="${GATE_TPS:-15}"             # original stage3 control-arm abort gate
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

HWMON="$(dirname "$(ls /sys/class/drm/card*/device/hwmon/*/energy2_input 2>/dev/null | head -1)")"
POWER_OK=1
{ [ -n "${HWMON:-}" ] && [ -r "$HWMON/energy2_input" ]; } || POWER_OK=0

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

SAMPLER_PID=""
sampler_start() {
    [ "$POWER_OK" = 1 ] || return 0
    ( while :; do
        printf '%s %s %s\n' "$(date +%s.%N)" "$(cat "$HWMON/energy1_input")" "$(cat "$HWMON/energy2_input")"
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
tg128_of() { grep -oE "tg128[^0-9]*[0-9]+\.?[0-9]*" "$1" 2>/dev/null | head -1 | grep -oE "[0-9]+\.?[0-9]*$"; }

# --- wait phase: probe-gated window acquisition --------------------------------
log "amend wait-phase: quiet <= ${QUIET_PROBE}s x2 consecutive (poll ${POLL_S}s), deadline $(date -u -d "+${WAIT_MINUTES} minutes" +%FT%TZ), stable-hunt +${STABLE_WAIT_MINUTES}min, gate ${GATE_TPS} t/s"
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
            log "deadline reached; probe ${p}s <= ${STABLE_PROBE}s => best STABLE window, launching (class will be stamped from the per-arm probes)"
            break
        fi
        if [ "$now" -ge "$STABLE_DEADLINE" ]; then
            log "DEFERRED: no quiet window within the box and no stable probe by $(date -u -d "@$STABLE_DEADLINE" +%FT%TZ) (last ${p}s class=$cls) — campaign NOT run; re-run this script when a quiet window appears (that re-run IS the quiet re-measure follow-up)"
            echo "DEFERRED-NO-WINDOW last_probe=${p}s class=$cls $(date -u +%FT%TZ)" > "$OUT/deferred.txt"
            exit 3
        fi
        log "deadline reached but probe ${p}s > ${STABLE_PROBE}s — hunting a stable probe until $(date -u -d "@$STABLE_DEADLINE" +%FT%TZ)"
    fi
    sleep "$POLL_S"
done

# --- stack stamp (same fields as w2e2e + window class + host-state note) -------
{
    echo "=== sparse_fa_w2_amend stamp host=$(hostname) date=$(date -u +%FT%TZ)"
    echo "tree_head=$(git -C "$TREE" rev-parse HEAD) branch=$(git -C "$TREE" branch --show-current)"
    echo "kernel=$(uname -r) compute-runtime=$(dpkg-query -W -f='${Version}' libze1 2>/dev/null || echo unknown)"
    echo "model_sha=$(sha256sum "$MODEL" | cut -c1-16) bench_sha=$(sha256sum "$BIN/llama-bench" | cut -c1-16) lib_sha=$(sha256sum "$BIN/libggml-sycl.so.1.2.0" | cut -c1-16)"
    echo "reps=$REPS power=$POWER_OK window_class_trigger=$WINDOW_CLASS quiet_ceiling=${QUIET_PROBE}s gate_tps=$GATE_TPS"
    echo "original_stamp_ref=raw/w2e2e/stack.txt bench_sha=52d955d26c0418cd lib_sha=3d22ddd2fe95bc92 model_sha=514843cfeff9b3d6"
    echo "host_note=kswapd0 etime=$(ps -o etime= -C kswapd0 2>/dev/null | tr -d ' ') mem_avail_gb=$(free -g | awk '/^Mem:/{print $7}') — RAM-pressure hint noted per amendment brief (active since ~Dec09 17:33 host-local), NOT chased"
} | tee "$OUT/stack.txt"

# --- control arm: W0-class window anchor (-p 512 -n 128 -r REPS) ----------------
log "control arm: W0-class fa_on anchor (-ngl 99 -fa 1 -p 512 -n 128 -r $REPS; W0-quiet read 42.09 t/s, healthy >= 34.9)"
echo "arm,knob,probe_pre,probe_post,tg128,wall_s,rc" > "$OUT/ab_index.csv"
probe_mark "control-pre"
pre="$PROBE_V"
sampler_start control
t0=$(date +%s)
timeout 1800 "$BIN/llama-bench" -m "$MODEL" -r "$REPS" -ngl 99 -fa 1 -p 512 -n 128 \
    > "$OUT/bench_control.log" 2>&1
rc=$?
t1=$(date +%s)
sampler_stop
probe_mark "control-post"
post="$PROBE_V"
ctl="$(tg128_of "$OUT/bench_control.log")"
echo "control,anchor,$pre,$post,${ctl:-PARSE-FAIL},$((t1 - t0)),$rc" >> "$OUT/ab_index.csv"
log "control rc=$rc tg128=${ctl:-PARSE-FAIL} probes=${pre}/${post}s"
if [ "$rc" != 0 ] || [ -z "$ctl" ]; then
    log "PREFLIGHT-FAIL: control arm rc=$rc tg128='${ctl:-none}' — device/protocol failure, NOT running A-B-A arms (evidence kept)"
    exit 4
fi

# --- A-B-A arms: EXACT original stage3 protocol (knob 0/1/0, same invocation) ---
ABORT=0
for pass in 1 2 3; do
    case $pass in 1) KNOB=0; ARM=off_a1 ;; 2) KNOB=1; ARM=on_b ;; 3) KNOB=0; ARM=off_a2 ;; esac
    if [ "$ABORT" = 1 ]; then break; fi
    LABEL="tkm${ARM}"
    log "arm $LABEL (GGML_SYCL_TOP_K_MASK=$KNOB -r $REPS -p 0 -n 128)"
    probe_mark "${LABEL}-pre"
    pre="$PROBE_V"
    sampler_start "$LABEL"
    t0=$(date +%s)
    GGML_SYCL_TOP_K_MASK=$KNOB timeout 1800 "$BIN/llama-bench" -m "$MODEL" \
        -r "$REPS" -ngl 99 -fa 1 -p 0 -n 128 > "$OUT/bench_$LABEL.log" 2>&1
    rc=$?
    t1=$(date +%s)
    sampler_stop
    probe_mark "${LABEL}-post"
    post="$PROBE_V"
    tg="$(tg128_of "$OUT/bench_$LABEL.log")"
    echo "$ARM,$KNOB,$pre,$post,${tg:-PARSE-FAIL},$((t1 - t0)),$rc" >> "$OUT/ab_index.csv"
    log "arm $LABEL rc=$rc tg128=${tg:-PARSE-FAIL} probes=${pre}/${post}s"
    if [ "${ARM:0:3}" = "off" ]; then
        ok=$(python3 -c "
try:
    v = float('$tg'); print('yes' if v >= $GATE_TPS else 'no')
except Exception:
    print('no')")
        if [ "$ok" = no ]; then
            log "GATE: control $LABEL < ${GATE_TPS} t/s => WINDOW-CONTENDED — abort remaining arms (original stage3 gate)"
            ABORT=1
        fi
    fi
done

# --- verdict: original arithmetic + window/control anchors stamped --------------
python3 - "$OUT" <<'EOF' | tee "$OUT/ab_verdict.txt"
import csv, sys
out = sys.argv[1]
rows = {}
with open(out + "/ab_index.csv") as f:
    for r in csv.DictReader(f):
        rows[r["arm"]] = r
ctl = rows.get("control")
a1, b, a2 = rows.get("off_a1"), rows.get("on_b"), rows.get("off_a2")

def band(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "?"
    return "QUIET" if v <= 6.2 else "MARGINAL" if v <= 8.7 else "DEGRADED" if v <= 13.0 else "CONTENDED"

# window summary from every stamped probe (pre+post of every arm)
probes = []
for r in rows.values():
    for k in ("probe_pre", "probe_post"):
        try:
            probes.append(float(r[k]))
        except (TypeError, ValueError):
            pass
win = (f"window: {len(probes)} probes min={min(probes):.2f} max={max(probes):.2f} "
       f"class={band(min(probes))}..{band(max(probes))}" if probes else "window: NO-PROBES")
if ctl:
    win += f" | control_tg128={ctl['tg128']} t/s (anchor: W0-quiet 42.09, healthy >= 34.9) probes {ctl['probe_pre']}/{ctl['probe_post']}s"
print(win)

if not (a1 and b and a2):
    print("VERDICT: INCOMPLETE-DATA")
    raise SystemExit
try:
    t1, tb, t2 = float(a1["tg128"]), float(b["tg128"]), float(a2["tg128"])
except ValueError:
    print(f"VERDICT: PARSE-FAIL {a1['tg128']}/{b['tg128']}/{a2['tg128']}")
    raise SystemExit
ma = (t1 + t2) / 2
delta = (tb - ma) / ma * 100
drift = abs(t1 - t2) / ma * 100
healthy = t1 >= 15 and t2 >= 15
grade = "VERDICT-GRADE" if (healthy and drift <= 10) else "DIRECTIONAL"
# tok/J (mtpdv convention, as the original verdict)
def wpkg(label):
    try:
        rs = [tuple(map(float, l.split()[:3])) for l in open(out + f"/{label}.energy.csv") if len(l.split()) == 3]
        if len(rs) < 2: return None
        dt = rs[-1][0] - rs[0][0]
        return (rs[-1][2] - rs[0][2]) / 1e6 / dt if dt > 0 else None
    except FileNotFoundError:
        return None
tj = {}
for lbl, tps in (("off_a1", t1), ("on_b", tb), ("off_a2", t2)):
    w = wpkg(lbl)
    tj[lbl] = f"{tps / w:.3f}" if (w and w > 0) else "-"
print(f"A1={t1:.2f} B={tb:.2f} A2={t2:.2f} | on-vs-A delta={delta:+.2f}% drift={drift:.2f}% => {grade}")
print(f"tok/J pkg: {tj['off_a1']}/{tj['on_b']}/{tj['off_a2']}")
print("original_reference=w2e2e stage3: A1=15.67 B=18.60 A2=16.48 delta=+15.71% drift=5.04% (probes 8.68-9.63s = DEGRADED band, mislabeled 'quiet' in the record)")
EOF

log "probe-post-campaign"
probe_mark "probe-post-campaign"
log "W2-AMEND COMPLETE (window_class_trigger=$WINDOW_CLASS)"
touch "$OUT/w2_amend.done"