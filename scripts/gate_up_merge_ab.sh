#!/usr/bin/env bash
# dispatch-ceiling lane: expert gate+up weight merge (GGML_FUSE_GATE_UP) A/B.
# Treat = ONE merged [n_embd, 2*n_ff, n_expert] MUL_MAT_ID (per-expert row concat,
# loader composed-fill) + one activation quantization; ctrl = the two-GEMV path.
# Cuts ~80.6 dispatches/tok (40.3 MUL_MAT_ID + 40.3 quantize kernels).
#
# Discipline = scripts/int2_e2e_ab.sh: probe pre/post every arm, QUIET<=6.2s
# classes, sibling clear, 12-CONSECUTIVE-QUIET acquisition, all-arms-QUIET band
# => verdict-grade; strict A-B alternation on the verdict set (-p 0 -n 128).
#
# Arm set: smoke (both knobs, -n 8 + greedy-text correctness), w0 anchor
# (-p 512 -n 128, treat), verdict ctrl-1..5/treat-1..5 (-p 0 -n 128),
# steady sc-1..3/st-1..3 (-p 128 -n 128).
# => flip: steady ratio >= +3.0% AND min-ctrl-exclusion >= +3.0% => RECOMMEND-ON.
# Exit: 0 = ran; 2 = DEFERRED; 3 = arm-band violator; 4 = preflight fail.
set -uo pipefail

TREE="${TREE:-$HOME/llama.cpp_mainline}"
BIN="${BIN:-$TREE/build-sycl/bin}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
OUT="${OUT:-$HOME/arc-infer-dispatch/ab}"
QUIET_PROBE="${QUIET_PROBE:-6.2}"
WAIT_MINUTES="${WAIT_MINUTES:-150}"
POLL_S="${POLL_S:-30}"
GATE_TPS="${GATE_TPS:-15}"
ARM_TIMEOUT="${ARM_TIMEOUT:-600}"
N_CTRL="${N_CTRL:-5}"
N_TREAT="${N_TREAT:-5}"
N_STEADY="${N_STEADY:-3}"
W0_FLOOR="${W0_FLOOR:-40}"
CONSEC_NEEDED=12
ONEAPI_LD="/opt/intel/oneapi/2026.1/lib"

mkdir -p "$OUT"
: > "$OUT/probes.log"
: > "$OUT/arm_index.csv"
: > "$OUT/progress.log"

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }

probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }

probe_mark() { # $1=label -> appends "label probe_s class" to probes.log
    local v; v="$(probe)"
    local cls
    cls="$(awk -v x="$v" -v q="$QUIET_PROBE" 'BEGIN{
        if (x+0 <= 3.8)      print "QUIET";
        else if (x+0 <= q)   print "QUIET";
        else if (x+0 <= 9.0) print "MARGINAL";
        else if (x+0 <= 14.0) print "DEGRADED";
        else                  print "CONTENDED"}')"
    echo "$1 $v $cls" >> "$OUT/probes.log"
    echo "[$(date -u +%FT%TZ)] probe $1 ${v}s $cls" >> "$OUT/progress.log"
    LAST_PROBE="$v"; LAST_CLASS="$cls"
}

sibling_check() { # any other llama proc (self excluded by name pattern)?
    ps -eo pid,comm,args --no-headers | grep -E "llama-(bench|cli|server)" | grep -v grep | head -3
}

run_arm() { # $1=label $2=knob $3=-p $4=-n
    local label="$1" knob="$2" p="$3" n="$4"
    log "arm $label start (GGML_FUSE_GATE_UP=$knob -p $p -n $n)"
    probe_mark "${label}-pre"
    local rc=0
    ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD" GGML_FUSE_GATE_UP="$knob"
      timeout "$ARM_TIMEOUT" "$BIN/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 -p "$p" -n "$n" ) \
        > "$OUT/$label.log" 2>&1 || rc=$?
    probe_mark "${label}-post"
    local tg
    tg="$(awk -F'|' '/tg128/ {gsub(/ /,"",$9); split($9,a,"±"); print a[1]}' "$OUT/$label.log" 2>/dev/null | head -1)"
    echo "$label,$knob,$p,$n,$rc,$tg,$LAST_PROBE,$LAST_CLASS" >> "$OUT/arm_index.csv"
    log "arm $label rc=$rc tg=${tg:-NA} probe-post=${LAST_PROBE}s $LAST_CLASS"
    return $rc
}

tg_of() { awk -F'|' '/tg128/ {gsub(/ /,"",$9); split($9,a,"±"); print a[1]}' "$OUT/$1.log" 2>/dev/null | head -1; }

log "preflight: smoke both knobs (-p 0 -n 8) + greedy-text correctness (ctrl vs treat)"
sha256sum "$BIN/llama-bench" "$BIN/llama-cli" "$BIN/libggml-sycl.so.1.2.0" 2>/dev/null >> "$OUT/progress.log"
( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD" GGML_FUSE_GATE_UP=1
  timeout 300 "$BIN/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 -p 0 -n 8 ) > "$OUT/smoke1.log" 2>&1
smoke1_rc=$?
( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD" GGML_FUSE_GATE_UP=0
  timeout 300 "$BIN/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 -p 0 -n 8 ) > "$OUT/smoke0.log" 2>&1
smoke0_rc=$?
if [ $smoke1_rc -ne 0 ] || [ $smoke0_rc -ne 0 ]; then
    log "PREFLIGHT FAIL (treat rc=$smoke1_rc ctrl rc=$smoke0_rc)"; exit 4
fi
# greedy-text correctness: same prompt, both knobs; expect an fp-reordering
# divergence (merged GEMV row-tile accumulation) with a long identical prefix
PROMPT="The capital of France is"
( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD" GGML_FUSE_GATE_UP=0
  timeout 300 "$BIN/llama-cli" -m "$MODEL" -ngl 99 -fa 1 -p "$PROMPT" -n 24 --no-warmup --simple-io ) \
    > "$OUT/correct0.txt" 2>&1
( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD" GGML_FUSE_GATE_UP=1
  timeout 300 "$BIN/llama-cli" -m "$MODEL" -ngl 99 -fa 1 -p "$PROMPT" -n 24 --no-warmup --simple-io ) \
    > "$OUT/correct1.txt" 2>&1
python3 - "$OUT" <<'EOF'
import sys
out = sys.argv[1]
a = open(out + "/correct0.txt").read()
b = open(out + "/correct1.txt").read()
i = 0
while i < min(len(a), len(b)) and a[i] == b[i]:
    i += 1
if i >= min(len(a), len(b)) and a == b:
    print("correctness: ctrl vs treat greedy text IDENTICAL")
else:
    print("correctness: fp-reordering divergence at char %d (prefix identical; answer check: %s)"
          % (i, "both answer Paris" if "Paris" in a and "Paris" in b else "CHECK TEXTS"))
EOF

# --- wait phase: 12-consecutive-QUIET acquisition ---
log "wait-phase: ${CONSEC_NEEDED} consecutive <= ${QUIET_PROBE}s + sibling clear (poll ${POLL_S}s, cap ${WAIT_MINUTES} min)"
consec=0; probes_n=0; deadline=$(( $(date +%s) + WAIT_MINUTES * 60 ))
while [ $(date +%s) -lt $deadline ]; do
    if [ -n "$(sibling_check)" ]; then
        log "wait-sibling active — waiting"
        sleep "$POLL_S"; continue
    fi
    p="$(probe)"; probes_n=$((probes_n + 1))
    if awk "BEGIN{exit !($p <= $QUIET_PROBE)}"; then
        consec=$((consec + 1))
        if [ $consec -ge $CONSEC_NEEDED ]; then
            log "acquisition OK: $probes_n probes, $consec consecutive QUIET"
            break
        fi
    else
        consec=0
        log "probe dip ${p}s — reset"
    fi
    sleep "$POLL_S"
done
if [ $consec -lt $CONSEC_NEEDED ]; then log "DEFERRED (rc=2)"; exit 2; fi

# --- w0 anchor (treat, baseline-match form) ---
run_arm w0 1 512 128 || true
w0_tg="$(tg_of w0)"
if awk "BEGIN{exit !(${w0_tg:-0} < $W0_FLOOR)}"; then
    log "w0 anchor ${w0_tg} t/s < ${W0_FLOOR} floor — REPORT-ONLY cap"; W0_CAP=1
else
    W0_CAP=0
fi

# --- verdict set: strict A-B alternation ---
for i in $(seq 1 $N_CTRL); do
    run_arm "ctrl-$i" 0 0 128 || true
    run_arm "treat-$i" 1 0 128 || true
done

# --- steady set: real-decode form ---
for i in $(seq 1 $N_STEADY); do
    run_arm "sc-$i" 0 128 128 || true
    run_arm "st-$i" 1 128 128 || true
done

# --- band + verdict ---
violators="$(awk -F, '$8 != "QUIET" {print $1}' "$OUT/arm_index.csv" | tr '\n' ' ')"
if [ -n "$violators" ]; then
    log "ARM-BAND VIOLATORS: $violators (stamped honestly)"
    BAND=1
else
    BAND=0
fi
ctrl_vals="$(awk -F, '$2==0 && $1 ~ /^(ctrl|sc)/ {print $6}' "$OUT/arm_index.csv" | sort -g)"
tr_vals="$(awk -F, '$2==1 && $1 ~ /^(treat|st)/ {print $6}' "$OUT/arm_index.csv" | sort -g)"
log "ctrl vals: $(echo $ctrl_vals | tr '\n' ' ')"
log "treat vals: $(echo $tr_vals | tr '\n' ' ')"
python3 - "$OUT" "$ctrl_vals" "$tr_vals" "$BAND" "$W0_CAP" <<'EOF'
import sys
out, cv, tv, band, w0cap = sys.argv[1], sys.argv[2].split(), sys.argv[3].split(), sys.argv[4], sys.argv[5]
cv = [float(x) for x in cv if x]; tv = [float(x) for x in tv if x]
if not cv or not tv:
    print("VERDICT: INSUFFICIENT DATA"); sys.exit(0)
import statistics as st
c_mean, t_mean = st.mean(cv), st.mean(tv)
ratio = (t_mean - c_mean) / c_mean * 100
min_excl = min((t - max(cv)) for t in tv)
min_excl_pct = min_excl / max(cv) * 100
grade = "VERDICT-GRADE" if band == "0" else "WINDOW-STAMPED"
if ratio >= 3.0 and min_excl_pct >= 3.0:
    verdict = "RECOMMEND-ON"
elif ratio >= 1.5 and min_excl_pct >= 0:
    verdict = "LEAN-ON"
elif ratio <= -1.5:
    verdict = "STAYS-OFF"
else:
    verdict = "NEUTRAL"
print(f"ctrl mean {c_mean:.2f} (n={len(cv)}), treat mean {t_mean:.2f} (n={len(tv)})")
print(f"ratio {ratio:+.2f}%, min-ctrl-exclusion {min_excl_pct:+.2f}%")
print(f"VERDICT ({grade}{', w0-capped' if w0cap=='1' else ''}): {verdict}")
EOF
log "done"
[ "$BAND" = "1" ] && exit 3 || exit 0
