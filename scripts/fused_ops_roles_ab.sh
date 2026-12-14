#!/usr/bin/env bash
# fused/latency-roles: per-role attribution A/B — three arms, strict alternation:
#   c = ctrl (STREAM_GEMV=0 SSM_BA_FUSED=0)
#   s = stream-only (1,0)  — the hc_up DMMV-inversion fix alone
#   b = ba-only (0,1)      — the GDN beta/alpha merge alone
# Verdict set form (-p 0 -n 128), 5 reps each, probe pre/post every arm,
# QUIET<=6.2s; sibling wait before each arm (multi-lane coexistence).
set -uo pipefail
TREE="${TREE:-$HOME/llama.cpp_mainline}"
BIN="${BIN:-$TREE/build-sycl/bin}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
OUT="${OUT:-$HOME/arc-infer-fused-ops/ab-roles}"
QUIET_PROBE="${QUIET_PROBE:-6.2}"
ARM_TIMEOUT="${ARM_TIMEOUT:-600}"
N_REPS=5
ONEAPI_LD="/opt/intel/oneapi/2026.1/lib"

mkdir -p "$OUT"
: > "$OUT/probes.log"
: > "$OUT/arm_index.csv"
: > "$OUT/progress.log"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
probe_mark() {
    local v; v="$(probe)"
    local cls
    cls="$(awk -v x="$v" -v q="$QUIET_PROBE" 'BEGIN{
        if (x+0 <= q) print "QUIET"; else if (x+0 <= 9.0) print "MARGINAL";
        else if (x+0 <= 14.0) print "DEGRADED"; else print "CONTENDED"}')"
    echo "$1 $v $cls" >> "$OUT/probes.log"
    echo "[$(date -u +%FT%TZ)] probe $1 ${v}s $cls" >> "$OUT/progress.log"
    LAST_PROBE="$v"; LAST_CLASS="$cls"
}
sibling_check() {
    ps -eo pid,comm,args --no-headers | grep -E "llama-(bench|cli|server|perplexity)|cc1plus|clang -cc1|icpx" | grep -v grep | head -3
}
wait_sibling() {
    local swait=0 cap="${1:-600}" sb
    while true; do
        sb="$(sibling_check)"
        [ -z "$sb" ] && return 0
        [ "$swait" -ge "$cap" ] && { log "sibling wait cap hit"; return 1; }
        sleep 20; swait=$((swait + 20))
    done
}

run_arm() { # $1=label $2=ks $3=kba
    local label="$1" ks="$2" kba="$3"
    wait_sibling 600 || true
    log "arm $label start (STREAM_GEMV=$ks SSM_BA_FUSED=$kba -p 0 -n 128)"
    probe_mark "${label}-pre"
    local rc=0
    ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD" GGML_SYCL_STREAM_GEMV="$ks" GGML_SSM_BA_FUSED="$kba"
      timeout "$ARM_TIMEOUT" "$BIN/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 -p 0 -n 128 ) \
        > "$OUT/$label.log" 2>&1 || rc=$?
    probe_mark "${label}-post"
    local tg
    tg="$(awk -F'|' '/tg128/ {gsub(/ /,"",$9); split($9,a,"±"); print a[1]}' "$OUT/$label.log" 2>/dev/null | head -1)"
    echo "$label,$ks,$kba,$rc,$tg,$LAST_PROBE,$LAST_CLASS" >> "$OUT/arm_index.csv"
    log "arm $label rc=$rc tg=${tg:-NA} probe-post=${LAST_PROBE}s $LAST_CLASS"
}

log "per-role attribution A/B start (${N_REPS} reps × 3 arms, strict c-s-b alternation)"
for i in $(seq 1 $N_REPS); do
    run_arm "c-$i" 0 0 || true
    run_arm "s-$i" 1 0 || true
    run_arm "b-$i" 0 1 || true
done
log "done"