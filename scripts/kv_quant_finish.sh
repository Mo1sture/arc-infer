#!/usr/bin/env bash
# kv_quant_finish.sh — finish phase: (1) PPL re-run (first pass hit transient VRAM-release
# lag on all three tiers), (2) 96k depth triple re-run under the CURRENT sibling
# (sha256 /dev/zero nice-0 hog, pid 273690, since 01:43) for a fair f16/q8_0/q4_0 ratio —
# the pre-hog 96k f16 (43.64) / q8_0 (43.67) ran under a nice-19 build sibling, while both
# q4_0 attempts (26.42, 34.03) ran under the hog; mixing siblings across the triple is not
# a fair comparison. r2 rows append last and REPLACE per the parser's last-row-wins rule.
set -uo pipefail
BIN="${BIN:-$HOME/arc-infer-kv/bin-snapshot}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
WIKI="${WIKI:-$HOME/llama.cpp_mainline/wikitext-2-raw/wiki.test.raw}"
OUT="${OUT:-$HOME/arc-infer-kv/OUT-1}"
mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/finish.log"; }
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
classify() {
    awk -v v="$1" 'BEGIN{
        if (v+0 <= 6.2)       print "QUIET";
        else if (v+0 <= 8.7)  print "MARGINAL";
        else if (v+0 <= 13.0) print "DEGRADED";
        else                  print "CONTENDED";
    }'
}
sibling_check() {
    local procs
    procs="$(ps aux | grep -E "[l]lama-|[n]gram|[s]pec|[w]4|[f]ep2|[k]nob|[s]parse_fa|[i]nt2|[q]uantize|[n]inja|[c]c1plus|[c]make --build|[s]ha256" 2>/dev/null | grep -v grep | grep -v "arc-infer-kv\|kv_quant" | head -2)"
    if [ -n "$procs" ]; then echo "yes($(echo "$procs" | head -1 | awk '{print $2}' | tr -d '\n'))"; else echo "no"; fi
}
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
ONEAPI_LD="${LD_LIBRARY_PATH:-}"
kv_args() {
    case "$1" in
        f16)  echo "-ctk f16 -ctv f16" ;;
        q8_0) echo "-ctk q8_0 -ctv q8_0" ;;
        q4_0) echo "-ctk q4_0 -ctv q4_0" ;;
    esac
}

# --- (1) PPL re-run (90s VRAM-release spacing) ---
for tier in f16 q8_0 q4_0; do
    sleep 90
    pre="$(probe)"
    log "PPL $tier start probe-pre=${pre}s class=$(classify "$pre") sibling=[$(sibling_check)]"
    ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD"
      timeout 1500 "$BIN/llama-perplexity" -m "$MODEL" -f "$WIKI" \
          -c 512 -b 512 --chunks -1 --ppl-output-type 0 --no-warmup \
          -ngl 99 -fa 1 $(kv_args "$tier") ) > "$OUT/ppl-$tier.log" 2>&1
    rc=$?
    post="$(probe)"
    final="$(grep -oE 'Final estimate: PPL = [0-9.]+ \+/- [0-9.eE+-]+' "$OUT/ppl-$tier.log" 2>/dev/null | head -1)"
    nchunk="$(grep -cE '^\[[0-9]+\][0-9.]+,' "$OUT/ppl-$tier.log" 2>/dev/null)"
    log "PPL $tier end rc=$rc probe-post=${post}s class=$(classify "$post") chunks=$nchunk ${final:-NO-LINE}"
done

# --- (2) 96k depth triple re-run under the current (hog) sibling ---
for tier in f16 q8_0 q4_0; do
    sib="$(sibling_check)"
    pre="$(probe)"
    log "ARM d98304-${tier}-r2 start probe-pre=${pre}s sibling=$sib"
    t0=$(date +%s)
    ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD"
      timeout 900 "$BIN/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 $(kv_args "$tier") -p 98304 -n 128 ) > "$OUT/d98304-${tier}-r2.log" 2>&1
    rc=$?
    t1=$(date +%s)
    post="$(probe)"
    tg="$(grep -oE 'tg128[ ]*\|[ ]*[0-9]+\.?[0-9]*' "$OUT/d98304-${tier}-r2.log" 2>/dev/null | head -1 | grep -oE '[0-9]+\.?[0-9]*$')"
    pp="$(grep -oE 'pp98304[ ]*\|[ ]*[0-9]+\.?[0-9]*' "$OUT/d98304-${tier}-r2.log" 2>/dev/null | head -1 | grep -oE '[0-9]+\.?[0-9]*$')"
    echo "d98304-${tier}-r2,$tier,depth,$rc,$((t1 - t0)),$pre,$post,$(classify "$pre"),$(classify "$post"),$sib/$sib,no/no,${tg:-NONE},${pp:-NONE}" >> "$OUT/arm_index.csv"
    log "ARM d98304-${tier}-r2 end rc=$rc tg128=${tg:-NONE} probe-post=${post}s class=$(classify "$post") sibling=$sib"
done
log "FINISH COMPLETE"
echo 0 > "$OUT/finish.done"