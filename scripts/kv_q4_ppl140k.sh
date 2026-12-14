#!/usr/bin/env bash
# kv_q4_ppl140k.sh — phase F of the kv-q4 campaign (PPL 140k window, f16 + q4_0):
# the serving-tier quality bracket ends. Standalone because the resumed
# kv_q4_resume.sh carried a line-273 quote typo (phases A-E ran clean; the
# parse error kills the script at the phase-F loop). Same gates/stamps.
set -uo pipefail

TREE="$HOME/llama.cpp_mainline"
BIN="$HOME/arc-infer-kv-q4/bin-snapshot"
MODEL="$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
WIKI="$TREE/wikitext-2-raw/wiki.test.raw"
OUT="$HOME/arc-infer-kv-q4/OUT-1"
ARM_TIMEOUT_PPL="2400"

mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
classify() {
    awk -v v="$1" 'BEGIN{
        if (v+0 <= 6.2)       print "QUIET";
        else if (v+0 <= 8.7)  print "MARGINAL";
        else if (v+0 <= 13.0) print "DEGRADED";
        else                  print "CONTENDED";
    }'
}
kv_args() {
    case "$1" in
        f16)  echo "-ctk f16 -ctv f16" ;;
        q4_0) echo "-ctk q4_0 -ctv q4_0" ;;
    esac
}
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
ONEAPI_LD="${LD_LIBRARY_PATH:-}"

for tier in f16 q4_0; do
    sleep 90
    lf="$OUT/ppl140k-$tier.log"
    pre="$(probe)"
    echo "[$(date -u +%FT%TZ)] PPL140K $tier start probe-pre=${pre}s class=$(classify "$pre")" >> "$OUT/probes.log"
    log "PPL140K $tier start probe-pre=${pre}s class=$(classify "$pre")"
    ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD"
      timeout "$ARM_TIMEOUT_PPL" "$BIN/llama-perplexity" -m "$MODEL" -f "$WIKI" \
          -c 143360 -b 512 --chunks -1 --ppl-output-type 0 --no-warmup \
          -ngl 99 -fa 1 $(kv_args "$tier") ) > "$lf" 2>&1
    rc=$?
    post="$(probe)"
    final="$(grep -oE 'Final estimate: PPL = [0-9.]+ \+/- [0-9.eE+-]+' "$lf" 2>/dev/null | head -1)"
    nchunk="$(grep -cE '^\[[0-9]+\][0-9.]+,' "$lf" 2>/dev/null)"
    echo "[$(date -u +%FT%TZ)] PPL140K $tier end rc=$rc probe-post=${post}s class=$(classify "$post") chunks=$nchunk ${final:-NO-LINE}" >> "$OUT/probes.log"
    log "PPL140K $tier end rc=$rc probe-post=${post}s class=$(classify "$post") chunks=$nchunk ${final:-NO-LINE}"
done
log "PPL140K PHASE COMPLETE"