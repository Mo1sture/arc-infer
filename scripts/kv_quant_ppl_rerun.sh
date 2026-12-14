#!/usr/bin/env bash
# kv_quant_ppl_rerun.sh — PPL re-run (first pass hit transient VRAM-release lag on all
# three tiers: "unable to allocate SYCL0 buffer" right after the previous llama process
# exited). Fix: 45s spacing after each process exit + correct rc capture.
# Protocol: wiki.test.raw (sha 173c87a5…) -c 512 -b 512 --chunks -1 (full test set),
# -fa 1 (serving form), frozen snapshot, per tier f16/q8_0/q4_0.
set -uo pipefail
BIN="${BIN:-$HOME/arc-infer-kv/bin-snapshot}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
WIKI="${WIKI:-$HOME/llama.cpp_mainline/wikitext-2-raw/wiki.test.raw}"
OUT="${OUT:-$HOME/arc-infer-kv/OUT-1}"
QUIET_PROBE="${QUIET_PROBE:-6.2}"
mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/ppl_rerun.log"; }
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
classify() {
    awk -v v="$1" 'BEGIN{
        if (v+0 <= 6.2)       print "QUIET";
        else if (v+0 <= 8.7)  print "MARGINAL";
        else if (v+0 <= 13.0) print "DEGRADED";
        else                  print "CONTENDED";
    }'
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
for tier in f16 q8_0 q4_0; do
    sleep 90   # VRAM release lag guard (observed: loads fail ~5-60s after prior exit)
    pre="$(probe)"
    log "PPL $tier start probe-pre=${pre}s class=$(classify "$pre")"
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
log "PPL RERUN COMPLETE"
echo 0 > "$OUT/ppl_rerun.done"