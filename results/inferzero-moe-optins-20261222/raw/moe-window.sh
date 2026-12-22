#!/bin/bash
# MOE-OPTINS test window — inferzero release 2026.12.22.03 (dfb39b94), #124 requested battery.
# Protocol (rizagp comment 7932620881, 2026-12-22T01:09:40Z): Qwen4 35B-A3B fast mode,
#   runz --tokens-file kit-prompt --n 128, order as-is / ARC_MOE_PLAN=qin=1 / ARC_MOE_GU_SWQ=1 / both,
#   then the same four again (8 tg lines). Plus the B-series add-on: ARC_QSA_SLM unset vs =1 after a
#   32K+ prompt (--prof-gen qsa_select + tg lines). Serving down for the window; restarted on
#   .04/--ctx 262144 at the end via restart256.sh. Every run bracketed by the thread's quiet probe.
set -u
W=~/inferzero-moe-test-20261222
T=~/inferzero-xunpack-20261221/inferzero-2026.12.21.04-fc1d1a84-linux-x64
M=~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
PIDF=~/arc-infer-serving/inferzero-server.pid
ENG=$W/eng/bin/runz
PROMPT=$W/kit/bench/prompts/qwen-prose-3584.ids.txt
PTXT=~/arc-infer-serving/prefill-tuning-20261221/probe-text.txt
SLICE=$W/qsa-slice-36k.txt
OUT=$W/window.log
CLSF=$W/window-classes.txt

TS() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
sibs() { ps -eo pid,args --no-headers | grep -E '[n]inja|[c]c1plus|[q]uantize|[k]nob_ab|[f]ep2|[p]arse_fa|[d]ockerd|[m]embw_probe' | head -6 | tr '\n' ';'; }
log() { echo "$1" | tee -a "$OUT"; }

: > "$OUT"; : > "$CLSF"
tail -c +50001 $PTXT | head -c 115000 > $SLICE

log "=== MOE-OPTINS WINDOW BEGIN $(TS) ==="
log "release: 2026.12.22.03 (dfb39b94); tarball sha256:"; sed 's/^/    /' $W/tarball-sha256.txt | tee -a "$OUT"
log "tree pins:"; head -2 $W/eng/PREBUILT.txt 2>/dev/null | sed 's/^/    /' | tee -a "$OUT"; head -2 $W/kit/KIT.txt 2>/dev/null | sed 's/^/    /' | tee -a "$OUT"
log "probe: head -c 1G /dev/urandom | sha256sum; QUIET <= 6.2 s; sibling pattern per the xunpack window"
log "qsa slice: $(wc -c < $SLICE) bytes of real text (~36K tokens)"

# --- stop serving (planned window; action-log announced) ---
OLD=$(cat $PIDF 2>/dev/null)
log "stopping serving pid=$OLD"
if [ -n "$OLD" ]; then
  kill $OLD 2>/dev/null
  for i in $(seq 1 30); do kill -0 $OLD 2>/dev/null || break; sleep 1; done
  kill -0 $OLD 2>/dev/null && { kill -9 $OLD; sleep 3; }
fi
sleep 5
log "serving state after stop: $(curl -s -m 2 http://127.0.0.1:8080/health 2>/dev/null || echo down)"

run() { # $1=label $2=env-prefix (may include -u flags) ; rest = runz args
  local label=$1 envpre=$2; shift 2
  local pre post rc
  pre=$(probe)
  echo "$(TS) PRE $label probe=$pre sibling=[$(sibs)]" >> $CLSF
  log "--- RUN $label env=[$envpre] cmd: runz $(basename $M) $* ---"
  ( cd $W/eng && timeout 1500 env $envpre $ENG $M "$@" ) > $W/run-$label.log 2>&1
  rc=$?
  post=$(probe)
  echo "$(TS) POST $label rc=$rc probe=$post sibling=[$(sibs)]" >> $CLSF
  log "rc=$rc (full output: run-$label.log)"
  grep -aE "generation|tg[0-9]|tok/s|t/s|qsa_select|did not build|ARC_MOE_PLAN|first step|without it|expert cache|RAM tier|cache filled|loaded in|switches set|ERROR|error" $W/run-$label.log 2>/dev/null | head -14 | sed 's/^/    /' | tee -a "$OUT"
}

# --- main battery: requested order, twice ---
U="-u ARC_MOE_PLAN -u ARC_MOE_GU_SWQ -u ARC_QSA_SLM"
for pass in 1 2; do
  run "m${pass}a-asis" "$U ARC_FN_PRECISE=0" --tokens-file $PROMPT --n 128
  run "m${pass}b-qin"  "$U ARC_FN_PRECISE=0 ARC_MOE_PLAN=qin=1" --tokens-file $PROMPT --n 128
  run "m${pass}c-swq"  "$U ARC_FN_PRECISE=0 ARC_MOE_GU_SWQ=1" --tokens-file $PROMPT --n 128
  run "m${pass}d-both" "$U ARC_FN_PRECISE=0 ARC_MOE_PLAN=qin=1 ARC_MOE_GU_SWQ=1" --tokens-file $PROMPT --n 128
done

# --- QSA_SLM add-on: unset vs =1, 36K real-text prompt, --prof-gen; 2 each (first carries the =1 JIT, labeled) ---
run "q0-qsa-unset-1" "$U ARC_FN_PRECISE=0" --text-file $SLICE --n 128 --prof-gen
run "q1-qsa-unset-2" "$U ARC_FN_PRECISE=0" --text-file $SLICE --n 128 --prof-gen
run "q2-qsa-slm1-1"  "$U ARC_FN_PRECISE=0 ARC_QSA_SLM=1" --text-file $SLICE --n 128 --prof-gen
run "q3-qsa-slm1-2"  "$U ARC_FN_PRECISE=0 ARC_QSA_SLM=1" --text-file $SLICE --n 128 --prof-gen

log "=== battery done $(TS) — restarting serving (.04 tree, --ctx 262144) ==="
bash ~/arc-infer-serving/prefill-tuning-20261221/restart256.sh 2>&1 | tail -14 | tee -a "$OUT"
log "=== MOE-OPTINS WINDOW END $(TS) ==="
