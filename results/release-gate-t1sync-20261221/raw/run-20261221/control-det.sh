#!/usr/bin/env bash
# control-det.sh — Gate B class-boundary control (results/release-gate-t1sync-20261221).
# Purpose: the W-B Gate B cells (ppl_sample.txt @ 4k/286k) DIVERGED (the recorded
# knife-edge/lottery-ticket signature: identical prefix + single-token cascade).
# This control runs the SAME instrument + geometry as the divergent B1 cell
# (eval_harness determinism, np1 x 4k, n_predict=64, repeats=3, seed=1234,
# cache_prompt=false) but with the build_prompt/rate-arm IDENTITY-CLASS fixture
# (the BASE_TEXT the W-A census arms + the prior determinism records used),
# length-matched to ~the ppl_sample prompt. n=3 FRESH-server sessions.
# If token-identical => the divergence is FIXTURE/prompt-regime-specific (the
# ppl_sample PPL regime is knife-edge), NOT a blanket build/engine non-determinism.
# Usage: control-det.sh <OUT-dir> <window-label>
set -u
OUT="$1"; WLABEL="${2:-W-BCTRL}"
MODEL=~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
BIN=~/llama.cpp_mainline/build-sycl/bin
HARNESS="$OUT/eval_harness.py"
QUIET=6.2; MARG=12.0; ARM_TIMEOUT=900
mkdir -p "$OUT"; LOG="$OUT/progress.log"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
classify() { case "${1:-}" in ''|*[!0-9.]*) echo DEGRADED;; *) awk -v v="$1" -v q="$QUIET" -v m="$MARG" 'BEGIN{v+=0; if(v<=q+0)print "QUIET"; else if(v<=m+0)print "MARGINAL"; else print "DEGRADED"}';; esac; }
PMARK=""
pmark() { local v c; v="$(probe)"; c="$(classify "$v")"; echo "$(date -u +%FT%TZ) $1 ${v:-NA} $c" >> "$OUT/probes.log"; PMARK="${v:-NA}:$c"; }
sibling_stamp() { local s; s=$(ps -eo pid,args --no-headers 2>/dev/null | grep -E "[l]lama-server|[l]lama-bench|[n]inja|[q]emu|[d]ocker run|[w]ine" | grep -v grep | head -6 | sed 's/  */ /g' | tr '\n' ';'); echo "$(date -u +%FT%TZ) $1: ${s:-NONE}" >> "$OUT/sibling_stamps.log"; }
gpu_free_check() { local i; for i in $(seq 1 "$1"); do sudo -n fuser /dev/dri/renderD128 >/dev/null 2>&1 || return 0; sleep 5; done; return 1; }
LAST_PIDFILE=""
stop_pid() { local pid; pid="$(cat "$1" 2>/dev/null)"; [ -n "$pid" ] || return 0; kill "$pid" 2>/dev/null || true; for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || return 0; sleep 1; done; kill -9 "$pid" 2>/dev/null || true; }
wait_health() { local port="$1" t="${2:-600}" pidf="$3" logf="$4" i=0; while [ "$i" -lt "$t" ]; do curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$port/health" 2>/dev/null | grep -q 200 && return 0; local pid; pid="$(cat "$pidf" 2>/dev/null)"; [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null && return 1; sleep 2; i=$((i+2)); done; return 1; }
on_exit() { local rc=$?; if pgrep -f "[l]lama-server" >/dev/null 2>&1; then log "EXIT-TRAP: stray llama-server — killing (measurement strays only; user-facing serving managed by the lane)"; for P in $(pgrep -f "[l]lama-server"); do kill "$P" 2>/dev/null || true; done; sleep 5; fi; log "CONTROL $WLABEL EXIT rc=$rc"; }
trap on_exit EXIT

# build_prompt fixture (BASE_TEXT identity-class, ~1839 tokens length-matched to ppl_sample)
BASE_TEXT='Speculative decoding accelerates inference by drafting several candidate tokens with a small draft model and verifying them in parallel with the target model. The verification step runs one forward pass over the whole draft batch, so the cost of verifying k draft tokens is close to the cost of verifying one. Acceptance depends on how often the draft tokens agree with the target model distribution; temperature zero makes the target distribution deterministic. Sparse attention reduces the memory traffic of the attention step by gathering only the key-value rows that the indexer selects, instead of streaming the whole cache. '
FIX="$OUT/build_prompt_fixture.txt"
python3 -c "base='''$BASE_TEXT'''; reps=18; print((base*reps)[:$((1839*578))].strip())" > "$FIX"
log "control fixture built: $FIX ($(wc -c < "$FIX") chars, ~1839 tok target)"

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

# stack stamp
{ echo "=== gate-b-control stack stamp $WLABEL $(date -u +%FT%TZ) ==="
  echo "fixture=build_prompt identity-class (BASE_TEXT), length-matched ~1839 tok"
  echo "fixture_sha=$(sha256sum "$FIX" | cut -c1-16)"
  sha256sum "$BIN/llama-server" "$BIN"/libggml-sycl.so* 2>/dev/null | sort -u -k1,1
  echo "kernel=$(uname -r)"; } > "$OUT/stack.txt" 2>&1

log "=== control acquisition (2 consec QUIET, deadline 12min) ==="
ACQ_START=$(date +%s); CONSEC=0; ACQ_DONE=0
echo "acquisition start $(date -u +%FT%TZ) window=$WLABEL" >> "$OUT/window_class.txt"
while [ $(( ($(date +%s) - ACQ_START) / 60 )) -lt 12 ]; do
  sibling_stamp acq; v="$(probe)"; c="$(classify "$v")"
  echo "$(date -u +%FT%TZ) acq probe ${v:-NA} $c consec=$CONSEC" >> "$OUT/window_class.txt"
  if [ "$c" = "QUIET" ]; then CONSEC=$((CONSEC+1)); else CONSEC=0; fi
  [ "$CONSEC" -ge 2 ] && { ACQ_DONE=1; break; }
  sleep 25
done
[ "$ACQ_DONE" = 1 ] && log "QUIET acquired" || log "deadline — best-available (honest stamp)"

echo "session,cell,geometry,rc_load,probe_pre,probe_post,tokens_sha_per_run" > "$OUT/arm_index.csv"
for S in 1 2 3; do
  AD="$OUT/B1ctrl-s$S-$(date +%s)"; mkdir -p "$AD"; PIDF="$AD/last.pid"
  sibling_stamp "s$S-pre"
  pmark "s$S-pre"
  log "CONTROL SESSION s$S (np1 x 4k, build_prompt fixture)"
  env GGML_SYCL_SPARSE_FA_DEBUG=0 GGML_SYCL_FEP2=0 "$BIN/llama-server" -m "$MODEL" -ngl 99 -fa on -c 4096 -np 1 --port 8207 --host 127.0.0.1 --no-webui > "$AD/server.log" 2>&1 < /dev/null &
  echo $! > "$PIDF"; LAST_PIDFILE="$PIDF"; sleep 3
  wait_health 8207 600 "$PIDF" "$AD/server.log"; LRC=$?
  if [ "$LRC" != 0 ]; then log "SESSION s$S LOAD-FAIL rc=$LRC"; fi
  python3 "$HARNESS" determinism --url "http://127.0.0.1:8207" --prompt-file "$FIX" --n-predict 64 --repeats 3 --seed 1234 --timeout 600 --out "$AD/det.json" > "$AD/det_stdout.txt" 2>&1
  stop_pid "$PIDF"
  pmark "s$S-post"
  SHAS="$(python3 -c "import json;r=json.load(open('$AD/det.json'));runs=[c for c in r.get('checks',[]) if c['name']=='runs'][0]['numbers']['runs'];print(','.join((run.get('tokens_sha') or 'NA')[:16] for run in runs))" 2>/dev/null)"
  echo "B1ctrl-s$S,B1ctrl-s$S,ctx4096-kvdefault,$LRC,${PMARK},$SHAS" >> "$OUT/arm_index.csv"
  log "CONTROL SESSION s$S DONE rc=$LRC shas=[$SHAS]"
done
log "control COMPLETE"
exit 0