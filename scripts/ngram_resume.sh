#!/usr/bin/env bash
# ngram_resume.sh — single-arm resume for the ngram-spec campaign (p1-def-2:
# PID-resolve race orphaned the server; re-run with a 2s settle + retry on the
# cmdline check). Same protocol as ngram_spec_ab.sh run_arm: probe pre/post,
# one server instance, REPS=3 generations (n_predict=128, temp=0, seed=1234,
# cache_prompt=false), explicit-PID stop, arm_index.csv append.
set -uo pipefail
TREE="$HOME/llama.cpp_mainline"
BIN="$TREE/build-sycl/bin"
MODEL="$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
OUT="$HOME/arc-infer-ngram/ab"
PORT=8097
LABEL="p1-def-2"; WL="p1"; CFG="def"
SPEC_FLAGS="--spec-type ngram-mod"
PROMPT="Explain in detail how speculative decoding works in LLM inference servers, including draft models, verification, and acceptance. Be thorough and use examples."
N_PREDICT=128; REPS=3; GEN_TIMEOUT=300
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }

pre="$(probe)"; echo "[$(date -u +%FT%TZ)] $LABEL-pre(resume): ${pre}s" >> "$OUT/probes.log"
log "ARM $LABEL ($WL/$CFG: $SPEC_FLAGS) start probe-pre=${pre}s (resume)"
slog="$OUT/server-$LABEL.log"; pidf="$OUT/$LABEL.pid"; pidf_raw="$OUT/$LABEL.pid.raw"
t0=$(date +%s)
( export LD_LIBRARY_PATH="$BIN:/opt/intel/oneapi/2026.1/lib"
  cd "$TREE"
  # shellcheck disable=SC2086
  setsid nohup "$BIN/llama-server" -m "$MODEL" --jinja -ngl 99 --ctx-size 4096 \
    --host 127.0.0.1 --port "$PORT" -fa on --cache-type-k f16 --cache-type-v f16 -np 1 \
    $SPEC_FLAGS > "$slog" 2>&1 < /dev/null & echo $! > "$pidf_raw" )
rp=""; i=0
while [ "$i" -lt 10 ]; do
    sleep 2; i=$((i+2))
    raw="$(cat "$pidf_raw" 2>/dev/null)"
    if [ -n "$raw" ] && tr '\0' ' ' < "/proc/$raw/cmdline" 2>/dev/null | grep -q llama-server; then rp="$raw"; break; fi
    rp="$(ps -eo pid=,args= | grep "[l]lama-server" | grep -F "$(basename "$MODEL")" | awk '{print $1}' | head -1)"
    [ -n "$rp" ] && break
done
if [ -z "$rp" ]; then log "ARM $LABEL: PID resolve FAIL (resume)"; echo "$LABEL,$WL,$CFG,0,FAIL,pid,$pre,-,0" >> "$OUT/arm_index.csv"; exit 1; fi
echo "$rp" > "$pidf"; rm -f "$pidf_raw"
ok=0; i=0
while [ "$i" -lt 420 ]; do
    if curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q 200; then ok=1; break; fi
    kill -0 "$rp" 2>/dev/null || break
    sleep 2; i=$((i+2))
done
if [ "$ok" != 1 ]; then log "ARM $LABEL: health FAIL (resume)"; kill "$rp" 2>/dev/null; echo "$LABEL,$WL,$CFG,0,FAIL,health,$pre,-,$(( $(date +%s) - t0 ))" >> "$OUT/arm_index.csv"; exit 1; fi
rc_last=0; rep=1
while [ "$rep" -le "$REPS" ]; do
    python3 -c 'import json,sys; print(json.dumps({"prompt": sys.argv[1], "n_predict": int(sys.argv[2]), "temperature": 0, "seed": 1234, "cache_prompt": False}))' "$PROMPT" "$N_PREDICT" \
        | curl -s --max-time "$GEN_TIMEOUT" -H 'Content-Type: application/json' --data-binary @- \
            "http://127.0.0.1:$PORT/completion" -o "$OUT/gen-$LABEL-$rep.json"
    rc_last=$?
    rep=$((rep+1))
done
t1=$(date +%s)
kill "$rp" 2>/dev/null
for _ in $(seq 1 10); do kill -0 "$rp" 2>/dev/null || break; sleep 1; done
kill -9 "$rp" 2>/dev/null
post="$(probe)"; echo "[$(date -u +%FT%TZ)] $LABEL-post(resume): ${post}s" >> "$OUT/probes.log"
log "ARM $LABEL done rc_last=$rc_last wall_s=$((t1-t0)) probe-post=${post}s (resume)"
echo "$LABEL,$WL,$CFG,$rc_last,ok,$pre,$post,$((t1-t0)),sibling=-/-" >> "$OUT/arm_index.csv"
