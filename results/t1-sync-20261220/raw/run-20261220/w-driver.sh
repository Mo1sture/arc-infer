#!/usr/bin/env bash
# w-driver.sh — one GPU measurement window for the T1-sync lane (2026-12-21).
# Usage: w-driver.sh <smoke|bench> <OUT-dir> <window-label> <bindir>
#   smoke: preflight + start <bindir>/llama-server (32-argv geometry) + /health
#          + bounded smoke completion + STOP + renderD128-free confirmation.
#          ALSO absorbs the first-use JIT (pre-reg §4.4) — run BEFORE bench.
#   bench: preflight + 6 runs: 3x (-p 512 -n 128 -r 3) [pp512+tg128 cells]
#          + 3x (-p 0 -n 128 -r 3) [tg-pure REPORT-ONLY class].
# SERVING-DOWN VARIANT: no stop/restart phases (serving is DOWN per user
# directive and STAYS down); exit trap verifies NO stray llama-server, never
# restarts. Rules of record: results/t1-sync-20261220/PRE-REGISTRATION.md.
# Exit: 0 ran; 2 DEFERRED; 3 standing band violation; 4 device-suspect.
set -u
MODE="$1"; OUT="$2"; WLABEL="$3"; BINDIR="$4"
MODEL=~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
QUIET=6.2
MARG=12.0
ARM_TIMEOUT=1200
ACQ_DEADLINE_MIN=12
SRVLOG_DIR="$OUT"
mkdir -p "$OUT"
LOG="$OUT/progress.log"

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }

probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }

classify() {
  case "${1:-}" in
    ''|*[!0-9.]*) echo DEGRADED ;;  # non-numeric/empty probe reading = DEGRADED, never laundered
    *) awk -v v="$1" -v q="$QUIET" -v m="$MARG" \
         'BEGIN{ v+=0; if (v<=q+0) print "QUIET"; else if (v<=m+0) print "MARGINAL"; else print "DEGRADED" }' ;;
  esac
}

PROBE_V=""
probe_mark() { # $1=label -> sets PROBE_V, appends probes.log
  local v c
  v="$(probe)"
  c="$(classify "$v")"
  echo "$(date -u +%FT%TZ) $1 ${v:-NA} $c" >> "$OUT/probes.log"
  PROBE_V="${v:-NA}"
}
pmark() { probe_mark "$1"; echo "${PROBE_V}:$(classify "$PROBE_V")"; }

sibling_stamp() {
  local s
  s=$(ps -eo pid,user,comm,args --no-headers 2>/dev/null \
      | grep -E "[d]ocker|[w]ine|[q]emu|[n]inja|[c]c1plus|[l]lama-bench|[l]lama-server|[l]lama-cli|[s]parse_fa|[k]nob_ab|[f]ep2|[c]hunk|[q]uantize|[i]matrix|[m]ake|[c]make|[i]cpx|[d]pct" \
      | grep -v grep | head -8 | sed 's/  */ /g' | tr '\n' ';')
  echo "$(date -u +%FT%TZ) $1: ${s:-NONE}" >> "$OUT/sibling_stamps.log"
  log "SIBLING[$1]: ${s:-NONE}"
}

gpu_free_check() { # returns 0 if renderD128 free
  local i
  for i in $(seq 1 "$1"); do
    sudo -n fuser /dev/dri/renderD128 >/dev/null 2>&1 || return 0
    sleep 5
  done
  return 1
}

on_exit() {
  local rc=$?
  # SERVING-DOWN variant: never restart; but verify no stray server from THIS window
  if pgrep -f "[l]lama-server" >/dev/null 2>&1; then
    log "EXIT-TRAP: stray llama-server present (NOT a serving deploy — this lane's smoke leak?):"
    pgrep -af "[l]lama-server" | cut -c1-90 | tee -a "$LOG"
    log "EXIT-TRAP: killing stray PIDs explicitly"
    for P in $(pgrep -f "[l]lama-server"); do kill "$P" 2>/dev/null || true; done
    sleep 5
    pgrep -f "[l]lama-server" >/dev/null 2>&1 && log "EXIT-TRAP: WARN stray survived (manual attention)" || log "EXIT-TRAP: stray cleared"
  fi
  log "WINDOW $WLABEL ($MODE) EXIT rc=$rc — serving end-state: DOWN (user directive)"
}
trap on_exit EXIT

# ---------------- [0] provenance stack stamp ----------------
log "=== window $WLABEL ($MODE) start (OUT=$OUT bindir=$BINDIR) ==="
{
  echo "=== t1-sync stack stamp $WLABEL $(date -u +%FT%TZ) ==="
  echo "--- kernel"; uname -r
  echo "--- model"; ls -la "$MODEL"; sha256sum "$MODEL" | cut -c1-16
  echo "--- arm binary provenance: $BINDIR"
  ls -la "$BINDIR/llama-bench" "$BINDIR/llama-server" 2>/dev/null
  sha256sum "$BINDIR/llama-bench" "$BINDIR/llama-server" "$BINDIR"/libggml-sycl.so* 2>/dev/null | sort -u -k1,1
  strings "$BINDIR/llama-bench" 2>/dev/null | grep -m1 "^build: " || echo "  (no embedded build stamp)"
  echo "--- host state"
  date -u; cat /proc/loadavg; free -m | sed -n 2p; df -h / | tail -1
} > "$OUT/stack.txt" 2>&1
log "stack.txt written"

# setvars ONCE (nounset guard); arms inherit identical env; RUNPATH gives per-build isolation.
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
{
  echo "--- ldd lib resolution (setvars sourced)"
  echo "-- bench:"; ldd "$BINDIR/llama-bench" 2>/dev/null | grep -E "ggml-sycl|ggml-base|not found" | head -4
  echo "-- server:"; ldd "$BINDIR/llama-server" 2>/dev/null | grep -E "ggml-sycl|ggml-base|not found" | head -4
} >> "$OUT/stack.txt" 2>&1

# ---------------- [1] GPU-free verification (serving already DOWN) ----------------
log "=== PHASE 1: renderD128-free verification (serving DOWN per directive) ==="
sibling_stamp pre-open
if sudo -n fuser /dev/dri/renderD128 >/dev/null 2>&1; then
  log "renderD128 HELD at window open — holders:"
  sudo -n fuser -v /dev/dri/renderD128 2>&1 | head -5 | tee -a "$LOG"
  if gpu_free_check 24; then log "renderD128 freed after wait"; else
    log "FATAL: renderD128 held >2min at open — device-busy abort rc=4"
    exit 4
  fi
else
  log "renderD128 free at open"
fi
echo "$(date -u +%FT%TZ) window-open renderD128 free (serving DOWN; no stop phase)" >> "$OUT/window_class.txt"

# ---------------- [2] window acquisition ----------------
log "=== PHASE 2: acquisition (deadline start+${ACQ_DEADLINE_MIN}min, 2 consec QUIET) ==="
ACQ_START=$(date +%s)
CONSEC=0
ACQ_DONE=0
echo "acquisition start $(date -u +%FT%TZ) window=$WLABEL mode=$MODE deadline_min=$ACQ_DEADLINE_MIN" >> "$OUT/window_class.txt"
while [ $(( ($(date +%s) - ACQ_START) / 60 )) -lt "$ACQ_DEADLINE_MIN" ]; do
  sibling_stamp "acq"
  v="$(probe)"; c="$(classify "$v")"
  echo "$(date -u +%FT%TZ) acquisition probe ${v:-NA} $c consec=$CONSEC load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT/window_class.txt"
  log "acq probe ${v:-NA} $c consec=$CONSEC"
  if [ "$c" = "QUIET" ]; then CONSEC=$((CONSEC+1)); else CONSEC=0; fi
  if [ "$CONSEC" -ge 2 ]; then ACQ_DONE=1; break; fi
  sleep 25
done
if [ "$ACQ_DONE" = "1" ]; then
  echo "QUIET acquired $(date -u +%FT%TZ) consec=2 (acquisition stamp; per-run stamps are truth)" >> "$OUT/window_class.txt"
  log "window QUIET acquired (2 consec)"
else
  echo "DEADLINE $(date -u +%FT%TZ) — proceeding with best available (per-run stamps are truth)" >> "$OUT/window_class.txt"
  log "acquisition deadline — proceeding best-available with honest stamp"
fi

# ---------------- [3] trivial-kernel preflight ----------------
log "=== PHASE 3: trivial-kernel preflight (-p 0 -n 8 -r 1, cap 300s) ==="
sibling_stamp pre-preflight
timeout 300 "$BINDIR/llama-bench" -m "$MODEL" -p 0 -n 8 -r 1 -ngl 99 -fa 1 \
  > "$OUT/preflight.log" 2>&1
PFR=$?
log "preflight rc=$PFR"
if [ "$PFR" -ne 0 ]; then
  log "DEVICE-SUSPECT rc=4 — preflight failed (kernel-execution unconfirmed)"
  tail -5 "$OUT/preflight.log" | tee -a "$LOG"
  exit 4
fi

# ---------------- [4a] smoke mode ----------------
if [ "$MODE" = "smoke" ]; then
  log "=== PHASE 4 (smoke): start new-build server, 32-argv geometry ==="
  SRVLOG="$SRVLOG_DIR/server-smoke.log"
  PIDF="$SRVLOG_DIR/server-smoke.pid"
  setsid nohup "$BINDIR/llama-server" -m "$MODEL" -ngl 99 --ctx-size 286720 \
    -fa on --cache-type-k q8_0 --cache-type-v q8_0 -np 1 -b 2048 -ub 512 \
    -ot per_layer_token_embd=CPU --temp 0 --seed 1234 \
    --slot-save-path ~/arc-infer-serving/slots-longctx \
    --metrics --jinja --host 0.0.0.0 --port 8080 > "$SRVLOG" 2>&1 </dev/null &
  SRVPID=$!
  echo "$SRVPID" > "$PIDF"
  log "server launched PID=$SRVPID (log=$SRVLOG)"
  # bounded wait-for-APPEARANCE then health poll; dead = TWO consecutive misses
  APPEARED=0
  for i in $(seq 1 30); do
    kill -0 "$SRVPID" 2>/dev/null && { APPEARED=1; break; }
    sleep 1
  done
  [ "$APPEARED" = "1" ] || { log "SMOKE-FAIL: process never appeared"; exit 4; }
  READY=0; MISSES=0
  for i in $(seq 1 120); do
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 5 http://127.0.0.1:8080/health 2>/dev/null || echo 000)
    if [ "$code" = "200" ]; then READY=1; break; fi
    if kill -0 "$SRVPID" 2>/dev/null; then MISSES=0; else MISSES=$((MISSES+1)); fi
    if [ "$MISSES" -ge 2 ]; then log "SMOKE-FAIL: PROC_DIED (double-negative)"; tail -15 "$SRVLOG" | tee -a "$LOG"; exit 4; fi
    sleep 5
  done
  if [ "$READY" != "1" ]; then log "SMOKE-TIMEOUT: not ready in 600s"; tail -15 "$SRVLOG" | tee -a "$LOG"; exit 4; fi
  log "HEALTH 200 after ~$((i*5))s"
  { echo "--- /health body:"; curl -s --max-time 5 http://127.0.0.1:8080/health; echo;
    echo "--- geometry lines:"; grep -E "n_ctx_slot|listening|load_backend" "$SRVLOG" | tail -4 | cut -c1-120; } >> "$OUT/smoke-health.txt" 2>&1
  log "=== SMOKE completion (temp 0, cache_prompt=false, max_tokens 16) ==="
  timeout 180 curl -s --max-time 170 http://127.0.0.1:8080/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"Reply with exactly: pong"}],"max_tokens":16,"temperature":0,"cache_prompt":false}' \
    > "$OUT/smoke-completion.json" 2>&1
  SRC=$?
  python3 -c "import json; d=json.load(open('$OUT/smoke-completion.json')); print('reply:', (d['choices'][0]['message']['content'] or '')[:40].strip())" >> "$OUT/smoke-health.txt" 2>&1 || echo "SMOKE-COMPLETION parse rc=$SRC" >> "$OUT/smoke-health.txt"
  log "smoke completion rc=$SRC (see smoke-health.txt)"
  log "=== STOP server (explicit PID) ==="
  kill "$SRVPID" 2>/dev/null || true
  for i in $(seq 1 60); do kill -0 "$SRVPID" 2>/dev/null || break; sleep 1; done
  kill -0 "$SRVPID" 2>/dev/null && { log "WARN: PID survived SIGTERM 60s — SIGKILL"; kill -9 "$SRVPID" 2>/dev/null || true; sleep 5; }
  log "server stopped"
  if gpu_free_check 24; then log "renderD128 free after stop"; else log "FATAL: renderD128 held after stop"; exit 4; fi
  log "SMOKE WINDOW COMPLETE (end-state: serving DOWN, GPU clear)"
  exit 0
fi

# ---------------- [4b] bench mode ----------------
log "=== PHASE 4 (bench): arms (3x pp-shape + 3x tg-pure) ==="
echo "ts_utc,arm,rc,wall_s,pre1,pre2,pre3,post1,post2" > "$OUT/arm_index.csv"
run_arm() { # $1=arm-name $2=bench-prompt-arg(-p value)
  local name="$1" pval="$2"
  log "ARM $name: llama-bench -ngl 99 -fa 1 -p $pval -n 128 -r 3 (timeout ${ARM_TIMEOUT}s)"
  sibling_stamp "${name}-pre"
  local P1 P2 P3 t0 t1 rc Q1 Q2
  P1="$(pmark "${name}-pre1")"
  P2="$(pmark "${name}-pre2")"
  P3="$(pmark "${name}-pre3")"
  t0=$(date +%s)
  timeout "$ARM_TIMEOUT" "$BINDIR/llama-bench" -m "$MODEL" -ngl 99 -fa 1 -p "$pval" -n 128 -r 3 \
    > "$OUT/arm-$name.log" 2>&1
  rc=$?
  t1=$(date +%s)
  Q1="$(pmark "${name}-post1")"
  Q2="$(pmark "${name}-post2")"
  sibling_stamp "${name}-post"
  echo "$(date -u +%FT%TZ),$name,$rc,$((t1-t0)),$P1,$P2,$P3,$Q1,$Q2" >> "$OUT/arm_index.csv"
  log "ARM $name rc=$rc wall=$((t1-t0))s pre=[$P1 $P2 $P3] post=[$Q1 $Q2]"
  grep -E "^build: " "$OUT/arm-$name.log" | head -1 | sed "s/^/-- $name: /" >> "$OUT/arm-results.txt" 2>/dev/null || true
  grep -E "pp512|tg128|sg128|\\btt " "$OUT/arm-$name.log" | head -4 >> "$OUT/arm-results.txt" 2>/dev/null || true
}
for i in 1 2 3; do run_arm "t1sync-pp-run$i" 512; done
for i in 1 2 3; do run_arm "t1sync-tg0-run$i" 0; done
log "BENCH WINDOW COMPLETE"
exit 0