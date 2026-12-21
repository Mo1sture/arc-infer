#!/usr/bin/env bash
# t2-window.sh — one GPU measurement window for the T2 stack-test lane (2026-12-21).
# Usage: t2-window.sh <OUT-dir> <window-label>
#   SERVING-UP variant: explicit stop -> measure -> restore via redeploy; END UP.
# Rules of record: results/t2-stack-20261221/PRE-REGISTRATION.md (committed pre-data 2174150).
# Patterns: bisect run-window.sh + gate-lane gate-driver.sh gate-c + host-ops stop/restore discipline.
# Exit: 0 ran; 2 DEFERRED (no <=12s window); 3 rc-marker alias; 4 device-suspect.
set -u
OUT="$1"; WLABEL="$2"
MODEL=~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
BIN=~/llama-t2-stack/build-sycl/bin
SERV=serve-longctx
PIDF=~/arc-infer-serving/server-longctx-max.pid
SRVLOG=~/arc-infer-serving/server-longctx-max.log
REDEPLOY=~/arc-infer-serving/redeploy-longctx-max-r2.sh
QUIET=6.2; MARG=12.0
ARM_TIMEOUT=1200
ACQ_DEADLINE_MIN=30
mkdir -p "$OUT"
LOG="$OUT/progress.log"
STOPPED=0; RESTORED=0
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }

probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
classify() {
  case "${1:-}" in
    ""|*[!0-9.]*) echo DEGRADED ;;
    *) awk -v v="$1" -v q="$QUIET" -v m="$MARG" "BEGIN{ v+=0; if (v<=q+0) print \"QUIET\"; else if (v<=m+0) print \"MARGINAL\"; else print \"DEGRADED\" }" ;;
  esac
}
PROBE_V=""
probe_mark() { local v c; v="$(probe)"; c="$(classify "$v")"; echo "$(date -u +%FT%TZ) $1 ${v:-NA} $c" >> "$OUT/probes.log"; PROBE_V="${v:-NA}"; }
pmark() { probe_mark "$1"; echo "${PROBE_V}:$(classify "$PROBE_V")"; }

sibling_stamp() {
  local s
  s=$(ps -eo pid,user,comm,args --no-headers 2>/dev/null \
      | grep -E "[d]ocker|[w]ine|[q]emu|[n]inja|[c]c1plus|[l]lama-bench|[l]lama-server|[l]lama-cli|[s]parse_fa|[k]nob_ab|[f]ep2|[c]hunk|[q]uantize|[i]matrix|[m]ake|[c]make|[i]cpx|[d]pct|[s]ha256sum|[n]ohup" \
      | grep -v grep | head -8 | sed "s/  */ /g" | tr "\n" ";")
  echo "$(date -u +%FT%TZ) $1: ${s:-NONE}" >> "$OUT/sibling_stamps.log"
  log "SIBLING[$1]: ${s:-NONE}"
}

restore_serving() {
  log "RESTORE: invoking $REDEPLOY via bash (exec-bit cannot matter)"
  ls -l "$REDEPLOY" >> "$OUT/restore.log" 2>&1
  local t0; t0=$(date +%s)
  bash "$REDEPLOY" >> "$OUT/restore.log" 2>&1
  local rc=$?
  log "RESTORE: redeploy rc=$rc in $(( $(date +%s) - t0 ))s"
  echo "redeploy rc=$rc at $(date -u +%FT%TZ)" >> "$OUT/restore.log"
  if [ $rc -ne 0 ]; then log "RESTORE FAILED rc=$rc — STOP-AND-REPORT"; return 1; fi
  # end-state verification: health 200 + pidfile==live + port 8080 + geometry
  local code P bind geo
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 5 http://127.0.0.1:8080/health 2>/dev/null || echo 000)
  P=$(cat "$PIDF" 2>/dev/null)
  local live; live=$(pgrep -f "[l]lama-server" | head -1)
  bind=$(ss -ltn 2>/dev/null | awk "\$4 ~ /:8080$/" | head -1)
  geo=$(grep -E "n_ctx_slot|listening" "$SRVLOG" 2>/dev/null | tail -2 | cut -c1-105 | tr "\n" ";")
  {
    echo "=== end-state verification $(date -u +%FT%TZ) ==="
    echo "health_code=$code (expect 200)"
    echo "pidfile_pid=${P:-EMPTY} live_pid=${live:-NONE} match=$([ -n "$P" ] && [ "$P" = "$live" ] && echo YES || echo NO)"
    echo "port_binding: ${bind:-NONE} (expect 0.0.0.0:8080)"
    echo "geometry: ${geo:-NONE}"
  } >> "$OUT/restore.log" 2>&1
  log "RESTORE: health=$code pidfile=${P:-EMPTY} live=${live:-NONE} match=$([ -n "$P" ] && [ "$P" = "$live" ] && echo YES || echo NO)"
  if [ "$code" = "200" ] && [ -n "$P" ] && [ "$P" = "$live" ]; then RESTORED=1; log "RESTORE: VERIFIED UP + healthy + pidfile==live"; return 0; fi
  log "RESTORE: VERIFICATION INCOMPLETE"; return 1
}

on_exit() {
  local rc=$?
  if [ "$STOPPED" = "1" ] && [ "$RESTORED" = "0" ]; then
    log "EXIT-TRAP: server stopped but not restored — restoring"
    restore_serving || log "EXIT-TRAP: RESTORE FAILED (manual attention REQUIRED)"
  fi
  log "WINDOW $WLABEL EXIT rc=$rc"
}
trap on_exit EXIT

# ---------------- [0] provenance stack stamp ----------------
log "=== window $WLABEL start (OUT=$OUT) ==="
{
  echo "=== t2-stack window stamp $WLABEL $(date -u +%FT%TZ) ==="
  echo "--- kernel"; uname -r
  echo "--- model"; ls -la "$MODEL"; sha256sum "$MODEL" | cut -c1-16
  echo "--- bench provenance: $BIN"
  ls -la "$BIN/llama-bench" 2>/dev/null
  sha256sum "$BIN/llama-bench" "$BIN"/libggml-sycl.so* 2>/dev/null | sort -u -k1,1
  echo "--- build stamp"; strings "$BIN/llama-bench" 2>/dev/null | grep -m1 "^build: " || echo "  (no embedded build stamp)"
  echo "--- host state"; date -u; cat /proc/loadavg; free -m | sed -n 2p; df -h / | tail -1
} > "$OUT/stack.txt" 2>&1
log "stack.txt written"

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
{ echo "--- ldd lib resolution (RUNPATH isolation; setvars sourced)"
  echo "-- bench:"; ldd "$BIN/llama-bench" 2>/dev/null | grep -E "ggml-sycl|ggml-base|not found" | head -4
} >> "$OUT/stack.txt" 2>&1

# ---------------- [1] stop server (explicit PID) ----------------
log "=== PHASE 1: stop server (authorized window $WLABEL; serving UP per directive) ==="
sibling_stamp pre-stop
STOP_T0=$(date +%s)
P=$(cat "$PIDF" 2>/dev/null || true)
if [ -z "${P:-}" ] || ! kill -0 "$P" 2>/dev/null; then
  P=$(pgrep -f "[l]lama-server" | head -1 || true)
  log "pidfile PID stale/empty — fell back to bracket-pgrep PID=${P:-NONE}"
fi
if [ -n "${P:-}" ] && kill -0 "$P" 2>/dev/null; then
  log "stopping server PID=$P (SIGTERM)"
  kill "$P" 2>/dev/null || true
  for i in $(seq 1 30); do kill -0 "$P" 2>/dev/null || break; sleep 1; done
  if kill -0 "$P" 2>/dev/null; then log "WARN: PID $P survived SIGTERM 30s — SIGKILL"; kill -9 "$P" 2>/dev/null || true; sleep 2; fi
  log "server PID=$P stopped after ~${i}s"
else
  log "no live server found (pidfile=${P:-empty}) — proceeding (window still valid; record it)"
fi
screen -S "$SERV" -X quit >/dev/null 2>&1 || true
screen -wipe >/dev/null 2>&1 || true
STOPPED=1
sleep 5
GPUFREE=0
for i in $(seq 1 12); do
  sudo -n fuser /dev/dri/renderD128 >/dev/null 2>&1 || { GPUFREE=1; log "renderD128 free after ~$((5+i))s"; break; }
  sleep 5
done
if [ "$GPUFREE" != "1" ]; then
  log "FATAL: renderD128 still held after stop — device-busy abort rc=4 (trap restores)"
  echo "STOP_T0=$STOP_T0" >> "$OUT/window_class.txt"
  exit 4
fi

# ---------------- [2] window acquisition ----------------
log "=== PHASE 2: acquisition (deadline start+${ACQ_DEADLINE_MIN}min, 2 consec QUIET; fallback <=12s or rc=2) ==="
ACQ_START=$(date +%s)
echo "acquisition start $(date -u +%FT%TZ) window=$WLABEL deadline_min=$ACQ_DEADLINE_MIN" >> "$OUT/window_class.txt"
CONSEC=0; ACQ_DONE=0
LAST2=""
while [ $(( ($(date +%s) - ACQ_START) / 60 )) -lt "$ACQ_DEADLINE_MIN" ]; do
  sibling_stamp acq
  v="$(probe)"; c="$(classify "$v")"
  echo "$(date -u +%FT%TZ) acquisition probe ${v:-NA} $c consec=$CONSEC load=$(cut -d" " -f1-3 /proc/loadavg)" >> "$OUT/window_class.txt"
  log "acq probe ${v:-NA} $c consec=$CONSEC"
  LAST2="$LAST2 $v"
  set -- $LAST2; [ $# -gt 2 ] && LAST2="$2 $3" || LAST2="$@"
  if [ "$c" = "QUIET" ]; then CONSEC=$((CONSEC+1)); else CONSEC=0; fi
  if [ "$CONSEC" -ge 2 ]; then ACQ_DONE=1; break; fi
  sleep 25
done
if [ "$ACQ_DONE" = "1" ]; then
  echo "QUIET acquired $(date -u +%FT%TZ) consec=2 (acquisition stamp; per-arm stamps are truth)" >> "$OUT/window_class.txt"
  log "window QUIET acquired (2 consec)"
else
  # deadline: pre-reg §5 fallback — best stable window <= 12s => proceed MARGINAL-class; else rc=2 DEFER
  BESTOK=1
  for v in $LAST2; do
    awk -v x="$v" -v m="$MARG" "BEGIN{ x+=0; exit !(x<=m+0) }" || BESTOK=0
  done
  if [ "$BESTOK" = "1" ] && [ -n "$LAST2" ]; then
    echo "DEADLINE $(date -u +%FT%TZ) — best-available <=12s class: proceed with honest MARGINAL stamp (REPORT-ONLY cap)" >> "$OUT/window_class.txt"
    log "acquisition deadline — best-available <=12s: PROCEED MARGINAL-class"
  else
    echo "DEADLINE $(date -u +%FT%TZ) — no <=12s window: rc=2 DEFERRED (trap restores serving)" >> "$OUT/window_class.txt"
    log "acquisition deadline — no <=12s window: DEFER rc=2"
    exit 2
  fi
fi

# ---------------- [3] trivial-kernel preflight ----------------
log "=== PHASE 3: trivial-kernel preflight (-p 0 -n 8 -r 1, cap 300s) ==="
sibling_stamp pre-preflight
timeout 300 "$BIN/llama-bench" -m "$MODEL" -p 0 -n 8 -r 1 -ngl 99 -fa 1 > "$OUT/preflight.log" 2>&1
PFR=$?
log "preflight rc=$PFR"
if [ "$PFR" -ne 0 ]; then
  log "DEVICE-SUSPECT rc=4 — preflight failed; tail:"
  tail -5 "$OUT/preflight.log" | tee -a "$LOG"
  exit 4
fi

# ---------------- [4] warmup absorber (first-use JIT; LABELED, not verdict) ----------------
log "=== PHASE 4: warmup absorber (-p 512 -n 8 -r 1 — first-use-JIT absorber, NOT verdict) ==="
sibling_stamp warmup-pre
timeout 300 "$BIN/llama-bench" -m "$MODEL" -ngl 99 -fa 1 -p 512 -n 8 -r 1 > "$OUT/warmup-absorber.log" 2>&1
WRC=$?
log "warmup-absorber rc=$WRC (rc!=0 recorded, not fatal — the measured arms gate below)"

# ---------------- [5] the measured arms ----------------
echo "ts_utc,arm,rc,wall_s,pre1,pre2,pre3,post1,post2,pp512,pp512_sd,tg128,tg128_sd" > "$OUT/arm_index.csv"
run_bench() { # $1=name $2=pval
  local name="$1" pval="$2"; local t0 t1 rc P1 P2 P3 Q1 Q2 pp ppd tg tgd
  log "BENCH $name: -ngl 99 -fa 1 -p $pval -n 128 -r 3 (timeout ${ARM_TIMEOUT}s)"
  sibling_stamp "${name}-pre"
  P1="$(pmark "${name}-pre1")"; P2="$(pmark "${name}-pre2")"; P3="$(pmark "${name}-pre3")"
  t0=$(date +%s)
  timeout "$ARM_TIMEOUT" "$BIN/llama-bench" -m "$MODEL" -ngl 99 -fa 1 -p "$pval" -n 128 -r 3 > "$OUT/arm-$name.log" 2>&1
  rc=$?; t1=$(date +%s)
  Q1="$(pmark "${name}-post1")"; Q2="$(pmark "${name}-post2")"
  sibling_stamp "${name}-post"
  pp="$(grep -E "\| *pp$pval *\|" "$OUT/arm-$name.log" | tail -1 | awk -F"|" "{gsub(/ */,\"\",\$9); print \$9}" | cut -d"±" -f1 | tr -d " ")"
  ppd="$(grep -E "\| *pp$pval *\|" "$OUT/arm-$name.log" | tail -1 | awk -F"|" "{gsub(/ */,\"\",\$9); print \$9}" | cut -d"±" -f2 | tr -d " ")"
  tg="$(grep -E "\| *tg128 *\|" "$OUT/arm-$name.log" | tail -1 | awk -F"|" "{gsub(/ */,\"\",\$9); print \$9}" | cut -d"±" -f1 | tr -d " ")"
  tgd="$(grep -E "\| *tg128 *\|" "$OUT/arm-$name.log" | tail -1 | awk -F"|" "{gsub(/ */,\"\",\$9); print \$9}" | cut -d"±" -f2 | tr -d " ")"
  echo "$(date -u +%FT%TZ),$name,$rc,$((t1-t0)),$P1,$P2,$P3,$Q1,$Q2,${pp:-NA},${ppd:-NA},${tg:-NA},${tgd:-NA}" >> "$OUT/arm_index.csv"
  log "BENCH $name DONE rc=$rc pp512=${pp:-NA} tg128=${tg:-NA} probes=$P1/$Q1"
}

# w0 anchor (the anchor-class quantity = its tg128; floor >= 40; REPORT-ONLY cap if below)
run_bench w0 512
TG0=$(grep ",w0," "$OUT/arm_index.csv" | awk -F, "{print \$12}")
{ echo "w0_value.txt — the w0 control anchor (tg128 = anchor-class quantity)"; echo "w0_tg128=${TG0:-NA}"; echo "floor: >= 40 (RELEASE-GATES 3.1)"; echo "stamp: $(date -u +%FT%TZ) window=$WLABEL"; } > "$OUT/w0_value.txt"
log "w0 stamped: tg128=${TG0:-NA}"

run_bench m1 512
run_bench m2 512
run_bench m3 512
run_bench g1 0
run_bench g2 0
run_bench g3 0

# ---------------- [6] post battery + restore ----------------
log "=== PHASE 6: post-window battery + restore ==="
sibling_stamp post-battery-pre
PB1="$(pmark post1)"; PB2="$(pmark post2)"; PB3="$(pmark post3)"
echo "post-window battery: $PB1 $PB2 $PB3 (window=$WLABEL)" >> "$OUT/window_class.txt"
STOP_T1=$(date +%s)
echo "STOPPED_AT=$(date -u +%FT%TZ -d @$STOP_T0 2>/dev/null || echo $STOP_T0)" >> "$OUT/window_class.txt"
restore_serving || { log "RESTART FAILED — STOP-AND-REPORT condition"; exit 2; }
echo "RESTORED_AT=$(date -u +%FT%TZ)" >> "$OUT/window_class.txt"
echo "SERVICING-DOWN-INTERVAL_s=$(( STOP_T1 - STOP_T0 ))" >> "$OUT/window_class.txt"
log "=== window $WLABEL COMPLETE (serving-down interval $(( STOP_T1 - STOP_T0 ))s) ==="
exit 0
