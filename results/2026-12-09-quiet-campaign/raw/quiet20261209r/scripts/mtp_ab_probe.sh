#!/usr/bin/env bash
# mtp_ab_probe.sh — MTP attribution A/B (2026-12-08, user-approved "start 1").
# Question: does the slice-vs-stock CONFIG difference reproduce the MTP
# economics flip within one window? (12-07 stock: net-negative 0.44x;
# 15:44Z stock/mtp_probe.sh: 13.6 vs 33.8 = net-negative; 17:15-17:27Z
# slice config: 36.9-39.6 vs 30.1-31.1 = net-POSITIVE +23-31%, acceptance
# 0.655 — child PR #29, attribution unverified.)
# 4 arms back-to-back, same prompt/parser (eval_harness.py mtp-sample,
# default prompt = the established 12-07 one), sha256 window probes at
# start/mid/end. Arms: a_slice_on, b_stock_on, b_stock_off, a_slice_off
# (on-pair adjacent, off-pair adjacent — drift-minimizing order).
#   slice config = engine_slice.sh as-of-record: -ot PLE=CPU, -b 2048 -ub 512,
#                  ctx 8192, port 8100
#   stock config = mtp_probe.sh flags exactly: no -ot, no -b/-ub, ctx 8192,
#                  port 8099
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DIR="${AB_OUT:-$HOME/mtp-attribution-20261208}"
mkdir -p "$DIR"
LOG="$DIR/driver.log"
M="$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
BIN="$HOME/llama.cpp_mainline/build-sycl/bin"
# nounset guard around setvars (run_baseline.sh:41-45 lesson)
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u

log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }

sha_probe() { # <label> — quiet ~5-6s, contended 9-16s (HOST.md discipline)
  dd if=/dev/zero of=/dev/shm/t1g bs=1M count=1024 2>/dev/null
  local t; t="$( { /usr/bin/time -f "%e %U %S" sha256sum /dev/shm/t1g; } 2>&1 >/dev/null )"
  rm -f /dev/shm/t1g
  log "sha_probe[$1]: $t"
}

no_servers() { ps -eo pid=,args= | grep "[l]lama-server" | grep -v grep | wc -l; }

wait_health_pid() { # <port> <pidfile> <timeout_s>
  local port=$1 pidf=$2 t=${3:-300} i=0 code body pid
  while [ "$i" -lt "$t" ]; do
    code="$(curl -s -o /tmp/_ab_body -w '%{http_code}' --max-time 3 "http://127.0.0.1:$port/health" 2>/dev/null)" || code=000
    body="$(cat /tmp/_ab_body 2>/dev/null)"
    if [ "$code" = 200 ] || printf '%s' "$body" | grep -qi ok; then rm -f /tmp/_ab_body; return 0; fi
    pid="$(cat "$pidf" 2>/dev/null)"
    if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then rm -f /tmp/_ab_body; return 1; fi
    sleep 2; i=$((i+2))
  done
  rm -f /tmp/_ab_body; return 1
}

stop_pid() { # <pidfile> — explicit-PID kill, never pkill
  local pid; pid="$(cat "$1" 2>/dev/null)" || return 0
  [ -n "$pid" ] || return 0
  kill -INT "$pid" 2>/dev/null || true
  local i=0; while [ "$i" -lt 30 ] && kill -0 "$pid" 2>/dev/null; do sleep 1; i=$((i+1)); done
  if kill -0 "$pid" 2>/dev/null; then kill -TERM "$pid" 2>/dev/null; sleep 3; fi
  rm -f "$1"
}

sample() { # <label> <port> <logfile-or-empty>
  local label=$1 port=$2 slog=$3
  local -a args=(mtp-sample --url "http://127.0.0.1:$port" --n-predict 256 --seed 1234
                 --timeout 600 --out "$DIR/rec_${label}.json" --md "$DIR/rec_${label}.md")
  [ -n "$slog" ] && args+=(--log "$slog")
  log "sample[$label] start"
  python3 "$HERE/eval_harness.py" "${args[@]}" >>"$LOG" 2>&1
  log "sample[$label] rc=$?"
}

drain() { local i=0; while [ "$(no_servers)" != 0 ] && [ "$i" -lt 20 ]; do sleep 1; i=$((i+1)); done; }

slice_arm() { # <label> <on|off>
  local label=$1 mtp=$2
  log "== arm $label (slice config, mtp=$mtp) =="
  OUT_DIR="$DIR/slice_$label" SLICE_MTP="$mtp" PORT=8100 "$HERE/engine_slice.sh" serve >>"$LOG" 2>&1
  local rc=$?
  if [ "$rc" != 0 ]; then log "arm $label SERVE FAIL rc=$rc"; return 1; fi
  local slog=""; [ "$mtp" = on ] && slog="$DIR/slice_$label/server.log"
  sample "$label" 8100 "$slog"
  OUT_DIR="$DIR/slice_$label" SLICE_MTP="$mtp" PORT=8100 "$HERE/engine_slice.sh" stop >>"$LOG" 2>&1
  drain
  log "arm $label done (stray servers: $(no_servers))"
}

stock_arm() { # <label> <on|off>
  local label=$1 mtp=$2
  log "== arm $label (stock config, mtp=$mtp) =="
  local pidf="$DIR/stock_$label.pid" slog="$DIR/stock_$label.log"
  local -a extra=()
  [ "$mtp" = on ] && extra=(--spec-type draft-mtp --spec-draft-n-max 2)
  ( cd "$DIR"
    setsid nohup "$BIN/llama-server" -m "$M" --jinja -ngl 99 --ctx-size 8192 \
      --host 127.0.0.1 --port 8099 -fa on --cache-type-k f16 --cache-type-v f16 \
      -np 1 "${extra[@]}" > "$slog" 2>&1 < /dev/null &
    echo $! > "$pidf.raw" )
  # resolve real PID (setsid fork ambiguity — engine_slice.sh discipline)
  local raw rp; raw="$(cat "$pidf.raw" 2>/dev/null)"; rp=""
  if [ -n "$raw" ] && tr '\0' ' ' < "/proc/$raw/cmdline" 2>/dev/null | grep -q llama-server; then
    rp="$raw"
  else
    rp="$(ps -eo pid=,args= | grep "[l]lama-server" | grep -F "$M" | awk '{print $1}' | head -1)"
  fi
  [ -n "$rp" ] || { log "arm $label: could not resolve PID"; return 1; }
  echo "$rp" > "$pidf"; rm -f "$pidf.raw"
  log "arm $label: launched pid=$rp, waiting health (bounded 300s)…"
  wait_health_pid 8099 "$pidf" 300 || { log "arm $label: health FAIL"; stop_pid "$pidf"; return 1; }
  local sarg=""; [ "$mtp" = on ] && sarg="$slog"
  sample "$label" 8099 "$sarg"
  stop_pid "$pidf"
  drain
  log "arm $label done (stray servers: $(no_servers))"
}

log "== MTP A/B probe start (4 arms, same window) =="
sha_probe pre
slice_arm a_slice_on  on  || log "ARM a_slice_on FAILED"
stock_arm b_stock_on  on  || log "ARM b_stock_on FAILED"
sha_probe mid
stock_arm b_stock_off off || log "ARM b_stock_off FAILED"
slice_arm a_slice_off off || log "ARM a_slice_off FAILED"
sha_probe post
log "== summary (records) =="
for f in "$DIR"/rec_*.md; do
  echo "-- $(basename "$f")" >> "$LOG"
  grep -aE "t/s|acceptance|predicted|status|verdict" "$f" 2>/dev/null | head -6 >> "$LOG"
done
log "== end =="
