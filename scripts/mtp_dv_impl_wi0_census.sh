#!/usr/bin/env bash
# mtp_dv_impl_wi0_census.sh — WI-0 verify-batch dispatch census (host).
# Design: results/mtp-draft-verify-design/README.md §9 WI-0 / brief §2 WI-0.
#
# Vehicle note (recorded deviation): the brief points at `llama-bench -v`, but
# llama-bench carries NO speculative-decoding args in this tree (grep
# tools/llama-bench/llama-bench.cpp: no --spec-type) — the verify batch is
# produced by the SERVER path (tools/server/server-context.cpp:655-683, the
# design's own RE citation). So the census runs llama-server with MTP flags +
# GGML_SCHED_DEBUG=2 + -v (the S9 pattern's -v rationale: null log callback /
# verbosity threshold suppresses the sched-debug GGML_LOG_DEBUG dumps).
#
# Arms: (1) MTP-on stock config (mtp_ab_probe.sh stock pattern: plain -ngl 99,
# ctx 4096 for a bounded census, --spec-type draft-mtp --spec-draft-n-max 2)
#       (2) MTP-off control (same, no spec flags) — B=1 decode graph contrast.
# One bounded generation per arm (n_predict=16, temp0/seed1234/cache_prompt=false
# — the measurement posture, stamped per the attribution lesson).
#
# Output: $DIR/server-<arm>.log (sched dumps) + census-driver.log + done marker.
set -uo pipefail
DIR="${CENSUS_DIR:-$HOME/arc-infer-mtp-dv/wi0}"
mkdir -p "$DIR"
rm -f "$DIR"/*.done "$DIR"/*.pid*
M="$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
BIN="$HOME/llama.cpp_mainline/build-sycl/bin"
# nounset guard around setvars (run_baseline.sh lesson)
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u

log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$DIR/census-driver.log"; }

sha_probe() { # <label> — window stamp for the census (informational)
  dd if=/dev/zero of=/dev/shm/t1g bs=1M count=1024 2>/dev/null
  local t; t="$( { /usr/bin/time -f "%e" sha256sum /dev/shm/t1g; } 2>&1 >/dev/null | tail -1 )"
  rm -f /dev/shm/t1g
  log "sha_probe[$1]: ${t}s"
}

wait_health() { # <port> <pidfile> <timeout_s>
  local port=$1 pidf=$2 t=${3:-420} i=0
  while [ "$i" -lt "$t" ]; do
    if curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$port/health" 2>/dev/null | grep -q 200; then
      return 0
    fi
    local pid; pid="$(cat "$pidf" 2>/dev/null)"
    if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then return 1; fi
    sleep 2; i=$((i+2))
  done
  return 1
}

stop_pid() { # <pidfile> — explicit-PID kill, never pkill (mtp_ab_probe pattern)
  local pid; pid="$(cat "$1" 2>/dev/null)" || return 0
  [ -n "$pid" ] || return 0
  kill -INT "$pid" 2>/dev/null || true
  local i=0; while [ "$i" -lt 30 ] && kill -0 "$pid" 2>/dev/null; do sleep 1; i=$((i+1)); done
  kill -0 "$pid" 2>/dev/null && { kill -TERM "$pid" 2>/dev/null; sleep 3; }
  rm -f "$1"
}

drain() { local i=0; while [ "$(ps -eo args= | grep -c '[l]lama-server')" != 0 ] && [ "$i" -lt 30 ]; do sleep 1; i=$((i+1)); done; }

run_arm() { # <label> <spec-flags...>
  local label="$1"; shift
  local slog="$DIR/server-$label.log" pidf="$DIR/$label.pid"
  log "== arm $label start (args: $*) =="
  ( cd "$DIR"
    GGML_SCHED_DEBUG=2 setsid nohup "$BIN/llama-server" -m "$M" --jinja -ngl 99 \
      --ctx-size 4096 --host 127.0.0.1 --port 8099 -fa on \
      --cache-type-k f16 --cache-type-v f16 -np 1 -v "$@" \
      > "$slog" 2>&1 < /dev/null &
    echo $! > "$pidf.raw" )
  # resolve real PID (setsid fork ambiguity — engine_slice.sh discipline)
  local raw rp; raw="$(cat "$pidf.raw" 2>/dev/null)"; rp=""
  if [ -n "$raw" ] && tr '\0' ' ' < "/proc/$raw/cmdline" 2>/dev/null | grep -q llama-server; then
    rp="$raw"
  else
    rp="$(ps -eo pid=,args= | grep "[l]lama-server" | grep -F "$M" | awk '{print $1}' | head -1)"
  fi
  [ -n "$rp" ] || { log "arm $label: PID resolve FAIL"; return 1; }
  echo "$rp" > "$pidf"; rm -f "$pidf.raw"
  log "arm $label: pid=$rp, waiting health (bounded 420s)…"
  wait_health 8099 "$pidf" 420 || { log "arm $label: health FAIL"; tail -5 "$slog" | tee -a "$DIR/census-driver.log"; stop_pid "$pidf"; return 1; }
  log "arm $label: healthy — one bounded generation (n_predict=16 temp0 seed1234 cache_prompt=false)"
  curl -s --max-time 300 -H 'Content-Type: application/json' \
    -d '{"prompt":"The capital of France is","n_predict":16,"temperature":0,"seed":1234,"cache_prompt":false}' \
    "http://127.0.0.1:8099/completion" -o "$DIR/gen-$label.json"
  log "arm $label: generation rc=$? (body bytes: $(wc -c < "$DIR/gen-$label.json" 2>/dev/null))"
  # let any trailing async work settle, then stop
  sleep 3
  stop_pid "$pidf"
  drain
  log "arm $label: done (log $(wc -c < "$slog") bytes, stray servers: $(ps -eo args= | grep -c '[l]lama-server'))"
}

log "=== WI-0 census start ==="
{
  echo "host=$(hostname) date=$(date -u +%FT%TZ)"
  echo "tree=$HOME/llama.cpp_mainline pin=$(git -C "$HOME/llama.cpp_mainline" describe --tags 2>/dev/null) head=$(git -C "$HOME/llama.cpp_mainline" rev-parse --short HEAD)"
  echo "kernel=$(uname -r)"
  echo "model=$M"
  echo "llama-bench sha=$(sha256sum "$BIN/llama-bench" | cut -c1-16) server sha=$(sha256sum "$BIN/llama-server" | cut -c1-16)"
  echo "libggml-sycl.so.1.2.0 sha=$(sha256sum "$BIN/libggml-sycl.so.1.2.0" 2>/dev/null | cut -c1-16)"
  echo "env-defaults: GGML_SYCL_MMID_SCHED=DEVICE(on) GGML_SYCL_XMX_GATHER_TYPES=default (source-verified ggml-sycl.cpp:124-126)"
  echo "vehicle: llama-server (llama-bench carries no --spec-type in this tree — recorded deviation)"
} > "$DIR/stack.txt"
sha_probe pre
run_arm mtp-on --spec-type draft-mtp --spec-draft-n-max 2
sha_probe mid
run_arm mtp-off
sha_probe post
echo "RC=0" > "$DIR/wi0-census.done"
log "=== WI-0 census COMPLETE ==="