#!/usr/bin/env bash
# server_window.sh — stop/restart the live llama-server around a benchmark window.
# Runs ON the B50 host (ubuntuai@gpu-host). Captures the exact cmdline, cwd
# and relevant env first, so the service can be restored faithfully.
# Usage: ./server_window.sh capture|stop|start|status
set -euo pipefail
STATE="${STATE:-$HOME/.arc-infer-server}"

gpu_pid() { sudo fuser /dev/dri/renderD128 2>/dev/null | tr -s ' ' '\n' | grep -E '^[0-9]+$' | head -1 || true; }

case "${1:-status}" in
  capture)
    PID="$(gpu_pid)"; [ -n "$PID" ] || { echo "no process holding renderD128"; exit 1; }
    tr '\0' '\n' < "/proc/$PID/cmdline" > "$STATE.cmdline"
    readlink "/proc/$PID/cwd"            > "$STATE.cwd"
    tr '\0' '\n' < "/proc/$PID/environ" | grep -E '^(ONEAPI|SYCL|ZESY|CL_|FP32|GGML|LD_LIBRARY|PATH=)' > "$STATE.env" || true
    echo "$PID" > "$STATE.pid"
    echo "captured pid=$PID (state: $STATE.{cmdline,cwd,env,pid})"; sed 's/^/  /' "$STATE.cmdline"
    ;;
  stop)
    PID="$(cat "$STATE.pid" 2>/dev/null || gpu_pid)"
    [ -n "$PID" ] || { echo "nothing to stop"; exit 0; }
    kill -INT "$PID" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
    kill -0 "$PID" 2>/dev/null && { echo "still running after 30s"; exit 1; }
    for i in $(seq 1 10); do sudo fuser /dev/dri/renderD128 >/dev/null 2>&1 || { echo "stopped; renderD128 free after ${i}s"; exit 0; }; sleep 1; done
    echo "WARNING: renderD128 still held"; exit 1
    ;;
  start)
    [ -s "$STATE.cmdline" ] || { echo "no captured state — run 'capture' first"; exit 1; }
    CWD="$(cat "$STATE.cwd" 2>/dev/null || echo "$HOME")"; [ -d "$CWD" ] || CWD="$HOME"
    # restore captured env (ONEAPI/PATH/etc.), then exec the captured argv verbatim
    ( cd "$CWD"
      [ -s "$STATE.env" ] && while IFS= read -r line; do export "${line%%=*}=${line#*=}"; done < "$STATE.env"
      mapfile -t ARGS < "$STATE.cmdline"   # capture wrote one arg per line (NUL→NL)
      setsid nohup "${ARGS[@]}" >> "$STATE.log" 2>&1 < /dev/null &
      echo "started pid $! (log: $STATE.log)" )
    ;;
  status)
    [ -f "$STATE.pid" ] && echo "captured pid: $(cat "$STATE.pid")" || echo "no captured state"
    echo "renderD128 holders:"; sudo fuser -v /dev/dri/renderD128 2>&1 | head -3 || true
    ;;
esac
