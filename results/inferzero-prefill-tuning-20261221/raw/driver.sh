#!/bin/bash
# A/B driver: S1/S2/S3 - stop -> start(config) -> ready -> capture start lines -> probe battery
D=$HOME/arc-infer-serving/prefill-tuning-20261221
T=$HOME/inferzero-xunpack-20261221/inferzero-2026.12.21.04-fc1d1a84-linux-x64
M=~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
L=$T/zero-launcher.sh
PIDF=$HOME/arc-infer-serving/inferzero-server.pid
BASE_ARGS="--model $M --host 0.0.0.0 --port 8080 --no-opt fn_precise --no-webui --no-browser --yes"
CONFIG_ENV=""

stop_server() {
  local pid; pid=$(cat "$PIDF" 2>/dev/null)
  echo "[$(date -u +%H:%M:%SZ)] stopping pid=$pid"
  [ -n "$pid" ] && kill "$pid" 2>/dev/null
  for i in $(seq 1 30); do
    [ -z "$pid" ] && break
    kill -0 "$pid" 2>/dev/null || break
    sleep 1
  done
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then kill -9 "$pid"; sleep 3; fi
  sleep 4
  echo "[$(date -u +%H:%M:%SZ)] stop check:"; curl -s -m 2 http://127.0.0.1:8080/health || echo "(down)"
}

start_server() {
  local label=$1; shift
  local log=$D/launch-$label.log
  : > "$log"
  local cmd="cd $T && $CONFIG_ENV setsid nohup $L $BASE_ARGS $* >> $log 2>&1 & "
  echo "[$(date -u +%H:%M:%SZ)] starting $label: env=[$CONFIG_ENV] extra=[$*]"
  bash -c "$cmd"
  for i in $(seq 1 72); do
    sleep 5
    if curl -s -m 3 http://127.0.0.1:8080/health 2>/dev/null | grep -q '"status":"ok"'; then
      local npid; npid=$(pgrep -f "serverz -m" | head -1)
      [ -n "$npid" ] && echo "$npid" > "$PIDF"
      echo "READY $label after ~$((i*5))s pid=$npid"
      grep -E "starting:|switches set|loaded in|ctx auto|RAM tier|expert file|chunk" "$log" | awk '!seen[$0]++' | head -20
      grep "loaded in" "$log" || echo "(no loaded-in line yet)"
      return 0
    fi
  done
  echo "READY-FAIL $label"; tail -5 "$log"; return 1
}

cycle() {
  local label=$1; shift
  echo "=== $label BEGIN $(date -u +%FT%TZ) ==="
  stop_server
  if start_server "$label" "$@"; then
    ( cd $D && python3 probe.py "$label" ) > "$D/$label-battery.out" 2>&1
    echo "BATTERY $label rc=$? $(date -u +%FT%TZ)"
    tail -3 "$D/$label-battery.out"
  else
    echo "$label FAILED at startup - falling back to baseline config"
    CONFIG_ENV=""
    stop_server
    start_server "fallback-$label" && echo "fallback up (baseline)" || echo "FALLBACK ALSO DOWN"
  fi
}

echo "=== DRIVER START $(date -u +%FT%TZ) ==="
cycle S1 --ctx 131072 || echo "note: S1 cycle issue"
cycle S2 --ctx 131072 --chunk 8192 || echo "note: S2 cycle issue"
CONFIG_ENV="ARC_MOE_BIG_CHUNK=1"
cycle S3 --ctx auto || echo "note: S3 cycle issue"
echo "=== DRIVER DONE $(date -u +%FT%TZ) - server left on last-started config ==="
curl -s -m 4 http://127.0.0.1:8080/health; echo
cat "$PIDF" 2>/dev/null
