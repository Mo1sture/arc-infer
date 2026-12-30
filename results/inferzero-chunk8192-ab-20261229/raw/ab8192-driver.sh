#!/bin/bash
# CHUNK-8192@262K A/B driver (pre-registered 2026-12-29T20:46:21Z, see DECISION-RULE-8192-20261229.txt):
#   A = --ctx 262144            (chunk 2048 auto — config of record)
#   B = --ctx 262144 --chunk 8192
# Fresh process per arm; battery = probe_s5.py shapes (4K x2, 36K, 106K+gen64, 155K);
# quiet probes bracket each battery; server left on B (last-started) — verdict + possible
# restore are POST-DATA per the decision rule. Adapted from the proven driver.sh (S1-S3 campaign).
set -u
D=$HOME/chunk8192-ab-20261229
PT=$HOME/arc-infer-serving/prefill-tuning-20261221   # probe_s5.py + probe-text.txt live here
T=$HOME/inferzero-xunpack-20261221/inferzero-2026.12.21.04-fc1d1a84-linux-x64
M=~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
PIDF=$HOME/arc-infer-serving/inferzero-server.pid
ZL=$T/zero-launcher.sh
BASE_ARGS="--model $M --host 0.0.0.0 --port 8080 --no-opt fn_precise --no-webui --no-browser --yes"

mkdir -p "$D"
echo "=== AB-8192 START $(date -u +%FT%TZ) ==="
free -g | head -2; df -h /home | tail -1

# identical probe text for both arms (same regeneration restart256.sh performed at 19:21Z)
echo "=== regenerating probe text ==="
head -c 800000 "$T/CHANGELOG.md" > "$PT/probe-text.txt"
wc -c "$PT/probe-text.txt"

quiet() { # $1=tag — small timed probe; QUIET <=6.2s else NOISY (moe-window class ceiling); never aborts
  local t0 t1 dt cls
  t0=$(date +%s.%N)
  curl -s -m 60 http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
    -d "{\"messages\":[{\"role\":\"user\",\"content\":\"quiet probe $1 $(date +%s%N)\"}],\"max_tokens\":1,\"temperature\":0}" -o /dev/null
  t1=$(date +%s.%N)
  dt=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f", b-a}')
  cls=$(awk -v d="$dt" 'BEGIN{print (d<=6.2)?"QUIET":"NOISY"}')
  echo "[$(date -u +%FT%TZ)] QUIETPROBE $1: ${dt}s $cls"
}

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
  local cmd="cd $T && setsid nohup $ZL $BASE_ARGS $* >> $log 2>&1 & "
  echo "[$(date -u +%H:%M:%SZ)] starting $label: extra=[$*]"
  bash -c "$cmd"
  local i
  for i in $(seq 1 72); do
    sleep 5
    if curl -s -m 3 http://127.0.0.1:8080/health 2>/dev/null | grep -q '"status":"ok"'; then
      local npid; npid=$(pgrep -f "serverz -m" | head -1)
      [ -n "$npid" ] && echo "$npid" > "$PIDF"
      echo "READY $label after ~$((i*5))s pid=$npid"
      grep -aE "starting:|switches set|loaded in|memory \(|RAM tier|expert file|ctx auto:|chunk" "$log" 2>/dev/null | awk '!seen[$0]++' | cut -c1-240 | head -20
      grep -a "loaded in" "$log" || echo "(no loaded-in line yet)"
      return 0
    fi
  done
  echo "READY-FAIL $label"; tail -6 "$log"; return 1
}

cycle() {
  local label=$1; shift
  echo "=== $label BEGIN $(date -u +%FT%TZ) ==="
  stop_server
  if start_server "$label" "$@"; then
    sleep 2
    quiet "pre-$label"
    python3 "$PT/probe_s5.py" "$label" > "$D/$label-battery.out" 2>&1
    echo "BATTERY $label rc=$? $(date -u +%FT%TZ)"
    quiet "post-$label"
    tail -4 "$D/$label-battery.out"
    grep -a "loaded in" "$D/launch-$label.log" | tail -1 | cut -c1-160
  else
    echo "$label STARTUP-FAIL $(date -u +%FT%TZ)"
    return 1
  fi
}

echo "=== AB-8192 DRIVER START $(date -u +%FT%TZ) ==="
if cycle A --ctx 262144; then
  echo "=== arm A done ==="
else
  echo "!!! arm A failed to start — campaign aborting; attempting config-of-record restore"
  stop_server
  start_server "A-restore" --ctx 262144 && echo "A-restore UP" || echo "A-restore FAILED — MANUAL INTERVENTION NEEDED"
fi

if cycle B --ctx 262144 --chunk 8192; then
  echo "=== arm B done — server left on B (verdict + possible restore are post-data) ==="
else
  echo "!!! arm B failed to start (hard infeasibility?) — restoring config of record (A)"
  stop_server
  start_server "B-fallback-A" --ctx 262144 && echo "B-fallback-A UP (verdict: REJECT + hard-fail disclosed)" || echo "FALLBACK FAILED — MANUAL INTERVENTION NEEDED"
fi

echo "=== AB-8192 DRIVER DONE $(date -u +%FT%TZ) ==="
curl -s -m 4 http://127.0.0.1:8080/health; echo
echo "pidfile=$(cat "$PIDF" 2>/dev/null) live=[$(pgrep -x serverz | tr '\n' ' ')]"
df -h /home | tail -1; free -g | head -2
