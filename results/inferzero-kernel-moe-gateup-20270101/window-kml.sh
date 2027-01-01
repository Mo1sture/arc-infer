#!/bin/bash
# Kernel-lane confirmation window (DECISION-RULE.txt ADDENDUM 1, pre-committed 21:05Z):
# A1 (live canonical) -> stop -> B (branch build, ARC_MOE_ASCT_X=1) -> B1/B2 batteries
# -> END-UP restore canonical -> A2 (restored canonical) -> co-tenancy checks.
# Verdict arithmetic post-data (rule): parity within noise => NULL.
set -u
L=$HOME/kernel-moe-gateup-20270101
W=$L/window-kml
SRC=$L/src                                            # B arm: branch build (8163733+77ce1c6)
M=~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
PT=$HOME/arc-infer-serving/prefill-tuning-20261221
PIDF=$HOME/arc-infer-serving/inferzero-server.pid
BPIDF=$W/b-server.pid
BLOG=$W/b-console.log
SLOG=$HOME/.inferzero/logs/server.log
BASE="--model $M --host 0.0.0.0 --port 8080 --mode fast --no-browser --yes"
mkdir -p "$W"
echo "=== KML WINDOW START $(date -u +%FT%TZ) ==="
df -h /home | tail -1; free -g | head -2
echo "server.log POST tail at window start:"; grep -a "POST /v1" "$SLOG" 2>/dev/null | tail -2 | cut -c1-120

battery() { # battery LABEL OUTFILE
  local lab=$1 out=$2
  ( cd "$PT" && python3 probe.py "$lab" > "$out" 2>&1 )
  echo "$lab rc=$? $(date -u +%FT%TZ)"
  grep -aE "^$lab" "$out" | tail -6 | cut -c1-150
}

echo "--- P1: A1 battery (LIVE canonical, no restart) ---"
battery KMLA1 "$W/a1-probe.out"

echo "--- P2: stop canonical (TERM via pidfile, 30s, KILL) ---"
OP=$(cat "$PIDF" 2>/dev/null); echo "stopping pid=$OP at $(date -u +%FT%TZ)"
if [ -n "$OP" ]; then
  kill "$OP" 2>/dev/null
  for i in $(seq 1 30); do kill -0 "$OP" 2>/dev/null || break; sleep 1; done
  kill -0 "$OP" 2>/dev/null && { kill -9 "$OP"; sleep 3; }
fi
sleep 3
screen -S serve-inferzero -X quit 2>/dev/null; screen -wipe >/dev/null 2>&1
echo "stopped at $(date -u +%FT%TZ)"

echo "--- P3: launch B (branch build, ARC_MOE_ASCT_X=1, screen serve-lane-kml) ---"
: > "$BLOG"
screen -dmS serve-lane-kml bash -c "cd '$SRC' && ARC_MOE_ASCT_X=1 '$SRC/zero-launcher.sh' $BASE -- --session-cache-gb 4 --session-dir /dev/shm/zero-sessions 2>&1 | tee -a '$BLOG'"
READY=0
for i in $(seq 1 72); do
  sleep 5
  if curl -s -m 3 http://127.0.0.1:8080/health 2>/dev/null | grep -q '"status":"ok"'; then
    npid=$(pgrep -f "serverz -m" | head -1)
    [ -n "$npid" ] && echo "$npid" > "$BPIDF"
    echo "B READY ~$((i*5))s pid=$npid at $(date -u +%FT%TZ)"; READY=1; break
  fi
done
if [ "$READY" != 1 ]; then echo "B-READY-FAIL at $(date -u +%FT%TZ)"; tail -12 "$BLOG"; fi

echo "--- P4: B startup/plan/fit lines ---"
grep -aE "starting:|switches set|loaded in|memory \(|RAM tier|expert file|ctx auto:|chunk|options:|moe_rg on XMX|one scale a column|ARC_MOE_ASCT|does not fit|fit:" "$BLOG" 2>/dev/null | awk '!seen[$0]++' | cut -c1-200 | head -18

if [ "$READY" = 1 ]; then
  echo "--- P5: B1 battery ---"
  battery KMLB1 "$W/b1-probe.out"
  echo "--- P6: B2 battery (same arm, reproducibility) ---"
  battery KMLB2 "$W/b2-probe.out"
fi

echo "--- P7: END-UP: stop B, restore canonical ---"
BP=$(cat "$BPIDF" 2>/dev/null); echo "stopping B pid=$BP at $(date -u +%FT%TZ)"
if [ -n "$BP" ]; then
  kill "$BP" 2>/dev/null
  for i in $(seq 1 30); do kill -0 "$BP" 2>/dev/null || break; sleep 1; done
  kill -0 "$BP" 2>/dev/null && { kill -9 "$BP"; sleep 3; }
fi
sleep 3
screen -S serve-lane-kml -X quit 2>/dev/null; screen -wipe >/dev/null 2>&1
bash "$HOME/chunk8192-ab-20261229/serve-screen-master.sh" --ctx 262144 > "$W/restore.log" 2>&1
echo "restore rc=$? at $(date -u +%FT%TZ)"
grep -aE "READY|READY-FAIL|start lines|loaded in|chunk" "$W/restore.log" | head -6
echo "--- restore verification ---"
curl -s -m 5 http://localhost:8080/health; echo
NP=$(pgrep -x serverz | head -1); CP=$(cat "$PIDF" 2>/dev/null)
echo "serverz pid=$NP pidfile=$CP match=$([ -n "$NP" ] && [ "$NP" = "$CP" ] && echo YES || echo NO)"
curl -s -m 4 http://localhost:8080/props | head -c 220; echo
df -h /home | tail -1; free -g | head -2

echo "--- P8: A2 battery (restored canonical) ---"
battery KMLA2 "$W/a2-probe.out"

echo "--- P9: co-tenancy + stamps ---"
echo "cached>0 rows in probe outputs (external traffic if not the probes'):"
grep -a "cached [1-9]" "$W"/*-probe.out 2>/dev/null | head -8 | cut -c1-160
echo "(empty above = clean)"
echo "server.log POST lines during window:"
grep -a "POST /v1" "$SLOG" 2>/dev/null | tail -12 | cut -c1-120
echo "=== KML WINDOW DONE $(date -u +%FT%TZ) ==="