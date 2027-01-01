#!/bin/bash
# Master side-build A/B window (rule: DECISION-RULE-master-sidebuild-20270101.txt, pre-committed).
# Stop .31.02 (planned, watchdog-blocked) -> launch master side-build on :8080 in screen session
# serve-side-ab (side pidfile/console; official untouched) -> ready-wait -> capture start lines
# (version + effective plan) -> probe.py battery (MASTERAB) -> leave side running for the verdict.
set -u
LANE=$HOME/inferzero-master-ab-20270101
SRC=$LANE/src
PT=$HOME/arc-infer-serving/prefill-tuning-20261221
M=~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
PIDF=$LANE/side-server.pid
SNAME=serve-side-ab
CLOG=$LANE/side-console.log
OFFPIDF=$HOME/arc-infer-serving/inferzero-server.pid

echo "=== SIDE WINDOW START $(date -u +%FT%TZ) ==="
echo "SHA under test: $(git -C $SRC rev-parse HEAD 2>/dev/null)"
git -C $SRC log -1 --format="%h | %ad | %s" --date=iso 2>/dev/null | cut -c1-120
df -h /home | tail -1; free -g | head -2 | tail -1

if [ -x "$SRC/zero-launcher.sh" ]; then MODE=launcher; else MODE=direct; fi
echo "launch mode: $MODE"

OLD=$(cat $OFFPIDF 2>/dev/null)
echo "stopping official pid=$OLD (planned; watchdog-blocked)"
[ -n "$OLD" ] && kill $OLD 2>/dev/null
for i in $(seq 1 30); do [ -z "$OLD" ] && break; kill -0 $OLD 2>/dev/null || break; sleep 1; done
[ -n "$OLD" ] && kill -0 $OLD 2>/dev/null && { kill -9 $OLD; sleep 3; }
sleep 3
screen -S $SNAME -X quit 2>/dev/null; screen -wipe >/dev/null 2>&1
: > "$CLOG"

if [ "$MODE" = launcher ]; then
  screen -dmS $SNAME bash -c "cd '$SRC' && '$SRC/zero-launcher.sh' --model $M --host 0.0.0.0 --port 8080 --mode fast --no-browser --yes --ctx 262144 2>&1 | tee -a '$CLOG'"
else
  screen -dmS $SNAME bash -c "cd '$SRC' && ARC_FN_PRECISE=0 '$SRC/bin/serverz' -m $M --host 0.0.0.0 --port 8080 --ctx 262144 --think-budget 8192 2>&1 | tee -a '$CLOG'"
fi

READY=0
for i in $(seq 1 72); do
  sleep 5
  if curl -s -m 3 http://127.0.0.1:8080/health 2>/dev/null | grep -q '"status":"ok"'; then
    npid=$(pgrep -x serverz | head -1)
    [ -n "$npid" ] && echo "$npid" > $PIDF
    echo "SIDE READY after ~$((i*5))s pid=$npid"; READY=1; break
  fi
done
if [ "$READY" != 1 ]; then echo "SIDE READY-FAIL $(date -u +%FT%TZ)"; tail -10 "$CLOG"; exit 1; fi
sleep 2
echo "=== side start lines ==="
grep -aE "starting:|switches set|loaded in|options:|mode:|inferzero 20|RAM tier|expert file|chunk|mixer|version" "$CLOG" 2>/dev/null | awk '!seen[$0]++' | cut -c1-200 | head -18
echo "=== props ==="; curl -s -m 4 http://127.0.0.1:8080/props | head -c 220; echo
echo "=== smoke ==="; curl -s -m 90 http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"Reply with exactly: ok"}],"max_tokens":8,"temperature":0}' | head -c 180; echo
echo "=== probe battery (MASTERAB) $(date -u +%FT%TZ) ==="
python3 "$PT/probe.py" MASTERAB > "$LANE/masterab-probe.out" 2>&1
echo "probe rc=$? $(date -u +%FT%TZ)"
grep -aE "^MASTERAB|prompt .* tok" "$LANE/masterab-probe.out" | tail -10 | cut -c1-190
echo "=== side left running; screen: ==="; screen -ls 2>/dev/null | grep -a $SNAME
echo "=== SIDE WINDOW DONE $(date -u +%FT%TZ) — verdict + END-UP are post-data ==="
