#!/bin/bash
# Master side-build A/B RERUN window (addendum pre-committed pre-data; co-tenancy-free reproduction arm).
# Stop .31.02 -> launch side build (screen serve-side-ab) -> ready -> capture -> smoke -> probe MASTERAB2
# -> co-tenancy check -> leave side running. Verdict + END-UP are post-data.
set -u
L=$HOME/inferzero-master-ab-20270101
SRC=$L/src
PT=$HOME/arc-infer-serving/prefill-tuning-20261221
M=~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
SNAME=serve-side-ab
CLOG=$L/side-console2.log
OFFPIDF=$HOME/arc-infer-serving/inferzero-server.pid

echo "=== RERUN WINDOW START $(date -u +%FT%TZ) ==="
echo "SHA under test: $(git -C $SRC rev-parse HEAD 2>/dev/null)"
df -h /home | tail -1

OLD=$(cat $OFFPIDF 2>/dev/null)
echo "stopping official pid=$OLD (planned; watchdog-blocked)"
[ -n "$OLD" ] && kill $OLD 2>/dev/null
for i in $(seq 1 30); do [ -z "$OLD" ] && break; kill -0 $OLD 2>/dev/null || break; sleep 1; done
[ -n "$OLD" ] && kill -0 $OLD 2>/dev/null && { kill -9 $OLD; sleep 3; }
sleep 3
screen -S $SNAME -X quit 2>/dev/null; screen -wipe >/dev/null 2>&1
: > "$CLOG"

echo "=== launching side build ==="
screen -dmS $SNAME bash -c "cd '$SRC' && '$SRC/zero-launcher.sh' --model $M --host 0.0.0.0 --port 8080 --mode fast --no-browser --yes --ctx 262144 2>&1 | tee -a '$CLOG'"

READY=0
for i in $(seq 1 72); do
  sleep 5
  if curl -s -m 3 http://127.0.0.1:8080/health 2>/dev/null | grep -q '"status":"ok"'; then
    npid=$(pgrep -x serverz | head -1)
    [ -n "$npid" ] && echo "$npid" > $L/side-server.pid
    echo "SIDE READY after ~$((i*5))s pid=$npid"; READY=1; break
  fi
done
if [ "$READY" != 1 ]; then echo "SIDE READY-FAIL $(date -u +%FT%TZ)"; tail -10 "$CLOG"; exit 1; fi
sleep 2
echo "=== side start lines ==="
grep -aE "starting:|switches set|loaded in|options:|mode:|inferzero 20|RAM tier|expert file|chunk|mixer|experimental|kernels warmed" "$CLOG" 2>/dev/null | awk '!seen[$0]++' | cut -c1-190 | head -14
echo "=== props ==="; curl -s -m 4 http://127.0.0.1:8080/props | head -c 220; echo
echo "=== smoke (first request; JIT consumed here — symmetric with both prior runs) ==="
curl -s -m 120 http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"Reply with exactly: ok"}],"max_tokens":8,"temperature":0}' | head -c 150; echo
echo "=== probe MASTERAB2 start $(date -u +%FT%TZ) ==="
cd $PT && python3 probe.py MASTERAB2 > $L/masterab2-probe.out 2>&1
echo "probe rc=$? $(date -u +%FT%TZ)"
grep -aE "^MASTERAB2|prompt .* tok" $L/masterab2-probe.out | tail -12 | cut -c1-190
echo "=== co-tenancy check: external requests during the window? ==="
grep -a "cached [1-9]" $L/masterab2-probe.out | head -4 | cut -c1-170
echo "(cached>0 lines above = NOT our cache-busted probes = co-tenancy; empty = clean window)"
grep -a "POST /v1" $HOME/.inferzero/logs/server.log | tail -6 | cut -c1-130
echo "=== side left running; screen: ==="; screen -ls 2>/dev/null | grep -a $SNAME
echo "=== RERUN WINDOW DONE $(date -u +%FT%TZ) — verdict + END-UP are post-data ==="
