#!/bin/bash
# Quality-compare + switch-to-master window (user: "run the quality compare" + "then switch to master").
# Criteria pre-committed in QUALITY-COMPARE-CRITERIA-20270101.txt. A: ref-capture (.31.02 live, no downtime)
# B: stop .31.02 -> serve-screen-master.sh (screen serve-inferzero) C: verify+startup lines
# D: master-capture E: diff+verdict; HARD-FAIL => auto-rollback to .31.02 inside the window.
set -u
L=$HOME/inferzero-master-ab-20270101
PIDF=$HOME/arc-infer-serving/inferzero-server.pid
LOGC=$HOME/arc-infer-serving/screen-console-inferzero.log
echo "=== QUALITY-SWITCH WINDOW START $(date -u +%FT%TZ) ==="
echo "master SHA: $(git -C $L/src rev-parse HEAD 2>/dev/null)"
echo "--- PHASE A: ref capture vs live .31.02 (pid $(cat $PIDF 2>/dev/null)) ---"
curl -s -m 4 http://127.0.0.1:8080/props | head -c 130; echo
python3 $L/quality_harness.py REF $L/quality-ref.jsonl
echo "--- PHASE B: stop .31.02, start master ---"
OP=$(cat $PIDF 2>/dev/null)
[ -n "$OP" ] && kill $OP 2>/dev/null
for i in $(seq 1 30); do [ -z "$OP" ] && break; kill -0 $OP 2>/dev/null || break; sleep 1; done
[ -n "$OP" ] && kill -0 $OP 2>/dev/null && { kill -9 $OP; sleep 3; }
sleep 3
screen -S serve-inferzero -X quit 2>/dev/null; screen -wipe >/dev/null 2>&1
: > "$LOGC"
bash $HOME/chunk8192-ab-20261229/serve-screen-master.sh --ctx 262144 2>&1 | tail -5
echo "--- PHASE C: verify master ---"
for i in $(seq 1 72); do sleep 5; curl -s -m 3 http://127.0.0.1:8080/health 2>/dev/null | grep -q '"status":"ok"' && { echo "master READY ~$((i*5))s"; break; }; done
echo "pidfile=$(cat $PIDF 2>/dev/null) serverz=[$(pgrep -x serverz | tr '\n' ' ')]"
curl -s -m 4 http://127.0.0.1:8080/props | head -c 160; echo
grep -aE "loaded in|chunk|options:|mode:|inferzero 20" "$LOGC" 2>/dev/null | awk '!seen[$0]++' | cut -c1-170 | head -5
echo "--- PHASE D: master capture ---"
python3 $L/quality_harness.py MASTER $L/quality-master.jsonl
echo "--- PHASE E: diff + verdict ---"
VOUT=$L/quality-diff-out.txt
python3 $L/quality_diff.py $L/quality-ref.jsonl $L/quality-master.jsonl 2>&1 | tee "$VOUT"
V=$(grep -o "QUALITY-COMPARE: [A-Z-]*" "$VOUT" | head -1 | awk '{print $2}')
echo "verdict-token=[$V]"
if [ "$V" = "HARD-FAIL" ]; then
  echo "=== AUTO-ROLLBACK: master hard-failed quality; restoring .31.02 ==="
  MP=$(cat $PIDF 2>/dev/null); [ -n "$MP" ] && kill $MP 2>/dev/null
  for i in $(seq 1 30); do [ -z "$MP" ] && break; kill -0 $MP 2>/dev/null || break; sleep 1; done
  [ -n "$MP" ] && kill -0 $MP 2>/dev/null && { kill -9 $MP; sleep 3; }
  sleep 3; screen -S serve-inferzero -X quit 2>/dev/null; : > "$LOGC"
  bash $HOME/chunk8192-ab-20261229/serve-screen.sh --ctx 262144 2>&1 | tail -4
fi
echo "=== final state ==="; curl -s -m 4 http://127.0.0.1:8080/health | head -c 80; echo
echo "pidfile=$(cat $PIDF 2>/dev/null)"; grep -a "engine tree\|inferzero-2026\|master" "$LOGC" 2>/dev/null | head -2 | cut -c1-140
echo "=== QUALITY-SWITCH WINDOW DONE $(date -u +%FT%TZ) ==="
