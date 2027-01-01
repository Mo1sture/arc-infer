#!/bin/bash
# Launch inferzero serving INSIDE a persistent screen session (user request 2026-12-29:
# "can we serve in a screen session so i can log in and view the console?").
# Usage: serve-screen.sh [extra serverz args...]   e.g.  serve-screen.sh --ctx 262144 [--chunk 8192]
# Structure proven from restart256.sh; the detached-setsid wrapper is swapped for screen -dmS.
# Semantics: console = live in screen (attach: screen -r serve-inferzero); ALSO tee'd to a
# persisted console log. Engine stats log (~/.inferzero/logs/server.log) unchanged. Stop =
# TERM the pidfile pid (session closes when the server exits). pidfile/health/props unchanged.
set -u
T=$HOME/inferzero-master-ab-20270101/src # 2027-01-01: engine = master 2ea2962 side-build (preference-call adoption, quality-conditional); was .31.02/a79b15e8; rollback tree: ~/inferzero-xunpack-20261221/inferzero-2026.12.21.04-fc1d1a84-linux-x64
M=~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
PIDF=$HOME/arc-infer-serving/inferzero-server.pid
ZL=$T/zero-launcher.sh
SNAME=serve-inferzero
CLOG=$HOME/arc-infer-serving/screen-console-inferzero.log
BASE="--model $M --host 0.0.0.0 --port 8080 --mode fast --no-browser --yes"

command -v screen >/dev/null 2>&1 || { echo "screen NOT FOUND on host"; exit 1; }
: > "$CLOG"   # fresh console log per instance

echo "=== stopping current (pid $(cat $PIDF 2>/dev/null)) ==="
OLD=$(cat $PIDF 2>/dev/null)
if [ -n "$OLD" ]; then
  kill $OLD 2>/dev/null
  for i in $(seq 1 30); do kill -0 $OLD 2>/dev/null || break; sleep 1; done
  kill -0 $OLD 2>/dev/null && { kill -9 $OLD; sleep 3; }
fi
sleep 3
screen -S "$SNAME" -X quit 2>/dev/null
screen -wipe >/dev/null 2>&1

echo "=== launching in screen session '$SNAME' (args:$*) ==="
screen -dmS "$SNAME" bash -c "cd '$T' && '$ZL' $BASE $* 2>&1 | tee -a '$CLOG'"

for i in $(seq 1 72); do
  sleep 5
  if curl -s -m 3 http://127.0.0.1:8080/health 2>/dev/null | grep -q '"status":"ok"'; then
    npid=$(pgrep -f "serverz -m" | head -1)
    [ -n "$npid" ] && echo "$npid" > $PIDF
    echo "READY (screen) after ~$((i*5))s pid=$npid"
    break
  fi
  if [ "$i" = 72 ]; then echo "READY-FAIL (screen)"; tail -8 "$CLOG"; exit 1; fi
done
sleep 2

echo "=== start lines ==="
grep -aE "starting:|switches set|loaded in|memory \(|RAM tier|expert file|ctx auto:|chunk" "$CLOG" 2>/dev/null | awk '!seen[$0]++' | cut -c1-220 | head -14
echo "=== props ==="; curl -s -m 4 http://127.0.0.1:8080/props | head -c 220; echo
echo "=== smoke ==="; curl -s -m 90 http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Reply with exactly: ok"}],"max_tokens":8,"temperature":0}' | head -c 200; echo
echo "=== screen state ==="
# clear phantom client state (screen 4.09 showed "(Attached)" at creation-check once; -d is a
# no-op when genuinely detached) so `screen -r` works cleanly for the user
screen -d "$SNAME" 2>/dev/null
screen -wipe >/dev/null 2>&1
screen -ls 2>/dev/null | grep -a "$SNAME" || echo "(session not listed - investigate)"

CTXV=$(curl -s -m 4 http://127.0.0.1:8080/props 2>/dev/null | grep -oE '"n_ctx":[0-9]+' | head -1)
cat > $HOME/arc-infer-serving/SERVING-NOTE-20261221.txt <<NOTE
SERVING NOTE (updated $(date -u '+%F %H:%MZ') — SCREEN MIGRATION, user request 2026-12-29; supersedes prior note)
Engine: inferzero master-2ea2962 (preference-call adoption 2027-01-01; rollback = .31.02/a79b15e8 via serve-screen.sh), FAST mode (--mode fast / ARC_FN_PRECISE=0), Qwen4-35B-A3B UD-IQ2_XXS.
RUNS IN: screen session "$SNAME". View console: ssh in, then: screen -r $SNAME  (multi-attach: screen -x $SNAME · list: screen -ls · detach: Ctrl-A D).
Console also persisted at: $CLOG · engine stats: ~/.inferzero/logs/server.log (unchanged - the real stats feed).
CONFIG: $ZL $BASE $*
Effective: $CTXV · W8 JIT · QSA on · session-cache 8G · think-budget 8192.
Process: pidfile $PIDF (pid $(cat $PIDF 2>/dev/null)); stop = TERM the pidfile pid (screen session closes when the server exits; session alive <=> server alive).
History: pre-migration instances ran detached (setsid nohup) with launch-*.log per config; A/B campaign records in repo results/ + host lane dirs.
NOTE
echo "note written: screen $SNAME $CTXV pid $(cat $PIDF 2>/dev/null)"
echo "=== SCREEN-SERVE-DONE ==="
