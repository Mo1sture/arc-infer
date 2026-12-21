#!/bin/bash
# Winner restart: stop current (S3/fallback) -> start S1 config (--ctx 131072) -> verify -> note.
# Fallback to baseline (ctx auto) if the winner never becomes ready. Synchronous; server detaches via setsid.
set -u
D=$HOME/arc-infer-serving/prefill-tuning-20261221
T=$HOME/inferzero-xunpack-20261221/inferzero-2026.12.21.04-fc1d1a84-linux-x64
M=~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
PIDF=$HOME/arc-infer-serving/inferzero-server.pid
ZL=$T/zero-launcher.sh
BASE="--model $M --host 0.0.0.0 --port 8080 --no-opt fn_precise --no-webui --no-browser --yes"

echo "=== stopping current (pid $(cat $PIDF 2>/dev/null)) ==="
OLD=$(cat $PIDF 2>/dev/null)
if [ -n "$OLD" ]; then
  kill $OLD 2>/dev/null
  for i in $(seq 1 30); do kill -0 $OLD 2>/dev/null || break; sleep 1; done
  kill -0 $OLD 2>/dev/null && { kill -9 $OLD; sleep 3; }
fi
sleep 3

launch() { # $1=logbase, rest = extra serverz args
  local lg=$D/$1.log; : > "$lg"; shift
  ( cd $T && setsid nohup $ZL $BASE "$@" >> "$lg" 2>&1 & )
  local i
  for i in $(seq 1 48); do
    sleep 5
    if curl -s -m 3 http://127.0.0.1:8080/health 2>/dev/null | grep -q '"status":"ok"'; then
      local npid; npid=$(pgrep -f "serverz -m" | head -1)
      [ -n "$npid" ] && echo "$npid" > $PIDF
      echo "READY $1 after ~$((i*5))s pid=$npid"
      return 0
    fi
  done
  echo "READY-FAIL $1"; tail -4 "$lg"; return 1
}

echo "=== launching WINNER (campaign S1: --ctx 131072, chunk auto, JIT) ==="
if launch launch-WINNER --ctx 131072; then
  FINAL=launch-WINNER
else
  echo "=== winner failed -> FALLBACK baseline (ctx auto) ==="
  launch launch-FALLBACK && FINAL=launch-FALLBACK || { echo "SERVING DOWN - MANUAL INTERVENTION NEEDED"; exit 1; }
fi
sleep 2
W=$D/$FINAL.log
echo "=== start lines ($FINAL) ==="
grep -E "starting:|switches set|loaded in|memory \(" "$W" 2>/dev/null | awk '!seen[$0]++' | cut -c1-240
echo "=== props ==="
curl -s -m 4 http://127.0.0.1:8080/props | head -c 240; echo
echo "=== smoke (short gen) ==="
curl -s -m 90 http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Reply with exactly: ok"}],"max_tokens":8,"temperature":0}' | head -c 320; echo
echo "=== serving note ==="
cat > $HOME/arc-infer-serving/SERVING-NOTE-20261221.txt <<NOTE
SERVING NOTE 2026-12-21 (updated $(date -u '+%H:%MZ'), prefill-tuning campaign)
Engine: inferzero 2026.12.21.04 (fc1d1a84), FAST mode (ARC_FN_PRECISE=0), Qwen4-35B-A3B UD-IQ2_XXS.
CONFIG (winner = campaign S1; pre-committed decision rule, passed all guards):
  zero-launcher.sh --model <part-1.gguf> --host 0.0.0.0 --port 8080 --no-opt fn_precise --no-webui --no-browser --yes --ctx 131072
  Effective: ctx 131072 (was 237568 via auto), chunk 2048, W8 just-in-time weights, QSA on, session-cache 8G, think-budget 8192.
  Measured (cold, serving path): 106K prefill 759.6 t/s (baseline 685.4, +10.8%), 36K 881.3 (+13%), gen@106K 45.89 t/s (+18%).
ALTERNATIVE on the table (user decision, NOT adopted): S2 = --ctx 131072 --chunk 8192: 106K prefill 847.7 (+23.7% vs baseline)
  but gen@106K 35.26 (-9% vs baseline, -23% vs S1; trips the pre-committed gen guard; single 64-tok sample, noise band ~5%).
Records: host ~/arc-infer-serving/prefill-tuning-20261221/ + repo results/inferzero-prefill-tuning-20261221/.
Process: pidfile ~/arc-infer-serving/inferzero-server.pid; logs ~/.inferzero/logs/server.log + $FINAL.log. Stop = TERM the pidfile pid.
NOTE
echo "note written: $FINAL config, pid $(cat $PIDF 2>/dev/null)"
echo "=== RESTART-SUMMARY-DONE ==="
