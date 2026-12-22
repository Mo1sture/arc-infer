#!/bin/bash
# ctx-256K restart (user directive: "maintain long prefix. ideally 256k"):
# stop current -> start --ctx 262144 (fallback: --ctx auto = engine fit optimum 237,568) -> verify -> note.
set -u
D=$HOME/arc-infer-serving/prefill-tuning-20261221
T=$HOME/inferzero-xunpack-20261221/inferzero-2026.12.21.04-fc1d1a84-linux-x64
M=~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
PIDF=$HOME/arc-infer-serving/inferzero-server.pid
ZL=$T/zero-launcher.sh
BASE="--model $M --host 0.0.0.0 --port 8080 --no-opt fn_precise --no-webui --no-browser --yes"

echo "=== expanding probe text for the deep shape ==="
head -c 800000 $T/CHANGELOG.md > $D/probe-text.txt
wc -c $D/probe-text.txt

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
      local npid; npid=$(pgrep -f "serve[r]z -m" | head -1)
      [ -n "$npid" ] && echo "$npid" > $PIDF
      echo "READY $1 after ~$((i*5))s pid=$npid"
      return 0
    fi
  done
  echo "READY-FAIL $1"; tail -6 "$lg"; return 1
}

echo "=== trying --ctx 262144 ==="
if launch launch-CTX256K --ctx 262144; then
  FINAL=launch-CTX256K
else
  echo "=== 262144 failed -> FALLBACK --ctx auto (engine fit optimum, proven 237,568) ==="
  if launch launch-CTXFALLBACK --ctx auto; then FINAL=launch-CTXFALLBACK; else echo "SERVING DOWN - MANUAL INTERVENTION NEEDED"; exit 1; fi
fi
sleep 2
W=$D/$FINAL.log
echo "=== start lines ($FINAL) ==="
grep -aE "starting:|switches set|loaded in|memory \(|RAM tier|expert file|ctx auto:|chunk" "$W" 2>/dev/null | awk '!seen[$0]++' | cut -c1-240 | head -16
echo "=== props ==="
curl -s -m 4 http://127.0.0.1:8080/props | head -c 220; echo
echo "=== smoke ==="
curl -s -m 90 http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Reply with exactly: ok"}],"max_tokens":8,"temperature":0}' | head -c 280; echo
echo "=== serving note ==="
CTXV=$(curl -s -m 4 http://127.0.0.1:8080/props 2>/dev/null | grep -oE '"n_ctx":[0-9]+' | head -1)
CTXFLAG="--ctx auto"
[ "$FINAL" = "launch-CTX256K" ] && CTXFLAG="--ctx 262144"
cat > $HOME/arc-infer-serving/SERVING-NOTE-20261221.txt <<NOTE
SERVING NOTE 2026-12-21 (updated $(date -u '+%H:%MZ'), ctx-256K directive: "maintain long prefix. ideally 256k")
Engine: inferzero 2026.12.21.04 (fc1d1a84), FAST mode (ARC_FN_PRECISE=0), Qwen4-35B-A3B UD-IQ2_XXS.
CONFIG: zero-launcher.sh --model <part-1> --host 0.0.0.0 --port 8080 --no-opt fn_precise --no-webui --no-browser --yes $CTXFLAG
Effective: $CTXV (previous: 131072 = prefill-tuning S1 winner; 237568 = original auto), chunk per start line, W8 JIT, QSA on, session-cache 8G, think-budget 8192.
Trade recorded: cold-prefill speed vs context headroom (campaign: 131K=759.6 t/s@106K cold, 237K=685.4) — user chose headroom ("maintain long prefix. ideally 256k").
Records: results/inferzero-prefill-tuning-20261221/ + host ~/arc-infer-serving/prefill-tuning-20261221/.
Process: pidfile $PIDF (pid $(cat $PIDF 2>/dev/null)); log $W; stop = TERM the pidfile pid.
NOTE
echo "note written: $FINAL $CTXV pid $(cat $PIDF 2>/dev/null)"
echo "=== RESTART256-DONE ==="
