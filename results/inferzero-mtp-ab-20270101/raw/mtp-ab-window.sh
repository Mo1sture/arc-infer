#!/bin/bash
# MTP A/B window (rule pre-committed above). P1 download Q4_K drafter -> P2 REF battery on the LIVE
# engine -> P3 stop + TREAT launch (--mtp, drafter next to model) -> P4 startup/plan/fit lines
# -> P5 TREAT battery -> P6 determinism spot-check + draft stats -> P7 co-tenancy check.
# TREAT left running; verdict + END-UP post-data.
set -u
L=$HOME/inferzero-master-ab-20270101
SRC=$L/src
M=~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
DRAFTER=$HOME/models/mtp-Qwen4-35B-A3B-Q4_K.gguf
PT=$HOME/arc-infer-serving/prefill-tuning-20261221
PIDF=$HOME/arc-infer-serving/inferzero-server.pid
CLOG=$L/mtp-console.log
echo "=== MTP WINDOW START $(date -u +%FT%TZ) ==="
echo "--- P1: download drafter (mtp-Qwen4-35B-A3B-Q4_K, expect ~1.58e9 bytes) ---"
curl -s -L -m 900 -o "$DRAFTER" "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf"
echo "curl rc=$? size=$(stat -c %s "$DRAFTER" 2>/dev/null)"
df -h /home | tail -1
echo "--- P2: REF battery on the LIVE engine (no restart; co-tenancy detected at P7) ---"
cd $PT && python3 probe.py MTPABREF > $L/mtpab-ref-probe.out 2>&1
echo "ref rc=$? $(date -u +%FT%TZ)"; grep -aE "^MTPABREF|prompt .* tok" $L/mtpab-ref-probe.out | tail -8 | cut -c1-175
echo "--- P3: stop live, launch TREAT (--mtp; drafter next to model = auto-found) ---"
OP=$(cat $PIDF 2>/dev/null); echo "stopping pid=$OP at $(date -u +%FT%TZ)"
[ -n "$OP" ] && kill $OP 2>/dev/null
for i in $(seq 1 30); do [ -z "$OP" ] && break; kill -0 $OP 2>/dev/null || break; sleep 1; done
[ -n "$OP" ] && kill -0 $OP 2>/dev/null && { kill -9 $OP; sleep 3; }
sleep 3
screen -S serve-side-mtp -X quit 2>/dev/null; screen -wipe >/dev/null 2>&1
: > "$CLOG"
screen -dmS serve-side-mtp bash -c "cd '$SRC' && '$SRC/zero-launcher.sh' --model '$M' --host 0.0.0.0 --port 8080 --mode fast --no-browser --yes --ctx 262144 --session-cache-gb 4 --mtp -- --session-dir /dev/shm/zero-sessions 2>&1 | tee -a '$CLOG'"
READY=0
for i in $(seq 1 72); do sleep 5; curl -s -m 3 http://127.0.0.1:8080/health 2>/dev/null | grep -q '"status":"ok"' && { npid=$(pgrep -x serverz | head -1); [ -n "$npid" ] && echo "$npid" > $L/mtp-server.pid; echo "TREAT READY ~$((i*5))s pid=$npid"; READY=1; break; }; done
[ "$READY" = 1 ] || { echo TREAT-READY-FAIL; tail -12 "$CLOG"; exit 1; }
sleep 2
echo "--- P4: TREAT startup lines (drafter found? plan? fit? cache? MTP state?) ---"
grep -aE "mtp|draft|drafter|loaded in|chunk|options:|mode:|RAM tier|expert file|GPU cache|session cache|fit|does not fit" "$CLOG" 2>/dev/null | awk '!seen[$0]++' | cut -c1-185 | head -18
echo "--- P5: TREAT battery ---"
cd $PT && python3 probe.py MTPABTREAT > $L/mtpab-treat-probe.out 2>&1
echo "treat rc=$? $(date -u +%FT%TZ)"; grep -aE "^MTPABTREAT|prompt .* tok" $L/mtpab-treat-probe.out | tail -8 | cut -c1-175
echo "--- P6: determinism spot-check (batball x2, temp0 — content-producing prompt) + draft stats ---"
P1=$(curl -s -m 120 http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. How much does the ball cost? Answer with the amount only."}],"max_tokens":96,"temperature":0}' | python3 -c "import json,sys; print(json.load(sys.stdin)['choices'][0]['message']['content'])" 2>/dev/null)
P2=$(curl -s -m 120 http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. How much does the ball cost? Answer with the amount only."}],"max_tokens":96,"temperature":0}' | python3 -c "import json,sys; print(json.load(sys.stdin)['choices'][0]['message']['content'])" 2>/dev/null)
if [ -n "$P1" ] && [ "$P1" = "$P2" ]; then echo "determinism: IDENTICAL (len ${#P1}: $P1)"; else echo "determinism: DIVERGED/EMPTY (len1=${#P1} len2=${#P2}) — informational"; fi
grep -aiE "draft|accept" $HOME/.inferzero/logs/server.log 2>/dev/null | tail -4 | cut -c1-170
echo "--- P7: co-tenancy check (cached>0 lines in probe outputs = external traffic) ---"
grep -a "cached [1-9]" $L/mtpab-ref-probe.out $L/mtpab-treat-probe.out 2>/dev/null | head -4 | cut -c1-160
echo "(empty above = clean windows)"
echo "=== TREAT left running (pid $(cat $L/mtp-server.pid 2>/dev/null)); verdict + END-UP post-data ==="
echo "=== MTP WINDOW DONE $(date -u +%FT%TZ) ==="
