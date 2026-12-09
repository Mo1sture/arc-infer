#!/usr/bin/env bash
# mtp_refine_c.sh — arm C: stock config + MTP on + EXACT mtp_probe.sh request
# body (no temperature/seed, cache_prompt false). Isolates request sampling
# params as the variable separating the 15:44Z/12-07 MTP collapse (13.6/12.7
# t/s) from the 19:57Z healthy stock-config MTP (35.4 t/s, temp=0 seed=1234).
set -uo pipefail
DIR=$HOME/mtp-attribution-20261208; mkdir -p "$DIR"
LOG="$DIR/driver_refine.log"
M="$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
BIN="$HOME/llama.cpp_mainline/build-sycl/bin"
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }

dd if=/dev/zero of=/dev/shm/t1g bs=1M count=1024 2>/dev/null
t="$( { /usr/bin/time -f "%e %U %S" sha256sum /dev/shm/t1g; } 2>&1 >/dev/null )"
rm -f /dev/shm/t1g
log "sha_probe[pre-C]: $t"

pidf="$DIR/stock_c.pid"; slog="$DIR/stock_c.log"
( cd "$DIR"; setsid nohup "$BIN/llama-server" -m "$M" --jinja -ngl 99 --ctx-size 8192 \
  --host 127.0.0.1 --port 8099 -fa on --cache-type-k f16 --cache-type-v f16 -np 1 \
  --spec-type draft-mtp --spec-draft-n-max 2 > "$slog" 2>&1 </dev/null & echo $! > "$pidf.raw" )
raw="$(cat "$pidf.raw" 2>/dev/null)"; rp=""
if [ -n "$raw" ] && tr '\0' ' ' < "/proc/$raw/cmdline" 2>/dev/null | grep -q llama-server; then
  rp="$raw"
else
  rp="$(ps -eo pid=,args= | grep "[l]lama-server" | grep -F "$M" | awk '{print $1}' | head -1)"
fi
[ -n "$rp" ] || { log "PID resolve FAIL"; exit 1; }
echo "$rp" > "$pidf"; rm -f "$pidf.raw"; log "launched pid=$rp, waiting health…"
i=0; ok=0
while [ "$i" -lt 300 ]; do
  code="$(curl -s -o /tmp/_c_body -w '%{http_code}' --max-time 3 http://127.0.0.1:8099/health 2>/dev/null)" || code=000
  body="$(cat /tmp/_c_body 2>/dev/null)"
  if [ "$code" = 200 ] || printf '%s' "$body" | grep -qi ok; then ok=1; break; fi
  kill -0 "$rp" 2>/dev/null || break
  sleep 2; i=$((i+2))
done
if [ "$ok" != 1 ]; then log "health FAIL"; tail -5 "$slog" | tee -a "$LOG"; kill -INT "$rp" 2>/dev/null; exit 1; fi
log "healthy — firing EXACT mtp_probe.sh body (no temperature/seed)"

python3 - "$slog" <<'PY'
import json, sys, time, urllib.request
body = {"prompt": "Count from one to forty, one number per line.", "n_predict": 256, "cache_prompt": False}
req = urllib.request.Request("http://127.0.0.1:8099/completion",
                             data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.time()
with urllib.request.urlopen(req, timeout=600) as r:
    d = json.load(r)
wall = time.time() - t0
t = d.get("timings") or {}
dn, dms = t.get("predicted_n", 0), t.get("predicted_ms", 0) or 0
tps = dn / dms * 1000 if dms else 0.0
txt = (d.get("content") or "")[:80].replace("\n", "\\n")
print(f"[c_stock_on_nosample] decode: {dn} tok in {dms:.0f} ms = {tps:.1f} t/s wall {wall:.1f}s", flush=True)
print(f"[c] text head: {txt!r}", flush=True)
PY
log "sample rc=$?"
grep -a "acceptance" "$slog" | tail -3 | tee -a "$LOG" || log "no acceptance lines in server log"
kill -INT "$rp" 2>/dev/null; i=0
while [ "$i" -lt 30 ] && kill -0 "$rp" 2>/dev/null; do sleep 1; i=$((i+1)); done
kill -0 "$rp" 2>/dev/null && { kill -TERM "$rp" 2>/dev/null; sleep 3; }
rm -f "$pidf"
log "arm C done (stray: $(ps -eo args= | grep -c '[l]lama-server'))"
