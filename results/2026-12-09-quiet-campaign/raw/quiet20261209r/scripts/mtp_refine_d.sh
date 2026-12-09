#!/usr/bin/env bash
# mtp_refine_d.sh — stochastic-collapse test: ONE stock-config MTP-on server
# instance, 4 sequential completions: 3× exact no-seed body (arm-C style) +
# 1× temp=0 seed=1234 control (same-instance comparison). Per-run: length,
# t/s, text head; all acceptance lines dumped after. Discriminates
# trajectory-dependent collapse (a no-seed run hits ~13 t/s / long degenerate
# text) vs session-state collapse (all healthy here → 15:44/12-07 mode needs
# different state). Stops after 4 runs regardless of outcome.
set -uo pipefail
DIR=$HOME/mtp-attribution-20261208; mkdir -p "$DIR"
LOG="$DIR/driver_refine_d.log"
M="$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
BIN="$HOME/llama.cpp_mainline/build-sycl/bin"
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }

dd if=/dev/zero of=/dev/shm/t1g bs=1M count=1024 2>/dev/null
t="$( { /usr/bin/time -f "%e %U %S" sha256sum /dev/shm/t1g; } 2>&1 >/dev/null )"
rm -f /dev/shm/t1g
log "sha_probe[pre-D]: $t"

pidf="$DIR/stock_d.pid"; slog="$DIR/stock_d.log"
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
  code="$(curl -s -o /tmp/_d_body -w '%{http_code}' --max-time 3 http://127.0.0.1:8099/health 2>/dev/null)" || code=000
  body="$(cat /tmp/_d_body 2>/dev/null)"
  if [ "$code" = 200 ] || printf '%s' "$body" | grep -qi ok; then ok=1; break; fi
  kill -0 "$rp" 2>/dev/null || break
  sleep 2; i=$((i+2))
done
if [ "$ok" != 1 ]; then log "health FAIL"; tail -5 "$slog" | tee -a "$LOG"; kill -INT "$rp" 2>/dev/null; exit 1; fi
log "healthy — firing 3× no-seed + 1× temp0 control"

python3 - <<'PY' 2>&1 | tee -a "$LOG"
import json, time, urllib.request
P = "Count from one to forty, one number per line."
def fire(label, extra):
    body = {"prompt": P, "n_predict": 256, "cache_prompt": False}
    body.update(extra)
    req = urllib.request.Request("http://127.0.0.1:8099/completion",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            d = json.load(r)
    except Exception as e:
        print(f"[{label}] REQUEST FAIL: {type(e).__name__}: {e}", flush=True)
        return
    wall = time.time() - t0
    t = d.get("timings") or {}
    dn, dms = t.get("predicted_n", 0), t.get("predicted_ms", 0) or 0
    tps = dn / dms * 1000 if dms else 0.0
    txt = (d.get("content") or "")[:60].replace("\n", "\\n")
    print(f"[{label}] {dn} tok in {dms:.0f} ms = {tps:.1f} t/s (wall {wall:.1f}s) text={txt!r}", flush=True)
fire("d1_noseed", {})
fire("d2_noseed", {})
fire("d3_noseed", {})
fire("d4_temp0_ctl", {"temperature": 0, "seed": 1234})
PY
log "samples rc=$?"
echo "== all acceptance lines ==" | tee -a "$LOG"
grep -a "draft acceptance" "$slog" | tee -a "$LOG" || log "none"
kill -INT "$rp" 2>/dev/null; i=0
while [ "$i" -lt 30 ] && kill -0 "$rp" 2>/dev/null; do sleep 1; i=$((i+1)); done
kill -0 "$rp" 2>/dev/null && { kill -TERM "$rp" 2>/dev/null; sleep 3; }
rm -f "$pidf"
log "arm D done (stray: $(ps -eo args= | grep -c '[l]lama-server'))"
