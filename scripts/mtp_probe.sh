#!/usr/bin/env bash
# mtp_probe.sh — MTP speculative-decode probe on the B50 host (best-effort).
# Starts llama-server (SYCL) with a short-ctx serving config, once with
# --spec-type draft-mtp and once without, runs one timed generation through
# each, and reports prompt/decode tok/s from the server's own timings.
# If the model lacks MTP weights the server fails to start -> logged, not fatal.
# Usage: ./mtp_probe.sh   (env: MODEL, BIN, PORT, OUT_DIR)
set -uo pipefail
OUT="${OUT_DIR:-$HOME/arc-infer-baseline}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
BIN="${BIN:-$HOME/llama.cpp_mainline/build-sycl/bin}"
PORT="${PORT:-8099}"
mkdir -p "$OUT"
# nounset off around setvars (it references unset vars; a violation inside a
# sourced file kills the script silently under set -u — see run_baseline.sh).
set +u
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
# preflight: the 12-07 wedge incident made llama-server die with
# "can not find preferred GPU platform" — fail fast with a clear message.
# Capture-then-match (grep -q under pipefail can SIGPIPE-false-fail; see
# run_baseline.sh).
SL="$(sycl-ls 2>/dev/null)" || true
case "$SL" in
  *":gpu"*) ;;
  *) echo "MTP probe PREFLIGHT FAIL: no GPU in sycl-ls (wedged?)"; exit 1 ;;
esac

serve() { # <label> <extra server args...>
  local label="$1"; shift
  local log="$OUT/mtp_server_${label}.log"
  "$BIN/llama-server" -m "$MODEL" --jinja -ngl 99 --ctx-size 8192 \
    --host 127.0.0.1 --port "$PORT" -fa on --cache-type-k f16 --cache-type-v f16 \
    -np 1 "$@" > "$log" 2>&1 &
  local spid=$!
  local ok=0 i
  for i in $(seq 1 150); do
    curl -s "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -qi ok && { ok=1; break; }
    kill -0 "$spid" 2>/dev/null || break
    sleep 2
  done
  if [ "$ok" != 1 ]; then
    echo "MTP probe [$label]: server not ready in 300s — last log lines:"
    tail -5 "$log"
    kill "$spid" 2>/dev/null; wait "$spid" 2>/dev/null
    return 1
  fi
  local resp="$OUT/mtp_gen_${label}.json"
  curl -s "http://127.0.0.1:$PORT/completion" \
    -d '{"prompt":"Count from one to forty, one number per line.","n_predict":256,"cache_prompt":false}' \
    > "$resp"
  python3 - "$resp" "$label" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception as e:
    print(f"[{sys.argv[2]}] no parsable response: {e}"); sys.exit(0)
t = d.get("timings") or {}
pn, pms = t.get("prompt_n", 0), t.get("prompt_ms", 0) or 0
dn, dms = t.get("predicted_n", 0), t.get("predicted_ms", 0) or 0
print(f"[{sys.argv[2]}] prompt: {pn} tok in {pms:.0f} ms" + (f" = {pn/pms*1000:.1f} t/s" if pms else ""))
print(f"[{sys.argv[2]}] decode: {dn} tok in {dms:.0f} ms" + (f" = {dn/dms*1000:.1f} t/s" if dms else ""))
if not t:
    print(f"[{sys.argv[2]}] timings absent; raw keys: {sorted(d.keys())[:12]}")
PY
  kill "$spid" 2>/dev/null; wait "$spid" 2>/dev/null
  return 0
}

echo "== MTP probe: with draft-mtp =="
serve mtp_on --spec-type draft-mtp --spec-draft-n-max 2
echo "== MTP probe: control (no spec) =="
serve mtp_off
