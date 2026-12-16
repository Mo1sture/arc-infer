#!/usr/bin/env bash
# batch_first_smoke.sh — serve-batch profile smoke + ctx-split verification
# (lane C deliverable-1 host gate; design §1.3 ctx-split semantics + PRE-REG §12).
#
# Usage: batch_first_smoke.sh <profile-name>
#   serve (serving_dev.sh) -> /health -> bounded generation (trivial-kernel
#   proof, saved JSON) -> verify the server's reported n_ctx_slot == ctx_size/np
#   (the MEASURED ctx-split semantics: per-slot = ctx/np) -> stop (explicit PID).
#
# The ctx-split evidence is the server's OWN startup log line:
#   "load_model: initializing, n_slots = N, n_ctx_slot = M, ..."
# M must equal ctx_size / n_parallel (the profile's declared ctx_per_slot).
set -uo pipefail
PROF="${1:?usage: batch_first_smoke.sh <profile>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
YAML="$HERE/data/serving_profiles/$PROF.yaml"
[ -f "$YAML" ] || { echo "[smoke:$PROF] NO YAML $YAML"; exit 2; }
export OUT_DIR="${OUT_DIR:-$HOME/arc-infer-batch-first/out}"
export BIN="${BIN:-$HOME/llama.cpp_mainline/build-sycl/bin}"
export PROFILE="$PROF"
mkdir -p "$OUT_DIR"
read PORT CTX NP CPS <<<"$(python3 -c "import yaml,sys; s=yaml.safe_load(open(sys.argv[1]))['server']; print(s['port'], s['ctx_size'], s['n_parallel'], s.get('ctx_per_slot'))" "$YAML")"
EXPECT=$((CTX / NP))
echo "[smoke:$PROF] port=$PORT ctx=$CTX np=$NP ctx_per_slot=$CPS expect_per_slot=$EXPECT"

# --- serve (serving_dev.sh blocks until READY; server stays detached) ---
bash "$HERE/serving_dev.sh" serve > "$OUT_DIR/smoke-$PROF-serve.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  echo "[smoke:$PROF] SERVE FAIL rc=$rc"; tail -6 "$OUT_DIR/smoke-$PROF-serve.log"
  bash "$HERE/serving_dev.sh" stop >/dev/null 2>&1; exit 1
fi
cp -f "$OUT_DIR/server.log" "$OUT_DIR/smoke-$PROF-server.log" 2>/dev/null || true
H="$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "http://127.0.0.1:$PORT/health" 2>/dev/null)"
echo "[smoke:$PROF] health=$H"

# --- bounded generation (trivial-kernel proof); save raw JSON ---
curl -s --max-time 120 -X POST "http://127.0.0.1:$PORT/completion" -H 'Content-Type: application/json' \
  -d '{"prompt":"Reply with exactly the word: pong","n_predict":16,"temperature":0,"seed":1234,"cache_prompt":false,"stream":false}' \
  > "$OUT_DIR/smoke-$PROF-gen.json" 2>/dev/null
python3 -c "import json,sys; d=json.load(open(sys.argv[1])); t=d.get('timings') or {}; c=d.get('content') or ''; pn=t.get('predicted_n') or 0; pm=t.get('predicted_ms') or 0; sys.stdout.write('[smoke:%s] gen content=%r predicted_n=%s tps=%.2f %s\n' % (sys.argv[2], c[:40], pn, (pn*1000.0/pm if pm else -1.0), 'GEN_OK' if (c.strip() and pn>0) else 'GEN_EMPTY'))" \
  "$OUT_DIR/smoke-$PROF-gen.json" "$PROF"

# --- ctx-split verification from the server's own startup log ---
NSLOT="$(grep -oE 'n_slots = [0-9]+' "$OUT_DIR/smoke-$PROF-server.log" 2>/dev/null | tail -1 | grep -oE '[0-9]+$')"
NCTX="$(grep -oE 'n_ctx_slot = [0-9]+' "$OUT_DIR/smoke-$PROF-server.log" 2>/dev/null | tail -1 | grep -oE '[0-9]+$')"
echo "[smoke:$PROF] server reports n_slots=$NSLOT n_ctx_slot=$NCTX"
if [ -n "$NCTX" ] && [ "$NCTX" = "$EXPECT" ] && [ "$NSLOT" = "$NP" ]; then
  echo "[smoke:$PROF] CTX_SPLIT_OK per_slot=$NCTX == ctx/np=$EXPECT (slots=$NSLOT)"
  CS=OK
else
  echo "[smoke:$PROF] CTX_SPLIT_MISMATCH got_ctx=$NCTX expect=$EXPECT got_slots=$NSLOT expect_slots=$NP"
  CS=MISMATCH
fi

# --- stop (explicit PID, never pkill) ---
bash "$HERE/serving_dev.sh" stop > "$OUT_DIR/smoke-$PROF-stop.log" 2>&1
sleep 2
echo "[smoke:$PROF] DONE health=$H ctx_split=$CS"