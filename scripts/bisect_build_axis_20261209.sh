#!/usr/bin/env bash
# bisect_build_axis_20261209.sh — determinism bisect STEP 2 (build axis):
# run the slice-parity fixture-protocol determinism check against the STOCK
# 12-08 pin build (0570c9701, ~/llama.cpp_stockpin/build-sycl) on tonight's
# kernel/window. Same protocol as bisect_sliceparity_20261209 (which ran the
# PATCHED tree): serve slice-parity via BIN= override + 3x64 greedy fixture +
# quiet-gated (the chunker may own the CPU between bursts — wait politely).
#
# Decision matrix (stamp which cell lands):
#   PASS  + quiet     -> the 5-patch series is causal (next: per-patch bisect)
#   DIVERGE + quiet   -> kernel/machine axis (config+series innocent)
#   PASS  + contended -> series-causal SUPPORTED (contention alone didn't
#                        break stock) — follow up clean when possible
#   DIVERGE + contended -> AMBIGUOUS — defer to a clean window
# Also verifies the PR #44 slot-state contract LIVE (save->erase->restore
# with action=query-param, filename=body; file must appear in the slot dir).
set -uo pipefail

CAMP="$HOME/arc-infer-campaign/bisect_build_axis_20261209"
OUT="$CAMP/out"; LOG="$CAMP/log"; mkdir -p "$OUT" "$LOG"
SCRIPTS="$HOME/arc-infer-campaign/quiet20261209r/scripts"
BIN="$HOME/llama.cpp_stockpin/build-sycl/bin"
SD="$SCRIPTS/serving_dev.sh"
EH="$SCRIPTS/eval_harness.py"
FIX="$SCRIPTS/tests/fixtures/ppl_sample.txt"
URL="http://127.0.0.1:8100"   # slice-parity port convention
SLOTDIR="$HOME/arc-infer-serving/slots"
QUIET_S=7.0
T0=$(date +%s)

stamp() { local m; m="[$(date -u +%FT%TZ)] $*"; echo "$m"; echo "$m" >> "$LOG/stages.log"; }
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
probe_ok() { local p; p="$(probe)"; python3 -c "import sys; sys.exit(0 if float('$p') <= $QUIET_S else 1)" && { echo "$p" >> "$LOG/probes.log"; return 0; } || { echo "$p" >> "$LOG/probes.log"; return 1; }; }

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

fail() { stamp "bisect2 FAILED rc=$1"; echo "$1" > "$CAMP/rc"; date -u +%FT%TZ > "$CAMP/done"; exit "$1"; }

# --- quiet gate: 2 consecutive quiet probes (poll 180s, max ~45 min) -------
consec=0; tries=0
while [ "$tries" -lt 15 ]; do
  tries=$((tries+1))
  if probe_ok; then
    consec=$((consec+1)); stamp "window probe QUIET ($consec/2) attempt=$tries"
    [ "$consec" -ge 2 ] && break
  else
    p="$(tail -1 "$LOG/probes.log")"
    consec=0; stamp "window probe contended (${p}s) attempt=$tries — wait 180s"
  fi
  sleep 180
done
[ "$consec" -ge 2 ] || { stamp "WINDOW-NEVER-OPENED after ~45min — rc=3 (defer; record contended-cell if desired)"; echo 3 > "$CAMP/rc"; date -u +%FT%TZ > "$CAMP/done"; exit 3; }
WINDOW="quiet"
stamp "WINDOW OPEN ($WINDOW) — bisect step 2 starting"

# --- preflight: stock binary present + mainline untouched -------------------
[ -x "$BIN/llama-server" ] || fail 2
stockpin="$(git -C "$HOME/llama.cpp_stockpin" rev-parse --short HEAD)"
mainpin="$(git -C "$HOME/llama.cpp_mainline" describe --tags 2>/dev/null || echo unknown)"
stamp "start stockpin=$stockpin mainline=$mainpin kernel=$(uname -r) fixture=$(sha256sum "$FIX" | cut -c1-16) probe=$(tail -1 "$LOG/probes.log")s profile=slice-parity url=$URL"

bash "$SD" stop >> "$LOG/preflight.log" 2>&1 || true   # insurance (explicit-PID)
probe > "$OUT/probe_before.txt" 2>&1

# --- serve: slice-parity against the STOCK build ----------------------------
BIN="$BIN" PROFILE=slice-parity bash "$SD" serve > "$OUT/serve.log" 2>&1 || { stamp "serve FAILED"; PROFILE=slice-parity bash "$SD" stop >> "$OUT/serve.log" 2>&1; fail 4; }
grep -q "READY: http://127.0.0.1:8100" "$OUT/serve.log" || { stamp "PORT MISMATCH — serve did not come up on :8100"; PROFILE=slice-parity bash "$SD" stop >> "$OUT/serve.log" 2>&1; fail 5; }
{ grep -E "config=|GGML_SYCL_ENABLE_GRAPH" "$OUT/serve.log" | head -3; echo "BIN=$BIN stockpin=$stockpin"; } > "$OUT/env_stamp.txt" 2>&1 || true

# --- determinism: fixture protocol (identical to the patched-tree probes) ---
rc=0
python3 "$EH" determinism --url "$URL" --repeats 3 --n-predict 64 --prompt-file "$FIX" --out "$OUT/det.json" > "$OUT/det.log" 2>&1 || { rc=1; stamp "determinism FAILED (see det.json)"; }
verdict="$(python3 -c "import json;d=json.load(open('$OUT/det.json'));print(d['status'])" 2>/dev/null || echo unreadable)"

# --- slot-state contract LIVE verification (PR #44): save->erase->restore ---
# First put something in slot 0's prompt state, then round-trip.
curl -s --max-time 120 -X POST "$URL/completion" -H 'Content-Type: application/json' \
  -d '{"prompt":"Slot round-trip probe token sequence.","n_predict":8,"temperature":0,"seed":1234,"cache_prompt":false}' > "$OUT/slot_pre_gen.json" 2>&1
rm -f "$SLOTDIR/handoff_state.bin" 2>/dev/null
curl -s --max-time 60 -X POST "$URL/slots/0?action=save" -H 'Content-Type: application/json' \
  -d '{"filename":"handoff_state.bin"}' > "$OUT/slot_save.json" 2>&1
saved="$(ls -la "$SLOTDIR/handoff_state.bin" 2>/dev/null | awk '{print $5}')"
curl -s --max-time 60 -X POST "$URL/slots/0?action=erase" > "$OUT/slot_erase.json" 2>&1
erased="$(ls "$SLOTDIR/handoff_state.bin" 2>/dev/null | wc -l)"
curl -s --max-time 60 -X POST "$URL/slots/0?action=restore" -H 'Content-Type: application/json' \
  -d '{"filename":"handoff_state.bin"}' > "$OUT/slot_restore.json" 2>&1
restored_file="$(ls "$SLOTDIR/handoff_state.bin" 2>/dev/null | wc -l)"
{ echo "slot_verify: saved_bytes=${saved:-NONE} erased_gone=$([ "$erased" = "0" ] && echo yes || echo no) restore_file_back=$([ "$restored_file" = "1" ] && echo yes || echo no)"; } > "$OUT/slot_verify.txt" 2>&1
stamp "slot round-trip: $(cat "$OUT/slot_verify.txt")"

probe > "$OUT/probe_after.txt" 2>&1
PROFILE=slice-parity bash "$SD" stop >> "$OUT/serve.log" 2>&1
stamp "bisect2 done rc=$rc window=$WINDOW determinism=$verdict elapsed=$(( ($(date +%s)-T0)/60 ))min — interpret per the decision matrix (script header)"
echo "$rc" > "$CAMP/rc"; date -u +%FT%TZ > "$CAMP/done"
exit $rc