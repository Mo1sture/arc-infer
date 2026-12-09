#!/usr/bin/env bash
# slot_verify_20261209.sh — LIVE verification of the PR #44 slot-state
# contract (action = query param, filename = JSON body, erase bodyless)
# against a SERVER-DEV-served instance (the serving-dev profile is the one
# that wires --slot-save-path; slice-parity deliberately doesn't — the
# burst-1 slot line answered 501 NOT_SUPPORTED by design).
# Build: mainline (patched tree — the serving build of record; the series
# doesn't touch tools/server, so the contract is build-agnostic).
# Round-trip: generation on slot 0 -> save -> erase -> restore, verified by
# RESPONSE FIELDS (2026-12-09 lesson: erase clears the SLOT STATE
# (n_erased>0), it does NOT delete the disk file — the file must survive
# for restore to work; a file-gone assertion is semantically wrong and
# false-FAILED the first run whose API calls all succeeded).
# Negative controls: body-only action (the original bug shape) and a bogus
# action must both still answer 400 "Invalid action" (proves the query
# param is the real channel).
set -uo pipefail

CAMP="$HOME/arc-infer-campaign/slot_verify_20261209"
OUT="$CAMP/out"; LOG="$CAMP/log"; mkdir -p "$OUT" "$LOG"
SCRIPTS="$HOME/arc-infer-campaign/quiet20261209r/scripts"
SD="$SCRIPTS/serving_dev.sh"
URL="http://127.0.0.1:8120"   # serving-dev port
SLOTDIR="$HOME/arc-infer-serving/slots"
T0=$(date +%s)

stamp() { local m; m="[$(date -u +%FT%TZ)] $*"; echo "$m"; echo "$m" >> "$LOG/stages.log"; }
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

fail() { stamp "slot_verify FAILED rc=$1"; echo "$1" > "$CAMP/rc"; date -u +%FT%TZ > "$CAMP/done"; exit "$1"; }

pin="$(git -C "$HOME/llama.cpp_mainline" describe --tags 2>/dev/null || echo unknown)"
stamp "start pin=$pin kernel=$(uname -r) probe=$(probe)s profile=serving-dev url=$URL slotdir=$SLOTDIR"

bash "$SD" stop >> "$LOG/preflight.log" 2>&1 || true   # insurance (explicit-PID)

rc=0
PROFILE=serving-dev bash "$SD" serve > "$OUT/serve.log" 2>&1 || { stamp "serve FAILED"; bash "$SD" stop >> "$OUT/serve.log" 2>&1; fail 2; }
grep -q "READY: http://127.0.0.1:8120" "$OUT/serve.log" || { stamp "PORT MISMATCH — not on :8120"; bash "$SD" stop >> "$OUT/serve.log" 2>&1; fail 3; }

# put prompt state on slot 0, then the round-trip
curl -s --max-time 180 -X POST "$URL/completion" -H 'Content-Type: application/json' \
  -d '{"prompt":"Slot contract verification probe token sequence. ","n_predict":16,"temperature":0,"seed":1234,"cache_prompt":false}' > "$OUT/slot_pre_gen.json" 2>&1

rm -f "$SLOTDIR/handoff_state.bin" 2>/dev/null
curl -s --max-time 60 -X POST "$URL/slots/0?action=save" -H 'Content-Type: application/json' \
  -d '{"filename":"handoff_state.bin"}' > "$OUT/slot_save.json" 2>&1
saved_bytes="$(stat -c %s "$SLOTDIR/handoff_state.bin" 2>/dev/null || echo NONE)"

curl -s --max-time 60 -X POST "$URL/slots/0?action=erase" > "$OUT/slot_erase.json" 2>&1

curl -s --max-time 60 -X POST "$URL/slots/0?action=restore" -H 'Content-Type: application/json' \
  -d '{"filename":"handoff_state.bin"}' > "$OUT/slot_restore.json" 2>&1
restored_bytes="$(stat -c %s "$SLOTDIR/handoff_state.bin" 2>/dev/null || echo NONE)"

# negative controls: body-only action (the original bug shape) must still 400,
# unknown action must 400 — proves the query param is the real channel
curl -s --max-time 30 -X POST "$URL/slots/0" -H 'Content-Type: application/json' \
  -d '{"action":"save","filename":"negative_control.bin"}' > "$OUT/slot_negative_body_action.json" 2>&1
curl -s --max-time 30 -X POST "$URL/slots/0?action=bogus" > "$OUT/slot_negative_bad_action.json" 2>&1

# verdict by RESPONSE FIELDS (erase clears slot state, not the disk file)
python3 - "$OUT" <<'PYEOF'
import json, sys, os
out = sys.argv[1]
def load(n):
    with open(os.path.join(out, n)) as f: return json.load(f)
line = ""
ok = False
try:
    n_written  = int(load("slot_save.json").get("n_written", 0))
    n_erased   = int(load("slot_erase.json").get("n_erased", 0))
    n_restored = int(load("slot_restore.json").get("n_restored", 0))
    neg1 = load("slot_negative_body_action.json"); neg2 = load("slot_negative_bad_action.json")
    neg_ok = neg1.get("error", {}).get("code") == 400 and neg2.get("error", {}).get("code") == 400
    line = (f"contract: save n_written={n_written} erase n_erased={n_erased} "
            f"restore n_restored={n_restored} negative_controls_400={neg_ok}")
    ok = n_written > 0 and n_erased > 0 and n_restored > 0 and neg_ok
except Exception as ex:
    line = f"contract: PARSE-ERR {ex}"; ok = False
with open(os.path.join(out, "contract_verdict.txt"), "w") as f:
    f.write(line + ("\nVERDICT: PASS" if ok else "\nVERDICT: FAIL") + "\n")
print(line)
sys.exit(0 if ok else 1)
PYEOF
[ $? -eq 0 ] && rc=0 || rc=1
contract_line="$(cat "$OUT/contract_verdict.txt" 2>/dev/null | tr '\n' ' ')"
{ echo "supplemental: save_disk_bytes=${saved_bytes} restore_disk_bytes=${restored_bytes}"; echo "$contract_line"; } > "$OUT/slot_verify.txt" 2>&1
stamp "slot round-trip: $contract_line"

probe > "$OUT/probe_after.txt" 2>&1
bash "$SD" stop >> "$OUT/serve.log" 2>&1
stamp "slot_verify done rc=$rc elapsed=$(( ($(date +%s)-T0)/60 ))min — contract $([ "$rc" = 0 ] && echo 'VERIFIED live (response fields + negative controls)' || echo 'FAILED — inspect out/')"
echo "$rc" > "$CAMP/rc"; date -u +%FT%TZ > "$CAMP/done"
exit $rc