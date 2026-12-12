#!/bin/bash
# run_ple.sh — tiers-extra lane: create the shared ple-quant ONCE (tier-invariant PLE part).
# The PLE quantize (--ple-only q8_0 -> IQ4_NL) is deterministic + tier-invariant (the #86 PLE
# decomposition finding: part-2 byte-identical across tier-1/T2/T2R). Created once, reused by
# every tier's emit; part-2 sha re-verified per tier (D1).
# Stages: P0 preflight -> P1 ple-q8 convert -> P1v verify -> P2 ple quantize IQ4_NL ->
#         P2v verify -> P3 delete ple-q8.  Markers: ple/<stage>.done|fail
set -uo pipefail
OUT=$HOME/models/converter/tiers-extra
CONV=$HOME/models/converter
HF=$HOME/models/hf/Qwen4-35B-A3B
TREE=$HOME/llama.cpp_stockpin
VENV=$HOME/conv-venv
BIN=$HOME/llama.cpp_stockpin/build-sycl/bin
PLE=$OUT/ple
mkdir -p "$PLE" "$OUT/logs"
set +u; source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; set -u
stamp() { date -u +%FT%TZ; }
dfree() { df -BG --output=avail / | tail -1 | tr -dc '0-9'; }

# dfwatch (60s trajectory; the t2 pattern) — runs until ple.done/fail
(
    while [ ! -f "$PLE/ple.done" ] && [ ! -f "$PLE/ple.fail" ]; do
        echo "[$(stamp)] df=$(dfree)G swapfree_kb=$(awk '/SwapFree/{print $2}' /proc/meminfo) load=$(cut -d' ' -f1-3 /proc/loadavg) ple_q8=$(stat -c %s "$PLE/ple-q8.gguf" 2>/dev/null || echo 0) ple_quant=$(stat -c %s "$PLE/ple-quant.gguf" 2>/dev/null || echo 0)" >> "$OUT/logs/watch_ple.log"
        sleep 60
    done
) &
WATCH=$!

if [ -f "$PLE/ple.done" ]; then
    echo "[$(stamp)] ple already done — skip (idempotent)" >> "$PLE/ple.log"
    kill "$WATCH" 2>/dev/null; exit 0
fi
echo "[$(stamp)] PLE chain start df=$(dfree)G" > "$PLE/ple.log"

# ---- P0: preflight ---------------------------------------------------------------
FREE=$(dfree)
{
    echo "[$(stamp)] P0 preflight df=${FREE}G"
    [ "$FREE" -ge 30 ] || { echo "P0 FAIL: ${FREE}G < 30G (ple-q8 21.8G + ple-quant 10.7G + margin)"; exit 1; }
    if ! PYTHONPATH=$TREE/gguf-py "$VENV/bin/python" -c "import torch, transformers, safetensors, gguf" >> "$PLE/ple.log" 2>&1; then
        echo "[$(stamp)] venv import check FAILED" >> "$PLE/ple.log"; exit 1
    fi
    [ -f "$CONV/types_parity.txt" ] || { echo "P0 FAIL: missing types_parity.txt"; exit 1; }
} >> "$PLE/ple.log" 2>&1 || { echo fail > "$PLE/ple.fail"; kill "$WATCH" 2>/dev/null; exit 1; }

# ---- P1: ple-q8 convert (--ple-only --outtype q8_0) --------------------------------
FREE=$(dfree)
if [ "$FREE" -lt 28 ]; then
    echo "[$(stamp)] P1 ABORT: ${FREE}G < 28G (21.8G output + margin)" >> "$PLE/ple.log"
    echo fail > "$PLE/ple.fail"; kill "$WATCH" 2>/dev/null; exit 1
fi
echo "[$(stamp)] P1 start: ple --ple-only --outtype q8_0 (df=${FREE}G)" >> "$PLE/ple.log"
PYTHONPATH=$TREE/gguf-py "$VENV/bin/python" "$TREE/convert_hf_to_gguf.py" "$HF" \
    --outtype q8_0 --ple-only --outfile "$PLE/ple-q8.gguf" --verbose >> "$PLE/ple.log" 2>&1
RC=$?
if [ $RC -ne 0 ] || [ ! -f "$PLE/ple-q8.gguf" ]; then
    echo "[$(stamp)] P1 FAILED rc=$RC" >> "$PLE/ple.log"; echo fail > "$PLE/ple.fail"; kill "$WATCH" 2>/dev/null; exit 1
fi
SZ=$(stat -c %s "$PLE/ple-q8.gguf")
echo "[$(stamp)] P1 done: ple-q8.gguf ${SZ} B; df=$(dfree)G" >> "$PLE/ple.log"
[ "$SZ" -ge 21000000000 ] && [ "$SZ" -le 22500000000 ] || { echo "[$(stamp)] P1 SIZE FAIL: ${SZ} B outside [21e9,22.5e9]" >> "$PLE/ple.log"; echo fail > "$PLE/ple.fail"; kill "$WATCH" 2>/dev/null; exit 1; }
echo done > "$PLE/p1.done"

# ---- P1v: header verify (1 tensor: per_layer_token_embd) ----------------------------
python3 "$CONV/gguf_model_info.py" "$PLE/ple-q8.gguf" > "$PLE/p1v.log" 2>&1
grep -q "tensors: 1" "$PLE/p1v.log" || { echo "[$(stamp)] P1v FAIL" >> "$PLE/p1v.log"; echo fail > "$PLE/ple.fail"; kill "$WATCH" 2>/dev/null; exit 1; }
echo done > "$PLE/p1v.done"

# ---- P2: ple quantize (IQ4_NL — the parity type file's PLE line) ---------------------
FREE=$(dfree)
if [ "$FREE" -lt 16 ]; then
    echo "[$(stamp)] P2 ABORT: ${FREE}G < 16G (10.7G output + margin)" >> "$PLE/ple.log"
    echo fail > "$PLE/ple.fail"; kill "$WATCH" 2>/dev/null; exit 1
fi
echo "[$(stamp)] P2 start: ple quantize IQ4_NL (df=${FREE}G)" >> "$PLE/ple.log"
T0=$(date +%s)
"$BIN/llama-quantize" --tensor-type-file "$CONV/types_parity.txt" --allow-requantize \
    "$PLE/ple-q8.gguf" "$PLE/ple-quant.gguf" IQ4_NL 3 >> "$PLE/ple.log" 2>&1
RC=$?
T1=$(date +%s)
echo "[$(stamp)] P2 rc=$RC wall_s=$((T1-T0)) out=$(stat -c %s "$PLE/ple-quant.gguf" 2>/dev/null || echo 0) B df=$(dfree)G" >> "$PLE/ple.log"
if [ $RC -ne 0 ] || [ ! -f "$PLE/ple-quant.gguf" ]; then
    echo fail > "$PLE/ple.fail"; kill "$WATCH" 2>/dev/null; exit 1
fi
python3 "$CONV/gguf_model_info.py" "$PLE/ple-quant.gguf" > "$PLE/p2v.log" 2>&1
grep -q "tensors: 1" "$PLE/p2v.log" || { echo "[$(stamp)] P2v FAIL" >> "$PLE/p2v.log"; echo fail > "$PLE/ple.fail"; kill "$WATCH" 2>/dev/null; exit 1; }
echo done > "$PLE/p2.done"

# ---- P3: delete ple-q8 (transient) + record ple-quant sha -----------------------------
SZQ=$(stat -c %s "$PLE/ple-q8.gguf" 2>/dev/null || echo 0)
rm -f "$PLE/ple-q8.gguf"
SHA=$(sha256sum "$PLE/ple-quant.gguf" | cut -d' ' -f1)
{
    echo "[$(stamp)] P3: deleted ple-q8.gguf (${SZQ} B transient); df=$(dfree)G"
    echo "[$(stamp)] ple-quant.gguf sha256=$SHA (the shared part-2 source — re-verified per tier emit)"
} >> "$PLE/ple.log"
echo done > "$PLE/ple.done"
kill "$WATCH" 2>/dev/null
echo "[$(stamp)] PLE CHAIN DONE df=$(dfree)G" >> "$PLE/ple.log"
