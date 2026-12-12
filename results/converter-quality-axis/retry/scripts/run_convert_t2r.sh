#!/bin/bash
# run_convert_t2r.sh — quality-axis imatrix-retry stage C: re-convert the FULL Q8_0
# intermediate (the original t2/full-q8.gguf was deleted post-chain per the merged
# ledger; the imatrix resume needs it as the model input). Same pinned tree
# (0570c9701) + conv-venv (py3.14.4, torch-CPU/transformers — reused as-is),
# --outtype q8_0, FULL single-file (no --no-ple/--ple-only). FRESH output dir
# t2r/ — nothing under t2/ or the Dec-9 converter artifacts is touched (D4).
# Disk guard ≥62G (merged-driver precedent; lane start measured 107G).
# Verify: size ∈ [56e9,64e9] + 912 tensors + size-identity vs the original
# 59,979,714,944 B recorded (determinism evidence for the checkpoint's stats
# provenance — recorded either way, D4).
# Markers: t2r/conv_full.done|fail ; log t2r/conv_full.log
set -uo pipefail
OUT=$HOME/models/converter/t2r
HF=$HOME/models/hf/Qwen4-35B-A3B
TREE=$HOME/llama.cpp_stockpin
VENV=$HOME/conv-venv
CONV=$HOME/models/converter
LOG=$OUT/conv_full.log
ORIG_SIZE=59979714944   # original t2/full-q8.gguf size (merged ledger) — D4 identity check
mkdir -p "$OUT"
cd "$OUT" || exit 2
stamp() { date -u +%FT%TZ; }
dfree() { df -BG --output=avail / | tail -1 | tr -dc '0-9'; }

if [ -f "$OUT/conv_full.done" ]; then
    echo "[$(stamp)] convert already done — skip (idempotent)" >> "$LOG"
    exit 0
fi

# ---- venv sanity (no reinstall; merged-run stage0 precedent) ----------------------
if ! PYTHONPATH=$TREE/gguf-py "$VENV/bin/python" -c \
     "import torch, transformers, safetensors, gguf" >> "$LOG" 2>&1; then
    echo "[$(stamp)] venv import check FAILED" >> "$LOG"
    echo fail > "$OUT/conv_full.fail"; exit 1
fi

# ---- disk guard --------------------------------------------------------------------
FREE=$(dfree)
if [ "$FREE" -lt 62 ]; then
    echo "[$(stamp)] ABORT: ${FREE}G free < 62G (need ~56G intermediate + headroom)" >> "$LOG"
    echo fail > "$OUT/conv_full.fail"; exit 1
fi
echo "[$(stamp)] convert start: FULL single Q8_0 (retry; t2r/) df=${FREE}G tree=$(git -C "$TREE" log --oneline -1 2>/dev/null | head -1)" > "$LOG"

T0=$(date +%s)
PYTHONPATH=$TREE/gguf-py "$VENV/bin/python" "$TREE/convert_hf_to_gguf.py" "$HF" \
    --outtype q8_0 --outfile "$OUT/full-q8.gguf" --verbose >> "$LOG" 2>&1
RC=$?
T1=$(date +%s)
WALL=$((T1-T0))

if [ $RC -ne 0 ] || [ ! -f "$OUT/full-q8.gguf" ]; then
    echo "[$(stamp)] convert FAILED rc=$RC wall_s=$WALL" >> "$LOG"
    echo fail > "$OUT/conv_full.fail"; exit 1
fi

SZ=$(stat -c %s "$OUT/full-q8.gguf")
echo "[$(stamp)] convert done: full-q8.gguf ${SZ} B wall_s=$WALL df=$(dfree)G" >> "$LOG"
if [ "$SZ" -lt 56000000000 ] || [ "$SZ" -gt 64000000000 ]; then
    echo "[$(stamp)] SIZE SANITY FAIL: ${SZ} B outside [56e9, 64e9]" >> "$LOG"
    echo fail > "$OUT/conv_full.fail"; exit 1
fi
# D4 determinism evidence (recorded, non-fatal):
if [ "$SZ" -eq "$ORIG_SIZE" ]; then
    echo "[$(stamp)] D4 size-identity PASS: ${SZ} B == original recorded size (deterministic re-conversion; checkpoint stats provenance valid)" >> "$LOG"
else
    echo "[$(stamp)] D4 size-identity DIFF: ${SZ} B vs original ${ORIG_SIZE} B (delta $((SZ-ORIG_SIZE))); imatrix valid for the file computed on — provenance caveat stamped" >> "$LOG"
fi

# ---- header dump + tensor-count check ----------------------------------------------
python3 "$CONV/gguf_model_info.py" "$OUT/full-q8.gguf" > "$OUT/conv_header_info.txt" 2>&1
if ! grep -q "tensors: 912" "$OUT/conv_header_info.txt"; then
    echo "[$(stamp)] header check FAIL: tensor count != 912" >> "$LOG"
    echo fail > "$OUT/conv_full.fail"; exit 1
fi
echo "[$(stamp)] header check PASS: 912 tensors (conv_header_info.txt)" >> "$LOG"
# metadata identity vs the merged-run header (recorded diff, non-fatal)
if [ -f "$CONV/t2/t2_header_info.txt" ]; then
    if diff <(tail -n +2 "$OUT/conv_header_info.txt") <(tail -n +2 "$CONV/t2/t2_header_info.txt") > "$OUT/conv_header_diff.txt" 2>&1; then
        echo "[$(stamp)] metadata diff vs merged-run header: IDENTICAL" >> "$LOG"
    else
        echo "[$(stamp)] metadata diff vs merged-run header: DIFFERS (saved conv_header_diff.txt)" >> "$LOG"
    fi
fi
echo done > "$OUT/conv_full.done"
