#!/bin/bash
# run_convert_full.sh — quality-axis T2 stage C: FULL single Q8_0 intermediate.
# D3 follow-up path (results/converter-tier1/README.md §9 D3): the tier-1 --no-ple
# body intermediate is not inference-loader-loadable (missing per_layer_token_embd.weight
# -> imatrix probe FAIL 2026-12-09T18:24Z), so the imatrix route needs ONE full file
# (body + PLE, 912 tensors) produced by the SAME pinned converter in ONE run with no
# --no-ple/--ple-only flags. conv-venv reused as-is (torch 2.15.0+cpu / transformers
# 5.27.0, stage0.done 2026-12-09) — no reinstalls, no new deps.
# Disk: ~56 GiB output (tier-1 measured body-q8 38,219,227,456 B + ple-q8
# 21,760,490,368 B = 59,979,717,824 B across two files; single-file form similar).
# Guard: abort < 62G free. Progress: watch full-q8.gguf SIZE (converter block-buffers logs).
# Markers: conv_full.done / conv_full.fail ; log conv_full.log
set -uo pipefail
OUT=$HOME/models/converter/t2
HF=$HOME/models/hf/Qwen4-35B-A3B
TREE=$HOME/llama.cpp_stockpin
VENV=$HOME/conv-venv
LOG=$OUT/conv_full.log
mkdir -p "$OUT"
cd "$OUT" || exit 2
stamp() { date -u +%FT%TZ; }
dfree() { df -BG --output=avail / | tail -1 | tr -dc '0-9'; }

# ---- venv sanity (no reinstall; stage0 done 2026-12-09) ----------------------
if ! PYTHONPATH=$TREE/gguf-py "$VENV/bin/python" -c \
     "import torch, transformers, safetensors, gguf" >> "$LOG" 2>&1; then
    echo "[$(stamp)] venv import check FAILED" >> "$LOG"
    echo fail > "$OUT/conv_full.fail"; exit 1
fi

# ---- disk guard ----------------------------------------------------------------
FREE=$(dfree)
if [ "$FREE" -lt 62 ]; then
    echo "[$(stamp)] ABORT: ${FREE}G free < 62G (need ~56G intermediate + headroom)" >> "$LOG"
    echo fail > "$OUT/conv_full.fail"; exit 1
fi
echo "[$(stamp)] convert start: FULL single Q8_0 (no --no-ple/--ple-only) df=${FREE}G tree=$(git -C "$TREE" log --oneline -1 2>/dev/null | head -1)" > "$LOG"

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
# size sanity: tier-1 two-file total was 59,979,717,824 B; single-file form must be
# within [56e9, 64e9] (KV/tokenizer differences only) — outside = defective convert.
if [ "$SZ" -lt 56000000000 ] || [ "$SZ" -gt 64000000000 ]; then
    echo "[$(stamp)] SIZE SANITY FAIL: ${SZ} B outside [56e9, 64e9]" >> "$LOG"
    echo fail > "$OUT/conv_full.fail"; exit 1
fi

# ---- header dump + tensor-count check (gguf_model_info.py, header-only) --------
python3 "$HOME/models/converter/gguf_model_info.py" "$OUT/full-q8.gguf" \
    > "$OUT/t2_header_info.txt" 2>&1
if ! grep -q "tensors: 912" "$OUT/t2_header_info.txt"; then
    echo "[$(stamp)] header check FAIL: tensor count != 912" >> "$LOG"
    echo fail > "$OUT/conv_full.fail"; exit 1
fi
echo "[$(stamp)] header check PASS: 912 tensors (t2_header_info.txt)" >> "$LOG"
echo done > "$OUT/conv_full.done"
