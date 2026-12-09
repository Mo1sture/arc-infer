#!/bin/bash
# run_convert.sh — tier-1 conversion driver (Phase 2 converter workstream)
# Stages: 0=venv+deps, 1=body (--no-ple --outtype q8_0), 2=PLE (--ple-only --outtype q8_0)
# Markers: <stage>.done / <stage>.fail files; progress via log sizes (detached python block-buffers).
# Disk-ledger discipline: df guard before each stage; intermediates are transient (deleted after quantize).
set -uo pipefail
OUT=$HOME/models/converter
HF=$HOME/models/hf/Qwen4-35B-A3B
TREE=$HOME/llama.cpp_stockpin
VENV=$HOME/conv-venv
mkdir -p "$OUT"
cd "$OUT"

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
dfree() { df -BG --output=avail / | tail -1 | tr -dc '0-9'; }

echo "[$(stamp)] stage0 start: venv+deps" >> stage0.log
# ---- stage 0: venv + deps -------------------------------------------------
# NOTE 2026-12-09: transformers pinned UP from the tree's 4.57.6 to 5.27.0 —
# tokenizer-compat/tokenizer_config.json declares tokenizer_class
# "TokenizersBackend" (a transformers-5.x class); 4.57.6 fails
# AutoTokenizer.from_pretrained(compat). Verified: AutoConfig(qwen4_moe) +
# AutoTokenizer(compat, vocab 248077) + ignore_merges=True -> pre=qwen4.
if [ -f stage0.done ]; then
    echo "[$(stamp)] stage0 already done — skipping"
else
if [ ! -x "$VENV/bin/python" ]; then
    python3 -m venv "$VENV" >> stage0.log 2>&1 || { echo fail > stage0.fail; exit 1; }
fi
"$VENV/bin/pip" install --quiet --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple torch==2.15.0 >> stage0.log 2>&1
rc=$?
if [ $rc -ne 0 ]; then
    echo "torch install failed rc=$rc — retrying from PyPI default index" >> stage0.log
    "$VENV/bin/pip" install --quiet torch==2.15.0 >> stage0.log 2>&1
    rc=$?
fi
[ $rc -ne 0 ] && { echo "pip torch failed rc=$rc" >> stage0.log; echo fail > stage0.fail; exit 1; }
"$VENV/bin/pip" install --quiet "numpy~=2.5.4" "transformers==5.27.0" \
    "sentencepiece>=0.1.98,<0.3.0" "protobuf>=4.21.0,<5.0.0" safetensors >> stage0.log 2>&1
rc=$?
[ $rc -ne 0 ] && { echo "pip deps failed rc=$rc" >> stage0.log; echo fail > stage0.fail; exit 1; }
# verify: torch + transformers + gguf (tree's own gguf-py via PYTHONPATH) import cleanly
PYTHONPATH=$TREE/gguf-py "$VENV/bin/python" -c \
    "import torch, numpy, transformers, safetensors, gguf; print('torch', torch.__version__); print('numpy', numpy.__version__); print('transformers', transformers.__version__); print('gguf from', gguf.__file__)" \
    >> stage0.log 2>&1
rc=$?
[ $rc -ne 0 ] && { echo "import verify failed rc=$rc" >> stage0.log; echo fail > stage0.fail; exit 1; }
echo done > stage0.done
fi
echo "[$(stamp)] stage0 done; df free: $(dfree)G"

# ---- stage 1: body conversion (--no-ple, Q8_0 intermediate) ---------------
FREE=$(dfree)
if [ "$FREE" -lt 60 ]; then
    echo "[$(stamp)] stage1 ABORT: only ${FREE}G free (<60G needed for ~39G body intermediate + headroom)" >> stage1.log
    echo fail > stage1.fail; exit 1
fi
echo "[$(stamp)] stage1 start: body --no-ple --outtype q8_0 (df free ${FREE}G)" >> stage1.log
PYTHONPATH=$TREE/gguf-py "$VENV/bin/python" "$TREE/convert_hf_to_gguf.py" "$HF" \
    --outtype q8_0 --no-ple --outfile "$OUT/body-q8.gguf" --verbose >> stage1.log 2>&1
rc=$?
if [ $rc -ne 0 ] || [ ! -f "$OUT/body-q8.gguf" ]; then
    echo "[$(stamp)] stage1 FAILED rc=$rc" >> stage1.log; echo fail > stage1.fail; exit 1
fi
SZ=$(stat -c %s "$OUT/body-q8.gguf")
echo "[$(stamp)] stage1 done: body-q8.gguf ${SZ} B; df free: $(dfree)G" >> stage1.log
echo done > stage1.done

# ---- stage 2: PLE conversion (--ple-only, Q8_0 intermediate) --------------
FREE=$(dfree)
if [ "$FREE" -lt 30 ]; then
    echo "[$(stamp)] stage2 ABORT: only ${FREE}G free (<30G needed for ~22G PLE intermediate)" >> stage2.log
    echo fail > stage2.fail; exit 1
fi
echo "[$(stamp)] stage2 start: ple-only --outtype q8_0 (df free ${FREE}G)" >> stage2.log
PYTHONPATH=$TREE/gguf-py "$VENV/bin/python" "$TREE/convert_hf_to_gguf.py" "$HF" \
    --ple-only --outtype q8_0 --outfile "$OUT/ple-q8.gguf" --verbose >> stage2.log 2>&1
rc=$?
if [ $rc -ne 0 ] || [ ! -f "$OUT/ple-q8.gguf" ]; then
    echo "[$(stamp)] stage2 FAILED rc=$rc" >> stage2.log; echo fail > stage2.fail; exit 1
fi
SZ=$(stat -c %s "$OUT/ple-q8.gguf")
echo "[$(stamp)] stage2 done: ple-q8.gguf ${SZ} B; df free: $(dfree)G" >> stage2.log
echo done > stage2.done
echo "[$(stamp)] ALL DONE"
df -h / > "$OUT/df_after.txt"
