#!/bin/bash
# run_quantize.sh — S2 type-file quantize + S3 emit + S4 gates, disk-ledger discipline
# Env: MODE=parity|fallback (default fallback), PREFIX (default Qwen4-35B-A3B-CONV-T1-$MODE),
#      IMATRIX=path (required for parity), THREADS=3
# Stages: Q1 body quantize -> Q1v verify -> Q2 delete body intermediate
#         Q3 ple quantize  -> Q3v verify -> Q4 delete ple intermediate
#         Q5 S3 emit (+verify) -> Q6 S4 gates (validate + vet, logged for retrieval)
# Markers: q<stage>.done / .fail ; logs q<stage>.log (append-mode across relaunches)
set -uo pipefail
OUT=$HOME/models/converter
Q=$OUT/quant
BIN=$HOME/llama.cpp_stockpin/build-sycl/bin
MODE=${MODE:-fallback}
PREFIX=${PREFIX:-Qwen4-35B-A3B-CONV-T1-$MODE}
THREADS=${THREADS:-3}
IMATRIX=${IMATRIX:-}
FINAL=$OUT/tier1
mkdir -p "$Q" "$FINAL"
set +u; source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; set -u

TYPES=$OUT/types_$MODE.txt
[ -f "$TYPES" ] || { echo "missing $TYPES"; exit 2; }
BASE_FT=$( [ "$MODE" = parity ] && echo IQ2_XXS || echo Q2_K )
if [ "$MODE" = parity ] && [ -z "$IMATRIX" ]; then
    echo "parity mode requires IMATRIX=path"; exit 2
fi
IMATRIX_ARG=""
[ -n "$IMATRIX" ] && IMATRIX_ARG="--imatrix $IMATRIX"

dfree() { df -BG --output=avail / | tail -1 | tr -dc '0-9'; }
stamp() { date -u +%FT%TZ; }

# ---- Q1: body quantize ------------------------------------------------------
FREE=$(dfree)
if [ "$FREE" -lt 16 ]; then
    echo "[$(stamp)] Q1 ABORT: ${FREE}G free < 16G (body quantize writes ~13G)" >> "$Q/q1.log"
    echo fail > "$Q/q1.fail"; exit 1
fi
echo "[$(stamp)] Q1 start: body quantize mode=$MODE base=$BASE_FT df=${FREE}G imatrix=${IMATRIX:-none}" > "$Q/q1.log"
"$BIN/llama-quantize" --tensor-type-file "$TYPES" --allow-requantize $IMATRIX_ARG \
    --override-kv general.name=str:Qwen4-35B-A3B \
    "$OUT/body-q8.gguf" "$Q/body-quant.gguf" "$BASE_FT" "$THREADS" >> "$Q/q1.log" 2>&1
RC=$?
[ $RC -ne 0 ] || [ ! -f "$Q/body-quant.gguf" ] && {
    echo "[$(stamp)] Q1 FAILED rc=$RC" >> "$Q/q1.log"; echo fail > "$Q/q1.fail"; exit 1; }
echo "[$(stamp)] Q1 done: $(stat -c %s "$Q/body-quant.gguf") B; df=$(dfree)G" >> "$Q/q1.log"
echo done > "$Q/q1.done"

# ---- Q1v: verify body-quant header ------------------------------------------
python3 "$OUT/gguf_model_info.py" "$Q/body-quant.gguf" > "$Q/q1v.log" 2>&1
grep -q "tensors: 911" "$Q/q1v.log" || { echo "[$(stamp)] Q1v FAIL: tensor count != 911" >> "$Q/q1v.log"; echo fail > "$Q/q1v.fail"; exit 1; }
echo done > "$Q/q1v.done"

# ---- Q2: delete body intermediate (deletion point; ledger entry) -------------
SZ=$(stat -c %s "$OUT/body-q8.gguf" 2>/dev/null || echo 0)
rm -f "$OUT/body-q8.gguf"
echo "[$(stamp)] Q2: deleted body-q8.gguf (freed ${SZ} B transient); df=$(dfree)G" > "$Q/q2.log"
echo done > "$Q/q2.done"

# ---- Q3: PLE quantize ---------------------------------------------------------
FREE=$(dfree)
if [ "$FREE" -lt 14 ]; then
    echo "[$(stamp)] Q3 ABORT: ${FREE}G free < 14G (PLE quantize writes ~11.5G)" >> "$Q/q3.log"
    echo fail > "$Q/q3.fail"; exit 1
fi
echo "[$(stamp)] Q3 start: ple quantize (IQ4_NL override) df=${FREE}G" > "$Q/q3.log"
"$BIN/llama-quantize" --tensor-type-file "$TYPES" --allow-requantize \
    "$OUT/ple-q8.gguf" "$Q/ple-quant.gguf" IQ4_NL "$THREADS" >> "$Q/q3.log" 2>&1
RC=$?
[ $RC -ne 0 ] || [ ! -f "$Q/ple-quant.gguf" ] && {
    echo "[$(stamp)] Q3 FAILED rc=$RC" >> "$Q/q3.log"; echo fail > "$Q/q3.fail"; exit 1; }
echo "[$(stamp)] Q3 done: $(stat -c %s "$Q/ple-quant.gguf") B; df=$(dfree)G" >> "$Q/q3.log"
echo done > "$Q/q3.done"

# ---- Q3v + Q4: verify PLE + delete PLE intermediate ---------------------------
python3 "$OUT/gguf_model_info.py" "$Q/ple-quant.gguf" > "$Q/q3v.log" 2>&1
grep -q "tensors: 1" "$Q/q3v.log" || { echo "[$(stamp)] Q3v FAIL" >> "$Q/q3v.log"; echo fail > "$Q/q3v.fail"; exit 1; }
echo done > "$Q/q3v.done"
SZ=$(stat -c %s "$OUT/ple-q8.gguf" 2>/dev/null || echo 0)
rm -f "$OUT/ple-q8.gguf"
echo "[$(stamp)] Q4: deleted ple-q8.gguf (freed ${SZ} B transient); df=$(dfree)G" > "$Q/q4.log"
echo done > "$Q/q4.done"

# ---- Q5: S3 emit + verify -------------------------------------------------------
FREE=$(dfree)
echo "[$(stamp)] Q5 start: S3 emit prefix=$PREFIX df=${FREE}G" > "$Q/q5.log"
python3 "$OUT/tools/emit_split_gguf.py" --body "$Q/body-quant.gguf" --ple "$Q/ple-quant.gguf" \
    --prefix "$PREFIX" --outdir "$FINAL" --verify >> "$Q/q5.log" 2>&1
RC=$?
[ $RC -ne 0 ] && { echo "[$(stamp)] Q5 FAILED rc=$RC" >> "$Q/q5.log"; echo fail > "$Q/q5.fail"; exit 1; }
echo "[$(stamp)] Q5 done; df=$(dfree)G" >> "$Q/q5.log"
echo done > "$Q/q5.done"

# ---- Q6: S4 gates on the emitted set --------------------------------------------
echo "[$(stamp)] Q6 start: S4 gates" > "$Q/q6.log"
python3 "$OUT/tools/gguf_validate.py" "$FINAL" --json > "$OUT/gate1_validate.json" 2>> "$Q/q6.log"
V_RC=$?
python3 "$OUT/tools/vet_dispatch_coverage.py" "$FINAL" \
    --rates "$OUT/optime/agg_UD.csv" "$OUT/optime/agg_VAL.csv" --json \
    > "$OUT/gate2_vet.json" 2>> "$Q/q6.log"
G_RC=$?
echo "[$(stamp)] Q6: validate rc=$V_RC vet rc=$G_RC" >> "$Q/q6.log"
[ $V_RC -eq 0 ] && [ $G_RC -eq 0 ] && echo done > "$Q/q6.done" || echo fail > "$Q/q6.fail"
# NOTE: quantized intermediates ($Q/*-quant.gguf) are KEPT until S5 passes (cleanup candidate)
echo "[$(stamp)] QUANTIZE CHAIN DONE mode=$MODE prefix=$PREFIX df=$(dfree)G"
