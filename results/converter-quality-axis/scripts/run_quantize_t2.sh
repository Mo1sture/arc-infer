#!/bin/bash
# run_quantize_t2.sh — quality-axis T2 stages Q: parity requant WITH imatrix + split + gates.
# D3 follow-up path: FULL Q8_0 intermediate -> llama-quantize (types_parity.txt UD-dominant
# expert mix IQ2_XXS/IQ2_XS + --imatrix) -> val_split_ple.py UD-style split -> S4 gates.
# Disk ledger (measured tier-1 precedents): full-q8 59,979,717,824 B in; quant out ~22G;
# Q2 deletes full-q8 (+~56G) BEFORE the split copy (peak = quant 22G + split 22G).
# Guards: Q1 aborts < 24G free (output must fit beside the 56G input). dfwatch logs the
# trajectory every 60s (logs/watch_q.log) — the pinch window is the record's resource note.
# Stages: Q0 preflight (imatrix present + S2 coverage best-effort) -> Q1 quantize ->
#         Q1v header verify -> Q2 delete intermediate -> Q3 split -> Q4 gates.
# Markers: q<t>.done/.fail under t2/ ; logs q<t>.log.
set -uo pipefail
OUT=$HOME/models/converter/t2
CONV=$HOME/models/converter
BIN=$HOME/llama.cpp_stockpin/build-sycl/bin
Q=$OUT/quant
SPLIT=$OUT/split
GATES=$OUT/gates
mkdir -p "$Q" "$SPLIT" "$GATES" "$OUT/logs"
set +u; source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; set -u
stamp() { date -u +%FT%TZ; }
dfree() { df -BG --output=avail / | tail -1 | tr -dc '0-9'; }

# ---- Q0: preflight -------------------------------------------------------------
{
    echo "[$(stamp)] Q0 preflight df=$(dfree)G"
    [ -f "$OUT/full-q8.gguf" ] || { echo "Q0 FAIL: missing full-q8.gguf"; exit 1; }
    [ -f "$OUT/imatrix_t2.gguf" ] || { echo "Q0 FAIL: missing imatrix_t2.gguf (run imatrix first)"; exit 1; }
    ISZ=$(stat -c %s "$OUT/imatrix_t2.gguf")
    echo "[$(stamp)] imatrix_t2.gguf ${ISZ} B"
    [ "$ISZ" -gt 1000000 ] || { echo "Q0 FAIL: imatrix implausibly small (${ISZ} B)"; exit 1; }
    # S2 coverage best-effort: every one of the 912 tensors must match a parity type-file line
    if [ -f "$OUT/tools/convert_s2_select.py" ] && [ -f "$OUT/tools/ud_ground_truth.json" ]; then
        PYTHONPATH="$OUT/tools" python3 "$OUT/tools/convert_s2_select.py" \
            --matrix-src "$OUT/tools/ud_ground_truth.json" --imatrix-mode parity \
            --coverage-from-gguf "$OUT/full-q8.gguf" > "$OUT/logs/q0_coverage.log" 2>&1
        echo "[$(stamp)] S2 coverage rc=$? (logs/q0_coverage.log)"
        # || true: pipefail trap — healthy case = ZERO "uncovered" lines -> grep rc 1
        grep -iE "uncovered" "$OUT/logs/q0_coverage.log" | tail -3 || true
        grep -icE "uncovered" "$OUT/logs/q0_coverage.log" | sed 's/^/[coverage] uncovered-line-count: /' || true
    else
        echo "[$(stamp)] S2 coverage check SKIPPED (tools/data not staged) — type-file coverage rests on tier-1 parity manifest (31 roles / 0 uncovered on body) + PLE pattern present in types_parity.txt"
    fi
} > "$OUT/q0.log" 2>&1 || { echo fail > "$OUT/q0.fail"; exit 1; }
echo done > "$OUT/q0.done"

# ---- resource watcher (Q1 pinch trajectory) --------------------------------------
(
    while [ ! -f "$Q/q1.done" ] && [ ! -f "$Q/q1.fail" ]; do
        echo "[$(stamp)] df=$(dfree)G swapfree_kb=$(awk '/SwapFree/{print $2}' /proc/meminfo) load=$(cut -d' ' -f1-3 /proc/loadavg) quant_bytes=$(stat -c %s "$Q/full-quant.gguf" 2>/dev/null || echo 0)" >> "$OUT/logs/watch_q.log"
        sleep 60
    done
) &
WATCH=$!

# ---- Q1: quantize (parity types + imatrix) ---------------------------------------
FREE=$(dfree)
if [ "$FREE" -lt 24 ]; then
    echo "[$(stamp)] Q1 ABORT: ${FREE}G free < 24G (output ~22G must fit beside 56G input)" > "$Q/q1.log"
    echo fail > "$Q/q1.fail"; kill "$WATCH" 2>/dev/null; exit 1
fi
echo "[$(stamp)] Q1 start: full-q8 -> IQ2_XXS base + parity types + imatrix, df=${FREE}G" > "$Q/q1.log"
T0=$(date +%s)
"$BIN/llama-quantize" \
    --tensor-type-file "${TYPES_FILE:-$CONV/types_parity.txt}" \
    --allow-requantize \
    --imatrix "$OUT/imatrix_t2.gguf" \
    --override-kv general.name=str:Qwen4-35B-A3B \
    "$OUT/full-q8.gguf" "$Q/full-quant.gguf" IQ2_XXS 3 >> "$Q/q1.log" 2>&1
RC=$?
T1=$(date +%s)
echo "[$(stamp)] Q1 rc=$RC wall_s=$((T1-T0)) out=$(stat -c %s "$Q/full-quant.gguf" 2>/dev/null || echo 0) B df=$(dfree)G" >> "$Q/q1.log"
kill "$WATCH" 2>/dev/null
if [ $RC -ne 0 ] || [ ! -f "$Q/full-quant.gguf" ]; then
    echo fail > "$Q/q1.fail"; exit 1
fi
echo done > "$Q/q1.done"

# ---- Q1v: header verify (912 tensors + type histogram recorded) -------------------
python3 "$CONV/gguf_model_info.py" "$Q/full-quant.gguf" > "$OUT/t2_quant_header_info.txt" 2>&1
{
    echo "[$(stamp)] Q1v: tensors/histogram above in t2_quant_header_info.txt"
    grep -q "tensors: 912" "$OUT/t2_quant_header_info.txt" || { echo "Q1v FAIL: tensor count != 912"; exit 1; }
    echo "[$(stamp)] Q1v PASS: 912 tensors"
} > "$Q/q1v.log" 2>&1 || { echo fail > "$Q/q1v.fail"; exit 1; }
echo done > "$Q/q1v.done"

# ---- Q2: delete the Q8_0 intermediate (deletion point; ledger entry) ---------------
SZ=$(stat -c %s "$OUT/full-q8.gguf")
rm -f "$OUT/full-q8.gguf"
echo "[$(stamp)] Q2: deleted full-q8.gguf (freed ${SZ} B transient; regenerable via run_convert_full.sh @ tree 0570c9701); df=$(dfree)G" > "$Q/q2.log"
echo done > "$Q/q2.done"

# ---- Q3: UD-style split (val_split_ple.py — type-agnostic, offset-remap, Phase-1 proven) --
python3 "$OUT/tools/val_split_ple.py" "$Q/full-quant.gguf" "$SPLIT" > "$Q/q3.log" 2>&1
RC=$?
if [ $RC -ne 0 ]; then echo "[$(stamp)] Q3 FAILED rc=$RC" >> "$Q/q3.log"; echo fail > "$Q/q3.fail"; exit 1; fi
# rename to the tier-2 artifact identity (mv within fs = no copy)
cd "$SPLIT" || exit 1
for f in full-quant-00001-of-00002.gguf full-quant-00002-of-00002.gguf; do
    [ -f "$f" ] || { echo "[$(stamp)] Q3 FAIL: missing $f" >> "$Q/q3.log"; echo fail > "$Q/q3.fail"; exit 1; }
done
mv full-quant-00001-of-00002.gguf Qwen4-35B-A3B-CONV-T2-IQ2_XXS-00001-of-00002.gguf
mv full-quant-00002-of-00002.gguf Qwen4-35B-A3B-CONV-T2-IQ2_XXS-00002-of-00002.gguf
{
    echo "[$(stamp)] Q3 done: split pair emitted + renamed"
    stat -c "%s %n" Qwen4-35B-A3B-CONV-T2-IQ2_XXS-0000*.gguf
    echo "[$(stamp)] reference sizes: tier-1 pair 12,943,286,368 + 11,520,258,240 B; UD pair part-2 11,520,258,240 B-class (IQ4_NL PLE)"
    echo "[$(stamp)] df=$(dfree)G"
} >> "$Q/q3.log" 2>&1
echo done > "$Q/q3.done"

# ---- Q4: S4 gates on the emitted pair (fresh tool copies, version-aligned) ----------
{
    echo "[$(stamp)] Q4 start: gates"
    python3 "$OUT/tools/gguf_validate.py" "$SPLIT" --json --type-sizes "$OUT/tools/data/ggml_type_sizes.json" > "$GATES/gate1_validate_t2.json" 2>> "$Q/q4.log"
    V_RC=$?
    python3 "$OUT/tools/vet_dispatch_coverage.py" "$SPLIT" \
        --rates "$CONV/optime/agg_UD.csv" "$CONV/optime/agg_VAL.csv" --json \
        > "$GATES/gate2_vet_t2.json" 2>> "$Q/q4.log"
    G_RC=$?
    echo "[$(stamp)] Q4: validate rc=$V_RC vet rc=$G_RC"
} >> "$Q/q4.log" 2>&1
if [ "$V_RC" -eq 0 ] && [ "$G_RC" -eq 0 ]; then echo done > "$Q/q4.done"; else echo fail > "$Q/q4.fail"; exit 1; fi
echo "[$(stamp)] QUANTIZE CHAIN DONE df=$(dfree)G"
