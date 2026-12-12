#!/bin/bash
# run_quantize_t2r.sh — retry stages Q: requantize WITH the high-coverage imatrix +
# split + gates. Adapted from the merged run_quantize_t2.sh (path/name changes only;
# structure + guards preserved). Key retry deltas:
#   - imatrix input = t2r/imatrix_t2r_final.gguf (the orchestrator's selected best)
#   - TYPES_FILE = CENSUS-DECIDED (D10): t2r/types_decision.txt written by the
#     orchestrator (blk.40 unrouted → types_parity_t2fix.txt; routed → types_parity.txt)
#   - artifact identity = Qwen4-35B-A3B-CONV-T2R-IQ2_XXS-0000{1,2}-of-00002.gguf
# Stages: Q0 preflight -> Q1 quantize -> Q1v header verify -> Q2 delete intermediate
#         -> Q3 split -> Q4 gates.  Markers: q<t>.done/.fail under t2r/.
set -uo pipefail
OUT=$HOME/models/converter/t2r
CONV=$HOME/models/converter
BIN=${T2R_BIN:-$HOME/llama.cpp_stockpin/build-sycl/bin}   # T2R_BIN override: incident-fallback CPU-build toolchain (same tree/commit 0570c9701, GGML_SYCL=OFF — deviation stamped)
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
    [ -f "$OUT/imatrix_t2r_final.gguf" ] || { echo "Q0 FAIL: missing imatrix_t2r_final.gguf (run the resume orchestrator first)"; exit 1; }
    ISZ=$(stat -c %s "$OUT/imatrix_t2r_final.gguf")
    echo "[$(stamp)] imatrix_t2r_final.gguf ${ISZ} B"
    [ "$ISZ" -gt 1000000 ] || { echo "Q0 FAIL: imatrix implausibly small (${ISZ} B)"; exit 1; }
    # D10 type-file decision (census-made; NO bail gamble)
    if [ -f "$OUT/types_decision.txt" ]; then
        TF=$(head -1 "$OUT/types_decision.txt" | tr -d '[:space:]')
    else
        TF=""
    fi
    case "$TF" in
        types_parity_t2fix.txt|types_parity.txt) ;;
        *) echo "Q0 FAIL: types_decision.txt missing/invalid (need census-decided type file, D10)"; exit 1 ;;
    esac
    TYPES_FILE="$CONV/t2/$TF"   # fix 2026-12-12 01:2xZ: type files live in $CONV/t2/ (first real tail fire failed on the missing /t2 segment — census decision itself was correct)
    [ -f "$TYPES_FILE" ] || { echo "Q0 FAIL: type file $TYPES_FILE missing"; exit 1; }
    echo "[$(stamp)] D10 type-file decision: $TF ($(grep -c . "$TYPES_FILE") lines)"
    # coverage sidecar (recorded): what the orchestrator measured
    [ -f "$OUT/imatrix_resume_summary.json" ] && python3 -c "
import json; d=json.load(open('$OUT/imatrix_resume_summary.json'))
print('[$(stamp)] resume summary: mode=%s C_final=%s coverage=%s%% walk_n=%s legs=%s' % (d['mode'], d['C_final_tokens'], d['coverage_pct_of_corpus'], d['walk_n'], len(d['legs'])))" || true
} > "$OUT/q0.log" 2>&1 || { echo fail > "$OUT/q0.fail"; exit 1; }
echo done > "$OUT/q0.done"

# ---- resource watcher (Q1 pinch trajectory) ---------------------------------------
(
    while [ ! -f "$Q/q1.done" ] && [ ! -f "$Q/q1.fail" ]; do
        echo "[$(stamp)] df=$(dfree)G swapfree_kb=$(awk '/SwapFree/{print $2}' /proc/meminfo) load=$(cut -d' ' -f1-3 /proc/loadavg) quant_bytes=$(stat -c %s "$Q/full-quant.gguf" 2>/dev/null || echo 0)" >> "$OUT/logs/watch_q.log"
        sleep 60
    done
) &
WATCH=$!

# ---- Q1: quantize (census-decided types + high-coverage imatrix) ------------------
FREE=$(dfree)
if [ "$FREE" -lt 24 ]; then
    echo "[$(stamp)] Q1 ABORT: ${FREE}G free < 24G (output ~21G must fit beside the 56G input)" > "$Q/q1.log"
    echo fail > "$Q/q1.fail"; kill "$WATCH" 2>/dev/null; exit 1
fi
echo "[$(stamp)] Q1 start: full-q8 -> IQ2_XXS base + $TF + imatrix_t2r_final, df=${FREE}G" > "$Q/q1.log"
T0=$(date +%s)
"$BIN/llama-quantize" \
    --tensor-type-file "$TYPES_FILE" \
    --allow-requantize \
    --imatrix "$OUT/imatrix_t2r_final.gguf" \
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
python3 "$CONV/gguf_model_info.py" "$Q/full-quant.gguf" > "$OUT/t2r_quant_header_info.txt" 2>&1
{
    echo "[$(stamp)] Q1v: tensors/histogram above in t2r_quant_header_info.txt"
    grep -q "tensors: 912" "$OUT/t2r_quant_header_info.txt" || { echo "Q1v FAIL: tensor count != 912"; exit 1; }
    echo "[$(stamp)] Q1v PASS: 912 tensors"
} > "$Q/q1v.log" 2>&1 || { echo fail > "$Q/q1v.fail"; exit 1; }
echo done > "$Q/q1v.done"

# ---- Q2: delete the Q8_0 intermediate (ledger entry) --------------------------------
SZ=$(stat -c %s "$OUT/full-q8.gguf")
rm -f "$OUT/full-q8.gguf"
echo "[$(stamp)] Q2: deleted full-q8.gguf (freed ${SZ} B transient; regenerable via run_convert_t2r.sh @ tree 0570c9701); df=$(dfree)G" > "$Q/q2.log"
echo done > "$Q/q2.done"

# ---- Q3: UD-style split (val_split_ple.py — Phase-1 proven) --------------------------
python3 "$CONV/t2/tools/val_split_ple.py" "$Q/full-quant.gguf" "$SPLIT" > "$Q/q3.log" 2>&1
RC=$?
if [ $RC -ne 0 ]; then echo "[$(stamp)] Q3 FAILED rc=$RC" >> "$Q/q3.log"; echo fail > "$Q/q3.fail"; exit 1; fi
cd "$SPLIT" || exit 1
for f in full-quant-00001-of-00002.gguf full-quant-00002-of-00002.gguf; do
    [ -f "$f" ] || { echo "[$(stamp)] Q3 FAIL: missing $f" >> "$Q/q3.log"; echo fail > "$Q/q3.fail"; exit 1; }
done
mv full-quant-00001-of-00002.gguf Qwen4-35B-A3B-CONV-T2R-IQ2_XXS-00001-of-00002.gguf
mv full-quant-00002-of-00002.gguf Qwen4-35B-A3B-CONV-T2R-IQ2_XXS-00002-of-00002.gguf
{
    echo "[$(stamp)] Q3 done: split pair emitted + renamed (T2R identity)"
    stat -c "%s %n" Qwen4-35B-A3B-CONV-T2R-IQ2_XXS-0000*.gguf
    echo "[$(stamp)] df=$(dfree)G"
} >> "$Q/q3.log" 2>&1
echo done > "$Q/q3.done"

# ---- Q4: S4 gates on the emitted pair (tools staged under t2/tools — version-aligned) --
{
    echo "[$(stamp)] Q4 start: gates"
    python3 "$CONV/t2/tools/gguf_validate.py" "$SPLIT" --json --type-sizes "$CONV/t2/tools/data/ggml_type_sizes.json" > "$GATES/gate1_validate_t2r.json" 2>> "$Q/q4.log"
    V_RC=$?
    python3 "$CONV/t2/tools/vet_dispatch_coverage.py" "$SPLIT" \
        --rates "$CONV/optime/agg_UD.csv" "$CONV/optime/agg_VAL.csv" --json \
        > "$GATES/gate2_vet_t2r.json" 2>> "$Q/q4.log"
    G_RC=$?
    echo "[$(stamp)] Q4: validate rc=$V_RC vet rc=$G_RC"
} >> "$Q/q4.log" 2>&1
if [ "$V_RC" -eq 0 ] && [ "$G_RC" -eq 0 ]; then echo done > "$Q/q4.done"; else echo fail > "$Q/q4.fail"; exit 1; fi
echo "[$(stamp)] QUANTIZE CHAIN DONE df=$(dfree)G"
