#!/bin/bash
# run_tier.sh — tiers-extra lane: per-tier body chain (convert -> quantize -> emit -> gates).
# Env: TIER=iq3s|q3k|q4k|iq3xxs (required). Two-file tier-1 route (D1): body --no-ple q8_0
# -> quantize (tier type file + 80.12% imatrix bank reuse) -> delete body-q8 -> emit pair
# (body-quant + the shared ple-quant) -> S4 gates.
# Stages: C0 preflight -> C1 body convert -> C1v verify -> Q1 body quantize -> Q1v verify ->
#         Q2 delete body-q8 -> Q3 emit pair -> Q4 gates.  Markers: <tier>/{c1,q1,q3,q4}.done|fail
set -uo pipefail
OUT=$HOME/models/converter/tiers-extra
CONV=$HOME/models/converter
HF=$HOME/models/hf/Qwen4-35B-A3B
TREE=$HOME/llama.cpp_stockpin
VENV=$HOME/conv-venv
BIN=$HOME/llama.cpp_stockpin/build-sycl/bin
BANK=$CONV/t2r/imatrix_t2r_final.gguf   # the 80.12% bank (D2 — tier-independent stats, reused)
TIER=${TIER:?TIER env required (iq3s|q3k|q4k|iq3xxs)}
case "$TIER" in
    iq3s)   CLASS=IQ3_S;   PREFIX=Qwen4-35B-A3B-CONV-T3-IQ3_S;   TYPEFILE=$OUT/typefiles/types_iq3s.txt;   OEST=16 ;;
    q3k)    CLASS=Q3_K;    PREFIX=Qwen4-35B-A3B-CONV-T4-Q3_K;    TYPEFILE=$OUT/typefiles/types_q3k.txt;    OEST=16 ;;
    q4k)    CLASS=Q4_K;    PREFIX=Qwen4-35B-A3B-CONV-T5-Q4_K;    TYPEFILE=$OUT/typefiles/types_q4k.txt;    OEST=21 ;;
    iq3xxs) CLASS=IQ3_XXS; PREFIX=Qwen4-35B-A3B-CONV-T6-IQ3_XXS; TYPEFILE=$OUT/typefiles/types_iq3xxs.txt; OEST=15 ;;
    *) echo "bad TIER=$TIER"; exit 2 ;;
esac
T=$OUT/$TIER
Q=$T/quant; SPLIT=$T/split; GATES=$T/gates
mkdir -p "$Q" "$SPLIT" "$GATES" "$OUT/logs"
set +u; source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; set -u
stamp() { date -u +%FT%TZ; }
dfree() { df -BG --output=avail / | tail -1 | tr -dc '0-9'; }

# dfwatch (60s trajectory through the whole chain; the t2 pattern)
# Guard: a script re-read (the fd-255-closed class observed 2026-12-12) must not
# stick the main script in the loop or start a second one — marker makes it skip-able.
if [ ! -f "$T/.watch_started" ]; then
    touch "$T/.watch_started"
    (
        while [ ! -f "$T/chain.done" ] && [ ! -f "$T/chain.fail" ]; do
            echo "[$(stamp)] tier=$TIER df=$(dfree)G swapfree_kb=$(awk '/SwapFree/{print $2}' /proc/meminfo) load=$(cut -d' ' -f1-3 /proc/loadavg) body_q8=$(stat -c %s "$T/body-q8.gguf" 2>/dev/null || echo 0) body_quant=$(stat -c %s "$Q/body-quant.gguf" 2>/dev/null || echo 0)" >> "$OUT/logs/watch_${TIER}.log"
            sleep 60
        done
    ) &
    WATCH=$!
else
    WATCH=""
fi

echo "[$(stamp)] TIER=$TIER chain start (class=$CLASS prefix=$PREFIX) df=$(dfree)G" > "$T/chain.log"

# ---- C0: preflight --------------------------------------------------------------------
{
    echo "[$(stamp)] C0 preflight df=$(dfree)G tier=$TIER class=$CLASS"
    [ -f "$BANK" ] || { echo "C0 FAIL: missing imatrix bank $BANK"; exit 1; }
    BSHA=$(sha256sum "$BANK" | cut -d' ' -f1)
    echo "[$(stamp)] bank sha256=$BSHA (expect a32f5728... — the 80.12% bank)"
    [ -f "$TYPEFILE" ] || { echo "C0 FAIL: missing type file $TYPEFILE"; exit 1; }
    echo "[$(stamp)] type file: $(grep -c . "$TYPEFILE") lines; expert lines: $(grep -c "ffn_.*_exps" "$TYPEFILE")"
    [ -f "$OUT/ple/ple-quant.gguf" ] || { echo "C0 FAIL: missing shared ple-quant (run run_ple.sh first)"; exit 1; }
    if ! PYTHONPATH=$TREE/gguf-py "$VENV/bin/python" -c "import torch, transformers, safetensors, gguf" >> "$T/chain.log" 2>&1; then
        echo "[$(stamp)] venv import check FAILED" >> "$T/chain.log"; exit 1
    fi
    # S2 coverage guard (Q0 best-effort — the t2 pattern): every quantizable role covered
    if [ -f "$OUT/tools/convert_s2_select.py" ] && [ -f "$OUT/tools/ud_ground_truth.json" ]; then
        PYTHONPATH="$OUT/tools" python3 "$OUT/tools/convert_s2_select.py" \
            --matrix-src "$OUT/tools/ud_ground_truth.json" --imatrix-mode parity \
            --coverage-from-gguf "$T/body-q8.gguf" > "$T/logs_q0_coverage.log" 2>&1 || true
        grep -icE "uncovered" "$T/logs_q0_coverage.log" 2>/dev/null | sed 's/^/[coverage] uncovered-line-count: /' || echo "[coverage] check skipped (no body-q8 yet or tool missing)"
    fi
} >> "$T/chain.log" 2>&1 || { echo fail > "$T/chain.fail"; kill "$WATCH" 2>/dev/null; exit 1; }

# ---- C1: body convert (--no-ple --outtype q8_0) ----------------------------------------
# Resume guard FIRST (a completed body-q8 at the tier-1 size class needs no disk headroom):
# the 2026-12-12 re-read class made the first attempt's convert durable; skip it.
if [ -f "$T/body-q8.gguf" ] && [ "$(stat -c %s "$T/body-q8.gguf")" -ge 38000000000 ] && [ "$(stat -c %s "$T/body-q8.gguf")" -le 38400000000 ]; then
    echo "[$(stamp)] C1 SKIP: body-q8.gguf present at the size class ($(stat -c %s "$T/body-q8.gguf") B in [38.0e9,38.4e9]) — convert durable across the restart" >> "$T/chain.log"
else
FREE=$(dfree)
if [ "$FREE" -lt 46 ]; then
    echo "[$(stamp)] C1 ABORT: ${FREE}G < 46G (38.2G output + 8G margin)" >> "$T/chain.log"
    echo fail > "$T/chain.fail"; kill "$WATCH" 2>/dev/null; exit 1
fi
echo "[$(stamp)] C1 start: body --no-ple --outtype q8_0 (df=${FREE}G)" >> "$T/chain.log"
T0=$(date +%s)
PYTHONPATH=$TREE/gguf-py "$VENV/bin/python" "$TREE/convert_hf_to_gguf.py" "$HF" \
    --outtype q8_0 --no-ple --outfile "$T/body-q8.gguf" --verbose >> "$T/chain.log" 2>&1
RC=$?
T1=$(date +%s)
echo "[$(stamp)] C1 rc=$RC wall_s=$((T1-T0)) df=$(dfree)G" >> "$T/chain.log"
if [ $RC -ne 0 ] || [ ! -f "$T/body-q8.gguf" ]; then
    echo fail > "$T/chain.fail"; kill "$WATCH" 2>/dev/null; exit 1
fi
fi
# C1v: size + tensor-count verify (the tier-1 determinism class: 38,219,227,456 B / 911 tensors)
if [ ! -f "$T/c1.done" ]; then
SZ=$(stat -c %s "$T/body-q8.gguf")
python3 "$CONV/gguf_model_info.py" "$T/body-q8.gguf" > "$T/c1v.log" 2>&1
{
    echo "[$(stamp)] C1v: body-q8 ${SZ} B (tier-1 class 38,219,227,456 B; expect [38.0e9,38.4e9]); tensors: $(grep -oE 'tensors: [0-9]+' "$T/c1v.log" | head -1)"
} >> "$T/chain.log"
[ "$SZ" -ge 38000000000 ] && [ "$SZ" -le 38400000000 ] || { echo "[$(stamp)] C1v SIZE FAIL" >> "$T/chain.log"; echo fail > "$T/chain.fail"; kill "$WATCH" 2>/dev/null; exit 1; }
grep -q "tensors: 911" "$T/c1v.log" || { echo "[$(stamp)] C1v TENSOR-COUNT FAIL (expect 911)" >> "$T/chain.log"; echo fail > "$T/chain.fail"; kill "$WATCH" 2>/dev/null; exit 1; }
echo done > "$T/c1.done"
fi

# ---- Q1: body quantize (tier type file + bank + allow-requantize) ------------------------
if [ ! -f "$T/q1.done" ]; then
FREE=$(dfree)
if [ "$FREE" -lt $((OEST + 8)) ]; then
    echo "[$(stamp)] Q1 ABORT: ${FREE}G < $((OEST + 8))G (output ~${OEST}G + 8G margin)" >> "$T/chain.log"
    echo fail > "$T/chain.fail"; kill "$WATCH" 2>/dev/null; exit 1
fi
echo "[$(stamp)] Q1 start: body quantize class=$CLASS + bank, df=${FREE}G" >> "$T/chain.log"
T0=$(date +%s)
"$BIN/llama-quantize" --tensor-type-file "$TYPEFILE" --allow-requantize \
    --imatrix "$BANK" \
    --override-kv general.name=str:Qwen4-35B-A3B \
    "$T/body-q8.gguf" "$Q/body-quant.gguf" "$CLASS" 3 >> "$T/chain.log" 2>&1
RC=$?
T1=$(date +%s)
WALL=$((T1-T0))
echo "[$(stamp)] Q1 rc=$RC wall_s=$WALL out=$(stat -c %s "$Q/body-quant.gguf" 2>/dev/null || echo 0) B df=$(dfree)G" >> "$T/chain.log"
# pit-check (D9): wall > 2x the T2R class (4080s, output-size-scaled) -> health sample + record
if [ "$WALL" -gt 8160 ]; then
    echo "[$(stamp)] Q1 PIT-CHECK: wall ${WALL}s > 8160s (2x T2R class) — health sample:" >> "$T/chain.log"
    ps -eO pid,pcpu,stat,wchan:20,comm --sort=-pcpu | head -8 >> "$T/chain.log" 2>&1
fi
if [ $RC -ne 0 ] || [ ! -f "$Q/body-quant.gguf" ]; then
    echo fail > "$T/chain.fail"; kill "$WATCH" 2>/dev/null; exit 1
fi
python3 "$CONV/gguf_model_info.py" "$Q/body-quant.gguf" > "$T/q1v.log" 2>&1
grep -q "tensors: 911" "$T/q1v.log" || { echo "[$(stamp)] Q1v FAIL (expect 911)" >> "$T/chain.log"; echo fail > "$T/chain.fail"; kill "$WATCH" 2>/dev/null; exit 1; }
echo done > "$T/q1.done"
fi

# ---- Q2: delete body-q8 (the tier-1 Q2 step — frees 38.2G before the emit) ---------------
if [ ! -f "$T/q2.done" ]; then
SZ=$(stat -c %s "$T/body-q8.gguf" 2>/dev/null || echo 0)
rm -f "$T/body-q8.gguf"
echo "[$(stamp)] Q2: deleted body-q8.gguf (${SZ} B transient); df=$(dfree)G" >> "$T/chain.log"
echo done > "$T/q2.done"
fi

# ---- Q3: emit pair (body-quant + shared ple-quant) -----------------------------------------
if [ ! -f "$T/q3.done" ]; then
FREE=$(dfree)
if [ "$FREE" -lt 26 ]; then
    echo "[$(stamp)] Q3 ABORT: ${FREE}G < 26G (pair ~${OEST}+10.7G + 6G margin)" >> "$T/chain.log"
    echo fail > "$T/chain.fail"; kill "$WATCH" 2>/dev/null; exit 1
fi
echo "[$(stamp)] Q3 start: emit prefix=$PREFIX df=${FREE}G" >> "$T/chain.log"
python3 "$OUT/tools/emit_split_gguf.py" --body "$Q/body-quant.gguf" --ple "$OUT/ple/ple-quant.gguf" \
    --prefix "$PREFIX" --outdir "$SPLIT" --verify >> "$T/chain.log" 2>&1
RC=$?
if [ $RC -ne 0 ]; then
    echo "[$(stamp)] Q3 FAILED rc=$RC" >> "$T/chain.log"; echo fail > "$T/chain.fail"; kill "$WATCH" 2>/dev/null; exit 1
fi
{
    echo "[$(stamp)] Q3 done: pair emitted; df=$(dfree)G"
    stat -c "%s %n" "$SPLIT"/$PREFIX-*.gguf
    sha256sum "$SPLIT"/$PREFIX-*.gguf | cut -c1-24,65-200
} >> "$T/chain.log" 2>&1
echo done > "$T/q3.done"
fi

# ---- Q4: S4 gates (gate#1 validate + gate#2 vet; tools staged with data/ siblings) ----------
if [ ! -f "$T/q4.done" ]; then
{
    echo "[$(stamp)] Q4 start: gates"
    python3 "$OUT/tools/gguf_validate.py" "$SPLIT" --json --type-sizes "$OUT/tools/data/ggml_type_sizes.json" > "$GATES/gate1_validate.json" 2>> "$T/chain.log"
    V_RC=$?
    python3 "$OUT/tools/vet_dispatch_coverage.py" "$SPLIT" \
        --rates "$CONV/optime/agg_UD.csv" "$CONV/optime/agg_VAL.csv" --json \
        > "$GATES/gate2_vet.json" 2>> "$T/chain.log"
    G_RC=$?
    echo "[$(stamp)] Q4: validate rc=$V_RC vet rc=$G_RC"
    python3 -c "import json; d=json.load(open('$GATES/gate1_validate.json')); s=d.get('summary',d); print('gate1:', s)" 2>/dev/null || true
    python3 -c "import json; d=json.load(open('$GATES/gate2_vet.json')); s=d.get('summary',d); print('gate2:', {k:s[k] for k in s if 'gap' in str(k).lower() or 'count' in str(k).lower() or 'verdict' in str(k).lower()})" 2>/dev/null || true
} >> "$T/chain.log" 2>&1
if [ "$V_RC" -eq 0 ] && [ "$G_RC" -eq 0 ]; then echo done > "$T/q4.done"; else echo fail > "$T/q4.fail"; fi
fi
echo done > "$T/chain.done"
kill "$WATCH" 2>/dev/null
echo "[$(stamp)] TIER=$TIER CHAIN DONE df=$(dfree)G" >> "$T/chain.log"
