#!/bin/bash
# run_s5_t2.sh — quality-axis T2 stage S5: load test + PPL vs UD reference (CPU-only).
# Protocol pinned from results/converter-tier1/README.md §8 + engine-slice record:
#   fixture ppl_sample.txt (sha256 bb6b5357... verified at runtime), 2 x 512 chunks,
#   -c 512 -b 512, -fa off, -ot per_layer_token_embd=CPU, -ngl 0 (CPU-reference arm primary).
# Arms: t2 (new IQ2_XXS+imatrix pair, part-1) vs ud (official UD reference, part-1) —
#   SAME window, SAME protocol, via scripts/eval_harness.py ppl mode (stamped JSON) +
#   compare mode (verdict JSON, tol 0.02 = the same-artifact parity tolerance; the
#   cross-artifact delta is interpreted in the record, tier-1 §8 precedent).
# GPU: NOT required for the PPL delta question -> zero GPU legs (resource discipline:
#   co-tenant chunker lane; sha256 probe still stamped for the record's window class).
# Markers: s5/*.done|fail ; outputs s5/ppl_t2.json|md|log, s5/ppl_ud.json|md|log,
#          s5/compare_t2_vs_ud.json, s5/summary.txt (leading-numeric extraction).
set -uo pipefail
OUT=$HOME/models/converter/t2
S5=$OUT/s5
CONV=$HOME/models/converter
BIN=$HOME/llama.cpp_stockpin/build-sycl/bin
T2_PART1=$OUT/split/Qwen4-35B-A3B-CONV-T2-IQ2_XXS-00001-of-00002.gguf
UD_PART1=$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
FIXTURE=$CONV/ppl_sample.txt
mkdir -p "$S5"
set +u; source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; set -u
stamp() { date -u +%FT%TZ; }

echo "[$(stamp)] S5 start (CPU-only: load + PPL t2/ud + compare)" > "$S5/s5.log"

# ---- preflight: host state + window probe (stamped for the record; no GPU gating needed) --
{
    echo "== uptime =="; uptime
    echo "== long jobs (bracket patterns) =="; ps aux | grep -E "[l]lama-|[c]c1plus|[n]inja|[i]matrix" | head -5
    echo "== health probe: sha256 of a real 1GB file (quiet ~5-6s vs contended 9-30s) =="
    dd if=/dev/zero of=/tmp/s5probe.bin bs=1M count=1024 status=none 2>/dev/null
    timeout 90 /usr/bin/time -f "real=%e" sha256sum /tmp/s5probe.bin 2>&1 | tail -1
    rm -f /tmp/s5probe.bin
} > "$S5/preflight.log" 2>&1
PROBE=$(grep -oE "real=[0-9.]+" "$S5/preflight.log" | tail -1 | cut -d= -f2)
WINDOW=$(python3 -c "print('quiet' if float('${PROBE:-99}') < 7.0 else 'contended')")
echo "[$(stamp)] health probe real=${PROBE:-?}s -> window_class=$WINDOW (informational: CPU arms are window-robust; PPL is deterministic compute)" >> "$S5/s5.log"
echo "$WINDOW" > "$S5/window_class.txt"

# ---- fixture integrity (sha256-pinned; harness FIXTURE_SHA256 must match) -----------
FSHA=$(sha256sum "$FIXTURE" | cut -d' ' -f1)
if [ "$FSHA" != "bb6b535765436542b802ae501e29e06cbfc4272fd8fabe8d7b6734daa55c88c5" ]; then
    echo "[$(stamp)] FIXTURE SHA MISMATCH: $FSHA" >> "$S5/s5.log"; echo fail > "$S5/s5.fail"; exit 1
fi
echo "[$(stamp)] fixture sha OK ($FSHA)" >> "$S5/s5.log"

# ---- L: load test (the load IS the split-contract test; 'tensor not found' = defect) ----
echo "[$(stamp)] L: load test (llama-cli -ngl 0, 2-token gen, part-1 of the T2 pair)" >> "$S5/s5.log"
timeout 1800 "$BIN/llama-cli" -m "$T2_PART1" -ngl 0 -p "The quick brown fox" \
    -n 2 --no-warmup -fa off > "$S5/load_test.log" 2>&1
L_RC=$?
if grep -qi "tensor.*not found\|failed.*load\|error loading" "$S5/load_test.log"; then
    L_RC=99  # split-KV / contract defect — fatal
fi
echo "[$(stamp)] L rc=$L_RC" >> "$S5/s5.log"
if [ $L_RC -ne 0 ]; then echo fail > "$S5/load.fail"; exit 1; fi
echo done > "$S5/load.done"

# ---- P: PPL arms via eval_harness.py (t2 + ud same-window control) ---------------------
HARNESS=$OUT/tools/eval_harness.py
for ARM in "t2:$T2_PART1:t2-iq2xxs-imatrix" "ud:$UD_PART1:ud-reference-control"; do
    NAME=${ARM%%:*}; REST=${ARM#*:}; M=${REST%%:*}; LABEL=${REST#*:}
    echo "[$(stamp)] P:$NAME harness ppl arm (label=$LABEL)" >> "$S5/s5.log"
    timeout 4200 python3 "$HARNESS" ppl \
        --bin "$BIN/llama-perplexity" --model "$M" --fixture "$FIXTURE" \
        --label "$LABEL" --ngl 0 -ot per_layer_token_embd=CPU --fa off \
        --ctx 512 --batch 512 --chunks 2 --timeout 3600 \
        --out "$S5/ppl_$NAME.json" --md "$S5/ppl_$NAME.md" --log "$S5/ppl_$NAME.log" \
        >> "$S5/s5.log" 2>&1
    echo "[$(stamp)] P:$NAME rc=$?" >> "$S5/s5.log"
    [ -f "$S5/ppl_$NAME.json" ] || { echo fail > "$S5/ppl.fail"; exit 1; }
done
echo done > "$S5/ppl.done"

# ---- C: compare verdict (tol 0.02 = parity tolerance; delta interpretation in record) ----
python3 "$HARNESS" compare --a "$S5/ppl_t2.json" --b "$S5/ppl_ud.json" \
    --mode ppl --tol 0.02 --out "$S5/compare_t2_vs_ud.json" \
    >> "$S5/s5.log" 2>&1
echo "[$(stamp)] C rc=$?" >> "$S5/s5.log"

# ---- summary extraction (leading-numeric regex; no ± tails into arithmetic) --------------
{
    echo "== S5 summary $(stamp) window_class=$WINDOW =="
    for F in ppl_t2 ppl_ud; do
        P=$(python3 -c "import json;d=json.load(open('$S5/$F.json'));c=[x for x in d['checks'] if x['name']=='ppl_parse'][0]['numbers'];print(c['final_ppl'],c['final_unc'],c['n_tokens'],sep=' ')")
        echo "$F: ppl=$(echo "$P" | sed 's/[^0-9.].*//;s/ .*//') raw='$P'"
    done
    CMP=$(python3 -c "import json;d=json.load(open('$S5/compare_t2_vs_ud.json'));c=[x for x in d['checks'] if x['name']=='ppl_delta'][0];print(c['status'],c['numbers']['ppl_a'],c['numbers']['ppl_b'],c['numbers']['rel_delta'],sep=' ')")
    echo "compare: $CMP"
    echo "reference deltas (tier-1 record): conv-Q2_K-no-imatrix 1.2379 vs UD 1.1032 = +12.2%; UD refs 1.1028 CPU / 1.1030 SYCL"
} > "$S5/summary.txt" 2>&1
# marker honesty: s5.done only when both arms parsed AND a compare verdict exists
# (a FAIL compare verdict is a valid recorded outcome — a MISSING number is not)
OK=1
grep -q "^ppl_t2: ppl=[0-9]" "$S5/summary.txt" || OK=0
grep -q "^ppl_ud: ppl=[0-9]" "$S5/summary.txt" || OK=0
grep -qE "^compare: (PASS|FAIL)" "$S5/summary.txt" || OK=0
if [ $OK -eq 1 ]; then
    echo done > "$S5/s5.done"
else
    echo "[$(stamp)] S5 summary validation FAILED (OK=$OK) — see summary.txt" >> "$S5/s5.log"
    echo fail > "$S5/s5.fail"; exit 1
fi
echo "[$(stamp)] S5 DONE window=$WINDOW validated=$OK" >> "$S5/s5.log"
