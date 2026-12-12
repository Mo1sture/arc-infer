#!/bin/bash
# run_s5_tier.sh — tiers-extra lane S5: load test + PPL (tier arm + UD control, same window).
# Env: TIER=iq3s|q3k|q4k|iq3xxs (required). Protocol t2r-identical (D7): fixture sha-pinned,
# 2x512 chunks, -c 512 -b 512 -fa off, -ot per_layer_token_embd=CPU, -ngl 0 CPU arms;
# eval_harness ppl + compare (tol 0.02); UD control must reproduce the 1.1028-1.1039 band.
# Markers: <tier>/s5/{load,ppl,s5}.done|fail
set -uo pipefail
OUT=$HOME/models/converter/tiers-extra
CONV=$HOME/models/converter
BIN=$HOME/llama.cpp_stockpin/build-sycl/bin
TIER=${TIER:?TIER env required}
case "$TIER" in
    iq3s)   PREFIX=Qwen4-35B-A3B-CONV-T3-IQ3_S;   LABEL=t3-iq3s ;;
    q3k)    PREFIX=Qwen4-35B-A3B-CONV-T4-Q3_K;    LABEL=t4-q3k ;;
    q4k)    PREFIX=Qwen4-35B-A3B-CONV-T5-Q4_K;    LABEL=t5-q4k ;;
    iq3xxs) PREFIX=Qwen4-35B-A3B-CONV-T6-IQ3_XXS; LABEL=t6-iq3xxs ;;
    *) echo "bad TIER=$TIER"; exit 2 ;;
esac
T=$OUT/$TIER
S5=$T/s5
TIER_PART1=$T/split/$PREFIX-00001-of-00002.gguf
UD_PART1=$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
FIXTURE=$CONV/ppl_sample.txt
HARNESS=$OUT/tools/eval_harness.py
mkdir -p "$S5"
set +u; source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; set -u
stamp() { date -u +%FT%TZ; }

echo "[$(stamp)] S5 start tier=$TIER (CPU-only: load + PPL tier/ud + compare)" > "$S5/s5.log"

# ---- preflight: host state + window probe (informational; CPU arms window-robust) -------
{
    echo "== uptime =="; uptime
    echo "== lane procs (bracket patterns; sibling mesh stamp) =="
    ps aux | grep -E "[l]lama-|[c]c1plus|[n]inja|[i]matrix|[q]uant|[c]onvert" | head -6
    echo "== health probe: sha256 of a real 1GB file (quiet ~5-6s vs contended 9-30s) =="
    dd if=/dev/zero of=/tmp/s5probe.bin bs=1M count=1024 status=none 2>/dev/null
    timeout 90 /usr/bin/time -f "real=%e" sha256sum /tmp/s5probe.bin 2>&1 | tail -1
    rm -f /tmp/s5probe.bin
} > "$S5/preflight.log" 2>&1
PROBE=$(grep -oE "real=[0-9.]+" "$S5/preflight.log" | tail -1 | cut -d= -f2)
WINDOW=$(python3 -c "print('quiet' if float('${PROBE:-99}') < 7.0 else 'contended')")
echo "[$(stamp)] health probe real=${PROBE:-?}s -> window_class=$WINDOW (informational)" >> "$S5/s5.log"
echo "$WINDOW" > "$S5/window_class.txt"

# ---- fixture integrity (sha256-pinned) ---------------------------------------------------
FSHA=$(sha256sum "$FIXTURE" | cut -d' ' -f1)
if [ "$FSHA" != "bb6b535765436542b802ae501e29e06cbfc4272fd8fabe8d7b6734daa55c88c5" ]; then
    echo "[$(stamp)] FIXTURE SHA MISMATCH: $FSHA" >> "$S5/s5.log"; echo fail > "$S5/s5.fail"; exit 1
fi
echo "[$(stamp)] fixture sha OK ($FSHA)" >> "$S5/s5.log"

# ---- L: load test (the load IS the split-contract test; 'tensor not found' = defect) -----
echo "[$(stamp)] L: load test (llama-cli -ngl 0, 2-token gen, part-1 of the $TIER pair)" >> "$S5/s5.log"
timeout 1800 "$BIN/llama-cli" -m "$TIER_PART1" -ngl 0 -p "The quick brown fox" \
    -n 2 --no-display-prompt >> "$S5/load_test.log" 2>&1
L_RC=$?
echo "[$(stamp)] L rc=$L_RC" >> "$S5/s5.log"
[ $L_RC -eq 0 ] || { echo fail > "$S5/load.fail"; echo fail > "$S5/s5.fail"; exit 1; }
echo done > "$S5/load.done"

# ---- VRAM gate + bounded arm runner (the t2r pattern) ------------------------------------
vram_free() {
    set +u; source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; set -u
    timeout 30 "$BIN/llama-perplexity" --list-devices 2>/dev/null \
        | grep -oE "[0-9]+ MiB free" | head -1 | grep -oE "^[0-9]+"
}
gate_wait() {
    local F W=0
    while [ $W -lt 15 ]; do
        F=$(vram_free || echo 0)
        echo "[$(stamp)] vram gate: free=${F:-0}MiB (need >=2000) wait=$W" >> "$S5/s5.log"
        if [ "${F:-0}" -ge 2000 ] 2>/dev/null; then return 0; fi
        sleep 60; W=$((W+1))
    done
    return 1
}
run_arm() { # $1=name $2=model $3=label — max 3 attempts, gate-checked, evidence-preserving
    local NAME=$1 M=$2 LABEL=$3 A=1 RC
    while [ $A -le 3 ]; do
        gate_wait || echo "[$(stamp)] P:$NAME gate timeout — attempting anyway (bounded)" >> "$S5/s5.log"
        echo "[$(stamp)] P:$NAME harness ppl arm attempt $A (label=$LABEL)" >> "$S5/s5.log"
        timeout 4200 python3 "$HARNESS" ppl \
            --bin "$BIN/llama-perplexity" --model "$M" --fixture "$FIXTURE" \
            --label "$LABEL" --ngl 0 -ot per_layer_token_embd=CPU --fa off \
            --ctx 512 --batch 512 --chunks 2 --timeout 3600 \
            --out "$S5/ppl_$NAME.json" --md "$S5/ppl_$NAME.md" --log "$S5/ppl_$NAME.log" \
            >> "$S5/s5.log" 2>&1
        RC=$?
        if [ $RC -eq 0 ] && [ -f "$S5/ppl_$NAME.json" ] && python3 -c "import json,sys; sys.exit(0 if json.load(open('$S5/ppl_$NAME.json')).get('status')=='PASS' else 1)" 2>/dev/null; then
            echo "[$(stamp)] P:$NAME PASS (attempt $A)" >> "$S5/s5.log"
            return 0
        fi
        echo "[$(stamp)] P:$NAME attempt $A FAIL rc=$RC — preserving + retrying" >> "$S5/s5.log"
        mv "$S5/ppl_$NAME.json" "$S5/ppl_$NAME.fail$A.json" 2>/dev/null
        mv "$S5/ppl_$NAME.md" "$S5/ppl_$NAME.fail$A.md" 2>/dev/null
        A=$((A+1))
    done
    return 1
}
run_arm "$TIER" "$TIER_PART1" "$LABEL" || { echo fail > "$S5/ppl.fail"; exit 1; }
run_arm ud "$UD_PART1" ud-reference-control || { echo fail > "$S5/ppl.fail"; exit 1; }
echo done > "$S5/ppl.done"

# ---- C: compare verdict (tol 0.02 = parity tolerance; delta interpretation in record) ----
python3 "$HARNESS" compare --a "$S5/ppl_$TIER.json" --b "$S5/ppl_ud.json" \
    --mode ppl --tol 0.02 --out "$S5/compare_vs_ud.json" \
    >> "$S5/s5.log" 2>&1
echo "[$(stamp)] C rc=$?" >> "$S5/s5.log"

# ---- summary extraction (leading-numeric regex; marker honesty) ----------------------------
{
    echo "== S5 summary $(stamp) window_class=$WINDOW tier=$TIER =="
    for F in "ppl_$TIER" ppl_ud; do
        P=$(python3 -c "import json;d=json.load(open('$S5/$F.json'));c=[x for x in d['checks'] if x['name']=='ppl_parse'][0]['numbers'];print(c['final_ppl'],c['final_unc'],c['n_tokens'],sep=' ')" 2>/dev/null)
        echo "$F: ppl=$(echo "$P" | sed 's/[^0-9.].*//;s/ .*//') raw='$P'"
    done
    CMP=$(python3 -c "import json;d=json.load(open('$S5/compare_vs_ud.json'));c=[x for x in d['checks'] if x['name']=='ppl_delta'][0];print(c['status'],c['numbers']['ppl_a'],c['numbers']['ppl_b'],c['numbers']['rel_delta'],sep=' ')" 2>/dev/null)
    echo "compare: $CMP"
    echo "reference deltas: UD control band 1.1028-1.1039 (#86 reproduction); T2R +12.55%; tier-1 +12.2%"
} > "$S5/summary.txt" 2>&1
OK=1
grep -q "^ppl_$TIER: ppl=[0-9]" "$S5/summary.txt" || OK=0
grep -q "^ppl_ud: ppl=[0-9]" "$S5/summary.txt" || OK=0
grep -qE "^compare: (PASS|FAIL)" "$S5/summary.txt" || OK=0
if [ $OK -eq 1 ]; then
    echo done > "$S5/s5.done"
else
    echo "[$(stamp)] S5 summary validation FAILED (OK=$OK)" >> "$S5/s5.log"
    echo fail > "$S5/s5.fail"; exit 1
fi
echo "[$(stamp)] S5 DONE tier=$TIER window=$WINDOW validated=$OK" >> "$S5/s5.log"
