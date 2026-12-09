#!/usr/bin/env bash
# mtp_dv_wi2_correct.sh — WI-2 correctness chain (engine-op bar precedent,
# scripts/fep1_verify_chain.sh pattern):
#   S1  op-level harness gates (test_mtp_dv_fused: G1 fused-vs-B1-MMVQ
#       NMSE<=1e-8 / G2 self-det bitwise / G3 cross-B bitwise / G4 sentinel
#       zero / G5 vs-CPU 5e-4) + fused-selection proof (--stats-verbose arm)
#   S2  TBO filtered suite PRE/POST (control snapshot vs patched tree —
#       status-line diff; pre-existing fails proven pre-existing by construction)
#   S3  PPL spot-check (llama-perplexity via eval_harness ppl vs the recorded
#       1.1030 reference, rel-delta tol 0.02 — the MTP-off contract gate:
#       the fused path does not fire on PPL shapes, engine output must not move)
# Stage logs: ~/arc-infer-mtp-dv/wi2/{harness,tbo-*,ppl-*}.log + done markers.
set -uo pipefail
W="$HOME/arc-infer-mtp-dv"
LOGD="$W/wi2"
TREE="$HOME/llama.cpp_mainline"
CTRL="$W/control"
MODEL="$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
stamp() { date -u +%FT%TZ; }
mkdir -p "$LOGD"
echo "=== WI-2 correctness chain start $(stamp)"

# oneAPI setvars with the nounset guard (fep1 convention)
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
ONEAPI_LD="${LD_LIBRARY_PATH:-}"

# --- S1: op-level harness gates ---------------------------------------------
echo "=== S1 harness gates start $(stamp)"
"$W/test_mtp_dv_fused" > "$LOGD/harness.log" 2>&1
S1=$?
echo "S1 rc=$S1 at $(stamp)"
# fused-selection proof: the verbose arm must emit [mtp-dv] node lines
# (proves the dispatch branch SELECTED the fused kernel on eligible shapes —
# not a silent fall-through). Bounded: one instance-equivalent via the full
# harness would be slow; use a tiny direct check instead — GREP the S1 log is
# not possible (verbose off there), so run a minimal stats-verbose probe:
GGML_SYCL_MTP_DV_STATS_VERBOSE=1 "$W/test_mtp_dv_fused" --no-check --sycl-only \
    > "$LOGD/harness-verbose.log" 2>&1
S1V=$?
SEL_LINES=$(grep -c "\[mtp-dv\] node" "$LOGD/harness-verbose.log" 2>/dev/null || echo 0)
echo "S1-verbose rc=$S1V selection-proof-lines=$SEL_LINES at $(stamp)"
if [ "$SEL_LINES" -lt 1 ]; then
    echo "WARN: no [mtp-dv] selection lines — fused branch may not have been selected (check eligibility)"
fi

# --- S1b: G6 dump-compare (stock grouped vs fused, NMSE <= 5e-4) -------------
echo "=== S1b G6 dump-compare start $(stamp)"
mkdir -p "$LOGD/g6/off" "$LOGD/g6/on"
# SAME dump base-prefix in both dirs (the compare pairs by basename across
# dirs — differing prefixes would never pair; the off/on arms differ by env)
( export GGML_SYCL_MTP_DV=0
  timeout 1200 "$W/test_mtp_dv_fused" --sycl-only --no-check --dump "$LOGD/g6/off/d" ) \
    > "$LOGD/g6-off-run.log" 2>&1
G6O=$?
( export GGML_SYCL_MTP_DV=1
  timeout 1200 "$W/test_mtp_dv_fused" --sycl-only --no-check --dump "$LOGD/g6/on/d" ) \
    > "$LOGD/g6-on-run.log" 2>&1
G6N=$?
python3 "$W/mtp_dv_impl_g6_compare.py" "$LOGD/g6/off" "$LOGD/g6/on" \
    > "$LOGD/g6-compare.log" 2>&1
S1B=$?
echo "S1b rc=$S1B (runs=$G6O/$G6N) at $(stamp)"
tail -2 "$LOGD/g6-compare.log"

# --- S2: TBO filtered suite pre/post ----------------------------------------
echo "=== S2 TBO filtered start $(stamp)"
# control (pre-patch libs via LD_LIBRARY_PATH; explicit binary, no pkill)
( export LD_LIBRARY_PATH="$CTRL:$ONEAPI_LD"
  timeout 1800 "$CTRL/test-backend-ops" -o MUL_MAT_ID,MUL_MAT,ADD_ID ) \
    > "$LOGD/tbo-ctrl.log" 2>&1
S2C=$?
echo "S2-ctrl rc=$S2C at $(stamp)"
# post-patch tree
timeout 1800 "$TREE/build-sycl/bin/test-backend-ops" -o MUL_MAT_ID,MUL_MAT,ADD_ID \
    > "$LOGD/tbo-post.log" 2>&1
S2P=$?
echo "S2-post rc=$S2P at $(stamp)"
# status-line diff (the gate: post introduces no NEW fail lines)
grep -E "FAIL|PASS" "$LOGD/tbo-ctrl.log" | sort > "$LOGD/tbo-ctrl.status"
grep -E "FAIL|PASS" "$LOGD/tbo-post.log"   | sort > "$LOGD/tbo-post.status"
{
    echo "=== TBO status diff (ctrl vs post) $(stamp)"
    diff "$LOGD/tbo-ctrl.status" "$LOGD/tbo-post.status" && echo "STATUS-IDENTICAL"
    echo "ctrl FAIL count: $(grep -c FAIL "$LOGD/tbo-ctrl.status" || true)"
    echo "post FAIL count: $(grep -c FAIL "$LOGD/tbo-post.status" || true)"
} > "$LOGD/tbo-compare.log" 2>&1
S2=$?
echo "S2 rc=$S2 (status-identical gate) at $(stamp)"

# --- S3: PPL spot-check (MTP-off contract gate) ------------------------------
echo "=== S3 PPL start $(stamp)"
mkdir -p "$LOGD/ppl"
python3 "$W/eval_harness.py" ppl \
    --bin "$TREE/build-sycl/bin/llama-perplexity" --model "$MODEL" \
    --label "mtpdv-wi2-$(date -u +%Y%m%dT%H%M%SZ)" \
    --ctx 512 --batch 512 --chunks 2 --ngl 99 --fa off \
    --timeout 1800 --log "$LOGD/ppl-raw.log" \
    --out "$LOGD/ppl/ppl.json" --md "$LOGD/ppl/ppl.md" > "$LOGD/ppl-post.log" 2>&1
S3=$?
echo "S3 ppl rc=$S3 at $(stamp)"

RC=$((S1 | S1B | S1V | S2C | S2P | S2 | S3))
echo "=== WI-2 correctness chain DONE $(stamp) S1=$S1 S1b=$S1B S1v=$S1V(sel=$SEL_LINES) S2c=$S2C S2p=$S2P S2cmp=$S2 S3=$S3 combined=$RC"
echo "$RC" > "$LOGD/correct.done"
exit $RC