#!/usr/bin/env bash
# verify_chain.sh — engine-op post-build validation chain (steps A+B).
# Waits for build-engine-op.done (RC=0 required), then runs stages in order.
# Each stage logs to verify-logs/ with rc + UTC stamps; S1 (op-test) gates
# the chain; later stages are independent (failures recorded, chain continues).
# Stages:
#   S1 op-level test (compile + SYCL/CPU runs)          [GATE]
#   S2 production-config smoke (fused ON + graphs ON)   [capture compat]
#   S3 step-A graph campaign run5 (fused pinned OFF)
#   S4 MTP-off determinism isolation (graphs off vs on)
#   S5 fused-on vs off determinism (MTP off, graphs off)
#   S6 PPL fused-on vs 12-08 reference (tol 0.02)
#   S7 VAL-APEX tg128 graph A/B (step A(ii))
#   S8 UD tg128 fused A-B-A perf (step B perf)
#   S9 router-role census fused0 vs fused1 (GGML_SCHED_DEBUG=2)
set -uo pipefail

cd "$HOME/arc-infer-engine-op" || exit 1
LOGD="$HOME/arc-infer-engine-op/verify-logs"
mkdir -p "$LOGD"
stamp() { date -u +%FT%TZ; }
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }

echo "CHAIN WAIT start $(stamp)"
for _ in $(seq 1 360); do
  [ -f build-engine-op.done ] && break
  sleep 30
done
if [ ! -f build-engine-op.done ]; then echo "CHAIN ABORT: build never finished (3h wait)"; exit 1; fi
BUILDRC="$(cat build-engine-op.done)"
echo "build done: $BUILDRC at $(stamp)"
if [ "$BUILDRC" != "RC=0" ]; then echo "CHAIN ABORT: build $BUILDRC — fix before validation"; exit 1; fi

# oneAPI setvars with the nounset guard
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

UD="$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
BIN="$HOME/llama.cpp_mainline/build-sycl/bin"
ROOT="$HOME/arc-infer-engine-slice"

echo "=== window-probe-pre-chain: $(probe) s"

# ---------------------------------------------------------------- S1 (GATE)
echo "=== S1 op-test start $(stamp)"
g++ -O2 -std=c++17 -I "$HOME/llama.cpp_mainline/ggml/include" -I kernel-lab-src \
  test_router_fused.cpp -o test_router_fused \
  -L "$BIN" -lggml -lggml-base -lggml-cpu -lggml-sycl -Wl,-rpath,"$BIN" \
  > "$LOGD/s1-compile.log" 2>&1
rc=$?; echo "S1 compile rc=$rc"
if [ $rc -ne 0 ]; then echo "CHAIN ABORT: S1 compile failed:"; tail -25 "$LOGD/s1-compile.log"; exit 1; fi
timeout 900 ./test_router_fused > "$LOGD/s1-run.log" 2>&1; rc1=$?; echo "S1 run(SYCL+CPU) rc=$rc1"
timeout 300 ./test_router_fused --cpu-only > "$LOGD/s1-cpu.log" 2>&1; rc2=$?; echo "S1 cpu-only rc=$rc2"
if [ $rc1 -ne 0 ] || [ $rc2 -ne 0 ]; then
  echo "CHAIN ABORT: S1 correctness failed (rc1=$rc1 rc2=$rc2) — inspect $LOGD/s1-{run,cpu}.log"; exit 1
fi
echo "=== S1 done $(stamp)"

# ---------------------------------------------------------------- S2
echo "=== S2 fused-on+graph-on smoke start $(stamp)"
S2OUT="$ROOT/fusedgraph_smoke"; mkdir -p "$S2OUT"
if SLICE_GRAPH=1 OUT_DIR="$S2OUT" PORT=8100 bash engine_slice.sh serve > "$LOGD/s2-serve.log" 2>&1; then
  grep -in "router" "$S2OUT/server.log" 2>/dev/null | head -8 > "$LOGD/s2-router-lines.log" 2>&1 || true
  python3 eval_harness.py smoke --url http://127.0.0.1:8100 --n-predict 32 --seed 1234 --timeout 300 \
    --out "$S2OUT/smoke.json" --md "$S2OUT/smoke.md" > "$LOGD/s2-smoke.log" 2>&1
  echo "S2 smoke rc=$?"
  SLICE_GRAPH=1 OUT_DIR="$S2OUT" PORT=8100 bash engine_slice.sh stop >> "$LOGD/s2-serve.log" 2>&1
else
  echo "S2 SERVE FAIL rc=$? (see $LOGD/s2-serve.log)"
fi
echo "=== S2 done $(stamp)"

# ---------------------------------------------------------------- S3
echo "=== S3 run5 graph campaign (both arms, GGML_ROUTER_FUSED=0) start $(stamp)"
GGML_ROUTER_FUSED=0 bash ab_graph_serve.sh > "$LOGD/s3-campaign.log" 2>&1
echo "S3 rc=$? at $(stamp)"

# ---------------------------------------------------------------- S4
echo "=== S4 MTP-off determinism isolation start $(stamp)"
bash mtp_off_det_ab.sh > "$LOGD/s4-mtpoff.log" 2>&1
echo "S4 rc=$? at $(stamp)"

# ---------------------------------------------------------------- S5
echo "=== S5 fused det A/B start $(stamp)"
bash fused_det_ab.sh > "$LOGD/s5-fuseddet.log" 2>&1
echo "S5 rc=$? at $(stamp)"

# ---------------------------------------------------------------- S6
echo "=== S6 PPL fused-on start $(stamp)"
S6OUT="$ROOT/fusedppl"; mkdir -p "$S6OUT"
python3 eval_harness.py ppl --bin "$BIN/llama-perplexity" --model "$UD" \
  --label "fused-on-$(date -u +%Y%m%dT%H%M%SZ)" \
  --ctx 512 --batch 512 --chunks 2 --ngl 99 --fa off \
  --timeout 1800 --log "$LOGD/s6-ppl-raw.log" \
  --out "$S6OUT/ppl.json" --md "$S6OUT/ppl.md" > "$LOGD/s6-ppl.log" 2>&1
echo "S6 ppl rc=$? at $(stamp)"
REF="$ROOT/records/ppl_sycl.json"
if [ -f "$REF" ]; then
  python3 eval_harness.py compare --a "$S6OUT/ppl.json" --b "$REF" \
    --out "$S6OUT/ppl_compare.json" --md "$S6OUT/ppl_compare.md" > "$LOGD/s6-compare.log" 2>&1
  echo "S6 compare rc=$? (vs $REF)"
else
  echo "S6 compare SKIPPED: reference $REF missing"
fi

# ---------------------------------------------------------------- S7
echo "=== S7 VAL A/B start $(stamp)"
bash val_ab_graph.sh > "$LOGD/s7-val.log" 2>&1
echo "S7 rc=$? at $(stamp)"

# ---------------------------------------------------------------- S8
echo "=== S8 perf A/B start $(stamp)"
bash fused_perf_ab.sh > "$LOGD/s8-perf.log" 2>&1
echo "S8 rc=$? at $(stamp)"

# ---------------------------------------------------------------- S9
echo "=== S9 census start $(stamp)"
GGML_SCHED_DEBUG=2 GGML_ROUTER_FUSED=0 timeout 1200 "$BIN/llama-bench" -m "$UD" -r 1 -ngl 99 -fa 1 -p 0 -n 4 -v \
  > "$LOGD/s9-census-fused0.log" 2>&1
echo "S9 census-fused0 rc=$?"
GGML_SCHED_DEBUG=2 GGML_ROUTER_FUSED=1 timeout 1200 "$BIN/llama-bench" -m "$UD" -r 1 -ngl 99 -fa 1 -p 0 -n 4 -v \
  > "$LOGD/s9-census-fused1.log" 2>&1
echo "S9 census-fused1 rc=$?"
echo "S9 done $(stamp)"

echo "=== window-probe-post-chain: $(probe) s"
echo "CHAIN DONE $(stamp)"