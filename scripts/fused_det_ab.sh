#!/usr/bin/env bash
# fused_det_ab.sh — engine-op STEP B E2E correctness: greedy determinism with
# the fused router op ON vs OFF (MTP off, graphs off — isolates the fused
# variable; the MTP-on control-arm divergence is a separate step-A finding,
# results/2026-12-09-engine-op/ §A.i).
# Arms back-to-back same window, warmup lead, pinned fixture prompt,
# temp0/seed1234. Verdict target: within-arm determinism holds both arms;
# cross-arm token compare reports agreement/divergence (fused vs eager =
# different accumulation order => near-tie flips are fp-noise class,
# reported not failed).
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$HOME/arc-infer-engine-slice}"
PORT="${PORT:-8100}"
URL="http://127.0.0.1:$PORT"
FIX="$HERE/tests/fixtures/ppl_sample.txt"

probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }

run_arm() { # <label> <fused 0|1>
  local label="$1" fused="$2"
  local out="$ROOT/fuseddet_$label"
  mkdir -p "$out"
  echo "=== FUSED-DET arm $label (GGML_ROUTER_FUSED=$fused, MTP off, graphs off) start $(date -u +%FT%TZ) probe-pre=$(probe)s"
  SLICE_MTP=off SLICE_GRAPH=0 GGML_ROUTER_FUSED="$fused" OUT_DIR="$out" PORT="$PORT" \
    bash "$HERE/engine_slice.sh" serve || { echo "SERVE FAIL $label"; return 1; }
  local spid eff
  spid="$(cat "$out/server.pid" 2>/dev/null)"
  eff="$(tr '\0' '\n' < "/proc/$spid/environ" 2>/dev/null | grep "^GGML_ROUTER_FUSED=" || echo unset)"
  echo "env check: pid=$spid $eff"
  # emission-state evidence: resolve_fused_ops / build_moe_ffn log lines
  grep -in "router" "$out/server.log" 2>/dev/null | head -5 || echo "no router log lines"
  python3 "$HERE/eval_harness.py" smoke --url "$URL" --n-predict 32 --seed 1234 --timeout 300 \
      --out "$out/warmup.json" --md "$out/warmup.md" >/dev/null 2>&1
  echo "warmup done $(date -u +%FT%TZ)"
  python3 "$HERE/eval_harness.py" determinism --url "$URL" --prompt-file "$FIX" \
      --n-predict 64 --repeats 3 --seed 1234 --timeout 900 \
      --out "$out/determinism.json" --md "$out/determinism.md"
  echo "determinism rc=$? $(date -u +%FT%TZ)"
  SLICE_MTP=off SLICE_GRAPH=0 GGML_ROUTER_FUSED="$fused" OUT_DIR="$out" PORT="$PORT" \
    bash "$HERE/engine_slice.sh" stop
  echo "probe-post=$(probe)s"
}

run_arm fused0 0
run_arm fused1 1

echo "=== compare (off-host): eval_harness.py compare --a $ROOT/fuseddet_fused0/determinism.json --b $ROOT/fuseddet_fused1/determinism.json --mode tokens"
echo "DONE"