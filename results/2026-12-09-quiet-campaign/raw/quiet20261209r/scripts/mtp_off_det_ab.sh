#!/usr/bin/env bash
# mtp_off_det_ab.sh — engine-op STEP A supplement: determinism isolation A/B.
#
# Context: the main serving A/B (ab_graph_serve.sh) measured greedy
# DIVERGENCE on the CONTROL arm (graphs OFF) with MTP on + the 4KB fixture
# prompt under a contended window (runs 2026-12-08T23:5x / 2026-12-09T00:0x)
# — i.e. the divergence is in the pre-existing serving path (MTP-class, cf.
# results/2026-12-08-mtp-attribution bimodality), NOT introduced by graph
# capture. This script isolates the graph variable: determinism with MTP OFF
# (no draft/verify batch-shape churn) for graphs OFF vs ON, same window,
# back-to-back, warmup lead + pinned fixture prompt + temp0/seed1234 in both.
#
# Verdict target: determinism holds (or diverges identically) with MTP off =>
# graphs are determinism-neutral; the MTP-on divergence is reported separately.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$HOME/arc-infer-engine-slice}"
PORT="${PORT:-8100}"
URL="http://127.0.0.1:$PORT"
FIX="$HERE/tests/fixtures/ppl_sample.txt"

probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }

run_arm() { # <label> <graph 0|1>
  local label="$1" graph="$2"
  local out="$ROOT/mtpoff_det_$label"
  mkdir -p "$out"
  echo "=== MTP-OFF determinism arm $label (SLICE_GRAPH=$graph) start $(date -u +%FT%TZ) probe-pre=$(probe)s"
  SLICE_MTP=off SLICE_GRAPH="$graph" OUT_DIR="$out" PORT="$PORT" bash "$HERE/engine_slice.sh" serve || { echo "SERVE FAIL $label"; return 1; }
  local spid eff
  spid="$(cat "$out/server.pid" 2>/dev/null)"
  eff="$(tr '\0' '\n' < "/proc/$spid/environ" 2>/dev/null | grep "^GGML_SYCL_ENABLE_GRAPH=" || echo unset)"
  echo "env check: pid=$spid $eff"
  python3 "$HERE/eval_harness.py" smoke --url "$URL" --n-predict 32 --seed 1234 --timeout 300 \
      --out "$out/warmup.json" --md "$out/warmup.md" >/dev/null 2>&1
  echo "warmup done $(date -u +%FT%TZ)"
  python3 "$HERE/eval_harness.py" determinism --url "$URL" --prompt-file "$FIX" \
      --n-predict 64 --repeats 3 --seed 1234 --timeout 900 \
      --out "$out/determinism.json" --md "$out/determinism.md"
  echo "determinism rc=$? $(date -u +%FT%TZ)"
  SLICE_MTP=off SLICE_GRAPH="$graph" OUT_DIR="$out" PORT="$PORT" bash "$HERE/engine_slice.sh" stop
  echo "probe-post=$(probe)s"
}

run_arm off 0
run_arm on 1

echo "=== compare (off-host): eval_harness.py compare --a .../mtpoff_det_off/determinism.json --b .../mtpoff_det_on/determinism.json --mode tokens"
echo "DONE"