#!/usr/bin/env bash
# ab_graph_serve.sh — engine-op STEP A: serving-config A/B for
# GGML_SYCL_ENABLE_GRAPH (SYCL graph capture/reuse), bounded + stamped.
#
# Two arms, back-to-back, same window: OFF (control) then ON.
# Each arm runs the full engine-slice correctness suite against one server
# session (slice config of record, MTP on, pinned sampling temp0/seed1234):
#   1. determinism  — 3 x 64-token greedy repeats (token-identical required)
#   2. smoke        — bounded non-streaming + streaming completions
#   3. mtp-sample   — bounded 256-token generation + MTP acceptance parse
# Window probes (sha256-1GB, docs/HOST.md discipline) bracket each arm.
#
# Runs ON the B50 host. Launch detached:
#   setsid nohup bash ab_graph_serve.sh > ab_graph_serve.log 2>&1 </dev/null &
#
# Env knobs:
#   PORT    default 8100 (engine_slice.sh default; avoids 8081/8099 services)
#   ROOT    default ~/arc-infer-engine-slice (arm outputs under $ROOT/ab_graph_*)
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$HOME/arc-infer-engine-slice}"
PORT="${PORT:-8100}"
URL="http://127.0.0.1:$PORT"

probe() { # sha256-1GB window probe -> prints "<seconds> s"
  /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1
}

run_arm() {
  local arm="$1" graph="$2"
  local out="$ROOT/ab_graph_$arm"
  mkdir -p "$out"
  echo
  echo "=========================================================================="
  echo "ARM $arm (SLICE_GRAPH=$graph) start $(date -u +%FT%TZ)"
  echo "window-probe-pre: $(probe) s   (quiet ~5.5-6.2 s / contended 9-16 s)"
  echo "=========================================================================="

  SLICE_GRAPH="$graph" OUT_DIR="$out" PORT="$PORT" bash "$HERE/engine_slice.sh" serve
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "ARM $arm: SERVE FAILED rc=$rc"
    return 1
  fi

  # effective-env verification: read the server process environment directly
  local spid eff
  spid="$(cat "$out/server.pid" 2>/dev/null)"
  if [ -n "$spid" ] && [ -r "/proc/$spid/environ" ]; then
    eff="$(tr '\0' '\n' < "/proc/$spid/environ" | grep "^GGML_SYCL_ENABLE_GRAPH=" || echo "GGML_SYCL_ENABLE_GRAPH-unset")"
  else
    eff="ENV-UNREADABLE"
  fi
  echo "effective env check: pid=$spid $eff (expected: GGML_SYCL_ENABLE_GRAPH=$graph)"

  local fail=0
  # warmup lead: throwaway generation before the measured runs — documented
  # MTP mitigation (results/2026-12-08-mtp-attribution/README.md:96-101:
  # draft-path warmup trend; "fire a throwaway warmup generation first").
  # Run1 of this campaign (23:45Z) measured determinism DIVERGENCE on the
  # control arm (graphs OFF) under a contended window — consistent with the
  # documented MTP bimodality, NOT graph capture; the warmup lead + identical
  # treatment of both arms is the mitigation applied here.
  python3 "$HERE/eval_harness.py" smoke --url "$URL" \
      --n-predict 64 --seed 1234 --timeout 300 \
      --out "$out/warmup.json" --md "$out/warmup.md" >/dev/null 2>&1
  echo "warmup lead done rc=$?  $(date -u +%FT%TZ)"

  python3 "$HERE/eval_harness.py" determinism --url "$URL" \
      --prompt-file "$HERE/tests/fixtures/ppl_sample.txt" \
      --n-predict 64 --repeats 3 --seed 1234 --timeout 900 \
      --out "$out/determinism.json" --md "$out/determinism.md"
  echo "determinism rc=$?  $(date -u +%FT%TZ)" || fail=1

  python3 "$HERE/eval_harness.py" smoke --url "$URL" \
      --n-predict 32 --seed 1234 --timeout 300 \
      --out "$out/smoke.json" --md "$out/smoke.md"
  echo "smoke rc=$?  $(date -u +%FT%TZ)" || fail=1

  python3 "$HERE/eval_harness.py" mtp-sample --url "$URL" \
      --log "$out/server.log" --n-predict 256 --seed 1234 --timeout 1800 \
      --out "$out/mtp_sample.json" --md "$out/mtp_sample.md"
  echo "mtp-sample rc=$?  $(date -u +%FT%TZ)" || fail=1

  SLICE_GRAPH="$graph" OUT_DIR="$out" PORT="$PORT" bash "$HERE/engine_slice.sh" stop
  echo "window-probe-post: $(probe) s"
  echo "ARM $arm done $(date -u +%FT%TZ) (checks-fail-flag=$fail)"
  return 0
}

# ARM_LIST knob: comma-separated subset of {off,on} — e.g. ARM_LIST=on for a
# single-arm retry (default: both arms, control first).
ARMS=(off on)
if [ -n "${ARM_LIST:-}" ]; then
  IFS=, read -r -a ARMS <<< "$ARM_LIST"
fi

rc_off=skip; rc_on=skip
for arm in "${ARMS[@]}"; do
  case "$arm" in
    off) run_arm off 0; rc_off=$? ;;
    on)  run_arm on 1;  rc_on=$? ;;
    *)   echo "unknown arm: $arm" >&2 ;;
  esac
done

echo
echo "=========================================================================="
echo "A/B SUMMARY $(date -u +%FT%TZ)"
echo "arm-off rc=$rc_off   arm-on rc=$rc_on"
echo "records: $ROOT/ab_graph_off/  $ROOT/ab_graph_on/"
echo "cross-arm token compare (run off-host):"
echo "  eval_harness.py compare --a .../ab_graph_off/determinism.json --b .../ab_graph_on/determinism.json --mode tokens"
echo "ALL DONE"