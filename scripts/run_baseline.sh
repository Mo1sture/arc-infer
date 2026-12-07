#!/usr/bin/env bash
# run_baseline.sh — record incumbent-engine baselines on the B50 host, with the
# stack version stamped into every run (repo convention: numbers are recorded
# with config + driver/runtime versions). Runs ON the B50 host; GPU must be
# exclusive during the run.
#
# v2 (2026-12-07): BACKEND=sycl|vulkan, per-arm 1 Hz energy sampling (sysfs
#   energy counters — methodology in docs/BASELINE.md), separate pp-only and
#   tg-only arms for per-phase tok/J, arm-failure-resilient (campaign runner).
#
# Usage: ./run_baseline.sh <model.gguf> [tag]
#   env: BACKEND=sycl|vulkan (default sycl), REPS=3, BIN=<override>, OUT_DIR=...
# Output: $OUT_DIR/<tag>_<backend>_<label>.log         raw llama-bench output
#         $OUT_DIR/<tag>_<backend>_<label>.energy.csv  1 Hz samples: epoch_s card_uJ pkg_uJ
#         $OUT_DIR/<tag>_<backend>_stack.txt           version stamp
#         $OUT_DIR/baseline_index.csv                  appended per-arm index rows
set -uo pipefail   # deliberately NOT -e: a failed arm must not kill the campaign

MODEL="${1:?usage: run_baseline.sh <model.gguf> [tag]}"
TAG="${2:-$(basename "$MODEL" .gguf | tr ' /' '__')}"
BACKEND="${BACKEND:-sycl}"
case "$BACKEND" in
  sycl)   BIN="${BIN:-$HOME/llama.cpp_mainline/build-sycl/bin}" ;;
  vulkan) BIN="${BIN:-$HOME/llama.cpp_mainline/build-vulkan/bin}" ;;
  *) echo "unknown BACKEND=$BACKEND (want sycl|vulkan)" >&2; exit 1 ;;
esac
REPS="${REPS:-3}"
OUT_DIR="${OUT_DIR:-$HOME/arc-infer-baseline}"
mkdir -p "$OUT_DIR"
HWMON="${HWMON:-/sys/class/drm/card1/device/hwmon/hwmon0}"
POWER_OK=1
[ -r "$HWMON/energy2_input" ] || { POWER_OK=0; echo "WARN: no energy counters at $HWMON — power sampling disabled"; }

# setvars.sh references unset variables: with nounset active a violation inside
# a sourced file kills the script (and the 2>/dev/null redirect swallows the
# error message — silent 1s exit). Drop nounset only around the source.
set +u
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
PIN="$(git -C "$HOME/llama.cpp_mainline" describe --tags 2>/dev/null || echo unknown)"
CR="$(dpkg-query -W -f='${Version}' libze-intel-gpu1 2>/dev/null || echo '?')"
LZ="$(dpkg-query -W -f='${Version}' libze1 2>/dev/null || echo '?')"
STAMP="stack: backend=$BACKEND llama.cpp=$PIN compute-runtime=$CR level-zero=$LZ kernel=$(uname -r) host=$(hostname) date=$(date -u +%FT%TZ)"
echo "$STAMP" | tee "$OUT_DIR/${TAG}_${BACKEND}_stack.txt"

if [ "$BACKEND" = vulkan ]; then
  vulkaninfo --summary 2>/dev/null | grep -E "deviceName|driverName|deviceType" | head -6 \
    | tee "$OUT_DIR/${TAG}_${BACKEND}_devices.txt" || true
fi

SAMPLER_PID=""
sampler_start() { # <label>
  [ "$POWER_OK" = 1 ] || return 0
  ( while :; do
      printf '%s %s %s\n' "$(date +%s.%N)" "$(cat "$HWMON/energy1_input")" "$(cat "$HWMON/energy2_input")"
      sleep 1
    done > "$OUT_DIR/${TAG}_${BACKEND}_$1.energy.csv" ) &
  SAMPLER_PID=$!
}
sampler_stop() {
  [ -n "$SAMPLER_PID" ] || return 0
  kill "$SAMPLER_PID" 2>/dev/null || true
  wait "$SAMPLER_PID" 2>/dev/null || true
  SAMPLER_PID=""
}

bench() { # <label> <extra llama-bench args...> — logs failures, never aborts
  local label="$1"; shift
  local log="$OUT_DIR/${TAG}_${BACKEND}_${label}.log"
  echo "== bench $label ($BACKEND): $* ==" | tee -a "$log"
  sampler_start "$label"
  local t0 t1 rc
  t0=$(date +%s)
  "$BIN/llama-bench" -m "$MODEL" -r "$REPS" "$@" > >(tee -a "$log") 2>&1 && rc=0 || rc=$?
  t1=$(date +%s)
  sampler_stop
  echo "exit=$rc wall_s=$((t1 - t0)) end_epoch=$t1" | tee -a "$log"
  echo "$(date -u +%FT%TZ),$BACKEND,$TAG,$label,$*,$PIN,$CR,$LZ,rc=$rc,wall_s=$((t1 - t0))" \
    >> "$OUT_DIR/baseline_index.csv"
}

# --- Atlas-comparable core protocol (matches tokatlas/llama.cpp discussion rows) ---
bench fa_on  -ngl 99 -fa 1 -p 512 -n 128
bench fa_off -ngl 99 -fa 0 -p 512 -n 128
# --- Target-model protocol: realistic context + generation lengths ---
bench ctx2k  -ngl 99 -fa 1 -p 2048 -n 512
# --- Per-phase energy arms: clean prefill-vs-decode tok/J windows. Skipped
#     gracefully (rc logged) if this llama-bench build rejects 0 in a dimension. ---
bench energy_tg_only -ngl 99 -fa 1 -p 0 -n 512
bench energy_pp_only -ngl 99 -fa 1 -p 512 -n 0
# --- MTP/speculative-decode arms run through llama-server (not llama-bench):
#     see scripts/mtp_probe.sh and the flag history in docs/HOST.md. ---

echo "done — raw logs + energy CSVs in $OUT_DIR (tag: $TAG, backend: $BACKEND)"
