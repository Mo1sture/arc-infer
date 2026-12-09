#!/usr/bin/env bash
# run_baseline.sh — record incumbent-engine baselines on the B50 host, with the
# stack version stamped into every run (repo convention: numbers are recorded
# with config + driver/runtime versions). Runs ON the B50 host; GPU must be
# exclusive during the run.
#
# v3 (2026-12-07, post GPU-wedge incident):
#   - Vulkan runs pin VK_ICD_FILENAMES to the Intel ICD (the system has 9 ICDs;
#     unfixed, enumeration noise could fall through to llvmpipe CPU silently)
#   - GPU preflight: fail fast when no GPU is visible (a wedged xe GPU once
#     burned 69 min in a CPU fallback)
#   - ARM_TIMEOUT per arm (default 1800 s); timeout => abort remaining arms
#     (a hang may have wedged the GPU; don't cascade)
#   - ARM_ORDER to resequence/skip arms (e.g. risky arm last)
#   - dynamic hwmon discovery (card re-registration can move the node)
# v2: BACKEND=sycl|vulkan, per-arm 1 Hz energy sampling (sysfs energy
#   counters — methodology in docs/BASELINE.md), separate pp-only/tg-only arms.
#
# Usage: ./run_baseline.sh <model.gguf> [tag]
#   env: BACKEND=sycl|vulkan (default sycl), REPS=3, BIN=<override>, OUT_DIR=...,
#        ARM_ORDER="fa_on fa_off ctx2k energy_tg_only energy_pp_only",
#        BENCH_EXTRA="-ot per_layer_token_embd=CPU" (extra llama-bench args, word-split),
#        ARM_TIMEOUT=1800, HWMON=<override>, VK_ICD_FILENAMES=<override>
# Output: $OUT_DIR/<tag>_<backend>_<label>.log / .energy.csv / _stack.txt,
#         appended rows in $OUT_DIR/baseline_index.csv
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
ARM_TIMEOUT="${ARM_TIMEOUT:-1800}"
ARM_ORDER="${ARM_ORDER:-fa_on fa_off ctx2k energy_tg_only energy_pp_only}"
OUT_DIR="${OUT_DIR:-$HOME/arc-infer-baseline}"
mkdir -p "$OUT_DIR"

# setvars.sh references unset variables: with nounset active a violation inside
# a sourced file kills the script (and the 2>/dev/null redirect swallows the
# error message — silent 1s exit). Drop nounset only around the source.
set +u
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

# --- Vulkan ICD pinning (before any enumeration) ---
if [ "$BACKEND" = vulkan ] && [ -z "${VK_ICD_FILENAMES:-}" ]; then
  ICD_JSON=/usr/share/vulkan/icd.d/intel_icd.json
  if [ -r "$ICD_JSON" ]; then
    export VK_ICD_FILENAMES="$ICD_JSON"
  else
    echo "WARN: $ICD_JSON not found — Vulkan loader will probe all ICDs"
  fi
fi

# --- GPU preflight: fail fast on a wedged/absent GPU ---
# Capture-then-match, NOT `cmd | grep -q`: grep -q exits on first match and can
# SIGPIPE the producer; under pipefail that false-fails the preflight (observed
# 2026-12-08 on the sycl path — same bug class the kernel-lab runner fixed).
if [ "$BACKEND" = vulkan ]; then
  VI="$(vulkaninfo --summary 2>/dev/null)" || true
  case "$VI" in
    *PHYSICAL_DEVICE_TYPE_DISCRETE_GPU*) ;;
    *) echo "PREFLIGHT FAIL: no discrete GPU visible to Vulkan (device wedged?)"; exit 1 ;;
  esac
else
  SL="$(sycl-ls 2>/dev/null)" || true
  case "$SL" in
    *":gpu"*) ;;
    *) echo "PREFLIGHT FAIL: no GPU in sycl-ls (device wedged?)"; exit 1 ;;
  esac
fi
echo "preflight ok: GPU visible to $BACKEND"

# --- hwmon discovery (energy counters; see docs/BASELINE.md) ---
if [ -z "${HWMON:-}" ]; then
  E="$(ls /sys/class/drm/card*/device/hwmon/*/energy2_input 2>/dev/null | head -1)"
  HWMON="$(dirname "$E" 2>/dev/null)" || HWMON=""
fi
POWER_OK=1
{ [ -n "$HWMON" ] && [ -r "$HWMON/energy2_input" ]; } || { POWER_OK=0; echo "WARN: no energy counters found — power sampling disabled"; }
echo "power: $([ "$POWER_OK" = 1 ] && echo "enabled ($HWMON)" || echo disabled)"

PIN="$(git -C "$HOME/llama.cpp_mainline" describe --tags 2>/dev/null || echo unknown)"
CR="$(dpkg-query -W -f='${Version}' libze-intel-gpu1 2>/dev/null || echo '?')"
LZ="$(dpkg-query -W -f='${Version}' libze1 2>/dev/null || echo '?')"
STAMP="stack: backend=$BACKEND llama.cpp=$PIN compute-runtime=$CR level-zero=$LZ kernel=$(uname -r) host=$(hostname) date=$(date -u +%FT%TZ) icd=${VK_ICD_FILENAMES:-default}"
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

bench() { # <label> <extra llama-bench args...> — logs failures; rc=2 on timeout
  local label="$1"; shift
  local log="$OUT_DIR/${TAG}_${BACKEND}_${label}.log"
  echo "== bench $label ($BACKEND): $* (timeout ${ARM_TIMEOUT}s) ==" | tee -a "$log"
  sampler_start "$label"
  local t0 t1 rc
  t0=$(date +%s)
  timeout "$ARM_TIMEOUT" "$BIN/llama-bench" -m "$MODEL" -r "$REPS" ${BENCH_EXTRA:-} "$@" \
    > >(tee -a "$log") 2>&1 && rc=0 || rc=$?
  t1=$(date +%s)
  sampler_stop
  echo "exit=$rc wall_s=$((t1 - t0)) end_epoch=$t1" | tee -a "$log"
  echo "$(date -u +%FT%TZ),$BACKEND,$TAG,$label,$*,$PIN,$CR,$LZ,rc=$rc,wall_s=$((t1 - t0))" \
    >> "$OUT_DIR/baseline_index.csv"
  if [ $rc -eq 124 ]; then
    echo "ARM $label TIMED OUT — assuming possible GPU wedge, aborting remaining arms" | tee -a "$log"
    return 2
  fi
  return 0
}

run_arm() { # <arm-name> — dispatch to fixed arg sets
  case "$1" in
    fa_on)          bench fa_on          -ngl 99 -fa 1 -p 512 -n 128 ;;
    fa_off)         bench fa_off         -ngl 99 -fa 0 -p 512 -n 128 ;;
    ctx2k)          bench ctx2k          -ngl 99 -fa 1 -p 2048 -n 512 ;;
    energy_tg_only) bench energy_tg_only -ngl 99 -fa 1 -p 0 -n 512 ;;
    energy_pp_only) bench energy_pp_only -ngl 99 -fa 1 -p 512 -n 0 ;;
    *) echo "unknown arm: $1 (skip)" ;;
  esac
}

for arm in $ARM_ORDER; do
  run_arm "$arm" || { echo "arm '$arm' failed (rc=$?) — stopping campaign"; break; }
done
# --- MTP/speculative-decode arms run through llama-server (not llama-bench):
#     see scripts/mtp_probe.sh and the flag history in docs/HOST.md. ---

echo "done — raw logs + energy CSVs in $OUT_DIR (tag: $TAG, backend: $BACKEND)"
