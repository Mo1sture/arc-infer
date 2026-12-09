#!/usr/bin/env bash
# campaign_20261207.sh — Phase 0 baseline campaign driver, run ON the B50 host.
# Ordered for clean measurements: SYCL campaign -> Vulkan build (CPU-heavy,
# nice'd) -> Vulkan campaign -> MTP server probe -> collect results.
# Writes $OUT_DIR/CAMPAIGN_DONE (UTC timestamp) when finished.
# Usage: nohup ./campaign_20261207.sh > $OUT_DIR/campaign_driver.log 2>&1 &
# Env overrides: MODEL, TAG, OUT_DIR, REPS, JOBS
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT_DIR:-$HOME/arc-infer-baseline}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
TAG="${TAG:-qwen4-35b-a3b-ud-iq2_xxs}"
REPS="${REPS:-3}"
mkdir -p "$OUT"
LOG="$OUT/campaign.log"

step() { echo; echo "########## $1 ##########"; date -u +%FT%TZ; }

step "1/5 SYCL campaign"
BACKEND=sycl REPS="$REPS" OUT_DIR="$OUT" "$HERE/run_baseline.sh" "$MODEL" "$TAG" 2>&1 | tee -a "$LOG"

step "2/5 Vulkan build"
BRC=0
OUT_DIR="$OUT" JOBS="${JOBS:-3}" "$HERE/build_vulkan.sh" > "$OUT/vulkan_build.log" 2>&1 || BRC=$?
tail -3 "$OUT/vulkan_build.log"
[ $BRC -ne 0 ] && echo "Vulkan build FAILED (rc=$BRC) — see $OUT/vulkan_build.log"

step "3/5 Vulkan campaign"
if [ $BRC -eq 0 ]; then
  BACKEND=vulkan REPS="$REPS" OUT_DIR="$OUT" "$HERE/run_baseline.sh" "$MODEL" "$TAG" 2>&1 | tee -a "$LOG"
else
  echo "skipped (build failed)" | tee -a "$LOG"
fi

step "4/5 MTP server probe"
OUT_DIR="$OUT" "$HERE/mtp_probe.sh" 2>&1 | tee -a "$LOG" || echo "mtp probe ended non-zero (best-effort)"

step "5/5 collect results"
python3 "$HERE/collect_results.py" --out-dir "$OUT" --tag "$TAG" 2>&1 | tee -a "$LOG" || true

date -u +%FT%TZ > "$OUT/CAMPAIGN_DONE"
echo "CAMPAIGN_DONE $(date -u +%FT%TZ)"
