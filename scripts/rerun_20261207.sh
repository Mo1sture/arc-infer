#!/usr/bin/env bash
# rerun_20261207.sh — one-off re-run driver after the 2026-12-07 GPU-wedge
# incident (full write-up: docs/results/2026-12-07-baseline.md).
# Archives the polluted Vulkan artifacts, then runs: MTP probe (SYCL server)
# -> Vulkan campaign (ICD pinned, risky ctx2k arm LAST, 900 s timeout)
# -> collect. Writes $OUT_DIR/RERUN_DONE when finished.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT_DIR:-$HOME/arc-infer-baseline}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
TAG="qwen4-35b-a3b-ud-iq2_xxs"
LOG="$OUT/rerun.log"
cd "$OUT" || exit 1

echo "== archive wedge-run vulkan artifacts ==" | tee -a "$LOG"
INC="$OUT/incident_gpu_wedge_20261207"
mkdir -p "$INC"
mv "${TAG}_vulkan_"*.log "${TAG}_vulkan_"*.energy.csv "${TAG}_vulkan_devices.txt" \
   "${TAG}_vulkan_stack.txt" summary_20261207.md summary_20261207.csv "$INC/" 2>/dev/null
cat > "$INC/README.md" <<'EOF'
# GPU wedge incident — 2026-12-07 (first campaign)

Vulkan ctx2k arm: pp2048 completed (681.66 ± 1.65 t/s — valid data point),
then tg512 wedged the xe device (~19:54 UTC): dmesg "Kernel-submitted job
timed out seqno=50002" -> GT0 reset -> "Xe has declared device wedged,
needs recovery". Downstream arms degraded in order: energy_tg_only hit a
device-memory map failure (1.07 GB buffer, ErrorMemoryMapFailed);
energy_pp_only got "No devices found" -> silent llvmpipe CPU fallback,
0.48 t/s for 69 min (INVALID — archived); MTP probe died with "can not
find preferred GPU platform" (no GPU enumerable).

Recovery: DRM device reset + PCI FLR were NOT sufficient (driver reported
"reset done" but no re-enumeration); xe unbind/bind of 0000:01:00.0
restored it (minor PCODE mailbox warning at rebind; energy counters kept
running).

Contributing factor: 9 Vulkan ICDs present on the host, unpinned loader
probing all of them (freedreno/radeon/nouveau/virtio noise).

Re-run hardening (PR #4): VK_ICD_FILENAMES pin to intel_icd.json, GPU
preflight fail-fast, ARM_TIMEOUT with wedge-abort, ctx2k arm scheduled last.
EOF
echo "archived to $INC" | tee -a "$LOG"

echo "== rerun 1/3: MTP probe (SYCL server) ==" | tee -a "$LOG"
"$HERE/mtp_probe.sh" 2>&1 | tee -a "$LOG" || echo "mtp probe ended non-zero (best-effort)"

echo "== rerun 2/3: Vulkan campaign (pinned ICD, ctx2k last) ==" | tee -a "$LOG"
BACKEND=vulkan REPS=3 ARM_ORDER="energy_tg_only energy_pp_only fa_on fa_off ctx2k" ARM_TIMEOUT=900 \
  "$HERE/run_baseline.sh" "$MODEL" "$TAG" 2>&1 | tee -a "$LOG" || true

echo "== rerun 3/3: collect ==" | tee -a "$LOG"
python3 "$HERE/collect_results.py" --out-dir "$OUT" --tag "$TAG" 2>&1 | tee -a "$LOG" || true

date -u +%FT%TZ > "$OUT/RERUN_DONE"
echo "RERUN_DONE $(date -u +%FT%TZ)"
