#!/bin/bash
# sparse_fa_impl_w0.sh — W0 baseline re-stamp for the sparse-FA implementation
# (arc-infer kernel backlog item 4; brief W0):
#   stage 1: SCHED_DEBUG census re-stamp on the CURRENT tree (3424-node
#            production / 3204-node probe classification, brief W0.1)
#   stage 2: control tg128 (fa_on arm, REPS=3) + sha256 probes + energy sampler
#   stage 3: gate check W0.3 — GGML_SYCL_SPARSE_FA=1 at DEFAULT ctx must change
#            NOTHING (MIN_RATIO gate: OFF below n_kv 5120):
#            (a) DEBUG arm: zero [FA-SPARSE] lines at default ctx = path inert
#            (b) A/B -r 2 default ctx: on-vs-off within noise (directional)
# Detached pattern: setsid nohup ./sparse_fa_impl_w0.sh >w0.log 2>&1 </dev/null &
# Env: OUT (default ~/arc-infer-sparsefa/w0), REPS (default 3)
set -uo pipefail
W="$HOME/arc-infer-sparsefa"
OUT="${OUT:-$W/w0}"
TREE="$HOME/llama.cpp_mainline"
BIN="$TREE/build-sycl/bin"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
REPS="${REPS:-3}"
mkdir -p "$OUT"

probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }

HWMON="$(dirname "$(ls /sys/class/drm/card*/device/hwmon/*/energy2_input 2>/dev/null | head -1)")"
POWER_OK=1
{ [ -n "${HWMON:-}" ] && [ -r "$HWMON/energy2_input" ]; } || POWER_OK=0

# oneAPI setvars with the nounset guard
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

# --- stamps -------------------------------------------------------------------
{
    echo "=== sparse_fa_impl_w0 stamp host=$(hostname) date=$(date -u +%FT%TZ)"
    echo "tree_head=$(git -C "$TREE" rev-parse HEAD) branch=$(git -C "$TREE" branch --show-current)"
    echo "describe=$(git -C "$TREE" describe --tags 2>/dev/null || echo unknown)"
    echo "kernel=$(uname -r) compute-runtime=$(dpkg-query -W -f='${Version}' libze1 2>/dev/null || echo unknown)"
    echo "oneapi=$(/opt/intel/oneapi/compiler/latest/bin/icpx --version 2>/dev/null | head -1)"
    echo "model=$(basename "$MODEL") model_sha=$(sha256sum "$MODEL" | cut -c1-16)"
    echo "bench_sha=$(sha256sum "$BIN/llama-bench" | cut -c1-16) lib_sha=$(sha256sum "$BIN/libggml-sycl.so.1.2.0" | cut -c1-16)"
    echo "power=$POWER_OK ($HWMON) reps=$REPS"
} | tee "$OUT/stack.txt"

log "device-health: dmesg xe/drm tail:"
{ sudo dmesg 2>/dev/null || dmesg; } | grep -iE "xe |drm|i915|gpu" | tail -5 | tee -a "$OUT/progress.log"

log "probe-pre-campaign: $(probe) s" | tee -a "$OUT/probes.log"

SAMPLER_PID=""
sampler_start() {
  [ "$POWER_OK" = 1 ] || return 0
  ( while :; do
      printf '%s %s %s\n' "$(date +%s.%N)" "$(cat "$HWMON/energy1_input")" "$(cat "$HWMON/energy2_input")"
      sleep 1
    done > "$OUT/$1.energy.csv" ) &
  SAMPLER_PID=$!
}
sampler_stop() {
  [ -n "$SAMPLER_PID" ] || return 0
  kill "$SAMPLER_PID" 2>/dev/null || true
  wait "$SAMPLER_PID" 2>/dev/null || true
  SAMPLER_PID=""
}

# --- stage 1: census re-stamp (brief W0.1) ------------------------------------
log "stage1: census start (GGML_SCHED_DEBUG=2 -v -p 0 -n 4)"
GGML_SCHED_DEBUG=2 timeout 1200 "$BIN/llama-bench" -v -m "$MODEL" -r 1 -ngl 99 -fa 1 -p 0 -n 4 \
  > "$OUT/census_w0.log" 2>&1
rc=$?
log "stage1: census rc=$rc (also serves as trivial-kernel/GPU preflight)"
echo "$rc" > "$OUT/census_w0.rc"
# structural classification (README §2.2 method): node counts + TOP_K_MASK per dump
{
    echo "census classification $(date -u +%FT%TZ)"
    echo "total_lines=$(wc -l < "$OUT/census_w0.log")"
    echo "sched_dump_count=$(grep -c 'graph build\|n_ops = \|ggml_scheduler' "$OUT/census_w0.log" 2>/dev/null || true)"
    echo "top_k_mask_mentions=$(grep -c 'TOP_K_MASK' "$OUT/census_w0.log" 2>/dev/null || true)"
    echo "cpu_split_mentions=$(grep -c 'SPLIT.*CPU\|split.*cpu' "$OUT/census_w0.log" 2>/dev/null || true)"
    echo "fa_sparse_mentions=$(grep -c 'FA-SPARSE' "$OUT/census_w0.log" 2>/dev/null || true)"
    grep -oE "n_ops = [0-9]+|ops = [0-9]+" "$OUT/census_w0.log" 2>/dev/null | sort | uniq -c | head
} > "$OUT/census_classify.txt" 2>&1
log "stage1: classify: $(tr '\n' ' ' < "$OUT/census_classify.txt")"

# --- stage 2: control tg128 (fa_on arm = run_baseline.sh convention) ----------
log "stage2: control arm start (fa_on: -ngl 99 -fa 1 -p 512 -n 128 -r $REPS)"
pre="$(probe)"; echo "control probe-pre=${pre}s" | tee -a "$OUT/probes.log"
sampler_start control
timeout 1800 "$BIN/llama-bench" -m "$MODEL" -r "$REPS" -ngl 99 -fa 1 -p 512 -n 128 \
  > "$OUT/control_tg128.log" 2>&1
rc=$?
sampler_stop
post="$(probe)"; echo "control probe-post=${post}s" | tee -a "$OUT/probes.log"
echo "$rc" > "$OUT/control_tg128.rc"
ctl="$(grep -oE "tg128[^0-9]*[0-9]+\.?[0-9]*" "$OUT/control_tg128.log" 2>/dev/null | head -1 | grep -oE "[0-9]+\.?[0-9]*$")"
log "stage2: control rc=$rc tg128=${ctl:-PARSE-FAIL} s (GATE: >=15 t/s or window contended)"

# --- stage 3: gate check (brief W0.3) -----------------------------------------
# (a) DEBUG arm at default ctx: the sparse path must be INERT (no [FA-SPARSE])
log "stage3a: DEBUG gate arm (SPARSE_FA=1 DEBUG=1, default ctx, -n 8)"
GGML_SYCL_SPARSE_FA=1 GGML_SYCL_SPARSE_FA_DEBUG=1 timeout 900 \
  "$BIN/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 -p 512 -n 8 \
  > "$OUT/gatecheck_debug.log" 2>&1
rc=$?
fasparse_lines=$(grep -c "FA-SPARSE" "$OUT/gatecheck_debug.log" 2>/dev/null || true)
envline=$(grep -m1 "GGML_SYCL_SPARSE_FA:" "$OUT/gatecheck_debug.log" 2>/dev/null || echo "env-line-missing")
log "stage3a: rc=$rc FA-SPARSE lines=$fasparse_lines (expect 0 = gate inert) [$envline]"

# (b) A-B-A at default ctx: on vs off within noise (directional; not verdict-grade)
i=0
for g in 0 1 0; do
    i=$((i+1))
    log "stage3b: A-B-A arm $i sparse_fa=$g"
    GGML_SYCL_SPARSE_FA=$g timeout 900 \
      "$BIN/llama-bench" -m "$MODEL" -r 2 -ngl 99 -fa 1 -p 512 -n 128 \
      > "$OUT/gatecheck_ab_${g}_$i.log" 2>&1
done
log "stage3: gate-check arms complete"

post="$(probe)"; echo "campaign probe-post=${post}s" | tee -a "$OUT/probes.log"

log "W0 COMPLETE"
touch "$OUT/w0.done"
