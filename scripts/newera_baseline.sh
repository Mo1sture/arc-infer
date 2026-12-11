#!/usr/bin/env bash
# newera_baseline.sh — new-era host baseline (user directive 2026-12-11 ~01:4xZ,
# piggyback mission): era-characterization record, NOT verdict-grade — an
# honest window-class stamp suffices (prefer QUIET; best-STABLE with its class
# stamped is acceptable). Runs AFTER the F1/r3 verdict (or their honest DEFER)
# — it never delays them past their time-box.
#
# Spec (directive):
#   (1) full sha256-probe series (pre/during/post, ALL readings in probes.log)
#       — the era-quietness characterization (before/after distribution).
#   (2) standard suite: scripts/run_baseline.sh SYCL arms (fa_on fa_off ctx2k
#       energy_tg_only energy_pp_only — tg128+pp512 as it defines them) PLUS
#       one Vulkan tg128 arm (fa_on args; the ICD pin is run_baseline.sh v3's
#       job — the enumeration-noise trap) for the incumbent-anchor comparison
#       (old-era Vulkan tg128 40.15 ± 0.11 @ 1.632 tok/J — 2026-12-08 quiet
#       window, results/2026-12-08-quiet-window-baseline/). Energy: run_baseline
#       .sh's per-arm 1 Hz sysfs energy2 pkg-rail sampler => tok/J on every arm.
#   (3) window: relaxed by design — acquisition 2 consecutive <=6.2s (QUIET)
#       preferred; deadline 60 min falls back to best-STABLE (<=12.0s, class
#       stamped honestly) else DEFER rc=2. NO verdict-grade claims from this
#       record — era characterization only.
#   (4) record: results/2026-12-11-new-era-baseline/ on branch
#       baseline/new-era-20261211 (separate small PR; PR #71 stays F-EP2-only).
# Era boundary stamped: 2026-12-11 ~01:25:14Z host reboot + KVM affinity
# restructure (3/4 host cores exclusively this VM, 1 core shared) — absolutes
# NOT comparable to old-era records; same-window ratios are the claim.
set -uo pipefail
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
OUT="${OUT:-$HOME/arc-infer-fep2/new-era-baseline}"
TREE="$HOME/llama.cpp_mainline"
RB="${RB:-$HOME/arc-infer-fep2/run_baseline.sh}"   # repo-versioned copy (scp'd)
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
QUIET=6.2; STABLE=12.0; WAIT_MIN=60; POLL_S=120
ARM_TIMEOUT="${ARM_TIMEOUT:-1800}"
mkdir -p "$OUT"
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }
classify() { awk -v v="$1" 'BEGIN{ if (v+0 <= 6.2) print "QUIET"; else if (v+0 <= 8.7) print "MARGINAL"; else if (v+0 <= 13.0) print "DEGRADED"; else print "CONTENDED"; }'; }

{
  echo "new-era baseline start $(date -u +%FT%TZ)"
  echo "era boundary: 2026-12-11 ~01:25:14Z host reboot + KVM affinity restructure (3/4 host cores exclusively this VM; 1 shared) — absolutes NOT comparable to old-era records; same-window ratios are the claim"
  uptime || true
  df -h / | tail -1 || true
} > "$OUT/progress.log"

# --- wait phase (relaxed: QUIET preferred, STABLE acceptable at deadline) ---
DEADLINE=$(( $(date +%s) + WAIT_MIN * 60 ))
consec=0; WINDOW_CLASS=""
while :; do
  p="$(probe)"
  echo "[$(date -u +%FT%TZ)] wait-probe ${p}s class=$(classify "$p") (consec=$consec)" >> "$OUT/probes.log"
  if awk "BEGIN{exit !($p <= $QUIET)}"; then consec=$((consec + 1)); else consec=0; fi
  if [ "$consec" -ge 2 ]; then WINDOW_CLASS="QUIET"; log "QUIET window acquired — launching baseline"; break; fi
  now=$(date +%s)
  if [ "$now" -ge "$DEADLINE" ]; then
    if awk "BEGIN{exit !($p <= $STABLE)}"; then
      WINDOW_CLASS="STABLE"
      log "deadline at stable band (${p}s <= ${STABLE}s) — running STABLE (class stamped honestly; era-characterization only, NOT verdict-grade)"
      break
    fi
    log "DEFERRED (rc=2): no quiet/stable window by deadline; last probe ${p}s class=$(classify "$p")"
    echo 2 > "$OUT/baseline.done"
    exit 2
  fi
  sleep "$POLL_S"
done
echo "$WINDOW_CLASS" > "$OUT/window_class.txt"

run_suite() { # <backend> <arm_order> <label>
  local backend="$1" arms="$2" lab="$3"
  local pre post rc
  pre="$(probe)"
  echo "[$(date -u +%FT%TZ)] SUITE $lab probe-pre=${pre}s class=$(classify "$pre")" >> "$OUT/probes.log"
  BACKEND="$backend" ARM_ORDER="$arms" OUT_DIR="$OUT" ARM_TIMEOUT="$ARM_TIMEOUT" \
    timeout 5400 bash "$RB" "$MODEL" newera >> "$OUT/suite-${lab}.log" 2>&1
  rc=$?
  post="$(probe)"
  echo "[$(date -u +%FT%TZ)] SUITE $lab probe-post=${post}s class=$(classify "$post") rc=$rc" >> "$OUT/probes.log"
  log "SUITE $lab done rc=$rc (probe-pre=$pre class=$(classify "$pre") probe-post=$post class=$(classify "$post"))"
}

# (2) SYCL standard suite (full default ARM_ORDER: tg128+pp512 arms + energy)
run_suite sycl "fa_on fa_off ctx2k energy_tg_only energy_pp_only" sycl
# (2) Vulkan tg128 arm (incumbent-anchor comparison; ICD pinned by run_baseline.sh)
run_suite vulkan "fa_on" vulkan

final="$(probe)"
echo "[$(date -u +%FT%TZ)] FINAL probe=${final}s class=$(classify "$final")" >> "$OUT/probes.log"
log "baseline campaign done (window_class=$WINDOW_CLASS; final probe $final class=$(classify "$final")) — raw logs in $OUT"
echo 0 > "$OUT/baseline.done"