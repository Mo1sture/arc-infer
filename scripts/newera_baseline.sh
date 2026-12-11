#!/usr/bin/env bash
# newera_baseline.sh — NEW-ERA HOST BASELINE (era characterization, NOT
# verdict-grade). User directive 2026-12-11 ~01:4xZ: independent lane, run
# alongside (not piggybacked on) the sibling F-EP2 measurement lane.
#
# ADAPTED ~01:55Z from the inherited piggyback launcher (branch tip 454b228,
# branch baseline/new-era-20261211 — sibling lane's edits verified stable
# across two tip checks ~4 min apart before this rewrite). Adaptations:
#   (a) OUT moved OUT of the sibling's ~/arc-infer-fep2/ evidence tree into
#       this lane's own host scratch: ~/arc-infer-baseline/new-era-20261211/
#       (co-scheduling rule: never write into ~/arc-infer-fep2/).
#   (b) RB = own scp'd copy of scripts/run_baseline.sh (v3) in this lane's
#       scratch — version-pinned to this branch, no dependency on the
#       sibling's directory.
#   (c) EVERY probe reading is stamped with sibling state — the core
#       deliverable of this record (new-era 'contended' includes the VISIBLE
#       sibling lane; old-era contention was an invisible neighbor; era
#       stats must separate sibling-caused elevation from true host
#       contention). Columns in probes.csv:
#         sibling_lane   = sibling driver script alive ([f]ep2|[k]nob_ab|
#                          [t]est_mtp bracketed patterns — never bare pgrep -f)
#         sibling_work   = sibling workload proc at probe time ([l]lama-bench,
#                          [l]lama-server, [s]ha256sum, [h]ead -c 1G), checked
#                          PRE and POST each probe; overlap = either yes
#                          (mutual-inflation risk stamp)
#       Serial discipline: while this script runs it is the only prober of its
#       kind in its own tree; bench procs observed at a pre/post check belong
#       to the sibling (my bench is not running at check time — arms are
#       serial with probes).
#   (d) Suite trimmed to the deliverable anchors (time-boxed + co-scheduled):
#         SYCL:   fa_on (-p 512 -n 128 => tg128 + pp512 rates) +
#                 energy_tg_only (-p 0 -n 512 => clean tok/J decode arm)
#         Vulkan: fa_on (incumbent-anchor comparison: old-era quiet-window
#                 Vulkan tg128 40.15 ± 0.11 @ 1.632 tok/J, ICD-pinned by
#                 run_baseline.sh v3 — the 9-ICD llvmpipe-fallthrough trap)
#       Old-era wall costs (results/2026-12-08-*): fa_on 35-44 s,
#       energy_tg_only 79 s quiet / 318 s degraded => trimmed suite ~4-8 min.
#       Per-arm run_baseline.sh invocation => per-arm sibling gate + pre/post
#       probe after EVERY arm (mission rule c). REPS stays at the v3 default 3
#       (old-era form). energy2 pkg-rail 1 Hz sampling is v3's built-in
#       sampler => tok/J computable on every arm.
#   (e) Acquisition tiers — relaxed honest-stamp criteria KEPT from the
#       inherited spec (QUIET-preferred; best-STABLE acceptable at deadline;
#       else honest DEFER):
#         QUIET : 2 consecutive probes <=6.2 s, both overlap-free, AND
#                 sibling_lane absent at acquisition (clean run) — launch now
#         STABLE: deadline fallback, latest probe <=12.0 s, sibling_lane
#                 absent (class stamped honestly; era-characterization only)
#         CO    : deadline fallback, latest probe <=8.7 s, sibling_lane
#                 PRESENT but no sibling workload for the previous 2 cycles
#                 (their loop idle between probes) — arms run under visible
#                 sibling co-tenancy, stamped per-arm (mission: "run your arms
#                 only when sibling procs are absent ... honest class stamps
#                 otherwise — this lane is characterization, NOT verdict-grade")
#         DEFER : else rc=2 — the probe series is still delivered (it alone
#                 answers the era-quietness question)
#   (f) Smoke preflight before any suite arm: a TRIVIAL REAL KERNEL
#       (llama-bench -p 0 -n 8 -r 1, 240 s cap) — enumeration alone is not
#       sufficient (wedged-device history: run_baseline.sh v3 preflight is
#       sycl-ls/vulkaninfo only). Smoke fail => DEFER rc=3, device suspect.
# Exit codes: 0 = suite complete; 2 = DEFER (no window by deadline / smoke
# skipped); 3 = smoke preflight fail (device suspect).
#
# Era boundary (stamped in progress.log header): 2026-12-11 ~01:25:14Z host
# reboot + KVM affinity restructure — 3 of 4 host cores pinned EXCLUSIVELY to
# this VM, 1 core shared with other VMs. Host still shared; KVM host cycles
# may still be shared. Absolute rates (t/s, tok/J) are NOT comparable across
# the boundary; same-window ratios are the claim.
set -uo pipefail
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

OUT="${OUT:-$HOME/arc-infer-baseline/new-era-20261211}"
RB="${RB:-$HOME/arc-infer-baseline/run_baseline.sh}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
BIN_SYCL="$HOME/llama.cpp_mainline/build-sycl/bin"
QUIET=6.2; MARG=8.7; STABLE=12.0
WAIT_MIN="${WAIT_MIN:-50}"; POLL_S="${POLL_S:-115}"
ARM_TIMEOUT="${ARM_TIMEOUT:-600}"
mkdir -p "$OUT"
PROBES="$OUT/probes.csv"

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }
classify() { awk -v v="$1" 'BEGIN{ if (v+0 <= 6.2) print "QUIET"; else if (v+0 <= 8.7) print "MARGINAL"; else if (v+0 <= 13.0) print "DEGRADED"; else print "CONTENDED"; }'; }
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }

# --- sibling state: bracketed patterns only (pgrep -f self-match trap) ---
sib_lane() { ps -eo args= | grep -qE '[f]ep2|[k]nob_ab|[t]est_mtp' && echo yes || echo no; }
sib_work() { ps -eo args= | grep -qE '[l]lama-bench|[l]lama-server|[s]ha256sum|[h]ead -c 1G' && echo yes || echo no; }

# take_probe <context> — probe with pre+post sibling-work checks; appends a
# stamped CSV row; echoes "value lane wpre wpost" for the gating logic.
take_probe() {
  local ctx="$1" v lane lane2 wpre wpost ts
  lane="$(sib_lane)"; wpre="$(sib_work)"
  v="$(probe)"
  wpost="$(sib_work)"; lane2="$(sib_lane)"
  ts="$(date -u +%FT%TZ)"
  echo "$(date +%s),$ts,$v,$(classify "$v"),$lane,$wpre,$wpost,$lane2,$ctx" >> "$PROBES"
  echo "$v $lane $wpre $wpost"
}

# --- header stamp ---
{
  echo "new-era baseline start $(date -u +%FT%TZ)"
  echo "era boundary: 2026-12-11 ~01:25:14Z host reboot + KVM affinity restructure (3/4 host cores exclusively this VM; 1 shared) — absolutes NOT comparable to old-era records; same-window ratios are the claim"
  echo "driver: scripts/newera_baseline.sh (adapted from 454b228) OUT=$OUT RB=$RB"
  echo "bands: QUIET<=${QUIET}s (2 consec, overlap-free, sibling absent) | STABLE<=${STABLE}s deadline fallback sibling absent | CO<=${MARG}s deadline fallback sibling idle-loop | else DEFER rc=2"
  echo "suite: SYCL fa_on+energy_tg_only, Vulkan fa_on (REPS=3 v3 default; ARM_TIMEOUT=${ARM_TIMEOUT}s); smoke preflight -n 8 first"
  uptime || true
  df -h / | tail -1 || true
  echo "sibling state at start: lane=$(sib_lane) work=$(sib_work)"
} > "$OUT/progress.log"

echo "epoch,ts_iso,probe_s,class,sibling_lane_pre,sibling_work_pre,sibling_work_post,sibling_lane_post,context" > "$PROBES"

# --- acquisition phase (relaxed: QUIET preferred, STABLE/CO honest fallbacks) ---
DEADLINE=$(( $(date +%s) + WAIT_MIN * 60 ))
consec=0; idle_streak=0; TIER=""
last_v=""
while :; do
  read -r v lane wpre wpost <<< "$(take_probe wait)"
  last_v="$v"
  overlap_free=0
  [ "$wpre" = no ] && [ "$wpost" = no ] && overlap_free=1
  quiet_hit=0
  awk "BEGIN{exit !($v <= $QUIET)}" && quiet_hit=1
  # clean-QUIET streak: <=6.2 AND overlap-free AND sibling lane absent
  if [ "$quiet_hit" = 1 ] && [ "$overlap_free" = 1 ] && [ "$lane" = no ]; then
    consec=$((consec + 1))
  else
    consec=0
  fi
  # sibling idle-loop streak (lane present, no workload this cycle)
  if [ "$lane" = yes ] && [ "$wpre" = no ] && [ "$wpost" = no ]; then
    idle_streak=$((idle_streak + 1))
  else
    idle_streak=0
  fi
  echo "[$(date -u +%FT%TZ)] wait-probe ${v}s class=$(classify "$v") lane=$lane work=($wpre/$wpost) consec=$consec idle_streak=$idle_streak" >> "$OUT/probes.log"
  if [ "$consec" -ge 2 ]; then
    TIER="QUIET"; log "QUIET window acquired (2 consec <=${QUIET}s overlap-free, sibling absent) — launching suite"; break
  fi
  now=$(date +%s)
  if [ "$now" -ge "$DEADLINE" ]; then
    if [ "$lane" = no ] && awk "BEGIN{exit !($v <= $STABLE)}"; then
      TIER="STABLE"
      log "deadline at stable band (${v}s <= ${STABLE}s, sibling absent) — running STABLE (class stamped honestly; era-characterization only, NOT verdict-grade)"
      break
    fi
    if [ "$lane" = yes ] && [ "$idle_streak" -ge 2 ] && awk "BEGIN{exit !($v <= $MARG)}"; then
      TIER="CO"
      log "deadline with sibling idle-loop (lane present, no workload x${idle_streak} cycles, last probe ${v}s <= ${MARG}s) — running CO-tenant (per-arm stamps honest; NOT verdict-grade)"
      break
    fi
    log "DEFERRED (rc=2): no quiet/stable window by deadline; last probe ${v}s class=$(classify "$v") lane=$lane"
    echo 2 > "$OUT/baseline.done"
    exit 2
  fi
  sleep "$POLL_S"
done
echo "$TIER" > "$OUT/window_class.txt"

# --- smoke preflight: trivial REAL kernel (wedged-device history) ---
log "smoke preflight (llama-bench -p 0 -n 8 -r 1, cap 240s)..."
timeout 240 "$BIN_SYCL/llama-bench" -m "$MODEL" -p 0 -n 8 -r 1 -ngl 99 -fa 1 \
  > "$OUT/smoke.log" 2>&1
smoke_rc=$?
if [ "$smoke_rc" -ne 0 ]; then
  log "SMOKE FAIL rc=$smoke_rc — device suspect (wedged?); DEFER suite rc=3"
  echo 3 > "$OUT/baseline.done"
  exit 3
fi
log "smoke ok (rc=0)"

# --- per-arm gated suite execution ---
# run_arm <backend> <arm-label> — sibling gate + pre/post probe + one
# run_baseline.sh invocation (single-arm ARM_ORDER; v3 preflight+ICD pin+
# energy sampler run per invocation — cheap, and re-verifies the device
# before every arm).
suite_aborted=0
run_arm() {
  local backend="$1" arm="$2"
  [ "$suite_aborted" = 1 ] && { log "suite aborted — skip $backend/$arm"; return 0; }
  local lane v wpre wpost rc pre post
  lane="$(sib_lane)"   # gate check (no probe — cheap); strict tier requires absent
  pre="$(take_probe "arm-pre:$backend/$arm")"
  read -r v _ wpre wpost <<< "$pre"
  log "ARM $backend/$arm start: probe-pre=${v}s class=$(classify "$v") sibling_lane=$lane (work pre/post=$wpre/$wpost)"
  BACKEND="$backend" ARM_ORDER="$arm" OUT_DIR="$OUT" ARM_TIMEOUT="$ARM_TIMEOUT" \
    timeout 900 bash "$RB" "$MODEL" newera >> "$OUT/suite-$backend-$arm.log" 2>&1
  rc=$?
  post="$(take_probe "arm-post:$backend/$arm")"
  post_v="${post%% *}"
  log "ARM $backend/$arm done rc=$rc probe-post=${post_v}s"
  if [ "$rc" = 124 ] || [ "$rc" = 137 ]; then
    log "ARM $backend/$arm TIMED OUT (rc=$rc) — possible wedge; aborting remaining arms"
    suite_aborted=1
  fi
}

run_arm sycl fa_on
run_arm sycl energy_tg_only
run_arm vulkan fa_on

fin="$(take_probe final)"
fin_v="${fin%% *}"
log "campaign done (tier=$TIER suite_aborted=$suite_aborted; final probe ${fin_v}s class=$(classify "$fin_v")) — raw logs in $OUT"
echo 0 > "$OUT/baseline.done"
exit 0
