#!/usr/bin/env bash
# r4_launch_when_clear.sh — NEUTRAL-NAMED self-scheduling launcher for the r4 lane.
# (Neutral name on purpose: it must NOT match the sibling ps patterns
#  [s]parse_fa_batch|[l]lama-server|[l]lama-bench|[k]nob_ab|[f]ep2 while it waits,
#  so it neither self-blocks nor is seen as a sibling by W4/W5.)
#
# WHY: the W4/W5 batch-serving lane acquired the quiet window ~06:05:43Z and is
# running campaign cells (llama-server, wrapper resident for the whole campaign).
# Launching the r4 driver now would trip its preflight sibling-gate (180s bound
# => rc=2 DEFER) before the hunt starts. This wrapper waits for the sibling GPU
# workers to CLEAR, then execs the PRE-REGISTERED r4 driver UNCHANGED (its D15
# rules — preflight, sibling-gated QUIET-only hunt, gates — all execute as
# committed). Co-scheduling discipline: give the in-window sibling first crack,
# then run r4 cleanly. Bounded; honest stamp on expiry (no r4 data).
#
# Detached launch (host-ops): cd ~/arc-infer-fep2 && timeout 25 ssh ... \
#   'setsid nohup bash ./r4_launch_when_clear.sh >logs/e2e-r4-wrapper-launch.log 2>&1 </dev/null & echo PID=$!'
set -uo pipefail
FEP2=~/arc-infer-fep2
MONITOR="$FEP2/logs/e2e-r4-wrapper.log"
DRIVER="$FEP2/fep2_e2e_r4.sh"
BOUND_MIN="${R4_WRAPPER_BOUND_MIN:-180}"   # W4/W5 horizon 120 + cell time + margin
POLL=60
mkdir -p "$FEP2/logs"
wlog() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$MONITOR"; }
# sibling check: W4/W5 + F1-r2 + any llama GPU worker; self-excluding this
# wrapper (r4_launch/r4_when) + the r4 lane (e2e_r4/e2e-r4) + grep itself.
sib() {
  ps aux | grep -E "[s]parse_fa_batch|[l]lama-server|[l]lama-bench|[k]nob_ab|[f]ep2" 2>/dev/null \
    | grep -v grep | grep -v "e2e_r4\|e2e-r4\|r4_launch\|r4_when" | head -1
}
end=$(( $(date +%s) + BOUND_MIN * 60 ))
wlog "wrapper start: waiting for sibling clear (bound ${BOUND_MIN}min, poll ${POLL}s), then exec pre-registered r4 driver (OUT=$FEP2/e2e-r4)"
while :; do
  s="$(sib)"
  if [ -z "$s" ]; then
    wlog "sibling CLEAR — execing r4 driver (driver runs its D15 rules unchanged: preflight + sibling-gated QUIET-only hunt + gates)"
    exec bash "$DRIVER"
  fi
  wlog "sibling active: $(echo "$s" | awk '{print $2, $11, $12}' | tr ' ' '_' | cut -c1-70) — waiting"
  now=$(date +%s)
  if [ "$now" -ge "$end" ]; then
    wlog "WRAPPER BOUND EXPIRED (${BOUND_MIN}min): sibling still active — honest stamp, NO r4 data collected; reassess sibling/window"
    echo "wrapper_bound_expired sibling_persistent" > "$FEP2/e2e-r4-wrapper-deferred.txt"
    exit 2
  fi
  sleep "$POLL"
done
