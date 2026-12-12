#!/usr/bin/env bash
# r5_launch_when_clear.sh — NEUTRAL-NAMED self-scheduling launcher for the r5
# lane (r4 wrapper model: scripts/r4_launch_when_clear.sh).
# (Neutral name on purpose: it must NOT match the sibling ps patterns
#  [s]parse_fa_batch|[l]lama-server|[l]lama-bench|[k]nob_ab|[f]ep2|[i]matrix|
#  [c]onvert|[q]uantize|[w]4|[r]un_t2r while it waits, so it neither
#  self-blocks nor is seen as a sibling by the imatrix lane.)
#
# WHY: the imatrix quality-axis lane (CPU-saturating, ETA ~4-6h at launch)
# blocks verdict-grade quiet windows (D17: acquisition requires sibling clear
# at both probe points). This wrapper waits for the sibling workers to CLEAR
# — 3 CONSECUTIVE clear polls 60s apart (stability: the imatrix chain restarts
# segments on the spin pathology; a single clear reading must not fire into a
# restart gap) — then execs the PRE-REGISTERED r5 driver UNCHANGED (its D17
# rules — preflight, sibling-gated QUIET-only hunt, gates, flip-gate — all
# execute as committed). Co-scheduling discipline: give the in-window sibling
# first crack, then run r5 cleanly. Bounded; honest stamp on expiry (no r5
# data; the watchdog re-dispatches).
#
# Detached launch (host-ops): cd ~/arc-infer-fep2 && timeout 25 ssh ... \
#   'setsid nohup bash ./r5_launch_when_clear.sh >logs/e2e-r5-wrapper-launch.log 2>&1 </dev/null & echo PID=$!'
set -uo pipefail
FEP2=~/arc-infer-fep2
MONITOR="$FEP2/logs/e2e-r5-wrapper.log"
DRIVER="$FEP2/fep2_e2e_r5.sh"
TREAT_BIN="$FEP2/r5-build/bin/llama-bench"
TREAT_LIB="$FEP2/r5-build/bin/libggml-sycl.so.1"
BOUND_MIN="${R5_WRAPPER_BOUND_MIN:-720}"   # 12h — generous per dispatch (imatrix ETA ~4-6h + restart risk; tail lane bound 16h)
POLL=60
mkdir -p "$FEP2/logs"
wlog() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$MONITOR"; }
# sibling check: ALL measurement/GPU/CPU-saturating lane patterns; self-
# excluding this wrapper (r5_launch/r5_when) + the r5 lane (e2e_r5/e2e-r5/
# r5-build/r5_build). D17 addendum: [c]onvert -> [r]un_convert (the literal
# pattern false-positives on the imatrix lane's stuck launcher shells — pids
# 117932/123205, converter/t2r path in argv, children setsid-detached; the
# mesh-deadlock class) + [l]lama-perplexity added (the quality-axis tail's
# post-marker eval work; also a w4-adopt verification possibility).
sib() {
  ps aux | grep -E "[s]parse_fa_batch|[l]lama-server|[l]lama-bench|[l]lama-perplexity|[k]nob_ab|[f]ep2|[i]matrix|[r]un_convert|[q]uantize|[w]4|[r]un_t2r" 2>/dev/null \
    | grep -v grep | grep -v "e2e_r5\|e2e-r5\|r5_launch\|r5_when\|r5-build\|r5_build\|r5-src" | head -1
}
end=$(( $(date +%s) + BOUND_MIN * 60 ))
# D17 addendum 4 (pre-data, 20:1xZ): GPU-HEALTH gate added to the clear
# condition — /dev/dri/renderD128 must be PRESENT (the wedge left the device
# unbound with NO render node; the authoritative device gate stays the driver's
# preflight trivial kernel — this wrapper-level check only prevents burning the
# exec on an obviously-dead device when siblings clear first). Both conditions
# stamped every poll; bound expiry records WHICH condition was unmet.
GPU_NODE="/dev/dri/renderD128"
wlog "wrapper start: waiting for sibling clear x3 AND GPU node $GPU_NODE present (bound ${BOUND_MIN}min, poll ${POLL}s), then exec pre-registered r5 driver (OUT=$FEP2/e2e-r5)"
clears=0
while :; do
  s="$(sib)"
  if [ -e "$GPU_NODE" ]; then g="ok"; else g="ABSENT"; fi
  if [ -z "$s" ] && [ "$g" = "ok" ]; then
    clears=$((clears + 1))
    wlog "sibling clear + GPU node present — reading $clears/3 (need 3 consecutive; stability vs imatrix segment restarts)"
    if [ "$clears" -ge 3 ]; then
      # pre-exec check: the clean-rebuild treat artifacts must exist (D17 #4) —
      # a missing build here would mislabel as rc=4 DEVICE-SUSPECT in the driver
      if [ ! -r "$TREAT_BIN" ] || [ ! -r "$TREAT_LIB" ]; then
        wlog "WRAPPER DEFER: treat build artifacts missing ($TREAT_BIN / $TREAT_LIB) — build not done/verified; NO r5 data; relaunch after build verification"
        echo "wrapper_defer_build_missing" > "$FEP2/e2e-r5-wrapper-deferred.txt"
        exit 2
      fi
      wlog "sibling CLEAR x3 + GPU ok + build artifacts present — execing r5 driver (driver runs its D17 rules unchanged: preflight + sibling-gated QUIET-only hunt + gates + flip-gate)"
      exec bash "$DRIVER"
    fi
  else
    if [ "$clears" -gt 0 ]; then wlog "condition lost (sibling=$([ -z "$s" ] && echo clear || echo active), gpu=$g) — clear-count reset ($clears->0)"; fi
    clears=0
    wlog "waiting: sibling=$([ -z "$s" ] && echo CLEAR || echo "active($(echo "$s" | awk '{print $2, $11}' | tr ' ' '_' | cut -c1-50))") gpu_node=$g"
  fi
  now=$(date +%s)
  if [ "$now" -ge "$end" ]; then
    wlog "WRAPPER BOUND EXPIRED (${BOUND_MIN}min): unmet condition(s) at expiry — sibling=$([ -z "$s" ] && echo CLEAR || echo ACTIVE) gpu_node=$g — honest stamp, NO r5 data collected; reassess (watchdog re-dispatches)"
    echo "wrapper_bound_expired sibling=$([ -z "$s" ] && echo clear || echo active) gpu_node=$g" > "$FEP2/e2e-r5-wrapper-deferred.txt"
    exit 2
  fi
  sleep "$POLL"
done
