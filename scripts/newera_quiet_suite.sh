#!/usr/bin/env bash
# newera_quiet_suite.sh — NEW-ERA QUIET-BAND BASELINE SUITE (TRUE-QUIET acquisition).
# The two-tier re-baseline COMPLETION the original new-era baseline lane recommended
# (results/2026-12-11-new-era-baseline/README.md §5.4): upgrade dip-acquisition to a
# TRUE-QUIET acquisition and stamp the STOCK-stack band table at true quiet.
#
# EXTENDS scripts/newera_baseline.sh (the original lane's tool) into QUIET-acquisition
# mode; the sibling-gated dip-hunt form follows scripts/fep2_knob_ab.sh (D14); the
# per-arm three-column stamping follows the F1-r2 verdict-grade instrument (PR #76).
# Rules PRE-REGISTERED in results/2026-12-11-new-era-quiet-suite/README.md §0 (D1)
# BEFORE any data. Era boundary stamped in the header (2026-12-11 ~01:25:14Z reboot +
# KVM affinity restructure; absolutes NOT comparable across it; 05:2xZ neighbor-VM
# suspension => idle floor now BELOW the 6.2s QUIET bar).
#
# PHASES (D1.4):
#   M  mesh-wait   — bounded 90 min, 60s ps-polls, NO sha256 probe (the hunt owns
#                    probing; no mutual inflation while siblings occupy). Exits early
#                    the moment the mesh is clear. Bound expiry with mesh occupied =>
#                    proceed to H anyway (honest log).
#   H  hunt        — bounded 90 min, D14-form sibling-gated dip-hunt: 2-consecutive
#                    own probes <=6.2s WITH sibling-clear at both points (sibling
#                    interruption RESETS the count); final sibling re-check gates the
#                    launch. Cap expiry => DEFER rc=2 (hunt evidence IS the record).
#   S  smoke       — trivial REAL kernel (wedged-device history); fail => rc=3.
#   A  arms        — per-arm: sibling+archgate check -> probe PRE -> run_baseline.sh
#                    (single-arm ARM_ORDER, auto stack-stamp + 1 Hz energy sampler) ->
#                    probe POST -> sibling+archgate re-check -> arm_index.csv row.
#                    POST class decides band membership (D12/D14). W0 control = arm 1.
#                    Violator re-run budget max 1 PER violator (D13, -b2 tag).
# Exit codes: 0 = suite complete; 2 = DEFER (no clean window within caps);
#             3 = smoke/provenance fail (device suspect).
set -uo pipefail
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

# --- config (defaults locked per D1; env-overridable for re-runs only) ---
OUT="${OUT:-$HOME/arc-infer-baseline/new-era-quiet-20261211}"   # NEW scratch (never clobber new-era-20261211/)
RB="${RB:-$HOME/arc-infer-baseline/neqs_run_baseline.sh}"        # own scp'd run_baseline.sh v3 copy
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
BIN_SYCL="$HOME/llama.cpp_mainline/build-sycl/bin"
BIN_VK="$HOME/llama.cpp_mainline/build-vulkan/bin"
export GGML_SYCL_FEP2=0          # stock-class knob, exported INSIDE the launcher (D1.6)
QUIET=6.2; MARG=8.7
MESH_WAIT_MIN="${MESH_WAIT_MIN:-90}"     # Phase M bound (D1.4)
HUNT_CAP_MIN="${HUNT_CAP_MIN:-90}"       # Phase H bound (D1.4)
POLL_S="${POLL_S:-60}"
ARM_TIMEOUT="${ARM_TIMEOUT:-600}"
ARM_GATE_WAIT_S="${ARM_GATE_WAIT_S:-900}"  # bounded arm-gate wait for sibling-clear (D1.2)
ARCHGATE_FRESH_MIN="${ARCHGATE_FRESH_MIN:-10}"
TAG="newera"; TAG_B2="newera-b2"
# recorded provenance shas (prefixes, D1.6) — verified at preflight, abort rc=3 on mismatch
SHA_BENCH="52d955d2"; SHA_LIB="78dd0353"; SHA_VK="361a6579"
mkdir -p "$OUT"
PROBES="$OUT/probes.csv"; ARMS_CSV="$OUT/arm_index.csv"

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }
classify() { awk -v v="$1" 'BEGIN{ if (v+0 <= 6.2) print "QUIET"; else if (v+0 <= 8.7) print "MARGINAL"; else if (v+0 <= 13.0) print "DEGRADED"; else print "CONTENDED"; }'; }
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }

# --- sibling co-tenant check (D1.2; three-lane mesh; bracketed patterns — no self-match) ---
# W4/W5 batch-serving + E2E-r4 (fep2_e2e_r4.sh matches [f]ep2_e2e once fired) + F1 forms.
# D1.2 ADDENDUM (refinement, pre-launch): the mission's "[f]ep2" is refined to
# "[f]ep2_e2e|[f]ep2_knob" so it matches the fep2/e2e lane DRIVER SCRIPT NAMES
# (fep2_e2e_r4.sh / fep2_e2e_ab.sh / fep2_knob_ab.sh) rather than ANY argv containing
# the substring "fep2" — the bare "[f]ep2" false-positived on the idle r4 launcher
# (pid 59260, `bash -c cd ~/arc-infer-fep2 && ...`, state S / 0.0% CPU, resident via its
# DIRECTORY PATH), which would have blocked the mesh-wait indefinitely. The refined
# pattern still catches the r4 driver when fired + the GPU workload patterns catch any
# bench/server arm regardless of driver name. Verified live 06:2xZ (see record §0 D1.2).
sibling_check() {
  local procs ev
  procs="$(ps -eo pid,args= | grep -E "[s]parse_fa_batch|[l]lama-server|[l]lama-bench|[f]ep2_e2e|[f]ep2_knob|[k]nob_ab" 2>/dev/null | grep -v grep | head -2)"
  if [ -n "$procs" ]; then
    ev="$(echo "$procs" | head -1 | awk '{print $1, $2, $3}' | tr ' ' '_' | tr ',' ';' | cut -c1-64)"
    echo "yes($ev)"
  else
    echo "no"
  fi
}
sib_active() { case "$(sibling_check)" in no) return 1 ;; *) return 0 ;; esac; }

# --- archgate co-tenant watch (D1.3, D13 form) ---
archgate_check() {
  local procs fresh ev
  procs="$(ps -eo pid,args= | grep -E "[m]ake .*\.prot|[b]ash .*\.prot|[c]url .*\.prot|archgate" 2>/dev/null | grep -v grep | head -2)"
  fresh="$(find "$HOME/.archgate" -maxdepth 1 -name 'run.*' -type d -mmin "-${ARCHGATE_FRESH_MIN}" 2>/dev/null | head -1)"
  if [ -n "$procs" ]; then
    ev="procs:$(echo "$procs" | head -1 | awk '{print $1, $2, $3}' | tr ' ' '_' | tr ',' ';' | cut -c1-56)"; echo "yes($ev)"
  elif [ -n "$fresh" ]; then
    ev="fresh_run_dir:$(basename "$fresh" 2>/dev/null | cut -c1-40)"; echo "yes($ev)"
  else
    echo "no"
  fi
}
ag_active() { case "$(archgate_check)" in no) return 1 ;; *) return 0 ;; esac; }

# --- take_probe <context> — probe + sibling/archgate pre+post stamps; appends a stamped
# CSV row; echoes "value sibling archgate" for the gating logic. ---
take_probe() {
  local ctx="$1" v sb ag ts
  sb="$(sibling_check)"; ag="$(archgate_check)"
  v="$(probe)"
  ts="$(date -u +%FT%TZ)"
  echo "$(date +%s),$ts,$v,$(classify "$v"),$sb,$ag,$ctx" >> "$PROBES"
  echo "$v ${sb%%(*} ${ag%%(*}"
}

# --- parse_test <log> <testname> — dry-run-verified against real quiet1208 lines (D1.7):
# llama-bench result rows are "| model | size | params | backend | ngl | fa | test | t/s ± dev |"
# => awk -F'|': $8=test, $9=t/s; leading-numeric extract drops the "± dev" tail. ---
parse_test() {
  awk -F'|' -v T="$2" '{gsub(/^[ \t]+|[ \t]+$/,"",$8); if($8==T){gsub(/^[ \t]+/,"",$9);
    if(match($9,/^[0-9]+\.[0-9]+/)) print substr($9,RSTART,RLENGTH);
    else if(match($9,/^[0-9]+/)) print substr($9,RSTART,RLENGTH)}}' "$1" 2>/dev/null | head -1
}

# ============================== HEADER STAMP ==============================
{
  echo "new-era-quiet-suite start $(date -u +%FT%TZ)"
  echo "mission: TRUE-QUIET acquisition + stamp the STOCK-stack QUIET-band table (two-tier re-baseline completion; results/2026-12-11-new-era-baseline README §5.4)"
  echo "era boundary: 2026-12-11 ~01:25:14Z host reboot + KVM affinity restructure (3/4 host cores exclusively this VM; 1 shared) — absolutes NOT comparable to old-era; 05:2xZ neighbor-VM suspension => idle floor BELOW the 6.2s QUIET bar (parent probes 5.37/5.39/5.80; F1-r2 arm probes 5.29-5.58)"
  echo "rules: D1 pre-registration (results/2026-12-11-new-era-quiet-suite/README.md §0) — QUIET=2-consec own probes <=${QUIET}s + sibling-clear-at-both-points (interruption resets); POST class decides; no relaxed-tier fallback"
  echo "caps (D1.4): Phase M mesh-wait <=${MESH_WAIT_MIN}min (no probe) | Phase H hunt <=${HUNT_CAP_MIN}min (D14 dip-hunt) | else DEFER rc=2; no window-shopping (ONE campaign)"
  echo "mesh: sibling=[s]parse_fa_batch|[l]lama-server|[l]lama-bench|[f]ep2_e2e|[f]ep2_knob|[k]nob_ab (D1.2 addendum: driver-script-name match, not dir substring — avoids idle-r4-launcher false-positive) ; archgate gate-procs + ~/.archgate/run.* fresh<${ARCHGATE_FRESH_MIN}min ; overlap RECORDED not auto-voiding"
  echo "knob (D1.6): GGML_SYCL_FEP2=${GGML_SYCL_FEP2} (stock-class, exported inside launcher)"
  echo "BIN_SYCL=$BIN_SYCL  BIN_VK=$BIN_VK  MODEL=$MODEL"
  echo "arms (D1.5): w0_fa_on(sycl,fa_on,-p512-n128=W0 control) ctx2k(sycl) energy_tg(sycl,energy_tg_only) vk_fa_on(vulkan,fa_on=incumbent) ; REPS=3 ARM_TIMEOUT=${ARM_TIMEOUT}s"
  echo "provenance shas (D1.6): bench=$SHA_BENCH lib=$SHA_LIB vulkan=$SHA_VK"
  echo "sibling state at start: $(sibling_check) ; archgate: $(archgate_check)"
  uptime || true
  df -h / | tail -1 || true
} > "$OUT/progress.log"
echo "epoch,ts_iso,probe_s,class,sibling,archgate,context" > "$PROBES"
echo "label,backend,ts,probe_pre,probe_post,class_post,tg128,pp512,pp2048,tg512,archgate,sibling,rc" > "$ARMS_CSV"

# ============================== PROVENANCE PREFLIGHT (D1.6) ==============================
log "provenance preflight (D1.6): verifying binary shas vs recorded prefixes ..."
sha_preflight() { # <path> <expected-prefix> <name>
  local p="$1" exp="$2" name="$3" got
  got="$(sha256sum "$p" 2>/dev/null | cut -c1-8)"
  if [ -z "$got" ]; then log "PROVENANCE FAIL: $name not found ($p)"; return 1; fi
  case "$got" in
    "$exp"*) log "  ok $name sha=$got (matches $exp…)";;
    *) log "PROVENANCE FAIL: $name sha=$got != recorded $exp… ($p)"; return 1 ;;
  esac
}
prov_ok=1
sha_preflight "$BIN_SYCL/llama-bench" "$SHA_BENCH" "sycl llama-bench" || prov_ok=0
sha_preflight "$BIN_SYCL/libggml-sycl.so.1.2.0" "$SHA_LIB" "sycl libggml-sycl" || prov_ok=0
sha_preflight "$BIN_VK/llama-bench" "$SHA_VK" "vulkan llama-bench" || prov_ok=0
if [ "$prov_ok" != 1 ]; then
  log "PROVENANCE MISMATCH — aborting (rc=3), no silent substitution (D1.6)"
  echo 3 > "$OUT/quiet_suite.done"; exit 3
fi
log "provenance ok — no rebuild needed (D1.6)"

# ============================== PHASE M: MESH-WAIT (D1.4) ==============================
log "Phase M: mesh-wait (bound ${MESH_WAIT_MIN}min, poll ${POLL_S}s, NO probe) — waiting for sibling+archgate clear ..."
M_END=$(( $(date +%s) + MESH_WAIT_MIN * 60 ))
mesh_clear=0
while :; do
  sb="$(sibling_check)"; ag="$(archgate_check)"
  if [ "$sb" = "no" ] && [ "${ag%%(*}" = "no" ]; then
    log "Phase M: mesh CLEAR at $(date -u +%FT%TZ) (sibling=$sb archgate=$ag) — proceeding to hunt"
    mesh_clear=1; break
  fi
  now=$(date +%s)
  if [ "$now" -ge "$M_END" ]; then
    log "Phase M: bound (${MESH_WAIT_MIN}min) expired with mesh occupied (sibling=$sb archgate=$ag) — proceeding to hunt anyway (honest; hunt will sibling-wait internally)"
    break
  fi
  echo "[$(date -u +%FT%TZ)] phase-M wait: sibling=$sb archgate=$ag" >> "$OUT/probes.log"
  sleep "$POLL_S"
done
echo "$mesh_clear" > "$OUT/phaseM_mesh_clear.txt"

# ============================== PHASE H: HUNT (D1.4, D14-form) ==============================
log "Phase H: hunt (bound ${HUNT_CAP_MIN}min, poll ${POLL_S}s) — D14 sibling-gated dip-hunt for a TRUE-QUIET window ..."
H_END=$(( $(date +%s) + HUNT_CAP_MIN * 60 ))
consec=0; probes_n=0; dips=0; sib_waits=0
while :; do
  if sib_active; then
    sb="$(sibling_check)"
    if [ "$consec" -gt 0 ]; then log "sibling interruption ($sb) — consecutive count reset ($consec->0)"; fi
    consec=0; sib_waits=$((sib_waits + 1))
    echo "[$(date -u +%FT%TZ)] hunt-sibling active ($sb) — wait-cycle (no probe; sib_waits=$sib_waits)" >> "$OUT/probes.log"
    now=$(date +%s)
    if [ "$now" -ge "$H_END" ]; then
      log "DEFERRED (rc=2): no clean opportunity within the ${HUNT_CAP_MIN}min hunt cap; probes=$probes_n dips=$dips sib_waits=$sib_waits; last sibling state $sb"
      echo 2 > "$OUT/quiet_suite.done"; exit 2
    fi
    sleep "$POLL_S"; continue
  fi
  # sibling clear (archgate not gated for acquisition — stamped, overlap recorded not auto-voiding)
  read -r v sbx agx <<< "$(take_probe hunt)"
  probes_n=$((probes_n + 1))
  awk "BEGIN{exit !($v <= $QUIET)}" && dips=$((dips + 1))
  if awk "BEGIN{exit !($v <= $QUIET)}"; then consec=$((consec + 1)); else consec=0; fi
  echo "[$(date -u +%FT%TZ)] hunt-probe ${v}s class=$(classify "$v") sibling=$sbx archgate=$agx (consec=$consec dips=$dips/$probes_n)" >> "$OUT/probes.log"
  if [ "$consec" -ge 2 ]; then
    sb2="$(sibling_check)"   # final sibling re-check gates the launch (D1.1)
    if [ "$sb2" != "no" ]; then
      log "acquisition blocked at the final sibling re-check ($sb2) — resetting, hunting again"
      consec=0; sleep "$POLL_S"; continue
    fi
    log "TRUE-QUIET window ACQUIRED (2-consecutive <=${QUIET}s overlap-free + sibling clear at both points + final re-check clear; dips=$dips/$probes_n sib_waits=$sib_waits) at $(date -u +%FT%TZ)"
    break
  fi
  now=$(date +%s)
  if [ "$now" -ge "$H_END" ]; then
    log "DEFERRED (rc=2): no clean opportunity within the ${HUNT_CAP_MIN}min hunt cap; probes=$probes_n dips=$dips sib_waits=$sib_waits; last probe ${v}s class=$(classify "$v")"
    echo 2 > "$OUT/quiet_suite.done"; exit 2
  fi
  sleep "$POLL_S"
done
echo "QUIET" > "$OUT/window_class.txt"
echo "dip-hunt: probes=$probes_n dips=$dips sib_waits=$sib_waits acquired $(date -u +%FT%TZ)" >> "$OUT/progress.log"

# ============================== SMOKE PREFLIGHT (D1.10) ==============================
log "smoke preflight: trivial REAL kernel (llama-bench -p 0 -n 8 -r 1, cap 240s) — wedged-device history ..."
timeout 240 "$BIN_SYCL/llama-bench" -m "$MODEL" -p 0 -n 8 -r 1 -ngl 99 -fa 1 > "$OUT/smoke.log" 2>&1
smoke_rc=$?
if [ "$smoke_rc" -ne 0 ]; then
  log "SMOKE FAIL rc=$smoke_rc — device suspect (wedged?); DEFER suite rc=3"
  echo 3 > "$OUT/quiet_suite.done"; exit 3
fi
log "smoke ok (rc=0)"

# ============================== PER-ARM SUITE (D1.5/D1.7) ==============================
suite_aborted=0
declare -A ARM_META   # label -> "backend armname" (for violator re-run lookup)

run_arm() { # <label> <backend> <armname> <tag>
  local label="$1" backend="$2" armname="$3" tag="$4"
  [ "$suite_aborted" = 1 ] && { log "suite aborted — skip $label"; return 0; }
  # NOTE: run_baseline.sh selects BIN from the BACKEND env (sycl=>build-sycl/bin,
  # vulkan=>build-vulkan/bin — the verified provenance binaries); no BIN override needed.
  ARM_META["$label"]="$backend $armname"
  # bounded arm-gate: wait for sibling-clear before launch (D1.2); if still active after
  # the bound, launch WITH sibling=yes stamp (recorded overlap, not auto-voiding).
  local gate_end=$(( $(date +%s) + ARM_GATE_WAIT_S ))
  while sib_active; do
    local now; now=$(date +%s)
    if [ "$now" -ge "$gate_end" ]; then log "ARM $label gate: sibling still active after ${ARM_GATE_WAIT_S}s bound — launching WITH co-tenancy stamp (recorded, not voided)"; break; fi
    echo "[$(date -u +%FT%TZ)] ARM $label gate: sibling active ($(sibling_check)) — waiting ${POLL_S}s" >> "$OUT/probes.log"
    sleep "$POLL_S"
  done
  local pre_v pre_sb pre_ag post_v post_sb post_ag armlog rc
  read -r pre_v pre_sb pre_ag <<< "$(take_probe "arm-pre:$label")"
  log "ARM $label ($backend/$armname) start: probe-pre=${pre_v}s class=$(classify "$pre_v") sibling=$pre_sb archgate=$pre_ag knob_FEP2=$GGML_SYCL_FEP2"
  BACKEND="$backend" ARM_ORDER="$armname" OUT_DIR="$OUT" ARM_TIMEOUT="$ARM_TIMEOUT" \
    timeout 900 bash "$RB" "$MODEL" "$tag" >> "$OUT/suite-$label.log" 2>&1
  rc=$?
  read -r post_v post_sb post_ag <<< "$(take_probe "arm-post:$label")"
  # parse metrics (dry-run-verified parser); log path = $OUT/${tag}_${backend}_${armname}.log
  armlog="$OUT/${tag}_${backend}_${armname}.log"
  local tg128 pp512 pp2048 tg512
  tg128="$(parse_test "$armlog" tg128)"; pp512="$(parse_test "$armlog" pp512)"
  pp2048="$(parse_test "$armlog" pp2048)"; tg512="$(parse_test "$armlog" tg512)"
  [ -z "$tg128" ] && tg128=NA; [ -z "$pp512" ] && pp512=NA
  [ -z "$pp2048" ] && pp2048=NA; [ -z "$tg512" ] && tg512=NA
  echo "$label,$backend,$(date -u +%FT%TZ),$pre_v,$post_v,$(classify "$post_v"),$tg128,$pp512,$pp2048,$tg512,pre=$pre_ag/post=$post_ag,pre=$pre_sb/post=$post_sb,rc=$rc" >> "$ARMS_CSV"
  log "ARM $label done rc=$rc probe-post=${post_v}s class-post=$(classify "$post_v") tg128=${tg128} pp512=${pp512} pp2048=${pp2048} tg512=${tg512} sibling=$pre_sb/$post_sb archgate=$pre_ag/$post_ag"
  if [ "$rc" = 124 ] || [ "$rc" = 137 ]; then
    log "ARM $label TIMED OUT (rc=$rc) — possible wedge; aborting remaining arms"
    suite_aborted=1
  fi
  # stash parsed rates for the W0 gate / analysis
  echo "$label $tg128 $pp512 $pp2048 $tg512" >> "$OUT/arm_rates.txt"
}

# --- arm 1: W0-class control (fa_on shape, run FIRST; its tg128 stamps window quality) ---
run_arm w0_fa_on sycl fa_on "$TAG"
# --- W0 gate (D1.5): healthy 42-44, floor >=34.9; <34.9 => window-SUSPECT caveat ---
W0_TG="$(awk -F' ' '$1=="w0_fa_on"{print $2}' "$OUT/arm_rates.txt" 2>/dev/null | tail -1)"
if [ -n "$W0_TG" ] && [ "$W0_TG" != "NA" ] && awk "BEGIN{exit !($W0_TG < 34.9)}"; then
  log "W0 ANCHOR $W0_TG < 34.9 healthy floor — window SUSPECT despite probe classes (sha-probe measures system load, not GPU contention); suite carries this caveat"
  echo "w0_below_floor($W0_TG)" >> "$OUT/window_class.txt"
else
  log "W0 anchor ${W0_TG:-NA} t/s tg128 (healthy quiet class 42-44, floor >=34.9)"
fi

# --- arms 2-4 ---
run_arm ctx2k     sycl   ctx2k          "$TAG"
run_arm energy_tg sycl   energy_tg_only "$TAG"
run_arm vk_fa_on  vulkan fa_on          "$TAG"

# --- violator re-runs (D1.7: max 1 PER violator; -b2 replacement, both on record,
#     the replacement's POST class decides final band membership; no chaining) ---
viols_snapshot="$(mktemp)"
# violator = band excursion on a SUCCESSFULLY-run arm: class_post != QUIET AND rc==0
# (arm-aware: an rc=124/137 wedge is handled by suite-abort, NOT a band re-run; and a
#  legitimate tg128=NA arm like energy_tg/ctx2k is NOT a violator — only the POST class is)
awk -F, 'NR>1 && $6 != "QUIET" && $13 == "rc=0" {print $1}' "$ARMS_CSV" | grep -v -- '-b2$' > "$viols_snapshot" || true
while read -r viol; do
  [ -n "$viol" ] || continue
  meta="${ARM_META[$viol]:-}"
  [ -z "$meta" ] && { log "violator $viol: no meta (skip)"; continue; }
  b="${meta%% *}"; a="${meta#* }"
  log "ARM-BAND violator: $viol (class_post!=QUIET, rc=0) — re-running ONCE (label ${viol}-b2, tag ${TAG_B2}; D13 per-violator budget, no chaining)"
  run_arm "${viol}-b2" "$b" "$a" "$TAG_B2"
done < "$viols_snapshot"
rm -f "$viols_snapshot"

# ============================== FINAL + SUMMARY ==============================
fin="$(take_probe final)"; fin_v="${fin%% *}"
n_arms=$(awk 'NR>1' "$ARMS_CSV" | wc -l | tr -d ' ')
n_quiet=$(awk -F, 'NR>1 && $6=="QUIET"' "$ARMS_CSV" | wc -l | tr -d ' ')
log "campaign done: $n_arms arms recorded, $n_quiet QUIET-class (POST stamps); final probe ${fin_v}s class=$(classify "$fin_v") — raw logs in $OUT"
log "NOTE: band membership decided by per-arm POST class stamps (arm_index.csv); violators recorded not laundered; tok/J computed post-hoc from *.energy.csv (D1.8 convention)"
echo 0 > "$OUT/quiet_suite.done"
exit 0