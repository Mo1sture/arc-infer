#!/usr/bin/env bash
# campaign_resume_20261209.sh — RESUME of quiet20261209 (stages S3/S4/S5 only).
# Original run 2026-12-09T06:42-07:03Z: S0/S1a/S1b/S2 PASS (verdict-grade fused
# router +7.4%, drift 3.7%); S3/S4 lost to serving_dev.sh:236 unbound-variable
# kill (fixed in repo PR #39 / merge f572edf) which also orphaned servers ->
# S5 VAL load OOM (unable to allocate SYCL0 buffer). Host lost mid-S5-retry,
# rebooted 07:49Z. This resume re-runs S0 gate + S3 + S4 + S5 into a FRESH
# CAMP dir (original evidence untouched). S4 failure path now stops the server
# (orphan prevention). Policy unchanged: gate -> 1 retry -> skip+continue.
# quiet_campaign_20261209.sh — gated overnight campaign chain (user-approved
# 2026-12-09, all five decisions: auto-start on quiet / skip-continue with max
# 1 retry per stage / VAL included as final stage / multi-tier conversion after
# / morning digest). Stages, in order:
#   S0  window gate      — 2 consecutive sha256-1GB probes <= 7.0 s (poll 180 s,
#                          max 6 h; if the window never opens: rc=3, exit clean)
#   S1a SYCL baseline    — run_baseline.sh, UD model, REPS=3, all 5 arms
#   S1b Vulkan baseline  — same, BACKEND=vulkan (skipped if >6 h elapsed)
#   S2  fused-op verdict — fused_perf_ab.sh REPS=3 A-B-A (gates: controls>=15,
#                          drift<=10% => VERDICT-GRADE else retry/skip; data kept)
#   S3  serving correct. — serving-dev profile: serve, smoke, determinism x3,
#                          mtp-sample 256, slot save/erase/restore, probe-after, stop
#   S4  graph A/B        — serving-side GGML_SYCL_ENABLE_GRAPH A-B-A (on/off/on),
#                          256-tok greedy gens; data-completeness gate; verdict
#                          analysis deferred to parent/child (raw + best-effort)
#   S5  VAL A.ii rerun   — reproduce split artifacts (val_split_ple + recast),
#                          graph A-B-A on VAL with PLE=CPU override; thrash gate:
#                          controls >= 2.0 t/s + drift <= 25%
# Failure policy: per-stage gate abort -> 1 retry (60 s later) -> skip + continue.
# Everything stamped (docs/HOST.md discipline): stack header, per-stage times,
# probes pre/post. Markers for watchers: $CAMP/done (timestamp), $CAMP/rc,
# $CAMP/log/stages.log (append-only stage transitions = heartbeat feed).
set -uo pipefail

CAMP="${CAMP:-$HOME/arc-infer-campaign/quiet20261209r}"
OUT="$CAMP/out"; LOG="$CAMP/log"
mkdir -p "$OUT" "$LOG"
TREE="$HOME/llama.cpp_mainline"
UD="$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
VALSRC="$HOME/models/Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3.gguf"
SERV_DIR="$HOME/arc-infer-serving"          # serving_dev.sh default OUT_DIR
URL="http://127.0.0.1:8120"
QUIET_S=7.0          # window-open threshold
STAGE_QUIET_S=8.0    # per-stage proceed threshold
T0=$(date +%s)
PASS_COUNT=0; SKIP_COUNT=0

stamp() { local m; m="[$(date -u +%FT%TZ)] $*"; echo "$m"; echo "$m" >> "$LOG/stages.log"; }
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
probe_ok() { local p; p="$(probe)"; python3 -c "import sys; sys.exit(0 if float('$p') <= $1 else 1)" && { echo "$p" >> "$LOG/probes.log"; return 0; } || { echo "$p" >> "$LOG/probes.log"; return 1; }; }
elapsed_h() { echo $(( ($(date +%s) - T0) / 3600 )); }

# setvars once for direct bench arms (guarded: oneAPI setvars trips nounset)
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

stack_stamp() {
  local pin cr lz
  pin="$(git -C "$TREE" describe --tags 2>/dev/null || echo unknown)"
  cr="$(dpkg-query -W -f='${Version}' libze-intel-gpu1 2>/dev/null || echo '?')"
  lz="$(dpkg-query -W -f='${Version}' libze1 2>/dev/null || echo '?')"
  stamp "stack: llama.cpp=$pin compute-runtime=$cr level-zero=$lz kernel=$(uname -r) host=$(hostname) backend=sycl(+vulkan s1b) model=UD-IQ2_XXS(+VAL s5) campaign=quiet20261209r-resume"
}

run_stage() { # <name> <fn> — gate abort => retry once => skip+continue (never kills chain)
  local name="$1" fn="$2" rc=1
  stamp "STAGE $name START attempt=1"
  "$fn" > "$LOG/stage_${name}.log" 2>&1; rc=$?
  if [ "$rc" -ne 0 ]; then
    stamp "STAGE $name ATTEMPT-1 rc=$rc — retry in 60 s"
    sleep 60
    "$fn" > "$LOG/stage_${name}.retry.log" 2>&1; rc=$?
  fi
  if [ "$rc" -eq 0 ]; then
    stamp "STAGE $name PASS (attempt $([ -f "$LOG/stage_${name}.retry.log" ] && echo 2 || echo 1))"; PASS_COUNT=$((PASS_COUNT+1))
  else
    stamp "STAGE $name SKIP (rc=$rc after retry) — data kept under $OUT"; SKIP_COUNT=$((SKIP_COUNT+1))
  fi
  return 0
}

stage_quiet() { # per-stage window re-check: probe; if contended wait <=21 min
  local i=0 p
  while [ "$i" -lt 7 ]; do
    if probe_ok "$STAGE_QUIET_S"; then stamp "stage-gate: window quiet (probe $(tail -1 "$LOG/probes.log")s)"; return 0; fi
    p="$(tail -1 "$LOG/probes.log")"
    stamp "stage-gate: contended (probe ${p}s) — wait 180 s ($i/7)"
    i=$((i+1)); sleep 180
  done
  stamp "stage-gate: FAIL — window not quiet after ~21 min"; return 1
}

# ---------------- S0: window gate ----------------
s0_window() {
  local consec=0 tries=0 p
  while [ "$tries" -lt 120 ]; do   # 120 x 180 s = 6 h max wait
    tries=$((tries+1))
    if probe_ok "$QUIET_S"; then
      consec=$((consec+1)); stamp "window probe QUIET (${consec}/2) attempt=$tries"
      if [ "$consec" -ge 2 ]; then stamp "WINDOW OPEN after $((tries*3)) min of gating"; return 0; fi
    else
      p="$(tail -1 "$LOG/probes.log")"
      consec=0; stamp "window probe contended (${p}s) attempt=$tries"
    fi
    sleep 180
  done
  stamp "WINDOW-NEVER-OPENED after 6 h of gating — campaign exits; CPU lanes may proceed"; return 3
}

# ---------------- S1a/S1b: baselines ----------------
baseline_gate() { # <index.csv> <min-rows>
  local f="$1" n="$2"
  n="$(grep -c "," "$f" 2>/dev/null || echo 0)"
  [ "$n" -ge 5 ]
}
s1a_baseline_sycl() {
  stage_quiet || return 1
  REPS=3 BACKEND=sycl OUT_DIR="$OUT/baseline_sycl" \
    bash "$CAMP/scripts/run_baseline.sh" "$UD" quiet20261209-sycl > "$LOG/stage_s1a_inner.log" 2>&1
  local rc=$?
  tail -5 "$LOG/stage_s1a_inner.log"
  grep -q "preflight ok" "$LOG/stage_s1a_inner.log" || return 1
  baseline_gate "$OUT/baseline_sycl/baseline_index.csv" 5 || return 1
  return $rc
}
s1b_baseline_vulkan() {
  local el; el="$(elapsed_h)"
  if [ "$el" -gt 6 ]; then stamp "time-guard: ${el}h elapsed (>6 h) — skipping vulkan baseline"; return 1; fi
  stage_quiet || return 1
  REPS=3 BACKEND=vulkan OUT_DIR="$OUT/baseline_vulkan" \
    bash "$CAMP/scripts/run_baseline.sh" "$UD" quiet20261209-vulkan > "$LOG/stage_s1b_inner.log" 2>&1
  tail -5 "$LOG/stage_s1b_inner.log"
  grep -q "preflight ok" "$LOG/stage_s1b_inner.log" || return 1
  baseline_gate "$OUT/baseline_vulkan/baseline_index.csv" 5 || return 1
  return 0
}

# ---------------- S2: fused-op verdict-grade A/B ----------------
tg_of() { grep -oE "tg128[^0-9]*[0-9]+\.?[0-9]*" "$1" 2>/dev/null | head -1 | grep -oE "[0-9]+\.?[0-9]*$"; }
s2_fused_verdict() {
  stage_quiet || return 1
  REPS=3 OUT="$OUT/fused_verdict" bash "$CAMP/scripts/fused_perf_ab.sh" > "$LOG/stage_s2_inner.log" 2>&1
  local c1 f1 c2
  c1="$(tg_of "$OUT/fused_verdict/fused0_1.log")"; f1="$(tg_of "$OUT/fused_verdict/fused1_1.log")"; c2="$(tg_of "$OUT/fused_verdict/fused0_2.log")"
  if [ -z "$c1" ] || [ -z "$f1" ] || [ -z "$c2" ]; then stamp "S2: arm data MISSING"; return 1; fi
  python3 -c "
c1, f1, c2 = float('$c1'), float('$f1'), float('$c2')
mc = (c1 + c2) / 2
drift = abs(c1 - c2) / mc * 100
ratio = (f1 / mc - 1) * 100
ok = c1 >= 15 and c2 >= 15 and drift <= 10
print(f'S2 verdict: controls={c1}/{c2} fused={f1} mean_c={mc:.2f} drift={drift:.1f}% ratio={ratio:+.1f}% => ' + ('VERDICT-GRADE' if ok else 'NOT-VERDICT-GRADE'))"
  grep -q "VERDICT-GRADE" <(python3 -c "
c1, f1, c2 = float('$c1'), float('$f1'), float('$c2')
mc=(c1+c2)/2; drift=abs(c1-c2)/mc*100
print('VERDICT-GRADE' if (c1>=15 and c2>=15 and drift<=10) else 'NOT-VERDICT-GRADE')") || return 1
  return 0
}

# ---------------- S3: serving correctness (handoff steps 0-4,6,7,8) ----------------
s3_serving_correctness() {
  stage_quiet || return 1
  local SD="$CAMP/scripts/serving_dev.sh" EH="$CAMP/scripts/eval_harness.py" D="$OUT/serving" rc=0
  mkdir -p "$D"
  probe > "$D/probe_before.txt" 2>&1
  bash "$SD" serve > "$D/serve.log" 2>&1 || { stamp "S3: serve FAILED"; bash "$SD" stop >> "$D/serve.log" 2>&1; return 1; }
  python3 "$EH" smoke --url "$URL" --n-predict 32 --timeout 300 --out "$D/smoke.json" > "$D/smoke.log" 2>&1 || { rc=1; stamp "S3: smoke FAILED"; }
  python3 "$EH" determinism --url "$URL" --repeats 3 --n-predict 64 --prompt-file "$CAMP/scripts/tests/fixtures/ppl_sample.txt" --out "$D/det.json" > "$D/det.log" 2>&1 || { rc=1; stamp "S3: determinism FAILED"; }
  python3 "$EH" mtp-sample --url "$URL" --log "$SERV_DIR/server.log" --n-predict 256 --out "$D/mtp.json" > "$D/mtp.log" 2>&1 || { rc=1; stamp "S3: mtp-sample FAILED"; }
  # slot SSD round-trip (handoff step 7) — responses captured, non-fatal.
  # Contract (server-context.cpp:5868/6667-6740): action = QUERY param;
  # filename = JSON body (save/restore); erase takes no body.
  curl -s --max-time 60 -X POST "$URL/slots/0?action=save" -H 'Content-Type: application/json' -d '{"filename":"handoff_state.bin"}' > "$D/slot_save.json" 2>&1
  curl -s --max-time 60 -X POST "$URL/slots/0?action=erase" > "$D/slot_erase.json" 2>&1
  curl -s --max-time 60 -X POST "$URL/slots/0?action=restore" -H 'Content-Type: application/json' -d '{"filename":"handoff_state.bin"}' > "$D/slot_restore.json" 2>&1
  probe > "$D/probe_after.txt" 2>&1
  bash "$SD" stop >> "$D/serve.log" 2>&1
  stamp "S3: correctness block done (rc=$rc; artifacts in $D)"
  return $rc
}

# ---------------- S4: graph-env A/B serving-side (handoff step 5) ----------------
s4_graph_ab() {
  stage_quiet || return 1
  local SD="$CAMP/scripts/serving_dev.sh" EH="$CAMP/scripts/eval_harness.py" D="$OUT/graph_ab" arm
  mkdir -p "$D"
  for arm in A-on B-off A2-on; do
    if [ "$arm" = "B-off" ]; then export GGML_SYCL_ENABLE_GRAPH=0; else unset GGML_SYCL_ENABLE_GRAPH; fi
    stamp "S4: arm $arm start (GGML_SYCL_ENABLE_GRAPH=${GGML_SYCL_ENABLE_GRAPH:-profile-default-1})"
    bash "$SD" serve > "$D/serve_${arm}.log" 2>&1 || { stamp "S4: arm $arm serve FAILED"; bash "$SD" stop >> "$D/serve_${arm}.log" 2>&1; continue; }
    python3 "$EH" mtp-sample --url "$URL" --n-predict 256 --out "$D/gen_${arm}.json" > "$D/gen_${arm}.log" 2>&1 \
      || stamp "S4: arm $arm generation non-zero rc (data kept)"
    bash "$SD" stop >> "$D/serve_${arm}.log" 2>&1
    stamp "S4: arm $arm done"
  done
  unset GGML_SYCL_ENABLE_GRAPH
  probe > "$D/probe_after.txt" 2>&1
  # best-effort t/s extraction (raw kept for formal analysis either way)
  for arm in A-on B-off A2-on; do
    echo "-- $arm: $(grep -ohE '(predicted_n|predicted_ms|t_s|tps|tokens_per_second)[^,}]*' "$D/gen_${arm}.log" "$D/gen_${arm}.json" 2>/dev/null | head -3 | tr '\n' ' ')"
  done | tee "$D/tentative_rates.txt"
  # data-completeness gate: all 3 gen jsons exist
  local n; n=$(ls "$D"/gen_*.json 2>/dev/null | wc -l)
  [ "$n" -ge 3 ]
}

# ---------------- S5: VAL A.ii rerun ----------------
s5_val_rerun() {
  stage_quiet || return 1
  local V="$OUT/val" D="$CAMP/scripts" P1 arm
  mkdir -p "$V"
  [ -f "$VALSRC" ] || { stamp "S5: VAL source missing ($VALSRC)"; return 1; }
  df -h / | tail -1 > "$V/disk_before.txt"
  # reproduce split artifacts (val_split_ple.py [src] [outdir]; recast flips blk.1.ple_conv1d BF16->F16 in part-1)
  python3 "$D/val_split_ple.py" "$VALSRC" "$V" > "$V/split.log" 2>&1 || { stamp "S5: split FAILED"; return 1; }
  P1="$(ls "$V"/*-00001-of-00002.gguf 2>/dev/null | head -1)"
  [ -n "$P1" ] || { stamp "S5: split produced no part-1"; return 1; }
  python3 "$D/recast_ple_conv1d.py" "$P1" > "$V/recast.log" 2>&1 || { stamp "S5: recast FAILED"; return 1; }
  stamp "S5: artifacts reproduced ($P1)"
  # graph A-B-A on VAL (bench path; PLE=CPU convention per ENGINE-SLICE §3.4)
  for arm in on off on2; do
    local g=1; [ "$arm" = "off" ] && g=0
    GGML_SYCL_ENABLE_GRAPH=$g "$TREE/build-sycl/bin/llama-bench" -m "$P1" -r 3 -ngl 99 -fa 1 -p 0 -n 128 \
      -ot per_layer_token_embd=CPU > "$V/val_graph_${arm}.log" 2>&1 || stamp "S5: arm $arm bench rc!=0 (kept)"
  done
  local t_on t_off t_on2
  t_on="$(tg_of "$V/val_graph_on.log")"; t_off="$(tg_of "$V/val_graph_off.log")"; t_on2="$(tg_of "$V/val_graph_on2.log")"
  if [ -z "$t_on" ] || [ -z "$t_off" ] || [ -z "$t_on2" ]; then stamp "S5: arm data MISSING"; return 1; fi
  python3 -c "
t_on, t_off, t_on2 = float('$t_on'), float('$t_off'), float('$t_on2')
ctrl = (t_off + t_on2) / 2
drift = abs(t_off - t_on2) / max(ctrl, 1e-9) * 100
ratio = ((t_on + t_on2) / 2 / max(ctrl, 1e-9) - 1) * 100
# thrash gate: VAL ~24.9 GiB vs 17.1 GiB VRAM — controls < 2.0 t/s => still thrashing
ok = ctrl >= 2.0 and drift <= 25
print(f'S5 verdict: on={t_on}/{t_on2} off(ctrl)={t_off} mean_ctrl={ctrl:.2f} drift={drift:.1f}% graph_ratio={ratio:+.1f}% => ' + ('VERDICT-GRADE' if ok else 'NOT-VERDICT-GRADE(thrash?)'))"
  python3 -c "
import sys
t_on, t_off, t_on2 = float('$t_on'), float('$t_off'), float('$t_on2')
ctrl=(t_off+t_on2)/2; drift=abs(t_off-t_on2)/max(ctrl,1e-9)*100
sys.exit(0 if (ctrl >= 2.0 and drift <= 25) else 1)" || return 1
  return 0
}

# ---------------- main ----------------
stack_stamp
stamp "campaign start T0=$T0 policy=auto-start+skip-continue(retry 1) user-approved 2026-12-09"

s0_window > "$LOG/stage_s0.log" 2>&1
s0rc=$?
if [ "$s0rc" -ne 0 ]; then
  stamp "S0 gate failed rc=$s0rc — writing done markers rc=3 (conversion/CPU lanes may proceed)"
  echo 3 > "$CAMP/rc"; date -u +%FT%TZ > "$CAMP/done"
  exit 0
fi
stamp "S0 WINDOW OPEN"

# resume: S1a/S1b/S2 already PASS in quiet20261209 (results/2026-12-09-quiet-campaign/)
# run_stage s1a_baseline_sycl    s1a_baseline_sycl
# run_stage s1b_baseline_vulkan  s1b_baseline_vulkan
# run_stage s2_fused_verdict     s2_fused_verdict
run_stage s3_serving_correct   s3_serving_correctness
run_stage s4_graph_ab          s4_graph_ab
run_stage s5_val_rerun         s5_val_rerun

probe > "$LOG/probe_final.txt" 2>&1
stamp "CAMPAIGN COMPLETE pass=$PASS_COUNT skip=$SKIP_COUNT elapsed=$(( ($(date +%s)-T0)/60 ))min final-probe=$(cat "$LOG/probe_final.txt")s"
echo 0 > "$CAMP/rc"; date -u +%FT%TZ > "$CAMP/done"
tail -20 "$LOG/stages.log"