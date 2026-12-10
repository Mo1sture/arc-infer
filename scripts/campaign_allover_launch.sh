#!/usr/bin/env bash
# campaign_allover_launch.sh — ALL-ON composite verdict-grade campaign driver
# (detached-launch pattern: setsid nohup + done/rc markers; window-probe gate
# loop with the quiet-band rule; arm sequencing; binary-sha stamping; output
# dir convention ~/arc-infer-allover/ with a fresh-run guard).
#
# Design of record: results/campaign-allover/PROTOCOL.md. Gate arithmetic:
# scripts/campaign_allover_parse.py (dry-run-validated against the committed
# fep1 / w2e2e / mtpdv campaign logs — results/campaign-allover/dryrun/).
#
# WHAT THIS MEASURES (the exit-anchor decision number):
#   the stock-pinned baseline vs the engine tree with EVERY landed lever ON,
#   in ONE build, quiet-window-only — the number the Phase 2 exit-anchor
#   re-decision (>=2x incumbent ~ 85 t/s class) needs.
#
# ARM MATRIX (PROTOCOL.md §arm-matrix; bench arms = the fa_on/W0-control
# convention "-ngl 99 -fa 1 -p 512 -n 128 -r REPS" -> pp512 + tg128 rows;
# the decision metric is tg128, pp512 recorded secondary):
#   S-*   stock pin     ~/llama.cpp_stockpin @ 0570c9701 build-sycl (the
#                       12-08 quiet baseline tree, 34.87-36.98 t/s band)
#   E0-*  engine tree, runtime knobs OFF (GGML_ROUTER_FUSED=0
#                       GGML_SYCL_TOP_K_MASK=0; F-EP1 stays compiled in —
#                       it has NO runtime knob)
#   E1-*  engine tree, all-on (GGML_ROUTER_FUSED=1 GGML_SYCL_TOP_K_MASK=1;
#                       F-EP1 compile-time; MTP_DV inert on bench — no spec)
#   bench sequence (one quiet window, S/E1 = the task's A-B-A with 2 mirrored
#   passes; E0 interleaved for the same-binary lever split — the mtpdv
#   shared-arm precedent):
#     S-1(anchor), E1-1, S-2, E0-1, E1-2, E0-2, S-3, E1-3
#   legs: legA1 S-vs-E1 (COMPOSITE HEADLINE), legA2 S-vs-E0 (tree-delta +
#   F-EP1, two-build confounded), legA3 E0-vs-E1 (SAME BINARY, zero-confound
#   runtime-lever split).
#   serving legs (campaign_allover_serving_legs.sh, all-on build, bounded-gen
#   protocol stamped, citing results/kernel-mtpdv-impl/ LEG2 -4.4% prior):
#     mtpdv1-* (MTP_DV=1) vs mtpdv0-* (MTP_DV=0) vs nomtp-* (no spec)
#   legs: legB1 MTP_DV fusion prize, legB2 the LEG2 MTP-value question.
#   tok/J on EVERY decode arm (energy2_input pkg rail, 1 Hz, tokens/dpkg_J —
#   the quiet-campaign convention) is folded into every arm here.
#
# WINDOW PROTOCOL (decision-grade; NO degraded-window verdicts):
#   gate loop: sha256-1GB probes; window OPENS after CONSEC_QUIET (2)
#   consecutive probes <= QUIET_HI (6.2 s — the W0-stamped quiet band is
#   5.3-6.2 s; below the floor = quieter, accepted; 6.2-8.0 MARGINAL, >8.0
#   DEGRADED — both void verdicts). Budget WINDOW_BUDGET probes; exhausted
#   without a quiet window -> rc=2 DEFERRED (never a degraded stamp).
#   anchor gate: the first stock arm (S-1) must read tg128 >= ANCHOR_TPS
#   (34.9 — the W0 healthy-class floor, the 12-08 stock-pin quiet band
#   34.87-36.98) IN THE SAME WINDOW; fail -> rc=3 ANCHOR-FAIL, stop
#   (the window is inference-depressed despite quiet sha256 probes — no
#   verdicts; data kept for inspection).
#
# rc SEMANTICS (written to $OUT/rc; $OUT/done touched in ALL cases — the
# watcher polls done):
#   0 = campaign complete, >=1 leg verdict-grade (verdict COMPLETE)
#   1 = preflight fail (trees/binaries/model/GPU/knobs)
#   2 = DEFERRED (no quiet window within budget, or no verdict-grade legs)
#   3 = ANCHOR-FAIL (stock arm < 34.9 t/s in a quiet-probe window)
#   4 = arm failure/timeout abort (partial data; parser still finalizes)
#
# USAGE (host, detached per the repo convention — plain nohup+& hangs ssh):
#   cd ~/arc-infer-allover
#   setsid nohup bash campaign_allover_launch.sh > launch.log 2>&1 </dev/null &
#   # or let the script re-exec itself detached:
#   bash campaign_allover_launch.sh --detach
#   poll:  tail -f ~/arc-infer-allover/campaign.log ; ls ~/arc-infer-allover/{done,rc}
#   env:   OUT=~/arc-infer-allover/run-$(date -u +%Y%m%dT%H%M%SZ) for a fresh
#          dir each run; FORCE=1 to run into a non-empty OUT (escape hatch);
#          SKIP_LEGS="bench|serve" subset; WINDOW_BUDGET/REPS/QUIET_HI/
#          ANCHOR_TPS/ABORT_TPS/ARM_TIMEOUT overrides; GATE_DRYRUN=1 +
#          PROBE_FILE=fake runs the REAL gate loop against a fake probe log
#          (no GPU, no arms — the committed dry-run validation path).
set -uo pipefail   # deliberately NOT -e: a failed arm must not kill the campaign

# --- env knobs (scoped HERE, inside the detached script — the run_baseline
# lesson: a missing export silently falls through to defaults) ---------------
OUT="${OUT:-$HOME/arc-infer-allover}"
TREE="${TREE:-$HOME/llama.cpp_mainline}"
STOCK_TREE="${STOCK_TREE:-$HOME/llama.cpp_stockpin}"
ENGINE_BIN="${ENGINE_BIN:-$TREE/build-sycl/bin}"
STOCK_BIN="${STOCK_BIN:-$STOCK_TREE/build-sycl/bin}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
REPS="${REPS:-3}"
WINDOW_BUDGET="${WINDOW_BUDGET:-30}"        # gate-loop probe budget
WINDOW_PROBE_INTERVAL="${WINDOW_PROBE_INTERVAL:-60}"
QUIET_HI="${QUIET_HI:-6.2}"                 # HARD quiet ceiling (W0 band 5.3-6.2)
QUIET_LO="${QUIET_LO:-5.3}"                 # observed floor (descriptive)
CONSEC_QUIET="${CONSEC_QUIET:-2}"           # S0 pattern: 2 consecutive to open
ANCHOR_TPS="${ANCHOR_TPS:-34.9}"            # W0 healthy-class floor
ABORT_TPS="${ABORT_TPS:-15}"                # fep1-class control floor
ARM_TIMEOUT="${ARM_TIMEOUT:-900}"
SKIP_LEGS="${SKIP_LEGS:-}"                  # e.g. "serve" or "bench"
FORCE="${FORCE:-0}"
GATE_DRYRUN="${GATE_DRYRUN:-0}"
PROBE_FILE="${PROBE_FILE:-}"                # GATE_DRYRUN input (fake probe log)
PORT="${PORT:-8099}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARSE="$SCRIPT_DIR/campaign_allover_parse.py"
SERVE="$SCRIPT_DIR/campaign_allover_serving_legs.sh"

log() { echo "[$(date -u +%FT%TZ)] $*"; }
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }

# --- detach mode -------------------------------------------------------------
if [ "${1:-}" = "--detach" ]; then
  mkdir -p "$OUT"
  setsid nohup bash "$0" --inner > "$OUT/launch.log" 2>&1 < /dev/null &
  echo "detached pid=$! log=$OUT/launch.log markers=$OUT/{done,rc}"
  exit 0
fi
INNER="${1:-}"

# --- fresh-run guard (the skill lesson: never clobber a prior window's
# evidence — a re-run gets a fresh OUT= path; FORCE=1 is the documented
# escape hatch; GATE_DRYRUN writes only to a gate-dryrun-* subdir) ---------
if [ "$GATE_DRYRUN" != 1 ] && [ -d "$OUT" ] && [ -e "$OUT/arm_index.csv" -o -e "$OUT/done" -o -e "$OUT/rc" ] && [ "$FORCE" != 1 ]; then
  echo "REFUSED: $OUT already holds campaign evidence (arm_index.csv/done/rc)." >&2
  echo "Fresh-run guard: re-run with a fresh OUT= (e.g. OUT=\$HOME/arc-infer-allover/run-\$(date -u +%Y%m%dT%H%M%SZ)) or FORCE=1 to overwrite." >&2
  exit 1
fi
mkdir -p "$OUT"

# --- markers helper (done in ALL cases; rc carries the semantics) -------------
finish() { # <rc>
  echo "$1" > "$OUT/rc"
  touch "$OUT/done"
  log "campaign finish rc=$1 (markers: $OUT/rc $OUT/done)"
}

# --- preflight (fail fast; rc=1) ----------------------------------------------
preflight() {
  local fail=0
  # trees: engine tree must carry the all-on lever series (848682f12 = W2 tip
  # on W3 1ca329986 on item-3 324f4e7c2 on F-EP1 3f185857e on engine-op lineage)
  for sha in 848682f12 1ca329986 324f4e7c2 3f185857e; do
    if ! git -C "$TREE" cat-file -e "${sha}^{commit}" 2>/dev/null; then
      log "PREFLIGHT FAIL: engine tree $TREE lacks $sha (the all-on series)"; fail=1
    fi
  done
  # stock pin worktree + finished build (the bisect-step-2 rebuild, 0570c9701)
  git -C "$STOCK_TREE" rev-parse --short HEAD 2>/dev/null | grep -q . \
    || { log "PREFLIGHT FAIL: stock tree $STOCK_TREE missing"; fail=1; }
  for b in "$ENGINE_BIN/llama-bench" "$ENGINE_BIN/llama-server" "$STOCK_BIN/llama-bench" "$STOCK_BIN/llama-server"; do
    [ -x "$b" ] || { log "PREFLIGHT FAIL: missing binary $b"; fail=1; }
  done
  [ -f "$MODEL" ] || { log "PREFLIGHT FAIL: missing model $MODEL"; fail=1; }
  # GPU visible (capture-then-match — the grep -q SIGPIPE false-fail lesson)
  local sl; sl="$(sycl-ls 2>/dev/null)" || true
  case "$sl" in
    *":gpu"*) ;;
    *) log "PREFLIGHT FAIL: no GPU in sycl-ls (wedged?)"; fail=1 ;;
  esac
  # knob presence in the BUILD TREE (the skill lesson: grep objects/sources,
  # NOT just the bench binary — the knob string can live only in a linked lib)
  local bt="$TREE/build-sycl"
  grep -rq "GGML_SYCL_TOP_K_MASK" "$bt" 2>/dev/null || { log "PREFLIGHT FAIL: GGML_SYCL_TOP_K_MASK not in build tree"; fail=1; }
  grep -rq "GGML_SYCL_MTP_DV" "$bt" 2>/dev/null || { log "PREFLIGHT FAIL: GGML_SYCL_MTP_DV not in build tree"; fail=1; }
  grep -rq "GGML_ROUTER_FUSED" "$TREE" 2>/dev/null || { log "PREFLIGHT FAIL: GGML_ROUTER_FUSED not in tree"; fail=1; }
  # energy counters (tok/J rail)
  local e; e="$(ls /sys/class/drm/card*/device/hwmon/*/energy2_input 2>/dev/null | head -1)"
  [ -n "$e" ] && [ -r "$e" ] || log "WARN: no energy2_input — tok/J will be empty"
  return $fail
}

# --- window-gate loop (the quiet-band rule; returns 0=OPEN, 1=DEFERRED) ------
gate_loop() {
  local streak=0 i=0 t ok
  while [ "$i" -lt "$WINDOW_BUDGET" ]; do
    t="$(probe)"
    echo "$(date +%s.%N),campaign-gate-probe,$t" >> "$OUT/probes.csv"
    # invalid/empty probe readings are NOT-quiet (a dry-run file exhausted
    # or a failed probe must never open a window)
    if ! echo "$t" | grep -qE '^[0-9]+\.?[0-9]*$'; then
      log "window-gate probe #$i: INVALID('$t') — treated as not-quiet"
      streak=0
      i=$((i + 1))
      [ "$i" -lt "$WINDOW_BUDGET" ] && sleep "$WINDOW_PROBE_INTERVAL"
      continue
    fi
    ok="$(awk -v t="$t" -v q="$QUIET_HI" 'BEGIN{print (t+0 <= q+0) ? 1 : 0}' 2>/dev/null)"
    [ -n "$ok" ] || ok=0
    if [ "$ok" = 1 ]; then streak=$((streak + 1)); else streak=0; fi
    log "window-gate probe #$i: ${t}s streak=$streak/$CONSEC_QUIET budget=$((WINDOW_BUDGET - i - 1))"
    if [ "$streak" -ge "$CONSEC_QUIET" ]; then
      log "WINDOW OPEN after $streak consecutive quiet probes (last=${t}s <= ${QUIET_HI}s)"
      return 0
    fi
    i=$((i + 1))
    [ "$i" -lt "$WINDOW_BUDGET" ] && sleep "$WINDOW_PROBE_INTERVAL"
  done
  log "DEFERRED: no quiet window (<=${QUIET_HI}s x$CONSEC_QUIET) within budget $WINDOW_BUDGET"
  return 1
}

# --- GATE_DRYRUN: exercise the REAL gate loop above against a fake probe log
# (the committed dry-run validation of the launcher's window-gate logic; no
# GPU, no arms — PROBE_FILE supplies the probe values in order). Runs AFTER
# gate_loop is defined; redirects OUT to a gate-dryrun-* subdir so the real
# campaign dir is never touched.
if [ "$GATE_DRYRUN" = 1 ]; then
  [ -n "$PROBE_FILE" ] || { echo "GATE_DRYRUN needs PROBE_FILE=<fake probe log>" >&2; exit 1; }
  DRYOUT="${OUT}/gate-dryrun-$(basename "$PROBE_FILE" .txt)"
  mkdir -p "$DRYOUT"; : > "$DRYOUT/probes.csv"; echo 0 > "$DRYOUT/probe_n"
  probe() {
    local n; n=$(cat "$DRYOUT/probe_n"); n=$((n + 1)); echo "$n" > "$DRYOUT/probe_n"
    sed -n "${n}p" "$PROBE_FILE"
  }
  OUT="$DRYOUT"
  log "GATE_DRYRUN gate loop vs $PROBE_FILE (budget=$WINDOW_BUDGET consec=$CONSEC_QUIET quiet_hi=$QUIET_HI)"
  if gate_loop; then
    log "GATE_DRYRUN decision: WINDOW OPEN"; echo OPEN > "$DRYOUT/decision"; touch "$DRYOUT/done"; echo 0 > "$DRYOUT/rc"
  else
    log "GATE_DRYRUN decision: DEFERRED"; echo DEFERRED > "$DRYOUT/decision"; touch "$DRYOUT/done"; echo 2 > "$DRYOUT/rc"
  fi
  exit 0
fi

# --- energy sampler (1 Hz; epoch energy1_card energy2_pkg — the fep1/mtpdv
# convention; tok/J = t/s / mean pkg W computed by the parser) -----------------
HWMON="$(dirname "$(ls /sys/class/drm/card*/device/hwmon/*/energy2_input 2>/dev/null | head -1)" 2>/dev/null)" || HWMON=""
POWER_OK=1
{ [ -n "${HWMON:-}" ] && [ -r "$HWMON/energy2_input" ]; } || POWER_OK=0
SAMPLER_PID=""
sampler_start() { # <label>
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

# --- bench arm runner ----------------------------------------------------------
# $1=label $2=side(S|E0|E1) $3=bindir $4=env-string $5=extra-env-assignments
run_bench_arm() {
  local label="$1" side="$2" bindir="$3" envs="$4"
  local logf="$OUT/bench-$label.log" pre post t0 t1 rc tg128 pp512
  pre="$(probe)"
  echo "$(date +%s.%N),$label-pre,$pre" >> "$OUT/probes.csv"
  log "ARM $label ($side) start probe-pre=${pre}s bin=$bindir env=[$envs]"
  sampler_start "$label"
  t0=$(date +%s)
  ( export LD_LIBRARY_PATH="$bindir:${LD_LIBRARY_PATH:-}";
    env $envs timeout "$ARM_TIMEOUT" "$bindir/llama-bench" -m "$MODEL" \
        -r "$REPS" -ngl 99 -fa 1 -p 512 -n 128 ) > "$logf" 2>&1
  rc=$?
  t1=$(date +%s)
  sampler_stop
  post="$(probe)"
  echo "$(date +%s.%N),$label-post,$post" >> "$OUT/probes.csv"
  tg128="$(grep -oE "tg128[^0-9]*[0-9]+\.?[0-9]*" "$logf" | head -1 | grep -oE "[0-9]+\.?[0-9]*$")"
  pp512="$(grep -oE "pp512[^0-9]*[0-9]+\.?[0-9]*" "$logf" | head -1 | grep -oE "[0-9]+\.?[0-9]*$")"
  log "ARM $label done rc=$rc wall_s=$((t1 - t0)) probe-post=${post}s tg128=${tg128:-PARSE-FAIL} pp512=${pp512:-PARSE-FAIL}"
  echo "$label,$side,$rc,$(date -u +%FT%TZ),$pre,$post,$((t1 - t0)),$envs" >> "$OUT/arm_index.csv"
  if [ "$rc" = 124 ]; then
    log "ARM $label TIMED OUT — assuming possible GPU wedge, aborting remaining arms"
    return 2
  fi
  return 0
}

# =========================== main ============================================
if [ "$INNER" != "--inner" ] && [ -n "$INNER" ]; then
  echo "unknown arg: $INNER (want --detach|--inner)" >&2; exit 1
fi

if ! preflight; then
  log "PREFLIGHT FAIL — campaign aborted (rc=1)"; finish 1; exit 1
fi
log "preflight ok"

# --- stack stamping (binary shas BOTH sides, tree pins, model sha, gate cfg) --
pin_e="$(git -C "$TREE" describe --tags 2>/dev/null || echo unknown)"
head_e="$(git -C "$TREE" rev-parse --short HEAD 2>/dev/null || echo unknown)"
br_e="$(git -C "$TREE" branch --show-current 2>/dev/null || echo unknown)"
pin_s="$(git -C "$STOCK_TREE" describe --tags 2>/dev/null || echo unknown)"
head_s="$(git -C "$STOCK_TREE" rev-parse --short HEAD 2>/dev/null || echo unknown)"
cr="$(dpkg-query -W -f='${Version}' libze1 2>/dev/null || echo unknown)"
{
  echo "=== campaign_allover stamp host=$(hostname) date=$(date -u +%FT%TZ)"
  echo "engine_tree=$TREE branch=$br_e head=$head_e pin=$pin_e (must contain 848682f12 W2 / 1ca329986 W3 / 324f4e7c2 item-3 / 3f185857e F-EP1)"
  echo "stock_tree=$STOCK_TREE head=$head_s pin=$pin_s (expect 0570c9701 = the 12-08 quiet-baseline pin b12992-1)"
  echo "model=$MODEL model_sha=$(sha256sum "$MODEL" | cut -c1-16)"
  echo "kernel=$(uname -r) compute-runtime=$cr"
  echo "reps=$REPS bench_args=-ngl 99 -fa 1 -p 512 -n 128 (fa_on/W0-control convention; decision metric tg128, pp512 secondary)"
  echo "gates: abort_tps=$ABORT_TPS quiet_hi=$QUIET_HI quiet_lo=$QUIET_LO consec_quiet=$CONSEC_QUIET anchor_tps=$ANCHOR_TPS window_budget=$WINDOW_BUDGET"
  echo "arm_env: S=(stock, no lever env) E0='GGML_ROUTER_FUSED=0 GGML_SYCL_TOP_K_MASK=0' E1='GGML_ROUTER_FUSED=1 GGML_SYCL_TOP_K_MASK=1'"
  echo "serving request_body: prompt=<fixed 33-word instruction> n_predict=256 temperature=0 seed=1234 cache_prompt=false (the attribution lesson — stamped with every MTP measurement)"
} | tee "$OUT/stack.txt"
sha256sum "$ENGINE_BIN/llama-bench" "$ENGINE_BIN/llama-server" "$ENGINE_BIN/libggml-sycl.so.1.2.0" \
          "$STOCK_BIN/llama-bench" "$STOCK_BIN/llama-server" "$STOCK_BIN/libggml-sycl.so.1.2.0" 2>/dev/null \
  | tee "$OUT/bin_sha256.txt"

echo "label,side,rc,ts_utc,probe_pre_s,probe_post_s,wall_s,env" > "$OUT/arm_index.csv"
# pre-campaign health probe: recorded with the campaign-pre label (the parser
# excludes gate-loop + campaign-pre probes from the campaign-window class —
# they precede the window; the gate loop's own probes carry campaign-gate-probe)
pre_camp="$(probe)"
echo "$(date +%s.%N),campaign-pre,$pre_camp" >> "$OUT/probes.csv"
log "window-probe-pre-campaign: ${pre_camp}s" | tee -a "$OUT/campaign.log"

# --- window gate ----------------------------------------------------------------
if ! gate_loop; then
  log "campaign DEFERRED — no quiet window (rc=2). Data: none recorded (gate never opened)."
  echo "DEFERRED: no quiet window within budget $WINDOW_BUDGET (never a degraded stamp)" > "$OUT/DEFERRED.txt"
  # finalize BEFORE the done-marker (no watcher race on verdict.json)
  python3 "$PARSE" --out "$OUT" 2>/dev/null | tee -a "$OUT/verdict.txt" || true
  finish 2
  exit 2
fi
echo "$(date +%s.%N),campaign-open,$QUIET_HI" >> "$OUT/probes.csv"

# --- leg A: bench arms -----------------------------------------------------------
# SKIP_LEGS lists legs to SKIP (default: run both)
want_serve() { case ",$SKIP_LEGS," in *",serve,"*) return 1 ;; *) return 0 ;; esac; }
want_bench() { case ",$SKIP_LEGS," in *",bench,"*) return 1 ;; *) return 0 ;; esac; }

ABORTED=0
if want_bench; then
  # S-1 = the window anchor (run + gated BEFORE the rest — a failed anchor
  # voids the window: rc=3, no verdicts)
  run_bench_arm S-1 S "$STOCK_BIN" "" || ABORTED=1
  if [ "$ABORTED" = 0 ]; then
    tg1="$(grep -oE "tg128[^0-9]*[0-9]+\.?[0-9]*" "$OUT/bench-S-1.log" | head -1 | grep -oE "[0-9]+\.?[0-9]*$")"
    ok="$(awk -v t="${tg1:-0}" -v a="$ANCHOR_TPS" 'BEGIN{print (t+0 >= a+0) ? 1 : 0}')"
    if [ "$ok" != 1 ]; then
      log "ANCHOR-FAIL: S-1 tg128=${tg1:-PARSE-FAIL} < $ANCHOR_TPS — window inference-depressed despite quiet probes; no verdicts (rc=3)"
      echo "ANCHOR-FAIL: stock arm ${tg1:-PARSE-FAIL} < $ANCHOR_TPS" > "$OUT/DEFERRED.txt"
      python3 "$PARSE" --out "$OUT" 2>/dev/null | tee -a "$OUT/verdict.txt" || true
      finish 3
      exit 3
    fi
    log "ANCHOR-OK: S-1 tg128=${tg1} >= $ANCHOR_TPS — window healthy-class confirmed"
  fi
  # remaining bench arms (sequence per PROTOCOL.md §arm-matrix)
  for spec in "E1-1:E1:$ENGINE_BIN:GGML_ROUTER_FUSED=1 GGML_SYCL_TOP_K_MASK=1" \
              "S-2:S:$STOCK_BIN:" \
              "E0-1:E0:$ENGINE_BIN:GGML_ROUTER_FUSED=0 GGML_SYCL_TOP_K_MASK=0" \
              "E1-2:E1:$ENGINE_BIN:GGML_ROUTER_FUSED=1 GGML_SYCL_TOP_K_MASK=1" \
              "E0-2:E0:$ENGINE_BIN:GGML_ROUTER_FUSED=0 GGML_SYCL_TOP_K_MASK=0" \
              "S-3:S:$STOCK_BIN:" \
              "E1-3:E1:$ENGINE_BIN:GGML_ROUTER_FUSED=1 GGML_SYCL_TOP_K_MASK=1"; do
    [ "$ABORTED" = 1 ] && break
    IFS=: read -r lab side bindir envs <<< "$spec"
    run_bench_arm "$lab" "$side" "$bindir" "$envs" || ABORTED=1
  done
fi

# --- leg B: serving legs (all-on build; separate script, shared OUT) ------------
SERVE_RC=0
if want_serve; then
  if [ ! -f "$SERVE" ]; then
    log "WARN: serving-legs script missing ($SERVE) — leg B skipped"
  else
    log "serving legs: $SERVE (OUT=$OUT PORT=$PORT REPS=$REPS)"
    OUT="$OUT" PORT="$PORT" REPS="$REPS" BIN="$ENGINE_BIN" MODEL="$MODEL" \
      TREE="$TREE" ARM_TIMEOUT="$ARM_TIMEOUT" bash "$SERVE" || SERVE_RC=$?
    [ "$SERVE_RC" != 0 ] && { log "serving legs rc=$SERVE_RC (partial data kept)"; }
  fi
fi

# --- finalize: parser gates -> verdict.json + verdict.txt ------------------------
post_camp="$(probe)"
echo "$(date +%s.%N),campaign-post,$post_camp" >> "$OUT/probes.csv"
log "window-probe-post-campaign: ${post_camp}s" | tee -a "$OUT/campaign.log"
if [ "$ABORTED" = 1 ] || [ "$SERVE_RC" != 0 ]; then
  RC=4
elif python3 "$PARSE" --out "$OUT" --json-out "$OUT/verdict.json" 2>&1 \
        | tee "$OUT/verdict.txt"; then
  v=$(python3 -c "import json;print(json.load(open('$OUT/verdict.json'))['verdict'])" 2>/dev/null)
  if [ "$v" = COMPLETE ]; then RC=0; else RC=2; fi
else
  RC=4
fi
finish "$RC"
if [ "$RC" = 0 ]; then
  log "campaign COMPLETE — verdict.json in $OUT (decision_class per PROTOCOL.md §decision-rules)"
elif [ "$RC" = 2 ]; then
  log "campaign DEFERRED — no verdict-grade leg (never a degraded stamp); re-gate in the next quiet window"
fi
exit "$RC"
