#!/usr/bin/env bash
# campaign_allover_serving_legs.sh — leg B of the ALL-ON composite campaign:
# MTP-on serving arms on the ALL-ON build (engine tree, every landed lever on:
# GGML_ROUTER_FUSED=1 + GGML_SYCL_TOP_K_MASK=1 + F-EP1 compile-time), with the
# bounded-generation protocol stamped and the request body stamped on every
# measurement (the attribution lesson: temp/seed/cache_prompt/n_predict are
# experimental variables — results/kernel-mtpdv-impl/ + measured-facts.md).
#
# Pattern of record: scripts/mtp_dv_impl_e2e.sh (server-based bounded gens,
# mirrored passes, explicit-PID stop — never pkill, acceptance capture from
# the server log, energy2 pkg-rail sampler for tok/J, sha256-1GB probes
# pre/post per arm into the shared probes.csv the parser reads).
#
# WHY SERVER-BASED (mtpdv WI-0 census finding, recorded): the fused
# draft-verify kernel fires on B>1 verify batches, which exist only under MTP
# speculation — and this tree's llama-bench carries NO spec args. The server
# IS the verify-batch producer. MTP_DV is therefore INERT on the bench legs
# (leg A) and measured HERE only.
#
# ARMS (mirrored passes, mtpdv discipline):
#   pass 1: mtpdv1-1, mtpdv0-1, nomtp-1
#   pass 2: mtpdv0-2, mtpdv1-2, nomtp-2      (mirror of pass 1)
#   mtpdvN = MTP-on (--spec-type draft-mtp --spec-draft-n-max 2) with
#            GGML_SYCL_MTP_DV=N (1 = the fused draft-verify kernel — the
#            all-on posture; 0 = the stock grouped path, the same-binary G6
#            control). nomtp = no spec flags (the MTP-value control).
# LEGS (computed by campaign_allover_parse.py from the shared arm_index.csv):
#   legB1 = mtpdv1 vs mtpdv0   (the fusion prize on the composite build;
#            prior: results/kernel-mtpdv-impl/ leg1 +4.1% verdict-grade)
#   legB2 = mtpdv1 vs nomtp    (the LEG2 MTP-value question — the open product
#            question; prior: results/kernel-mtpdv-impl/ leg2 -4.4%
#            VERDICT-GRADE, protocol-specific: fixed 33-word instruction,
#            n_predict=256, temp0/seed1234, cache_prompt=false, REPS=3.
#            THIS leg re-asks the question on the ALL-ON build with the
#            bounded-gen protocol stamped below; the prior is the comparison
#            anchor, not a substitute for this measurement.)
# Per arm: REPS bounded generations, request body STAMPED:
#   prompt=<fixed 33-word instruction> n_predict=256 temperature=0 seed=1234
#   cache_prompt=false
# (identical body to the mtpdv e2e — legB2 is directly comparable to the
# -4.4% prior BY CONSTRUCTION; any body change would break that comparability,
# so the body is fixed and stamped, never tuned per arm.)
#
# Env: OUT (shared campaign dir; defaults to ~/arc-infer-allover), BIN
# (all-on build bin dir), MODEL, REPS (3), N_PREDICT (256), PORT (8099),
#      ARM_TIMEOUT (900), GEN_TIMEOUT (300), ARMS (comma list, re-run filter —
#      appends to arm_index.csv instead of truncating, mtpdv pattern).
# Markers: appends $OUT/done-served + rc to serving.log tail; the launcher's
# finalize step (parser) runs after this script returns.
set -uo pipefail
W="${OUT:-$HOME/arc-infer-allover}"
BIN="${BIN:-$HOME/llama.cpp_mainline/build-sycl/bin}"
TREE="${TREE:-$HOME/llama.cpp_mainline}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
REPS="${REPS:-3}"
N_PREDICT="${N_PREDICT:-256}"
PORT="${PORT:-8099}"
ARM_TIMEOUT="${ARM_TIMEOUT:-900}"
GEN_TIMEOUT="${GEN_TIMEOUT:-300}"
OUT="$W"
mkdir -p "$OUT"
PROMPT="Explain in detail how speculative decoding works in LLM inference servers, including draft models, verification, and acceptance. Be thorough and use examples."
# all-on lever env (the composite build's standing config — stamped per arm)
ALLOVER_ENV="GGML_ROUTER_FUSED=1 GGML_SYCL_TOP_K_MASK=1"

# arm_index.csv header if running standalone (the launcher creates it too)
if [ ! -f "$OUT/arm_index.csv" ]; then
  echo "label,side,rc,ts_utc,probe_pre_s,probe_post_s,wall_s,env" > "$OUT/arm_index.csv"
fi
if [ -n "${ARMS:-}" ] && [ -s "$OUT/arm_index.csv" ]; then
  echo "# serving re-run appended $(date -u +%FT%TZ) ARMS=$ARMS" >> "$OUT/arm_index.csv"
else
  # full-run: drop any prior serving rows, keep bench rows (header + S/E rows)
  # (the `|| true` guards the pipefail edge: grep exits 1 when every data row
  #  is a serving row and nothing is emitted)
  head -1 "$OUT/arm_index.csv" > "$OUT/arm_index.csv.tmp"
  { grep -v -E '^(mtpdv[01]|nomtp)-' "$OUT/arm_index.csv" | tail -n +2 || true; } >> "$OUT/arm_index.csv.tmp"
  mv "$OUT/arm_index.csv.tmp" "$OUT/arm_index.csv"
fi

probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
log() { echo "[$(date -u +%FT%TZ)] $*"; }

HWMON="$(dirname "$(ls /sys/class/drm/card*/device/hwmon/*/energy2_input 2>/dev/null | head -1)" 2>/dev/null)" || HWMON=""
POWER_OK=1
{ [ -n "${HWMON:-}" ] && [ -r "$HWMON/energy2_input" ]; } || POWER_OK=0

# oneAPI setvars with the nounset guard (run_baseline.sh:41-45 convention)
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
ONEAPI_LD="${LD_LIBRARY_PATH:-}"

# --- stamps (binary shas + request body + prior citation) ---------------------
{
  echo "=== campaign_allover serving-legs stamp date=$(date -u +%FT%TZ)"
  echo "tree=$(git -C "$TREE" rev-parse --short HEAD 2>/dev/null) branch=$(git -C "$TREE" branch --show-current 2>/dev/null)"
  echo "model_sha=$(sha256sum "$MODEL" 2>/dev/null | cut -c1-16)"
  echo "server_sha=$(sha256sum "$BIN/llama-server" 2>/dev/null | cut -c1-16) lib_sha=$(sha256sum "$BIN/libggml-sycl.so.1.2.0" 2>/dev/null | cut -c1-16)"
  echo "allover_env=$ALLOVER_ENV (per-arm adds GGML_SYCL_MTP_DV=0/1)"
  echo "request_body: prompt=<fixed 33-word instruction> n_predict=$N_PREDICT temperature=0 seed=1234 cache_prompt=false"
  echo "server_config: --jinja -ngl 99 --ctx-size 4096 -fa on --cache-type-k f16 --cache-type-v f16 -np 1 (+ --spec-type draft-mtp --spec-draft-n-max 2 on MTP arms)"
  echo "prior_citation: results/kernel-mtpdv-impl/README.md — leg1 +4.1% / leg2 -4.4% VERDICT-GRADE (the comparison anchor for legB1/legB2)"
  echo "reps_per_arm=$REPS power=$POWER_OK ($HWMON)"
} | tee -a "$OUT/stack.txt"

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

wait_health() { # <port> <pidfile> <timeout_s>
  local port=$1 pidf=$2 t=${3:-420} i=0
  while [ "$i" -lt "$t" ]; do
    if curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$port/health" 2>/dev/null | grep -q 200; then
      return 0
    fi
    local pid; pid="$(cat "$pidf" 2>/dev/null)"
    if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then return 1; fi
    sleep 2; i=$((i + 2))
  done
  return 1
}

stop_pid() { # <pidfile> — explicit-PID kill, never pkill (the safety-hook lesson)
  local pid; pid="$(cat "$1" 2>/dev/null)"
  [ -n "$pid" ] || return 0
  kill "$pid" 2>/dev/null || true
  for _ in $(seq 1 10); do kill -0 "$pid" 2>/dev/null || return 0; sleep 1; done
  kill -9 "$pid" 2>/dev/null || true
}

record_probe() { # <label> <phase> — appends to the shared probes.csv (parser-readable)
  local t; t="$(probe)"
  echo "$(date +%s.%N),$1-$2,$t" >> "$OUT/probes.csv"
  echo "$t"
}

run_serving_arm() { # <label> <config: mtpdv1|mtpdv0|nomtp>
  local label="$1" config="$2"
  local slog="$OUT/server-$label.log" pidf="$OUT/$label.pid"
  local spec_flags="" dv_env="1"
  case "$config" in
    mtpdv1) spec_flags="--spec-type draft-mtp --spec-draft-n-max 2"; dv_env="1" ;;
    mtpdv0) spec_flags="--spec-type draft-mtp --spec-draft-n-max 2"; dv_env="0" ;;
    nomtp)  dv_env="1" ;;   # inert without spec — kept uniform, stamped
    *) log "bad config $config"; return 2 ;;
  esac
  local side; case "$config" in mtpdv1) side=M1 ;; mtpdv0) side=M0 ;; nomtp) side=MN ;; esac
  local envs="$ALLOVER_ENV GGML_SYCL_MTP_DV=$dv_env"
  local pre; pre="$(record_probe "$label" pre)"
  log "ARM $label ($config) start probe-pre=${pre}s env=[$envs]"
  sampler_start "$label"
  local t0 t1
  t0=$(date +%s)
  ( export LD_LIBRARY_PATH="$BIN:$ONEAPI_LD"
    cd "$TREE" && env $envs \
      setsid nohup "$BIN/llama-server" -m "$MODEL" --jinja -ngl 99 \
        --ctx-size 4096 --host 127.0.0.1 --port "$PORT" -fa on \
        --cache-type-k f16 --cache-type-v f16 -np 1 \
        $spec_flags > "$slog" 2>&1 < /dev/null & \
      echo $! > "$pidf.raw" )
  # resolve the real PID (setsid fork ambiguity — the mtpdv/census pattern)
  local raw rp; raw="$(cat "$pidf.raw" 2>/dev/null)"; rp=""
  if [ -n "$raw" ] && tr '\0' ' ' < "/proc/$raw/cmdline" 2>/dev/null | grep -q llama-server; then
    rp="$raw"
  else
    rp="$(ps -eo pid=,args= | grep "[l]lama-server" | grep -F "$(basename "$MODEL")" | awk '{print $1}' | head -1)"
  fi
  [ -n "$rp" ] || { log "ARM $label: PID resolve FAIL"; echo "$label,$side,1,$(date -u +%FT%TZ),$pre,-,$(( $(date +%s) - t0 )),$envs" >> "$OUT/arm_index.csv"; return 1; }
  echo "$rp" > "$pidf"; rm -f "$pidf.raw"
  if ! wait_health "$PORT" "$pidf" 420; then
    log "ARM $label: health FAIL"; tail -5 "$slog"
    stop_pid "$pidf"; sampler_stop
    echo "$label,$side,1,$(date -u +%FT%TZ),$pre,-,$(( $(date +%s) - t0 )),$envs" >> "$OUT/arm_index.csv"
    return 1
  fi
  local rep rc_last=0
  for rep in $(seq 1 "$REPS"); do
    curl -s --max-time "$GEN_TIMEOUT" -H 'Content-Type: application/json' \
      -d "{\"prompt\":\"$PROMPT\",\"n_predict\":$N_PREDICT,\"temperature\":0,\"seed\":1234,\"cache_prompt\":false}" \
      "http://127.0.0.1:$PORT/completion" -o "$OUT/gen-$label-$rep.json"
    rc_last=$?
  done
  t1=$(date +%s)
  stop_pid "$pidf"
  sampler_stop
  local post; post="$(record_probe "$label" post)"
  log "ARM $label done rc_last=$rc_last wall_s=$((t1 - t0)) probe-post=${post}s"
  echo "$label,$side,$rc_last,$(date -u +%FT%TZ),$pre,$post,$((t1 - t0)),$envs" >> "$OUT/arm_index.csv"
  return "$rc_last"
}

run_if() { # <label> <config> — ARMS filter (re-run without re-running the campaign)
  local want="${ARMS:-}"
  [ -n "$want" ] || { run_serving_arm "$1" "$2"; return; }
  case ",$want," in *",$1,"*) run_serving_arm "$1" "$2" ;; esac
}

pre_srv="$(record_probe serving pre)"
log "window-probe-pre-serving: ${pre_srv}s"
RC=0
run_if mtpdv1-1 mtpdv1 || RC=$?
run_if mtpdv0-1 mtpdv0 || RC=$?
run_if nomtp-1  nomtp  || RC=$?
run_if mtpdv0-2 mtpdv0 || RC=$?
run_if mtpdv1-2 mtpdv1 || RC=$?
run_if nomtp-2  nomtp  || RC=$?
post_srv="$(record_probe serving post)"
log "window-probe-post-serving: ${post_srv}s"
log "serving legs done rc=$RC (acceptance + V-D captured by the parser from server-*.log / gen-*.json)"
echo "$RC" > "$OUT/served.rc"
touch "$OUT/done-served"
exit "$RC"
