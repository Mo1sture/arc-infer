#!/usr/bin/env bash
# serving_dev.sh — one-command development entry for the arc-infer serving
# layer (Phase 2 item #3; design of record: docs/SERVING.md).
#
# The serving launch surface is DATA, not shell: profiles under
# scripts/data/serving_profiles/*.yaml are the source of truth; this script
# and scripts/serving_config.py construct/validate/launch from them. The
# verified engine-slice launcher (scripts/engine_slice.sh, engine-slice
# workstream) stays untouched — slice-parity.yaml is the regression anchor
# that ties the two together (test-asserted, off-host).
#
# Usage:
#   ./serving_dev.sh validate [profile]   validate all (or one) profile(s):
#                                         strict schema + policy rules
#   ./serving_dev.sh --print-cmd          dry-run: construct the serving-dev
#                                         launch plan + env policy and exit
#                                         (works OFF-host; used by the test
#                                         suite and for review diffs)
#   ./serving_dev.sh serve [profile]      launch the server in background
#                                         (HOST: preflight + setsid nohup +
#                                         /health wait + MTP warmup-lead
#                                         generation; prints cmd+stamp)
#   ./serving_dev.sh smoke [profile]      serve -> bounded non-streaming +
#                                         streaming check via eval_harness.py
#                                         -> stop
#   ./serving_dev.sh stop                 stop the server started by this
#                                         script (explicit PID kill — never pkill)
#   ./serving_dev.sh handoff              print the host-validation handoff
#                                         protocol (exact bounded commands for
#                                         the parent / follow-up child to run
#                                         when the GPU frees; docs/SERVING.md §9)
#   ./serving_dev.sh test                 run the local test suite
#                                         (scripts/test_serving_config.py)
#
# Env knobs (all optional):
#   PROFILE  default serving-dev (a profile name or a path to a YAML profile)
#   BIN      default ~/llama.cpp_mainline/build-sycl/bin
#   PORT     override the profile's server.port (dry-run/serve)
#   CTX      override the profile's server.ctx_size
#   OUT_DIR  default ~/arc-infer-serving (pid/log/warmup files)
#   NO_SETVARS=1  skip oneAPI setvars sourcing (off-host dry runs / tests)
set -uo pipefail   # deliberately NOT -e; explicit rc handling (engine_slice.sh convention)

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$HERE")"

PROFILE="${PROFILE:-serving-dev}"
BIN="${BIN:-$HOME/llama.cpp_mainline/build-sycl/bin}"
OUT_DIR="${OUT_DIR:-$HOME/arc-infer-serving}"
PORT="${PORT:-}"
CTX="${CTX:-}"
PID_FILE="$OUT_DIR/server.pid"
LOG_FILE="$OUT_DIR/server.log"

CFG="$HERE/serving_config.py"
HARNESS="$HERE/eval_harness.py"

resolve_profile() { # -> path or name understood by serving_config.py
  local p="$1"
  [ -f "$p" ] && { echo "$p"; return; }
  [ -f "$HERE/data/serving_profiles/$p.yaml" ] && { echo "$HERE/data/serving_profiles/$p.yaml"; return; }
  echo "$p"
}

profile_path() { resolve_profile "$PROFILE"; }

# Build argv NUL-separated from the config manager (single source of truth).
build_argv() { # <profile-path> [extra env overrides ignored here]
  local prof="$1"
  python3 "$CFG" build "$prof" --nul
}

plan_json() {
  python3 "$CFG" build "$1" --json
}

stamp() {
  local pin cr lz
  pin="$(git -C "${TREE:-$HOME/llama.cpp_mainline}" describe --tags 2>/dev/null || echo unknown)"
  cr="$(dpkg-query -W -f='${Version}' libze-intel-gpu1 2>/dev/null || echo unknown)"
  lz="$(dpkg-query -W -f='${Version}' libze1 2>/dev/null || echo unknown)"
  echo "stack: backend=sycl llama.cpp=$pin compute-runtime=$cr level-zero=$lz kernel=$(uname -r) host=$(hostname) date=$(date -u +%FT%TZ) config=[profile=$(basename "$1" .yaml) serving-dev-launch]"
}

print_cmd() {
  local prof; prof="$(profile_path)"
  echo "# serving launch plan (profile=$PROFILE; docs/SERVING.md §4):"
  python3 "$CFG" build "$prof" || { echo "PLAN CONSTRUCTION FAILED" >&2; return 1; }
  echo
  # env policy lines (shell-exportable)
  python3 - "$CFG" "$prof" <<'EOF'
import json, subprocess, sys
cfg, prof = sys.argv[1], sys.argv[2]
plan = json.loads(subprocess.run(
    [sys.executable, cfg, "build", prof, "--json"],
    capture_output=True, text=True, check=True).stdout)
for k in sorted(plan["env"]):
    print("export %s=%s  # status=%s" % (k, plan["env"][k],
                                          plan["env_status"].get(k, "?")))
EOF
  echo
  stamp "$prof"
}

# --- setvars (guarded: oneAPI setvars.sh trips nounset — run_baseline.sh:41-45)
maybe_setvars() {
  [ "${NO_SETVARS:-0}" = 1 ] && return 0
  [ -r /opt/intel/oneapi/setvars.sh ] || { echo "WARN: setvars.sh not found (off-host?)" >&2; return 0; }
  set +u
  # shellcheck disable=SC1091
  source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
  set -u
}

# GPU preflight: capture-then-match, NOT `cmd | grep -q` (SIGPIPE false-fail,
# run_baseline.sh:59-63 lesson — same guard as engine_slice.sh).
preflight() {
  local sl
  sl="$(sycl-ls 2>/dev/null)" || sl=""
  case "$sl" in
    *":gpu"*) ;;
    *) echo "PREFLIGHT FAIL: no GPU in sycl-ls (wedged? or off-host — use --print-cmd)" >&2
       return 1 ;;
  esac
  [ -x "$BIN/llama-server" ] || { echo "PREFLIGHT FAIL: $BIN/llama-server not executable" >&2; return 1; }
  return 0
}

wait_health() { # <url> <timeout_s>
  local url="$1" t="${2:-600}" i=0 code body
  while [ "$i" -lt "$t" ]; do
    code="$(curl -s -o /tmp/_sd_body -w '%{http_code}' --max-time 3 "$url/health" 2>/dev/null)" || code=000
    body="$(cat /tmp/_sd_body 2>/dev/null)"
    if [ "$code" = 200 ] || printf '%s' "$body" | grep -qi ok; then
      rm -f /tmp/_sd_body
      return 0
    fi
    if [ -f "$PID_FILE" ] && ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "server process died during startup; last log lines:" >&2
      tail -8 "$LOG_FILE" >&2
      rm -f /tmp/_sd_body
      return 1
    fi
    sleep 2; i=$((i+2))
  done
  echo "server not healthy within ${t}s" >&2
  tail -8 "$LOG_FILE" >&2
  rm -f /tmp/_sd_body
  return 1
}

server_url() {
  local prof="$1" port
  port="$(python3 - "$prof" <<'EOF'
import sys, yaml
p = yaml.safe_load(open(sys.argv[1]))
print(p["server"]["port"])
EOF
)"
  echo "http://127.0.0.1:${PORT:-$port}"
}

# Apply the profile's env policy to THIS shell before launch. Precedence:
# a knob already set in the caller's environment WINS (that is how the
# graph-env A/B control arm runs: `GGML_SYCL_ENABLE_GRAPH=0 serving_dev.sh
# serve`); otherwise the plan's value is exported. Deviations are reported,
# never silent (the status field tracks who validated the knob — §7).
export_env_policy() { # <profile-path>
  local knob val status
  while IFS=$'\t' read -r knob val status; do
    [ -z "$knob" ] && continue
    if [ -n "${!knob+set}" ]; then
      local cur="${!knob}"
      if [ "$cur" != "$val" ]; then
        echo "env: $knob overridden by caller ($cur != plan $val) — honoring caller (A/B arm?)"
      else
        echo "env: $knob=$val (already set by caller; matches plan)"
      fi
    else
      export "$knob=$val"
      echo "env: exported $knob=$val (status=$status)"
    fi
  done < <(python3 - "$CFG" "$1" <<'EOF'
import json, subprocess, sys
cfg, prof = sys.argv[1], sys.argv[2]
plan = json.loads(subprocess.run(
    [sys.executable, cfg, "build", prof, "--json"],
    capture_output=True, text=True, check=True).stdout)
for k in sorted(plan["env"]):
    print("%s\t%s\t%s" % (k, plan["env"][k], plan["env_status"].get(k, "?")))
EOF
)
}

slot_save_dir() {
  python3 - "$1" <<'EOF'
import os, sys, yaml
p = yaml.safe_load(open(sys.argv[1]))
v = (p.get("server") or {}).get("slot_save_path")
print(os.path.expanduser(v) if v else "")
EOF
}

# MTP warmup-lead generation (throwaway; attribution record §Implications 1 —
# the within-session rising trend (E3) is a mitigation LEAD, unverified).
warmup_lead() { # <url> <profile-path>
  local url="$1" prof="$2"
  local spec
  spec="$(python3 - "$prof" <<'EOF'
import json, sys, yaml
p = yaml.safe_load(open(sys.argv[1]))
ml = (p.get("warmup") or {}).get("mtp_lead") or {}
sp = p.get("speculative") or {}
if not (ml.get("enabled") and sp.get("enabled")):
    print("")
else:
    print(json.dumps({"prompt": ml.get("prompt", "Warmup."),
                      "n_predict": int(ml.get("n_predict", 32)),
                      "temperature": 0, "seed": 1234,
                      "cache_prompt": False, "stream": False}))
EOF
)"
  [ -z "$spec" ] && { echo "warmup: skipped (MTP off or lead disabled)"; return 0; }
  echo "warmup: firing throwaway lead generation (MTP draft-path warmup)…"
  mkdir -p "$OUT_DIR"
  local out
  # Whole pipeline INSIDE $(): an assignment left of a pipe runs in a
  # subshell, so `out="$(curl …)" | python3 …` leaves the PARENT's out
  # unset — under set -u the next `echo "$out"` kills the script (observed
  # 2026-12-09 quiet campaign: every serve died here AFTER READY, orphaning
  # the server; S3/S4 stages lost). The python filter receives curl's body
  # through the pipe in this form; out gets the filter's one-line summary.
  out="$(curl -s --max-time 120 -X POST "$url/completion" \
        -H 'Content-Type: application/json' -d "$spec" 2>/dev/null \
        | python3 -c 'import json,sys
try:
    d = json.load(sys.stdin)
    t = d.get("timings") or {}
    print("warmup: done predicted_n=%s predicted_ms=%s" % (t.get("predicted_n"), t.get("predicted_ms")))
except Exception as e:
    print("warmup: response unparseable (%s) — lead fired, result discarded" % e)')"
  echo "$out"
  echo "$out" >> "$OUT_DIR/warmup.log"
  return 0
}

do_serve() {
  local prof; prof="$(profile_path)"
  mkdir -p "$OUT_DIR"
  maybe_setvars
  preflight || return 1

  # validate first — a bad profile must not reach the GPU
  python3 "$CFG" validate "$prof" || { echo "profile validation failed" >&2; return 1; }

  local -a argv
  # NUL-split into an array via process substitution — NOT via a variable:
  # bash command substitution truncates at the first NUL byte.
  mapfile -d '' -t argv < <(build_argv "$prof") || { echo "argv construction failed" >&2; return 1; }
  [ "${#argv[@]}" -gt 0 ] || { echo "argv construction produced no arguments" >&2; return 1; }

  # PORT/CTX overrides (dry-run + serve parity)
  local i
  if [ -n "$PORT" ]; then
    for ((i=0; i<${#argv[@]}; i++)); do
      if [ "${argv[$i]}" = "--port" ]; then argv[$((i+1))]=$PORT; fi
    done
  fi
  if [ -n "$CTX" ]; then
    for ((i=0; i<${#argv[@]}; i++)); do
      if [ "${argv[$i]}" = "--ctx-size" ]; then argv[$((i+1))]=$CTX; fi
    done
  fi

  # SSD state tier: the server requires the slot-save dir to EXIST at startup
  # (common/arg.cpp:3687-3692 fs_is_directory check) — create it here.
  local ssd; ssd="$(slot_save_dir "$prof")"
  [ -n "$ssd" ] && mkdir -p "$ssd"

  # env policy (graph-capture knob etc.) — caller-set values win (A/B arms)
  export_env_policy "$prof"

  print_cmd
  local url; url="$(server_url "$prof")"
  echo "log: $LOG_FILE  pid-file: $PID_FILE"
  ( cd "$OUT_DIR"
    setsid nohup "$BIN/llama-server" "${argv[@]}" > "$LOG_FILE" 2>&1 < /dev/null &
    echo $! > "$PID_FILE.raw" )
  # Resolve the REAL server PID (setsid may or may not fork; engine_slice.sh
  # pattern — explicit-PID discipline: never pkill). Fallback scan matches the
  # profile's model path in the process args.
  local raw rp mpath
  mpath="$(python3 - "$prof" <<'EOF'
import os, sys, yaml
p = yaml.safe_load(open(sys.argv[1]))
print(os.path.expanduser(p["model"]["path"]))
EOF
)"
  raw="$(cat "$PID_FILE.raw" 2>/dev/null)"
  rp=""
  if [ -n "$raw" ] && tr '\0' ' ' < "/proc/$raw/cmdline" 2>/dev/null | grep -q llama-server; then
    rp="$raw"
  else
    rp="$(ps -eo pid=,args= | grep "[l]lama-server" | grep -F "$mpath" | awk '{print $1}' | head -1)"
  fi
  [ -n "$rp" ] || { echo "could not resolve server PID after launch" >&2; return 1; }
  echo "$rp" > "$PID_FILE"
  rm -f "$PID_FILE.raw"
  echo "launched pid=$rp — waiting for /health (bounded 600s)…"
  wait_health "$url" 600 || { stop_server; return 1; }
  echo "READY: $url (pid $rp)"
  warmup_lead "$url" "$prof"
}

stop_server() {
  [ -f "$PID_FILE" ] || { echo "no pid file — nothing to stop"; return 0; }
  local pid
  pid="$(cat "$PID_FILE")"
  if kill -0 "$pid" 2>/dev/null; then
    echo "stopping pid=$pid (explicit kill — never pkill)"
    kill -INT "$pid" 2>/dev/null || true
    local i=0
    while [ "$i" -lt 30 ] && kill -0 "$pid" 2>/dev/null; do sleep 1; i=$((i+1)); done
    if kill -0 "$pid" 2>/dev/null; then
      echo "still alive after 30s — TERM"
      kill -TERM "$pid" 2>/dev/null || true
      sleep 3
    fi
    kill -0 "$pid" 2>/dev/null && { echo "WARN: pid $pid survived TERM"; }
  else
    echo "pid=$pid not running"
  fi
  rm -f "$PID_FILE"
}

do_smoke() {
  do_serve || return 1
  local rc=0
  local prof; prof="$(profile_path)"
  local url; url="$(server_url "$prof")"
  echo; echo "== smoke: bounded non-streaming + one streaming request (eval_harness.py) =="
  python3 "$HARNESS" smoke --url "$url" \
      --n-predict 32 --timeout 300 \
      --out "$OUT_DIR/smoke_$(date -u +%Y%m%dT%H%M%SZ).json" || rc=1
  stop_server
  return $rc
}

do_validate() {
  local target="${1:-}"
  local rc=0
  if [ -n "$target" ]; then
    python3 "$CFG" validate "$(resolve_profile "$target")" || rc=1
  else
    local f
    for f in "$HERE"/data/serving_profiles/*.yaml; do
      echo "-- validate: $(basename "$f")"
      python3 "$CFG" validate "$f" || rc=1
    done
  fi
  return $rc
}

do_handoff() {
  cat <<'EOF'
# Host-validation handoff protocol — serving layer (Phase 2 item #3)
# =================================================================
# Status: the serving-config manager + profiles are OFF-HOST TESTED
# (scripts/test_serving_config.py). Everything below requires the B50 host
# (ubuntuai@gpu-host) and a GPU-exclusive window; run from the repo root
# on the host (deploy scripts/ + scripts/data/ first, or run in place if the
# repo is present). docs/SERVING.md §9 is the doc of record; this is the
# executable form. Window discipline applies: health-probe before/after
# (sha256 1GB ~6s quiet vs 9-16s contended, docs/HOST.md), stamp every run.

# 0. health probe (before) — sha_probe pattern from scripts/mtp_ab_probe.sh:28-33
#    (quiet ~5-6 s vs contended 9-16 s; docs/HOST.md discipline)
dd if=/dev/zero of=/dev/shm/t1g bs=1M count=1024 2>/dev/null
{ /usr/bin/time -f "%e %U %S" sha256sum /dev/shm/t1g; } 2>&1 >/dev/null
rm -f /dev/shm/t1g

# 1. dry-run parity (off-host OK; on host it stamps the config of record)
./scripts/serving_dev.sh validate
./scripts/serving_dev.sh --print-cmd          # review the constructed command + env policy

# 2. serve + smoke (bounded; ~2-4 min including model load)
./scripts/serving_dev.sh serve                # waits /health, fires the MTP warmup lead
./scripts/eval_harness.py smoke --url http://127.0.0.1:8120 --n-predict 32 \
    --out /tmp/serving_smoke.json --md /tmp/serving_smoke.md

# 3. determinism (the serving stability requirement, ENGINE-SLICE §5.1 pattern)
./scripts/eval_harness.py determinism --url http://127.0.0.1:8120 \
    --repeats 3 --n-predict 64 --out /tmp/serving_det.json --md /tmp/serving_det.md

# 4. streaming check (SSE deltas; the smoke step covers stream:true — confirm
#    token deltas print and [DONE] arrives)
./scripts/serving_dev.sh stop

# 5. graph-env A/B (serving-side validation of GGML_SYCL_ENABLE_GRAPH — flips
#    the profile env status pending->validated; same-window A-B-A, bounded):
#    a) serve WITH the env (profile default): one 256-token greedy generation,
#       record t/s from the response timings + draft acceptance from the log
#    b) serve with GGML_SYCL_ENABLE_GRAPH=0 in the environment: same generation
#    c) repeat (a) — A-B-A; same-window only (docs/HOST.md discipline)
#    PASS bar: graph arm >= control arm (the bench-path claim is +10-15%;
#    serving-path confirmation is the gate, not the number)

# 6. MTP sampling-policy check (attribution record contract):
./scripts/eval_harness.py mtp-sample --url http://127.0.0.1:8120 \
    --log ~/arc-infer-serving/server.log --n-predict 256 \
    --out /tmp/serving_mtp.json --md /tmp/serving_mtp.md
#    expect: acceptance line parsed; stamp temperature=0/seed=1234/cache_prompt=
#    false/n_predict=256 with the record (request body = experimental variable)

# 7. SSD state tier round-trip (slot save/restore):
#    contract: action = QUERY param (server-context.cpp:5868 — body "action"
#    400s "Invalid action"); filename = JSON body (save/restore only);
#    erase takes no body (:6740).
curl -s http://127.0.0.1:8120/slots | head -c 400
#    after a generation on slot 0:
curl -s -X POST 'http://127.0.0.1:8120/slots/0?action=save' -H 'Content-Type: application/json' \
    -d '{"filename":"handoff_state.bin"}'
#    then erase + restore and confirm the prompt state round-trips:
curl -s -X POST 'http://127.0.0.1:8120/slots/0?action=erase'
curl -s -X POST 'http://127.0.0.1:8120/slots/0?action=restore' -H 'Content-Type: application/json' \
    -d '{"filename":"handoff_state.bin"}'

# 8. health probe (after) + stop
#    (re-run the step-0 sha_probe; record both probe times with the window stamp)
./scripts/serving_dev.sh stop
#    record everything under results/<date>-serving-validation/ with the stamp
#    convention of results/2026-12-08-postreboot-baseline/
EOF
}

main() {
  local cmd="${1:-}"
  # The usage line advertises an optional [profile] positional — honor it for
  # every subcommand that reads PROFILE. Before this fix only `validate`/`test`
  # consumed it; `serve slice-parity` SILENTLY served the serving-dev default
  # (trapped the 2026-12-09 determinism bisect: served :8120 while the probe
  # targeted the slice-parity :8100). PROFILE env remains the canonical knob.
  case "$cmd" in
    --print-cmd|print-cmd) shift; if [ -n "${1:-}" ]; then PROFILE="$1"; fi; print_cmd ;;
    validate) shift; do_validate "${1:-}" ;;
    serve)   shift; if [ -n "${1:-}" ]; then PROFILE="$1"; fi; do_serve ;;
    smoke)   shift; if [ -n "${1:-}" ]; then PROFILE="$1"; fi; do_smoke ;;
    stop)    shift; if [ -n "${1:-}" ]; then PROFILE="$1"; fi; stop_server ;;
    handoff) do_handoff ;;
    test)    shift; python3 "$HERE/test_serving_config.py" "$@" ;;
    *) echo "usage: $0 [validate|serve|smoke|stop|--print-cmd|handoff|test] [profile]" >&2; exit 2 ;;
  esac
}

# Run main only when executed (not when sourced — tests source this file to
# exercise export_env_policy directly).
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main "$@"
fi
