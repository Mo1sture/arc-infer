#!/usr/bin/env bash
# engine_slice.sh — one-command engine-slice launch for the arc-infer Phase 2
# vertical slice (docs/ENGINE-SLICE.md): single-stream decode + chunked
# prefill + MTP drafting for Qwen4-35B-A3B UD-IQ2_XXS on the B50, SYCL path
# only (nothing Vulkan-side is pinned or referenced).
#
# Runs ON the B50 host (ubuntuai@gpu-host). Every invocation prints the
# exact command + a stack stamp (host/date/pin/runtime/kernel/config), per the
# results/2026-12-08-postreboot-baseline convention.
#
# Usage:
#   ./engine_slice.sh serve          launch the slice server in background
#                                    (prints cmd+stamp, waits for /health,
#                                    writes pid/log under OUT_DIR)
#   ./engine_slice.sh smoke          serve -> bounded non-streaming + one
#                                    streaming /v1/completions request (token
#                                    deltas printed) -> stop
#   ./engine_slice.sh stop           stop the server started by this script
#                                    (explicit PID kill — never pkill)
#   ./engine_slice.sh --print-cmd    print the constructed command + stamp and
#                                    exit (works OFF-host; used by
#                                    scripts/test_engine_slice.py --host-dry)
#   ./engine_slice.sh --bench-probe  ONE short llama-bench arm (-p 512 -n 128
#                                    -r 1). DEFAULT OFF — only runs when this
#                                    flag is given explicitly ("if user window
#                                    allows"; docs/ENGINE-SLICE.md §6).
#
# Env knobs (all optional):
#   MODEL   default ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
#           (part-2 PLE sibling auto-expands: split.count>1 + is_ple_only path,
#            src/llama-model-loader.cpp:645-658)
#   BIN     default ~/llama.cpp_mainline/build-sycl/bin
#   PORT    default 8100 (avoids user service 8081 + probe 8099)
#   CTX     default 8192 (bounded verification; user serving range is a later
#           serving-layer item)
#   OUT_DIR default ~/arc-infer-engine-slice
#   EXTRA   extra server args (word-split), appended last
#   SLICE_MTP=off   drop the two --spec-* flags (MTP A/B control arm)
#   SLICE_NGL       default 99
#   SLICE_GRAPH=1   export GGML_SYCL_ENABLE_GRAPH=1 for the server process
#                   (SYCL graph capture/reuse; default OFF. Measured evidence
#                   + validation caveats: docs/ENGINE-SLICE.md §4.1 and
#                   results/2026-12-09-engine-op/ — knob-only wiring, the
#                   default flip is a separate evidence-gated decision)
#   NO_SETVARS=1    skip oneAPI setvars sourcing (--print-cmd / off-host tests)
set -uo pipefail   # deliberately NOT -e; explicit rc handling below

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$HERE")"

MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
BIN="${BIN:-$HOME/llama.cpp_mainline/build-sycl/bin}"
TREE="${TREE:-$HOME/llama.cpp_mainline}"
PORT="${PORT:-8100}"
CTX="${CTX:-8192}"
OUT_DIR="${OUT_DIR:-$HOME/arc-infer-engine-slice}"
EXTRA="${EXTRA:-}"
SLICE_MTP="${SLICE_MTP:-on}"
SLICE_NGL="${SLICE_NGL:-99}"
URL="http://127.0.0.1:$PORT"
PID_FILE="$OUT_DIR/server.pid"
LOG_FILE="$OUT_DIR/server.log"

# --- slice config (docs/ENGINE-SLICE.md §4; citations there) ----------------
# -np 1            single stream (slot semantics: common/arg.cpp:2529-2540)
# -b 2048 -ub 512 chunked prefill = pinned-tree defaults made explicit
#                 (common/common.h:480-481; chunk loop server-context.cpp:3626-3635)
# -ot per_layer_token_embd=CPU   PLE host placement convention
#                 (common/arg.cpp:2740-2744, parser :229-261)
# --spec-type draft-mtp --spec-draft-n-max 2   MTP drafting (speculative.cpp:76;
#                 arg.cpp:4223-4231/4356-4363; head auto-loads common.cpp:1727)
build_args() {
  local -a a=(
    -m "$MODEL"
    -ngl "$SLICE_NGL"
    --ctx-size "$CTX"
    -fa on
    --cache-type-k f16 --cache-type-v f16
    -np 1
    -b 2048 -ub 512
    -ot per_layer_token_embd=CPU
  )
  if [ "$SLICE_MTP" != off ]; then
    a+=(--spec-type draft-mtp --spec-draft-n-max 2)
  fi
  a+=(--jinja --host 127.0.0.1 --port "$PORT")
  # shellcheck disable=SC2206
  [ -n "$EXTRA" ] && a+=($EXTRA)
  printf '%s\n' "${a[@]}"
}

stamp() {
  local pin cr lz
  pin="$(git -C "$TREE" describe --tags 2>/dev/null || echo unknown)"
  # compute-runtime package name matches run_baseline.sh:88 (libze-intel-gpu1)
  cr="$(dpkg-query -W -f='${Version}' libze-intel-gpu1 2>/dev/null || echo unknown)"
  lz="$(dpkg-query -W -f='${Version}' libze1 2>/dev/null || echo unknown)"
  echo "stack: backend=sycl llama.cpp=$pin compute-runtime=$cr level-zero=$lz kernel=$(uname -r) host=$(hostname) date=$(date -u +%FT%TZ) config=[ctx=$CTX np=1 b=2048 ub=512 mtp=$SLICE_MTP ngl=$SLICE_NGL graph=${SLICE_GRAPH:-0} port=$PORT]"
}

print_cmd() {
  echo "# engine-slice server command (SYCL path; docs/ENGINE-SLICE.md §4):"
  echo "$BIN/llama-server \\"
  build_args | sed 's/^/  /'
  echo
  stamp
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
# run_baseline.sh:59-63 lesson).
preflight() {
  local sl
  sl="$(sycl-ls 2>/dev/null)" || sl=""
  case "$sl" in
    *":gpu"*) ;;
    *) echo "PREFLIGHT FAIL: no GPU in sycl-ls (wedged? or off-host — use --print-cmd)" >&2
       return 1 ;;
  esac
  [ -x "$BIN/llama-server" ] || { echo "PREFLIGHT FAIL: $BIN/llama-server not executable" >&2; return 1; }
  [ -f "$MODEL" ] || { echo "PREFLIGHT FAIL: model not found: $MODEL" >&2; return 1; }
  return 0
}

wait_health() { # <timeout_s>
  local t="${1:-600}" i=0 code body
  while [ "$i" -lt "$t" ]; do
    code="$(curl -s -o /tmp/_eh_body -w '%{http_code}' --max-time 3 "$URL/health" 2>/dev/null)" || code=000
    body="$(cat /tmp/_eh_body 2>/dev/null)"
    # HTTP 200, or a body carrying "ok" (version-dependent /health payload)
    if [ "$code" = 200 ] || printf '%s' "$body" | grep -qi ok; then
      rm -f /tmp/_eh_body
      return 0
    fi
    if [ -f "$PID_FILE" ] && ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "server process died during startup; last log lines:" >&2
      tail -8 "$LOG_FILE" >&2
      rm -f /tmp/_eh_body
      return 1
    fi
    sleep 2; i=$((i+2))
  done
  echo "server not healthy within ${t}s" >&2
  tail -8 "$LOG_FILE" >&2
  rm -f /tmp/_eh_body
  return 1
}

do_serve() {
  mkdir -p "$OUT_DIR"
  maybe_setvars
  # SLICE_GRAPH=1 -> SYCL graph capture/reuse (env-only knob; validation +
  # evidence: docs/ENGINE-SLICE.md §4.1, results/2026-12-09-engine-op/).
  # Exported here so the setsid-launched server inherits it; the server's
  # startup env dump records the effective GGML_SYCL_ENABLE_GRAPH value.
  if [ "${SLICE_GRAPH:-0}" = 1 ]; then
    export GGML_SYCL_ENABLE_GRAPH=1
  fi
  preflight || return 1
  local -a args
  mapfile -t args < <(build_args)
  print_cmd
  echo "log: $LOG_FILE  pid-file: $PID_FILE"
  ( cd "$OUT_DIR"
    setsid nohup "$BIN/llama-server" "${args[@]}" > "$LOG_FILE" 2>&1 < /dev/null &
    echo $! > "$PID_FILE.raw" )
  # Resolve the REAL server PID: setsid may or may not fork depending on
  # process-group state; verify /proc/$raw/cmdline, else fall back to a scan
  # for our model path. (Explicit-PID discipline: never pkill.)
  local raw rp
  raw="$(cat "$PID_FILE.raw" 2>/dev/null)"
  rp=""
  if [ -n "$raw" ] && tr '\0' ' ' < "/proc/$raw/cmdline" 2>/dev/null | grep -q llama-server; then
    rp="$raw"
  else
    rp="$(ps -eo pid=,args= | grep "[l]lama-server" | grep -F "$MODEL" | awk '{print $1}' | head -1)"
  fi
  [ -n "$rp" ] || { echo "could not resolve server PID after launch" >&2; return 1; }
  echo "$rp" > "$PID_FILE"
  rm -f "$PID_FILE.raw"
  echo "launched pid=$rp — waiting for /health (bounded 600s)…"
  wait_health 600 || { stop_server; return 1; }
  echo "READY: $URL (pid $rp)"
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
  echo; echo "== smoke: bounded non-streaming + one streaming request =="
  python3 "$HERE/eval_harness.py" smoke --url "$URL" \
      --n-predict 32 --timeout 300 \
      --out "$OUT_DIR/smoke_$(date -u +%Y%m%dT%H%M%SZ).json" || rc=1
  stop_server
  return $rc
}

do_bench_probe() {
  # ONE short arm only, explicit flag (default OFF). Same window discipline as
  # run_baseline.sh: stamp + single -r 1 arm; NOT a campaign.
  maybe_setvars
  preflight || return 1
  # explicit construction (server flags that also apply to bench: -m/-ngl/
  # -ctx/-fa/-ot; bench arg parsing: tools/llama-bench/llama-bench.cpp:531,560,
  # 567,695,836,912,994)
  local -a bench_args=(-m "$MODEL" -ngl "$SLICE_NGL" --ctx-size "$CTX" -fa on
                       -ot per_layer_token_embd=CPU -p 512 -n 128 -r 1)
  echo "# bench-probe: ONE arm (default OFF — docs/ENGINE-SLICE.md §6)"
  stamp
  echo "$BIN/llama-bench ${bench_args[*]}"
  "$BIN/llama-bench" "${bench_args[@]}"
}

main() {
  local cmd="${1:-serve}"
  case "$cmd" in
    --print-cmd|print-cmd) print_cmd ;;
    serve)   do_serve ;;
    smoke)   do_smoke ;;
    stop)    stop_server ;;
    --bench-probe|bench-probe) do_bench_probe ;;
    *) echo "usage: $0 [serve|smoke|stop|--print-cmd|--bench-probe]" >&2; exit 2 ;;
  esac
}

main "$@"
