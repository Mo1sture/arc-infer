#!/usr/bin/env bash
# mtp_dv_impl_e2e.sh — WI-5 verdict-grade E2E campaign: server-based bounded
# generations, A-B-A mirrored passes, window-probe gated, stamp-complete.
#
# WHY SERVER-BASED (not llama-bench tg128 like F-EP1): the fused kernel fires
# on B>1 verify batches, which exist only under MTP speculation — and this
# tree's llama-bench carries NO spec args (WI-0 census finding, recorded).
# The server IS the verify-batch producer (the design's own citation,
# server-context.cpp:655-683). Arms:
#   stock = MTP-on + GGML_SYCL_MTP_DV=0 (stock grouped path — SAME binary,
#           env toggle: the cleanest possible control, zero binary/lib delta)
#   fused = MTP-on + GGML_SYCL_MTP_DV=1 (the WI-2 kernel)
#   nomtp = no spec flags (the MTP-value control)
# Pass structure (mirrored, fep1_perf_ab.sh discipline):
#   pass 1: stock-1, fused-1, nomtp-1
#   pass 2: fused-2, stock-2, nomtp-2
# Legs (brief §5, BOTH legs, same window):
#   leg 1 = fused vs stock   (the fusion prize)
#   leg 2 = fused vs nomtp   (the MTP value)
# Per arm: one server instance, REPS bounded generations (default 3;
# n_predict=256 temp=0 seed=1234 cache_prompt=false — request body stamped,
# the attribution record's experimental-variable lesson), explicit-PID stop
# (never pkill), sha256-1GB probes pre/post per arm + campaign, energy2 (pkg)
# sampler for tok/J (quiet-campaign convention), acceptance parse per arm,
# V-D output-preservation check (fused-MTP-on content == nomtp content, per
# pass — HYPOTHESIS verification: reported either way), and a bounded
# overlap-probe arm (fused + GGML_SYCL_MTP_DV_STATS_VERBOSE=1, n_predict=32)
# for the WI-4 realized-amortization number (NOT a timing arm — the verbose
# D2H readout costs per-node syncs; the timing arms run with it off).
# Gates (pre-registered, fep1 class): every control >= 15 t/s AND
# control-to-control drift <= 10% per leg => VERDICT-GRADE, else NOT
# (data kept + labelled). Cross-pass direction agreement recorded (<=5pp
# flag). Arm rc + probes in arm_index.csv.
#
# Env: OUT (default ~/arc-infer-mtp-dv/e2e), REPS (3), N_PREDICT (256),
#      MODEL, BIN, SKIP_ARMS (comma list, e.g. for resume).
set -uo pipefail
W="$HOME/arc-infer-mtp-dv"
OUT="${OUT:-$W/e2e}"
TREE="$HOME/llama.cpp_mainline"
BIN="${BIN:-$TREE/build-sycl/bin}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
REPS="${REPS:-3}"
N_PREDICT="${N_PREDICT:-256}"
PORT=8099
PROMPT="Explain in detail how speculative decoding works in LLM inference servers, including draft models, verification, and acceptance. Be thorough and use examples."
ARM_TIMEOUT="${ARM_TIMEOUT:-900}"
GEN_TIMEOUT="${GEN_TIMEOUT:-300}"
mkdir -p "$OUT"
# arm_index.csv: truncate for a full campaign run; KEEP (append) for an
# ARMS-filtered re-run so the original campaign's rows survive
if [ -n "${ARMS:-}" ] && [ -f "$OUT/arm_index.csv" ]; then
  echo "# arm re-run appended $(date -u +%FT%TZ) ARMS=$ARMS" >> "$OUT/arm_index.csv"
else
  : > "$OUT/arm_index.csv"
fi

probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
log() { echo "[$(date -u +%FT%TZ)] $*"; }

HWMON="$(dirname "$(ls /sys/class/drm/card*/device/hwmon/*/energy2_input 2>/dev/null | head -1)")"
POWER_OK=1
{ [ -n "${HWMON:-}" ] && [ -r "$HWMON/energy2_input" ]; } || POWER_OK=0

# oneAPI setvars with the nounset guard
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

# --- campaign stamps ----------------------------------------------------------
pin="$(git -C "$TREE" describe --tags 2>/dev/null || echo unknown)"
cr="$(dpkg-query -W -f='${Version}' libze1 2>/dev/null || echo unknown)"
{
    echo "=== mtp_dv_e2e stamp host=$(hostname) date=$(date -u +%FT%TZ)"
    echo "tree-pin=$pin branch=$(git -C "$TREE" branch --show-current) head=$(git -C "$TREE" rev-parse --short HEAD) compute-runtime=$cr"
    echo "model=$MODEL model_sha=$(sha256sum "$MODEL" | cut -c1-16)"
    echo "server_sha=$(sha256sum "$BIN/llama-server" | cut -c1-16) lib_sha=$(sha256sum "$BIN/libggml-sycl.so.1.2.0" | cut -c1-16)"
    echo "request_body: prompt=<fixed 33-word instruction> n_predict=$N_PREDICT temperature=0 seed=1234 cache_prompt=false"
    echo "reps_per_arm=$REPS power=$POWER_OK ($HWMON)"
} | tee "$OUT/stack.txt"

log "window-probe-pre-campaign: $(probe) s"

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
    sleep 2; i=$((i+2))
  done
  return 1
}

stop_pid() { # <pidfile> — explicit-PID kill, never pkill
  local pid; pid="$(cat "$1" 2>/dev/null)"
  [ -n "$pid" ] || return 0
  kill "$pid" 2>/dev/null || true
  for _ in $(seq 1 10); do kill -0 "$pid" 2>/dev/null || return 0; sleep 1; done
  kill -9 "$pid" 2>/dev/null || true
}

run_arm() { # <label> <config: stock|fused|nomtp> <verbose: 0|1> <n_predict> [reps]
  local label="$1" config="$2" verbose="${3:-0}" np="${4:-$N_PREDICT}" reps="${5:-$REPS}"
  local slog="$OUT/server-$label.log" pidf="$OUT/$label.pid"
  local spec_flags="" dv_env="1"
  case "$config" in
    stock) spec_flags="--spec-type draft-mtp --spec-draft-n-max 2"; dv_env="0" ;;
    fused) spec_flags="--spec-type draft-mtp --spec-draft-n-max 2"; dv_env="1" ;;
    nomtp) dv_env="1" ;;
    *) echo "bad config $config"; return 2 ;;
  esac
  local pre; pre="$(probe)"
  log "ARM $label ($config, verbose=$verbose, np=$np) start probe-pre=${pre}s"
  sampler_start "$label"
  local t0 t1
  t0=$(date +%s)
  # verbose env via explicit export (the command-substitution-prefix form
  # does NOT re-parse assignments after expansion — "VAR=1 command not found",
  # the fused-ovl arm's first-run failure); unset keeps arms independent
  if [ "$verbose" = 1 ]; then export GGML_SYCL_MTP_DV_STATS_VERBOSE=1; else unset GGML_SYCL_MTP_DV_STATS_VERBOSE; fi
  ( cd "$TREE" && GGML_SYCL_MTP_DV="$dv_env" \
      setsid nohup "$BIN/llama-server" -m "$MODEL" --jinja -ngl 99 \
        --ctx-size 4096 --host 127.0.0.1 --port "$PORT" -fa on \
        --cache-type-k f16 --cache-type-v f16 -np 1 \
        $spec_flags > "$slog" 2>&1 < /dev/null & \
      echo $! > "$pidf.raw" )
  # resolve real PID (setsid fork ambiguity — census pattern)
  local raw rp; raw="$(cat "$pidf.raw" 2>/dev/null)"; rp=""
  if [ -n "$raw" ] && tr '\0' ' ' < "/proc/$raw/cmdline" 2>/dev/null | grep -q llama-server; then
    rp="$raw"
  else
    rp="$(ps -eo pid=,args= | grep "[l]lama-server" | grep -F "$(basename "$MODEL")" | awk '{print $1}' | head -1)"
  fi
  [ -n "$rp" ] || { log "ARM $label: PID resolve FAIL"; echo "$label,$config,$verbose,$np,FAIL,pid,${pre},-, $(( $(date +%s) - t0 ))" >> "$OUT/arm_index.csv"; return 1; }
  echo "$rp" > "$pidf"; rm -f "$pidf.raw"
  if ! wait_health "$PORT" "$pidf" 420; then
    log "ARM $label: health FAIL"; tail -5 "$slog"
    stop_pid "$pidf"; sampler_stop
    echo "$label,$config,$verbose,$np,FAIL,health,${pre},-,$(( $(date +%s) - t0 ))" >> "$OUT/arm_index.csv"
    return 1
  fi
  local rep rc_last=0
  for rep in $(seq 1 "$reps"); do
    curl -s --max-time "$GEN_TIMEOUT" -H 'Content-Type: application/json' \
      -d "{\"prompt\":\"$PROMPT\",\"n_predict\":$np,\"temperature\":0,\"seed\":1234,\"cache_prompt\":false}" \
      "http://127.0.0.1:$PORT/completion" -o "$OUT/gen-$label-$rep.json"
    rc_last=$?
  done
  t1=$(date +%s)
  stop_pid "$pidf"
  sampler_stop
  local post; post="$(probe)"
  log "ARM $label done rc_last=$rc_last wall_s=$((t1-t0)) probe-post=${post}s"
  echo "$label,$config,$verbose,$np,$rc_last,ok,${pre},${post},$((t1-t0))" >> "$OUT/arm_index.csv"
  return $rc_last
}

run_verdict() {
  python3 - "$OUT" <<'PYEOF'
import json, re, sys, os, glob
out = sys.argv[1]
def tps_of(label, rep):
    f = os.path.join(out, f"gen-{label}-{rep}.json")
    try:
        d = json.load(open(f))
    except Exception:
        return None, None
    t = d.get("timings") or {}
    dn, dms = t.get("predicted_n", 0), t.get("predicted_ms", 0) or 0
    return (dn / dms * 1000 if dms else None), (d.get("content") or "")
def arm_tps(label):
    vals = [tps_of(label, r)[0] for r in range(1, 10)]
    vals = [v for v in vals if v]
    return (sum(vals) / len(vals)) if vals else None
def content_of(label, rep=1):
    return tps_of(label, rep)[1]
RE_ACC = re.compile(r"draft acceptance = ([0-9.]+) \(\s*(\d+) accepted /\s*(\d+) generated\)")
def acceptance(label):
    try:
        txt = open(os.path.join(out, f"server-{label}.log"), errors="replace").read()
    except Exception:
        return None
    ms = RE_ACC.findall(txt)
    return ms[-1] if ms else None
RE_DV = re.compile(r"\[mtp-dv\] node K=(\d+) N=(\d+) B=(\d+) n_as=(\d+): cumulative pairs=(\d+) distinct=(\d+) realized=([0-9.]+)x")
def overlap(label):
    try:
        txt = open(os.path.join(out, f"server-{label}.log"), errors="replace").read()
    except Exception:
        return None
    ms = RE_DV.findall(txt)
    if not ms:
        return None
    m = ms[-1]
    return {"lines": len(ms), "pairs": int(m[4]), "distinct": int(m[5]), "realized": float(m[6])}

def leg(name, ctrl_labels, treat_labels):
    cs = [(l, arm_tps(l)) for l in ctrl_labels]
    ts = [(l, arm_tps(l)) for l in treat_labels]
    cs = [(l, v) for l, v in cs if v]; ts = [(l, v) for l, v in ts if v]
    if not cs or not ts:
        print(f"{name}: MISSING arm data ({cs=} {ts=})"); return None
    cv = [v for _, v in cs]; tv = [v for _, v in ts]
    mc = sum(cv) / len(cv); mt = sum(tv) / len(tv)
    drift = (max(cv) - min(cv)) / mc * 100 if len(cv) > 1 else 0.0
    ratio = (mt / mc - 1) * 100
    ok = min(cv) >= 15 and drift <= 10
    print(f"{name}: ctrl={cs} treat={ts} mean_ctrl={mc:.2f} mean_treat={mt:.2f} "
          f"drift={drift:.1f}% ratio={ratio:+.1f}% => " + ("VERDICT-GRADE" if ok else "NOT-VERDICT-GRADE"))
    # cross-pass direction agreement
    if len(cv) >= 2 and len(tv) >= 2:
        r1 = (tv[0] / cv[0] - 1) * 100; r2 = (tv[1] / cv[1] - 1) * 100
        agree = (r1 > 0) == (r2 > 0)
        print(f"  pass ratios: {r1:+.1f}% / {r2:+.1f}% direction-agree={agree} " +
              ("" if agree else " <-- FLAG (<=5pp rule)") +
              (f" spread={abs(r1-r2):.1f}pp" if abs(r1 - r2) > 5 else ""))
    return {"ctrl": cv, "treat": tv, "ratio": ratio, "drift": drift, "grade": ok}

results = {}
results["leg1_fusion"] = leg("leg1 fused-vs-stock", ["stock-1", "stock-2"], ["fused-1", "fused-2"])
results["leg2_mtp_value"] = leg("leg2 fused-vs-nomtp", ["nomtp-1", "nomtp-2"], ["fused-1", "fused-2"])

print("--- acceptance per arm (design: record acceptance) ---")
for l in ["stock-1", "stock-2", "fused-1", "fused-2", "fused-ovl"]:
    a = acceptance(l)
    if a:
        print(f"  {l}: acceptance={a[0]} ({a[1]}/{a[2]})")
print("--- V-D output-preservation (fused-MTP-on content == nomtp content; HYPOTHESIS verification) ---")
for p in ["1", "2"]:
    cf, cn = content_of(f"fused-{p}"), content_of(f"nomtp-{p}")
    if cf and cn:
        print(f"  pass{p}: {'IDENTICAL' if cf == cn else 'DIFFER'} (fused {len(cf)} chars vs nomtp {len(cn)} chars)")
        if cf != cn:
            # first divergence point
            i = 0
            while i < min(len(cf), len(cn)) and cf[i] == cn[i]:
                i += 1
            print(f"    first divergence at char {i}: fused=...{cf[max(0,i-20):i+20]!r} nomtp=...{cn[max(0,i-20):i+20]!r}")
    else:
        print(f"  pass{p}: MISSING content")
print("--- WI-4 overlap (fused-ovl probe arm) ---")
ov = overlap("fused-ovl")
if ov:
    print(f"  realized={ov['realized']:.3f}x cumulative (pairs={ov['pairs']} distinct={ov['distinct']}, {ov['lines']} node lines)")
else:
    print("  no [mtp-dv] lines in fused-ovl log")
print("--- tok/J per arm (t/s / mean pkg W over the arm window — estimate, quiet-campaign convention) ---")
for csv in sorted(glob.glob(os.path.join(out, "*.energy.csv"))):
    label = os.path.basename(csv)[:-len(".energy.csv")]
    rows = []
    for line in open(csv):
        p = line.split()
        if len(p) == 3:
            rows.append((float(p[0]), int(p[1]), int(p[2])))
    tps = arm_tps(label)
    if len(rows) >= 2:
        dt = rows[-1][0] - rows[0][0]
        w_pkg = (rows[-1][2] - rows[0][2]) / 1e6 / dt if dt > 0 else 0
        w_card = (rows[-1][1] - rows[0][1]) / 1e6 / dt if dt > 0 else 0
        tokj = f"{tps / w_pkg:.3f}" if (tps and w_pkg > 0) else ""
        print(f"  {label}: samples={len(rows)} wall_s={dt:.1f} W_pkg={w_pkg:.2f} W_card={w_card:.2f} tps={tps and round(tps,2)} tok/J(pkg)={tokj}")
    else:
        print(f"  {label}: insufficient energy samples")
PYEOF
}

# --- campaign arms (mirrored passes) -----------------------------------------
# ARMS env filter: comma list of arm labels to run (default: all) — used for
# re-running a single arm after a script fix without re-running the campaign.
run_if() { # <label> <args...>
  local want="${ARMS:-}"
  [ -n "$want" ] || { run_arm "$@"; return; }
  case ",$want," in *",$1,"*) run_arm "$1" "${@:2}";; esac
}
run_if stock-1 stock 0 || true
run_if fused-1 fused 0 || true
run_if nomtp-1 nomtp 0 || true
run_if fused-2 fused 0 || true
run_if stock-2 stock 0 || true
run_if nomtp-2 nomtp 0 || true
# bounded overlap probe (NOT a timing arm: verbose D2H per node)
run_if fused-ovl fused 1 32 1 || true

log "window-probe-post-campaign: $(probe) s"
echo "=== verdict ===" | tee -a "$OUT/verdict.txt"
run_verdict 2>&1 | tee -a "$OUT/verdict.txt"
echo "=== e2e campaign DONE $(date -u +%FT%TZ) ===" | tee -a "$OUT/verdict.txt"
touch "$OUT/e2e.done"