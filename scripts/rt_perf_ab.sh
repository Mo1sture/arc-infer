#!/usr/bin/env bash
# rt_perf_ab.sh — RT sparse-attention verdict-grade E2E: tg128 A-B-A(-A) of the
# RT-core indexer path (GGML_OP_RT_INDEXER) vs the XMX software path. SAME binary,
# env arms: ctrl = GGML_RT_INDEXER=0 (XMX lightning-indexer), treat = 1 (RTU path).
# Config: -ts 1 => all layers on device 0 (SYCL/XMX main path); the RT op runs on
# the Vulkan backend (RTU ray query) — both backends compiled into build-rt.
# MIN_KV=512 so the RT path fires on the tg128 decode tokens (n_kv 512..640);
# the pp512 prefill (n_kv=0) stays on the XMX path (clean pp comparison).
# Window: 12 consecutive QUIET probes (sha256-1GB probe <= 6.2 s), 6 arms x
# (pre+post) with MIRRORS=2. Gate: controls >= 15 t/s AND control-drift <= 10%
# (fused_perf_ab.sh class); probe class stamped per probe.
# tok/J = tg128 t/s / mean pkg W over the arm window (quiet-campaign convention).
#
# Env: REPS (default 3), MIRRORS (default 2), OUT, BIN, MODEL.
set -uo pipefail

TREE="${TREE:-$HOME/llama.cpp_mainline}"
BIN="${BIN:-$TREE/build-rt/bin}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
OUT="${OUT:-$HOME/arc-infer-rt/e2e}"
REPS="${REPS:-3}"
MIRRORS="${MIRRORS:-2}"
ARM_TIMEOUT="${ARM_TIMEOUT:-900}"

HWMON="$(dirname "$(ls /sys/class/drm/card*/device/hwmon/*/energy2_input 2>/dev/null | head -1)")"
POWER_OK=1
{ [ -n "${HWMON:-}" ] && [ -r "$HWMON/energy2_input" ]; } || POWER_OK=0

mkdir -p "$OUT"
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }

# oneAPI setvars with the nounset guard (run_baseline.sh:41-45 convention)
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
ONEAPI_LD="${LD_LIBRARY_PATH:-}"

pin="$(git -C "$TREE" describe --tags 2>/dev/null || echo unknown)"
cr="$(dpkg-query -W -f='${Version}' libze1 2>/dev/null || echo unknown)"
echo "=== rt_perf_ab: stamp host=$(hostname) date=$(date -u +%FT%TZ) tree-pin=$pin compute-runtime=$cr model=$MODEL reps=$REPS mirrors=$MIRRORS"
echo "=== bin=$BIN power=$POWER_OK ($HWMON)"
sha256sum "$BIN/llama-bench" 2>/dev/null | tee "$OUT/bin_sha256.txt"
echo "=== window-probe-pre-campaign: $(probe) s"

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

run_arm() { # <label> <ctrl|treat>
  local label="$1" which="$2"
  local logf="$OUT/$label.log"
  local pre post tg rc t0 t1 rt_env
  if [ "$which" = ctrl ]; then rt_env=0; else rt_env=1; fi
  pre="$(probe)"
  echo "--- ARM $label ($which, GGML_RT_INDEXER=$rt_env GGML_RT_INDEXER_MIN_KV=512) start $(date -u +%FT%TZ) probe-pre=${pre}s bin=$BIN"
  sampler_start "$label"
  t0=$(date +%s)
  ( export LD_LIBRARY_PATH="$ONEAPI_LD"; GGML_RT_INDEXER="$rt_env" GGML_RT_INDEXER_MIN_KV=512 timeout "$ARM_TIMEOUT" "$BIN/llama-bench" -m "$MODEL" -r "$REPS" -ngl 99 -fa 1 -p 512 -n 128 -ts 1 ) > "$logf" 2>&1
  rc=$?
  t1=$(date +%s)
  sampler_stop
  post="$(probe)"
  tg="$(grep -oE 'tg128[ ]*\|[ ]*[0-9]+\.?[0-9]*' "$logf" | head -1)"
  echo "    rc=$rc wall_s=$((t1-t0)) end=$(date -u +%FT%TZ) probe-post=${post}s  ${tg:-NO-TG-LINE}"
  echo "$label,$which,$rt_env,$rc,$(date -u +%FT%TZ),$pre,$post,$((t1-t0))" >> "$OUT/arm_index.csv"
  return $rc
}

run_arm ctrl-1  ctrl
run_arm treat-1 treat
run_arm ctrl-2  ctrl
if [ "$MIRRORS" = 2 ]; then
  run_arm treat-2 treat
  run_arm ctrl-3  ctrl
  run_arm treat-3 treat
fi

# --- gate check (tolerant parse; fep1_perf_ab.sh dry-run rule) ---
echo "=== abort-gate check (controls < 15 t/s or drift > 10% => not verdict-grade)"
tg_of() { grep -oE 'tg128[ ]*\|[ ]*[0-9]+\.?[0-9]*' "$1" 2>/dev/null | head -1 | grep -oE '[0-9]+\.?[0-9]*$'; }
ctrls=(); treats=()
for f in "$OUT"/ctrl-*.log; do    v="$(tg_of "$f")"; [ -n "$v" ] && ctrls+=("$v"); done
for f in "$OUT"/treat-*.log; do   v="$(tg_of "$f")"; [ -n "$v" ] && treats+=("$v"); done
echo "controls: ${ctrls[*]:-MISSING}  treat: ${treats[*]:-MISSING}"
if [ "${#ctrls[@]}" -eq 0 ] || [ "${#treats[@]}" -eq 0 ]; then
  echo "MISSING arm data — gate cannot evaluate"
else
python3 - "${#ctrls[@]}" "${ctrls[@]}" "${#treats[@]}" "${treats[@]}" <<'PYEOF'
import sys
a = sys.argv[1:]
nc = int(a[0]); ctrls = [float(x) for x in a[1:1 + nc]]
nt = int(a[1 + nc]); treats = [float(x) for x in a[2 + nc:2 + nc + nt]]
if not ctrls or not treats:
    print("MISSING arm data — gate cannot evaluate"); sys.exit(1)
mc = sum(ctrls) / len(ctrls)
drift = (max(ctrls) - min(ctrls)) / mc * 100 if len(ctrls) > 1 else 0.0
ratio = (sum(treats) / len(treats) / mc - 1) * 100
ok = min(ctrls) >= 15 and drift <= 10
print(f"mean_control={mc:.2f} controls={ctrls} drift={drift:.1f}% "
      f"treat_mean={sum(treats)/len(treats):.2f} ratio={ratio:+.1f}% => "
      + ("VERDICT-GRADE" if ok else "NOT-VERDICT-GRADE") + " (gates: controls>=15 t/s, drift<=10%)")
PYEOF
fi

# --- probe-class table (QUIET <= 6.2 s) ---
echo "=== probe classes (QUIET <= 6.2 s)"
python3 - "$OUT" <<'PYEOF'
import sys, os
out = sys.argv[1]
rows = []
idx = os.path.join(out, "arm_index.csv")
if os.path.exists(idx):
    for line in open(idx):
        p = line.strip().split(",")
        if len(p) >= 7:
            rows.append((p[0], p[1], p[2], float(p[5]), float(p[6])))
quiet = 0
for label, which, rt, pre, post in rows:
    c1 = "QUIET" if pre <= 6.2 else "CONTENDED"
    c2 = "QUIET" if post <= 6.2 else "CONTENDED"
    if c1 == "QUIET" and c2 == "QUIET":
        quiet += 1
    print(f"{label:10s} {which:5s} rt={rt} pre={pre:.2f}s({c1}) post={post:.2f}s({c2})")
print(f"quiet-arm-probes={quiet}/{len(rows)} (verdict-grade window needs 12/12)")
PYEOF

# --- tok/J per arm (quiet-campaign convention: t/s / mean pkg W, estimate) ---
if [ "$POWER_OK" = 1 ]; then
  python3 - "$OUT" <<'PYEOF'
import sys, os, glob, re
out = sys.argv[1]
def tg(f):
    try:
        m = re.search(r"tg128[^0-9]*([0-9]+\.?[0-9]*)", open(f).read())
        return float(m.group(1)) if m else None
    except Exception:
        return None
for csv in sorted(glob.glob(os.path.join(out, "*.energy.csv"))):
    label = os.path.basename(csv)[:-len(".energy.csv")]
    rows = []
    for line in open(csv):
        p = line.split()
        if len(p) == 3:
            try:
                rows.append((float(p[0]), float(p[1]), float(p[2])))
            except ValueError:
                pass
    if len(rows) < 2:
        continue
    e1 = sum(r[1] for r in rows) / len(rows)
    e2 = sum(r[2] for r in rows) / len(rows)
    logf = os.path.join(out, label + ".log")
    t = tg(logf)
    tokj = (t / e2) if (t and e2 > 0) else None
    print(f"{label}: mean_pkg_W={e2:.1f} mean_energy1_W={e1:.1f} tg128={t if t else 'n/a'} "
          f"tok/J={f'{tokj:.3f}' if tokj else 'n/a'}")
PYEOF
fi
echo "=== rt_perf_ab done $(date -u +%FT%TZ)"