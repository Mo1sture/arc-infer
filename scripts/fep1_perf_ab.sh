#!/usr/bin/env bash
# fep1_perf_ab.sh — F-EP1 verdict-grade E2E: tg128 A-B-A of the MMVQ IQ2_XXS
# v3-restructure patch (F-EP1) on UD-IQ2_XXS, same window, probe-gated +
# stamped (fused_perf_ab.sh discipline + run_baseline.sh energy sampling +
# quiet-campaign tok/J convention).
#
# Arms: ctrl  = pre-patch build ($CTRL_DIR flat snapshot: binary + libs)
#       treat = post-patch build ($TREAT_DIR)
# Order (default MIRRORS=1): ctrl-1, treat-1, ctrl-2   (A-B-A)
#       MIRRORS=2 adds the mirrored pass: treat-2, ctrl-3, treat-3
# Gates (pre-registered, fused_perf_ab.sh class): every control >= 15 t/s AND
# control-to-control drift <= 10% => VERDICT-GRADE, else NOT (data kept +
# labelled). Abort-analog: arm rc logged; no pkill -f anywhere (explicit PIDs).
# tok/J = tg128 t/s / mean pkg W over the arm window (energy2 = pkg rail, µJ
# counters, 1 Hz sampling; whole-window mean includes model load — an estimate,
# quiet-campaign collect_results.py convention). Card rail recorded alongside.
#
# Env: REPS (default 3), MIRRORS (default 1), OUT, CTRL_DIR, TREAT_DIR, MODEL.
set -uo pipefail

TREE="${TREE:-$HOME/llama.cpp_mainline}"
TREAT_DIR="${TREAT_DIR:-$TREE/build-sycl/bin}"
CTRL_DIR="${CTRL_DIR:-$HOME/arc-infer-fep1/control}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
OUT="${OUT:-$HOME/arc-infer-fep1/e2e}"
REPS="${REPS:-3}"
MIRRORS="${MIRRORS:-1}"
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
echo "=== fep1_perf_ab: stamp host=$(hostname) date=$(date -u +%FT%TZ) tree-pin=$pin compute-runtime=$cr model=$MODEL reps=$REPS mirrors=$MIRRORS"
echo "=== ctrl_dir=$CTRL_DIR treat_dir=$TREAT_DIR power=$POWER_OK ($HWMON)"
sha256sum "$TREAT_DIR/llama-bench" "$CTRL_DIR/llama-bench" 2>/dev/null | tee "$OUT/bin_sha256.txt"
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
  local pre post tg rc t0 t1 bindir ldp
  if [ "$which" = ctrl ]; then bindir="$CTRL_DIR"; ldp="$CTRL_DIR:$ONEAPI_LD"; else bindir="$TREAT_DIR"; ldp="$ONEAPI_LD"; fi
  pre="$(probe)"
  echo "--- ARM $label ($which) start $(date -u +%FT%TZ) probe-pre=${pre}s bin=$bindir"
  sampler_start "$label"
  t0=$(date +%s)
  ( export LD_LIBRARY_PATH="$ldp"; timeout "$ARM_TIMEOUT" "$bindir/llama-bench" -m "$MODEL" -r "$REPS" -ngl 99 -fa 1 -p 0 -n 128 ) > "$logf" 2>&1
  rc=$?
  t1=$(date +%s)
  sampler_stop
  post="$(probe)"
  tg="$(grep -oE 'tg128[ ]*\|[ ]*[0-9]+\.?[0-9]*' "$logf" | head -1)"
  echo "    rc=$rc wall_s=$((t1-t0)) end=$(date -u +%FT%TZ) probe-post=${post}s  ${tg:-NO-TG-LINE}"
  echo "$label,$which,$rc,$(date -u +%FT%TZ),$pre,$post,$((t1-t0))" >> "$OUT/arm_index.csv"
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

# --- gate check (tolerant parse; dry-run rule: regex validated against real
# llama-bench pipe-format lines before launch — fused_perf_ab.sh:52 fix) ---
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
            rows.append((float(p[0]), int(p[1]), int(p[2])))
    log = os.path.join(out, label + ".log")
    tps = tg(log) if os.path.exists(log) else None
    if len(rows) >= 2:
        dt = rows[-1][0] - rows[0][0]
        w_pkg  = (rows[-1][2] - rows[0][2]) / 1e6 / dt if dt > 0 else 0   # µJ -> J
        w_card = (rows[-1][1] - rows[0][1]) / 1e6 / dt if dt > 0 else 0
        tokj = f"{tps / w_pkg:.3f}" if (tps and w_pkg > 0) else ""
        print(f"{label}: samples={len(rows)} wall_s={dt:.1f} W_pkg={w_pkg:.2f} W_card={w_card:.2f} tps={tps} tok/J(pkg)={tokj}")
    else:
        print(f"{label}: insufficient energy samples ({len(rows)})")
PYEOF
fi

echo "=== window-probe-post-campaign: $(probe) s"
echo "=== raw logs + energy CSVs: $OUT  (arm_index.csv carries rc/probes/wall per arm)"
echo "DONE"
