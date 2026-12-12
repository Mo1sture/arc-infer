#!/usr/bin/env bash
# persistent_ab.sh — verdict-grade same-window A/B for the minimal
# persistent-kernel prototype (stage-3 de-risk;
# docs/ARCHITECTURAL-RETHINK-20261212.md §5). kernel-lab persistent_proto:
# routed-expert gather (264 MiB/tok) + router chain ([2048,256] f32, +212%
# tax shape) — per-call launch vs resident work-group-loop kernel, in one
# quiet window, two mirrored passes.
#
# Gate (pre-registered):
#   - sha256-1GB probes: QUIET = 2 consecutive <= 6.2 s (memo bar);
#     DEGRADED -> re-stamp, no verdict.
#   - control drift (per-call arm med, pass1 vs pass2) <= 10%.
#   - verdict: persistent >= 1.5x per-call same-window wall (combined
#     in-graph arm C) -> GO (stage 3 active); else NO-GO (fusion-only).
# Lanes: quantize lane (llama-quantize, default pid 7191) is STOPped for
#   the window and CONTinued after; check for a concurrent fusion-stage-1
#   lane before launching (or stamp honestly).
set -uo pipefail

LAB="${LAB:-$HOME/kernel-lab}"
OUT="${OUT:-$HOME/arc-infer-campaign/persistent_ab_$(date -u +%Y%m%dT%H%M%SZ)}"
REPSMS="${REPSMS:-400}"
SEL="${SEL:-level_zero:gpu:0}"
QUANT_PIDS="${QUANT_PIDS:-7191}"   # space-separated lane pids to pause (empty = none)
mkdir -p "$OUT"

probe() {
  local t
  t=$(/usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1)
  echo "$(date -u +%FT%TZ) probe=${t}s" >> "$OUT/probes.log" 2>/dev/null || true
  echo "$t"
}

# oneAPI setvars with the nounset guard
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

# --- stack stamp ---
{
  echo "host=$(hostname) date_utc=$(date -u +%FT%TZ)"
  echo "kernel=$(uname -r)"
  echo "compiler=$(icpx --version 2>/dev/null | head -1)"
  echo "compute-runtime=$(dpkg-query -W -f='${Version}' libze-intel-gpu1 2>/dev/null || echo unknown)"
  echo "level-zero=$(dpkg-query -W -f='${Version}' libze1 2>/dev/null || echo unknown)"
  echo "selector=$SEL reps_ms=$REPSMS lane_pids=$QUANT_PIDS"
  echo "binary=$(sha256sum "$LAB/build/persistent_proto" | cut -c1-16)"
  sycl-ls 2>/dev/null | grep -m1 "level_zero:gpu" || true
} > "$OUT/stack.txt" 2>&1
cat "$OUT/stack.txt"

# --- lane coordination: pause the active lanes for the window ---
PAUSED=""
for pid in $QUANT_PIDS; do
  if kill -0 "$pid" 2>/dev/null; then
    kill -STOP "$pid" && { echo "paused lane pid=$pid" | tee -a "$OUT/stack.txt"; PAUSED="$PAUSED $pid"; }
  else
    echo "lane pid=$pid not running (no pause)" | tee -a "$OUT/stack.txt"
  fi
done

echo "=== PROBE-1 $(probe) s  $(date -u +%FT%TZ)"
echo "=== PROBE-2 $(probe) s  $(date -u +%FT%TZ)"

run_pass() { # <pass#>
  local pass="$1"
  echo "--- PROBE pre-pass$pass: $(probe) s $(date -u +%FT%TZ)"
  timeout 1800 "$LAB/build/persistent_proto" --device "$SEL" \
      --reps-ms "$REPSMS" --csv "$OUT/pass${pass}.csv" \
      > "$OUT/pass${pass}.log" 2>&1
  local rc=$?
  echo "--- pass$pass rc=$rc end=$(date -u +%FT%TZ) csv_rows=$(grep -c '^CSVPRE,' "$OUT/pass${pass}.csv" 2>/dev/null || echo 0)"
  return $rc
}

FAIL=0
run_pass 1 || FAIL=1
run_pass 2 || FAIL=1

echo "=== PROBE-POST $(probe) s  $(date -u +%FT%TZ)"

# --- resume the lanes ---
for pid in $PAUSED; do
  kill -CONT "$pid" 2>/dev/null && echo "resumed lane pid=$pid" | tee -a "$OUT/stack.txt"
done

# --- parse + gate ---
python3 - "$OUT" << 'PYEOF'
import csv, sys, os, re
out = sys.argv[1]
# window classification from probes.log (QUIET = 2 consecutive <= 6.2 s)
probes = []
with open(os.path.join(out, "probes.log")) as f:
    for line in f:
        m = re.search(r"probe=([\d.]+)s", line)
        if m: probes.append(float(m.group(1)))
quiet = len(probes) >= 2 and all(p <= 6.2 for p in probes[-2:])
print(f"window: probes={probes} -> {'QUIET' if quiet else 'DEGRADED (re-stamp, no verdict)'}")

def load(pass_n):
    rows = {}
    p = os.path.join(out, f"pass{pass_n}.csv")
    if not os.path.exists(p): return rows
    with open(p) as f:
        for r in csv.reader(f):
            if r and r[0] == "CSVPRE":
                rows[r[1]] = dict(reps=int(r[4]), launches=int(r[5]),
                                  med=float(r[7]), wall=float(r[12]),
                                  wbytes=int(r[13]), gbps=float(r[14]))
    return rows

p1, p2 = load(1), load(2)
def ratio(a, b, rows):
    if a in rows and b in rows and rows[b]["wall"] > 0:
        return rows[a]["wall"] / rows[b]["wall"]
    return None

print("\n== A/B (wall = host submit+wait loop; rep = one token's role) ==")
for arm in ["R_percall", "R_persistent", "R_percall_fused2k", "E_percall",
            "E_persistent", "C_percall", "C_persistent"]:
    l1 = p1.get(arm); l2 = p2.get(arm)
    if l1 and l2:
        print(f"{arm:18s} pass1 wall={l1['wall']:9.2f}us  pass2 wall={l2['wall']:9.2f}us"
              f"  dev med={l1['med']:9.2f}/{l2['med']:9.2f}us")
for name, a, b in [("R", "R_percall", "R_persistent"),
                   ("E", "E_percall", "E_persistent"),
                   ("C", "C_percall", "C_persistent")]:
    r1, r2 = ratio(a, b, p1), ratio(a, b, p2)
    if r1 and r2:
        print(f"{name} ratio (per-call/persistent): pass1={r1:.2f}x pass2={r2:.2f}x"
              f"  spread={abs(r1-r2)/max(r1,r2)*100:.1f}pp")

# control drift gate (per-call arms, pass1 vs pass2 med)
drift_ok = True
for arm in ["R_percall", "E_percall", "C_percall"]:
    if arm in p1 and arm in p2:
        d = abs(p1[arm]["med"] - p2[arm]["med"]) / max(p1[arm]["med"], 1e-9)
        print(f"drift {arm}: {d*100:.1f}% {'OK' if d <= 0.10 else 'FAIL (>10%)'}")
        if d > 0.10: drift_ok = False

# verdict (pre-registered): combined in-graph wall ratio >= 1.5x
rc = ratio("C_percall", "C_persistent", p1)
rc2 = ratio("C_percall", "C_persistent", p2)
if rc is not None and rc2 is not None and quiet and drift_ok:
    r = min(rc, rc2)
    print(f"\nVERDICT (pre-registered, combined >= 1.5x, QUIET window, drift OK): "
          f"{'GO' if r >= 1.5 else 'NO-GO'} ({r:.2f}x worst-pass)")
else:
    print(f"\nVERDICT: pending — quiet={quiet} drift_ok={drift_ok} "
          f"ratios=({rc},{rc2})")
PYEOF
echo "=== DONE rc=$FAIL out=$OUT"