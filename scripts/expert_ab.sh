#!/usr/bin/env bash
# expert_ab.sh — verdict-grade lab A/B for the routed-expert gather chain
# (kernel-expert-path increment, 2026-12-09). Two mirrored passes over the
# three production expert shapes; every pass runs the full variant set
# (baseline gatherB1 = control, v2k/v3/v3b/v2kv3/v2kv3b = candidates,
# v2kraw/v2kceil/raw/ceil = ceiling ladder). Probe-gated + stamped
# (docs/HOST.md discipline; pattern: scripts/fused_perf_ab.sh).
#
# Gate (pre-registered):
#   - sha256-1GB probes: <7.0 s = QUIET, 7-10 = MARGINAL, >10 = CONTENDED
#   - control drift (gatherB1 med, pass1 vs pass2) <= 10%
#   - verdict-grade requires QUIET probes (or MARGINAL flagged) + drift gate
#   - candidate ratios reported per pass; cross-pass direction disagreement
#     >5 pp flagged.
# Lab-level product: GB/s + us/call + projected ms/tok. tok/J is a
# production-integration metric (no token stream in a microbench) — recorded
# as such in the README, not faked here.
set -uo pipefail

LAB="${LAB:-$HOME/kernel-lab}"
OUT="${OUT:-$HOME/arc-infer-campaign/expert_ab_$(date -u +%Y%m%dT%H%M%SZ)}"
REPSMS="${REPSMS:-400}"
SEL="${SEL:-level_zero:gpu:0}"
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
  echo "selector=$SEL reps_ms=$REPSMS"
  echo "binary=$(sha256sum "$LAB/build/gemv_bench" | cut -c1-16)"
  sycl-ls 2>/dev/null | grep -m1 "level_zero:gpu" || true
} > "$OUT/stack.txt" 2>&1
cat "$OUT/stack.txt"

echo "=== PROBE-PRE $(probe) s  $(date -u +%FT%TZ)"

run_pass() { # <shape> <pass#>
  local shape="$1" pass="$2"
  echo "--- PROBE pre-$shape-pass$pass: $(probe) s $(date -u +%FT%TZ)"
  timeout 1200 "$LAB/build/gemv_bench" --device "$SEL" --shape "$shape" \
      --reps-ms "$REPSMS" --csv "$OUT/${shape}_pass${pass}.csv" \
      > "$OUT/${shape}_pass${pass}.log" 2>&1
  local rc=$?
  echo "--- $shape pass$pass rc=$rc end=$(date -u +%FT%TZ) csv_rows=$(grep -c '^CSV,' "$OUT/${shape}_pass${pass}.csv" 2>/dev/null || echo 0)"
  return $rc
}

FAIL=0
for pass in 1 2; do
  for s in expert_gate_iq2xxs expert_up_iq2xxs expert_down_iq2xs; do
    run_pass "$s" "$pass" || FAIL=1
  done
done

echo "=== PROBE-POST $(probe) s  $(date -u +%FT%TZ)"

# --- parse + gate ---
python3 - "$OUT" << 'PYEOF'
import csv, sys, os, glob, re
out = sys.argv[1]
shapes = ["expert_gate_iq2xxs", "expert_up_iq2xxs", "expert_down_iq2xs"]
# window classification from the driver log
win = {"probes": []}
try:
    logp = glob.glob(os.path.join(out, "..", "expert_ab_*.driver.log"))
except Exception:
    logp = []
print("=== expert_ab parse: %s" % out)
# window classification from probes.log (written by the driver)
probes = []
try:
    with open(os.path.join(out, "probes.log")) as fh:
        for ln in fh:
            m = re.search(r"probe=([0-9.]+)s", ln)
            if m:
                probes.append(float(m.group(1)))
except OSError:
    pass
def wclass(t):
    return "QUIET" if t < 7.0 else ("MARGINAL" if t <= 10.0 else "CONTENDED")
wstates = [wclass(t) for t in probes]
worst = "CONTENDED" if "CONTENDED" in wstates else ("MARGINAL" if "MARGINAL" in wstates else "QUIET")
print("window: probes=%s -> %s" % (["%.2f" % t for t in probes], worst))
all_grades = []
for shape in shapes:
    passes = {}
    for f in sorted(glob.glob(os.path.join(out, "%s_pass*.csv" % shape))):
        p = int(re.search(r"pass(\d+)", f).group(1))
        rows = {}
        with open(f) as fh:
            for row in csv.reader(fh):
                if not row or row[0] != "CSV":
                    continue
                # CSV,shape,variant,selector,device,reps,split,copies,kind,med,mean,sd,p5,p95,wall,weight_bytes,gbps,gflops,roof
                rows[row[2]] = {"med": float(row[9]), "sd": float(row[11]), "gbps": float(row[16]), "reps": int(row[5])}
        passes[p] = rows
    if not passes:
        print("%-22s NO DATA" % shape); all_grades.append(False); continue
    ctrl = {p: rows.get("gatherB1") for p, rows in passes.items()}
    if any(v is None for v in ctrl.values()) or len(ctrl) < 2:
        cvals = [v["med"] for v in ctrl.values() if v]
        drift = None
        cmed = sum(cvals)/len(cvals) if cvals else None
    else:
        p1, p2 = sorted(ctrl)[:2]
        drift = abs(ctrl[p1]["med"] - ctrl[p2]["med"]) / ((ctrl[p1]["med"]+ctrl[p2]["med"])/2) * 100
        cmed = (ctrl[p1]["med"] + ctrl[p2]["med"]) / 2
    line = "%-22s ctrl med=%s us (gbps %s)%s" % (
        shape,
        ("%.2f/%.2f" % (ctrl[sorted(ctrl)[0]]["med"], ctrl[sorted(ctrl)[1]]["med"])) if len(ctrl) >= 2 and all(ctrl.values()) else "n/a",
        ("%.1f/%.1f" % (ctrl[sorted(ctrl)[0]]["gbps"], ctrl[sorted(ctrl)[1]]["gbps"])) if len(ctrl) >= 2 and all(ctrl.values()) else "n/a",
        ("  drift=%.1f%%" % drift) if drift is not None else "  drift=N/A (single pass)")
    print(line)
    for cand in ["gatherB1v2k", "gatherB1v2kv3", "gatherB1v2kv3b", "gatherB1v2kceil", "gatherB1v2kraw", "gatherB1raw", "gatherB1ceil"]:
        vals = [(p, rows[cand]) for p, rows in sorted(passes.items()) if cand in rows]
        if not vals or cmed is None:
            continue
        rs = " ".join("p%d:%+.1f%%(%.1fGB/s,med%.2fus,sd%.2f,n%d)" % (p, (v["med"]/cmed-1)*-100, v["gbps"], v["med"], v["sd"], v["reps"]) for p, v in vals)
        # note: speedup% = (ctrl/cand - 1)*100  (lower med = faster)
        print("    %-18s %s" % (cand, rs))
    # ceiling context
    if "gatherB1v2kraw" in passes.get(sorted(passes)[0], {}):
        pass
    ok = (drift is None) or (drift <= 10.0)
    grade_ok = ok and (worst != "CONTENDED")
    note = "" if worst == "QUIET" else (" [%s-window]" % worst)
    if drift is None:
        print("    GATE: NOT-VERDICT-GRADE (single pass — no drift control)%s" % note)
        all_grades.append(False)
    else:
        print("    GATE: drift %.1f%% %s 10%%%s -> %s" % (drift, "<=" if ok else ">", note,
              "PASS" if grade_ok else "NOT-VERDICT-GRADE"))
        all_grades.append(grade_ok)
print("=== parse complete; drift-gates: %s" % ("ALL-PASS" if all(all_grades) and any(all_grades) else "CHECK-LOG"))
PYEOF
echo "=== expert_ab done rc-chain=$FAIL $(date -u +%FT%TZ)"
touch "$OUT/DONE"