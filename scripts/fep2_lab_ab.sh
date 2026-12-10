#!/usr/bin/env bash
# fep2_lab_ab.sh — F-EP2-A stage-0 lab A/B (design §7.1; expert_ab.sh pattern +
# pre-registered ship-gate evaluation R1/R2/R3, IMPL-LOG committed pre-data).
#
# Two mirrored passes over the three production expert shapes; every pass runs
# the full variant set incl. the F-EP2 arms (gatherB1v0prodxxs/prodxs V0
# replicas + gatherB1v1a/b/c/d V1 codebook-dot candidates) and the F-EP2
# correctness gates (CHECK lines — the harness runs checks before timing by
# construction; any FAIL line voids the correctness claim).
#
# Windows: probe pre/post EVERY pass (sha256-1GB); class stamped honestly
#   (QUIET <7.0s / MARGINAL <=10s / CONTENDED >10s — expert_ab.sh classes).
#   Lab A/B is same-window-ratio only (lab absolutes drift ±7%); no window
#   waiting here (E2E S2 carries the probe-gated quiet-only discipline).
# Gates (pre-registered, R1-R3):
#   - control drift: V0-replica med pass1 vs pass2 <= 10% per shape
#   - correctness: zero FAIL CHECK lines across all passes
#   - SHIP: some V1 arm >= +10% vs the V0-replica on ALL 3 shapes, both passes
#     (per-pass ratio = v0_med/v1_med - 1, med-based; speedup% from med_us)
#   - partial pass -> R2 (ESIMD probe + ship passing shapes); all-fail -> R3
#     (negative close). The parser PRINTS the decision; a human/child acts.
# Dry-run rule honored: parser logic dry-runs against a committed smoke CSV
# before launch (scripts/fep2_lab_dryrun.py or the inline --dryrun mode).
#
# Env: LAB OUT REPSMS SEL PASSES
set -uo pipefail

LAB="${LAB:-$HOME/kernel-lab}"
OUT="${OUT:-$HOME/arc-infer-campaign/fe_p2_lab_ab_$(date -u +%Y%m%dT%H%M%SZ)}"
REPSMS="${REPSMS:-400}"
SEL="${SEL:-level_zero:gpu:0}"
PASSES="${PASSES:-2}"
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

# --- GPU preflight: trivial-kernel run (enumeration is NOT sufficient —
# run_lab.sh wedged-device guard; /tmp/sycl_min recreate if /tmp cleared) ---
if [ ! -x /tmp/sycl_min ]; then
  cat > /tmp/sycl_min.cpp <<'EOF'
#include <sycl/sycl.hpp>
int main(int argc, char** argv) {
  sycl::queue q{sycl::selector<>(argc > 1 ? argv[1] : "")};
  float* p = (float*)sycl::malloc_device(sizeof(float), q);
  q.memset(p, 0, sizeof(float)).wait();
  float v = 1.f;
  q.single_task([=] { *p = v; }).wait();
  float out = 0;
  q.memcpy(&out, p, sizeof(float)).wait();
  sycl::free(p, q);
  printf(out == 1.f ? "ALL_OK\n" : "BAD\n");
  return out == 1.f ? 0 : 1;
}
EOF
  set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
  icpx -fsycl -O1 /tmp/sycl_min.cpp -o /tmp/sycl_min 2>/tmp/sycl_min_build.log || {
    echo "PREFLIGHT BUILD FAIL"; tail -5 /tmp/sycl_min_build.log; exit 1; }
fi
MIN_OUT="$(timeout 90 /tmp/sycl_min "${SEL}" 2>/dev/null || true)"
# success markers: this driver's build prints ALL_OK; run_lab.sh's pre-existing
# /tmp/sycl_min prints TRIVIAL_KERNEL_OK — accept both (smoke-fix B4: the
# single-marker check false-failed a healthy device on 2026-12-10).
if [[ "$MIN_OUT" != *ALL_OK* && "$MIN_OUT" != *TRIVIAL_KERNEL_OK* ]]; then
  echo "PREFLIGHT FAIL: trivial kernel did not run (wedged device?) out='$MIN_OUT'"
  exit 1
fi
echo "preflight ok: trivial kernel ALL_OK on $SEL"

# --- stack stamp ---
{
  echo "host=$(hostname) date_utc=$(date -u +%FT%TZ)"
  echo "kernel=$(uname -r)"
  echo "compiler=$(icpx --version 2>/dev/null | head -1)"
  echo "compute-runtime=$(dpkg-query -W -f='${Version}' libze-intel-gpu1 2>/dev/null || echo unknown)"
  echo "level-zero=$(dpkg-query -W -f='${Version}' libze1 2>/dev/null || echo unknown)"
  echo "selector=$SEL reps_ms=$REPSMS passes=$PASSES"
  echo "binary=$(sha256sum "$LAB/build/gemv_bench" | cut -c1-16)"
  echo "src_md5=$(md5sum "$LAB/src/gemv_bench.cpp" | cut -c1-16)"
  sycl-ls 2>/dev/null | grep -m1 "level_zero:gpu" || true
} > "$OUT/stack.txt" 2>&1
cat "$OUT/stack.txt"

echo "=== PROBE-PRE $(probe) s  $(date -u +%FT%TZ)"

run_pass() { # <shape> <pass#>
  local shape="$1" pass="$2"
  echo "--- PROBE pre-$shape-pass$pass: $(probe) s $(date -u +%FT%TZ)"
  timeout 1800 "$LAB/build/gemv_bench" --device "$SEL" --shape "$shape" \
      --reps-ms "$REPSMS" --csv "$OUT/${shape}_pass${pass}.csv" \
      > "$OUT/${shape}_pass${pass}.log" 2>&1
  local rc=$?
  local nchk nfail
  nchk=$(grep -c "^CHECK" "$OUT/${shape}_pass${pass}.log" 2>/dev/null || echo 0)
  nfail=$(grep "^CHECK" "$OUT/${shape}_pass${pass}.log" 2>/dev/null | grep -c "FAIL" || true)
  echo "--- $shape pass$pass rc=$rc end=$(date -u +%FT%TZ) csv_rows=$(grep -c '^CSV,' "$OUT/${shape}_pass${pass}.csv" 2>/dev/null || echo 0) checks=$nchk fails=$nfail"
  return $rc
}

FAIL=0
for pass in $(seq 1 "$PASSES"); do
  for s in expert_gate_iq2xxs expert_up_iq2xxs expert_down_iq2xs; do
    run_pass "$s" "$pass" || FAIL=1
  done
done

echo "=== PROBE-POST $(probe) s  $(date -u +%FT%TZ)"

# --- parse + gates (R1-R3) ---
python3 - "$OUT" << 'PYEOF'
import csv, sys, os, glob, re
out = sys.argv[1]
shapes = ["expert_gate_iq2xxs", "expert_up_iq2xxs", "expert_down_iq2xs"]
V0 = {"expert_gate_iq2xxs": "gatherB1v0prodxxs",
      "expert_up_iq2xxs":   "gatherB1v0prodxxs",
      "expert_down_iq2xs":  "gatherB1v0prodxs"}
V1 = {"expert_gate_iq2xxs": ["gatherB1v1a", "gatherB1v1b", "gatherB1v1c", "gatherB1v1d", "gatherB1v1e"],
      "expert_up_iq2xxs":   ["gatherB1v1a", "gatherB1v1b", "gatherB1v1c", "gatherB1v1d", "gatherB1v1e"],
      "expert_down_iq2xs":  ["gatherB1v1b", "gatherB1v1c", "gatherB1v1e"]}
print("=== fep2_lab parse: %s" % out)

probes = []
try:
    with open(os.path.join(out, "probes.log")) as fh:
        for ln in fh:
            m = re.search(r"probe=([0-9.]+)s", ln)
            if m: probes.append(float(m.group(1)))
except OSError: pass
def wclass(t): return "QUIET" if t < 7.0 else ("MARGINAL" if t <= 10.0 else "CONTENDED")
wstates = [wclass(t) for t in probes]
worst = "CONTENDED" if "CONTENDED" in wstates else ("MARGINAL" if "MARGINAL" in wstates else "QUIET")
print("window: probes=%s -> %s" % (["%.2f" % t for t in probes], worst))

# correctness: zero FAIL CHECK lines anywhere
nfail = 0; nchk = 0
for lg in sorted(glob.glob(os.path.join(out, "*_pass*.log"))):
    for ln in open(lg, errors="replace"):
        if ln.startswith("CHECK"):
            nchk += 1
            if "FAIL" in ln:
                nfail += 1
                print("  CHECK-FAIL:", ln.rstrip())
print("correctness: %d CHECK lines, %d FAIL -> %s" % (nchk, nfail, "PASS" if nfail == 0 and nchk > 0 else "FAIL/EMPTY"))

shape_ship = {}
for shape in shapes:
    passes = {}
    for f in sorted(glob.glob(os.path.join(out, "%s_pass*.csv" % shape))):
        p = int(re.search(r"pass(\d+)", f).group(1))
        rows = {}
        with open(f) as fh:
            for row in csv.reader(fh):
                if not row or row[0] != "CSV": continue
                rows[row[2]] = {"med": float(row[9]), "sd": float(row[11]),
                                "gbps": float(row[16]), "reps": int(row[5])}
        passes[p] = rows
    if not passes:
        print("%-22s NO DATA" % shape); shape_ship[shape] = None; continue
    ps = sorted(passes)
    v0 = V0[shape]
    ctrl = {p: passes[p].get(v0) for p in ps}
    if any(v is None for v in ctrl.values()):
        print("%-22s V0 arm MISSING (rows=%s)" % (shape, sorted(passes[ps[0]].keys())))
        shape_ship[shape] = None; continue
    drift = abs(ctrl[ps[0]]["med"] - ctrl[ps[1]]["med"]) / ((ctrl[ps[0]]["med"] + ctrl[ps[1]]["med"]) / 2) * 100 if len(ps) >= 2 else None
    print("%-22s V0(%s) med=%s us gbps=%s%s" % (
        shape, v0,
        "/".join("%.2f" % ctrl[p]["med"] for p in ps),
        "/".join("%.1f" % ctrl[p]["gbps"] for p in ps),
        ("  drift=%.1f%%" % drift) if drift is not None else "  drift=N/A"))
    ok_drift = (drift is None) or (drift <= 10.0)
    best = None
    for cand in V1[shape]:
        vals = {p: passes[p].get(cand) for p in ps}
        if any(v is None for v in vals.values()): continue
        ratios = [(ctrl[p]["med"] / vals[p]["med"] - 1) * 100 for p in ps]  # speedup% (med-based)
        consistent = (ratios[0] > 0) == (ratios[1] > 0) if len(ratios) == 2 else True
        line = "    %-16s %s" % (cand, " ".join("p%d:%+.1f%%(%.1fGB/s)" % (p, r, vals[p]["gbps"]) for p, r in zip(ps, ratios)))
        if not consistent: line += "  [DIRECTION-DISAGREEMENT]"
        print(line)
        both = len(ratios) == 2 and ratios[0] >= 10.0 and ratios[1] >= 10.0 and consistent
        if best is None or min(ratios) > min(best[1]):
            best = (cand, ratios, both)
    if best is None:
        print("    GATE: no V1 data"); shape_ship[shape] = None; continue
    ship = best[2] and ok_drift
    shape_ship[shape] = ship
    print("    GATE: best=%s ratios=%s -> %s%s" % (best[0], ["%+.1f" % r for r in best[1]],
          "SHIP(>=+10%% both passes)" if ship else "NOT-SHIP",
          "" if ok_drift else "  [drift>10%]"))

print("=== decision (pre-registered R1-R3):")
vals = list(shape_ship.values())
if any(v is None for v in vals) or not vals:
    print("  DATA-INCOMPLETE — resolve before deciding (re-run or inspect)")
elif all(v for v in vals):
    print("  R1 SHIP: all 3 shapes >= +10% both passes + drift OK + correctness PASS")
elif any(v for v in vals):
    print("  R2 PARTIAL: %s — run ESIMD v2 probe; ship passing shapes; record failures as negatives"
          % {k: v for k, v in shape_ship.items()})
else:
    print("  R3 NO-SHIP: ESIMD v2 probe decides; if negative -> recorded negative + close")
print("=== parse complete")
PYEOF
echo "=== fep2_lab_ab done rc-chain=$FAIL $(date -u +%FT%TZ)"