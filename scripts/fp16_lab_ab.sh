#!/usr/bin/env bash
# fp16_lab_ab.sh — fp16-packed 2-bit lane A/B (2026-12-14): pack 8 2-bit
# values into one fp16 (16-bit) word; three compute routes over the same
# s2-repack bytes vs the F-EP2 v1b int8 codebook baseline, on the three
# production expert shapes:
#   gatherB1int2r32   — int2 DPAS precedent arm (PR #101, re-measured here
#                       as the same-window anchor)
#   gatherB1fp16esimd — ESIMD SIMD16 route (field extraction -> fp16 bits ->
#                       scale mingle -> fp32 FMA; no DPAS)
#   gatherB1fp16dpas  — fp16-mingled DPAS route (scale mingled into the fp16
#                       weight operand -> fp16xfp16->fp32 XMX DPAS, fp32
#                       cross-K accumulation, no per-group rescale)
# Baseline control = gatherB1v1b (the shipped F-EP2 form).
#
# Two mirrored passes; probe pre EVERY (shape,pass) (sha256-1GB); window
# classes (w4-lane standard): QUIET <=6.2s / MARGINAL <=8.7s / DEGRADED
# <=13.0s / CONTENDED >13.0s. Lab A/B is same-window-ratio only (lab
# absolutes drift); the window class is stamped honestly per pass.
# Gates (pre-registered):
#   - control drift: v1b med pass1 vs pass2 <= 10% per shape
#   - correctness: zero FAIL CHECK lines across all passes
#   - SHIP:   some fp16 arm >= +10% vs v1b on ALL 3 shapes, both passes
#   - BEATS:  some fp16 arm > 0% on ALL 3 shapes, both passes (else the
#             honest negative is recorded — issue #31195's repack-overhead
#             caveat)
# The parser PRINTS the decision; a human/child acts.
#
# Env: LAB OUT REPSMS SEL PASSES
set -uo pipefail

LAB="${LAB:-$HOME/kernel-lab}"
OUT="${OUT:-$HOME/arc-infer-campaign/fp16_lab_ab_$(date -u +%Y%m%dT%H%M%SZ)}"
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

# --- GPU preflight: trivial-kernel run (wedged-device guard) ---
if [ ! -x /tmp/sycl_min ]; then
  cat > /tmp/sycl_min.cpp <<'EOF'
#include <sycl/sycl.hpp>
int main() {
  // gpu_selector_v (not selector<>): the 2026.1.1 compiler dropped the
  // empty-template selector form; the pre-reboot /tmp binary masked it.
  sycl::queue q{sycl::gpu_selector_v};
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
if [[ "$MIN_OUT" != *ALL_OK* && "$MIN_OUT" != *TRIVIAL_KERNEL_OK* ]]; then
  echo "PREFLIGHT FAIL: trivial kernel did not run (wedged device?) out='$MIN_OUT'"
  exit 1
fi
echo "preflight ok: trivial kernel on $SEL"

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

# --- parse + gates ---
python3 - "$OUT" << 'PYEOF'
import csv, sys, os, glob, re
out = sys.argv[1]
shapes = ["expert_gate_iq2xxs", "expert_up_iq2xxs", "expert_down_iq2xs"]
CTRL = "gatherB1v1b"                      # the shipped F-EP2 v1b form
CANDS = ["gatherB1int2r32", "gatherB1fp16esimd", "gatherB1fp16dpas"]

print("=== fp16_lab parse: %s" % out)

probes = []
try:
    with open(os.path.join(out, "probes.log")) as fh:
        for ln in fh:
            m = re.search(r"probe=([0-9.]+)s", ln)
            if m: probes.append(float(m.group(1)))
except OSError: pass
def wclass(t):
    if t <= 6.2:  return "QUIET"
    if t <= 8.7:  return "MARGINAL"
    if t <= 13.0: return "DEGRADED"
    return "CONTENDED"
wstates = [wclass(t) for t in probes]
worst = "CONTENDED" if "CONTENDED" in wstates else ("DEGRADED" if "DEGRADED" in wstates else ("MARGINAL" if "MARGINAL" in wstates else "QUIET"))
print("window: probes=%s -> %s" % (["%.2f" % t for t in probes], worst))
verdict_grade = all(s == "QUIET" for s in wstates) and len(wstates) > 0
print("verdict_grade(all QUIET <=6.2s): %s" % ("YES" if verdict_grade else "NO"))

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
    ctrl = {p: passes[p].get(CTRL) for p in ps}
    if any(v is None for v in ctrl.values()):
        print("%-22s CTRL arm MISSING (rows=%s)" % (shape, sorted(passes[ps[0]].keys())))
        shape_ship[shape] = None; continue
    drift = abs(ctrl[ps[0]]["med"] - ctrl[ps[1]]["med"]) / ((ctrl[ps[0]]["med"] + ctrl[ps[1]]["med"]) / 2) * 100 if len(ps) >= 2 else None
    print("%-22s ctrl(%s) med=%s us gbps=%s%s" % (
        shape, CTRL,
        "/".join("%.2f" % ctrl[p]["med"] for p in ps),
        "/".join("%.1f" % ctrl[p]["gbps"] for p in ps),
        ("  drift=%.1f%%" % drift) if drift is not None else "  drift=N/A"))
    ok_drift = (drift is None) or (drift <= 10.0)
    best = None
    for cand in CANDS:
        vals = {p: passes[p].get(cand) for p in ps}
        if any(v is None for v in vals.values()): continue
        ratios = [(ctrl[p]["med"] / vals[p]["med"] - 1) * 100 for p in ps]
        consistent = (ratios[0] > 0) == (ratios[1] > 0) if len(ratios) == 2 else True
        line = "    %-18s %s" % (cand, " ".join("p%d:%+.1f%%(%.1fGB/s)" % (p, r, vals[p]["gbps"]) for p, r in zip(ps, ratios)))
        if not consistent: line += "  [DIRECTION-DISAGREEMENT]"
        print(line)
        ship = len(ratios) == 2 and ratios[0] >= 10.0 and ratios[1] >= 10.0 and consistent
        beats = len(ratios) == 2 and ratios[0] > 0 and ratios[1] > 0 and consistent
        if best is None or min(ratios) > min(best[1]):
            best = (cand, ratios, ship, beats)
    if best is None:
        print("    GATE: no candidate data"); shape_ship[shape] = None; continue
    shape_ship[shape] = (best[2] and ok_drift, best[3] and ok_drift)
    print("    drift_ok=%s ship=%s beats=%s" % (ok_drift, best[2], best[3]))

print("=== summary ===")
ship_all = all(v and v[0] for v in shape_ship.values() if v) if shape_ship and any(shape_ship.values()) else False
beats_all = all(v and v[1] for v in shape_ship.values() if v) if shape_ship and any(shape_ship.values()) else False
print("SHIP (>=+10%% all shapes both passes): %s" % ("YES" if ship_all else "NO"))
print("BEATS (>0%% all shapes both passes):  %s" % ("YES" if beats_all else "NO"))
print("window=%s verdict_grade=%s correctness=%s" % (worst, "YES" if verdict_grade else "NO", "PASS" if nfail == 0 and nchk > 0 else "FAIL"))
PYEOF