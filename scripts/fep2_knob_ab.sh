#!/usr/bin/env bash
# fep2_knob_ab.sh — F1: verdict-grade SAME-BINARY knob A/B (pre-registered
# IMPL-LOG D12, 2026-12-11). Isolates the dot's runtime effect from the
# cross-binary rebuild confound (D11): ONE binary (post-patch 5b2666507),
# GGML_SYCL_FEP2=1 vs =0, interleaved 3 pairs (6 arms), r=3, per-arm probe
# pre+post, probe-gated acquisition.
#
# Rules (PRE-REGISTERED before data — D12):
#   acquisition: 2 consecutive probes <= 6.2s (QUIET); deadline 20 min
#                else DEFER rc=2 (rc=2 DEFERRED is a valid outcome)
#   VERDICT-GRADE-F1 iff EVERY arm probe-post <= 6.2s (zero MARGINAL
#                tolerated) AND the knob1-knob0 delta direction is consistent
#                across all 3 pairs.
#   violating arm -> re-run ONCE (max 1 re-run total; the re-run REPLACES the
#                original for the verdict — pre-registered, both samples on
#                record). No window-shopping beyond this campaign.
#   rc: 0 = ran + attribution RESOLVED (directional verdict; carries the
#       window stamp), 2 = DEFERRED (no window), 3 = ran + UNRESOLVED.
# Energy sampler NOT run here (attribution instrument, not a product number).
set -uo pipefail
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
T="${TREE:-$HOME/llama.cpp_mainline}/build-sycl/bin"
M="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
OUT="${OUT:-$HOME/arc-infer-fep2/knob-ab-r3}"
QUIET="${QUIET_PROBE:-6.2}"
WAIT_MIN="${WAIT_MINUTES:-20}"
POLL_S="${POLL_S:-60}"
ARM_TIMEOUT="${ARM_TIMEOUT:-300}"
mkdir -p "$OUT"
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }
classify() { awk -v v="$1" 'BEGIN{ if (v+0 <= 6.2) print "QUIET"; else if (v+0 <= 8.7) print "MARGINAL"; else if (v+0 <= 13.0) print "DEGRADED"; else print "CONTENDED"; }'; }

{
  echo "F1 knob-ab start $(date -u +%FT%TZ) binary=$T/llama-bench"
  sha256sum "$T/llama-bench" 2>/dev/null
  echo "model=$M rules=D12 (pre-registered): acquisition 2x<=${QUIET}s, deadline ${WAIT_MIN}min, 3 interleaved pairs r=3, verdict = all-arms-QUIET + direction-consistent"
} > "$OUT/progress.log"
: > "$OUT/arms.log"
echo "label,knob,ts,probe_pre,probe_post,class,tg128" > "$OUT/arm_index.csv"

# --- wait phase ---
DEADLINE=$(( $(date +%s) + WAIT_MIN * 60 ))
consec=0
while :; do
  p="$(probe)"
  echo "[$(date -u +%FT%TZ)] wait-probe ${p}s class=$(classify "$p") (consec=$consec)" >> "$OUT/probes.log"
  if awk "BEGIN{exit !($p <= $QUIET)}"; then consec=$((consec + 1)); else consec=0; fi
  if [ "$consec" -ge 2 ]; then log "QUIET window acquired ($(classify "$p") probes consecutive) — launching F1"; break; fi
  now=$(date +%s)
  if [ "$now" -ge "$DEADLINE" ]; then
    log "DEFERRED (rc=2): no quiet window by deadline; last probe ${p}s class=$(classify "$p")"
    echo 2 > "$OUT/f1.done"
    exit 2
  fi
  sleep "$POLL_S"
done

run_arm() { # <label> <knob>
  local label="$1" knob="$2"
  local pre post tg
  pre="$(probe)"
  echo "[$(date -u +%FT%TZ)] ARM $label (knob=$knob) probe-pre=${pre}s class=$(classify "$pre")" >> "$OUT/probes.log"
  GGML_SYCL_FEP2=$knob timeout "$ARM_TIMEOUT" "$T/llama-bench" -m "$M" -r 3 -ngl 99 -fa 1 -p 0 -n 128 2>&1 \
    | grep -a "tg128" | head -1 | sed "s/^/[$label] /" >> "$OUT/arms.log"
  post="$(probe)"
  tg="$(grep -a "^\[$label\]" "$OUT/arms.log" | tail -1 | grep -oE '[0-9]+\.[0-9]+ ± [0-9.]+' | grep -oE '^[0-9.]+')"
  echo "$label,$knob,$(date -u +%FT%TZ),$pre,$post,$(classify "$post"),${tg:-NA}" >> "$OUT/arm_index.csv"
  log "ARM $label done probe-post=${post}s class=$(classify "$post") tg=${tg:-NA}"
}

# --- 3 interleaved pairs ---
for pair in 1 2 3; do
  run_arm "k1-p$pair" 1
  run_arm "k0-p$pair" 0
done

# --- band-violation re-run (pre-registered: once per violator, max 1 total) ---
viol=$(awk -F, 'NR>1 && $6 != "QUIET" {print $1; exit}' "$OUT/arm_index.csv")
if [ -n "$viol" ]; then
  knob=$(awk -F, -v L="$viol" '$1==L {print $2}' "$OUT/arm_index.csv")
  log "ARM-BAND violation: $viol — re-running ONCE (knob=$knob, label ${viol}-b2; pre-registered replacement)"
  run_arm "${viol}-b2" "$knob"
fi

# --- verdict (pre-registered D12) ---
python3 - "$OUT" <<'PYEOF'
import sys, csv, os
out = sys.argv[1]
BAND = 6.2
rows = list(csv.DictReader(open(os.path.join(out, "arm_index.csv"))))
final = {}   # label -> row; -b2 rows REPLACE their base (pre-registered)
for r in rows:
    lab = r["label"]
    if lab.endswith("-b2"):
        final[lab[:-3]] = r
    else:
        final.setdefault(lab, r)
viols = [r["label"] for r in final.values() if r["class"] != "QUIET" or r["tg128"] == "NA"]
pairs = []
for p in (1, 2, 3):
    k1 = final.get(f"k1-p{p}"); k0 = final.get(f"k0-p{p}")
    if k1 and k0 and k1["tg128"] != "NA" and k0["tg128"] != "NA":
        d = float(k1["tg128"]) - float(k0["tg128"])
        pairs.append((p, float(k1["tg128"]), float(k0["tg128"]), d))
print(f"F1 verdict inputs: {len(final)} final arms, {len(pairs)} valid pairs, band={BAND}s")
for p, a, b, d in pairs:
    print(f"  pair{p}: knob1={a:.2f} knob0={b:.2f} delta={d:+.2f} ({d/b*100:+.1f}%)")
if viols:
    print(f"== F1: UNRESOLVED (ARM-BAND: {viols} not QUIET after the pre-registered re-run budget) — rc=3")
    print("   (window/noise blocked the attribution instrument — D11/D12; retry on a later quiet window)")
    open(os.path.join(out, "f1.done"), "w").write("3")
    sys.exit(3)
if len(pairs) < 3:
    print("== F1: UNRESOLVED (missing arm data) — rc=3")
    open(os.path.join(out, "f1.done"), "w").write("3")
    sys.exit(3)
signs = [d > 0 for _, _, _, d in pairs]
consistent = all(signs) or all(not s for s in signs)
mean_delta = sum(d for _, _, _, d in pairs) / len(pairs)
mean_k0 = sum(b for _, _, b, _ in pairs) / len(pairs)
if consistent:
    direction = "knob1 (fep2 dot) FASTER" if signs[0] else "knob0 (legacy dot) FASTER"
    print(f"== F1: VERDICT-GRADE-F1 — attribution RESOLVED: {direction}, "
          f"mean delta {mean_delta:+.2f} t/s ({mean_delta/mean_k0*100:+.1f}%), "
          f"direction consistent across all {len(pairs)} pairs, all arms QUIET (window stamped in probes.log)")
    print("   (same-binary => the dot's runtime effect, isolated from the cross-binary rebuild confound — D11/D12)")
    open(os.path.join(out, "f1.done"), "w").write("0")
    sys.exit(0)
else:
    print(f"== F1: VERDICT-GRADE-F1-NOISE — band clean (all arms QUIET) but delta direction "
          f"INCONSISTENT across pairs ({['%+.2f' % d for _,_,_,d in pairs]}) => UNRESOLVED attribution — rc=3")
    open(os.path.join(out, "f1.done"), "w").write("3")
    sys.exit(3)
PYEOF
rc=$?
echo "F1 verdict rc=$rc at $(date -u +%FT%TZ)" | tee -a "$OUT/progress.log"
exit $rc