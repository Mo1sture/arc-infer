#!/usr/bin/env bash
# fep2_knob_ab.sh — F1-RETRY: verdict-grade SAME-BINARY knob A/B (D12 form +
# D13 charter deltas, 2026-12-11; user green-lit ~04:1xZ). Isolates the dot's
# runtime effect from the cross-binary rebuild confound (D11): ONE binary,
# GGML_SYCL_FEP2=*** vs =0, interleaved 3 pairs (6 arms), r=3, per-arm
# probe pre+post, probe-gated DIP-HUNTING acquisition.
#
# Rules (PRE-REGISTERED before data — IMPL-LOG D12 + D13):
#   acquisition (DIP-HUNTING): 2 consecutive probes <= 6.2s (as always);
#                bounded horizon 90 min (D13 rationale: baseline observed 3
#                dips/46 min => recurrence ~1/15 min; a verdict run needs a
#                dip sustaining ~8-10 min; 90 = top of the defensible 60-90
#                band) else DEFER rc=2. No window-shopping beyond this campaign.
#   VERDICT-GRADE-F1 iff EVERY arm probe-post <= 6.2s (zero MARGINAL) AND the
#                knob1-knob0 delta direction is consistent across all 3 pairs.
#   DELTA from D12: re-run budget = max 1 PER VIOLATOR (charter wording; D12
#                was max-1 total) — each violating arm gets its own single
#                re-run (label -b2, pre-registered replacement, both samples
#                on record).
#   archgate co-tenant watch (D13 NEW): before each arm + during waits, check
#                gate procs (make/bash/curl .prot bracket patterns) + ~/.archgate
#                run.* dir mtimes (fresh <=10 min = active); stamp EVERY arm
#                archgate_active=yes/no + evidence. Overlap does NOT auto-void
#                (the per-arm QUIET bar decides) — it must be VISIBLE.
#   rc: 0 = VERDICT-GRADE-F1 (attribution resolved; carries the window stamp),
#       2 = DEFERRED (no dip sustained within the horizon), 3 = UNRESOLVED.
set -uo pipefail
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
T="${TREE:-$HOME/llama.cpp_mainline}/build-sycl/bin"
M="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
OUT="${OUT:-$HOME/arc-infer-fep2/f1-retry}"          # D13: NEW subdir — r3 evidence never clobbered
QUIET="${QUIET_PROBE:-6.2}"
WAIT_MIN="${WAIT_MINUTES:-90}"                        # D13: bounded dip-hunting horizon
POLL_S="${POLL_S:-60}"
ARM_TIMEOUT="${ARM_TIMEOUT:-300}"
ARCHGATE_FRESH_MIN="${ARCHGATE_FRESH_MIN:-10}"        # run-dir mtime freshness = active
mkdir -p "$OUT"
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }
classify() { awk -v v="$1" 'BEGIN{ if (v+0 <= 6.2) print "QUIET"; else if (v+0 <= 8.7) print "MARGINAL"; else if (v+0 <= 13.0) print "DEGRADED"; else print "CONTENDED"; }'; }

# archgate co-tenant check (D13): prints "yes(<evidence>)" or "no"
# (a) gate procs: make/bash/curl touching .prot (bracket patterns — no self-match)
# (b) ~/.archgate/run.* dirs with mtime within ARCHGATE_FRESH_MIN (fresh = active;
#     older = residual — the baseline forensics template, sibling-logs-and-forensics.txt)
archgate_check() {
  local procs fresh ev
  procs="$(ps aux | grep -E "[m]ake .*\.prot|[b]ash .*\.prot|[c]url .*\.prot|archgate" 2>/dev/null | grep -v grep | head -2)"
  fresh="$(find "$HOME"/.archgate -maxdepth 1 -name 'run.*' -type d -mmin "-${ARCHGATE_FRESH_MIN}" 2>/dev/null | head -3)"
  if [ -n "$procs" ]; then
    ev="procs:$(echo "$procs" | head -1 | awk '{print $2, $11, $12, $13}' | tr ' ' '_' | cut -c1-60)"
    echo "yes($ev)"
  elif [ -n "$fresh" ]; then
    ev="fresh_run_dirs:$(echo "$fresh" | tr '\n' ',' | cut -c1-60)"
    echo "yes($ev)"
  else
    echo "no"
  fi
}

{
  echo "F1-retry knob-ab start $(date -u +%FT%TZ) binary=$T/llama-bench"
  sha256sum "$T/llama-bench" 2>/dev/null
  echo "model=$M rules=D12+D13 (pre-registered): DIP-HUNT acquisition 2x<=${QUIET}s horizon ${WAIT_MIN}min, 3 interleaved pairs r=3, re-run max-1 PER VIOLATOR, verdict = all-arms-QUIET + direction-consistent, archgate stamped per arm"
} > "$OUT/progress.log"
: > "$OUT/arms.log"
echo "label,knob,ts,probe_pre,probe_post,class,tg128,archgate" > "$OUT/arm_index.csv"

# --- wait phase (DIP-HUNTING; archgate watched during waits per D13) ---
DEADLINE=$(( $(date +%s) + WAIT_MIN * 60 ))
consec=0; dips=0; probes_n=0
while :; do
  p="$(probe)"; probes_n=$((probes_n + 1))
  awk "BEGIN{exit !($p <= $QUIET)}" && dips=$((dips + 1))
  ag="$(archgate_check)"
  echo "[$(date -u +%FT%TZ)] wait-probe ${p}s class=$(classify "$p") (consec=$consec dips=$dips/$probes_n) archgate=$ag" >> "$OUT/probes.log"
  if awk "BEGIN{exit !($p <= $QUIET)}"; then consec=$((consec + 1)); else consec=0; fi
  if [ "$consec" -ge 2 ]; then log "QUIET window acquired (dip in progress; dips=$dips/$probes_n) — launching F1-retry"; break; fi
  now=$(date +%s)
  if [ "$now" -ge "$DEADLINE" ]; then
    log "DEFERRED (rc=2): no sustaining dip within the ${WAIT_MIN}min horizon; probes=$probes_n dips=$dips; last probe ${p}s class=$(classify "$p") archgate=$ag"
    echo 2 > "$OUT/f1.done"
    exit 2
  fi
  sleep "$POLL_S"
done
echo "dip-hunt: probes=$probes_n dips=$dips acquired $(date -u +%FT%TZ)" >> "$OUT/progress.log"

run_arm() { # <label> <knob>
  local label="$1" knob="$2"
  local pre post tg ag ag2
  ag="$(archgate_check)"
  pre="$(probe)"
  echo "[$(date -u +%FT%TZ)] ARM $label (knob=$knob) probe-pre=${pre}s class=$(classify "$pre") archgate=$ag" >> "$OUT/probes.log"
  GGML_SYCL_FEP2=$knob timeout "$ARM_TIMEOUT" "$T/llama-bench" -m "$M" -r 3 -ngl 99 -fa 1 -p 0 -n 128 2>&1 \
    | grep -a "tg128" | head -1 | sed "s/^/[$label] /" >> "$OUT/arms.log"
  post="$(probe)"
  ag2="$(archgate_check)"
  tg="$(grep -a "^\[$label\]" "$OUT/arms.log" | tail -1 | grep -oE '[0-9]+\.[0-9]+ ± [0-9.]+' | grep -oE '^[0-9.]+')"
  echo "$label,$knob,$(date -u +%FT%TZ),$pre,$post,$(classify "$post"),${tg:-NA},pre=$ag/post=$ag2" >> "$OUT/arm_index.csv"
  log "ARM $label done probe-post=${post}s class=$(classify "$post") tg=${tg:-NA} archgate=$ag/$ag2"
}

# --- 3 interleaved pairs ---
for pair in 1 2 3; do
  run_arm "k1-p$pair" 1
  run_arm "k0-p$pair" 0
done

# --- band-violation re-runs (D13: max 1 PER VIOLATOR; pre-registered replacement) ---
# Snapshot the violator list BEFORE re-runs append (the re-run rows must not be
# rescanned — otherwise a violating -b2 row would chain re-runs forever).
viols_snapshot=$(mktemp)
awk -F, 'NR>1 && $6 != "QUIET" {print $1}' "$OUT/arm_index.csv" > "$viols_snapshot"
while read -r viol; do
  [ -n "$viol" ] || continue
  knob=$(awk -F, -v L="$viol" '$1==L {print $2}' "$OUT/arm_index.csv")
  log "ARM-BAND violation: $viol — re-running ONCE (knob=$knob, label ${viol}-b2; pre-registered replacement, D13 per-violator budget)"
  run_arm "${viol}-b2" "$knob"
done < "$viols_snapshot"
rm -f "$viols_snapshot"

# --- verdict (D12/D13 pre-registered) ---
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
viols = [f"{r['label']}({r['class']})" for r in final.values() if r["class"] != "QUIET" or r["tg128"] == "NA"]
ag_stamp = ", ".join(f"{r['label']}:{r.get('archgate','?')}" for r in final.values())
pairs = []
for p in (1, 2, 3):
    k1 = final.get(f"k1-p{p}"); k0 = final.get(f"k0-p{p}")
    if k1 and k0 and k1["tg128"] != "NA" and k0["tg128"] != "NA":
        d = float(k1["tg128"]) - float(k0["tg128"])
        pairs.append((p, float(k1["tg128"]), float(k0["tg128"]), d))
print(f"F1-retry verdict inputs: {len(final)} final arms, {len(pairs)} valid pairs, band={BAND}s")
print(f"archgate stamps: {ag_stamp}")
for p, a, b, d in pairs:
    print(f"  pair{p}: knob1={a:.2f} knob0={b:.2f} delta={d:+.2f} ({d/b*100:+.1f}%)")
if viols:
    print(f"== F1-retry: UNRESOLVED (ARM-BAND: {viols} not QUIET after the per-violator re-run budget) — rc=3")
    open(os.path.join(out, "f1.done"), "w").write("3")
    sys.exit(3)
if len(pairs) < 3:
    print("== F1-retry: UNRESOLVED (missing arm data) — rc=3")
    open(os.path.join(out, "f1.done"), "w").write("3")
    sys.exit(3)
signs = [d > 0 for _, _, _, d in pairs]
consistent = all(signs) or all(not s for s in signs)
mean_delta = sum(d for _, _, _, d in pairs) / len(pairs)
mean_k0 = sum(b for _, _, b, _ in pairs) / len(pairs)
if consistent:
    direction = "knob1 (fep2 dot) FASTER" if signs[0] else "knob0 (legacy dot) FASTER"
    print(f"== F1-retry: VERDICT-GRADE-F1 — attribution RESOLVED: {direction}, "
          f"mean delta {mean_delta:+.2f} t/s ({mean_delta/mean_k0*100:+.1f}%), "
          f"direction consistent across all {len(pairs)} pairs, all arms QUIET (window stamped in probes.log)")
    print("   (same-binary => the dot's runtime effect, isolated from the cross-binary rebuild confound — D11/D13)")
    open(os.path.join(out, "f1.done"), "w").write("0")
    sys.exit(0)
else:
    print(f"== F1-retry: VERDICT-GRADE-F1-NOISE — band clean (all arms QUIET) but delta direction "
          f"INCONSISTENT across pairs ({['%+.2f' % d for _,_,_,d in pairs]}) => UNRESOLVED attribution — rc=3")
    open(os.path.join(out, "f1.done"), "w").write("3")
    sys.exit(3)
PYEOF
rc=$?
echo "F1-retry verdict rc=$rc at $(date -u +%FT%TZ)" | tee -a "$OUT/progress.log"
exit $rc