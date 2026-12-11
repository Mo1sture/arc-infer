#!/usr/bin/env bash
# fep2_knob_ab.sh — F1-RETRY-R2: verdict-grade SAME-BINARY knob A/B (D12/D13
# rules UNCHANGED + D14 r2 layers, 2026-12-11; OPPORTUNITY dispatch ~05:3xZ —
# a GENUINE quiet window is live: the user suspended the other KVM VMs).
# Isolates the dot's runtime effect from the cross-binary rebuild confound
# (D11): ONE binary, GGML_SYCL_FEP2=*** vs =0, interleaved 3 pairs (6 arms),
# r=3, per-arm probe pre+post, sibling-gated DIP-HUNTING acquisition.
#
# Rules (PRE-REGISTERED before data — IMPL-LOG D12 + D13 + D14):
#   acquisition: my own 2-consecutive probes <= 6.2s (bar KEPT) WITH sibling
#                clear at both points (a sibling interruption RESETS the
#                consecutive count — a clean opportunity requires a clean
#                pair); a final sibling re-check gates the launch itself.
#                Bounded hunt cap 50 min (D14 rationale: suspension
#                transience — the window is live NOW and may be lifted; the
#                cap bounds the hunt if the sibling lane or window state
#                blocks a clean opportunity; acquisition fires at the FIRST
#                clean opportunity — no window-shopping) else DEFER rc=2.
#   VERDICT-GRADE-F1 iff EVERY arm probe-post <= 6.2s (zero MARGINAL) AND the
#                knob1-knob0 delta direction is consistent across all 3 pairs.
#   re-run budget = max 1 PER VIOLATOR (D13; -b2 replacement, both samples on
#                record, violator snapshot — no chaining).
#   SIBLING PROTOCOL (D14 NEW): the W4/W5 batch-serving lane is ACTIVE
#                (sparse_fa_batch_serving.sh; may run llama-server/llama-bench
#                arms for hours). Before every acquisition attempt + every arm
#                launch: ps-check [s]parse_fa_batch|[l]lama-server|[l]lama-bench
#                — if active, wait and retry. Stamp EVERY arm (and every
#                wait-probe) sibling_active=yes/no + evidence (parallel to the
#                archgate stamps). Overlap is recorded, NOT auto-voiding — the
#                6.2 bar + class stamps decide (as D13 archgate).
#   archgate co-tenant watch (D13): gate procs + ~/.archgate/run.* fresh-mtime;
#                stamp EVERY arm archgate_active=yes/no + evidence.
#   rc: 0 = VERDICT-GRADE-F1, 2 = DEFERRED (no clean opportunity within the
#       cap), 3 = UNRESOLVED.
set -uo pipefail
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
T="${TREE:-$HOME/llama.cpp_mainline}/build-sycl/bin"
M="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
OUT="${OUT:-$HOME/arc-infer-fep2/f1-retry-r2}"      # D14: NEW subdir — r3/f1-retry evidence never clobbered
QUIET="${QUIET_PROBE:-6.2}"
WAIT_MIN="${WAIT_MINUTES:-50}"                       # D14: opportunistic hunt cap (suspension transience)
POLL_S="${POLL_S:-60}"
ARM_TIMEOUT="${ARM_TIMEOUT:-300}"
ARCHGATE_FRESH_MIN="${ARCHGATE_FRESH_MIN:-10}"
mkdir -p "$OUT"
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }
classify() { awk -v v="$1" 'BEGIN{ if (v+0 <= 6.2) print "QUIET"; else if (v+0 <= 8.7) print "MARGINAL"; else if (v+0 <= 13.0) print "DEGRADED"; else print "CONTENDED"; }'; }

# sibling co-tenant check (D14): the W4/W5 batch-serving lane — prints
# "yes(<evidence>)" or "no" (bracket patterns — no self-match)
sibling_check() {
  local procs ev
  procs="$(ps aux | grep -E "[s]parse_fa_batch|[l]lama-server|[l]lama-bench" 2>/dev/null | grep -v grep | head -2)"
  if [ -n "$procs" ]; then
    ev="$(echo "$procs" | head -1 | awk '{print $2, $11, $12, $13}' | tr ' ' '_' | cut -c1-60)"
    echo "yes($ev)"
  else
    echo "no"
  fi
}

# archgate co-tenant check (D13): prints "yes(<evidence>)" or "no"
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
  echo "F1-retry-r2 knob-ab start $(date -u +%FT%TZ) binary=$T/llama-bench"
  sha256sum "$T/llama-bench" 2>/dev/null
  echo "model=$M rules=D12+D13+D14 (pre-registered): sibling-gated DIP-HUNT acquisition 2x<=${QUIET}s + sibling-clear-at-both-points, cap ${WAIT_MIN}min (suspension transience), 3 interleaved pairs r=3, re-run max-1 PER VIOLATOR, verdict = all-arms-QUIET + direction-consistent, sibling+archgate stamped per arm and per wait-probe"
} > "$OUT/progress.log"
: > "$OUT/arms.log"
echo "label,knob,ts,probe_pre,probe_post,class,tg128,archgate,sibling" > "$OUT/arm_index.csv"

# --- wait phase (sibling-gated DIP-HUNTING; both co-tenants watched) ---
DEADLINE=$(( $(date +%s) + WAIT_MIN * 60 ))
consec=0; dips=0; probes_n=0; sib_waits=0
while :; do
  sb="$(sibling_check)"
  if [ "$sb" != "no" ]; then
    # sibling active: wait and retry (the probe does NOT count; the consecutive
    # count resets — a clean opportunity requires a clean pair)
    sib_waits=$((sib_waits + 1))
    if [ "$consec" -gt 0 ]; then log "sibling interruption ($sb) — consecutive count reset ($consec->0)"; fi
    consec=0
    echo "[$(date -u +%FT%TZ)] wait-sibling active ($sb) — waiting (sib_waits=$sib_waits)" >> "$OUT/probes.log"
    now=$(date +%s)
    if [ "$now" -ge "$DEADLINE" ]; then
      log "DEFERRED (rc=2): no clean opportunity within the ${WAIT_MIN}min cap; probes=$probes_n dips=$dips sib_waits=$sib_waits; last sibling state $sb"
      echo 2 > "$OUT/f1.done"
      exit 2
    fi
    sleep "$POLL_S"
    continue
  fi
  p="$(probe)"; probes_n=$((probes_n + 1))
  awk "BEGIN{exit !($p <= $QUIET)}" && dips=$((dips + 1))
  ag="$(archgate_check)"
  echo "[$(date -u +%FT%TZ)] wait-probe ${p}s class=$(classify "$p") (consec=$consec dips=$dips/$probes_n) sibling=no archgate=$ag" >> "$OUT/probes.log"
  if awk "BEGIN{exit !($p <= $QUIET)}"; then consec=$((consec + 1)); else consec=0; fi
  if [ "$consec" -ge 2 ]; then
    # final sibling re-check gates the launch itself (the window may have moved)
    sb2="$(sibling_check)"
    if [ "$sb2" != "no" ]; then
      log "acquisition blocked at the final sibling re-check ($sb2) — resetting, hunting again"
      consec=0
      sleep "$POLL_S"
      continue
    fi
    log "CLEAN OPPORTUNITY acquired (2-consecutive <=${QUIET}s + sibling clear; dips=$dips/$probes_n) — launching F1-retry-r2"
    break
  fi
  now=$(date +%s)
  if [ "$now" -ge "$DEADLINE" ]; then
    log "DEFERRED (rc=2): no clean opportunity within the ${WAIT_MIN}min cap; probes=$probes_n dips=$dips sib_waits=$sib_waits; last probe ${p}s class=$(classify "$p") sibling=no archgate=$ag"
    echo 2 > "$OUT/f1.done"
    exit 2
  fi
  sleep "$POLL_S"
done
echo "dip-hunt: probes=$probes_n dips=$dips sib_waits=$sib_waits acquired $(date -u +%FT%TZ)" >> "$OUT/progress.log"

run_arm() { # <label> <knob>
  local label="$1" knob="$2"
  local pre post tg ag ag2 sb sb2
  sb="$(sibling_check)"
  ag="$(archgate_check)"
  pre="$(probe)"
  echo "[$(date -u +%FT%TZ)] ARM $label (knob=$knob) probe-pre=${pre}s class=$(classify "$pre") sibling=$sb archgate=$ag" >> "$OUT/probes.log"
  GGML_SYCL_FEP2=$knob timeout "$ARM_TIMEOUT" "$T/llama-bench" -m "$M" -r 3 -ngl 99 -fa 1 -p 0 -n 128 2>&1 \
    | grep -a "tg128" | head -1 | sed "s/^/[$label] /" >> "$OUT/arms.log"
  post="$(probe)"
  sb2="$(sibling_check)"
  ag2="$(archgate_check)"
  tg="$(grep -a "^\[$label\]" "$OUT/arms.log" | tail -1 | grep -oE '[0-9]+\.[0-9]+ ± [0-9.]+' | grep -oE '^[0-9.]+')"
  echo "$label,$knob,$(date -u +%FT%TZ),$pre,$post,$(classify "$post"),${tg:-NA},pre=$ag/post=$ag2,pre=$sb/post=$sb2" >> "$OUT/arm_index.csv"
  log "ARM $label done probe-post=${post}s class=$(classify "$post") tg=${tg:-NA} sibling=$sb/$sb2 archgate=$ag/$ag2"
}

# --- 3 interleaved pairs ---
for pair in 1 2 3; do
  run_arm "k1-p$pair" 1
  run_arm "k0-p$pair" 0
done

# --- band-violation re-runs (D13: max 1 PER VIOLATOR; pre-registered replacement) ---
viols_snapshot=$(mktemp)
awk -F, 'NR>1 && $6 != "QUIET" {print $1}' "$OUT/arm_index.csv" > "$viols_snapshot"
while read -r viol; do
  [ -n "$viol" ] || continue
  knob=$(awk -F, -v L="$viol" '$1==L {print $2}' "$OUT/arm_index.csv")
  log "ARM-BAND violation: $viol — re-running ONCE (knob=$knob, label ${viol}-b2; pre-registered replacement, D13 per-violator budget)"
  run_arm "${viol}-b2" "$knob"
done < "$viols_snapshot"
rm -f "$viols_snapshot"

# --- verdict (D12/D13/D14 pre-registered) ---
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
ag_stamp = ", ".join(f"{r['label']}:ag={r.get('archgate','?')}" for r in final.values())
sb_stamp = ", ".join(f"{r['label']}:sb={r.get('sibling','?')}" for r in final.values())
pairs = []
for p in (1, 2, 3):
    k1 = final.get(f"k1-p{p}"); k0 = final.get(f"k0-p{p}")
    if k1 and k0 and k1["tg128"] != "NA" and k0["tg128"] != "NA":
        d = float(k1["tg128"]) - float(k0["tg128"])
        pairs.append((p, float(k1["tg128"]), float(k0["tg128"]), d))
print(f"F1-retry-r2 verdict inputs: {len(final)} final arms, {len(pairs)} valid pairs, band={BAND}s")
print(f"archgate stamps: {ag_stamp}")
print(f"sibling stamps:  {sb_stamp}")
for p, a, b, d in pairs:
    print(f"  pair{p}: knob1={a:.2f} knob0={b:.2f} delta={d:+.2f} ({d/b*100:+.1f}%)")
if viols:
    print(f"== F1-retry-r2: UNRESOLVED (ARM-BAND: {viols} not QUIET after the per-violator re-run budget) — rc=3")
    open(os.path.join(out, "f1.done"), "w").write("3")
    sys.exit(3)
if len(pairs) < 3:
    print("== F1-retry-r2: UNRESOLVED (missing arm data) — rc=3")
    open(os.path.join(out, "f1.done"), "w").write("3")
    sys.exit(3)
signs = [d > 0 for _, _, _, d in pairs]
consistent = all(signs) or all(not s for s in signs)
mean_delta = sum(d for _, _, _, d in pairs) / len(pairs)
mean_k0 = sum(b for _, _, b, _ in pairs) / len(pairs)
if consistent:
    direction = "knob1 (fep2 dot) FASTER" if signs[0] else "knob0 (legacy dot) FASTER"
    print(f"== F1-retry-r2: VERDICT-GRADE-F1 — attribution RESOLVED: {direction}, "
          f"mean delta {mean_delta:+.2f} t/s ({mean_delta/mean_k0*100:+.1f}%), "
          f"direction consistent across all {len(pairs)} pairs, all arms QUIET (window stamped in probes.log)")
    print("   (same-binary => the dot's runtime effect, isolated from the cross-binary rebuild confound — D11/D14)")
    open(os.path.join(out, "f1.done"), "w").write("0")
    sys.exit(0)
else:
    print(f"== F1-retry-r2: VERDICT-GRADE-F1-NOISE — band clean (all arms QUIET) but delta direction "
          f"INCONSISTENT across pairs ({['%+.2f' % d for _,_,_,d in pairs]}) => UNRESOLVED attribution — rc=3")
    open(os.path.join(out, "f1.done"), "w").write("3")
    sys.exit(3)
PYEOF
rc=$?
echo "F1-retry-r2 verdict rc=$rc at $(date -u +%FT%TZ)" | tee -a "$OUT/progress.log"
exit $rc