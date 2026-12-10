#!/bin/bash
# sparse_fa_impl_w2_e2e.sh — W2 E2E gates (brief §2.3) on the W2-applied tree:
#   stage 1: census re-stamp (SCHED_DEBUG=2 + -v), knob=1 AND knob=0:
#            knob=1 => resolve line "fused top-k mask ENABLED", production
#            dumps TOP_K_MASK=10/dump ON SYCL0, nodes 3184->2964 (T=1 class)
#            / 3424->3204 (T>1 class); knob=0 => pre-W2 shape (TOP_K_MASK=0,
#            3184/3424 — the A/B control class).
#   stage 2: PPL cross-check (fa=on; knob 1 vs 0; same semantics => must agree
#            within the measured run-to-run class ~0.002; both vs ref 1.1030±0.02).
#   stage 3: tg128 A-B-A (knob 0/1, SAME binary env toggle, REPS=3, quiet-window
#            gated, drift <=10% => verdict-grade; anchor = router-fusion +7.4%).
#            NOTE: tg128 here = the repo's empty-prompt decode convention
#            (-p 0 -n 128) — directly comparable to the recorded baselines and
#            to the router-fusion A/B; the QSA mask chain runs per decode token
#            at ANY ctx, so this is the right measurement for the W2 effect.
#   (determinism sessions: run scripts/sparse_fa_impl_w3_det.sh separately —
#    state label "w2", gate 0 and gate 1.)
# Detached: setsid nohup ./sparse_fa_impl_w2_e2e.sh >w2e.log 2>&1 </dev/null &
set -uo pipefail
W="$HOME/arc-infer-sparsefa"
OUT="${OUT:-$W/w2e2e}"
TREE="$HOME/llama.cpp_mainline"
BIN="$TREE/build-sycl/bin"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
FIXTURE="$W/fixtures/ppl_sample.txt"
REPS="${REPS:-3}"
mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }

probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }

HWMON="$(dirname "$(ls /sys/class/drm/card*/device/hwmon/*/energy2_input 2>/dev/null | head -1)")"
POWER_OK=1
{ [ -n "${HWMON:-}" ] && [ -r "$HWMON/energy2_input" ]; } || POWER_OK=0

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

{
    echo "=== sparse_fa_impl_w2_e2e stamp host=$(hostname) date=$(date -u +%FT%TZ)"
    echo "tree_head=$(git -C "$TREE" rev-parse HEAD) branch=$(git -C "$TREE" branch --show-current)"
    echo "kernel=$(uname -r) compute-runtime=$(dpkg-query -W -f='${Version}' libze1 2>/dev/null || echo unknown)"
    echo "model_sha=$(sha256sum "$MODEL" | cut -c1-16) bench_sha=$(sha256sum "$BIN/llama-bench" | cut -c1-16) lib_sha=$(sha256sum "$BIN/libggml-sycl.so.1.2.0" | cut -c1-16)"
    echo "reps=$REPS power=$POWER_OK"
} | tee "$OUT/stack.txt"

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
tg128_of() { grep -oE "tg128[^0-9]*[0-9]+\.?[0-9]*" "$1" 2>/dev/null | head -1 | grep -oE "[0-9]+\.?[0-9]*$"; }

log "probe-pre-campaign: $(probe) s" | tee -a "$OUT/probes.log"

# --- stage 1: census re-stamp (both knob states) -------------------------------
for knob in 1 0; do
    log "stage1: census knob=$knob (SCHED_DEBUG=2 -v -p 0 -n 4)"
    GGML_SCHED_DEBUG=2 GGML_SYCL_TOP_K_MASK=$knob timeout 1200 \
        "$BIN/llama-bench" -v -m "$MODEL" -r 1 -ngl 99 -fa 1 -p 0 -n 4 \
        > "$OUT/census_knob$knob.log" 2>&1
    rc=$?
    # classifier: repo-side scripts/sparse_fa_impl_census_classify.py (deployed
    # next to this script on the host); if absent, fall back to inline greps.
    if [ -r "$W/sparse_fa_impl_census_classify.py" ]; then
        python3 "$W/sparse_fa_impl_census_classify.py" "$OUT/census_knob$knob.log" > "$OUT/census_knob$knob.classify.txt" 2>&1
    fi
    resolve=$(grep -E "fused top-k mask (enabled|not supported)" "$OUT/census_knob$knob.log" | head -2 | tr '\n' ' ')
    tk_count=$(grep -c "^node #.*TOP_K_MASK" "$OUT/census_knob$knob.log" 2>/dev/null || true)
    log "stage1: knob=$knob rc=$rc top_k_mask_node_lines=$tk_count resolve=[$resolve]"
done

# --- stage 2: PPL cross-check ---------------------------------------------------
for knob in 1 0; do
    log "stage2: PPL knob=$knob (fa=on, SPARSE_FA=0)"
    GGML_SYCL_TOP_K_MASK=$knob GGML_SYCL_SPARSE_FA=0 timeout 1200 "$BIN/llama-perplexity" \
        -m "$MODEL" -f "$FIXTURE" -c 512 -b 512 --chunks 2 --ppl-output-type 0 --no-warmup \
        -ngl 99 -fa on > "$OUT/ppl_knob$knob.log" 2>&1
    rc=$?
    python3 - "$OUT/ppl_knob$knob.log" "$rc" "$knob" <<'EOF' > "$OUT/ppl_knob$knob.verdict.txt" 2>&1
import re, sys
logf, rc, knob = sys.argv[1], sys.argv[2], sys.argv[3]
txt = open(logf, errors="replace").read()
m = re.search(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.eE+-]+)", txt)
if m:
    p = float(m.group(1))
    print(f"knob={knob} rc={rc} final_ppl={p:.4f}")
    print(f"VERDICT: {'PASS' if abs(p - 1.1030) <= 0.02 else 'FAIL'} vs ref 1.1030 tol 0.02")
else:
    print(f"knob={knob} rc={rc} PPL-PARSE-FAIL")
EOF
    log "stage2: ppl knob=$knob => $(tr '\n' ' ' < "$OUT/ppl_knob$knob.verdict.txt")"
done
python3 - "$OUT" <<'EOF' > "$OUT/ppl_crosscheck.txt" 2>&1
import re, os, sys
out = sys.argv[1]
def ppl(k):
    try:
        m = re.search(r"Final estimate: PPL = ([0-9.]+)", open(os.path.join(out, f"ppl_knob{k}.log"), errors="replace").read())
        return float(m.group(1)) if m else None
    except FileNotFoundError:
        return None
a, b = ppl(1), ppl(0)
if a is None or b is None:
    print("CROSS-CHECK: DATA-MISSING")
else:
    print(f"knob1={a} knob0={b} |delta|={abs(a-b):.4f}")
    print(f"VERDICT: {'PASS' if abs(a-b) <= 0.02 else 'FAIL'} (same mask semantics => agree within the run-to-run class)")
EOF
log "stage2: ppl cross-check: $(tr '\n' ' ' < "$OUT/ppl_crosscheck.txt")"

# --- stage 3: tg128 A-B-A (knob toggle, same binary) ---------------------------
echo "arm,knob,probe_pre,probe_post,tg128,wall_s,rc" > "$OUT/ab_index.csv"
ABORT=0
for pass in 1 2 3; do
    case $pass in 1) KNOB=0; ARM=off_a1 ;; 2) KNOB=1; ARM=on_b ;; 3) KNOB=0; ARM=off_a2 ;; esac
    if [ "$ABORT" = 1 ]; then break; fi
    LABEL="tkm${ARM}"
    log "stage3: arm $LABEL (GGML_SYCL_TOP_K_MASK=$KNOB -r $REPS)"
    pre="$(probe)"
    sampler_start "$LABEL"
    t0=$(date +%s)
    GGML_SYCL_TOP_K_MASK=$KNOB timeout 1800 "$BIN/llama-bench" -m "$MODEL" \
        -r "$REPS" -ngl 99 -fa 1 -p 0 -n 128 > "$OUT/bench_$LABEL.log" 2>&1
    rc=$?
    t1=$(date +%s)
    sampler_stop
    post="$(probe)"
    tg="$(tg128_of "$OUT/bench_$LABEL.log")"
    echo "$ARM,$KNOB,$pre,$post,${tg:-PARSE-FAIL},$((t1 - t0)),$rc" >> "$OUT/ab_index.csv"
    log "stage3: arm $LABEL rc=$rc tg128=${tg:-PARSE-FAIL} probes=${pre}/${post}s"
    if [ "${ARM:0:3}" = "off" ]; then
        ok=$(python3 -c "
try:
    v = float('$tg'); print('yes' if v >= 15 else 'no')
except Exception:
    print('no')")
        if [ "$ok" = no ]; then
            log "GATE: control $LABEL < 15 t/s => WINDOW-CONTENDED — abort"
            ABORT=1
        fi
    fi
done

python3 - "$OUT" <<'EOF' | tee "$OUT/ab_verdict.txt"
import csv, sys
out = sys.argv[1]
rows = {}
with open(out + "/ab_index.csv") as f:
    for r in csv.DictReader(f):
        rows[r["arm"]] = r
a1, b, a2 = rows.get("off_a1"), rows.get("on_b"), rows.get("off_a2")
if not (a1 and b and a2):
    print("VERDICT: INCOMPLETE-DATA")
else:
    try:
        t1, tb, t2 = float(a1["tg128"]), float(b["tg128"]), float(a2["tg128"])
    except ValueError:
        print(f"VERDICT: PARSE-FAIL {a1['tg128']}/{b['tg128']}/{a2['tg128']}")
        raise SystemExit
    ma = (t1 + t2) / 2
    delta = (tb - ma) / ma * 100
    drift = abs(t1 - t2) / ma * 100
    healthy = t1 >= 15 and t2 >= 15
    grade = "VERDICT-GRADE" if (healthy and drift <= 10) else "DIRECTIONAL"
    # tok/J (mtpdv convention)
    def wpkg(label):
        try:
            rs = [tuple(map(float, l.split()[:3])) for l in open(out + f"/{label}.energy.csv") if len(l.split()) == 3]
            if len(rs) < 2: return None
            dt = rs[-1][0] - rs[0][0]
            return (rs[-1][2] - rs[0][2]) / 1e6 / dt if dt > 0 else None
        except FileNotFoundError:
            return None
    tj = {}
    for lbl, tps in (("off_a1", t1), ("on_b", tb), ("off_a2", t2)):
        w = wpkg(lbl)
        tj[lbl] = f"{tps / w:.3f}" if (w and w > 0) else "-"
    print(f"A1={t1:.2f} B={tb:.2f} A2={t2:.2f} | on-vs-A delta={delta:+.2f}% drift={drift:.2f}% => {grade}")
    print(f"tok/J pkg: {tj['off_a1']}/{tj['on_b']}/{tj['off_a2']}")
EOF

log "probe-post-campaign: $(probe) s" | tee -a "$OUT/probes.log"
log "W2-E2E COMPLETE"
touch "$OUT/w2_e2e.done"
