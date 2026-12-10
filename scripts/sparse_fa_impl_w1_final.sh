#!/bin/bash
# sparse_fa_impl_w1_final.sh — W1 enable+validate with the CORRECTED bench
# methodology (backlog item 4, brief W1.1-W1.4).
#
# METHODOLOGY FINDING (this session, diag evidence): this llama-bench builds
# SEPARATE tests per -p/-n value — the "tg" test runs with n_prompt=0 (EMPTY
# prompt: decode at n_kv <= n, tools/llama-bench/llama-bench.cpp:1326-1410 +
# the instance loops). So `-p CTX -n 128` never decodes at ctx. The combined
# prompt+decode test is `-pg PP,TG` (:574-584, :1408-1420); its table number
# is the DILUTED combined rate (t_start spans prompt+gen, :2472-2501), so:
#   - firing/correctness verification (no timing need): bench -pg arms (stage A)
#   - decode t/s AT ctx: server-based arms, timings.predicted_per_second (stage C)
# (Corollary recorded: every "tg128/tg512" number in the repo's baseline era
# is an empty-prompt decode — a consistent relative convention, but NOT a
# decode-at-ctx measurement. The sparse-FA envelope needs the -pg/server tools.)
#
# Stages:
#   A: DEBUG first-decode verification, bench -pg ctx-128,8 -p 0 -n 0,
#      SPARSE_FA=1 DEBUG=1 at ctx 2048/8192/32768/143360:
#      2k => 0 [FA-SPARSE] lines (MIN_RATIO inert — the R9 check);
#      >=8k => lines with finite <= 2051, NO OVERFLOW.
#   B: server parity (fixed prompt sha 438dc7bd..., 7631 tok > 5120 => path
#      engages in the ON arm), SPARSE_FA 0 vs 1 (ON arm + DEBUG=1 for the
#      firing proof in the server log), greedy temp=0 seed=1234 n_predict=64
#      return_tokens:true; token-compare + /proc/<pid>/environ effective-config
#      capture. Doubles as the W1.2 smoke (explicit-PID stop + orphan check).
#   C: ctx-ladder A-B-A, SERVER-based, same-window env toggle:
#      ctx ∈ {2048, 8192, 32768, 143360}, prompt calibrated to ctx-128 tokens
#      (/tokenize against a live server; calibration loop, <=2 rebuilds),
#      n_predict=128; per arm: probes + 1 Hz energy2 sampler + completion +
#      explicit-PID stop + /proc env capture. Gates: A-arm predicted_per_second
#      < 15 => WINDOW-CONTENDED => abort (data kept); drift(A1,A2) <= 10% =>
#      VERDICT-GRADE per ctx else DIRECTIONAL. tok/J = tps / W_pkg (mtpdv
#      convention). Bonus per ctx: token-sha cross-arm comparison (informational
#      pre-W3; the W3 gate upgrades it).
# Detached: setsid nohup ./sparse_fa_impl_w1_final.sh >w1f.log 2>&1 </dev/null &
# Env: OUT (default ~/arc-infer-sparsefa/w1f), SKIP_ARMS (comma list), CTXS
set -uo pipefail
W="$HOME/arc-infer-sparsefa"
OUT="${OUT:-$W/w1f}"
TREE="$HOME/llama.cpp_mainline"
BIN="$TREE/build-sycl/bin"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
PROMPT8K="$W/parity_prompt.txt"          # 44100 B = 7631 tok (sha 438dc7bd...)
CTXS="${CTXS:-2048 8192 32768 143360}"
PORT="${PORT:-8199}"
mkdir -p "$OUT/prompts"
SKIP_ARMS="${SKIP_ARMS:-}"
skip() { case ",$SKIP_ARMS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }

probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }

HWMON="$(dirname "$(ls /sys/class/drm/card*/device/hwmon/*/energy2_input 2>/dev/null | head -1)")"
POWER_OK=1
{ [ -n "${HWMON:-}" ] && [ -r "$HWMON/energy2_input" ]; } || POWER_OK=0

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

{
    echo "=== sparse_fa_impl_w1_final stamp host=$(hostname) date=$(date -u +%FT%TZ)"
    echo "tree_head=$(git -C "$TREE" rev-parse HEAD) branch=$(git -C "$TREE" branch --show-current)"
    echo "kernel=$(uname -r) compute-runtime=$(dpkg-query -W -f='${Version}' libze1 2>/dev/null || echo unknown)"
    echo "model=$(basename "$MODEL") model_sha=$(sha256sum "$MODEL" | cut -c1-16)"
    echo "bench_sha=$(sha256sum "$BIN/llama-bench" | cut -c1-16) server_sha=$(sha256sum "$BIN/llama-server" | cut -c1-16) lib_sha=$(sha256sum "$BIN/libggml-sycl.so.1.2.0" | cut -c1-16)"
    echo "parity_prompt_sha=$(sha256sum "$PROMPT8K" | cut -c1-16)"
    echo "protocol: A=bench -pg firing verification; B=server parity; C=server-based ctx-ladder A-B-A (timings.predicted_per_second)"
    echo "power=$POWER_OK ($HWMON)"
} | tee "$OUT/stack.txt"

log "probe-pre-campaign: $(probe) s" | tee -a "$OUT/probes.log"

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

stop_pid() {
    local pid; pid="$(cat "$1" 2>/dev/null)"; [ -n "$pid" ] || return 0
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 15); do kill -0 "$pid" 2>/dev/null || return 0; sleep 1; done
    kill -9 "$pid" 2>/dev/null || true
}
trap 'stop_pid "$OUT/last.pid"' EXIT

wait_health() {
    local t=${1:-480} i=0
    while [ "$i" -lt "$t" ]; do
        if curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q 200; then
            return 0
        fi
        local pid; pid="$(cat "$OUT/last.pid" 2>/dev/null)"
        if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then return 1; fi
        sleep 2; i=$((i+2))
    done
    return 1
}

start_server() { # <gate:0|1> <debug:0|1> <ctx> <logfile>
    local g="$1" dbg="$2" ctx="$3" lg="$4"
    # NB: separate local statement — `$((ctx + 256))` in the SAME local line as
    # `ctx="$3"` expands BEFORE the assignment runs (unbound variable under
    # set -u — the 2026-12-10 stage-B crash, the mtpdv warmup lesson's class).
    local c=$((ctx + 256))
    GGML_SYCL_SPARSE_FA=$g GGML_SYCL_SPARSE_FA_DEBUG=$dbg "$BIN/llama-server" \
        -m "$MODEL" -ngl 99 -fa on -c "$c" --port "$PORT" --host 127.0.0.1 --no-webui \
        > "$lg" 2>&1 < /dev/null &
    echo $! > "$OUT/last.pid"
    # effective-config capture (the /proc discipline — server logs may not dump env at default verbosity)
    sleep 3
    if [ -r "/proc/$(cat "$OUT/last.pid")/environ" ]; then
        tr '\0' '\n' < "/proc/$(cat "$OUT/last.pid")/environ" | grep -E "^GGML_SYCL_SPARSE_FA" > "$OUT/$(basename "$lg" .log).env.txt" 2>/dev/null || echo "env-capture-failed" > "$OUT/$(basename "$lg" .log).env.txt"
    fi
    wait_health 480
}

complete_req() { # <body_json> <out_json> [timeout_s]
    local body="$1" outj="$2" to="${3:-600}"
    timeout "$to" curl -s "http://127.0.0.1:$PORT/completion" \
        -H "Content-Type: application/json" -d @"$body" > "$outj" 2>"$outj.curl_err"
    echo "curl_rc=$?"
}

# ===========================================================================
# stage A: DEBUG firing verification (bench -pg arms)
# ===========================================================================
for CTX in $CTXS; do
    skip "debugA_$CTX" && { log "stageA: skip debugA_$CTX"; continue; }
    P=$((CTX - 128))
    log "stageA: DEBUG -pg arm ctx=$CTX (-pg $P,8 -p 0 -n 0, SPARSE_FA=1 DEBUG=1)"
    pre="$(probe)"; echo "debugA_$CTX probe-pre=${pre}s" | tee -a "$OUT/probes.log"
    GGML_SYCL_SPARSE_FA=1 GGML_SYCL_SPARSE_FA_DEBUG=1 timeout 1500 \
        "$BIN/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 -pg "$P,8" -p 0 -n 0 \
        > "$OUT/debugA_ctx$CTX.log" 2>&1
    rc=$?
    post="$(probe)"; echo "debugA_$CTX probe-post=${post}s" | tee -a "$OUT/probes.log"
    python3 - "$OUT/debugA_ctx$CTX.log" "$CTX" "$rc" <<'EOF' > "$OUT/debugA_ctx$CTX.verdict.txt" 2>&1
import re, sys
logf, ctx, rc = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
lines = open(logf, errors="replace").read().splitlines()
fa = [l for l in lines if "[FA-SPARSE]" in l and "DIAG" not in l]
fins = [int(m.group(1)) for l in fa for m in [re.search(r"finite=(\d+)", l)] if m]
ovf = sum(1 for l in fa if "OVERFLOW" in l)
env = [l.strip() for l in lines if "GGML_SYCL_SPARSE_FA:" in l]
if ctx < 5120:
    verdict = "INERT-AS-DESIGNED" if len(fa) == 0 else "UNEXPECTED-ACTIVATION"
elif rc != 0:
    verdict = f"ARM-RC-{rc}"
elif not fa:
    verdict = "NO-LINES-FAIL"
elif ovf:
    verdict = "OVERFLOW-FAIL"
elif max(fins) > 2051:
    verdict = "FINITE-EXCEEDS-NSEL-FAIL"
else:
    verdict = "PASS"
print(f"ctx={ctx} rc={rc} fa_lines={len(fa)} finite_min={min(fins) if fins else '-'} finite_max={max(fins) if fins else '-'} overflow={ovf} env={env[:1]}")
print(f"VERDICT: {verdict}")
EOF
    log "stageA: ctx=$CTX rc=$rc => $(tr '\n' ' ' < "$OUT/debugA_ctx$CTX.verdict.txt")"
done

# ===========================================================================
# stage B: server parity (ON arm carries DEBUG=1 for the firing proof)
# ===========================================================================
python3 - "$PROMPT8K" "$OUT/parity_body.json" <<'EOF'
import json, sys
prompt = open(sys.argv[1], errors="replace").read()
json.dump({"prompt": prompt, "n_predict": 64, "temperature": 0, "seed": 1234,
           "cache_prompt": False, "return_tokens": True}, open(sys.argv[2], "w"))
EOF

for g in 0 1; do
    skip "parityB_$g" && { log "stageB: skip parityB_$g"; continue; }
    dbg=0; [ "$g" = 1 ] && dbg=1   # ON arm: firing proof in the server log
    log "stageB: parity arm SPARSE_FA=$g DEBUG=$dbg"
    pre="$(probe)"; echo "parityB_$g probe-pre=${pre}s" | tee -a "$OUT/probes.log"
    start_server "$g" "$dbg" 16384 "$OUT/serverB_$g.log"
    complete_req "$OUT/parity_body.json" "$OUT/completionB_$g.json" 600 | tee -a "$OUT/progress.log"
    stop_pid "$OUT/last.pid"
    post="$(probe)"; echo "parityB_$g probe-post=${post}s" | tee -a "$OUT/probes.log"
    orphan=$(ps aux | grep "[l]lama-server" | wc -l)
    log "stageB: parity_$g done orphans=$orphan env=[$(cat "$OUT/serverB_$g.env.txt" 2>/dev/null | tr '\n' ' ')]"
done

python3 - "$OUT" <<'EOF' > "$OUT/parityB_verdict.txt" 2>&1
import json, sys, os, re
out = sys.argv[1]
res = {}
for g in (0, 1):
    try:
        j = json.load(open(os.path.join(out, f"completionB_{g}.json")))
        res[g] = j.get("tokens")
        t = j.get("timings", {})
        print(f"parity_{g}: prompt_n={t.get('prompt_n')} pred_n={t.get('predicted_n')} pred_tps={t.get('predicted_per_second', 0):.2f} tokens={len(j.get('tokens', []))}")
    except Exception as e:
        res[g] = None
        print(f"parity_{g}: LOAD-FAIL {e}")
# ON-arm firing proof from the server log
try:
    slog = open(os.path.join(out, "serverB_1.log"), errors="replace").read()
    fa = [l for l in slog.splitlines() if "[FA-SPARSE]" in l]
    fins = [int(m.group(1)) for l in fa for m in [re.search(r"finite=(\d+)", l)] if m]
    ovf = sum(1 for l in fa if "OVERFLOW" in l)
    print(f"on-arm firing proof: fa_lines={len(fa)} finite_max={max(fins) if fins else '-'} overflow={ovf}")
except FileNotFoundError:
    print("on-arm firing proof: LOG-MISSING")
t0, t1 = res[0], res[1]
if t0 is None or t1 is None:
    print("VERDICT: DATA-MISSING")
elif t0 == t1:
    print(f"VERDICT: PARITY-EXACT ({len(t0)} tokens identical) — path ENGAGED in the on arm (firing proof above); pre-W3 exact parity")
else:
    n = min(len(t0), len(t1))
    first = next((i for i in range(n) if t0[i] != t1[i]), None)
    div = sum(1 for i in range(n) if t0[i] != t1[i])
    set_eq = sorted(t0) == sorted(t1)
    print(f"first_divergence={first} divergent={div}/{n} set_equal={set_eq}")
    # 2026-12-10: the first parity run mislabelled a set-DIFFERING divergence
    # as ORDER-DRIFT (this parser lacked the set check). Classify properly:
    #  - set-equal but reordered  => pure fp-order drift (W3 target class)
    #  - set-differing            => semantic divergence (near-tie flip on a
    #    pathological prompt, or a real path difference — the PPL gate +
    #    natural-prompt parity decide which; see the record)
    if set_eq:
        print("VERDICT: ORDER-DRIFT (set-preserving fp-order drift — pre-W3 tolerated; W3 upgrades the gate)")
    else:
        print("VERDICT: SEMANTIC-DIVERGENCE (token sets differ — near-tie flip or real path difference; PPL gate + natural-prompt parity decide acceptability)")
EOF
log "stageB: parity verdict: $(tr '\n' ' ' < "$OUT/parityB_verdict.txt")"

# ===========================================================================
# stage C: server-based ctx-ladder A-B-A
# ===========================================================================
BASE="Speculative decoding accelerates inference by drafting several candidate tokens with a small draft model and verifying them in parallel with the target model. The verification step runs one forward pass over the whole draft batch, so the cost of verifying k draft tokens is close to the cost of verifying one. Acceptance depends on how often the draft tokens agree with the target model distribution; temperature zero makes the target distribution deterministic. Sparse attention reduces the memory traffic of the attention step by gathering only the key-value rows that the indexer selects, instead of streaming the whole cache. "
BASE_LEN=${#BASE}   # 630 B; measured token efficiency ~5.78 B/tok on this text

build_prompt() { # <target_tokens> <outfile> [reps]
    local target="$1" outf="$2" reps="${3:-}"
    if [ -z "$reps" ]; then
        # first-impression estimate: 5.78 B/tok (calibrated on the parity prompt)
        reps=$(( target * 578 / 100 / BASE_LEN ))
        [ "$reps" -lt 1 ] && reps=1
    fi
    python3 -c "
import sys
base = open('$OUT/prompts/base.txt').read()
reps = int('$reps')
open('$outf', 'w').write(base * reps)
print('prompt built: reps=%d bytes=%d' % (reps, len(base) * reps))"
}

python3 -c "
base = '''$BASE'''
open('$OUT/prompts/base.txt', 'w').write(base)
print('base prompt bytes:', len(base))"

echo "ctx,arm,gate,reps,probe_pre,probe_post,prompt_n,pred_n,pred_tps,tokJ_pkg,W_pkg,tokens_sha,wall_s,rc" > "$OUT/ladder_index.csv"

ABORT=0
for CTX in $CTXS; do
    [ "$ABORT" = 1 ] && { log "campaign aborted (window contended) — data kept"; break; }
    TARGET=$((CTX - 128))
    PF="$OUT/prompts/ladder_${CTX}.txt"
    for pass in 1 2 3; do
        case $pass in
            1) GATE=0; ARM=off_a1 ;;
            2) GATE=1; ARM=on_b ;;
            3) GATE=0; ARM=off_a2 ;;
        esac
        LABEL="${ARM}_ctx${CTX}"
        if [ -n "${ARMS:-}" ]; then
            case ",${ARMS}," in *",$LABEL,"*) ;; *) log "skip $LABEL (ARMS filter)"; continue ;; esac
        fi
        log "stageC: ladder arm $LABEL start (SPARSE_FA=$GATE target prompt ${TARGET} tok)"
        if [ "$pass" = 1 ]; then
            build_prompt "$TARGET" "$PF"   # build once per ctx (pass 1); calibration may rebuild
        fi
        pre="$(probe)"
        sampler_start "$LABEL"
        t0=$(date +%s)
        start_server "$GATE" 0 "$CTX" "$OUT/serverC_$LABEL.log"
        if [ ! -s "$OUT/serverC_$LABEL.log" ] || ! curl -s -o /dev/null --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null; then
            : # start_server already waited; completion below will surface failures
        fi
        python3 - "$PF" "$OUT/bodyC_$LABEL.json" "$TARGET" <<'EOF'
import json, sys
prompt = open(sys.argv[1], errors="replace").read()
json.dump({"prompt": prompt, "n_predict": 128, "temperature": 0, "seed": 1234,
           "cache_prompt": False, "return_tokens": True}, open(sys.argv[2], "w"))
EOF
        complete_req "$OUT/bodyC_$LABEL.json" "$OUT/completionC_$LABEL.json" 1200 | tee -a "$OUT/progress.log"
        # calibration check on pass 1: prompt_n within 5% of target else rebuild once
        if [ "$pass" = 1 ]; then
            pn=$(python3 -c "
import json
try:
    j = json.load(open('$OUT/completionC_$LABEL.json'))
    print(j['timings']['prompt_n'])
except Exception:
    print(0)")
            if [ "$pn" != 0 ]; then
                dev=$(python3 -c "print(abs($pn - $TARGET) / $TARGET)")
                ok=$(python3 -c "print('yes' if $dev <= 0.05 else 'no')")
                if [ "$ok" = no ]; then
                    newreps=$(python3 -c "
import math
reps = max(1, int(round($TARGET * 5.78 * 1.0 / $BASE_LEN)))
# scale by the observed deviation
reps = max(1, int(round(reps * $TARGET / $pn)))
print(reps)")
                    log "stageC: CALIBRATION $LABEL prompt_n=$pn dev=$dev >5% — rebuilding prompt (reps=$newreps) and re-running this arm"
                    build_prompt "$TARGET" "$PF" "$newreps"
                    # discard the calibration completion, restart the arm once
                    stop_pid "$OUT/last.pid" 2>/dev/null || true
                    rm -f "$OUT/completionC_$LABEL.json"
                    pass_used=1
                    # one re-run (in-line, not recursive): rebuild body + completion
                    sampler_stop; sampler_start "$LABEL"
                    start_server "$GATE" 0 "$CTX" "$OUT/serverC_${LABEL}_recal.log"
                    python3 - "$PF" "$OUT/bodyC_$LABEL.json" "$TARGET" <<'EOF'
import json, sys
prompt = open(sys.argv[1], errors="replace").read()
json.dump({"prompt": prompt, "n_predict": 128, "temperature": 0, "seed": 1234,
           "cache_prompt": False, "return_tokens": True}, open(sys.argv[2], "w"))
EOF
                    complete_req "$OUT/bodyC_$LABEL.json" "$OUT/completionC_$LABEL.json" 1200 | tee -a "$OUT/progress.log"
                fi
            fi
        fi
        stop_pid "$OUT/last.pid"
        t1=$(date +%s)
        sampler_stop
        post="$(probe)"
        echo "$CTX,$ARM,$GATE,1,$pre,$post,,,,,$((t1 - t0))," >> "$OUT/ladder_index.csv.raw"
        python3 - "$OUT" "$CTX" "$ARM" "$GATE" "$pre" "$post" "$((t1 - t0))" <<'EOF' >> "$OUT/ladder_index.csv"
import json, sys, os, hashlib
out, ctx, arm, gate, pre, post, wall = sys.argv[1:8]
label = f"{arm}_ctx{ctx}"
f = os.path.join(out, f"completionC_{label}.json")
row = {"prompt_n": "", "pred_n": "", "pred_tps": "", "tokJ_pkg": "", "W_pkg": "", "tokens_sha": "", "rc": ""}
try:
    j = json.load(open(f))
    t = j.get("timings", {})
    row["prompt_n"] = t.get("prompt_n", "")
    row["pred_n"] = t.get("predicted_n", "")
    row["pred_tps"] = round(t.get("predicted_per_second", 0), 3)
    toks = j.get("tokens")
    row["tokens_sha"] = hashlib.sha256(json.dumps(toks).encode()).hexdigest()[:16] if toks else ""
except Exception:
    row["rc"] = "completion-fail"
# energy
ep = os.path.join(out, f"{label}.energy.csv")
if os.path.exists(ep):
    rs = []
    for line in open(ep):
        p = line.split()
        if len(p) == 3:
            try: rs.append((float(p[0]), int(p[1]), int(p[2])))
            except ValueError: pass
    if len(rs) >= 2:
        dt = rs[-1][0] - rs[0][0]
        if dt > 0:
            w_pkg = (rs[-1][2] - rs[0][2]) / 1e6 / dt
            row["W_pkg"] = round(w_pkg, 2)
            try:
                tps = float(row["pred_tps"])
                if w_pkg > 0 and tps > 0:
                    row["tokJ_pkg"] = round(tps / w_pkg, 3)
            except ValueError:
                pass
print(f"{ctx},{arm},{gate},1,{pre},{post},{row['prompt_n']},{row['pred_n']},{row['pred_tps']},{row['tokJ_pkg']},{row['W_pkg']},{row['tokens_sha']},{wall},{row['rc']}")
EOF
        tg=$(tail -1 "$OUT/ladder_index.csv" | cut -d, -f9)
        log "stageC: ladder arm $LABEL done prompt_n=$(tail -1 "$OUT/ladder_index.csv" | cut -d, -f7) tps=${tg:-?} probes=${pre}/${post}s"
        # abort gate: A-arm tps < ABORT_TPS (or unparsable) => contended window.
        # ABORT_TPS is env-configurable (default 15): the 15 threshold is
        # calibrated for SHORT ctx, where <15 t/s means contention. At 140k the
        # DENSE decode baseline is inherently ~14 t/s, so a fixed 15 MISFIRES on
        # a legitimate long-ctx arm (the 2026-12-10 first re-run aborted 140k
        # after one arm at 13.967 t/s with QUIET probes 8.86/7.72). For long-ctx
        # ladders set ABORT_TPS low (e.g. 5) and judge contention from the
        # per-arm sha256 probes (recorded per row) instead.
        if [ "${ARM:0:3}" = "off" ]; then
            ok=$(python3 -c "
try:
    v = float('$tg')
    print('yes' if v >= ${ABORT_TPS:-15} else 'no')
except Exception:
    print('no')")
            if [ "$ok" = no ]; then
                log "GATE: control $LABEL < ${ABORT_TPS:-15} t/s => WINDOW-CONTENDED — aborting campaign"
                ABORT=1
                break
            fi
        fi
    done
done

rm -f "$OUT/ladder_index.csv.raw"
log "probe-post-campaign: $(probe) s" | tee -a "$OUT/probes.log"

# --- verdict table ----------------------------------------------------------
python3 - "$OUT" <<'EOF' | tee "$OUT/ladder_verdict.txt"
import csv, os, sys
out = sys.argv[1]
rows = {}
with open(os.path.join(out, "ladder_index.csv")) as f:
    for r in csv.DictReader(f):
        rows.setdefault(int(r["ctx"]), {})[r["arm"]] = r
print("=== sparse-FA ctx-ladder verdict (server-based A-B-A, decode t/s AT ctx) ===")
print("ctx | prompt_n | A1 | B | A2 | on-vs-A delta% | drift% | grade | tok/J pkg A1/B/A2 | W_pkg A1/B/A2 | tokens identical (off1=on=off2)?")
for ctx in sorted(rows):
    a1, b, a2 = rows[ctx].get("off_a1"), rows[ctx].get("on_b"), rows[ctx].get("off_a2")
    if not (a1 and b and a2):
        print(f"{ctx} | INCOMPLETE")
        continue
    try:
        t1, tb, t2 = float(a1["pred_tps"]), float(b["pred_tps"]), float(a2["pred_tps"])
    except ValueError:
        print(f"{ctx} | PARSE-FAIL {a1['pred_tps']}/{b['pred_tps']}/{a2['pred_tps']}")
        continue
    ma = (t1 + t2) / 2
    delta = (tb - ma) / ma * 100 if ma > 0 else 0
    drift = abs(t1 - t2) / ma * 100 if ma > 0 else 999
    healthy = t1 >= 15 and t2 >= 15
    grade = "VERDICT-GRADE" if (healthy and drift <= 10) else "DIRECTIONAL"
    tj = "/".join(r["tokJ_pkg"] or "-" for r in (a1, b, a2))
    wp = "/".join(r["W_pkg"] or "-" for r in (a1, b, a2))
    shas = [r["tokens_sha"] for r in (a1, b, a2)]
    identical = "yes" if shas[0] and shas[0] == shas[1] == shas[2] else ("no" if all(shas) else "?")
    print(f"{ctx} | {a1['prompt_n']} | {t1:.2f} | {tb:.2f} | {t2:.2f} | {delta:+.2f}% | {drift:.2f}% | {grade} | {tj} | {wp} | {identical}")
EOF

log "W1-FINAL COMPLETE"
touch "$OUT/w1_final.done"
