#!/bin/bash
# sparse_fa_impl_w1_correct.sh — W1 correctness gates (brief W1.1 + W1.2):
#   stage A: DEBUG first-decode verification at EACH validation ctx
#            (2k/8k/32k/140k; GGML_SYCL_SPARSE_FA=1 + DEBUG=1, -n 8):
#            every [FA-SPARSE] line finite <= n_sel(2051), NO OVERFLOW;
#            2k must show ZERO lines (MIN_RATIO gate inert = the R9 check).
#   stage B: server parity — fixed ~12k-token prompt, greedy (temp=0 seed=1234),
#            n_predict=64, return_tokens:true; SPARSE_FA=0 vs 1 token-compare.
#            Pre-W3: order-drift tolerated (record max divergence); W3 upgrades.
#            Doubles as the W1.2 smoke (serve + completion + explicit-PID stop
#            + orphan check).
#   stage C: PPL — reference-invocation repro (ctx=512 b=512 chunks=2 ngl=99
#            fa=off) vs reference 1.1030 tol 0.02; + fa=on SPARSE_FA 0-vs-1
#            cross-check (ctx 512 => sparse gated off => must agree).
# Detached: setsid nohup ./sparse_fa_impl_w1_correct.sh >w1c.log 2>&1 </dev/null &
# Env: OUT (default ~/arc-infer-sparsefa/w1), SKIP_ARMS (comma list)
set -uo pipefail
W="$HOME/arc-infer-sparsefa"
OUT="${OUT:-$W/w1}"
TREE="$HOME/llama.cpp_mainline"
BIN="$TREE/build-sycl/bin"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
PROMPT="$W/parity_prompt.txt"
PORT="${PORT:-8199}"
mkdir -p "$OUT"
SKIP_ARMS="${SKIP_ARMS:-}"
skip() { case ",$SKIP_ARMS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }

probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

# --- stamps -------------------------------------------------------------------
{
    echo "=== sparse_fa_impl_w1_correct stamp host=$(hostname) date=$(date -u +%FT%TZ)"
    echo "tree_head=$(git -C "$TREE" rev-parse HEAD) branch=$(git -C "$TREE" branch --show-current)"
    echo "kernel=$(uname -r) compute-runtime=$(dpkg-query -W -f='${Version}' libze1 2>/dev/null || echo unknown)"
    echo "model=$(basename "$MODEL") model_sha=$(sha256sum "$MODEL" | cut -c1-16)"
    echo "bench_sha=$(sha256sum "$BIN/llama-bench" | cut -c1-16) server_sha=$(sha256sum "$BIN/llama-server" | cut -c1-16) ppl_sha=$(sha256sum "$BIN/llama-perplexity" | cut -c1-16)"
    echo "parity_prompt_sha=$(sha256sum "$PROMPT" | cut -c1-16) parity_prompt_bytes=$(stat -c %s "$PROMPT")"
    echo "request_body: n_predict=64 temperature=0 seed=1234 cache_prompt=default return_tokens=true (MTP-off: no --spec-type)"
} | tee "$OUT/stack.txt"

log "probe-pre-campaign: $(probe) s" | tee -a "$OUT/probes.log"

# --- stage A: DEBUG first-decode verification arms -----------------------------
# ctx ladder; -p ctx-128 -n 8 => decode n_kv in [ctx-127, ctx-120]
for CTX in 2048 8192 32768 143360; do
    skip "debug_$CTX" && { log "stageA: skip debug_$CTX"; continue; }
    P=$((CTX - 128))
    log "stageA: debug arm ctx=$CTX (SPARSE_FA=1 DEBUG=1, -p $P -n 8)"
    pre="$(probe)"; echo "debug_$CTX probe-pre=${pre}s" | tee -a "$OUT/probes.log"
    # NOTE: this llama-bench has NO -c flag — n_ctx = n_prompt + n_gen + depth
    # (tools/llama-bench/llama-bench.cpp:1279); -p ctx-128 -n 8 => n_ctx = ctx-120.
    GGML_SYCL_SPARSE_FA=1 GGML_SYCL_SPARSE_FA_DEBUG=1 timeout 1200 \
        "$BIN/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 -p "$P" -n 8 \
        > "$OUT/debug_ctx$CTX.log" 2>&1
    rc=$?
    post="$(probe)"; echo "debug_$CTX probe-post=${post}s" | tee -a "$OUT/probes.log"
    python3 - "$OUT/debug_ctx$CTX.log" "$CTX" "$rc" <<'EOF' > "$OUT/debug_ctx$CTX.verdict.txt" 2>&1
import re, sys
logf, ctx, rc = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
lines = open(logf, errors="replace").read().splitlines()
fa = [l for l in lines if "[FA-SPARSE]" in l]
fins = [int(m.group(1)) for l in fa for m in [re.search(r"finite=(\d+)", l)] if m]
ovf = sum(1 for l in fa if "OVERFLOW" in l)
env = [l.strip() for l in lines if "GGML_SYCL_SPARSE_FA:" in l]
if ctx < 5120:
    verdict = "INERT-AS-DESIGNED" if len(fa) == 0 else "UNEXPECTED-ACTIVATION"
else:
    if not fa:
        verdict = "NO-LINES-UNEXPECTED"
    elif ovf:
        verdict = "OVERFLOW-FAIL"
    elif max(fins) > 2051:
        verdict = "FINITE-EXCEEDS-NSEL-FAIL"
    else:
        verdict = "PASS"
print(f"ctx={ctx} rc={rc} fa_sparse_lines={len(fa)} finite_min={min(fins) if fins else '-'} finite_max={max(fins) if fins else '-'} overflow={ovf} env={env[:1]}")
print(f"VERDICT: {verdict} (gate: 2k inert=0 lines; >=8k lines finite<=2051 no OVERFLOW)")
EOF
    log "stageA: ctx=$CTX rc=$rc => $(cat "$OUT/debug_ctx$CTX.verdict.txt" | tr '\n' ' ')"
done

# --- stage B: server parity (off vs on) + smoke --------------------------------
stop_pid() { # <pidfile> — explicit-PID kill, never pkill
    local pid; pid="$(cat "$1" 2>/dev/null)"; [ -n "$pid" ] || return 0
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 15); do kill -0 "$pid" 2>/dev/null || return 0; sleep 1; done
    kill -9 "$pid" 2>/dev/null || true
}
# orphan safety: a script-level failure path must not leave a server holding VRAM
trap 'stop_pid "$OUT/parity.pid"' EXIT
wait_health() { # <timeout_s>
    local t=${1:-420} i=0
    while [ "$i" -lt "$t" ]; do
        if curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q 200; then
            return 0
        fi
        local pid; pid="$(cat "$OUT/parity.pid" 2>/dev/null)"
        if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then return 1; fi
        sleep 2; i=$((i+2))
    done
    return 1
}

python3 - "$PROMPT" "$OUT/parity_body.json" <<'EOF'
import json, sys
prompt = open(sys.argv[1], errors="replace").read()
body = {"prompt": prompt, "n_predict": 64, "temperature": 0, "seed": 1234,
        "cache_prompt": False, "return_tokens": True}
json.dump(body, open(sys.argv[2], "w"))
EOF

for g in 0 1; do
    skip "parity_$g" && { log "stageB: skip parity_$g"; continue; }
    log "stageB: parity arm SPARSE_FA=$g start"
    pre="$(probe)"; echo "parity_$g probe-pre=${pre}s" | tee -a "$OUT/probes.log"
    # NO setsid here: $! must be the server's real PID for the explicit-PID stop
    # (setsid forks when the shell is a pgroup leader => $! would be the wrapper).
    # The script itself is already detached at launch; trap EXIT stops orphans.
    GGML_SYCL_SPARSE_FA=$g "$BIN/llama-server" -m "$MODEL" -ngl 99 -fa on \
        -c 16384 --port "$PORT" --host 127.0.0.1 --no-webui \
        > "$OUT/server_parity_$g.log" 2>&1 < /dev/null &
    echo $! > "$OUT/parity.pid"
    if wait_health 480; then
        timeout 300 curl -s http://127.0.0.1:$PORT/completion \
            -H "Content-Type: application/json" -d @"$OUT/parity_body.json" \
            > "$OUT/completion_parity_$g.json" 2>"$OUT/completion_parity_$g.curl_err"
        echo "completion_rc=$?" | tee -a "$OUT/progress.log"
    else
        log "stageB: parity_$g server UNHEALTHY (see server log)"
        echo "server_unhealthy" > "$OUT/completion_parity_$g.json"
    fi
    stop_pid "$OUT/parity.pid"
    post="$(probe)"; echo "parity_$g probe-post=${post}s" | tee -a "$OUT/probes.log"
    orphan=$(ps aux | grep "[l]lama-server" | wc -l)
    log "stageB: parity_$g done orphans=$orphan (smoke: serve+completion+explicit-PID stop)"
done

python3 - "$OUT" <<'EOF' > "$OUT/parity_verdict.txt" 2>&1
import json, sys, os
out = sys.argv[1]
res = {}
for g in (0, 1):
    f = os.path.join(out, f"completion_parity_{g}.json")
    try:
        j = json.load(open(f))
        res[g] = j.get("tokens")
    except Exception as e:
        res[g] = None
t0, t1 = res[0], res[1]
if t0 is None or t1 is None:
    print("VERDICT: DATA-MISSING (arm completion failed — see logs)")
elif t0 == t1:
    print(f"VERDICT: PARITY-EXACT ({len(t0)} tokens identical) — pre-W3 this is already bit-class parity")
else:
    n = min(len(t0), len(t1))
    first = next((i for i in range(n) if t0[i] != t1[i]), None)
    div = sum(1 for i in range(n) if t0[i] != t1[i])
    print(f"tokens: off={len(t0)} on={len(t1)} first_divergence={first} divergent_positions={div}/{n}")
    print("VERDICT: ORDER-DRIFT (pre-W3 tolerated class — record divergence, gate upgrades at W3)" if first is not None else "VERDICT: PARITY-EXACT")
EOF
log "stageB: parity verdict: $(cat "$OUT/parity_verdict.txt" | tr '\n' ' ')"

# --- stage C: PPL arms ----------------------------------------------------------
# C1: reference-invocation repro (fa=off) vs reference 1.1030 tol 0.02
# C2/C3: fa=on SPARSE_FA 0-vs-1 cross-check (ctx 512 => sparse inert => must agree)
# Fixture = scripts/tests/fixtures/ppl_sample.txt (sha256-pinned convention,
# docs/ENGINE-SLICE.md §5.2); invocation mirrors engine-op S6 / mtpdv WI-2.
FIXTURE="$W/fixtures/ppl_sample.txt"
run_ppl() { # <label> <fa> <sparse_fa>
    local label="$1" fa="$2" g="$3"
    skip "ppl_$label" && { log "stageC: skip ppl_$label"; return 0; }
    log "stageC: ppl arm $label (fa=$fa SPARSE_FA=$g)"
    pre="$(probe)"; echo "ppl_$label probe-pre=${pre}s" | tee -a "$OUT/probes.log"
    GGML_SYCL_SPARSE_FA=$g timeout 1200 "$BIN/llama-perplexity" -m "$MODEL" \
        -f "$FIXTURE" -c 512 -b 512 --chunks 2 --ppl-output-type 0 --no-warmup \
        -ngl 99 -fa "$fa" \
        > "$OUT/ppl_$label.log" 2>&1
    local rc=$?
    post="$(probe)"; echo "ppl_$label probe-post=${post}s" | tee -a "$OUT/probes.log"
    python3 - "$OUT/ppl_$label.log" "$rc" "$label" "$fa" "$g" <<'EOF' > "$OUT/ppl_$label.verdict.txt" 2>&1
import re, sys
logf, rc, label, fa, g = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
txt = open(logf, errors="replace").read()
m = re.search(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.eE+-]+)", txt)
chunks = re.findall(r"\[(\d+)\]([0-9.]+),", txt)
if m:
    p = float(m.group(1))
    print(f"arm={label} rc={rc} fa={fa} sparse_fa={g} final_ppl={p:.4f} +/-{m.group(2)} chunks={chunks}")
    print(f"VERDICT: {'PASS' if abs(p - 1.1030) <= 0.02 else 'FAIL'} vs reference 1.1030 tol 0.02 (delta {p-1.1030:+.4f})")
else:
    print(f"arm={label} rc={rc} fa={fa} sparse_fa={g} PPL-PARSE-FAIL")
    print("VERDICT: PARSE-FAIL")
EOF
    log "stageC: ppl $label => $(tr '\n' ' ' < "$OUT/ppl_$label.verdict.txt")"
}
run_ppl ref_repro off 0   # reference invocation (fa=off): tree sanity vs 1.1030
run_ppl faon_off on  0    # fa=on baseline arm
run_ppl faon_on  on  1    # fa=on sparse arm (ctx 512 => gated off => cross-check)

python3 - "$OUT" <<'EOF' > "$OUT/ppl_crosscheck.txt" 2>&1
import re, sys, os
out = sys.argv[1]
def ppl(l):
    try:
        m = re.search(r"Final estimate: PPL = ([0-9.]+)",
                      open(os.path.join(out, f"ppl_{l}.log"), errors="replace").read())
        return float(m.group(1)) if m else None
    except FileNotFoundError:
        return None
a, b = ppl("faon_off"), ppl("faon_on")
if a is None or b is None:
    print("CROSS-CHECK: DATA-MISSING")
else:
    print(f"faon_off={a} faon_on={b} |delta|={abs(a-b):.4f}")
    print(f"VERDICT: {'PASS' if abs(a-b) <= 0.02 else 'FAIL'} (ctx 512 => sparse gated OFF => arms must agree within 0.02)")
EOF
log "stageC: ppl cross-check: $(tr '\n' ' ' < "$OUT/ppl_crosscheck.txt")"

log "W1-CORRECT COMPLETE"
touch "$OUT/w1_correct.done"
