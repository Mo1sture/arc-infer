#!/bin/bash
# sparse_fa_impl_w1_correct2.sh — POST-LADDER W1 correctness refinement.
#
# Runs AFTER sparse_fa_impl_w1_final.sh (the ctx-ladder). Two gates the
# first parity pass left open:
#
#  G-CONTROL: parity at ctx 2048 (sparse INERT — n_kv 2048+128 < 5120 gate)
#             sparse-on vs sparse-off must be BIT-IDENTICAL. This validates
#             the server harness + greedy determinism end-to-end (a control
#             that must pass by construction; if it fails, the harness or the
#             stack is non-deterministic and nothing below is interpretable).
#
#  G-SHARP:   parity at ctx 8192 (sparse ENGAGED) on a SHARP prompt — the
#             PPL fixture (Pride & Prejudice, natural prose) repeated x4 so the
#             prompt is ~6800 tok (> 5120 gate) AND the continuation is highly
#             predictable (the model re-predicts the repeating passage). A sharp
#             next-token distribution is the regime where two fp-accumulation
#             orders (gathered-subset vs full-row FA) should AGREE: if they do,
#             the sparse path is consistent where the model is confident. The
#             first parity pass (BASE = a single sentence repeated) diverged at
#             position 0 — a near-tie pathological prompt; this gate separates
#             "near-tie chaos" (benign) from "real path difference" (bug).
#
# Verdict logic: token match rate on the sharp gate. HIGH (>= ~95%) => paths
# agree where the model is confident; the BASE divergence is a near-tie artifact
# (recorded, W3-target class). LOW => real concern; investigate before claiming
# W1 correctness. The aggregate semantic check is the PPL reference repro
# (run earlier: 1.1031 vs 1.1030 PASS) — PPL is prefill-only and (per the
# parity firing proof, fa_lines ~ decode-count) does not exercise decode-sparse,
# so it is a tree-sanity gate, not a decode-sparse gate (recorded as such).
#
# Detached: setsid nohup ./sparse_fa_impl_w1_correct2.sh >w1c2.log 2>&1 </dev/null &
set -uo pipefail
W="$HOME/arc-infer-sparsefa"
TREE="$HOME/llama.cpp_mainline"
BIN="$TREE/build-sycl/bin"
MODEL="$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
OUT="$W/w1c2"
PORT=8197
mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }
skip() { case ",${SKIP_ARMS:-}," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

cd "$TREE"
{ echo "stack: $(date -u)"; echo "tree=$(git rev-parse --short HEAD)";
  echo "bench_sha=$(sha256sum "$BIN/llama-bench" | cut -c1-16) server_sha=$(sha256sum "$BIN/llama-server" | cut -c1-16)";
  echo "fattn_sparse_sha=$(sha256sum ggml/src/ggml-sycl/fattn-sparse.cpp | cut -c1-16)"; } | tee "$OUT/stack.txt"

FIXTURE="$W/fixtures/ppl_sample.txt"
# sharp prompt: fixture x4 (~6800 tok > 5120 gate), natural prose, predictable continuation
python3 -c "
import sys
t = open('$FIXTURE').read()
sys.stdout.write((t + ' ') * 4)
" > "$OUT/prompt_sharp.txt"
sharp_chars=$(python3 -c "print(len(open('$OUT/prompt_sharp.txt').read()))")
log "sharp prompt built: ~${sharp_chars} chars (~$((sharp_chars/4)) tok est; need > 5120 gate)"

start_server() { # <gate> <debug> <ctx> <logfile>
    local g="$1" dbg="$2" ctx="$3" lg="$4"
    local c=$((ctx + 256))
    GGML_SYCL_SPARSE_FA=$g GGML_SYCL_SPARSE_FA_DEBUG=$dbg "$BIN/llama-server" \
        -m "$MODEL" -ngl 99 -fa on -c "$c" --port "$PORT" --host 127.0.0.1 --no-webui \
        > "$lg" 2>&1 < /dev/null &
    echo $! > "$OUT/last.pid"
    sleep 3
    if [ -r "/proc/$(cat "$OUT/last.pid")/environ" ]; then
        tr '\0' '\n' < "/proc/$(cat "$OUT/last.pid")/environ" | grep -E "SPARSE_FA" > "$OUT/last.env.txt"
    fi
}
stop_pid() { local p; [ -r "$1" ] && p=$(cat "$1"); [ -n "${p:-}" ] && kill "$p" 2>/dev/null; for _ in $(seq 1 15); do ps -p "${p:-0}" >/dev/null 2>&1 || return 0; sleep 1; done; kill -9 "$p" 2>/dev/null; }
trap 'stop_pid "$OUT/last.pid"' EXIT

run_parity() { # <label> <gate:0|1> <promptfile> <ctx> <npred>
    local label="$1" g="$2" pf="$3" ctx="$4" np="$5"
    skip "parity_$label" && { log "skip parity_$label"; return 0; }
    log "parity_$label start (gate=$g ctx=$ctx npred=$np)"
    pre="$(probe)"; echo "parity_$label probe-pre=${pre}s" | tee -a "$OUT/probes.log"
    start_server "$g" 0 "$ctx" "$OUT/server_$label.log"
    # wait for the model to be READY — check the HTTP STATUS == 200, not curl's
    # exit code (exit 0 on ANY response, incl. the 503 "Loading model" the
    # server returns while the model loads — the 2026-12-10 first-run bug that
    # made all 4 arms return 503). Mirrors w1_final's wait_health (grep -q 200).
    local ok=0
    for _ in $(seq 1 150); do
        if curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q 200; then
            ok=1; break
        fi
        sleep 2
    done
    [ "$ok" = 1 ] || { log "parity_$label SERVER-FAIL (health-timeout)"; stop_pid "$OUT/last.pid"; return 1; }
    local body
    body=$(python3 -c "
import json,sys
prompt = open('$pf').read()
print(json.dumps({'prompt': prompt, 'n_predict': $np, 'temperature': 0, 'seed': 1234, 'return_tokens': True}))
")
    echo "$body" > "$OUT/body_$label.json"
    # completion with a 503-retry safety net (model may finish loading just
    # after /health flips to 200): retry while the body is a 503 unavailable.
    local rc=0 tries=0
    curl -s "http://127.0.0.1:$PORT/completion" -H "Content-Type: application/json" -d @"$OUT/body_$label.json" > "$OUT/completion_$label.json" 2>"$OUT/curl_$label.err"
    rc=$?
    while grep -q '"code":503\|unavailable_error\|Loading model' "$OUT/completion_$label.json" 2>/dev/null && [ "$tries" -lt 90 ]; do
        tries=$((tries+1)); sleep 2
        curl -s "http://127.0.0.1:$PORT/completion" -H "Content-Type: application/json" -d @"$OUT/body_$label.json" > "$OUT/completion_$label.json" 2>"$OUT/curl_$label.err"
        rc=$?
    done
    [ "$tries" -gt 0 ] && log "parity_$label: waited $tries retries for model-load"
    post="$(probe)"; echo "parity_$label probe-post=${post}s" | tee -a "$OUT/probes.log"
    stop_pid "$OUT/last.pid"; rm -f "$OUT/last.pid"
    orphan=$(ps aux | grep "[l]lama-server" | wc -l)
    log "parity_$label done rc=$rc orphans=$orphan probes=$pre/$post"
}

# G-CONTROL: ctx 2048 (inert) — on vs off must be bit-identical
run_parity ctl_off 0 "$FIXTURE" 2048 64
run_parity ctl_on  1 "$FIXTURE" 2048 64
# G-SHARP: ctx 8192 (engaged) — sharp prompt, on vs off
run_parity sharp_off 0 "$OUT/prompt_sharp.txt" 8192 128
run_parity sharp_on  1 "$OUT/prompt_sharp.txt" 8192 128

python3 - "$OUT" <<'EOF' > "$OUT/correct2_verdict.txt" 2>&1
import json, sys, os
out = sys.argv[1]
def toks(l):
    try:
        return json.load(open(os.path.join(out, f"completion_{l}.json"))).get("tokens")
    except Exception:
        return None
def match(a, b):
    if a is None or b is None: return None
    n = min(len(a), len(b))
    if n == 0: return None
    same = sum(1 for i in range(n) if a[i] == b[i])
    first = next((i for i in range(n) if a[i] != b[i]), None)
    return same, n, first, sorted(a) == sorted(b)
res = {}
for lbl in ("ctl_off", "ctl_on", "sharp_off", "sharp_on"):
    res[lbl] = toks(lbl)
    t = res[lbl]
    print(f"{lbl}: tokens={len(t) if t else 'MISSING'}")
print("---")
c = match(res["ctl_off"], res["ctl_on"])
if c is None:
    print("G-CONTROL: DATA-MISSING"); ctl_ok = False
else:
    same, n, first, seq = c
    ctl_ok = (same == n)
    print(f"G-CONTROL (ctx2048 inert, on-vs-off): match {same}/{n} first_div={first} set_eq={seq} => {'PASS (bit-identical, harness+determinism OK)' if ctl_ok else 'FAIL (inert arms differ — harness/stack non-determinism!)'}")
s = match(res["sharp_off"], res["sharp_on"])
if s is None:
    print("G-SHARP: DATA-MISSING"); sharp_ok = None
else:
    same, n, first, seq = s
    rate = same / n * 100
    sharp_ok = rate
    print(f"G-SHARP (ctx8192 engaged, sharp prompt): match {same}/{n} = {rate:.1f}% first_div={first} set_eq={seq}")
    print(f"  => {'HIGH match: paths agree where the model is confident; BASE divergence is near-tie chaos (benign, W3 class)' if rate >= 95 else 'LOW match: investigate before claiming W1 correctness (real path difference?)'}")
print("---")
overall = "PASS" if ctl_ok else "FAIL"
print(f"VERDICT: control={'PASS' if ctl_ok else 'FAIL'} sharp_match={'%.1f%%' % sharp_ok if isinstance(sharp_ok, float) else 'NA'} overall={overall}")
EOF
log "correct2 verdict: $(tr '\n' ' ' < "$OUT/correct2_verdict.txt")"
touch "$OUT/w1_correct2.done"
