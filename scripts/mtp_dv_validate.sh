#!/usr/bin/env bash
# mtp_dv_validate.sh — MTP fused draft-verify host-validation driver SKELETON
# (Phase 2 kernel backlog item 3; design record:
#  results/mtp-draft-verify-design/README.md §7; brief:
#  results/mtp-draft-verify-design/IMPLEMENTATION-BRIEF.md).
#
# Encodes the §7 protocol as an executable skeleton: window gating, stamped
# arms, correctness-first ordering, A-B-A with BOTH control legs, drift/abort
# gates, V-D determinism fixture, optional V-C collapse-repro (manual).
# Patterns: fused_perf_ab.sh (probe-gate + abort-gate), mtp_ab_probe.sh
# (sha_probe + explicit-PID stop + harness sampling), SERVING.md §9 (handoff).
#
# MODES:
#   --dry-run   print the gated plan + run the off-host gate logic against
#               synthetic values (RPi-testable; no GPU, no server, no build).
#   (default)   host execution — requires the WI-1..WI-4 artifacts to exist;
#               the GPU arms below are STUBS marked <WI-n>: the implementing
#               child fills them in from the brief (the harness invocations
#               are given; the build/test binaries come from the work items).
#
# Gates of record (all cited in the design record §7):
#   - window: sha256-1GB quiet ~5.3-6.2s (gate <7.0s) vs contended 9-16s
#     (HOST.md:81-82) / 13-30s (RESUME-20261209.md:27); marginal 7-13s defer.
#   - abort: any arm <15 t/s => NOT comparable, campaign ABORTED (partial
#     data kept); for a fused arm a <15 event additionally triggers V-C1.
#   - drift: control arms <=10% between mirrored passes (target <=1%);
#     cross-pass direction agreement <=5 pp flag.
#   - stamps: kernel/release, compute-runtime, LZ/UR, icpx, model sha-prefix,
#     binary sha-prefixes, window class + probes, REQUEST BODY per run
#     (temp/seed/cache_prompt/n_predict — the attribution §Implications-4
#     lesson: the request body is an experimental variable).
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"

TREE="${TREE:-$HOME/llama.cpp_mainline}"          # engine tree of record (F-EP1 lands here first)
BIN="${BIN:-$TREE/build-sycl/bin}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
OUT="${OUT:-$HOME/arc-infer-mtp-dv/$(date -u +%Y%m%dT%H%M%Z)}"
PORT_FUSED="${PORT_FUSED:-8130}"                  # avoids slice 8100, serving-dev 8120, probes 8099
REPS="${REPS:-3}"                                 # verdict-grade runs want 3 (fused_perf_ab.sh convention)
N_PREDICT="${N_PREDICT:-256}"                     # bounded generation (protocol §7)
SEED="${SEED:-1234}"                              # pinned sampling (SERVING.md §6 sampling-pin policy)
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1

log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/driver.log" 2>/dev/null || echo "$(date -u +%FT%TZ) $*"; }

# ---------------------------------------------------------------- gates ----
classify_window() { # <probe_seconds> -> quiet|marginal|contended
  python3 - "$1" <<'EOF'
import sys
t = float(sys.argv[1].split()[0])
print("quiet" if t < 7.0 else ("marginal" if t <= 13.0 else "contended"))
EOF
}

gate_check() { # <control1> <treated> <control2> -> verdict line; rc 0 = verdict-grade
  python3 - "$1" "$2" "$3" <<'EOF'
import sys
c1, f1, c2 = (float(x) for x in sys.argv[1:4])
mc = (c1 + c2) / 2
drift = abs(c1 - c2) / mc * 100 if mc else 999.0
ratio = (f1 / mc - 1) * 100 if mc else 0.0
ok = c1 >= 15 and c2 >= 15 and drift <= 10
print(f"mean_control={mc:.2f} drift={drift:.1f}% treated_ratio={ratio:+.1f}% => "
      + ("VERDICT-GRADE" if ok else "NOT-VERDICT-GRADE")
      + " (gates: controls>=15 t/s, drift<=10%)")
sys.exit(0 if ok else 1)
EOF
}

sha_probe() { # <label> -> prints "<seconds> <class>" on stdout ONLY (log line goes to driver.log, not captured)
  local t
  if [ "$DRY" = 1 ]; then
    t="5.80"  # synthetic quiet-band value for the dry run
  else
    dd if=/dev/zero of=/dev/shm/t1g bs=1M count=1024 2>/dev/null
    t="$( { /usr/bin/time -f "%e" sha256sum /dev/shm/t1g; } 2>&1 >/dev/null | tail -1 )"
    rm -f /dev/shm/t1g
  fi
  local cls; cls="$(classify_window "$t")"
  log "sha_probe[$1]: ${t}s class=${cls}" >/dev/null   # tee -> driver.log; stdout discarded
  echo "$t $cls"
}

stamps() {
  {
    echo "host=$(hostname) date=$(date -u +%FT%TZ)"
    echo "tree=$TREE pin=$(git -C "$TREE" describe --tags 2>/dev/null || echo unknown) head=$(git -C "$TREE" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    echo "compute-runtime=$(dpkg-query -W -f='${Version}' libze-intel-gpu1 2>/dev/null || echo unknown)"
    echo "kernel=$(uname -r)"
    echo "model=$MODEL sha256-prefix=$(sha256sum "$MODEL" 2>/dev/null | cut -c1-16 || echo n/a)"
    echo "bin-sha-prefixes:"; ls "$BIN"/llama-{server,bench,perplexity} 2>/dev/null | while read -r b; do echo "  $(basename "$b") $(sha256sum "$b" | cut -c1-16)"; done
    echo "request-body-policy: temp=0 seed=$SEED cache_prompt=false n_predict=$N_PREDICT (STAMP EVERY RUN)"
    echo "fep1-decision: $(cat "$REPO/results/kernel-fep1/DECISION" 2>/dev/null || echo 'NOT-LANDED-at-design-time (read results/kernel-fep1/ before WI-2; fallback MODE=1 per observed sibling signal)')"
  } | tee -a "$OUT/stack.txt"
}

# ------------------------------------------------------------- stages ----
stage_plan() {
  log "== STAGE 0: plan + preconditions =="
  log "arms (A-B-A, BOTH legs — record §7.3):"
  log "  pair-1 (fusion prize):  fused-on  stock-on  fused-on   (GGML_SYCL_MTP_DV=1 vs =0)"
  log "  pair-2 (MTP value):     fused-on  no-MTP    fused-on   (spec flags on vs off)"
  log "  correctness-first ordering: WI-1/WI-2 op gates -> WI-3 acceptance-parity -> PPL -> V-D, THEN perf"
  log "  window gating: quiet <7.0s proceed / 7-13s defer / >13s abort; arm abort <15 t/s"
  [ "$DRY" = 1 ] || {
    log "PRECOND: F-EP1 decision read (results/kernel-fep1/) + build-tree window agreed + host health checked (RESUME-20261209.md:54-56)"
    log "PRECOND: WI-0 census committed (results/mtp-draft-verify-design/raw/) — op placement confirmed"
  }
}

stage_window() { # <label>
  local out cls t
  out="$(sha_probe "$1")"; t="${out%% *}"; cls="${out##* }"
  log "window[$1]: ${t}s -> ${cls}"
  if [ "$cls" = contended ]; then log "WINDOW ABORT (contended)"; return 2; fi
  if [ "$cls" = marginal ]; then log "WINDOW DEFER (marginal 7-13s)"; return 1; fi
  return 0
}

run_mtp_arm() { # <label> <port> <mtp: on-fused|on-stock|off> — <WI-3/WI-5>: server launch + harness sample
  local label="$1" port="$2" mtp="$3"
  log "arm[$label] mtp=$mtp start (server on :$port, sample n_predict=$N_PREDICT temp0 seed=$SEED cache_prompt=false)"
  if [ "$DRY" = 1 ]; then
    log "arm[$label] DRY-RUN (stub: <WI-5> serve via serving_dev/engine_slice pattern + eval_harness.py mtp-sample --log; explicit-PID stop; acceptance parsed from the draft-acceptance line :831-835)"
    return 0
  fi
  log "arm[$label] <WI-5 FILL-IN> — see IMPLEMENTATION-BRIEF.md §2 WI-5 + §5"
  return 1
}

run_bench_leg() { # <label> <fused 0|1|off> — <WI-5>: llama-bench tg128 A-B-A leg
  local label="$1" fused="$2"
  log "bench-leg[$label] fused=$fused (llama-bench -p 0 -n 128 -ngl 99 -fa 1, REPS=$REPS — fused_perf_ab.sh pattern)"
  if [ "$DRY" = 1 ]; then
    log "bench-leg[$label] DRY-RUN gate-logic check with synthetic values:"
    if gate_check 30.0 33.0 30.5; then log "  gate logic: PASS path exercised"; else log "  gate logic: FAIL path (unexpected in dry)"; fi
    return 0
  fi
  log "bench-leg[$label] <WI-5 FILL-IN>"
  return 1
}

stage_correctness() {
  log "== STAGE C: correctness-first (timing gated on checks by construction) =="
  log "C1 op-level: test_mtp_dv_fused — B∈{2,3,4,5,8} x gate/up/down x 40 instances; MODE=1 bitwise dump-gate; MODE=2 <=1e-7 rel + PPL; no_alloc=true; USM tensor_set/get I/O; poison-ids; pad+gid guards (engine-op S1 lessons)"
  log "C2 acceptance-parity: fused draft tokens == stock on greedy prompts + counter parity (R7)"
  log "C3 E2E PPL: llama-perplexity vs reference, rel-delta <=0.02 (ENGINE-SLICE precedent)"
  log "C4 V-D determinism: eval_harness.py determinism --repeats 3 --n_predict 64 (temp0/seed1234/cache_prompt=false) x n>=3 FRESH instances x cross-window + OUTPUT-PRESERVATION gate (fused MTP-on greedy == MTP-off greedy token-for-token) + same-window stock control re-run"
  [ "$DRY" = 1 ] || log "C1-C4 <WI-5 FILL-IN> — gates block the perf stages"
}

stage_vd() {
  log "== STAGE D: V-D determinism fixture (pre-registered — record §6) =="
  log "verdict classes: PASS x n (>=3 fresh instances, cross-window) + V-D2 output-preservation -> §6.1 restoration CANDIDATE (parent/serve-doc decides the contract flip); FAIL/DIVERGE -> record (closes the deferred bisect question cheaply)"
  [ "$DRY" = 1 ] || log "V-D <WI-5 FILL-IN>"
}

stage_vc() {
  log "== STAGE V-C (OPTIONAL — monitored window only, user-approved; record §5) =="
  log "V-C1 collapse-repro: xe unbind/bind 0000:01:00.0 -> first MTP gen; fused-vs-stock n>=3 each; QEMU-power-cycle-only recovery => deliberately un-automated"
  log "V-C2 long-idle first-MTP observation; V-C3 idle->throwaway-32-tok->real warmup test (E3 lead)"
  log "verdict classes pre-registered: survive-where-stock-collapsed -> immunity CONFIRMED; collapse-too -> WITHDRAWN (device-global mechanism)"
}

stage_records() {
  log "== STAGE R: records =="
  log "record dir: $OUT — raw logs/CSVs + stack.txt + probes + driver.log + verdict-schema JSON+MD per run + WI-4 counter extracts + V-D/V-C verdicts + F-EP1 decision readout"
  log "WI-4 overlap counter resolves the [1x, ceiling] bracket to a number -> the go/no-go input (record §3.3/§7.3)"
}

# ---------------------------------------------------------------- main ----
if [ "$DRY" = 1 ]; then
  OUT="$(mktemp -d)/mtp-dv-dryrun"   # ephemeral; dry-run leaves no trace in $HOME or the repo
fi
mkdir -p "$OUT" 2>/dev/null || true
log "=== mtp_dv_validate start (dry=$DRY) out=$OUT ==="
[ "$DRY" = 1 ] || stamps

stage_plan
stage_correctness
if [ "$DRY" = 1 ]; then
  # dry-run: exercise the window gate + the arm/bench stubs with synthetic values
  stage_window dry-pre || log "dry window-gate returned non-quiet (expected: synthetic quiet)"
  run_mtp_arm dry-fused-1 "$PORT_FUSED" on-fused
  run_mtp_arm dry-stock-1 8131 on-stock
  run_mtp_arm dry-off-1   8132 off
  run_bench_leg dry-fused 1
  run_bench_leg dry-stock 0
  stage_vd; stage_vc; stage_records
  log "=== DRY-RUN COMPLETE: plan + gate logic exercised; no GPU touched ==="
  exit 0
fi

rc=0
stage_window pre || rc=$?
[ "$rc" = 2 ] && { log "campaign ABORTED (contended window)"; exit 2; }
log "<WI-5> execute the gated protocol from here (correctness gates C1-C4 first, then pair-1/pair-2 A-B-A, then bench legs, then V-D; optional V-C with user approval)"
exit "$rc"