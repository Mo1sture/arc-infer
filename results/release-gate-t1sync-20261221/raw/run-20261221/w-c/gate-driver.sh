#!/usr/bin/env bash
# gate-driver.sh — release-gate verification lane windows (results/release-gate-t1sync-20261221).
# Usage: gate-driver.sh <gate-a|gate-b|gate-c> <OUT-dir> <window-label>
#   gate-a: A0-A6 zero-config UNSET-arm census (mechanism; 7 server starts).
#   gate-b: determinism sessions B-cell-1 (4k np1) x3 + B-cell-2 (286720 np1 q8_0) x3.
#   gate-c: w0 anchor + C1 re-anchor leg (3x -p 512 -n 128 -r 3).
# SERVING-DOWN variant: no restart phase; exit trap clears stray llama-server, never restarts.
# Rules of record: results/release-gate-t1sync-20261221/PRE-REGISTRATION.md.
# Exit: 0 ran; 2 DEFERRED; 3 standing band violation; 4 device-suspect.
set -u
MODE="$1"; OUT="$2"; WLABEL="$3"
MODEL=~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
BIN=~/llama.cpp_mainline/build-sycl/bin
CLIENT=~/arc-infer-w4-adopt/sparse_fa_batch_client.py
HARNESS="$OUT/eval_harness.py"
FIXTURE="$OUT/ppl_sample.txt"
QUIET=6.2; MARG=12.0
ARM_TIMEOUT=1200
ACQ_DEADLINE_MIN=12
mkdir -p "$OUT"
LOG="$OUT/progress.log"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }

probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
classify() {
  case "${1:-}" in
    ''|*[!0-9.]*) echo DEGRADED ;;
    *) awk -v v="$1" -v q="$QUIET" -v m="$MARG" 'BEGIN{ v+=0; if (v<=q+0) print "QUIET"; else if (v<=m+0) print "MARGINAL"; else print "DEGRADED" }' ;;
  esac
}
PROBE_V=""
probe_mark() { local v c; v="$(probe)"; c="$(classify "$v")"; echo "$(date -u +%FT%TZ) $1 ${v:-NA} $c" >> "$OUT/probes.log"; PROBE_V="${v:-NA}"; }
pmark() { probe_mark "$1"; echo "${PROBE_V}:$(classify "$PROBE_V")"; }

sibling_stamp() {
  local s
  s=$(ps -eo pid,user,comm,args --no-headers 2>/dev/null \
      | grep -E "[d]ocker|[w]ine|[q]emu|[n]inja|[c]c1plus|[l]lama-bench|[l]lama-server|[l]lama-cli|[s]parse_fa|[k]nob_ab|[f]ep2|[c]hunk|[q]uantize|[i]matrix|[m]ake|[c]make|[i]cpx|[d]pct" \
      | grep -v grep | head -8 | sed 's/  */ /g' | tr '\n' ';')
  echo "$(date -u +%FT%TZ) $1: ${s:-NONE}" >> "$OUT/sibling_stamps.log"
  log "SIBLING[$1]: ${s:-NONE}"
}
gpu_free_check() { local i; for i in $(seq 1 "$1"); do sudo -n fuser /dev/dri/renderD128 >/dev/null 2>&1 || return 0; sleep 5; done; return 1; }

LAST_PIDFILE=""
stop_pid() { local pid; pid="$(cat "$1" 2>/dev/null)"; [ -n "$pid" ] || return 0; kill "$pid" 2>/dev/null || true; for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || return 0; sleep 1; done; kill -9 "$pid" 2>/dev/null || true; }

wait_health() { # <port> <timeout_s> <pidfile> <serverlog>
  local port="$1" t="${2:-600}" pidf="$3" logf="$4" i=0 last_sz=-1 frozen=0
  while [ "$i" -lt "$t" ]; do
    if curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$port/health" 2>/dev/null | grep -q 200; then return 0; fi
    local pid; pid="$(cat "$pidf" 2>/dev/null)"
    if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then return 1; fi
    if [ -n "$pid" ]; then
      local st sz; st="$(awk '{print $3}' "/proc/$pid/stat" 2>/dev/null)"; sz="$(stat -c %s "$logf" 2>/dev/null || echo -1)"
      if [ "$st" = "D" ] && [ "$sz" != "-1" ] && [ "$sz" = "$last_sz" ]; then frozen=$((frozen+1)); else frozen=0; fi
      last_sz="$sz"; [ "$frozen" -ge 120 ] && return 2
    fi
    sleep 2; i=$((i+2))
  done
  return 1
}

# start_server <np> <ctx> <port> <log> <outdir> <sp> <tg> <dbg> <kv> <extra_flags>
start_server() {
  local np="$1" ctx="$2" port="$3" lg="$4" outdir="$5" sp="$6" tg="$7" dbg="$8" kv="$9" xf="${10}"
  local pidf="$outdir/last.pid" envargs=()
  [ "$sp" = "unset" ] || envargs+=("GGML_SYCL_SPARSE_FA=$sp")
  [ "$tg" = "default" ] || envargs+=("GGML_SYCL_SPARSE_FA_T=$tg")
  envargs+=("GGML_SYCL_SPARSE_FA_DEBUG=$dbg" "GGML_SYCL_FEP2=0")
  local kvargs=(); [ -n "$kv" ] && kvargs+=(--cache-type-k "$kv" --cache-type-v "$kv")
  # shellcheck disable=SC2086
  env "${envargs[@]}" "$BIN/llama-server" -m "$MODEL" -ngl 99 -fa on -c "$ctx" -np "$np" \
      "${kvargs[@]}" $xf --port "$port" --host 127.0.0.1 --no-webui > "$lg" 2>&1 < /dev/null &
  echo $! > "$pidf"; LAST_PIDFILE="$pidf"; sleep 3
  wait_health "$port" 600 "$pidf" "$lg"
}

sha_of() { python3 -c "
import json
try:
    s=json.load(open('$1')); shas=[r.get('tokens_sha','') for r in s.get('per_slot',[]) if r.get('tokens_sha')]
    print(shas[0] if shas else '')
except Exception: print('')"; }

BASE_TEXT='Speculative decoding accelerates inference by drafting several candidate tokens with a small draft model and verifying them in parallel with the target model. The verification step runs one forward pass over the whole draft batch, so the cost of verifying k draft tokens is close to the cost of verifying one. Acceptance depends on how often the draft tokens agree with the target model distribution; temperature zero makes the target distribution deterministic. Sparse attention reduces the memory traffic of the attention step by gathering only the key-value rows that the indexer selects, instead of streaming the whole cache. '
build_prompt() { local target="$1" outf="$2"; local reps=$(( target * 578 / 100 / ${#BASE_TEXT} )); [ "$reps" -lt 1 ] && reps=1;
  python3 -c "base='''$BASE_TEXT'''; reps=int('$reps'); print((base*reps)[:$((target*578))].strip())" > "$outf"; }

on_exit() {
  local rc=$?
  if pgrep -f "[l]lama-server" >/dev/null 2>&1; then
    log "EXIT-TRAP: stray llama-server present — killing explicitly (serving-down variant, never restart)"
    for P in $(pgrep -f "[l]lama-server"); do kill "$P" 2>/dev/null || true; done
    sleep 5
    pgrep -f "[l]lama-server" >/dev/null 2>&1 && log "EXIT-TRAP: WARN stray survived" || log "EXIT-TRAP: stray cleared"
  fi
  log "WINDOW $WLABEL ($MODE) EXIT rc=$rc — serving end-state: DOWN (user directive)"
}
trap on_exit EXIT

# ---------------- [0] provenance stack stamp ----------------
log "=== window $WLABEL ($MODE) start (OUT=$OUT) ==="
{
  echo "=== release-gate stack stamp $WLABEL $(date -u +%FT%TZ) ==="
  echo "--- kernel"; uname -r
  echo "--- model"; ls -la "$MODEL"; sha256sum "$MODEL"
  echo "--- bin provenance: $BIN"
  sha256sum "$BIN/llama-bench" "$BIN/llama-server" "$BIN"/libggml-sycl.so* 2>/dev/null | sort -u -k1,1
  echo "--- build stamp"; strings "$BIN/llama-bench" 2>/dev/null | grep -m1 "^build: " || echo "  (no embedded build stamp)"
  echo "--- knob census (LIB-side; exe-only grep is the recorded false-negative)"
  echo "knob_lib_GGML_SYCL_SPARSE_FA=$(strings "$BIN/libggml-sycl.so" | grep -c GGML_SYCL_SPARSE_FA)"
  echo "knob_exe_GGML_SYCL_SPARSE_FA=$(strings "$BIN/llama-server" | grep -c GGML_SYCL_SPARSE_FA)"
  echo "--- host state"; date -u; cat /proc/loadavg; free -m | sed -n 2p; df -h / | tail -1
} > "$OUT/stack.txt" 2>&1
log "stack.txt written"

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
{ echo "--- ldd lib resolution (setvars sourced)"
  echo "-- bench:"; ldd "$BIN/llama-bench" 2>/dev/null | grep -E "ggml-sycl|ggml-base|not found" | head -4
  echo "-- server:"; ldd "$BIN/llama-server" 2>/dev/null | grep -E "ggml-sycl|ggml-base|not found" | head -4
} >> "$OUT/stack.txt" 2>&1

# ---------------- [1] GPU-free verification ----------------
log "=== PHASE 1: renderD128-free verification (serving DOWN per directive) ==="
sibling_stamp pre-open
if sudo -n fuser /dev/dri/renderD128 >/dev/null 2>&1; then
  log "renderD128 HELD at open — holders:"; sudo -n fuser -v /dev/dri/renderD128 2>&1 | head -5 | tee -a "$LOG"
  if gpu_free_check 24; then log "renderD128 freed after wait"; else log "FATAL: renderD128 held >2min — device-busy abort rc=4"; exit 4; fi
else log "renderD128 free at open"; fi
echo "$(date -u +%FT%TZ) window-open renderD128 free (serving DOWN; no stop phase)" >> "$OUT/window_class.txt"

# ---------------- [2] acquisition ----------------
log "=== PHASE 2: acquisition (deadline start+${ACQ_DEADLINE_MIN}min, 2 consec QUIET) ==="
ACQ_START=$(date +%s); CONSEC=0; ACQ_DONE=0
echo "acquisition start $(date -u +%FT%TZ) window=$WLABEL mode=$MODE deadline_min=$ACQ_DEADLINE_MIN" >> "$OUT/window_class.txt"
while [ $(( ($(date +%s) - ACQ_START) / 60 )) -lt "$ACQ_DEADLINE_MIN" ]; do
  sibling_stamp acq
  v="$(probe)"; c="$(classify "$v")"
  echo "$(date -u +%FT%TZ) acquisition probe ${v:-NA} $c consec=$CONSEC load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT/window_class.txt"
  log "acq probe ${v:-NA} $c consec=$CONSEC"
  if [ "$c" = "QUIET" ]; then CONSEC=$((CONSEC+1)); else CONSEC=0; fi
  if [ "$CONSEC" -ge 2 ]; then ACQ_DONE=1; break; fi
  sleep 25
done
if [ "$ACQ_DONE" = "1" ]; then echo "QUIET acquired $(date -u +%FT%TZ) consec=2 (acquisition stamp; per-arm stamps are truth)" >> "$OUT/window_class.txt"; log "window QUIET acquired (2 consec)";
else echo "DEADLINE $(date -u +%FT%TZ) — proceeding best-available (per-arm stamps are truth)" >> "$OUT/window_class.txt"; log "acquisition deadline — proceeding best-available"; fi

# ---------------- [3] trivial-kernel preflight ----------------
log "=== PHASE 3: trivial-kernel preflight (-p 0 -n 8 -r 1, cap 300s) ==="
sibling_stamp pre-preflight
timeout 300 "$BIN/llama-bench" -m "$MODEL" -p 0 -n 8 -r 1 -ngl 99 -fa 1 > "$OUT/preflight.log" 2>&1
PFR=$?; log "preflight rc=$PFR"
if [ "$PFR" -ne 0 ]; then log "DEVICE-SUSPECT rc=4 — preflight failed"; tail -5 "$OUT/preflight.log" | tee -a "$LOG"; exit 4; fi

# ================= GATE A =================
if [ "$MODE" = "gate-a" ]; then
  log "=== PHASE 4 (gate-a): A0-A6 zero-config UNSET-arm census ==="
  echo "arm,np,ctxarg,port,prompt_n,n_predict,sparse_env,t_env,debug,kv,rc_load,rc_client,probe_pre,probe_post,pre_class,post_class,sibling,tokens_sha,fa_total,fa_ns1,fa_ns2,finite_uniq,nkvmax_uniq,overflow_lines" > "$OUT/arm_index.csv"
  run_arm() { # $1=label $2=np $3=ctx $4=port $5=pn $6=npr $7=sp $8=tg $9=dbg $10=kv $11=extra $12=purpose
    local label="$1" np="$2" ctx="$3" port="$4" pn="$5" npr="$6" sp="$7" tg="$8" dbg="$9" kv="${10}" xf="${11}" purpose="${12}"
    local AD="$OUT/$label"; mkdir -p "$AD"; local sib pre post lrc crc sha fa_total fa_ns1 fa_ns2 fin uniq ovf
    sib="$(ps -eo pid,args --no-headers | grep -E "[l]lama-server|[l]lama-bench|[n]inja|[q]emu|[d]ocker run|[w]ine" | grep -v grep | awk '{print $1}' | tr '\n' ',' | sed 's/,$//')"
    log "ARM $label START ($purpose: -np $np -c $ctx port=$port prompt=$pn n_predict=$npr SP=$sp T=$tg DBG=$dbg KV=$kv) sibling=[$sib]"
    pre="$(pmark "${label}-pre1")"; pmark "${label}-pre2" >/dev/null; post=""
    PF="$AD/prompt.txt"; [ "$pn" -gt 0 ] && build_prompt "$pn" "$PF" || : > "$PF"
    start_server "$np" "$ctx" "$port" "$AD/server.log" "$AD" "$sp" "$tg" "$dbg" "$kv" "$xf"; lrc=$?
    if [ "$lrc" = 2 ]; then log "WEDGE-SUSPECT at $label — abort rc=4"; touch "$OUT/WEDGE-ABORT-$label"; exit 4; fi
    if [ "$npr" -gt 0 ] && [ -s "$PF" ]; then
      python3 "$CLIENT" --url "http://127.0.0.1:$port/completion" --prompt-file "$PF" --n "$np" --n-predict "$npr" --out-dir "$AD" --label "$label" --timeout 1800 > "$AD/client_stdout.json" 2> "$AD/client_stderr.txt"; crc=$?
    else crc=0; fi
    stop_pid "$AD/last.pid"
    post="$(pmark "${label}-post1")"
    sha="$(sha_of "$AD/${label}_summary.json")"
    fa_total="$(grep -c '\[FA-SPARSE\]' "$AD/server.log" 2>/dev/null || true)"; fa_total="${fa_total:-0}"
    fa_ns1="$(grep '\[FA-SPARSE\]' "$AD/server.log" 2>/dev/null | grep -c 'ns=1' || true)"; fa_ns1="${fa_ns1:-0}"
    fa_ns2="$(grep '\[FA-SPARSE\]' "$AD/server.log" 2>/dev/null | grep -c 'ns=2' || true)"; fa_ns2="${fa_ns2:-0}"
    fin="$(grep '\[FA-SPARSE\]' "$AD/server.log" 2>/dev/null | grep -o 'finite=\[[0-9,]*\]' | sort -u | tr '\n' ';' | cut -c1-120)"
    uniq="$(grep '\[FA-SPARSE\]' "$AD/server.log" 2>/dev/null | grep -o 'n_kv_max=[0-9]*' | sort -u | tr '\n' ';' | cut -c1-60)"
    ovf="$(grep -ci 'overflow' "$AD/server.log" 2>/dev/null || true)"; ovf="${ovf:-0}"
    echo "$label,$np,$ctx,$port,$pn,$npr,$sp,$tg,$dbg,$kv,$lrc,$crc,$pre,$post,$(classify "$pre"),$(classify "$post"),$sib,$sha,$fa_total,$fa_ns1,$fa_ns2,\"$fin\",$uniq,$ovf" >> "$OUT/arm_index.csv"
    log "ARM $label DONE rc_load=$lrc rc_client=$crc sha=$sha fa_total=$fa_total ns1=$fa_ns1 ns2=$fa_ns2 probes=$pre/$post"
    [ "$fa_total" != 0 ] && grep '\[FA-SPARSE\]' "$AD/server.log" | head -3 > "$AD/fa_sample.txt"
    return 0
  }
  run_arm A0_preflight      1 8192  8206 512   8  unset default 1 ""   "" "preflight/device-health"
  run_arm A1_zerocfg_master 2 65536 8206 32736 16 unset default 1 ""   "" "zero-config census FIRES (gate fa_total>0 AND fa_ns2>=100)"
  run_arm A2_explicit_on    2 65536 8206 32736 16 1     default 1 ""   "" "explicit-on: sha==A1 identity"
  run_arm A3_explicit_off   2 65536 8206 32736 16 0     default 1 ""   "" "explicit-off SILENT (gate fa_total==0)"
  run_arm A4_zerocfg_off    1 8192  8206 512   8  unset default 1 ""   "" "all opt-in UNSET: OFF-class census"
  run_arm A5_optin_mtp      1 4096  8206 512   32 unset default 1 ""   "--spec-type draft-mtp --spec-draft-n-max 2" "MTP draft mechanism active (REPORT-ONLY)"
  run_arm A6_optin_ngram    1 4096  8206 512   32 unset default 1 ""   "--spec-default" "ngram acceptance class active (REPORT-ONLY)"
  log "gate-a arms COMPLETE"
  exit 0
fi

# ================= GATE B =================
if [ "$MODE" = "gate-b" ]; then
  log "=== PHASE 4 (gate-b): determinism sessions ==="
  echo "session,cell,geometry,rc_load,probe_pre,probe_post,pre_class,post_class,tokens_sha,n_tokens" > "$OUT/arm_index.csv"
  run_session() { # $1=cell $2=ctx $3=kv $4=port
    local cell="$1" ctx="$2" kv="$3" port="$4"; local AD="$OUT/${cell}-$(date +%s)"; mkdir -p "$AD"
    local sib pre post lrc sha nt
    sib="$(ps -eo pid,args --no-headers | grep -E "[l]lama-server|[l]lama-bench" | grep -v grep | awk '{print $1}' | tr '\n' ',' | sed 's/,$//')"
    pre="$(pmark "${cell}-pre")"
    log "SESSION $cell (ctx=$ctx kv=$kv port=$port) sibling=[$sib]"
    start_server 1 "$ctx" "$port" "$AD/server.log" "$AD" unset default 0 "$kv" ""; lrc=$?
    if [ "$lrc" = 2 ]; then log "WEDGE-SUSPECT at $cell — abort rc=4"; exit 4; fi
    python3 "$HARNESS" determinism --url "http://127.0.0.1:$port" --prompt-file "$FIXTURE" --n-predict 64 --repeats 3 --seed 1234 --timeout 600 --out "$AD/det.json" > "$AD/det_stdout.txt" 2>&1
    stop_pid "$AD/last.pid"
    post="$(pmark "${cell}-post")"
    sha="$(python3 -c "import json;r=json.load(open('$AD/det.json'));c=[x for x in r.get('checks',[]) if x.get('name')=='greedy_determinism'];print(c[0].get('numbers',{}).get('tokens_sha256','') if c else '')" 2>/dev/null)"
    nt="$(python3 -c "import json;r=json.load(open('$AD/det.json'));c=[x for x in r.get('checks',[]) if x.get('name')=='greedy_determinism'];print(c[0].get('numbers',{}).get('n_tokens','') if c else '')" 2>/dev/null)"
    echo "$cell,$cell,ctx$ctx-kv${kv:-default},$lrc,$pre,$post,$(classify "$pre"),$(classify "$post"),$sha,$nt" >> "$OUT/arm_index.csv"
    log "SESSION $cell DONE rc=$lrc sha=$sha n_tokens=$nt"
  }
  run_session B1-s1 4096  ""  8207
  run_session B1-s2 4096  ""  8207
  run_session B1-s3 4096  ""  8207
  run_session B2-s1 286720 q8_0 8208
  run_session B2-s2 286720 q8_0 8208
  run_session B2-s3 286720 q8_0 8208
  log "gate-b sessions COMPLETE"
  exit 0
fi

# ================= GATE C =================
if [ "$MODE" = "gate-c" ]; then
  log "=== PHASE 4 (gate-c): w0 anchor + C1 re-anchor leg ==="
  echo "ts_utc,arm,rc,wall_s,pre1,pre2,pre3,post1,post2,pp512,pp512_sd,tg128,tg128_sd" > "$OUT/arm_index.csv"
  run_bench() { # $1=name $2=pval
    local name="$1" pval="$2"; local t0 t1 rc P1 P2 P3 Q1 Q2 pp ppd tg tgd
    log "BENCH $name: -ngl 99 -fa 1 -p $pval -n 128 -r 3 (timeout ${ARM_TIMEOUT}s)"
    sibling_stamp "${name}-pre"
    P1="$(pmark "${name}-pre1")"; P2="$(pmark "${name}-pre2")"; P3="$(pmark "${name}-pre3")"
    t0=$(date +%s)
    timeout "$ARM_TIMEOUT" "$BIN/llama-bench" -m "$MODEL" -ngl 99 -fa 1 -p "$pval" -n 128 -r 3 > "$OUT/arm-$name.log" 2>&1
    rc=$?; t1=$(date +%s)
    Q1="$(pmark "${name}-post1")"; Q2="$(pmark "${name}-post2")"
    # position/UTF-8-safe parse: the t/s field is "MEAN ± SD" (U+00B1)
    pp="$(grep -E "\| *pp$pval *\|" "$OUT/arm-$name.log" | tail -1 | awk -F'|' '{gsub(/ /,"",$9); print $9}' | cut -d'±' -f1 | tr -d ' ')"
    ppd="$(grep -E "\| *pp$pval *\|" "$OUT/arm-$name.log" | tail -1 | awk -F'|' '{gsub(/ /,"",$9); print $9}' | cut -d'±' -f2 | tr -d ' ')"
    tg="$(grep -E "\| *tg128 *\|" "$OUT/arm-$name.log" | tail -1 | awk -F'|' '{gsub(/ /,"",$9); print $9}' | cut -d'±' -f1 | tr -d ' ')"
    tgd="$(grep -E "\| *tg128 *\|" "$OUT/arm-$name.log" | tail -1 | awk -F'|' '{gsub(/ /,"",$9); print $9}' | cut -d'±' -f2 | tr -d ' ')"
    echo "$(date -u +%FT%TZ),$name,$rc,$((t1-t0)),$P1,$P2,$P3,$Q1,$Q2,${pp:-NA},${ppd:-NA},${tg:-NA},${tgd:-NA}" >> "$OUT/arm_index.csv"
    log "BENCH $name DONE rc=$rc pp512=${pp:-NA} tg128=${tg:-NA} probes=$P1/$Q1"
  }
  run_bench C0_w0 512
  run_bench C1-reanchor-1 512
  run_bench C1-reanchor-2 512
  run_bench C1-reanchor-3 512
  log "gate-c COMPLETE"
  exit 0
fi
log "UNKNOWN MODE $MODE"; exit 2