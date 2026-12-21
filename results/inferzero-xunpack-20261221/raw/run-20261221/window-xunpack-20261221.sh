#!/bin/bash
# window-xunpack-20261221.sh — extended measurement window for lane
# results/inferzero-xunpack-20261221 (inferzero 2026.12.21.04 NT-ladder +
# #253 fold-in Scopes A-D). Launched DETACHED on host gpu-host; poll
# window/progress.log. TRAP-GUARDED: every exit path restores serving.
#
# Phases (priority order): LADDER (6 runs, #124 ask) -> A (8 runs) ->
# B (.03 32K block, 4 runs) -> C (llama-bench 32K) -> D (--faster-precise).
# Budget rule: before each phase, elapsed + realistic-estimate > HARD_BUDGET
# (9000 s = 2.5 h) -> the phase is SKIPPED and logged (split-policy guard).
set -u
TS() { date -u +%Y-%m-%dT%H:%M:%SZ; }
EL() { date +%s; }
LANE=~/inferzero-xunpack-20261221
W=$LANE/window
ENG=$LANE/inferzero-2026.12.21.04-fc1d1a84-linux-x64
ENG03=$LANE/inferzero-2026.12.21.03-731bbce2-linux-x64
MODEL=~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
PIDF=~/arc-infer-serving/server-longctx-max.pid
REDEPLOY=~/arc-infer-serving/redeploy-longctx-max-r2.sh
LAMABENCH=~/llama.cpp_mainline/build-sycl/bin/llama-bench
PROG=$W/progress.log
WCLS=$W/window_class.txt
LEDGER=$W/disk-ledger.txt
T0=$(EL)
HARD_BUDGET=9000
ACQ_DEADLINE=1200
RESTORED=0
LAST_RC=0
mkdir -p "$W"
: > "$PROG"
: > "$LEDGER"
echo "# window_class stamps: probe command = /usr/bin/time -f %e bash -c 'head -c 1G /dev/urandom | sha256sum >/dev/null'; QUIET <= 6.2 s" > "$WCLS"
echo "# disk ledger (df -h /home tail-1, stamped per cell):" > "$LEDGER"

log() { echo "[$(TS)] $*" >> "$PROG"; }

probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }
pclass() { awk -v p="$1" 'BEGIN{ if (p+0 <= 6.2) print "QUIET"; else print "MARGINAL"; }'; }
sibs() { ps -eo pid,args --no-headers | grep -E '[n]inja|[c]c1plus|[q]uantize|[k]nob_ab|[f]ep2|[p]arse_fa|[d]ockerd|[m]embw_probe' | head -6 | tr '\n' ';'; }

stop_serving() {
  log "STOP_BEGIN ts=$(TS)"
  local old i left port holders
  old=$(cat "$PIDF" 2>/dev/null || true)
  if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then
    kill "$old" 2>/dev/null || true
    for i in $(seq 1 30); do kill -0 "$old" 2>/dev/null || break; sleep 1; done
    if kill -0 "$old" 2>/dev/null; then kill -9 "$old" 2>/dev/null || true; sleep 2; fi
  fi
  screen -S serve-longctx -X quit >/dev/null 2>&1 || true
  screen -wipe >/dev/null 2>&1 || true
  sleep 3
  left=$(ps -eo pid,args --no-headers | grep '[l]lama-server' | head -3 | tr '\n' ';')
  port=$(ss -ltn 2>/dev/null | awk '$4 ~ /:8080$/' | head -1)
  holders=$(sudo fuser /dev/dri/renderD128 2>&1 | head -1 || true)
  { echo "STOP_VERIFY ts=$(TS)"; echo "proc_left=[${left:-none}]"; echo "port8080_listeners=[${port:-0}]"; echo "renderD128_holders=[${holders:-0}]"; } >> "$PROG"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$W/stop_ts.txt"
  log "STOP_DONE proc_left=[${left:-none}] port=[${port:-0}] holders=[${holders:-0}]"
}

acquire() {
  log "ACQUIRE_BEGIN deadline_s=$ACQ_DEADLINE"
  local consec=0 dl p c s
  dl=$(( $(EL) + ACQ_DEADLINE ))
  while [ "$consec" -lt 2 ]; do
    if [ "$(EL)" -ge "$dl" ]; then log "ACQUIRE_TIMEOUT no QUIET window in ${ACQ_DEADLINE}s"; return 1; fi
    p=$(probe); c=$(pclass "$p"); s=$(sibs)
    echo "$(TS) probe=$p class=$c sibling=[$s]" >> "$WCLS"
    log "probe=$p class=$c consec_quiet=$consec"
    if [ "$c" = "QUIET" ]; then consec=$((consec+1)); else consec=0; fi
    sleep 4
  done
  log "WINDOW_ACQUIRED (2 consecutive QUIET)"
  return 0
}

# cell_run label timeout_s cwd envpre cmd [retry_ok(0/1, default 1)]
cell_run() {
  local label=$1 tmo=$2 cwd=$3 envpre=$4 cmd=$5 retry_ok=${6:-1}
  local t0 t1 rc pre post precls postcls logf
  log "CELL $label BEGIN (timeout ${tmo}s) cwd=$cwd envpre=[$envpre] cmd: $cmd"
  t0=$(EL)
  pre=$(probe); precls=$(pclass "$pre")
  echo "$(TS) PRE $label probe=$pre class=$precls sibling=[$(sibs)]" >> "$WCLS"
  logf="$W/run-$label.log"
  { echo "# cell=$label ts_begin=$(TS)"; echo "# cwd=$cwd"; echo "# envpre=[$envpre]"; echo "# cmd: $cmd"; echo "# ---"; } > "$logf"
  # env stamp: exactly what the child env holds (ARC_ filter) + unset-verification counts
  { echo "# cell=$label env-stamp ts=$(TS)"; bash -c "$envpre env" 2>/dev/null | grep -E '^ARC_' | sort;
    echo "# ARC_MOE_XUNPACK count: $(bash -c "$envpre env" 2>/dev/null | grep -c '^ARC_MOE_XUNPACK' || true)";
    echo "# ARC_FN_PRECISE count: $(bash -c "$envpre env" 2>/dev/null | grep -c '^ARC_FN_PRECISE' || true)"; } > "$W/env-$label.txt" 2>&1
  echo "$(TS) cell $label df-before: $(df -h /home | tail -1)" >> "$LEDGER"
  timeout "$tmo" bash -c "cd '$cwd' && exec $envpre $cmd" >> "$logf" 2>&1
  rc=$?
  t1=$(EL)
  post=$(probe); postcls=$(pclass "$post")
  echo "$(TS) POST $label probe=$post class=$postcls" >> "$WCLS"
  echo "$(TS) cell $label df-after: $(df -h /home | tail -1)" >> "$LEDGER"
  echo "[$(TS)] CELL $label DONE rc=$rc wall=$((t1-t0))s pre=$pre/$precls post=$post/$postcls" >> "$PROG"
  log "CELL $label DONE rc=$rc wall=$((t1-t0))s"
  LAST_RC=$rc
  if [ "$rc" -ne 0 ] && [ "$rc" -ne 124 ] && [ "$retry_ok" = "1" ]; then
    log "ANOMALY $label rc=$rc -> one in-window retry (original log kept verbatim)"
    local t2 t3 rc2
    t2=$(EL)
    logf="$W/run-$label-retry.log"
    { echo "# cell=$label-retry (retry of $label after rc=$rc) ts_begin=$(TS)"; echo "# cwd=$cwd"; echo "# envpre=[$envpre]"; echo "# cmd: $cmd"; echo "# ---"; } > "$logf"
    timeout "$tmo" bash -c "cd '$cwd' && exec $envpre $cmd" >> "$logf" 2>&1
    rc2=$?
    t3=$(EL)
    echo "[$(TS)] CELL $label-retry DONE rc=$rc2 wall=$((t3-t2))s (replaces on success per pre-reg s9)" >> "$PROG"
    log "CELL $label-retry DONE rc=$rc2 wall=$((t3-t2))s"
    LAST_RC=$rc2
  fi
}

budget_check() { # $1=phase $2=realistic-estimate-s
  local el est
  el=$(( $(EL) - T0 )); est=$2
  if [ $((el + est)) -gt "$HARD_BUDGET" ]; then
    log "BUDGET_SKIP $1: elapsed=${el}s est=${est}s budget=${HARD_BUDGET}s -> phase skipped (split-policy guard)"
    return 1
  fi
  log "BUDGET_OK $1: elapsed=${el}s est=${est}s"
  return 0
}

expert_ledger() { # $1=label
  find ~/.inferzero/zero/models -maxdepth 2 -name '*.experts' -printf '%s %p\n' 2>/dev/null | sort -rn > "$W/expert-trees-$1.txt"
  du -sm ~/.inferzero/kernels/* 2>/dev/null >> "$W/expert-trees-$1.txt" || true
  log "EXPERT_LEDGER $1: $(tr '\n' ' ' < "$W/expert-trees-$1.txt")"
}

disk_guard_03() {
  expert_ledger before-03
  local free_kb old
  free_kb=$(df -Pk /home | awk 'NR==2{print $4}')
  echo "[$(TS)] DISK_GUARD_03 free_kib=$free_kb (projection: .03 expert write ~10.5 GiB; floor 8 GiB; threshold 19398656 KiB = 18.5 GiB)" >> "$PROG"
  if [ "$free_kb" -lt 19398656 ]; then
    old=~/.inferzero/zero/models/Qwen4-35B-A3B-UD-IQ2_XXS
    if [ -d "$old" ]; then
      log "DISK_GUARD_03: free=$((free_kb/1048576))G < 18.5G projection AND old .02 tree present -> removing (regenerable; pre-reg s8 + amendment-1)"
      echo "$(TS) GUARD_REMOVE_BEFORE: $(df -h /home | tail -1)" >> "$LEDGER"
      rm -rf "$old"
      echo "$(TS) GUARD_REMOVE_AFTER: $(df -h /home | tail -1)" >> "$LEDGER"
      log "DISK_GUARD_03: removed $old"
    else
      log "DISK_GUARD_03: free low BUT no old tree to remove - proceeding; watch b1 for ENOSPC anomaly"
    fi
  else
    log "DISK_GUARD_03: free=$((free_kb/1048576))G >= 18.5G - no removal needed"
  fi
}

restore_serving() {
  [ "$RESTORED" = "1" ] && return 0
  RESTORED=1
  log "RESTORE_BEGIN (trap path)"
  local rc h i pf lp
  "$REDEPLOY" > "$W/restore.log" 2>&1
  rc=$?
  log "redeploy rc=$rc"
  for i in $(seq 1 30); do
    h=$(curl -s -m 5 http://localhost:8080/health 2>/dev/null || true)
    case "$h" in *'"status":"ok"'*) break;; esac
    sleep 5
  done
  pf=$(cat "$PIDF" 2>/dev/null || true)
  lp=$(ps -eo pid,args --no-headers | grep '[l]lama-server' | awk '{print $1}' | head -1)
  { echo "RESTORE_VERIFY ts=$(TS) health=$h pidfile=$pf live=$lp pidfile_eq_live=$([ -n "$pf" ] && [ "$pf" = "$lp" ] && echo yes || echo no)"; } >> "$PROG"
  log "RESTORE_DONE rc=$rc health=$h pidfile=$pf live=$lp ts=$(TS)"
  echo "RESTORE_DONE rc=$rc ts=$(TS)" > "$W/restore-done.marker"
}
trap restore_serving EXIT
trap 'log "SIGNAL_EXIT"; exit 130' INT TERM

# env prefixes per the pre-reg matrix
E_UNSET_FAST='env -u ARC_MOE_XUNPACK -u ARC_MOE_XUNPACK_NT ARC_FN_PRECISE=0'   # fast, XUNPACK unset (ladder 1/6, A-fast, B-fast)
E_XUNPACK='env ARC_FN_PRECISE=0 ARC_MOE_XUNPACK=1 ARC_MOE_XUNPACK_NT='          # + NT value appended
E_PRECISE='env -u ARC_FN_PRECISE -u ARC_MOE_XUNPACK -u ARC_MOE_XUNPACK_NT'      # pure default precise
E_NEUTRAL=''                                                                      # no engine env wrapper (llama-bench runs via lamabench-run.sh wrapper: setvars + exec "$@")

main() {
  log "WINDOW_BEGIN ts=$(TS) pid=$$ budget=${HARD_BUDGET}s"
  expert_ledger pre-ladder
  df -h /home | tail -1 >> "$LEDGER"
  stop_serving
  if ! acquire; then
    log "ABORT: window not acquired - restoring (trap)"
    return 1
  fi

  # ---- PHASE 1: the #124 ladder (priority 1; exact spec) ----
  if budget_check LADDER 1500; then
    cell_run ladder-1 1500 "$ENG" "$E_UNSET_FAST" "./bin/runz $MODEL --bench-pp 4096 --prof"
    expert_ledger after-ladder1
    local nt
    for nt in 1 2 4 8; do
      cell_run "ladder-nt$nt" 600 "$ENG" "$E_XUNPACK$nt" "./bin/runz $MODEL --bench-pp 4096 --prof"
    done
    cell_run ladder-6 600 "$ENG" "$E_UNSET_FAST" "./bin/runz $MODEL --bench-pp 4096 --prof"
    expert_ledger after-ladder
    log "PHASE_LADDER_COMPLETE"
  fi

  # ---- PHASE 2: Scope A (4K precise-vs-fast turns, 2 shapes) ----
  if budget_check SCOPE_A 1200; then
    cell_run a1-p1 600 "$ENG" "$E_PRECISE" "./bin/runz $MODEL --bench-pp 4096 --n 256"
    cell_run a1-f1 600 "$ENG" "$E_UNSET_FAST" "./bin/runz $MODEL --bench-pp 4096 --n 256"
    cell_run a1-p2 600 "$ENG" "$E_PRECISE" "./bin/runz $MODEL --bench-pp 4096 --n 256"
    cell_run a1-f2 600 "$ENG" "$E_UNSET_FAST" "./bin/runz $MODEL --bench-pp 4096 --n 256"
    cell_run a2-p1 1200 "$ENG" "$E_PRECISE" "./bin/runz $MODEL --mtp --text-file tests/draft_prompt_code.txt --n 128"
    cell_run a2-f1 1200 "$ENG" "$E_UNSET_FAST" "./bin/runz $MODEL --mtp --text-file tests/draft_prompt_code.txt --n 128"
    cell_run a2-p2 600 "$ENG" "$E_PRECISE" "./bin/runz $MODEL --mtp --text-file tests/draft_prompt_code.txt --n 128"
    cell_run a2-f2 600 "$ENG" "$E_UNSET_FAST" "./bin/runz $MODEL --mtp --text-file tests/draft_prompt_code.txt --n 128"
    log "PHASE_A_COMPLETE"
  fi

  # ---- PHASE 3: Scope B (32K block on .03 as literally specced) ----
  if budget_check SCOPE_B 2100; then
    disk_guard_03
    cell_run b1-precise 1800 "$ENG03" "$E_PRECISE" "./bin/runz $MODEL --bench-pp 32768 --n 128"
    cell_run b2-fast 900 "$ENG03" "$E_UNSET_FAST" "./bin/runz $MODEL --bench-pp 32768 --n 128"
    cell_run b3-precise 900 "$ENG03" "$E_PRECISE" "./bin/runz $MODEL --bench-pp 32768 --n 128"
    cell_run b4-fast 900 "$ENG03" "$E_UNSET_FAST" "./bin/runz $MODEL --bench-pp 32768 --n 128"
    expert_ledger after-03
    log "PHASE_B_COMPLETE"
  fi

  # ---- PHASE 4: Scope C (llama.cpp same-depth, his optional ask) ----
  if budget_check SCOPE_C 700; then
    # wrapper: setvars (nounset guard) + exec "$@" — keeps timeout control of the bench process
    cat > "$LANE/lamabench-run.sh" <<'WRAP'
#!/bin/bash
set +u
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
set -u
exec "$@"
WRAP
    chmod +x "$LANE/lamabench-run.sh"
    local cbase="$LANE/lamabench-run.sh $LAMABENCH -m $MODEL -ngl 99 -ot per_layer_token_embd=CPU -fa on -p 32768 -n 128 -r 2"
    cell_run c1-llamacpp 900 "$LANE" "$E_NEUTRAL" "$cbase" 0
    if [ "$LAST_RC" -ne 0 ]; then
      log "C1 rc=$LAST_RC -> q8_0 KV retry per amendment-1 (the OOM/adjustment story is reportable data)"
      cell_run c2-llamacpp-q8 900 "$LANE" "$E_NEUTRAL" "$cbase -ctk q8_0 -ctv q8_0" 0
    fi
    log "PHASE_C_COMPLETE"
  fi

  # ---- PHASE 5: Scope D (--faster-precise best-effort; flag present in .04 help) ----
  if budget_check SCOPE_D 300; then
    cell_run d1-faster-precise 600 "$ENG" "$E_PRECISE" "./bin/runz $MODEL --bench-pp 4096 --n 256 --faster-precise"
    log "PHASE_D_COMPLETE"
  fi

  log "WINDOW_CELLS_COMPLETE ts=$(TS)"
  return 0
}

main
FINAL=$?
log "WINDOW_MAIN_EXIT rc=$FINAL"
# trap fires on exit -> restore_serving; marker written there
exit $FINAL
