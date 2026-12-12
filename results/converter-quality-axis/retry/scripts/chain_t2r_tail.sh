#!/bin/bash
# chain_t2r_tail.sh — marker-aware tail: waits for imatrix_resume.done|fail
# (bounded 16h, 5-min polls, 1h heartbeats), then runs the quantize chain + S5.
# Session-loss resilience for the post-imatrix stages (merged-run tail pattern).
# Idempotent per marker; logs to tail.log; terminal marker pipeline_tail.done|fail.
set -uo pipefail
OUT=$HOME/models/converter/t2r
cd "$OUT" || exit 2
stamp() { date -u +%FT%TZ; }
dfree() { df -BG --output=avail / | tail -1 | tr -dc '0-9'; }
echo "[$(stamp)] tail start: waiting for imatrix_resume.done (bounded 16h)" >> tail.log
W=0
while [ ! -f "$OUT/imatrix_resume.done" ] && [ ! -f "$OUT/imatrix_resume.fail" ]; do
    sleep 300
    W=$((W+1))
    if [ $W -gt 192 ]; then
        echo "[$(stamp)] tail TIMEOUT 16h waiting for the imatrix marker" >> tail.log
        echo fail > "$OUT/tail.fail"; exit 1
    fi
    if [ $((W % 12)) -eq 0 ]; then
        echo "[$(stamp)] tail alive: imatrix in progress, df=$(dfree)G load=$(cut -d' ' -f1-3 /proc/loadavg)" >> tail.log
    fi
done
if [ -f "$OUT/imatrix_resume.fail" ]; then
    echo "[$(stamp)] imatrix_resume.fail marker — tail stops (orchestrator unrecoverable)" >> tail.log
    echo fail > "$OUT/tail.fail"; exit 1
fi
echo "[$(stamp)] imatrix_resume.done present: $(cat "$OUT/imatrix_resume.done")" >> tail.log
./run_quantize_t2r.sh >> tail.log 2>&1
RC=$?
echo "[$(stamp)] tail: quantize chain rc=$RC df=$(dfree)G" >> tail.log
[ $RC -ne 0 ] && { echo fail > "$OUT/tail.fail"; exit $RC; }
./run_s5_t2r.sh >> tail.log 2>&1
RC=$?
echo "[$(stamp)] tail: S5 rc=$RC" >> tail.log
[ $RC -ne 0 ] && { echo fail > "$OUT/tail.fail"; exit $RC; }
echo done > "$OUT/pipeline_tail.done"
echo "[$(stamp)] TAIL COMPLETE df=$(dfree)G" >> tail.log
