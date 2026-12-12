#!/bin/bash
# chain_t2r.sh — convert → (on success) imatrix-resume orchestrator, one detached
# unit (session-loss resilience: the chain carries the lane across a dead session).
# Both stages are idempotent (markers/state) — safe to re-run.
set -uo pipefail
cd "$HOME/models/converter/t2r" || exit 2
stamp() { date -u +%FT%TZ; }
./run_convert_t2r.sh > chain_convert.out 2>&1
RC=$?
echo "[$(stamp)] chain: convert rc=$RC" >> chain.log
[ $RC -ne 0 ] && exit $RC
exec ./launch_t2r_imatrix.sh
