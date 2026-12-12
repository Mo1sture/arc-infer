#!/bin/bash
# launch_t2r_imatrix.sh — detached launcher wrapper for the resume orchestrator.
# Sources oneAPI setvars (the build-sycl llama-imatrix links the oneAPI runtime;
# set +u/-u guard per the merged-run pitfall), then execs the python orchestrator.
# Launch pattern (D11): timeout 25 ssh 'setsid nohup ./launch_t2r_imatrix.sh
# >launch.out 2>&1 </dev/null &' + verify in a SEPARATE ssh call.
set -uo pipefail
OUT=$HOME/models/converter/t2r
cd "$OUT" || exit 2
stamp() { date -u +%FT%TZ; }
set +u; source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; set -u
echo "[$(stamp)] launcher start pid=$$ (setvars sourced; exec orchestrator)"
exec python3 "$OUT/run_t2r_imatrix.py"
