#!/usr/bin/env bash
# test_engine_slice.sh — LOCAL test runner for the engine-slice work package
# (no GPU, no model binaries, no host). Delegates to scripts/test_engine_slice.py
# which runs the real CLI paths: harness self-check, --print-cmd construction
# validation (--host-dry), and flag-combination lint against the pinned-tree
# arg table (scripts/data/pinned_server_args.json).
#
# Usage: ./test_engine_slice.sh [-v]
# Exit:  0 = all pass, 1 = >=1 fail.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$HERE/test_engine_slice.py" "$@"
