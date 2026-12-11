#!/bin/bash
# w4_build_optime.sh — build build-optime (GGML_SYCL_OPTIME census instrument)
# from the pinned tree with optime.diff applied. Adapts the Dec-8 precedent
# (results/2026-12-08-tier-envelope/pathology-investigation/optime/build_optime.sh)
# to ALSO build llama-server (the concurrent-decode census needs the server;
# the precedent built llama-bench only).
#
# Detached: setsid nohup ./w4_build_optime.sh >w4_build_optime.log 2>&1 </dev/null &
# Env overrides: TREE BUILDDIR TARGETS
set -uo pipefail
TREE="${TREE:-$HOME/llama.cpp_mainline}"
BUILDDIR="${BUILDDIR:-$TREE/build-optime}"
TARGETS="${TARGETS:-llama-server llama-bench}"
W="$HOME/arc-infer-w4"
mkdir -p "$W"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$W/w4_build_optime.progress"; }

log "optime build start: tree=$TREE builddir=$BUILDDIR targets=$TARGETS"
log "tree_head=$(git -C "$TREE" rev-parse --short HEAD) branch=$(git -C "$TREE" branch --show-current)"
if ! git -C "$TREE" diff --quiet -- ggml/src/ggml-sycl/ggml-sycl.cpp; then
    log "WARN: ggml-sycl.cpp already dirty before patch (diff stat):"
    git -C "$TREE" diff --stat -- ggml/src/ggml-sycl/ggml-sycl.cpp | tee -a "$W/w4_build_optime.progress"
fi
git -C "$TREE" apply ~/optime.diff 2>>"$W/w4_build_optime.progress" || {
    log "patch apply failed (already applied?) — checking"
    git -C "$TREE" apply --reverse --check ~/optime.diff && log "patch already applied (reverse-check ok)" || { log "FATAL: patch neither applies nor reverse-applies"; exit 1; }
}
log "patch applied: $(git -C "$TREE" diff --stat -- ggml/src/ggml-sycl/ggml-sycl.cpp | tail -1)"

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

# Extract -D flags from the stock CMakeCache (replicates build-sycl config)
FLAGS=$(python3 - <<'PYEOF'
import re
keep = ("GGML_", "LLAMA_", "DPCPP_", "SYCL_")
out = []
for line in open("~/llama.cpp_mainline/build-sycl/CMakeCache.txt"):
    line = line.strip()
    if not line or line.startswith("//") or line.startswith("#"):
        continue
    m = re.match(r"^([A-Za-z0-9_]+):(BOOL|STRING|FILEPATH|PATH|UNINITIALIZED|INT|INTEGER|INTERNAL)=(.*)$", line)
    if not m:
        continue
    k, t, v = m.groups()
    if k in ("CMAKE_C_COMPILER", "CMAKE_CXX_COMPILER", "CMAKE_BUILD_TYPE"):
        out.append("-D%s=%s" % (k, v))
    elif k.startswith(keep) and not k.endswith("_FOUND"):
        out.append("-D%s=%s" % (k, v))
print(" ".join(out))
PYEOF
)
log "EXTRACTED_FLAGS=$FLAGS"

TMPDIR="$HOME/build-tmp" cmake -B "$BUILDDIR" -S "$TREE" $FLAGS > "$W/w4_build_optime.cmake.log" 2>&1
CFG_RC=$?
log "CONFIGURE_RC=$CFG_RC"
if [ $CFG_RC -ne 0 ]; then
    tail -20 "$W/w4_build_optime.cmake.log" | tee -a "$W/w4_build_optime.progress"
    touch "$W/w4_build_optime.done"
    exit $CFG_RC
fi

TMPDIR="$HOME/build-tmp" cmake --build "$BUILDDIR" -j3 --target $TARGETS > "$W/w4_build_optime.build.log" 2>&1
BUILD_RC=$?
log "BUILD_RC=$BUILD_RC"
if [ $BUILD_RC = 0 ]; then
    ls -la "$BUILDDIR/bin/" 2>/dev/null | head -5 | tee -a "$W/w4_build_optime.progress"
    sha256sum "$BUILDDIR/bin/llama-server" "$BUILDDIR/bin/llama-bench" 2>/dev/null | cut -c1-24 | tee -a "$W/w4_build_optime.progress"
fi
touch "$W/w4_build_optime.done"
log "OPTIME-BUILD COMPLETE rc=$BUILD_RC"