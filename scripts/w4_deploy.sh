#!/bin/bash
# w4_deploy.sh — deploy the W4 patch set to the host tree + rebuild + smoke.
#
# Inputs (scp'd to ~/ by the lane): w4_ggml_sycl_knob.diff, fattn-sparse.cpp.new
# Steps:
#  1. verify tree fattn-sparse.cpp == the .orig baseline (sha256) — abort otherwise
#  2. git apply the knob diff (3 hunks; tree already carries the optime patch —
#     hunks are outside its edit region, verified with --check)
#  3. copy fattn-sparse.cpp.new over the tree's fattn-sparse.cpp
#  4. rebuild build-sycl (W4 build: llama-server + llama-bench) and
#     build-optime (W4+optime) — incremental; the tree carries BOTH patches
#     (optime is env-guarded no-op — stamped honestly)
#  5. smoke: ns=1 firing check (llama-bench -p 0 -n 8 SPARSE_FA=1 DEBUG=1 —
#     expect [FA-SPARSE] finite lines: the ns=1 path works post-refactor) +
#     a trivial device preflight (the bench itself is the preflight — a wedged
#     device hangs/faults here, per the 2026-12-08 wedge-class lesson)
#
# Detached: setsid nohup ./w4_deploy.sh >w4deploy.log 2>&1 </dev/null &
set -uo pipefail
TREE="$HOME/llama.cpp_mainline"
W="$HOME/arc-infer-w4"
mkdir -p "$W"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$W/w4_deploy.progress"; }
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
ORIG_SHA="b01c6a0fba8424ab"   # sha256[:16] of the baseline fattn-sparse.cpp (repo copy .orig)

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

log "deploy start: tree=$TREE head=$(git -C "$TREE" rev-parse --short HEAD)"

# 1. baseline verification
CUR_SHA="$(sha256sum "$TREE/ggml/src/ggml-sycl/fattn-sparse.cpp" | cut -c1-16)"
log "tree fattn-sparse.cpp sha=$CUR_SHA (expect baseline $ORIG_SHA)"
if [ "$ORIG_SHA" != "PLACEHOLDER_ORIG_SHA" ] && [ "$CUR_SHA" != "$ORIG_SHA" ]; then
    log "FATAL: tree fattn-sparse.cpp drifted from the baseline — abort (inspect first)"
    exit 1
fi

# 2. knob patch
if git -C "$TREE" apply --check "$HOME/w4_ggml_sycl_knob.diff" 2>>"$W/w4_deploy.progress"; then
    git -C "$TREE" apply "$HOME/w4_ggml_sycl_knob.diff"
    log "knob patch applied"
elif git -C "$TREE" apply --reverse --check "$HOME/w4_ggml_sycl_knob.diff" 2>/dev/null; then
    log "knob patch already applied (reverse-check ok)"
else
    log "FATAL: knob patch neither applies nor reverse-applies"
    exit 1
fi

# 3. fattn-sparse.cpp replacement
cp "$HOME/fattn-sparse.cpp.new" "$TREE/ggml/src/ggml-sycl/fattn-sparse.cpp"
log "fattn-sparse.cpp replaced (sha now $(sha256sum "$TREE/ggml/src/ggml-sycl/fattn-sparse.cpp" | cut -c1-16))"
git -C "$TREE" status --short | head -5 | tee -a "$W/w4_deploy.progress"

# 4. rebuilds (sequential — CPU discipline)
for BD in build-sycl build-optime; do
    if [ ! -d "$TREE/$BD" ]; then
        log "WARN: $BD missing — skipping"
        continue
    fi
    log "rebuild $BD start"
    TMPDIR="$HOME/build-tmp" cmake --build "$TREE/$BD" -j3 --target llama-server llama-bench \
        > "$W/w4_deploy.build_$BD.log" 2>&1
    rc=$?
    log "rebuild $BD rc=$rc"
    if [ $rc != 0 ]; then
        tail -25 "$W/w4_deploy.build_$BD.log" | tee -a "$W/w4_deploy.progress"
        log "BUILD-FAIL $BD — stopping (no smoke)"
        exit $rc
    fi
done

# 5. smoke: ns=1 firing check (W4 build, SPARSE_FA=1 DEBUG=1, tiny bench)
log "smoke: ns=1 firing check (llama-bench -p 0 -n 8 SPARSE_FA=1 DEBUG=1)"
GGML_SYCL_SPARSE_FA=1 GGML_SYCL_SPARSE_FA_DEBUG=1 GGML_SYCL_FEP2=0 timeout 900 \
    "$TREE/build-sycl/bin/llama-bench" -m "$MODEL" -r 1 -ngl 99 -fa 1 -p 0 -n 8 \
    > "$W/smoke_ns1.log" 2>&1
rc=$?
smoke_fa="$(grep -c "FA-SPARSE" "$W/smoke_ns1.log" 2>/dev/null)"; smoke_fa="${smoke_fa:-0}"
smoke_tg="$(grep -oE "tg[0-9]+[^0-9]*[0-9]+\.?[0-9]*" "$W/smoke_ns1.log" 2>/dev/null | head -1)"
log "smoke rc=$rc fa_sparse_lines=$smoke_fa tg='${smoke_tg:-none}'"
if [ "$rc" != 0 ] || [ "$smoke_fa" = 0 ]; then
    log "SMOKE-FAIL: ns=1 path did not fire post-refactor (rc=$rc lines=$smoke_fa) — inspect $W/smoke_ns1.log"
    touch "$W/w4_deploy.done"
    exit 5
fi
grep "FA-SPARSE" "$W/smoke_ns1.log" 2>/dev/null | head -5 | tee -a "$W/w4_deploy.progress"
log "W4 DEPLOY COMPLETE (builds OK, ns=1 smoke fires)"
touch "$W/w4_deploy.done"