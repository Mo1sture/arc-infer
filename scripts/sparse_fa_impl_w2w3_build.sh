#!/bin/bash
# sparse_fa_impl_w2w3_build.sh — host-side driver: apply W2 (TOP_K_MASK
# kernel) + W3 (deterministic compaction) to the engine tree, build, op-test,
# commit each as its own format-patch-able commit.
#
# Prereqs (done by the caller, repo-side): the W2 files are scp'd to
# ~/arc-infer-sparsefa/w2-src/, apply_w2_topkmask.py to ~/arc-infer-sparsefa/,
# the W3 fattn-sparse.cpp to ~/arc-infer-sparsefa/w3-src/, and
# test_top_k_mask.cpp to ~/arc-infer-sparsefa/. The campaign using the tree's
# binaries MUST be finished (build relinks while servers load = the engine-op
# run3/run4 library-contention class).
#
# Detached: setsid nohup ./sparse_fa_impl_w2w3_build.sh >w2w3.log 2>&1 </dev/null &
set -uo pipefail
W="$HOME/arc-infer-sparsefa"
TREE="$HOME/llama.cpp_mainline"
BIN="$TREE/build-sycl/bin"
OUT="$W/w2w3"
mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

# /tmp is a 4.6G tmpfs running ~79% full with a SHARED workstream's files
# (w295-absjt-*, ~3.8G — not mine to delete). The SYCL offload-bundler /
# llvm-objcopy overflowed it mid-link on the first W2 build attempt
# ("LLVM ERROR: IO failure ... Disk quota exceeded" = EDQUOT on the tmpfs).
# Redirect the build's temp files to ~/build-tmp (on / with ~49G free).
mkdir -p "$HOME/build-tmp"
export TMPDIR="$HOME/build-tmp"

cd "$TREE"

# --- pre-state -----------------------------------------------------------------
git status --short > "$OUT/pre_status.txt" 2>&1
git log --oneline -1 >> "$OUT/pre_status.txt"
log "pre-state: $(tail -1 "$OUT/pre_status.txt")"

# =========================== W2: TOP_K_MASK kernel =============================
log "W2: installing kernel files + applying ggml-sycl.cpp edits"
cp "$W/w2-src/top-k-mask.cpp" "$W/w2-src/top-k-mask.hpp" ggml/src/ggml-sycl/ || { log "W2: file install FAILED"; exit 1; }
python3 "$W/apply_w2_topkmask.py" "$TREE" >> "$OUT/progress.log" 2>&1
rc=$?
# rc=3 => already-applied (idempotent re-run) — tolerate; only rc not in {0,3} is fatal
if [ "$rc" != 0 ] && [ "$rc" != 3 ]; then log "W2: apply FAILED rc=$rc"; exit 1; fi

log "W2: cmake re-configure (file(GLOB) — REQUIRED for the new sources)"
cmake -S . -B build-sycl > "$OUT/w2_cmake.log" 2>&1
rc=$?
log "W2: cmake rc=$rc"
[ "$rc" != 0 ] && { tail -20 "$OUT/w2_cmake.log"; exit 1; }

tkm_refs=$(grep -c "top-k-mask" build-sycl/ggml/src/ggml-sycl/CMakeFiles/ggml-sycl.dir/build.make 2>/dev/null || echo 0)
log "W2: build.make top-k-mask references = $tkm_refs (expect > 0 — the engine-op B.i lesson)"

log "W2: build"
cmake --build build-sycl -j3 --target llama-bench llama-server llama-perplexity > "$OUT/w2_build.log" 2>&1
rc=$?
log "W2: build rc=$rc lib_sha=$(sha256sum "$BIN/libggml-sycl.so.1.2.0" | cut -c1-16)"
if [ "$rc" != 0 ]; then
    tail -40 "$OUT/w2_build.log" | tee -a "$OUT/progress.log"
    log "W2: BUILD FAILED — tree left patched for inspection (git diff)"
    exit 1
fi

log "W2: op-level test (bit-exact gate)"
bash "$W/sparse_fa_impl_w2_test.sh" > "$OUT/w2_test_run.log" 2>&1
w2t_rc=$?
log "W2: op-test runner rc=$w2t_rc verdict: $(cat "$W/w2/test_verdict.txt" 2>/dev/null | tr '\n' ' ')"

if [ "$w2t_rc" = 0 ] && grep -q "VERDICT: PASS" "$W/w2/test_verdict.txt" 2>/dev/null; then
    log "W2: committing (kernel + supports_op + dispatch + knob)"
    git add ggml/src/ggml-sycl/top-k-mask.cpp ggml/src/ggml-sycl/top-k-mask.hpp ggml/src/ggml-sycl/ggml-sycl.cpp
    git commit -q -F "$W/w2-src/commit_msg_w2.txt" 2>> "$OUT/progress.log" || {
        # fallback message if the prepared one is absent
        git commit -q -m "ggml-sycl: GGML_OP_TOP_K_MASK SYCL kernel (backlog item 4 / W2) — QSA keep-list builder, bit-exact vs the CPU reference; GGML_SYCL_TOP_K_MASK=0 A/B knob"
    }
    log "W2: committed $(git log --oneline -1)"
else
    log "W2: op-test NOT green — commit deferred (tree left patched; see $OUT)"
fi

# ===================== W3: deterministic compaction + guard ====================
log "W3: installing fattn-sparse.cpp (index-order compaction + overflow guard)"
cp "$W/w3-src/fattn-sparse.cpp" ggml/src/ggml-sycl/fattn-sparse.cpp || { log "W3: install FAILED"; exit 1; }
git diff --stat >> "$OUT/progress.log" 2>&1

log "W3: build"
cmake --build build-sycl -j3 --target llama-bench llama-server llama-perplexity > "$OUT/w3_build.log" 2>&1
rc=$?
log "W3: build rc=$rc lib_sha=$(sha256sum "$BIN/libggml-sycl.so.1.2.0" | cut -c1-16)"
if [ "$rc" != 0 ]; then
    tail -40 "$OUT/w3_build.log" | tee -a "$OUT/progress.log"
    log "W3: BUILD FAILED — tree left patched for inspection"
    exit 1
fi

log "W3: committing"
git add ggml/src/ggml-sycl/fattn-sparse.cpp
git commit -q -F "$W/w3-src/commit_msg_w3.txt" 2>> "$OUT/progress.log" || {
    git commit -q -m "ggml-sycl: fattn-sparse deterministic index-order compaction + loud overflow guard (backlog item 4 / W3)"
}
log "W3: committed $(git log --oneline -1)"

log "W2W3-BUILD COMPLETE (correctness gates run separately: w2_e2e + w3_det + parity)"
touch "$OUT/w2w3_build.done"
