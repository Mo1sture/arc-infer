#!/bin/bash
# sparse_fa_impl_post_chain.sh — post-chain recovery, fired AFTER the main
# chain (post_ladder.sh) finishes so the GPU is free. Three re-runs the chain
# left open, in order:
#   1. W2 op-level bit-exact test (w2_test.sh — link fixed: -lggml added) =>
#      if VERDICT: PASS, commit the deferred W2 changes (ggml-sycl.cpp +
#      top-k-mask.{cpp,hpp}) with the prepared message.
#   2. W3 determinism session (w3_det.sh w3-final 1 3 2 — sparse gate, 3 server
#      sessions x 2 completions = 6 samples >= the brief's n>=3, MTP-off per its
#      protocol). The chain called w3_det with NO args (usage error, rc=1).
#   3. correct2 re-run (health-check fixed: HTTP-status==200 gate + 503-retry)
#      => G-control (inert parity, harness determinism) + G-sharp (sharp-prompt
#      match rate) on the final W2/W3 tree.
# Each stage logs; a stage failure does not block the next (evidence kept).
set -uo pipefail
cd "$HOME/arc-infer-sparsefa" || exit 1
log() { echo "[$(date -u +%FT%TZ)] POSTCHAIN: $*" | tee -a postchain.log; }

# wait for the main chain (post_ladder.sh) to finish so the GPU is free —
# chain.done is its final marker. Max ~70 min, then proceed regardless (the
# chain should be long done; if not, the stages below are independent enough).
log "waiting for the main chain (chain.done) ..."
for _ in $(seq 1 840); do
    [ -f chain.done ] && { log "chain.done found — proceeding"; break; }
    sleep 5
done

log "stage 1/3: W2 op-level bit-exact test (link fixed)"
bash sparse_fa_impl_w2_test.sh > optest_rerun.log 2>&1
v=$(grep -h "VERDICT" w2/test_verdict.txt 2>/dev/null | tail -1)
log "stage 1: op-test verdict: ${v:-NO-VERDICT}"
if grep -q "VERDICT: PASS" w2/test_verdict.txt 2>/dev/null; then
    log "stage 1: op-test PASS => committing deferred W2"
    ( cd "$HOME/llama.cpp_mainline" && \
      git add ggml/src/ggml-sycl/top-k-mask.cpp ggml/src/ggml-sycl/top-k-mask.hpp ggml/src/ggml-sycl/ggml-sycl.cpp && \
      git commit -q -F "$HOME/arc-infer-sparsefa/w2-src/commit_msg_w2.txt" && \
      log "stage 1: W2 committed $(git log --oneline -1)" )
else
    log "stage 1: op-test NOT green => W2 commit deferred (tree left patched; see w2/)"
fi

log "stage 2/3: W3 determinism session (w3-final, gate=1, 3x2=6 samples)"
bash sparse_fa_impl_w3_det.sh w3-final 1 3 2 > w3det_rerun.log 2>&1
log "stage 2: w3_det rc=$? verdict: $(tail -1 w3det/w3-final_gate1/progress.log 2>/dev/null)"

log "stage 3/3: correct2 re-run (health-check fixed)"
bash sparse_fa_impl_w1_correct2.sh > correct2_rerun.log 2>&1
log "stage 3: correct2 verdict: $(tail -1 w1c2/correct2_verdict.txt 2>/dev/null)"

log "POSTCHAIN COMPLETE"
touch post_chain.done
