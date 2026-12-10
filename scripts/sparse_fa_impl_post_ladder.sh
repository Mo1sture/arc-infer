#!/bin/bash
# sparse_fa_impl_post_ladder.sh — gated orchestrator for the post-ladder chain.
# Launch AFTER sparse_fa_impl_w1_final.sh (the ctx-ladder) finishes (GPU is
# serialized; correct2 needs the server). Order + gating:
#   1. w1_correct2  (G-control inert parity + G-sharp natural parity) — runs on
#      the CURRENT tree (same state the ladder measured) => part of the W1 verdict.
#   2. w2w3_build   (apply W2 TOP_K_MASK + W3 compaction, build, op-test, commit)
#      — runs regardless of correct2's verdict (correct2 validates W1, not the build).
#   3. w3_det       (W3 determinism session) — GATED on w2w3_build.done (needs the build).
#   4. w2_e2e       (W2 census + tg128 A-B-A) — GATED on w2w3_build.done.
# Each stage writes its own done/verdict marker; this script writes chain.done last.
set -uo pipefail
cd "$HOME/arc-infer-sparsefa" || exit 1
log() { echo "[$(date -u +%FT%TZ)] CHAIN: $*" | tee -a chain.log; }

log "stage 1/4: w1_correct2 (pre-W2/W3 tree)"
bash sparse_fa_impl_w1_correct2.sh > w1c2_chain.log 2>&1
log "stage 1 done: verdict=$( [ -f w1c2/correct2_verdict.txt ] && tail -1 w1c2/correct2_verdict.txt || echo NO-VERDICT )"

log "stage 2/4: w2w3_build (apply + build + op-test + commit W2/W3)"
bash sparse_fa_impl_w2w3_build.sh > w2w3_chain.log 2>&1
b_rc=$?
log "stage 2 done: rc=$b_rc build_done=$([ -f w2w3/w2w3_build.done ] && echo YES || echo NO)"

if [ -f w2w3/w2w3_build.done ]; then
    log "stage 3/4: w3_det (W3 determinism session)"
    bash sparse_fa_impl_w3_det.sh > w3det_chain.log 2>&1
    log "stage 3 done: rc=$?"
    log "stage 4/4: w2_e2e (W2 census + tg128 A-B-A)"
    bash sparse_fa_impl_w2_e2e.sh > w2e2e_chain.log 2>&1
    log "stage 4 done: rc=$?"
else
    log "stage 3+4 SKIPPED (w2w3_build did not complete — tree not built; investigate w2w3_chain.log)"
fi

log "CHAIN COMPLETE"
touch chain.done
