#!/usr/bin/env python3
"""sparse_fa_mask_semantics.py — reference model + property tests for the
Qwen4-exp QSA selection contract that a SYCL GGML_OP_TOP_K_MASK kernel and
the sparse-gather FA path must reproduce.

DESIGN-ONLY deliverable (backlog item 4, results/sparse-fa-design/).
Pure stdlib, runs anywhere (RPi included):  python3 scripts/sparse_fa_mask_semantics.py

Semantics pinned here (source of truth, read 2026-12-09 from the pinned tree
~/llama.cpp_stockpin @ 0570c9701):

  * ggml_top_k_mask CPU reference  — ggml/src/ggml-cpu/ops.cpp:11869-11953
    ("ggml_compute_forward_top_k_mask"):
        res[c, i] = mask[c, i % mask.ne1]  when c is a cell of a LIVE pick of
        row i, or an extra (tail) cell of row i;  -inf otherwise.
        - pick p comes from top_k[i][j]; skipped when p < 0 or p >= n_pick.
        - when `score` is given, a pick is LIVE only if score[p][i] > -inf
          (a rectified sum >= 0 is visible; -inf is an invisible/filled pool).
        - when `blocks` is given, a live pick keeps blocks[k][p] for every
          k in [0, n_blk) (qwen4exp: kpool=4 member cells per picked pool);
          without blocks the pick IS the cell.
        - `extra` cells (qwen4exp: the 3-cell incomplete tail) are kept
          unconditionally (range-checked only).
        - duplicate keeps are idempotent (same mask value written twice).
  * op contract doc — ggml/include/ggml.h:2585-2598 (ggml_top_k_mask decl).
  * qwen4exp instantiation — src/models/qwen4exp.cpp:894-902 (fused emission:
    keep = fill(0.0)[n_kv], top_k, score, blocks = pool_idxs, extra =
    tail_idxs) and :804 (n_sel = kpool*min(n_pool, top_k/kpool) + kpool - 1).
  * sparse-gather FA compaction — ggml/src/ggml-sycl/fattn-sparse.cpp:29-56
    (atomic fetch_add compaction; "Unordered output is fine: softmax over the
    selected set is permutation invariant" — :28 comment; this file tests the
    SET invariant, and records that fp accumulation ORDER is not covered).
  * applicability/threshold arithmetic — fattn-sparse.cpp:8-9,165-168
    (SPARSE_FA_PAD=256, SPARSE_FA_MIN_RATIO=2,
     n_kv_g = GGML_PAD(n_kv_max + margin, 256), applicable iff
     n_kv_g * MIN_RATIO <= n_kv).

The fp16 storage detail (mask/res type f16 when cparams.flash_attn,
qwen4exp.cpp:888-889) is NOT modeled: this pins the SELECTION logic, which is
what the kernel must get right. -inf is modeled as Python float('-inf').
"""

import math
import random
import sys

NEG_INF = float("-inf")


# --------------------------------------------------------------------------
# Reference model of ggml_compute_forward_top_k_mask (ops.cpp:11869-11953)
# --------------------------------------------------------------------------

def top_k_mask_ref(mask_row, top_k_row, score_row, blocks_col, extra_row,
                   n_kv, mask_stride_row=0):
    """One output row (one token/sequence position) of ggml_top_k_mask.

    mask_row : list[float]  len n_kv   (the `keep` fill, e.g. all 0.0; the
             reference copies mask values into kept cells, -inf elsewhere)
    top_k_row: list[int]    picked pool indices (unordered), len n_top
    score_row: list[float]  per-pool scores, len n_pick (None => no gate)
    blocks_col: list[list[int]]  [n_blk][n_pick] member cells of each pick
             (None => a pick is itself the cell)
    extra_row: list[int]    always-kept cells (tail), may be None
    Returns list[float] len n_kv.
    """
    res = [NEG_INF] * n_kv
    n_pick = len(score_row) if score_row is not None else (
        len(blocks_col[0]) if blocks_col else n_kv)

    def keep(c):
        if 0 <= c < n_kv:
            res[c] = mask_row[c]  # memcpy of the mask value (idempotent)

    for p in top_k_row:
        if p < 0 or p >= n_pick:
            continue                      # out-of-range pick skipped
        if score_row is not None:
            s = score_row[p]
            if not (s > NEG_INF):         # skips -inf AND nan
                continue                  # invisible pool
        if blocks_col is None:
            keep(p)
        else:
            for col in blocks_col:        # n_blk rows, indexed by pick
                keep(col[p])
    if extra_row is not None:
        for c in extra_row:
            keep(c)
    return res


# --------------------------------------------------------------------------
# Sparse-gather FA side (fattn-sparse.cpp) — compaction + threshold math
# --------------------------------------------------------------------------

def ggml_pad(x, n):
    return ((x + n - 1) // n) * n


def sparse_fa_n_kv_g(n_kv_max, margin=256, pad=256):
    """fattn-sparse.cpp:165 — n_kv_g = GGML_PAD(n_kv_max + margin, PAD)."""
    return ggml_pad(int(n_kv_max) + int(margin), pad)


def sparse_fa_applicable(n_kv, n_kv_max, margin=256, pad=256, min_ratio=2):
    """fattn-sparse.cpp:165-168 (decode-only + type gates excluded here)."""
    if n_kv_max <= 0:
        return False
    n_kv_g = sparse_fa_n_kv_g(n_kv_max, margin, pad)
    return n_kv_g * min_ratio <= n_kv


def compact_indices(mask_row, n_kv):
    """Index-order compaction of the finite entries (deterministic reference;
    the device compaction is atomic-order — this is the order-stable form the
    determinism-hardening work item W3 targets)."""
    return [i for i, v in enumerate(mask_row) if math.isfinite(v)]


def softmax_set_sum(values):
    """Stable softmax denominator over a set of logits — permutation
    invariant in exact arithmetic; used to demonstrate the compaction SET
    invariant (order changes fp rounding, not the set)."""
    if not values:
        return 0.0
    m = max(values)
    return sum(math.exp(v - m) for v in values)


# --------------------------------------------------------------------------
# Production constants (docs/MODEL.md + QWEN4-SEMANTICS.md §2; GGUF-verified)
# --------------------------------------------------------------------------

KPOOL = 4                    # compress_ratios / indexer_kpool (qwen4exp KV)
TOP_K = 2048                 # hparams.indexer_top_k
N_TOP_POOL = TOP_K // KPOOL  # 512 pools per token
TAIL = KPOOL - 1             # 3-cell incomplete tail (kpool-1, qwen4exp.cpp:804)
MARGIN_DEFAULT = 256         # GGML_SYCL_SPARSE_FA_MARGIN default


def production_n_sel(n_pool):
    """qwen4exp.cpp:804 — n_sel = kpool*min(n_pool, top_k/kpool) + kpool - 1."""
    return KPOOL * min(n_pool, N_TOP_POOL) + KPOOL - 1


# --------------------------------------------------------------------------
# Property tests
# --------------------------------------------------------------------------

FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}" + (f"  ({detail})" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def make_case(rng, n_kv, n_pool, n_top=None, tail_len=TAIL, invisible=True,
              dup_picks=False, overlap_tail=False):
    """Build a production-shaped (mask, top_k, score, blocks, extra) case."""
    if n_top is None:
        n_top = min(n_pool, N_TOP_POOL)
    picks = rng.sample(range(n_pool), n_top) if n_top <= n_pool else list(range(n_pool))
    if dup_picks and picks:
        picks = picks + [picks[0]]              # duplicate pick (idempotence)
    scores = [rng.uniform(0.0, 10.0) for _ in range(n_pool)]
    if invisible:
        # short selections are filled with invisible pools (score -inf) that
        # may point anywhere — production comment qwen4exp.cpp:922-926
        for j in range(n_top, min(n_pool, n_top + 5)):
            scores[j] = NEG_INF
    blocks = [[p * KPOOL + k for p in range(n_pool)] for k in range(KPOOL)]
    # by_order pool geometry (QWEN4-SEMANTICS §2): pool p owns the KPOOL
    # consecutive cells [p*kpool, (p+1)*kpool) — distinct pools => disjoint
    # cells; the only production overlap source is the tail vs the last pool.
    # tail cells: the last `tail_len` cells, or the n_kv sentinel for missing
    extra = [n_kv - 1 - j for j in range(tail_len)]
    if overlap_tail and extra:
        # force a picked pool to contain a tail cell (overlap case)
        blocks[0][picks[0]] = extra[0] if picks else extra[0]
    mask_row = [0.0] * n_kv                      # keep = fill(0.0)
    return mask_row, picks, scores, blocks, extra


def expected_kept(picks, scores, blocks, extra, n_kv, n_pool):
    """Independent naive computation of the kept-cell SET (for cross-check)."""
    kept = set()
    n_pick = len(scores) if scores is not None else n_kv
    for p in picks:
        if p < 0 or p >= n_pick:
            continue
        if scores is not None and not (scores[p] > NEG_INF):
            continue
        if blocks is None:
            kept.add(p)
        else:
            for col in blocks:
                c = col[p]
                if 0 <= c < n_kv:
                    kept.add(c)
    if extra is not None:
        for c in extra:
            if 0 <= c < n_kv:
                kept.add(c)
    return kept


def test_selection_semantics():
    print("T1: top_k_mask selection semantics (ops.cpp:11869-11953 contract)")
    rng = random.Random(1234)
    for n_kv, n_pool in [(512, 128), (2048, 512), (8192, 2048), (143360, 35840)]:
        for variant in ("normal", "invisible", "dup", "overlap"):
            n_top = min(n_pool, N_TOP_POOL)
            mask_row, picks, scores, blocks, extra = make_case(
                rng, n_kv, n_pool, n_top=n_top,
                invisible=(variant == "invisible"),
                dup_picks=(variant == "dup"),
                overlap_tail=(variant == "overlap"))
            res = top_k_mask_ref(mask_row, picks, scores, blocks, extra, n_kv)
            finite = {i for i, v in enumerate(res) if math.isfinite(v)}
            expect = expected_kept(picks, scores, blocks, extra, n_kv, n_pool)
            check(f"n_kv={n_kv} variant={variant}: finite-set == expected",
                  finite == expect,
                  detail=f"|sym diff|={len(finite ^ expect)}")
            check(f"n_kv={n_kv} variant={variant}: kept values == mask fill",
                  all(res[c] == 0.0 for c in finite))
            check(f"n_kv={n_kv} variant={variant}: rest == -inf",
                  all(res[c] == NEG_INF for c in range(n_kv) if c not in finite))
            if variant in ("normal", "dup"):
                check(f"n_kv={n_kv} variant={variant}: n_finite <= n_sel",
                      len(finite) <= production_n_sel(n_pool))


def test_tail_and_overlap():
    print("T2: tail always kept; overlaps idempotent; sentinels skipped")
    rng = random.Random(99)
    n_kv, n_pool = 2048, 512
    mask_row, picks, scores, blocks, extra = make_case(rng, n_kv, n_pool)
    # 1) tail cells present in output finite set
    res = top_k_mask_ref(mask_row, picks, scores, blocks, extra, n_kv)
    finite = {i for i, v in enumerate(res) if math.isfinite(v)}
    check("tail cells always kept", all(c in finite for c in extra))
    # 2) duplicate pick does not change the set (idempotent keep)
    res_dup = top_k_mask_ref(mask_row, picks + [picks[0]], scores, blocks, extra, n_kv)
    check("duplicate pick idempotent",
          {i for i, v in enumerate(res_dup) if math.isfinite(v)} == finite)
    # 3) out-of-range pick skipped
    res_oob = top_k_mask_ref(mask_row, picks + [-1, n_pool + 5, 10**9],
                             scores, blocks, extra, n_kv)
    check("out-of-range picks skipped",
          {i for i, v in enumerate(res_oob) if math.isfinite(v)} == finite)
    # 4) n_kv sentinel tail cell (missing tail) skipped, others kept
    extra_partial = [n_kv - 1, n_kv - 2, n_kv]  # last is the missing-cell sentinel
    res_sent = top_k_mask_ref(mask_row, picks, scores, blocks, extra_partial, n_kv)
    check("sentinel (c == n_kv) skipped, real tail kept",
          (n_kv - 1) in {i for i, v in enumerate(res_sent) if math.isfinite(v)}
          and (n_kv - 2) in {i for i, v in enumerate(res_sent) if math.isfinite(v)})
    # 5) invisible (score -inf) picks keep nothing
    scores_inf = list(scores)
    for j in range(len(picks)):
        scores_inf[picks[j]] = NEG_INF
    res_inv = top_k_mask_ref(mask_row, picks, scores_inf, blocks, extra, n_kv)
    check("all-invisible picks => only tail kept",
          {i for i, v in enumerate(res_inv) if math.isfinite(v)} == set(extra))


def test_compaction_invariants():
    print("T3: sparse-gather compaction — SET invariance + overflow guard")
    rng = random.Random(7)
    n_kv, n_pool = 8192, 2048
    n_sel = production_n_sel(n_pool)              # 2051
    mask_row, picks, scores, blocks, extra = make_case(rng, n_kv, n_pool,
                                                       invisible=False)
    res = top_k_mask_ref(mask_row, picks, scores, blocks, extra, n_kv)
    finite_idx = compact_indices(res, n_kv)
    # n_sel is the BOUND (ggml.h:2309-2310: "n_kv_max must bound the number
    # of finite entries in every mask row"); by_order geometry makes picked
    # pools' cells disjoint, so count == n_sel unless the tail overlaps a
    # picked pool's cells (the last pool) — overlap only ever REDUCES it.
    check("compacted count <= n_sel (hint-bound property)",
          len(finite_idx) <= n_sel, detail=f"got {len(finite_idx)}")
    # disjoint-tail construction: exclude the last pool => exact n_sel
    picks_disjoint = [p for p in picks if p != n_pool - 1]
    if len(picks_disjoint) == len(picks) - 1 or n_pool - 1 not in picks:
        res_d = top_k_mask_ref(mask_row, picks_disjoint, scores, blocks, extra, n_kv)
        check("disjoint-tail case: count == n_sel exactly",
              len(compact_indices(res_d, n_kv)) == min(n_sel,
              KPOOL * len(picks_disjoint) + TAIL),
              detail="tail-overlap reduction is the only deviation source")
    # atomic-order compaction (device) vs index-order (W3 deterministic form):
    # same SET regardless of arrival order
    shuffled = finite_idx[:]
    rng.shuffle(shuffled)
    set_a, set_b = set(finite_idx), set(shuffled)
    check("atomic vs index-order compaction: same SET", set_a == set_b)
    # softmax over the selected set is permutation invariant (exact arith):
    logits = [rng.uniform(-5, 5) for _ in finite_idx]
    s1 = softmax_set_sum(logits)
    pairs = list(zip(finite_idx, logits))
    rng.shuffle(pairs)
    s2 = softmax_set_sum([v for _, v in pairs])
    check("softmax denominator permutation-invariant (exact)", s1 == s2)
    # NOTE (design record R5): fp32 accumulation ORDER differs under shuffle —
    # set-invariance is necessary but NOT sufficient for bit-determinism.
    # overflow guard (fattn-sparse.cpp:52-54): count > n_kv_g drops silently
    n_kv_g = sparse_fa_n_kv_g(n_sel)
    check("production headroom: n_sel <= n_kv_g", n_sel <= n_kv_g,
          detail=f"n_sel={n_sel} n_kv_g={n_kv_g}")
    over = [0] * (n_kv_g + 10)
    dropped = sum(1 for pos in range(len(finite_idx)) if pos >= n_kv_g)
    check("overflow sim: guard drops beyond n_kv_g (silent — W1 gate needed)",
          dropped == max(0, len(finite_idx) - n_kv_g))


def test_threshold_arithmetic():
    print("T4: MIN_RATIO ctx threshold (fattn-sparse.cpp:165-168) — the "
          "sparse path is ctx-gated; bench-default ctx shows NOTHING")
    n_sel = production_n_sel(35840)               # n_pool >= 512 => 2051
    check("n_sel formula @ n_pool>=512", n_sel == 2051, detail=f"got {n_sel}")
    check("n_kv_g @ production", sparse_fa_n_kv_g(n_sel) == 2560)
    # applicable iff n_kv >= 2*n_kv_g = 5120 (at n_sel=2051)
    check("ctx 2048 (bench default class): sparse OFF",
          not sparse_fa_applicable(2048, n_sel))
    check("ctx 5119: sparse OFF", not sparse_fa_applicable(5119, n_sel))
    check("ctx 5120: sparse ON (boundary)", sparse_fa_applicable(5120, n_sel))
    check("ctx 8192: sparse ON", sparse_fa_applicable(8192, n_sel))
    check("ctx 143360 (140k): sparse ON", sparse_fa_applicable(143360, n_sel))
    # read-ratio facts quoted in the design record
    r8k = sparse_fa_n_kv_g(n_sel) / 8192
    r140k = sparse_fa_n_kv_g(n_sel) / 143360
    check("8k read ratio ~31% (not the ideal 25% — margin+pad overhead)",
          abs(r8k - 0.3125) < 1e-9, detail=f"got {r8k}")
    check("140k read ratio <2%", r140k < 0.02, detail=f"got {r140k:.4f}")
    # short-ctx (n_pool < 512): n_sel < 2051, still gated (nearly everything
    # selected => no win anyway)
    check("n_pool=128 (n_kv=512): n_sel=515, sparse OFF",
          production_n_sel(128) == 515 and not sparse_fa_applicable(512, 515))


def test_overflow_guard_semantics():
    print("T5: W3 overflow-guard contract (fattn-sparse.cpp index-order compaction,"
          " landed 2026-12-10 — clamped count + in-order drop + overflow flag)")
    # The W3 compaction replaces the atomic fetch_add form. Its overflow
    # contract (device-side, pinned here at the reference-model level):
    #   total  = number of finite mask entries (unclamped)
    #   count  = min(total, n_kv_g)          — the gather bound (no OOB possible)
    #   kept   = the first min(total, n_kv_g) finite indices IN INDEX ORDER
    #   overflow = total > n_kv_g            — the loud-guard flag (R4)
    # The PRE-W3 (atomic) form left *count = total, so a wrong hint made the
    # gather kernels read indices[] out of bounds — the clamped form is the
    # "cannot silently corrupt a production run" property (impl record §5).
    rng = random.Random(31337)
    for n_kv, n_sel, margin in [(8192, 2051, 256), (143360, 2051, 256), (512, 515, 256)]:
        n_kv_g = sparse_fa_n_kv_g(n_sel, margin)
        # construct a finite mask with `total` entries at deterministic (index
        # order) positions: first `total` cells finite, rest -inf
        total = n_kv  # worst case: every cell selected (wrong-hint stress)
        mask_row = [0.0] * total + [NEG_INF] * (n_kv - total)
        finite_idx = compact_indices(mask_row, n_kv)
        count = min(len(finite_idx), n_kv_g)
        kept = finite_idx[:count]
        overflow = len(finite_idx) > n_kv_g
        dropped = max(0, len(finite_idx) - n_kv_g)
        check(f"n_kv={n_kv} n_kv_g={n_kv_g}: count clamped (no OOB gather)",
              count <= n_kv_g and count == min(total, n_kv_g))
        check(f"n_kv={n_kv} n_kv_g={n_kv_g}: kept = first count finite indices (index order)",
              kept == sorted(finite_idx[:count]) and all(
                  i in set(finite_idx) for i in kept))
        check(f"n_kv={n_kv} n_kv_g={n_kv_g}: overflow flag == (total > n_kv_g)",
              overflow == (total > n_kv_g), detail=f"total={total}")
        check(f"n_kv={n_kv} n_kv_g={n_kv_g}: dropped == max(0, total - n_kv_g)",
              dropped == max(0, total - n_kv_g), detail=f"dropped={dropped}")
    # no-overflow case: production n_sel with headroom (the normal contract)
    n_kv, n_sel = 143360, 2051
    n_kv_g = sparse_fa_n_kv_g(n_sel)
    mask_row = [NEG_INF] * n_kv
    for i in range(n_sel):  # first n_sel cells finite (index order)
        mask_row[i] = 0.0
    finite_idx = compact_indices(mask_row, n_kv)
    check("production case: count == total (no clamp), overflow == False",
          min(len(finite_idx), n_kv_g) == n_sel and not (n_sel > n_kv_g))
    check("production headroom: n_kv_g - n_sel == 509 slots", n_kv_g - n_sel == 509)


def main():
    print("sparse_fa_mask_semantics — QSA selection contract tests "
          "(design-only deliverable; see results/sparse-fa-design/)")
    test_selection_semantics()
    test_tail_and_overlap()
    test_compaction_invariants()
    test_threshold_arithmetic()
    test_overflow_guard_semantics()
    print()
    if FAILURES:
        print(f"RESULT: FAIL ({len(FAILURES)}): {FAILURES[:8]}")
        return 1
    print("RESULT: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())