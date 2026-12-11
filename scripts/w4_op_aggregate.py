#!/usr/bin/env python3
"""w4_op_aggregate.py — WI-0(b) T>1 op-budget split for GGML_SYCL_OPTIME logs.

Usage: w4_op_aggregate.py <arm_dir> <n_slots> <server.log>

Adapts the 2026-12-08 optime aggregator (role attribution, serialized-drain
scale: absolutes inflated ~1.2-2x common-mode, RATIOS robust) to the W4
question: the class split of the concurrent-decode (T=ns) step device budget —
indexer-GEMM class vs FA-KV class vs MoE class vs other.

SCHEMA DISCOVERY (2026-12-11 WI-0 census, B_np2_8192 arm — this parser is v2,
the v1 output is kept as aggregate.txt with the gaps annotated):
- s0 names may contain spaces/parens ("Qcur-3 (view) (permuted)") — lazy
  capture up to " t=" (v1's \\S+ silently missed every FLASH_ATTN_EXT line).
- Interval classes by FA Q-shape (s0ne): FA ne[1]==n_slots => CONCURRENT
  DECODE (the T>1 budget class); FA ne[1]==1 => SOLO-TAIL decode (T=1);
  else PREFILL/other. (v1 assumed ne[1]==1 => decode — that matched the
  design's §2.1 T/ns shape hypothesis; the production graph runs
  Q=[d, T, n_head, 1] — ne[3]=1 single-stream, T in ne[1] — so v1's rule
  mis-classified every concurrent interval. The shape finding itself is the
  WI-0(c) re-derivation trigger; see the record.)
- QSA-FA attribution: the FA s0 carries no blk index — attribute by the
  indexer-chain adjacency heuristic (an indexer-class op within the backward
  window before the FA op => QSA-layer FA; window=25 events, stamped
  heuristic; the [FA-SPARSE] per-step count (10/step) is the calibration
  cross-check when the W4 firing census runs).
- QSA layer set: blk.N.indexer.[kq]_proj.src0 names (v1's index_[kq]_proj
  guess missed the real schema: indexer.k_proj / indexer.q_proj).

Class rules (first match wins; op-name then s0-name):
  FA_KV    : op == FLASH_ATTN_EXT            (the KV-read class W4 targets;
             the QSA subset is the exploitable class — the design's KV-read
             model counts the QSA layers only)
  INDEXER  : op in {TOP_K_MASK, TOP_K, LIGHTNING_INDEXER} or s0 ~ indexer
  MOE      : op == MUL_MAT_ID or s0 ~ ffn_*(gate|up|down)_(exps|shexp)|ffn_gate_inp
  OTHER    : everything else
"""
import re
import sys
import os
import statistics
from collections import defaultdict

LINE_RE = re.compile(
    r"\[SYCL\]\[OPTIME\] op=(\S+) s0=(.*?) t=(\S+) s0ne=([\d,]+|-) dnne=([\d,]+|-) us=(-?\d+)")

FA_OPS = {"FLASH_ATTN_EXT"}
IDX_OPS = {"TOP_K_MASK", "TOP_K", "LIGHTNING_INDEXER"}
MOE_OPS = {"MUL_MAT_ID", "MUL_MAT_ID_BACK"}
IDX_NAME = re.compile(r"indexer")
MOE_NAME = re.compile(r"ffn_(gate|up|down)_(exps|shexp)|ffn_gate_inp|ffn_down_shexp")
QSA_BACK_WINDOW = 25  # events scanned back from an FA op for an indexer-chain op


def classify(op, s0name):
    if op in FA_OPS:
        return "FA_KV"
    if op in IDX_OPS or IDX_NAME.search(s0name):
        return "INDEXER"
    if op in MOE_OPS or MOE_NAME.search(s0name):
        return "MOE"
    return "OTHER"


def parse(path):
    events = []
    with open(path, errors="replace") as f:
        for line in f:
            if "[SYCL][OPTIME]" not in line:
                continue
            m = LINE_RE.search(line)
            if not m:
                continue
            op, s0, t, s0ne, dnne, us = m.groups()
            s0ne_t = tuple(int(x) for x in s0ne.split(",")) if s0ne != "-" else None
            dnne_t = tuple(int(x) for x in dnne.split(",")) if dnne != "-" else None
            events.append((op, s0, s0ne_t, dnne_t, int(us)))
    return events


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(2)
    arm_dir, n_slots, log_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    n_slots = max(n_slots, 1)
    events = parse(log_path)
    print(f"# w4_op_aggregate(v2) arm={os.path.basename(arm_dir)} n_slots={n_slots} "
          f"optime_lines={len(events)}")
    if not events:
        print("NO-OPTIME-LINES")
        return

    anchor_idx = [i for i, (op, s0, _, _, _) in enumerate(events)
                  if op in ("MUL_MAT", "MUL_MAT_ID") and s0.startswith("output.weight")]
    print(f"# anchors(output.weight)={len(anchor_idx)}")
    if len(anchor_idx) < 3:
        print("TOO-FEW-ANCHORS")
        return

    intervals = [(a + 1, b) for a, b in zip(anchor_idx, anchor_idx[1:])]  # (start, end) event slices

    # interval classification by FA Q-shape (v3 rule — schema discovery v2):
    # the production graph carries TWO concurrent-decode ubatch compositions:
    #   (1, ns) — Q split across streams (the design §2.1 shape; DOMINANT class)
    #   (T, 1)  — T tokens in a single-stream view (secondary composition; the
    #             T-gate keeps these DENSE under W4 — recorded scope note)
    # plus solo-tail (1,1) and prefill chunks. Discriminator: TOTAL tokens =
    # ne[1]*ne[3] (v2's ne[1]==1 rule mis-classified the (1,ns) class as solo).
    def fa_total_of(lo, hi):
        return [events[i][2][1] * events[i][2][3] for i in range(lo, hi)
                if events[i][0] in FA_OPS and events[i][2]]

    cls_intervals = {"decode_conc": [], "decode_solo": [], "prefill_other": [], "noFA": []}
    for lo, hi in intervals:
        tot = fa_total_of(lo, hi)
        if not tot:
            cls_intervals["noFA"].append((lo, hi))
        elif all(x == n_slots for x in tot):
            cls_intervals["decode_conc"].append((lo, hi))
        elif all(x == 1 for x in tot):
            cls_intervals["decode_solo"].append((lo, hi))
        else:
            cls_intervals["prefill_other"].append((lo, hi))
    print(f"# intervals: total={len(intervals)} decode_conc(T={n_slots})="
          f"{len(cls_intervals['decode_conc'])} decode_solo(T=1)={len(cls_intervals['decode_solo'])} "
          f"prefill_other={len(cls_intervals['prefill_other'])} noFA={len(cls_intervals['noFA'])}")

    # QSA layer set (indexer chain src0 names)
    qsa_layers = set()
    for op, s0, _, _, _ in events:
        m = re.match(r"blk\.(\d+)\.indexer\.[kq]_proj", s0)
        if m:
            qsa_layers.add(int(m.group(1)))
    print(f"# QSA layer set: {sorted(qsa_layers)}")

    def qsa_fa_flag(gidx):
        """heuristic: an indexer-class op within the backward window before the
        FA op (global index gidx) => QSA-layer FA (stamped heuristic; the blk
        index is absent from the FA s0 name). Stops at the previous FA op."""
        lo = max(0, gidx - QSA_BACK_WINDOW)
        for j in range(gidx - 1, lo - 1, -1):
            op_j, s0_j = events[j][0], events[j][1]
            if op_j in FA_OPS:
                break  # previous layer's FA — stop at the layer boundary
            if op_j in IDX_OPS or IDX_NAME.search(s0_j):
                return True
        return False

    def report(slices, tag):
        if not slices:
            return
        cls_step = defaultdict(list)
        cls_calls = defaultdict(list)
        for lo, hi in slices:
            per_cls = defaultdict(int)
            calls = defaultdict(int)
            for i in range(lo, hi):
                op, s0 = events[i][0], events[i][1]
                us = events[i][4]
                c = classify(op, s0)
                per_cls[c] += us
                calls[c] += 1
            for c, v in per_cls.items():
                cls_step[c].append(v / 1000.0)
                cls_calls[c].append(calls[c])
            for c in ("FA_KV", "INDEXER", "MOE", "OTHER"):
                if c not in per_cls:
                    cls_step[c].append(0.0)
                    cls_calls[c].append(0)
        med = {c: statistics.median(v) for c, v in cls_step.items()}
        tot = sum(med.values())
        print(f"# [{tag}] steady-state median of {len(slices)} intervals (T={n_slots}): "
              f"total={tot:.3f} ms/step => {tot / n_slots:.3f} ms/tok (serialized scale)")
        for c in sorted(med, key=lambda k: -med[k]):
            share = med[c] / tot * 100 if tot else 0.0
            print(f"#   {c:8s}: {med[c]:8.3f} ms/step ({share:5.2f}%) "
                  f"{med[c] / n_slots:8.3f} ms/tok  calls~{statistics.median(cls_calls[c]):.0f}")
        if tot and med.get("FA_KV", 0.0) > 0:
            print(f"#   FA_KV share={med['FA_KV'] / tot * 100:.2f}% (all-layer; the QSA subset is the exploitable class)")

    report(cls_intervals["decode_conc"], "decode_conc")
    report(cls_intervals["decode_solo"], "decode_solo")

    # QSA-FA split over decode_conc intervals (adjacency heuristic, global idx)
    dc = cls_intervals["decode_conc"]
    if dc:
        qsa_fa_us = 0.0
        all_fa_us = 0.0
        n_qsa_fa = 0
        n_all_fa = 0
        for lo, hi in dc:
            for i in range(lo, hi):
                op, s0, s0ne, _, us = events[i]
                if op in FA_OPS:
                    all_fa_us += us
                    n_all_fa += 1
                    if qsa_fa_flag(i):
                        qsa_fa_us += us
                        n_qsa_fa += 1
        if n_all_fa:
            print(f"# QSA-FA split (decode_conc, adjacency heuristic): QSA FA {n_qsa_fa}/{n_all_fa} "
                  f"calls, {qsa_fa_us / 1000:.2f}/{all_fa_us / 1000:.2f} ms "
                  f"({qsa_fa_us / all_fa_us * 100:.1f}% of FA time)")

    # ---- WI-0(a)/(c) shape evidence ----
    tkm = [(s0ne, dnne, us) for op, s0, s0ne, dnne, us in events if op == "TOP_K_MASK"]
    if tkm:
        print(f"# TOP_K_MASK lines: {len(tkm)}  (WI-0a: selection op dispatch census)")
        shapes = sorted(set(tuple(d) for _, d, _ in tkm if d))
        t_gt1 = [d for d in shapes if len(d) >= 2 and d[1] > 1]
        print(f"#   distinct dnne shapes: {shapes[:8]}{'...' if len(shapes) > 8 else ''}")
        print(f"#   dnne shapes with ne[1]=T>1 (selection at T>1): {t_gt1[:8]}")
        for s0ne, dnne, us in tkm[:2]:
            print(f"#   sample s0ne={s0ne} dnne={dnne} us={us}")
    else:
        print("# TOP_K_MASK lines: 0  (WI-0a FAIL candidate — selection not dispatched)")
    fa = [(s0, s0ne, dnne, us) for op, s0, s0ne, dnne, us in events if op in FA_OPS]
    if fa:
        print(f"# FLASH_ATTN_EXT lines: {len(fa)}  (WI-0c: Q-shape census)")
        shapes = sorted(set(tuple(s0ne) for _, s0ne, _, _ in fa if s0ne))
        for s in shapes[:10]:
            cnt = sum(1 for _, s0ne, _, _ in fa if s0ne == s)
            print(f"#   Q s0ne={s} x{cnt}")
        conc = [s for s in shapes if len(s) == 4 and s[1] * s[3] == n_slots]
        print(f"# concurrent-decode Q shapes (total tokens==T={n_slots}): {conc[:6]}")
        ns_class = [s for s in conc if s[1] == 1 and s[3] > 1]
        t_class = [s for s in conc if s[3] == 1 and s[1] > 1]
        print(f"#   (1,ns) stream-split class (design §2.1 — W4 fires): {ns_class}")
        print(f"#   (T,1) single-stream class (T-gate stays DENSE — scope note): {t_class}")
    else:
        print("# FLASH_ATTN_EXT lines: 0")


if __name__ == "__main__":
    main()