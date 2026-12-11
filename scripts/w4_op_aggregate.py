#!/usr/bin/env python3
"""w4_op_aggregate.py — WI-0(b) T>1 op-budget split for GGML_SYCL_OPTIME logs.

Usage: w4_op_aggregate.py <arm_dir> <n_slots> <server.log>

Adapts the 2026-12-08 optime aggregator (role attribution, serialized-drain
scale: absolutes inflated ~1.2-2x common-mode, RATIOS robust) to the W4
question: the class split of the T=ns decode-step device budget —
indexer-GEMM class vs FA-KV class vs MoE class vs other.

Method:
- Parses  [SYCL][OPTIME] op=<op> s0=<name> t=<type> s0ne=... dnne=... us=<uS>
- Step anchoring: MUL_MAT with s0=output.weight fires once per ubatch;
  intervals between consecutive anchors = one ubatch step.
- Decode-interval discrimination: FLASH_ATTN_EXT s0ne[1] (per-stream token
  count) == 1 => decode shape; > 1 => prefill chunk. (Robust, shape-derived.)
- Per decode interval: sum us per class -> per-step ms; per-token ms = /n_slots.
- Steady state = median across decode intervals (filters one-time costs).

Class rules (first match wins; op-name then s0-name):
  FA_KV    : op == FLASH_ATTN_EXT            (the KV-read class W4 targets)
  INDEXER  : op in {TOP_K_MASK, TOP_K, LIGHTNING_INDEXER, ...} or s0 ~ indexer_
  MOE      : op == MUL_MAT_ID or s0 ~ ffn_*(gate|up|down)_(exps|shexp)|ffn_gate_inp
  OTHER    : everything else

Also emits the WI-0(a)/(c) shape evidence: TOP_K_MASK line samples (dnne =
[n_kv, T] — T>1 selection firing at the shape level) and FLASH_ATTN_EXT s0ne
samples (Q = [d, 1, n_head, ns] — the T-gate input + stream count at T>1).
"""
import re
import sys
import os
import statistics
from collections import defaultdict

LINE_RE = re.compile(
    r"\[SYCL\]\[OPTIME\] op=(\S+) s0=(\S+) t=(\S+) s0ne=([\d,]+|-) dnne=([\d,]+|-) us=(-?\d+)")

FA_OPS = {"FLASH_ATTN_EXT"}
IDX_OPS = {"TOP_K_MASK", "TOP_K", "LIGHTNING_INDEXER", "GGML_OP_LIGHTNING_INDEXER"}
MOE_OPS = {"MUL_MAT_ID", "MUL_MAT_ID_BACK"}
IDX_NAME = re.compile(r"indexer_")
MOE_NAME = re.compile(r"ffn_(gate|up|down)_(exps|shexp)|ffn_gate_inp|ffn_down_shexp")


def classify(op, s0name):
    if op in FA_OPS:
        return "FA_KV"
    if op in IDX_OPS or IDX_NAME.search(s0name):
        return "INDEXER"
    if op in MOE_OPS or MOE_NAME.search(s0name):
        return "MOE"
    return "OTHER"


def parse(path):
    events = []  # (op, s0, s0ne tuple, dnne tuple, us)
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
    print(f"# w4_op_aggregate arm={os.path.basename(arm_dir)} n_slots={n_slots} "
          f"optime_lines={len(events)}")
    if not events:
        print("NO-OPTIME-LINES")
        return

    # anchor on output.weight MUL_MAT
    anchor_idx = [i for i, (op, s0, _, _, _) in enumerate(events)
                  if op in ("MUL_MAT", "MUL_MAT_ID") and s0.startswith("output.weight")]
    print(f"# anchors(output.weight)={len(anchor_idx)}")
    if len(anchor_idx) < 3:
        print("TOO-FEW-ANCHORS")
        return

    # build intervals between consecutive anchors
    intervals = []
    for a, b in zip(anchor_idx, anchor_idx[1:]):
        intervals.append(events[a + 1:b])
    # the tail after the last anchor belongs to the final step (incomplete); skip

    # classify each interval: decode iff it contains an FA op with s0ne[1] == 1
    decode_iv, prefill_iv, other_iv = [], [], []
    for iv in intervals:
        has_fa = any(op in FA_OPS for op, *_ in iv)
        if not has_fa:
            other_iv.append(iv)
            continue
        fa_ne1s = [s0ne[1] for op, s0, s0ne, _, _ in iv if op in FA_OPS and s0ne]
        if fa_ne1s and all(x == 1 for x in fa_ne1s):
            decode_iv.append(iv)
        else:
            prefill_iv.append(iv)
    print(f"# intervals: total={len(intervals)} decode={len(decode_iv)} "
          f"prefill={len(prefill_iv)} noFA={len(other_iv)}")

    if not decode_iv:
        print("NO-DECODE-INTERVALS")
        # still emit the shape evidence below
    else:
        # per-class per-step sums over decode intervals
        cls_step = defaultdict(list)  # class -> [per-step ms]
        cls_calls = defaultdict(list)
        for iv in decode_iv:
            per_cls = defaultdict(int)
            calls = defaultdict(int)
            for op, s0, _, _, us in iv:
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
        print(f"# steady-state decode (median of {len(decode_iv)} intervals, T={n_slots}):")
        print(f"#   per-step total (serialized scale) = {tot:.3f} ms "
              f"=> {tot / n_slots:.3f} ms/token")
        for c in sorted(med, key=lambda k: -med[k]):
            share = med[c] / tot * 100 if tot else 0.0
            per_tok = med[c] / n_slots
            print(f"#   {c:8s}: {med[c]:8.3f} ms/step ({share:5.2f}%) "
                  f"{per_tok:8.3f} ms/tok  calls/step~{statistics.median(cls_calls[c]):.0f}")
        fa_share = med.get("FA_KV", 0.0) / tot * 100 if tot else 0.0
        prize = 0.8 * fa_share
        verdict = ("GO" if fa_share >= 6.25 else
                   "GO-MARGINAL-candidate" if fa_share >= 4.0 else "NO-GO(bounded-small)")
        print(f"# WI-0(b) hint: FA_KV share={fa_share:.2f}%  ceiling prize(0.8x)={prize:.2f}% "
              f"vs 5% band => {verdict}  (BAR frozen in README: >=6.25% GO, [4,6.25) marginal, <4 NO-GO)")

    # ---- QSA-layer detection + FA class split (the design's KV-read model
    # counts the QSA layers only — 10 QSA layers x 2 KiB = 20 KiB/token; the
    # exploitable class is the QSA layers' FA time, not the all-layer total).
    # QSA set = layer indices carrying an indexer chain (blk.N.index_[kq]_proj
    # MUL_MAT src0 names carry the blk index in the optime log).
    import re as _re
    qsa_layers = set()
    for op, s0, _, _, _ in events:
        m = _re.match(r"blk\.(\d+)\.index_[kq]_proj", s0)
        if m:
            qsa_layers.add(int(m.group(1)))
    print(f"# QSA layer set (from indexer chain src0 names): {sorted(qsa_layers)}")

    fa_qsa_us = 0
    fa_all_us = 0
    fa_by_layer = defaultdict(int)
    for op, s0, s0ne, _, us in events:
        if op in FA_OPS:
            fa_all_us += us
            m = _re.match(r"blk\.(\d+)\.", s0)
            if m:
                blk = int(m.group(1))
                fa_by_layer[blk] += us
                if blk in qsa_layers:
                    fa_qsa_us += us
    if fa_all_us:
        print(f"# FA total (all layers, serialized scale): {fa_all_us/1000:.1f} ms "
              f"of which QSA-layer FA: {fa_qsa_us/1000:.1f} ms ({fa_qsa_us/fa_all_us*100:.1f}%)")
        top = sorted(fa_by_layer.items(), key=lambda kv: -kv[1])[:6]
        print(f"#   top FA layers (blk, ms): {[(b, round(v/1000, 1)) for b, v in top]}")
    if not qsa_layers:
        print("# WARN: no indexer-chain layers detected — QSA split unavailable "
              "(check src0 name schema in this run; first run = schema discovery)")

    # ---- WI-0(a)/(c) shape evidence ----
    tkm = [(s0ne, dnne, us) for op, s0, s0ne, dnne, us in events if op == "TOP_K_MASK"]
    if tkm:
        print(f"# TOP_K_MASK lines: {len(tkm)}  (WI-0a: selection op dispatch census)")
        for s0ne, dnne, us in tkm[:3]:
            print(f"#   sample s0ne={s0ne} dnne={dnne} us={us}")
        dns = sorted(set(d for _, d, _ in tkm if d))
        print(f"#   distinct dnne shapes: {dns[:8]}{'...' if len(dns) > 8 else ''}")
    else:
        print("# TOP_K_MASK lines: 0  (WI-0a FAIL candidate — selection not dispatched)")
    fa = [(s0, s0ne, dnne, us) for op, s0, s0ne, dnne, us in events if op in FA_OPS]
    if fa:
        print(f"# FLASH_ATTN_EXT lines: {len(fa)}  (WI-0c: Q-shape census at T>1)")
        shapes = sorted(set(tuple(s0ne) for _, s0ne, _, _ in fa if s0ne))
        for s in shapes[:10]:
            print(f"#   Q s0ne={s}")
        # decode-shape FA lines specifically (s0ne[1]==1, s0ne[3]>1)
        dec = [s for s in shapes if len(s) == 4 and s[1] == 1 and s[3] > 1]
        print(f"#   decode-shape Q shapes (ne1==1, ne3>1 = multi-stream T-gate-pass): {dec[:6]}")
    else:
        print("# FLASH_ATTN_EXT lines: 0")


if __name__ == "__main__":
    main()