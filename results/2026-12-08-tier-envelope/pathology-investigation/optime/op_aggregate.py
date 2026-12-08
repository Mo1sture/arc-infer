#!/usr/bin/env python3
"""op_aggregate.py — per-role device-time aggregation for GGML_SYCL_OPTIME logs.

Usage:
  op_aggregate.py <out_prefix> <n_tokens> <label1> <log1> [<label2> <log2> ...]

Parses lines:  [SYCL][OPTIME] op=<op> s0=<name> t=<type> s0ne=... dnne=... us=<uS>
Normalizes src0 names to roles (blk.N.x -> blk.*.x), reports per-role
calls/tok, per-call and per-token ms stats (median/mean/p95), and implied
GB/s using per-role MiB/token byte budgets (VAL/UD dicts below; UD entries
marked ~ are bpp-ratio derivations, not exact GGUF sizes).

Outputs: <out_prefix>_<label>.csv, <out_prefix>_<label>.txt per model, and
<out_prefix>_matrix.txt combining both + sanity blocks.
"""
import re
import sys
import statistics
from collections import defaultdict

LINE_RE = re.compile(
    r"\[SYCL\]\[OPTIME\] op=(\S+) s0=(\S+) t=(\S+) s0ne=([\d,]+) dnne=([\d,]+) us=(-?\d+)")

# role group regexes (applied to normalized s0 name), ordered; first match wins.
# bytes: (VAL MiB/tok, UD MiB/tok or None, note). UD entries marked ~ are
# bpp-ratio derivations from the VAL size (q8_0=8.5, q6_K=6.6, q5_K=5.5,
# q4_K=4.5, bf16=16 bit), not exact GGUF sizes. Direction: UD type -> VAL type
# per the investigation's type-diff list (e.g. attn q6_K->q5_K means UD q6_K).
ROLE_GROUPS = [
    ("experts(iq3/2)",      r"blk\.\*\.ffn_(gate|up|down)_exps",  432.0,  None,   "VAL iq3_s/xxs 432 MiB/tok exact; UD iq2 same shapes, bytes~330 (bpp-ratio)"),
    ("output.weight",       r"^output\.weight",                   335.0,  279.0,  "VAL q6_K exact; UD q5_K ~bpp-ratio"),
    ("ssm_out",             r"blk\.\*\.ssm_out",                  166.0,  None,   "VAL q5_K [4096,2048] x30; UD q6_K same shape ~199 (bpp-ratio)"),
    ("hc_up",               r"blk\.\*\.hc_(attn|ffn)_up\b",       189.0,  100.0,  "VAL q8_0-plain exact; UD q4_K-DMMV ~bpp-ratio"),
    ("hc_inject",           r"blk\.\*\.hc_(attn|ffn)_down_inject", None,  None,  "q8_0(VAL)/q4_K?(UD) inject projections, no byte budget"),
    ("attn_qkv",            r"blk\.\*\.attn_(q|k|v|wq|wk|wv)\b",  81.0,   97.0,  "UD q6_K x10 ~97; VAL q5_K ~81 (bpp-ratio)"),
    ("shared_experts",      r"blk\.\*\.ffn_(gate|up|down)_shexp", 81.0,  125.0,  "VAL q5_K ~81; UD q8_0 ~125 (bpp-ratio)"),
    ("ssm_beta_alpha",      r"blk\.\*\.ssm_beta",                 4.9,    2.6,    "VAL bf16 ~4.9; UD q8_0 2.6 (to_fp16 DMMV)"),
    ("qkv_gate",            r"blk\.\*\.attn_qkv_gate",            420.0,  420.0,  "q4_K IDENTICAL both models (control)"),
    ("ple",                 r"blk\.\*\.ple_(value|conv1d)",       None,   None,  "host-side PLE path; VAL conv1d [4,8192] bf16 = THE PATHOLOGY"),
    ("router",              r"blk\.\*\.ffn_gate_inp",             None,   None,  "f32 MoE router/input gates (incl. shexp router)"),
]

def normalize(name):
    # blk.123.ffn_gate_exps -> blk.*.ffn_gate_exps ; others unchanged
    parts = name.split(".")
    if len(parts) >= 3 and parts[0] == "blk" and parts[1].isdigit():
        return "blk.*." + ".".join(parts[2:])
    return name

def group_of(role):
    for gname, gpat, _, _, _ in ROLE_GROUPS:
        if re.search(gpat, role):
            return gname
    return None

def bytes_for(model, group):
    for gname, _, bval, bud, _ in ROLE_GROUPS:
        if gname == group:
            if model == "VAL":
                return bval
            return bud if bud is not None else None
    return None

def pctl(sorted_vals, p):
    if not sorted_vals:
        return float("nan")
    idx = int(round(p * (len(sorted_vals) - 1)))
    return sorted_vals[idx]

def parse_log(path):
    rows = []  # (op, role, s0raw, type, us)
    n_lines = 0
    with open(path, errors="replace") as f:
        for line in f:
            if "[SYCL][OPTIME]" not in line:
                continue
            n_lines += 1
            m = LINE_RE.search(line)
            if not m:
                continue
            op, s0, typ, s0ne, dnne, us = m.groups()
            rows.append((op, normalize(s0), s0, typ, int(us)))
    return rows, n_lines

def analyze(path, label, n_tok):
    rows, n_lines = parse_log(path)
    if not rows:
        print(f"{label}: NO OPTIME LINES in {path}")
        return None
    total_us = sum(r[4] for r in rows)
    # per-role aggregation
    stats = defaultdict(lambda: {"calls": 0, "us": [], "types": set(), "ops": set(), "tok_sums": []})
    for op, role, s0raw, typ, us in rows:
        st = stats[role]
        st["calls"] += 1
        st["us"].append(us)
        st["types"].add(typ)
        st["ops"].add(op)
    # token-boundary reconstruction: find an (op, role) anchor occurring exactly
    # n_tok times with the most even spacing; prefer output.weight (one logits
    # GEMV per token). Groups = rows between consecutive anchors (inclusive);
    # first-token one-time costs (reorder/prep) land in group 1 -> medians filter them.
    from collections import Counter as _Counter
    sigs = _Counter((r[0], r[1]) for r in rows)
    # tolerate n_tok..n_tok+3 occurrences (bench may add a warmup/eval forward)
    cands = [s for s, c in sigs.items() if n_tok <= c <= n_tok + 3]
    split_ok = False
    bounds = []
    if cands:
        def gaps_of(sig):
            idx = [i for i, r in enumerate(rows) if (r[0], r[1]) == sig]
            g = [b - a for a, b in zip(idx, idx[1:])]
            return (max(g) - min(g), idx)
        ow = [s for s in cands if s[1] == "output.weight"]
        pick = min(ow if ow else cands, key=lambda s: gaps_of(s)[0])
        _, bounds = gaps_of(pick)
        if len(bounds) >= n_tok - 1:
            split_ok = True
    if split_ok:
        groups = []
        prev = -1
        for b in bounds:
            groups.append(rows[prev + 1:b + 1])
            prev = b
        tail = rows[prev + 1:]
        if tail and groups:
            groups[-1] = groups[-1] + tail
        for grp in groups:
            per_role = defaultdict(int)
            for op, role, s0raw, typ, us in grp:
                per_role[role] += us
            for role, s in per_role.items():
                stats[role]["tok_sums"].append(s)
    out = []
    for role, st in stats.items():
        us_sorted = sorted(st["us"])
        g = group_of(role)
        b = bytes_for(label, g) if g else None
        mean_ms_tok = sum(st["us"]) / 1000.0 / n_tok
        row = {
            "role": role, "group": g or "-",
            "ops": ",".join(sorted(st["ops"])), "types": ",".join(sorted(st["types"])),
            "calls": st["calls"], "calls_per_tok": st["calls"] / n_tok,
            "call_med_us": statistics.median(us_sorted), "call_mean_us": statistics.fmean(us_sorted),
            "call_p95_us": pctl(us_sorted, 0.95), "call_min_us": us_sorted[0], "call_max_us": us_sorted[-1],
            "mean_ms_tok": mean_ms_tok,
            "tok_med_ms": (statistics.median(st["tok_sums"]) / 1000.0) if split_ok and st["tok_sums"] else float("nan"),
            "tok_p95_ms": (pctl(sorted(st["tok_sums"]), 0.95) / 1000.0) if split_ok and st["tok_sums"] else float("nan"),
            "pct_of_device": 100.0 * sum(st["us"]) / total_us,
            "mib_tok": b,
            "gb_s": (b / mean_ms_tok * 1.048576) if (b and mean_ms_tok > 0) else None,
        }
        out.append(row)
    out.sort(key=lambda r: -r["mean_ms_tok"])
    # per-row byte display: split group budget across the group's distinct rows
    grp_count = defaultdict(int)
    for r in out:
        if r["group"] != "-":
            grp_count[r["group"]] += 1
    for r in out:
        if r["group"] != "-" and r["mib_tok"] and grp_count[r["group"]] > 1:
            r["mib_tok"] = r["mib_tok"] / grp_count[r["group"]]
            r["gb_s"] = (r["mib_tok"] / r["mean_ms_tok"] * 1.048576) if r["mean_ms_tok"] > 0 else None
    result = {
        "label": label, "path": path, "n_lines": n_lines, "n_rows": len(rows),
        "n_tok": n_tok, "lines_per_tok": n_lines / n_tok,
        "total_ms": total_us / 1000.0, "mean_ms_tok": total_us / 1000.0 / n_tok,
        "split_ok": split_ok, "n_bounds": len(bounds), "rows": out,
    }
    return result

def write_txt(res, path):
    with open(path, "w") as f:
        f.write(f"=== OPTIME per-role device timing: {res['label']} ===\n")
        f.write(f"log: {res['path']}\n")
        f.write(f"token-split={'OK' if res['split_ok'] else 'FALLBACK(per-call stats)'} (bounds={res['n_bounds']})\n")
        f.write(f"TOTAL device: {res['total_ms']:.1f} ms over {res['n_tok']} tok = {res['mean_ms_tok']:.2f} ms/tok mean\n\n")
        write_txt_to(res, f)

def write_csv(res, path):
    import csv
    cols = ["role", "group", "ops", "types", "calls", "calls_per_tok", "call_med_us",
            "call_mean_us", "call_p95_us", "call_min_us", "call_max_us", "mean_ms_tok",
            "tok_med_ms", "tok_p95_ms", "pct_of_device", "mib_tok", "gb_s"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in res["rows"]:
            w.writerow(r)

def write_matrix(results, path):
    with open(path, "w") as f:
        f.write("=== PRODUCTION KERNEL-RATE MATRIX (tg128, per-op device timing, serialized-events method) ===\n\n")
        for res in results:
            write_txt_to(res, f)
            f.write("\n")
        # combined per-group comparison where possible
        f.write("\n=== CROSS-MODEL GROUP COMPARISON (mean ms/tok; GB/s where bytes known) ===\n")
        groups = [g for g, _, _, _, _ in ROLE_GROUPS]
        f.write(f"{'group':20s}")
        for res in results:
            f.write(f" | {res['label']:>10s} {'ms/tok':>9s} {'GB/s':>7s} {'c/tok':>6s}")
        f.write("\n")
        for g in groups:
            f.write(f"{g:20s}")
            for res in results:
                # aggregate group rows
                ms = sum(r["mean_ms_tok"] for r in res["rows"] if r["group"] == g)
                ct = sum(r["calls_per_tok"] for r in res["rows"] if r["group"] == g)
                b = bytes_for(res["label"], g)
                gs = (b / ms * 1.048576) if (b and ms > 0) else None
                f.write(f" | {res['label']:>10s} {ms:9.2f} "
                        f"{(f'{gs:.1f}' if gs else '-'):>7s} {ct:6.1f}")
            f.write("\n")

def write_txt_to(res, f):
    f.write(f"--- {res['label']} ({res['path']}) ---\n")
    f.write(f"lines={res['n_lines']} ({res['lines_per_tok']:.1f}/tok) split={'OK' if res['split_ok'] else 'FALLBACK'} "
            f"TOTAL={res['total_ms']:.1f}ms = {res['mean_ms_tok']:.2f} ms/tok\n")
    hdr = (f"{'role':38s} {'grp':18s} {'ops':22s} {'type':14s} {'c/tok':>6s} "
           f"{'med_us':>9s} {'mean_us':>9s} {'p95_us':>9s} {'ms/tok':>8s} {'tokmed':>8s} {'%dev':>6s} {'MiB/tok':>8s} {'GB/s':>7s}")
    f.write(hdr + "\n" + "-" * len(hdr) + "\n")
    for r in res["rows"]:
        mib = f"{r['mib_tok']:.0f}" if r["mib_tok"] else "-"
        gs = f"{r['gb_s']:.1f}" if r["gb_s"] else "-"
        tm = f"{r['tok_med_ms']:.2f}" if r["tok_med_ms"] == r["tok_med_ms"] else "-"
        f.write(f"{r['role']:38s} {r['group']:18s} {r['ops'][:22]:22s} {r['types'][:14]:14s} "
                f"{r['calls_per_tok']:6.1f} {r['call_med_us']:9.1f} {r['call_mean_us']:9.1f} {r['call_p95_us']:9.1f} "
                f"{r['mean_ms_tok']:8.2f} {tm:>8s} {r['pct_of_device']:6.1f} {mib:>8s} {gs:>7s}\n")

def main():
    args = sys.argv[1:]
    out_prefix = args[0]
    n_tok = int(args[1])
    pairs = args[2:]
    results = []
    for i in range(0, len(pairs), 2):
        label, log = pairs[i], pairs[i + 1]
        res = analyze(log, label, n_tok)
        if res is None:
            continue
        write_txt(res, f"{out_prefix}_{label}.txt")
        write_csv(res, f"{out_prefix}_{label}.csv")
        results.append(res)
        print(f"{label}: {res['n_rows']} op-lines, {res['mean_ms_tok']:.2f} ms/tok mean device, "
              f"split={'OK' if res['split_ok'] else 'FALLBACK'}")
    if results:
        write_matrix(results, f"{out_prefix}_matrix.txt")
        print(f"matrix -> {out_prefix}_matrix.txt")

if __name__ == "__main__":
    main()
