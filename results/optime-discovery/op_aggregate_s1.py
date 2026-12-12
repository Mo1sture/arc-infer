#!/usr/bin/env python3
"""op_aggregate_s1.py — per-role device-time aggregation, s1 extension (optime-discovery lane).

Usage:
  op_aggregate_s1.py <out_prefix> <n_tokens> <label1> <log1> [<label2> <log2> ...] [--decode-only]

Extends the 2026-12-08 op_aggregate.py (same output schema) with:
  1. s1/t1 fields (the s1 guard extension logs src[1] name/type) — optional in the
     regex, so BOTH log formats parse (2026-12-08 s0-only logs + this lane's s1 logs).
  2. Space-tolerant names: s0/s1 captured non-greedy up to the next " t="/" s1="
     (the old regex dropped every row whose tensor name carried a " (reshaped)"-style
     annotation — e.g. all cache_* GET_ROWS; ~50.8K/276K pass-1 rows were being lost).
  3. Weight-role attribution from src[1]: ops whose src[1] is a weight (name ends
     .weight/.bias, or basename ssm_a) get a SECOND role row keyed by the weight
     (normalized blk.N.x -> blk.*.x). This is what makes the vector_1d norm/bias
     classes and the fused-op weight roles (ROUTER_FUSED -> ffn_gate_inp.weight,
     SSM_CONV -> ssm_conv1d.weight) attributable at all. MUL_MAT src[1] = activation
     (no .weight suffix) -> filtered out automatically.
  4. --decode-only: keep rows whose dst ne[1] == 1 (excludes prefill-batch ops in
     server runs; plain -p 0 benches are all-decode anyway).

Annotation suffixes (" (reshaped)", " (view)", " (copy)", " (permuted)") are
stripped from names before normalization/matching. Everything else (token-split on
the output.weight anchor, per-role stats, GB/s from ROLE_GROUPS budgets) matches
the 2026-12-08 aggregator.
"""
import re
import sys
import statistics
from collections import defaultdict

# v2 line regex: s1/t1 + s2..s9 fields optional; s0/s1 tolerant of spaces
# (non-greedy to the next field); the extra-src blob is captured whole and
# parsed as (idx, name, type) pairs (names may carry spaces).
LINE_RE = re.compile(
    r"\[SYCL\]\[OPTIME\] op=(\S+) s0=(.+?) t=(\S+)"
    r"((?: s\d+=(.+?) t\d+=(\S+))*)"
    r" s0ne=([\d,]+) dnne=([\d,]+) us=(-?\d+)")
EXTRA_RE = re.compile(r" s(\d+)=(.+?) t\1=(\S+)")

ROLE_GROUPS = [
    ("experts(iq3/2)",      r"blk\.\*\.(ffn_(gate|up|down)_exps|ffn_gate_exps)",  432.0,  None,   "VAL iq3 432 MiB/tok exact; UD iq2 bytes~ (bpp-ratio)"),
    ("output.weight",       r"^output\.weight",                   335.0,  279.0,  "VAL q6_K exact; UD q5_K ~bpp-ratio"),
    ("ssm_out",             r"blk\.\*\.ssm_out",                  166.0,  None,   "VAL q5_K x30; UD q6_K ~199 (bpp-ratio)"),
    ("hc_up",               r"blk\.\*\.(hc_(attn|ffn)_up)\b",       189.0,  100.0,  "VAL q8_0-plain exact; UD q4_K-DMMV ~bpp-ratio"),
    ("hc_inject",           r"blk\.\*\.(hc_(attn|ffn)_down_inject)", None,  None,  "q8_0(VAL)/q4_K?(UD) inject projections"),
    ("attn_qkv",            r"blk\.\*\.attn_(q|k|v|wq|wk|wv)\b",  81.0,   97.0,  "UD q6_K x10 ~97; VAL q5_K ~81 (bpp-ratio)"),
    ("shared_experts",      r"blk\.\*\.(ffn_(gate|up|down)_shexp)", 81.0,  125.0,  "VAL q5_K ~81; UD q8_0 ~125 (bpp-ratio)"),
    ("ssm_beta_alpha",      r"blk\.\*\.ssm_beta",                 4.9,    2.6,    "VAL bf16 ~4.9; UD q8_0 2.6"),
    ("qkv_gate",            r"blk\.\*\.attn_qkv_gate",            420.0,  420.0,  "q4_K IDENTICAL both models (control)"),
    ("ple",                 r"blk\.\*\.ple_(value|conv1d|key)",   None,   None,   "host-side PLE path"),
    ("router",              r"blk\.\*\.ffn_gate_inp",             None,   None,   "f32 MoE router/input gates (incl. shexp router)"),
    ("indexer",             r"blk\.\*\.indexer\.(q|k)_proj",       None,   None,  "sparse-attn indexer projections (bf16)"),
    ("attn_output_w",       r"blk\.\*\.attn_output\.weight",       None,   None,  "full-attn output projection (q6_K)"),
    ("hc_out",              r"^output_hc_(up|down)\.weight",       None,   None,  "final hyper-connection up/down projections"),
]

ANNOT_RE = re.compile(r" \((?:reshaped|view|copy|permuted|broadcast)\)")


def clean(name):
    return ANNOT_RE.sub("", name).strip()


def normalize(name):
    parts = name.split(".")
    if len(parts) >= 3 and parts[0] == "blk" and parts[1].isdigit():
        return "blk.*." + ".".join(parts[2:])
    return name


def is_weight_name(name):
    if not name or name == "-":
        return False
    base = name.rsplit(".", 1)[-1]
    return name.endswith(".weight") or name.endswith(".bias") or base == "ssm_a"


def group_of(role):
    for gname, gpat, _, _, _ in ROLE_GROUPS:
        if re.search(gpat, role):
            return gname
    return None


def bytes_for(model, group):
    for gname, _, bval, bud, _ in ROLE_GROUPS:
        if gname == group:
            return bval if model == "VAL" else bud
    return None


def pctl(sorted_vals, p):
    if not sorted_vals:
        return float("nan")
    return sorted_vals[int(round(p * (len(sorted_vals) - 1)))]


def parse_log(path):
    rows = []  # (op, role_s0, role_s1, extra_weight_roles, s0raw, type, dst_ne1, us)
    n_lines = 0
    with open(path, errors="replace") as f:
        for line in f:
            if "[SYCL][OPTIME]" not in line:
                continue
            n_lines += 1
            m = LINE_RE.search(line)
            if not m:
                continue
            op, s0, typ, blob, _r1, _r2, s0ne, dnne, us = m.groups()
            pairs = EXTRA_RE.findall(blob)  # [(idx, name, type), ...] for s1..s9
            s1c = s1t = ""
            extra_w = []
            for idx, nm, tp in pairs:
                nmc = clean(nm)
                if idx == "1":
                    s1c, s1t = nmc, tp
                elif is_weight_name(nmc):
                    extra_w.append((normalize(nmc), tp))
            s0c = clean(s0)
            dst_ne1 = int(dnne.split(",")[1]) if "," in dnne else -1
            rows.append((op, normalize(s0c), normalize(s1c) if s1c else None,
                         extra_w, s0c, typ, dst_ne1, int(us)))
    return rows, n_lines


def analyze(path, label, n_tok, decode_only=False):
    rows, n_lines = parse_log(path)
    if decode_only:
        rows = [r for r in rows if r[6] == 1]
    if not rows:
        print(f"{label}: NO OPTIME LINES in {path}")
        return None
    total_us = sum(r[7] for r in rows)
    stats = defaultdict(lambda: {"calls": 0, "us": [], "types": set(), "ops": set(),
                                 "tok_sums": [], "is_s1": False})
    for op, role0, role1, extra_w, s0raw, typ, _, us in rows:
        if not role0:
            continue  # nameless intermediates (" (reshaped)"-only names)
        st = stats[role0]
        st["calls"] += 1
        st["us"].append(us)
        st["types"].add(typ)
        st["ops"].add(op)
        # s1 weight (if any) + extra-src weights (s2..s9): attribute the op
        # time to each weight role it consumes (MUL_MAT src1 = activation ->
        # filtered by is_weight_name).
        for role_w, typ_w in ([(role1, typ)] if role1 and is_weight_name(role1) else []) + extra_w:
            if role_w == role0:
                continue
            st1 = stats[role_w]
            st1["calls"] += 1
            st1["us"].append(us)
            st1["types"].add(typ_w)
            st1["ops"].add(op)
            st1["is_s1"] = True

    # token split on the output.weight anchor (as the 2026-12-08 aggregator)
    from collections import Counter as _Counter
    sigs = _Counter((r[0], r[1]) for r in rows)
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
            for op, role0, role1, extra_w, _, _, _, us in grp:
                per_role[role0] += us
                if role1 and role1 != role0 and is_weight_name(role1):
                    per_role[role1] += us
                for role_w, _ in extra_w:
                    if role_w != role0:
                        per_role[role_w] += us
            for role, s in per_role.items():
                if role in stats:
                    stats[role]["tok_sums"].append(s)

    out = []
    for role, st in stats.items():
        us_sorted = sorted(st["us"])
        g = group_of(role)
        b = bytes_for(label, g) if g else None
        mean_ms_tok = sum(st["us"]) / 1000.0 / n_tok
        row = {
            "role": role, "group": g or "-", "attr": "s1" if st["is_s1"] else "s0",
            "ops": ",".join(sorted(st["ops"])), "types": ",".join(sorted(t for t in st["types"] if t)),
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
    result = {
        "label": label, "path": path, "n_lines": n_lines, "n_rows": len(rows),
        "n_tok": n_tok, "lines_per_tok": n_lines / n_tok,
        "total_ms": total_us / 1000.0, "mean_ms_tok": total_us / 1000.0 / n_tok,
        "split_ok": split_ok, "n_bounds": len(bounds), "rows": out,
    }
    return result


def write_txt(res, path):
    with open(path, "w") as f:
        f.write(f"=== OPTIME per-role device timing (s1): {res['label']} ===\n")
        f.write(f"log: {res['path']}\n")
        f.write(f"token-split={'OK' if res['split_ok'] else 'FALLBACK(per-call stats)'} (bounds={res['n_bounds']})\n")
        f.write(f"TOTAL device: {res['total_ms']:.1f} ms over {res['n_tok']} tok = {res['mean_ms_tok']:.2f} ms/tok mean\n\n")
        write_txt_to(res, f)


COLS = ["role", "group", "attr", "ops", "types", "calls", "calls_per_tok", "call_med_us",
        "call_mean_us", "call_p95_us", "call_min_us", "call_max_us", "mean_ms_tok",
        "tok_med_ms", "tok_p95_ms", "pct_of_device", "mib_tok", "gb_s"]


def write_csv(res, path):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for r in res["rows"]:
            w.writerow(r)


def write_txt_to(res, f):
    f.write(f"--- {res['label']} ({res['path']}) ---\n")
    f.write(f"lines={res['n_lines']} ({res['lines_per_tok']:.1f}/tok) split={'OK' if res['split_ok'] else 'FALLBACK'} "
            f"TOTAL={res['total_ms']:.1f}ms = {res['mean_ms_tok']:.2f} ms/tok\n")
    hdr = (f"{'role':40s} {'attr':4s} {'grp':16s} {'ops':20s} {'type':12s} {'c/tok':>6s} "
           f"{'med_us':>9s} {'mean_us':>9s} {'p95_us':>9s} {'ms/tok':>8s} {'tokmed':>8s} {'%dev':>6s} {'GB/s':>7s}")
    f.write(hdr + "\n" + "-" * len(hdr) + "\n")
    for r in res["rows"]:
        gs = f"{r['gb_s']:.1f}" if r["gb_s"] else "-"
        tm = f"{r['tok_med_ms']:.2f}" if r["tok_med_ms"] == r["tok_med_ms"] else "-"
        f.write(f"{r['role']:40s} {r['attr']:4s} {r['group'][:16]:16s} {r['ops'][:20]:20s} "
                f"{r['types'][:12]:12s} {r['calls_per_tok']:6.1f} {r['call_med_us']:9.1f} "
                f"{r['call_mean_us']:9.1f} {r['call_p95_us']:9.1f} {r['mean_ms_tok']:8.2f} "
                f"{tm:>8s} {r['pct_of_device']:6.1f} {gs:>7s}\n")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    decode_only = "--decode-only" in sys.argv
    out_prefix = args[0]
    n_tok = int(args[1])
    pairs = args[2:]
    results = []
    for i in range(0, len(pairs), 2):
        label, log = pairs[i], pairs[i + 1]
        res = analyze(log, label, n_tok, decode_only)
        if res is None:
            continue
        write_txt(res, f"{out_prefix}_{label}.txt")
        write_csv(res, f"{out_prefix}_{label}.csv")
        results.append(res)
        print(f"{label}: {res['n_rows']} op-lines, {res['mean_ms_tok']:.2f} ms/tok mean device, "
              f"split={'OK' if res['split_ok'] else 'FALLBACK'}")
    if results:
        with open(f"{out_prefix}_matrix.txt", "w") as f:
            for res in results:
                write_txt_to(res, f)
                f.write("\n")
        print(f"matrix -> {out_prefix}_matrix.txt")


if __name__ == "__main__":
    main()