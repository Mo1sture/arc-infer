#!/usr/bin/env python3
"""parse_xunpack.py — digit-exact extraction of the xunpack lane's run logs.
Inputs: window/run-<label>.log + window/progress.log (host layout) or a local
mirror dir. Outputs a markdown table + per-run JSON to stdout/file.
Usage: parse_xunpack.py <dir-containing-run-*.log-and-progress.log> [out.md]
"""
import re, sys, os, json

def parse_run_log(path):
    d = {"file": os.path.basename(path)}
    pp = []          # (run_idx, ms, tok_s)
    tg = []          # (label, ms, tok_s)
    tg_steps = None  # verbatim line
    first_step_note = None
    prof_total = None
    prof_rows = {}   # kernel -> verbatim line
    load_lines = {}  # key -> verbatim line
    weights_read = None
    for line in open(path, encoding="utf-8", errors="replace"):
        s = line.rstrip("\n")
        m = re.match(r"pp(\d+) run (\d+): ([\d.]+) ms\s+->\s+([\d.]+) tokens/s", s)
        if m:
            pp.append((int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4))))
            continue
        m = re.match(r"tg(\d+): ([\d.]+) ms\s+->\s+([\d.]+) tokens/s", s)
        if m:
            tg.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
            continue
        if s.startswith("tg steps:"):
            tg_steps = s
            continue
        if "the first step took" in s:
            first_step_note = s.strip()
            continue
        m = re.match(r"GPU time by kernel \(last profiled forward\): total ([\d.]+) ms", s)
        if m:
            prof_total = float(m.group(1))
            continue
        m = re.match(r"\s+(moe_gateup|moe_down|decode_w8)\s+([\d.]+) ms\s+([\d.]+)%", s)
        if m and m.group(1) not in prof_rows:  # top-level row only (not the '| IQ2_XXS up' sub-rows)
            prof_rows[m.group(1)] = s.strip()
            continue
        if s.startswith("weights read:"):
            weights_read = s.strip()
            continue
        for key, pat in [("loaded", r"^loaded: "), ("expert_cache", r"expert cache "),
                         ("ram_tier", r"the RAM tier lowered"), ("xhost", r"RAM tier read in place"),
                         ("xtier", r"kept in RAM, up to"), ("ple", r"PLE table"),
                         ("model_words", r"^model words: "), ("cache_filled", r"cache filled from the SSD"),
                         ("gpu_mem", r"GPU memory: allocated"), ("mem_limit", r"memory limit")]:
            if key not in load_lines and re.search(pat, s):
                load_lines[key] = s.strip()
                break
    d.update({"pp": pp, "tg": tg, "tg_steps": tg_steps, "first_step_note": first_step_note,
              "prof_total": prof_total, "prof_rows": prof_rows, "load_lines": load_lines,
              "weights_read": weights_read})
    return d

def warm_mean(d):
    # .02-lane convention: mean of in-process passes 1-2 (run 0 = first/JIT-prone)
    w = [p for p in d["pp"] if p[1] in (1, 2)]
    return sum(p[3] for p in w) / len(w) if w else None

def main():
    dirpath = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else None
    progress = os.path.join(dirpath, "progress.log")
    walls = {}
    if os.path.exists(progress):
        for line in open(progress, encoding="utf-8", errors="replace"):
            m = re.search(r"CELL (\S+) DONE rc=(\d+) wall=(\d+)s", line)
            if m and m.group(1) not in walls:  # first DONE wins (retry would be a later line)
                walls[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    runs = sorted(f for f in os.listdir(dirpath) if f.startswith("run-") and f.endswith(".log"))
    results = {}
    for f in runs:
        label = f[4:-4]
        d = parse_run_log(os.path.join(dirpath, f))
        d["wall_rc"] = walls.get(label)
        d["warm_mean_12"] = warm_mean(d)
        results[label] = d
    lines = []
    lines.append("| run | class | wall(rc) | pp run0 | pp run1 | pp run2 | warm mean(1-2) | tg | tg steps (median) | prof total | moe_gateup | moe_down | decode_w8 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for label, d in results.items():
        pp = {p[1]: p for p in d["pp"]}
        ppc = lambda i: f"{pp[i][2]:.1f}ms/{pp[i][3]:.1f}" if i in pp else "-"
        tgs = "; ".join(f"tg{n}: {ms:.1f}ms/{t:.2f}" for n, ms, t in d["tg"]) or "-"
        tgm = "-"
        if d["tg_steps"]:
            m = re.search(r"median ([\d.]+)", d["tg_steps"])
            tgm = m.group(1) if m else "-"
        pr = d["prof_rows"]
        fmt = lambda k: (re.sub(r"\s+", " ", pr[k]) if k in pr else "-")
        lines.append(f"| {label} | ? | {d['wall_rc']} | {ppc(0)} | {ppc(1)} | {ppc(2)} | "
                     f"{d['warm_mean_12']:.2f} | {tgs} | {tgm} | {d['prof_total']} | {fmt('moe_gateup')} | {fmt('moe_down')} | {fmt('decode_w8')} |")
    text = "\n".join(lines)
    print(text)
    if out:
        with open(out, "w") as fh:
            fh.write(text + "\n\n")
            fh.write(json.dumps({k: {kk: vv for kk, vv in v.items()} for k, v in results.items()}, indent=1, default=str))
    return results

if __name__ == "__main__":
    main()
