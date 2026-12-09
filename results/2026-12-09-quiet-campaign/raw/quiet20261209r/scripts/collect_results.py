#!/usr/bin/env python3
"""collect_results.py — parse run_baseline.sh output into results tables.

Reads $OUT_DIR/<tag>_<backend>_<label>.log (raw llama-bench) + matching
.energy.csv (1 Hz samples: epoch_s card_uJ pkg_uJ) and emits:
  $OUT_DIR/summary_<YYYYMMDD>.md    markdown tables (paste into docs/results/)
  $OUT_DIR/summary_<YYYYMMDD>.csv   machine-readable rows

tok/J = reported t/s ÷ mean package power over the arm window (whole-window mean
includes model load — an estimate; the energy_tg_only / energy_pp_only arms give
tighter per-phase windows). Card-rail power recorded alongside for context.
"""
import argparse
import csv
import glob
import os
import re
from datetime import datetime, timezone

RESULT_ROW = re.compile(r"^\s*\|")


def parse_bench_log(path):
    """Return (rows, wall_s, exit_rc). Rows are positional fields of llama-bench
    result tables: model | size | params | backend | ngl | fa | test | t/s ± dev."""
    rows, wall, rc = [], None, None
    with open(path, errors="replace") as f:
        for line in f:
            m = re.search(r"wall_s=(\d+)", line)
            if m:
                wall = int(m.group(1))
            m = re.search(r"exit=(\d+)", line)
            if m:
                rc = int(m.group(1))
            if not RESULT_ROW.match(line):
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 10:
                continue
            model, size, params, backend, ngl, fa, test, tps = parts[1:9]
            if not re.match(r"^\d", tps) or not re.match(r"^(pp|tg)\d+$", test):
                continue
            tps_m = re.match(r"^([\d.]+)\s*(?:±|\+/-)\s*([\d.]+)", tps)
            if not tps_m:
                continue
            rows.append({"model": model, "size": size, "params": params,
                         "rt": backend, "ngl": ngl, "fa": fa, "test": test,
                         "tps": float(tps_m.group(1)), "tps_dev": float(tps_m.group(2))})
    return rows, wall, rc


def parse_energy(path):
    samples = []
    with open(path, errors="replace") as f:
        for line in f:
            p = line.split()
            if len(p) == 3:
                try:
                    samples.append((float(p[0]), int(p[1]), int(p[2])))
                except ValueError:
                    pass
    if len(samples) < 2:
        return None
    dt = samples[-1][0] - samples[0][0]
    if dt <= 0:
        return None
    e_card = (samples[-1][1] - samples[0][1]) / 1e6  # µJ -> J
    e_pkg = (samples[-1][2] - samples[0][2]) / 1e6
    return {"window_s": round(dt, 1), "avg_W_card": round(e_card / dt, 2),
            "avg_W_pkg": round(e_pkg / dt, 2),
            "energy_J_card": round(e_card, 1), "energy_J_pkg": round(e_pkg, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default=None, help="only this model tag")
    a = ap.parse_args()

    date = datetime.now(timezone.utc).strftime("%Y%m%d")
    md_path = os.path.join(a.out_dir, f"summary_{date}.md")
    csv_path = os.path.join(a.out_dir, f"summary_{date}.csv")
    csv_rows, md_sections = [], []

    for log in sorted(glob.glob(os.path.join(a.out_dir, "*.log"))):
        base = log[:-4]
        m = re.match(r"^(.*)_(sycl|vulkan)_(.+)$", os.path.basename(base))
        if not m or base.endswith("_stack"):
            continue
        tag, backend, label = m.groups()
        if a.tag and tag != a.tag:
            continue
        rows, wall, rc = parse_bench_log(log)
        epath = base + ".energy.csv"
        en = parse_energy(epath) if os.path.exists(epath) else None
        if not rows:
            csv_rows.append({"tag": tag, "backend": backend, "arm": label,
                             "note": f"no result rows (exit={rc}, wall_s={wall})",
                             **(en or {})})
            continue
        sec = [f"### {tag} / {backend} / {label}", ""]
        if en:
            sec.append(f"energy: {en['avg_W_pkg']} W pkg avg ({en['energy_J_pkg']} J "
                       f"over {en['window_s']} s), {en['avg_W_card']} W card avg; "
                       f"wall_s={wall} exit={rc}")
        else:
            sec.append(f"(no energy samples) wall_s={wall} exit={rc}")
        sec += ["", "| model | size | params | rt | ngl | fa | test | t/s ± dev | tok/J (pkg) |",
                "|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            tokj = ""
            if en and en["avg_W_pkg"] > 0 and r["test"].startswith("tg"):
                tokj = f"{r['tps'] / en['avg_W_pkg']:.3f}"
            sec.append(f"| {r['model']} | {r['size']} | {r['params']} | {r['rt']} "
                       f"| {r['ngl']} | {r['fa']} | {r['test']} "
                       f"| {r['tps']:.2f} ± {r['tps_dev']:.2f} | {tokj} |")
            csv_rows.append({"tag": tag, "backend": backend, "arm": label,
                             **r, "wall_s": wall, "exit": rc, **(en or {}),
                             "tok_per_J_pkg": tokj})
        sec.append("")
        md_sections.append("\n".join(sec))

    with open(md_path, "w") as f:
        f.write(f"# Baseline results summary — {date}\n\n"
                f"Generated by scripts/collect_results.py from {a.out_dir}\n\n"
                + "\n".join(md_sections))
    if csv_rows:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in csv_rows for k in r}))
            w.writeheader()
            w.writerows(csv_rows)
    print(f"wrote {md_path} ({len(md_sections)} arms) and {csv_path} ({len(csv_rows)} rows)")


if __name__ == "__main__":
    main()
