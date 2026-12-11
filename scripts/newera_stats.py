#!/usr/bin/env python3
"""newera_stats.py — era-quietness distribution stats for the new-era baseline record.

Parses sha256-1GB probe series from multiple sources, computes per-series
distribution stats (n/min/p25/median/p75/max/%<=6.2/%<=8.7/%<=12.0), and
separates new-era readings into sibling-caused vs true-host-contention
buckets using the sibling_active stamps (the core deliverable distinction:
new-era 'contended' includes the VISIBLE sibling F-EP2 lane; old-era
contention was an invisible neighbor).

Usage:
  newera_stats.py <my_probes.csv> <sibling_new_era_logs...> -- <sibling_old_era_logs...> <old_repo_log>

Simpler fixed form (record layout):
  newera_stats.py --raw <dir>
expects under <dir>:
  probes.csv                  — this lane's stamped series (epoch,ts,probe_s,class,
                                lane_pre,work_pre,work_post,lane_post,context)
  sibling-new-era-*.log       — sibling lane probe logs (knob-ab-r3, e2e-r3)
  sibling-old-era-*.log       — sibling lane probe logs (e2e-r1-void, e2e/r2)
  old-era-w2e2e-amend.log     — repo copy of results/kernel-sparsefa-impl/raw/
                                w2e2e-amend/probes.log (old era, 12-10)
Prints markdown tables to stdout; paste into the record README.
"""
import os
import re
import sys
import statistics as st

QUIET, MARG, STABLE = 6.2, 8.7, 12.0

RE_MY = re.compile(r"^(\d+),([^,]+),([\d.]+),([^,]+),([^,]*),([^,]*),([^,]*),([^,]*),(.*)$")
RE_SIB_NEW = re.compile(r"wait-probe ([\d.]+)s class=(\w+)")
RE_SIB_ARM = re.compile(r"probe-(?:pre|post)=([\d.]+)s")
RE_OLD = re.compile(r"(?:wait-probe|[\w-]+-(?:pre|post)|probe-post-campaign|control-pre|control-post):\s*([\d.]+)s")


def pct(vals, thr):
    return 100.0 * sum(1 for v in vals if v <= thr) / len(vals) if vals else float("nan")


def dist(vals):
    if not vals:
        return None
    s = sorted(vals)
    q25 = s[int(0.25 * (len(s) - 1))]
    return dict(n=len(s), mn=s[0], p25=q25, med=st.median(s),
                p75=s[int(0.75 * (len(s) - 1))], mx=s[-1],
                q=pct(s, QUIET), m=pct(s, MARG), stb=pct(s, STABLE))


def fmt_row(name, d):
    if not d:
        return f"| {name} | 0 | — | — | — | — | — | — | — | — |"
    return (f"| {name} | {d['n']} | {d['mn']:.2f} | {d['p25']:.2f} | {d['med']:.2f} | "
            f"{d['p75']:.2f} | {d['mx']:.2f} | {d['q']:.0f}% | {d['m']:.0f}% | {d['stb']:.0f}% |")


HDR = ("| series | n | min | p25 | median | p75 | max | %≤6.2 (QUIET) | %≤8.7 (MARG) | %≤12.0 (STABLE) |\n"
       "|---|---|---|---|---|---|---|---|---|---|")


def main():
    raw = sys.argv[sys.argv.index("--raw") + 1] if "--raw" in sys.argv else "."
    out = []

    # --- my stamped series ---
    my_rows = []
    p = os.path.join(raw, "probes.csv")
    if os.path.exists(p):
        for line in open(p):
            m = RE_MY.match(line.strip())
            if m:
                my_rows.append(dict(epoch=int(m.group(1)), ts=m.group(2), v=float(m.group(3)),
                                    cls=m.group(4), lane_pre=m.group(5), work_pre=m.group(6),
                                    work_post=m.group(7), lane_post=m.group(8), ctx=m.group(9)))
    buckets = {
        "MY all (new era)": [r["v"] for r in my_rows],
        "MY overlap-free (idle host state)": [r["v"] for r in my_rows if r["work_pre"] == "no" and r["work_post"] == "no"],
        "MY sibling-overlap (sibling-caused)": [r["v"] for r in my_rows if r["work_pre"] == "yes" or r["work_post"] == "yes"],
        "MY lane-absent+overlap-free (true host contention)": [r["v"] for r in my_rows if r["lane_pre"] == "no" and r["work_pre"] == "no" and r["work_post"] == "no"],
    }
    # arm-context rows separated (bench-adjacent probes not idle-state)
    buckets["MY wait-phase only (idle cadence)"] = [r["v"] for r in my_rows if r["ctx"] == "wait"]

    # --- sibling logs ---
    for fn in sorted(os.listdir(raw)):
        path = os.path.join(raw, fn)
        if not os.path.isfile(path) or not fn.endswith(".log"):
            continue
        vals = []
        for line in open(path):
            m = RE_SIB_NEW.search(line) or RE_SIB_ARM.search(line) or RE_OLD.search(line)
            if m:
                vals.append(float(m.group(1)))
        if vals:
            key = "SIB " + fn[:-4].replace("sibling-", "").replace("-", " ")
            era = "old era" if "old" in fn else "new era"
            buckets[f"{key} [{era}]"] = vals

    out.append(HDR)
    order = [k for k in buckets if k.startswith("MY")] + [k for k in buckets if k.startswith("SIB")]
    # old era first for the comparison table
    for k in sorted(order, key=lambda x: (not x.startswith("SIB"), x)):
        out.append(fmt_row(k, dist(buckets[k])))
    print("\n".join(out))

    # --- headline separation numbers ---
    print()
    clean = buckets.get("MY overlap-free (idle host state)", [])
    over = buckets.get("MY sibling-overlap (sibling-caused)", [])
    laneabs = buckets.get("MY lane-absent+overlap-free (true host contention)", [])
    if clean and over:
        print(f"separation: overlap-free median {st.median(clean):.2f}s (n={len(clean)}) vs "
              f"sibling-overlap median {st.median(over):.2f}s (n={len(over)}) => "
              f"sibling-caused elevation {st.median(over) - st.median(clean):+.2f}s")
    if laneabs:
        print(f"true-host-contention bucket (lane absent, overlap-free): n={len(laneabs)} "
              f"median {st.median(laneabs):.2f}s min {min(laneabs):.2f} max {max(laneabs):.2f} "
              f"%<=6.2 {pct(laneabs, QUIET):.0f}%")


if __name__ == "__main__":
    main()
