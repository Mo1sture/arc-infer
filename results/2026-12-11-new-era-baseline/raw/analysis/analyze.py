#!/usr/bin/env python3
"""Full new-era baseline analysis: distributions, attribution, tok/J, archgate correlation."""
import re, statistics as st, os, json

PULL = "~/.hermes/cache/scratch/newera/pull"
MY = f"{PULL}/arc-infer-baseline/new-era-20261211"
SIB = f"{PULL}/arc-infer-fep2"
OLD = f"{PULL}/arc-infer-baseline"

QUIET, MARG, STABLE = 6.2, 8.7, 12.0

def dist(vals):
    if not vals: return "n=0"
    s = sorted(vals)
    p = lambda q: s[min(len(s)-1, int(q*(len(s)-1)))]
    f = lambda thr: 100.0*sum(1 for v in s if v <= thr)/len(s)
    return (f"n={len(s)} min={s[0]:.2f} p25={p(.25):.2f} med={st.median(s):.2f} "
            f"p75={p(.75):.2f} max={s[-1]:.2f} %<=6.2={f(QUIET):.0f} %<=8.7={f(MARG):.0f} %<=12={f(STABLE):.0f}")

# ---------- 1. my stamped series ----------
my = []
RE_MY = re.compile(r"^(\d+),([^,]+),([\d.]+),([^,]+),([^,]*),([^,]*),([^,]*),([^,]*),(.*)$")
for line in open(f"{MY}/probes.csv"):
    m = RE_MY.match(line.strip())
    if m:
        my.append(dict(epoch=int(m.group(1)), ts=m.group(2), v=float(m.group(3)), cls=m.group(4),
                       lane=m.group(5), wpre=m.group(6), wpost=m.group(7), lane2=m.group(8), ctx=m.group(9)))
print("=== MY SERIES (new era, 02:00-02:51Z) ===")
allv = [r["v"] for r in my]
print("ALL:", dist(allv))
wait = [r["v"] for r in my if r["ctx"] == "wait"]
print("WAIT-phase (idle cadence):", dist(wait))
noov = [r["v"] for r in my if r["wpre"] == "no" and r["wpost"] == "no"]
print("overlap-free:", dist(noov))
ov = [r["v"] for r in my if r["wpre"] == "yes" or r["wpost"] == "yes"]
print("sibling-overlap:", dist(ov))
laneabs = [r["v"] for r in my if r["lane"] == "no" and r["wpre"] == "no" and r["wpost"] == "no"]
print("lane-absent+overlap-free (true host state):", dist(laneabs))
lanepres = [r["v"] for r in my if r["lane"] == "yes" and r["wpre"] == "no" and r["wpost"] == "no"]
print("lane-present+overlap-free:", dist(lanepres))
cls_count = {}
for r in my: cls_count[r["cls"]] = cls_count.get(r["cls"], 0) + 1
print("class counts:", cls_count)
print("arm probes:", [(r["ts"], r["v"], r["cls"], r["ctx"]) for r in my if r["ctx"] != "wait" and r["ctx"] != "final"])
print("final:", [(r["ts"], r["v"], r["cls"]) for r in my if r["ctx"] == "final"])

# ---------- 2. sibling logs ----------
print("\n=== SIBLING LOGS ===")
RE_WAIT = re.compile(r"wait-probe[ :=]+([\d.]+)s")
RE_ARM = re.compile(r"probe-(?:pre|post)[= ]([\d.]+)s")
for name, path, era in [("knob-ab-r3", f"{SIB}/knob-ab-r3/probes.log", "new"),
                        ("e2e-r3", f"{SIB}/e2e-r3/probes.log", "new"),
                        ("e2e-r1-void", f"{SIB}/e2e-r1-void/probes.log", "old"),
                        ("e2e(r2)", f"{SIB}/e2e/probes.log", "old")]:
    if not os.path.exists(path): continue
    w, a = [], []
    for line in open(path):
        mw, ma = RE_WAIT.search(line), RE_ARM.search(line)
        if mw: w.append(float(mw.group(1)))
        elif ma: a.append(float(ma.group(1)))
    print(f"{name} [{era} era] wait:", dist(w))
    print(f"{name} [{era} era] arm:", dist(a))

# old-era repo series
print("\n=== OLD-ERA REPO SERIES (w2e2e-amend, 12-10) ===")
RE_OLD = re.compile(r":\s*([\d.]+)s")
old_w2 = []
p = "~/arc-infer-wt/new-era-baseline/results/kernel-sparsefa-impl/raw/w2e2e-amend/probes.log"
for line in open(p):
    m = RE_OLD.search(line)
    if m: old_w2.append(float(m.group(1)))
print("w2e2e-amend all:", dist(old_w2))

# ---------- 3. tok/J (collect_results.py convention) ----------
print("\n=== tok/J (convention: tps / avg_W_pkg, avg_W = Δpkg_J/dt over full CSV window) ===")
def tps_from_log(path, test):
    for line in open(path):
        if re.search(r"\|\s*" + re.escape(test) + r"\s*\|", line):
            mm = re.search(r"\|\s*([\d.]+)\s*±\s*[\d.]+\s*\|?\s*$", line)
            if mm:
                return float(mm.group(1))
    return None

def tokj(csv_path, tps):
    rows = [l.split() for l in open(csv_path) if l.strip()]
    rows = [(float(r[0]), float(r[2])) for r in rows if len(r) >= 3]
    if len(rows) < 2: return None
    dt = rows[-1][0] - rows[0][0]
    dJ = (rows[-1][1] - rows[0][1]) / 1e6
    if dt <= 0 or dJ <= 0: return None
    w = dJ / dt
    return dict(dt=round(dt,1), dJ=round(dJ,1), avg_W=round(w,2), tokj=round(tps/w,3) if tps else None)

cases = [
    ("NEW sycl fa_on (tg128)", f"{MY}/newera_sycl_fa_on.energy.csv", f"{MY}/newera_sycl_fa_on.log", "tg128"),
    ("NEW sycl energy_tg_only (tg512)", f"{MY}/newera_sycl_energy_tg_only.energy.csv", f"{MY}/newera_sycl_energy_tg_only.log", "tg512"),
    ("NEW vulkan fa_on (tg128)", f"{MY}/newera_vulkan_fa_on.energy.csv", f"{MY}/newera_vulkan_fa_on.log", "tg128"),
    ("OLD quiet1208 sycl fa_on (tg128)", f"{OLD}/qwen4-35b-a3b-ud-iq2_xxs_quiet1208_sycl_fa_on.energy.csv", None, "tg128"),
    ("OLD quiet1208 sycl energy_tg_only", f"{OLD}/qwen4-35b-a3b-ud-iq2_xxs_quiet1208_sycl_energy_tg_only.energy.csv", None, "tg512"),
    ("OLD postreboot vulkan fa_on (tg128)", f"{OLD}/qwen4-35b-a3b-ud-iq2_xxs_postreboot_vulkan_fa_on.energy.csv", None, "tg128"),
]
# old-era tps from records (verified citations): quiet1208 fa_on 34.87, postreboot vulkan 40.15; energy_tg_only old tps — from summary if present
old_tps = {"OLD quiet1208 sycl fa_on (tg128)": 34.87, "OLD postreboot vulkan fa_on (tg128)": 40.15}
for name, csv, log, test in cases:
    tps = tps_from_log(log, test) if log else old_tps.get(name)
    r = tokj(csv, tps)
    print(f"{name}: tps={tps} -> {r}")

# ---------- 4. watcher log ----------
print("\n=== WATCHER (other-workstream detection 02:50Z+) ===")
wl = open(f"{MY}/other-lane-watcher.log").read().splitlines()
cycles = [l for l in wl if l.startswith("== 2026")]
proc_hits, run_dirs = [], set()
cur_ts = None
for l in wl:
    if l.startswith("== 2026"): cur_ts = l.split()[1]
    elif l.startswith("procs:") and "NONE" not in l:
        # filter kernel threads (args in brackets)
        real = [x for x in l.split(None, 1)[1].split("\n") if x.strip() and not re.search(r"\[\S+\]\s*$", x.strip())]
        real = [x for x in real if not re.match(r"^\s*\d+\s+\[", x)]
        if real: proc_hits.append((cur_ts, real[:3]))
    elif l.startswith("archgate_runs:") and "NONE" not in l:
        for rd in l.split(":", 1)[1].split():
            if rd.startswith("run."): run_dirs.add(rd)
print(f"cycles logged: {len(cycles)}; non-kernel proc hits: {len(proc_hits)}")
for ts, hits in proc_hits[:10]: print(f"  {ts}: {hits}")
known = {"run.3624397","run.3632823","run.3656700","run.3675891","run.3705891"}
new_runs = run_dirs - known
print(f"archgate run dirs seen: {len(run_dirs)}; NEW post-reboot: {sorted(new_runs) if new_runs else 'NONE'}")

# ---------- 5. era comparison summary ----------
print("\n=== ERA COMPARISON (probe floors) ===")
old_all = old_w2 + [float(m.group(1)) for f in [f"{SIB}/e2e-r1-void/probes.log", f"{SIB}/e2e/probes.log"] if os.path.exists(f) for l in open(f) for m in [RE_WAIT.search(l) or RE_ARM.search(l)] if m]
print("OLD-era combined (w2e2e + r1-void + r2 wait/arm):", dist(old_all))
new_idle = laneabs + [float(m.group(1)) for f in [f"{SIB}/knob-ab-r3/probes.log", f"{SIB}/e2e-r3/probes.log"] if os.path.exists(f) for l in open(f) for m in [RE_WAIT.search(l)] if m]
print("NEW-era idle-band (my lane-absent + sibling wait-probes):", dist(new_idle))
