#!/usr/bin/env python3
"""run_t2r_imatrix.py — quality-axis imatrix checkpoint-retry orchestrator (D1-D12).

Resumes imatrix accumulation from the preserved 10-chunk checkpoint toward
windows 2..82, with:
  - per-window saves (--save-frequency 1 --output-frequency 1)
  - the watched-continuation-walk for the single-thread-spin pathology (D3):
    per-task utime sampling, 2-consecutive-sample declaration, explicit-PID
    kill, census of the latest valid save, relaunch skipping the in-progress
    window (seam recorded), 4-event cap
  - stop rules D5 (natural completion / walk cap / 14h outer bound / disk
    <20G / crash-relaunch cap) — every stop path PROCEEDS to quantize via
    imatrix_t2r_final.gguf + imatrix_resume_summary.json (honest partial
    outcome class; verdict scopes to measured coverage)
  - persistent state (state.json) + markers → survives orchestrator/session loss

Launched detached (wrapper sources oneAPI setvars); logs to t2r/imatrix_resume.log.
Stdlib only.
"""
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time

HOME = os.path.expanduser("~")
OUT = f"{HOME}/models/converter/t2r"
CONV = f"{HOME}/models/converter"
T2 = f"{HOME}/models/converter/t2"
BIN = os.environ.get("T2R_BIN", f"{HOME}/llama.cpp_stockpin/build-sycl/bin")  # T2R_BIN override: incident-fallback CPU-build toolchain (0570c9701 same tree/commit, GGML_SYCL=OFF config — deviation stamped)
CORPUS = f"{CONV}/imatrix_corpus.txt"
MODEL = f"{OUT}/full-q8.gguf"
CKPT = f"{T2}/imatrix_t2.gguf"
ROLL = f"{OUT}/imatrix_t2r.gguf"
FINAL = f"{OUT}/imatrix_t2r_final.gguf"
CENSUS = f"{OUT}/imatrix_census.py"
LOG = f"{OUT}/imatrix_resume.log"
STATE = f"{OUT}/state.json"
WATCHLOG = f"{OUT}/logs/watch_resume.log"
WALKDIR = f"{OUT}/walks"
CORPUS_SHA = "56f1b8cc088c771ccb4f099b75c344feb1012084c0583a8ae83624786edf2ff9"
CKPT_SHA = "4b11d51e8e5fdbfa2e382b0f939f7e01a64eee57adaa1705506637ea73598df9"

S_LEG0 = 12                 # D1: resume offset (first window after seam window 11)
WALK_CAP = 4                # D3
OUTER_BOUND_S = 14 * 3600   # D5c
DISK_MIN_G = 20             # D5d (GiB)
NOSAVE_MIN_S = 40 * 60      # D3: no save mtime change
GRACE_S = 10 * 60           # no spin declaration in a leg's first 10 min
KEEP_SAVES = 3              # D2: prune older .at_N (never the leg's load file)
CORPUS_TOKENS = 83 * 2048   # 169,984 (geometry re-verified at launch)
CLK = os.sysconf("SC_CLK_TCK") or 100
SIBLING_PAT = "[l]lama-server|[s]parse_fa|[k]nob_ab|[f]ep2|[w]4_|[c]c1plus|[n]inja|[l]lama-cli|[l]lama-perplexity"

def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

def log(msg):
    line = f"[{stamp()}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")

def dfree_gib():
    return shutil.disk_usage("/").free / 2**30

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

def census(path):
    """Run the census tool; return parsed JSON or None on parse failure."""
    tmp = f"{OUT}/.census_tmp.json"
    r = subprocess.run([sys.executable, CENSUS, path, "--json", tmp, "--quiet"],
                       capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        log(f"census FAIL rc={r.returncode} for {path}: {r.stderr.strip()[-200:]}")
        return None
    try:
        with open(tmp) as f:
            return json.load(f)
    except Exception as e:
        log(f"census JSON read fail for {path}: {e}")
        return None

def save_candidates():
    cands = []
    if os.path.exists(ROLL):
        cands.append(ROLL)
    for fn in sorted(os.listdir(OUT)):
        if fn.startswith("imatrix_t2r.gguf.at_"):
            cands.append(f"{OUT}/{fn}")
    return cands

def best_save():
    """(path, C, mtime) of the valid save with max C (ties → newer mtime).
    Excludes the final copy; a mid-write (corrupt) file fails census → skipped."""
    best = None
    for p in save_candidates():
        c = census(p)
        if c is None:
            log(f"best_save: {p} not census-parseable (mid-write?) — skipped")
            continue
        C = c["census"]["C_max_dense_count"]
        mt = os.path.getmtime(p)
        if best is None or C > best[1] or (C == best[1] and mt > best[2]):
            best = (p, C, mt)
    return best

def prune_saves(load_file):
    saves = sorted((f for f in os.listdir(OUT)
                    if f.startswith("imatrix_t2r.gguf.at_")),
                   key=lambda f: int(f.rsplit(".at_", 1)[1]))
    for f in saves[:-KEEP_SAVES]:
        p = f"{OUT}/{f}"
        try:
            if os.path.exists(load_file) and os.path.samefile(p, load_file):
                continue
            os.remove(p)
            log(f"pruned old save {f} (keep-latest-{KEEP_SAVES}, D2)")
        except OSError as e:
            log(f"prune fail {f}: {e}")

def task_utimes(pid):
    """{tid: utime_ticks}; utime = field 14 overall = index 11 after ') '."""
    out = {}
    tdir = f"/proc/{pid}/task"
    for tid in os.listdir(tdir):
        try:
            with open(f"{tdir}/{tid}/stat") as f:
                parts = f.read().rsplit(")", 1)[1].split()
            out[tid] = int(parts[11])
        except OSError:
            pass
    return out

class Attached:
    """Watch a non-child (orphan-reattach) process by PID: poll() -> 'running'|0|-1."""
    def __init__(self, pid, leglog):
        self.pid = pid
        self.leglog = leglog
    def poll(self):
        try:
            os.kill(self.pid, 0)
            return "running"
        except OSError:
            return -1   # death of a non-child: rc unknowable → crash path

def load_state():
    if os.path.exists(STATE):
        with open(STATE) as f:
            return json.load(f)
    return {"t0": None, "s_leg": S_LEG0, "load_file": CKPT, "c_leg_start": None,
            "walk_n": 0, "leg_n": 0, "relaunches": 0, "stall_relaunches": 0,
            "child_pid": None, "child_start": None, "legs": [], "mode": None,
            "done": False}

def save_state(st):
    tmp = STATE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, indent=1)
    os.replace(tmp, STATE)

def sibling_check(tag):
    r = subprocess.run(["bash", "-c", f"pgrep -af '{SIBLING_PAT}' | head -5"],
                       capture_output=True, text=True)
    hits = r.stdout.strip()
    log(f"sibling-check[{tag}]: {'ACTIVE ' + hits.replace(chr(10), ' | ') if hits else 'none (board clear)'}")

def write_summary(st, mode, reason, final_path, cens):
    C = cens["census"]["C_max_dense_count"] if cens else None
    blk40 = cens["census"]["blk40"] if cens else {}
    summary = {
        "stamp": stamp(), "mode": mode, "reason": reason,
        "final_file": final_path,
        "C_final_tokens": C,
        "coverage_pct_of_corpus": round(100.0 * C / CORPUS_TOKENS, 2) if C else None,
        "chunk_count_kv": cens["kv"].get("imatrix.chunk_count") if cens else None,
        "blk40": blk40,
        "type_file_decision": ("types_parity_t2fix.txt" if not blk40.get("any_routed")
                               else "types_parity.txt"),
        "type_file_rationale": ("blk.40 experts unrouted at measured coverage → Q2_K "
                                "imatrix-exempt override required (D10)"
                                if not blk40.get("any_routed") else
                                "blk.40 experts routed → full IQ2 family viable (D10)"),
        "legs": st["legs"], "walk_n": st["walk_n"],
        "skips": {"window_0": "not in checkpoint (attempt-1 sunk)",
                  "window_1": "reproducible spin pathology (merged-record scope)"},
    }
    with open(f"{OUT}/imatrix_resume_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    with open(f"{OUT}/types_decision.txt", "w") as f:
        f.write(summary["type_file_decision"] + "\n")
    log(f"SUMMARY mode={mode} reason={reason} C_final={C} "
        f"coverage={summary['coverage_pct_of_corpus']}% type_file={summary['type_file_decision']}")

def finish(st, mode, reason):
    """complete or stop-and-use-partial: select best save → FINAL, census, summary, marker."""
    best = best_save()
    if best is None:
        log("FATAL: no valid save found at finish")
        with open(f"{OUT}/imatrix_resume.fail", "w") as f:
            f.write("no-valid-save\n")
        return 2
    path, C, _ = best
    if path != FINAL:
        shutil.copy2(path, FINAL)
        log(f"final imatrix selected: {path} (C={C}) → copied to {FINAL}")
    cens = census(FINAL)
    write_summary(st, mode, reason, FINAL, cens)
    with open(f"{OUT}/imatrix_resume.done", "w") as f:
        f.write(f"{mode} C={C} {stamp()}\n")
    st["done"] = True
    save_state(st)
    log(f"imatrix_resume.done written (mode={mode}, C={C}, df={dfree_gib():.0f}G)")
    return 0

def launch_leg(st):
    st["leg_n"] += 1
    st["relaunches"] = 0
    leglog = f"{OUT}/leg{st['leg_n']}.log"
    cmd = [f"{BIN}/llama-imatrix",
           "-m", MODEL, "-f", CORPUS, "-o", ROLL,
           "--in-file", st["load_file"], "--chunk", str(st["s_leg"]),
           "--chunks", "-1", "-c", "2048", "-b", "512", "-ub", "256",
           "-t", "3", "-ngl", "0", "--no-ppl",
           "--save-frequency", "1", "--output-frequency", "1"]
    log(f"LEG {st['leg_n']} launch: --chunk {st['s_leg']} --in-file {st['load_file']} "
        f"df={dfree_gib():.0f}G")
    with open(leglog, "w") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    p.leglog = leglog  # uniform attribute for both Popen and Attached paths
    st["child_pid"] = p.pid
    st["child_start"] = time.time()
    st["legs"].append({"leg": st["leg_n"], "s_leg": st["s_leg"],
                       "load_file": st["load_file"], "c_leg_start": st["c_leg_start"],
                       "pid": p.pid, "launch_ts": stamp()})
    save_state(st)
    return p, leglog

def main():
    os.makedirs(f"{OUT}/logs", exist_ok=True)
    os.makedirs(WALKDIR, exist_ok=True)
    log(f"=== orchestrator start pid={os.getpid()} df={dfree_gib():.0f}G clk={CLK} ===")

    # ---- preflight (D1/D2/D11) ----
    for pth, want, tag in ((CORPUS, CORPUS_SHA, "corpus"), (CKPT, CKPT_SHA, "checkpoint")):
        if not os.path.exists(pth):
            log(f"FATAL: missing {tag} {pth}")
            return 2
        got = sha256(pth)
        if got != want:
            log(f"FATAL: {tag} sha mismatch {got}")
            return 2
        log(f"preflight {tag} sha OK ({want[:12]}…)")
    if not os.path.exists(MODEL):
        log("FATAL: missing re-converted model (convert stage first)")
        return 2
    if not os.path.exists(f"{OUT}/conv_full.done"):
        log("FATAL: conv_full.done marker missing")
        return 2
    st = load_state()
    if st.get("done"):
        log("already done (state) — nothing to do")
        return 0
    sibling_check("orchestrator-start")

    # ---- re-attach to a live orphan child, else fresh leg (D5e) ----
    p = None
    if st.get("child_pid"):
        pid = st["child_pid"]
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cl = f.read().decode(errors="replace")
            if "llama-imatrix" in cl:
                log(f"re-attaching to live child pid={pid} (leg {st['leg_n']}, "
                    f"--chunk {st['s_leg']})")
                p = Attached(pid, f"{OUT}/leg{st['leg_n']}.log")
        except OSError:
            log(f"child pid={st['child_pid']} gone — relaunch per D5e")
    if p is None:
        if st["c_leg_start"] is None:
            c = census(st["load_file"])
            if c is None:
                log("FATAL: census of load file failed")
                return 2
            st["c_leg_start"] = c["census"]["C_max_dense_count"]
            log(f"leg {st['leg_n']} load census: C_leg_start={st['c_leg_start']} "
                f"(file {st['load_file']})")
            save_state(st)
        sibling_check(f"leg{st['leg_n']}-launch")
        p, leglog = launch_leg(st)
        if st["t0"] is None:
            st["t0"] = time.time()
            save_state(st)

    leglog = getattr(p, "leglog", None) or f"{OUT}/leg{st['leg_n']}.log"
    prev_ut = None
    prev_ut_pid = None
    samples = []
    last_progress = time.time()
    last_log_size = os.path.getsize(leglog) if os.path.exists(leglog) else 0

    while True:
        now = time.time()
        rc = p.poll()
        if rc is not None and rc != "running":
            if rc == 0:
                log(f"child exited rc=0 (natural completion) — leg {st['leg_n']}")
                return finish(st, "complete", "natural completion rc=0")
            log(f"child exited rc={rc} — crash path (D5e)")
            best = best_save()
            # CRASH-LOOP GUARD (incident 2026-12-11: the inert relaunch counter let
            # a 32s/cycle arg-parse crash loop skip 19 windows): count consecutive
            # relaunches that make NO progress (no new save) AND die fast (<10 min
            # = crash-loop signature; spin-skips run ≥10 min and are not counted).
            # ≥3 → stop-and-use-partial (the honest outcome class).
            fast_noprog = (now - (st.get("child_start") or 0)) < 600 and \
                          best is not None and best[1] <= st["c_leg_start"]
            st["stall_relaunches"] = (st.get("stall_relaunches", 0) + 1) if fast_noprog else 0
            if st["stall_relaunches"] >= 3:
                return finish(st, "partial-stop",
                              f"crash-loop guard: {st['stall_relaunches']} consecutive fast no-progress relaunches")
            if st["relaunches"] < 2 and best is not None:
                st["relaunches"] += 1
                C1 = best[1]
                k = (C1 - st["c_leg_start"]) // 2048
                log(f"crash-relaunch {st['relaunches']}/2 from {best[0]} (C1={C1}, k={k})")
                st["s_leg"] = st["s_leg"] + k + 1
                st["load_file"] = best[0]
                st["c_leg_start"] = C1
                save_state(st)
                sibling_check(f"crash-relaunch{st['relaunches']}")
                p, leglog = launch_leg(st)
                prev_ut = prev_ut_pid = None
                samples = []
                last_progress = time.time()
                continue
            return finish(st, "partial-stop", f"crash rc={rc} relaunch-capped")

        # ---- stop rules (D5) ----
        if st["walk_n"] >= WALK_CAP:
            return finish(st, "partial-stop", f"walk-cap {WALK_CAP} reached")
        if st["t0"] and now - st["t0"] > OUTER_BOUND_S:
            return finish(st, "partial-stop", "outer-bound 14h")
        df = dfree_gib()
        if df < DISK_MIN_G:
            return finish(st, "partial-stop", f"disk {df:.0f}G < {DISK_MIN_G}G")

        # ---- resource watch sample (D6) ----
        swapfree = 0
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("SwapFree"):
                        swapfree = int(line.split()[1])
                        break
        except OSError:
            pass
        load1 = os.getloadavg()[0]
        rss = 0
        try:
            with open(f"/proc/{p.pid}/statm") as f:
                rss = int(f.read().split()[1]) * 4096 // 1024
        except OSError:
            pass
        saves = save_candidates()[1:]  # exclude ROLL for the age calc below? no:
        saves = [f"{OUT}/{f}" for f in os.listdir(OUT)
                 if f.startswith("imatrix_t2r.gguf.at_")]
        mts = [os.path.getmtime(s) for s in saves if os.path.exists(s)]
        if os.path.exists(ROLL):
            mts.append(os.path.getmtime(ROLL))
        newest_save_mt = max(mts) if mts else 0
        with open(WATCHLOG, "a") as f:
            f.write(f"[{stamp()}] df={df:.0f}G swapfree_kb={swapfree} load={load1:.2f} "
                    f"pid={p.pid} rss_kb={rss} saves={len(saves)} "
                    f"newest_save_age={now - newest_save_mt:.0f}s\n")

        # ---- progress tracking ----
        if newest_save_mt and newest_save_mt > last_progress:
            last_progress = newest_save_mt
            log("progress: save activity observed")
        lsize = os.path.getsize(leglog) if os.path.exists(leglog) else 0
        log_grew = lsize > last_log_size
        if log_grew:
            last_log_size = lsize

        # ---- spin detection (D3; interval-aware thresholds) ----
        in_grace = now - (st.get("child_start") or 0) < GRACE_S
        no_save_long = newest_save_mt == 0 or (now - newest_save_mt) >= NOSAVE_MIN_S
        no_log_long = (not log_grew) and (now - last_progress) >= NOSAVE_MIN_S
        ut = task_utimes(p.pid)
        candidate = False
        if ut and len(ut) >= 2 and no_save_long and no_log_long and not in_grace:
            if prev_ut is not None and prev_ut_pid == p.pid:
                common = [t for t in ut if t in prev_ut]
                if common:
                    interval = max(now - (st.get("_ut_ts") or now), 1)
                    deltas = {t: ut[t] - prev_ut[t] for t in common}
                    vals = sorted(deltas.values())
                    mx = vals[-1]
                    other_mx = vals[-2] if len(vals) >= 2 else 0
                    main_min = int(0.83 * interval * CLK)
                    other_max = max(1, int(0.033 * interval * CLK))
                    candidate = mx >= main_min and other_mx <= other_max
                    log(f"spin-sample: interval={interval:.0f}s max_delta={mx} "
                        f"other_max={other_mx} thresholds=({main_min},{other_max}) "
                        f"no_save={no_save_long} no_log={no_log_long} candidate={candidate}")
        prev_ut = ut
        prev_ut_pid = p.pid
        st["_ut_ts"] = now
        if candidate:
            samples.append(now)
            if len(samples) >= 2 and now - samples[-2] <= 240:
                # ---- DECLARE: walk ceremony (D3) ----
                st["walk_n"] += 1
                wn = st["walk_n"]
                log(f"WALK {wn} DECLARED at leg {st['leg_n']} s_leg={st['s_leg']}")
                try:
                    os.kill(p.pid, signal.SIGTERM)
                    time.sleep(10)
                    os.kill(p.pid, signal.SIGKILL)
                except OSError:
                    pass
                time.sleep(3)
                best = best_save()
                if best is None:
                    return finish(st, "partial-stop", f"walk {wn}: no valid save after kill")
                path, C1, _ = best
                k = (C1 - st["c_leg_start"]) // 2048
                spin_window = st["s_leg"] + k
                with open(f"{WALKDIR}/walk.{wn}.log", "w") as f:
                    f.write(f"walk {wn} declared {stamp()}\n"
                            f"leg={st['leg_n']} s_leg={st['s_leg']} pid={p.pid}\n"
                            f"C_leg_start={st['c_leg_start']} C1={C1} k={k}\n"
                            f"spin_window(in-progress, half-captured seam)={spin_window}\n"
                            f"save_used={path}\n"
                            f"last_thread_samples={prev_ut}\n"
                            f"next: --chunk {st['s_leg'] + k + 1} --in-file {path}\n")
                log(f"WALK {wn}: spin_window={spin_window} C1={C1} k={k} → relaunch "
                    f"--chunk {st['s_leg'] + k + 1} --in-file {path} (seam recorded)")
                st["s_leg"] = st["s_leg"] + k + 1
                st["load_file"] = path
                st["c_leg_start"] = C1
                prune_saves(path)
                save_state(st)
                samples = []
                prev_ut = prev_ut_pid = None
                sibling_check(f"walk{wn}-relaunch")
                p, leglog = launch_leg(st)
                last_progress = time.time()
                last_log_size = 0
                continue
        else:
            samples = []

        # ---- periodic prune (keep-latest-3, D2) ----
        if int(now) % 600 < 35:
            prune_saves(st["load_file"])

        time.sleep(30)

if __name__ == "__main__":
    sys.exit(main())
