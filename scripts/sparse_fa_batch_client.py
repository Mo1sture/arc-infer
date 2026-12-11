#!/usr/bin/env python3
"""sparse_fa_batch_client.py — N concurrent /completion clients for the
batch-serving sparse-FA campaign (results/sparse-fa-serving PLAN §1/§3).

Fires N simultaneous greedy completions against a live llama-server, stamps
per-request wall clocks, and emits:
  - <label>_slot<i>.json        per-slot server responses (curl -o)
  - <label>_summary.json         parsed summary: per-slot rates, aggregate
                                 t/s, union wall, concurrency ratio

concurrency_ratio = sum(per-request walls) / union_wall:
  ~= 1.0        => slots SERIALIZED (requests tile the wall)
  ~= N          => slots fully CONCURRENT (walls overlap)
Interpretation thresholds are applied by the verdict parser (PLAN §3).

Stdlib only (host python3). curl subprocess per slot (the record's proven
HTTP client — python-urllib 404'd against Gitea on this host; curl never did).
"""
import argparse
import hashlib
import json
import os
import subprocess
import threading
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="http://127.0.0.1:PORT/completion")
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--n", type=int, required=True, help="concurrency (slots)")
    ap.add_argument("--n-predict", type=int, default=128)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    prompt = open(args.prompt_file, errors="replace").read()
    body = {
        "prompt": prompt,
        "n_predict": args.n_predict,
        "temperature": 0,
        "seed": args.seed,
        "cache_prompt": False,   # measurement posture (SERVING.md §6.1)
        "return_tokens": True,
    }
    bodyf = os.path.join(args.out_dir, f"{args.label}_body.json")
    with open(bodyf, "w") as f:
        json.dump(body, f)

    results = [None] * args.n

    def run(i):
        out = os.path.join(args.out_dir, f"{args.label}_slot{i}.json")
        t0 = time.time()
        rc = subprocess.call(
            ["curl", "-s", "--max-time", str(args.timeout), args.url,
             "-H", "Content-Type: application/json", "-d", "@" + bodyf, "-o", out])
        t1 = time.time()
        results[i] = {"slot": i, "rc": rc, "t0": t0, "t1": t1, "out": out}

    ths = [threading.Thread(target=run, args=(i,)) for i in range(args.n)]
    wall0 = time.time()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    wall1 = time.time()

    rows = []
    for r in results:
        row = {"slot": r["slot"], "rc": r["rc"], "t0": round(r["t0"], 3),
               "t1": round(r["t1"], 3), "wall_s": round(r["t1"] - r["t0"], 2)}
        try:
            with open(r["out"]) as f:
                j = json.load(f)
            t = j.get("timings", {})
            toks = j.get("tokens")
            row.update({
                "prompt_n": t.get("prompt_n"),
                "predicted_n": t.get("predicted_n"),
                "predicted_per_second": t.get("predicted_per_second"),
                "tokens_sha": (hashlib.sha256(json.dumps(toks).encode()).hexdigest()[:16]
                               if toks else ""),
            })
        except Exception as e:  # noqa: BLE001
            row["error"] = str(e)
        rows.append(row)

    union_wall = wall1 - wall0
    sum_walls = sum(r["t1"] - r["t0"] for r in results)
    summary = {
        "label": args.label,
        "n": args.n,
        "n_predict": args.n_predict,
        "wall_s": round(union_wall, 2),
        "sum_walls_s": round(sum_walls, 2),
        "concurrency_ratio": round(sum_walls / union_wall, 3) if union_wall > 0 else 0,
        "agg_tps": round(sum((r.get("predicted_per_second") or 0) for r in rows), 3),
        "per_slot": rows,
    }
    with open(os.path.join(args.out_dir, f"{args.label}_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()