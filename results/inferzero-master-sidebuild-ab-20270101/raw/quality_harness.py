#!/usr/bin/env python3
import json, sys, time, urllib.request
label, outpath = sys.argv[1], sys.argv[2]
prompts = json.load(open(__file__.replace("quality_harness.py", "quality-prompts.json")))
rows = []
for p in prompts:
    body = json.dumps({"messages": [{"role": "user", "content": p["content"]}],
                       "temperature": 0, "max_tokens": p["max_tokens"], "stream": False}).encode()
    req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); status = None; content = None; usage = None; err = None
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            status = r.status
            d = json.loads(r.read())
            content = d["choices"][0]["message"]["content"]
            usage = d.get("usage")
    except Exception as e:
        err = str(e)
    rows.append({"id": p["id"], "label": label, "status": status,
                 "elapsed": round(time.time() - t0, 2), "content": content,
                 "usage": usage, "error": err})
    print(f"{label} {p['id']} status={status} elapsed={rows[-1]['elapsed']} "
          f"len={len(content) if content else 0} err={err}", flush=True)
with open(outpath, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"wrote {len(rows)} rows -> {outpath}")
