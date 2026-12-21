#!/usr/bin/env python3
# prefill probe battery: unique-prefix COLD prompts (cache-busted), shapes ~4K/32K/96K tokens
import json, random, string, time, urllib.request, urllib.error, subprocess, sys, os
LABEL = sys.argv[1] if len(sys.argv) > 1 else "unk"
D = os.path.expanduser("~/arc-infer-serving/prefill-tuning-20261221")
TEXT = os.path.join(D, "probe-text.txt")
LOG = os.path.expanduser("~/.inferzero/logs/server.log")
OUT = os.path.join(D, "probe-results.tsv")

def uniq(n=160):
    return "zq" + "".join(random.choices(string.hexdigits.lower(), k=n)) + " "

def body(nb):
    with open(TEXT) as f:
        f.seek(50000)
        return f.read(nb)

def loglines(k=4):
    r = subprocess.run(["tail", "-60", LOG], capture_output=True, text=True)
    ls = [l for l in r.stdout.splitlines() if ("tok" in l and ("t/s" in l or "prompt" in l))]
    return ls[-k:]

def post(url, payload_obj, tag):
    data = json.dumps(payload_obj).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=1500))
    return time.time() - t0, r

def one(shape_kb, it, maxtok=8):
    p = uniq() + body(shape_kb * 1024)
    try:
        wall, r = post("http://127.0.0.1:8080/v1/completions",
                       {"prompt": p, "max_tokens": maxtok, "temperature": 0}, "cc")
        print(f"{LABEL}\t{shape_kb}K\tit{it}\twall={wall:.1f}\tusage={json.dumps(r.get('usage', {}))}", flush=True)
    except urllib.error.HTTPError as e:
        if e.code in (400, 404, 405, 422):
            try:
                wall, r = post("http://127.0.0.1:8080/v1/chat/completions",
                               {"messages": [{"role": "user", "content": p}],
                                "max_tokens": maxtok, "temperature": 0}, "chat")
                print(f"{LABEL}\t{shape_kb}K\tit{it}(chat)\twall={wall:.1f}\tusage={json.dumps(r.get('usage', {}))}", flush=True)
            except Exception as e2:
                print(f"{LABEL}\t{shape_kb}K\tit{it}(chat)\tERROR {e2}", flush=True)
        else:
            print(f"{LABEL}\t{shape_kb}K\tit{it}\tERROR http {e.code}", flush=True)
    except Exception as e:
        print(f"{LABEL}\t{shape_kb}K\tit{it}\tERROR {e}", flush=True)
    time.sleep(1)
    for l in loglines(3):
        print(f"  LOG| {l}", flush=True)

print(f"MARK-BEGIN {LABEL} {time.time()}", flush=True)
for it in (0, 1):
    one(14, it)          # ~4K tokens
one(112, 0)              # ~32K tokens
one(336, 0, maxtok=64)   # ~96K tokens (+64 gen for a tg read)
print(f"MARK-END {LABEL} {time.time()}", flush=True)
with open(OUT, "a") as f:
    f.write(f"# battery {LABEL} done {time.time()}\n")
