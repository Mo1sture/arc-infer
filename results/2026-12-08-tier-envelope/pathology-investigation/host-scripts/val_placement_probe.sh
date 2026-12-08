#!/usr/bin/env bash
# val_placement_probe.sh — diagnose VAL-APEX decode pathology (2-3 t/s).
# Starts the server with default placement (campaign-1 conditions), captures
# the loader placement report, samples VRAM node + majflt/minflt + RSS at 1 Hz
# across a timed 64-token generation, then kills everything.
set -uo pipefail
OUT=/tmp/val_probe; rm -rf "$OUT"; mkdir -p "$OUT"
BIN=$HOME/llama.cpp_mainline/build-sycl/bin
M=$HOME/models/Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3.gguf
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
echo "== drm mem nodes =="; ls /sys/class/drm/card1/device/ 2>/dev/null | grep -iE "mem|vram" || echo "(none)"
$BIN/llama-server -m "$M" --jinja -ngl 99 --ctx-size 2048 -fa on --host 127.0.0.1 --port 8099 -np 1 > "$OUT/server.log" 2>&1 &
SPID=$!
echo "server pid=$SPID"
ok=0
for i in $(seq 1 240); do
  curl -s http://127.0.0.1:8099/health 2>/dev/null | grep -qi ok && { ok=1; break; }
  kill -0 $SPID 2>/dev/null || { echo SERVER_DIED_EARLY; tail -25 "$OUT/server.log"; exit 1; }
  sleep 2
done
[ $ok = 1 ] || { echo "SERVER_NOT_READY_480S"; tail -15 "$OUT/server.log"; kill $SPID 2>/dev/null; exit 1; }
echo "== health ok after ~$((i*2))s =="
grep -inE "load_tensors|buffer size|offload|per_layer|lazy|mmap|cpu|sycl|vram|memory model|static range|compute buffer|ML \[" "$OUT/server.log" | head -50 > "$OUT/placement.txt"
echo "== placement lines =="; cat "$OUT/placement.txt"
VRAM_NODE=""; for c in /sys/class/drm/card1/device/mem_info_vram_used /sys/class/drm/card1/device/mem_info_va_used; do [ -r "$c" ] && { VRAM_NODE="$c"; break; }; done
echo "vram node: ${VRAM_NODE:-none}"
( for j in $(seq 1 120); do
    V=NA; [ -n "$VRAM_NODE" ] && V=$(cat "$VRAM_NODE" 2>/dev/null || echo NA)
    FM=$(awk '{print "majflt="$12" minflt="$10}' /proc/$SPID/stat 2>/dev/null || echo NA)
    RSS=$(awk '{printf "%.0fMB", $2*4/1024}' /proc/$SPID/statm 2>/dev/null || echo NA)
    echo "$(date +%s) vram=$V $FM rss=$RSS"
    sleep 1
  done ) > "$OUT/samples.txt" 2>&1 &
SAMP=$!
sleep 3
echo "== generation (n_predict 64) =="
T0=$(date +%s.%N)
curl -s http://127.0.0.1:8099/completion -d '{"prompt":"Count from one to twenty.","n_predict":64,"cache_prompt":false}' > "$OUT/gen.json"
T1=$(date +%s.%N)
python3 - "$OUT/gen.json" "$T0" "$T1" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    t = d.get("timings") or {}
    print("timings:", {k: (round(v,1) if isinstance(v,(int,float)) else v) for k,v in t.items()})
    pn, pms = t.get("prompt_n",0), t.get("prompt_ms",0) or 0
    dn, dms = t.get("predicted_n",0), t.get("predicted_ms",0) or 0
    if dn and dms: print(f"decode: {dn/dms*1000:.2f} t/s")
except Exception as e:
    print("gen parse fail:", e); print(open(sys.argv[1]).read()[:200])
print(f"wall: {float(sys.argv[3])-float(sys.argv[2]):.1f}s")
PY
sleep 2; kill $SAMP 2>/dev/null
echo "== samples during decode window =="; tail -50 "$OUT/samples.txt"
echo "== server.log tail =="; tail -8 "$OUT/server.log"
kill $SPID 2>/dev/null; wait $SPID 2>/dev/null
echo PROBE_DONE
