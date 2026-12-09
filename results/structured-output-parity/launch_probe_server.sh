#!/usr/bin/env bash
# bounded structured-output parity probe server: UD model, MTP OFF (no --spec-type)
set -u
OUT=$HOME/arc-infer-probe-20261209
BIN=$HOME/llama.cpp_stockpin/build-sycl/bin
mkdir -p "$OUT"
{
  echo "launch_utc=$(date -u +%FT%TZ)"
  echo "host_load=$(cut -d' ' -f1-3 /proc/loadavg)"
  echo "git=$(git -C $HOME/llama.cpp_stockpin describe --tags 2>/dev/null || git -C $HOME/llama.cpp_stockpin rev-parse --short HEAD)"
} > "$OUT/launch_stamp.txt"
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
cd "$BIN" || exit 1
setsid nohup ./llama-server \
  -m "$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf" \
  -ngl 99 -ot per_layer_token_embd=CPU \
  --ctx-size 8192 -fa on --cache-type-k f16 --cache-type-v f16 \
  -np 1 -b 2048 -ub 512 \
  --jinja --temp 0 --seed 1234 \
  --host 127.0.0.1 --port 8099 \
  > "$OUT/server.log" 2>&1 < /dev/null &
echo $! > "$OUT/server.pid"
echo "launched pid=$(cat $OUT/server.pid)"
