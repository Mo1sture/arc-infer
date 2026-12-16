#!/usr/bin/env bash
# batch_first_preflight.sh — lane C host preflight (post-reboot discipline).
# Records LIVE stack pins + powercap + device + sibling baseline BEFORE any
# measurement. Run on the host; output is the stack.txt provenance block.
set -uo pipefail
echo "=== DATE ==="; date -u +%FT%TZ
echo "=== KERNEL ==="; uname -a
echo "=== LIBZE ==="; dpkg-query -W -f='${Version}\n' libze1 libze-intel-gpu1 2>/dev/null
echo "=== ONEAPI ==="; ls -d /opt/intel/oneapi 2>/dev/null; ( . /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; echo "ONEAPI_ROOT=${ONEAPI:-?}" ) 2>/dev/null
echo "=== TREE ==="; cd "$HOME/llama.cpp_mainline" && git rev-parse --abbrev-ref HEAD && git rev-parse HEAD && (git describe --tags 2>/dev/null || true) && (git status --porcelain | head -3 || true)
echo "=== BUILD SHAS ==="
for f in build-sycl/bin/llama-server build-sycl/bin/llama-bench build-sycl/bin/libggml-sycl.so; do
  p="$HOME/llama.cpp_mainline/$f"
  [ -f "$p" ] && echo "$(sha256sum "$p" | cut -c1-16)  $f"
done
echo "=== MODEL ==="
M="$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
echo "sha16=$(sha256sum "$M" | cut -c1-16) bytes=$(stat -c %s "$M")"
echo "=== POWERCAP ==="
if ls /sys/class/powercap/ 2>/dev/null | grep -q intel; then
  cat /sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw 2>/dev/null || echo "rapl-dir-but-no-constraint"
else
  echo "NO_POWERCAP_NODE (host PL1 not guest-visible — record, do not change)"
fi
echo "=== DISK/MEM ==="; df -h / | tail -1; free -g | head -2
echo "=== DEVICE ==="
ls /sys/bus/pci/drivers/xe/ 2>/dev/null | grep -E '^0000' | head -1
( . /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; sycl-ls 2>/dev/null | grep -iE 'gpu|level0|opencl' | head -4 ) || true
echo "=== DMESG WEDGE COUNT ==="; (dmesg 2>/dev/null || sudo dmesg 2>/dev/null) | grep -ciE 'wedged|Timedout job' || true
echo "=== SIBLING BASELINE ==="
ps -eo pid,args --no-headers 2>/dev/null | grep -E '[l]lama-server|[l]lama-bench|[n]inja|[c]make --build|[q]uantize|[i]matrix|[r]un_convert|[k]nob_ab|[f]ep2|[s]parse_fa|[q]emu-aarch64|[w]ine64|[c]hunker|docker (exec|run|start)' | head -5 || echo "no sibling procs"
echo "=== LOADAVG ==="; cat /proc/loadavg
echo "=== PROBE (1) ==="; /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1
echo "=== PREFLIGHT DONE ==="