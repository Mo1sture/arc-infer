#!/usr/bin/env bash
# build_vulkan.sh — configure + build the llama.cpp Vulkan backend on the B50
# host (same source tree as the SYCL build, separate build dir). nice/ionice'd
# so it can overlap with non-measurement work; run BEFORE Vulkan benchmark arms.
# Host prerequisites (verified present 2026-12-07): libvulkan-dev, mesa-vulkan-
# drivers 26.2.4 (B50 enumerates as discrete GPU under xe), glslc, cmake, ninja.
set -euo pipefail
SRC="${SRC:-$HOME/llama.cpp_mainline}"
NICE="${NICE:-5}"; JOBS="${JOBS:-3}"
cd "$SRC"
if [ ! -d build-vulkan ]; then
  nice -n "$NICE" ionice -c2 cmake -B build-vulkan -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
fi
nice -n "$NICE" ionice -c2 cmake --build build-vulkan -j"$JOBS" --target llama-bench llama-server
echo "VULKAN_BUILD_DONE"
