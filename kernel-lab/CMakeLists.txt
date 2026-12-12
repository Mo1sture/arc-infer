cmake_minimum_required(VERSION 3.20)
project(gemv_lab CXX)

# This lab builds with the Intel DPC++ compiler (icpx). Configure with:
#   cmake -S . -B build -DCMAKE_CXX_COMPILER=icpx
if(NOT CMAKE_CXX_COMPILER MATCHES "icpx")
  message(FATAL_ERROR
    "gemv_lab requires the Intel DPC++ compiler.\n"
    "Configure with: source /opt/intel/oneapi/setvars.sh && "
    "cmake -S . -B build -DCMAKE_CXX_COMPILER=icpx")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(gemv_bench src/gemv_bench.cpp)
target_compile_options(gemv_bench PRIVATE -fsycl -O3)
target_link_options(gemv_bench PRIVATE -fsycl)
target_compile_definitions(gemv_bench PRIVATE
  GEMV_COMPILER_VER="${CMAKE_CXX_COMPILER_VERSION}")

# Router-chain fusion prototype (kernel-fusion workstream, 2026-12-08):
# split-emul vs fused_2k vs fused_1wg on the production Qwen4 MoE router
# shape [2048x256] f32 + shexp [2048]. Correctness vs router_ref.h golden.
add_executable(router_fusion src/router_fusion.cpp)
target_compile_options(router_fusion PRIVATE -fsycl -O3)
target_link_options(router_fusion PRIVATE -fsycl)
target_compile_definitions(router_fusion PRIVATE
  RF_COMPILER_VER="${CMAKE_CXX_COMPILER_VERSION}")

# MTP fused draft-verify prototype (kernel-mtpdv-impl workstream, WI-1,
# 2026-12-09): fused batched expert-read kernel + wall-fix A/B matrix
# (kernel-lab/src/mtp_dv_fused.cpp; design results/mtp-draft-verify-design).
add_executable(mtp_dv_fused src/mtp_dv_fused.cpp)
target_compile_options(mtp_dv_fused PRIVATE -fsycl -O3)
target_link_options(mtp_dv_fused PRIVATE -fsycl)
target_compile_definitions(mtp_dv_fused PRIVATE
  MTPDV_COMPILER_VER="${CMAKE_CXX_COMPILER_VERSION}")

# Persistent-kernel prototype (stage-3 de-risk, 2026-12-12;
# docs/ARCHITECTURAL-RETHINK-20261212.md §5): routed-expert gather +
# router chain, per-call launch vs resident work-group-loop kernel with a
# device-side work queue. Pre-registered go/no-go: >= 1.5x same-window wall.
add_executable(persistent_proto src/persistent_proto.cpp)
target_compile_options(persistent_proto PRIVATE -fsycl -O3)
target_link_options(persistent_proto PRIVATE -fsycl)
target_compile_definitions(persistent_proto PRIVATE
  PP_COMPILER_VER="${CMAKE_CXX_COMPILER_VERSION}")