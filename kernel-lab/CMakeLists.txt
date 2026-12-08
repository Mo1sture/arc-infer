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