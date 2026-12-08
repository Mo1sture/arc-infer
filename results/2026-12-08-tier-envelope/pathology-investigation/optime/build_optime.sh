#!/bin/bash
# Build llama-bench with the GGML_SYCL_OPTIME patch in a SEPARATE dir
# (build-optime) replicating build-sycl's CMakeCache flags, stock build preserved.
set -x
cd ~/llama.cpp_mainline
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u

# Extract -D flags from the stock CMakeCache: compilers, build type, all GGML_*/LLAMA_*/DPCPP_*/SYCL_* entries (skip *_FOUND results)
FLAGS=$(python3 - <<'PYEOF'
import re
keep = ("GGML_", "LLAMA_", "DPCPP_", "SYCL_")
out = []
for line in open("~/llama.cpp_mainline/build-sycl/CMakeCache.txt"):
    line = line.strip()
    if not line or line.startswith("//") or line.startswith("#"):
        continue
    m = re.match(r"^([A-Za-z0-9_]+):(BOOL|STRING|FILEPATH|PATH|UNINITIALIZED|INT|INTEGER|INTERNAL)=(.*)$", line)
    if not m:
        continue
    k, t, v = m.groups()
    if k in ("CMAKE_C_COMPILER", "CMAKE_CXX_COMPILER", "CMAKE_BUILD_TYPE"):
        out.append("-D%s=%s" % (k, v))
    elif k.startswith(keep) and not k.endswith("_FOUND"):
        out.append("-D%s=%s" % (k, v))
print(" ".join(out))
PYEOF
)
echo "EXTRACTED_FLAGS=$FLAGS"

# incremental: keep partial build (rm -rf build-optime)
cmake -B build-optime -S . $FLAGS
CFG_RC=$?
echo "CONFIGURE_RC=$CFG_RC"
if [ $CFG_RC -ne 0 ]; then
    touch ~/kernel-lab/optime/BUILD_DONE
    exit $CFG_RC
fi

cmake --build build-optime --target llama-bench -j3
BUILD_RC=$?
echo "BUILD_RC=$BUILD_RC"
ls -la build-optime/bin/llama-bench 2>/dev/null
# Preserve stock binary as extra insurance (stock dir itself stays untouched)
cp -n build-sycl/bin/llama-bench ~/kernel-lab/optime/llama-bench-stock-b12992 2>/dev/null
touch ~/kernel-lab/optime/BUILD_DONE
exit $BUILD_RC
