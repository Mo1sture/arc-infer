#!/usr/bin/env bash
# mtp_dv_wi2_apply_build.sh — WI-2 host driver: control snapshot (pre-patch
# state = the A-B-A control arm) -> apply fused kernel + dispatch branch ->
# reconfigure (CMake GLOB picks up mtp-dv.cpp) -> incremental build ->
# harness build. Detached (setsid nohup), done/rc marker at the end.
set -uo pipefail
W=$HOME/arc-infer-mtp-dv
mkdir -p "$W/wi2" "$W/control"
echo "=== WI-2 apply+build start $(date -u +%FT%TZ) ==="

# --- 1. control snapshot (BEFORE touching the tree) -------------------------
cd "$HOME/llama.cpp_mainline" || exit 9
{
    echo "captured $(date -u +%FT%TZ)"
    echo "git branch=$(git branch --show-current) head=$(git rev-parse HEAD)"
    git log --oneline -3
    git status --short | head -5
    uname -a
    echo "--- ldd resolution (the 1.1.1-vs-1.2.0 orphan-file trap footnote, results/kernel-fep1/) ---"
    ldd build-sycl/bin/llama-bench | grep -E "ggml-sycl|ggml-base"
    ldd build-sycl/bin/llama-server 2>/dev/null | grep -E "ggml-sycl" | head -2
} > "$W/control/stack.txt" 2>&1
for b in llama-bench llama-perplexity test-backend-ops llama-server; do
    cp -a "build-sycl/bin/$b" "$W/control/" 2>/dev/null && echo "snapshotted $b"
done
cp -a build-sycl/bin/libggml-sycl.so.1.2.0 build-sycl/bin/libggml-base.so.1.2.0 \
      build-sycl/bin/libggml-cpu.so.1.2.0 "$W/control/" 2>/dev/null
( cd "$W/control" && sha256sum llama-bench llama-perplexity test-backend-ops llama-server libggml-* > SHA256SUMS 2>&1 )
echo "control snapshot: $(ls "$W/control" | tr '\n' ' ')"

# --- 2. apply ---------------------------------------------------------------
git checkout -b feature/kernel-mtpdv 2>/dev/null || git checkout feature/kernel-mtpdv
cp "$W/mtp-dv.hpp" "$W/mtp-dv.cpp" ggml/src/ggml-sycl/
python3 - <<'PYEOF'
import re, sys
p = 'ggml/src/ggml-sycl/ggml-sycl.cpp'
src = open(p).read()
if 'mtp-dv.hpp' in src:
    print('dispatch already applied — skip')
    sys.exit(0)
anchor = '    GGML_ASSERT(!ggml_sycl_mul_mat_id_should_use_mmvq(dst));\n'
n = src.count(anchor)
if n != 1:
    print(f'FAIL: anchor count {n}'); sys.exit(1)
ins = anchor + '''
    // MTP fused draft-verify (Phase 2 kernel backlog item 3 / WI-2): the B>1
    // verify-batch fused batched expert-read — eligibility-gated (ne11==1
    // broadcast + 1 < ne12 <= 8 + IQ2_XXS/IQ2_XS + contiguous), zero host
    // syncs; falls through to the stock grouped/per-expert paths on any miss
    // or with GGML_SYCL_MTP_DV=0.
    if (ggml_sycl_mtp_dv_fused(ctx, src0, src1, ids, dst)) {
        return;
    }
'''
src = src.replace(anchor, ins)
inc_anchor = '#include "ggml-sycl/fused-gemm.hpp"\n'
if inc_anchor in src:
    src = src.replace(inc_anchor, inc_anchor + '#include "ggml-sycl/mtp-dv.hpp"\n', 1)
else:
    m = re.search(r'#include "ggml-sycl/common\.hpp"\n', src)
    if not m:
        print('FAIL: no include anchor'); sys.exit(1)
    src = src[:m.end()] + '#include "ggml-sycl/mtp-dv.hpp"\n' + src[m.end():]
open(p, 'w').write(src)
print('dispatch inserted; include added')
PYEOF
rc=$?
[ $rc -ne 0 ] && { echo "APPLY RC=$rc" | tee -a "$W/wi2/apply-build.log"; echo $rc > "$W/wi2/build.done"; exit $rc; }
git add ggml/src/ggml-sycl/mtp-dv.hpp ggml/src/ggml-sycl/mtp-dv.cpp ggml/src/ggml-sycl/ggml-sycl.cpp
git -c user.name=arc-infer -c user.email=arc-infer@local commit -q -m "ggml-sycl: MTP fused draft-verify kernel (WI-2) — fused batched expert-read for the B>1 verify batch inside mul_mat_id (eligibility-gated, zero host syncs, GGML_SYCL_MTP_DV=0 falls through)"
echo "host commit: $(git log --oneline -1)"

# --- 3. build (reconfigure for the GLOB; then incremental) ------------------
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
cmake -S . -B build-sycl > "$W/wi2/cmake-reconfigure.log" 2>&1
rc=$?
echo "reconfigure RC=$rc $(date -u +%FT%TZ)"
if [ $rc -ne 0 ]; then tail -20 "$W/wi2/cmake-reconfigure.log"; echo $rc > "$W/wi2/build.done"; exit $rc; fi
cmake --build build-sycl -j3 --target llama-bench llama-perplexity test-backend-ops llama-server 2>&1 | tail -30
rc=${PIPESTATUS[0]}
echo "build RC=$rc end=$(date -u +%FT%TZ)"
if [ $rc -ne 0 ]; then echo $rc > "$W/wi2/build.done"; exit $rc; fi

# --- 4. harness build -------------------------------------------------------
g++ -O2 -std=c++17 -I "$HOME/llama.cpp_mainline/ggml/include" \
    "$W/test_mtp_dv_fused.cpp" -o "$W/test_mtp_dv_fused" \
    -L "$HOME/llama.cpp_mainline/build-sycl/bin" \
    -lggml -lggml-base -lggml-cpu -lggml-sycl \
    -Wl,-rpath,"$HOME/llama.cpp_mainline/build-sycl/bin" 2>&1 | tail -20
hrc=${PIPESTATUS[0]}
echo "harness build RC=$hrc"
echo $((rc | hrc)) > "$W/wi2/build.done"
echo "=== WI-2 apply+build DONE $(date -u +%FT%TZ) rc=$((rc | hrc)) ==="
exit $((rc | hrc))