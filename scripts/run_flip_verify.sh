#!/bin/bash
# run_flip_verify.sh — parent-side driver: apply the GGML_SYCL_SPARSE_FA master
# default flip (user-ratified 2026-12-12), rebuild, run the zero-config behavior
# check. Stamps everything under ~/arc-infer-w4-master-flip/. Precedent: #84
# (T-knob flip, pre-flip/ + flip.diff) + #89 (behavior verification).
set -uo pipefail
W="$HOME/arc-infer-w4-master-flip"
TREE="$HOME/llama.cpp_mainline"
SRC="$TREE/ggml/src/ggml-sycl"
mkdir -p "$W/pre-master-flip"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$W/driver.log"; }

log "STAGE 1: snapshot pre-flip state"
cp "$SRC/ggml-sycl.cpp" "$SRC/fattn-sparse.cpp" "$W/pre-master-flip/"
sha256sum "$SRC/ggml-sycl.cpp" | tee "$W/pre-master-flip/ggml-sycl.cpp.sha"
git -C "$TREE" rev-parse --short HEAD > "$W/tree_head.txt"
git -C "$TREE" branch --show-current >> "$W/tree_head.txt"
git -C "$TREE" status --short >> "$W/tree_head.txt"

log "STAGE 2: apply the 2-line master flip (static-init :163 + env-fallback :502)"
python3 - <<'PY' || { log "FLIP-FAIL"; exit 1; }
p = '~/llama.cpp_mainline/ggml/src/ggml-sycl/ggml-sycl.cpp'
s = open(p).read()
old1 = 'int g_ggml_sycl_enable_sparse_fa = 0;'
new1 = 'int g_ggml_sycl_enable_sparse_fa = 1;  // W4-master: GGML_SYCL_SPARSE_FA master enable; default ON (user-ratified 2026-12-12 steering session, zero-config default-on; behavior verified #89 ADOPT-VERIFIED 7/7)'
assert s.count(old1) == 1, f'old1 count={s.count(old1)}'
s = s.replace(old1, new1)
old2 = 'g_ggml_sycl_enable_sparse_fa = ggml_sycl_get_env("GGML_SYCL_SPARSE_FA", 0);'
new2 = 'g_ggml_sycl_enable_sparse_fa = ggml_sycl_get_env("GGML_SYCL_SPARSE_FA", 1);'
assert s.count(old2) == 1, f'old2 count={s.count(old2)}'
s = s.replace(old2, new2)
open(p, 'w').write(s)
print('FLIP-APPLIED: 2 lines (static-init default 0->1 + env-fallback default 0->1)')
PY
FLIP_RC=$?
log "FLIP_RC=$FLIP_RC"

log "STAGE 3: delta diff vs pre-flip snapshot"
diff -u "$W/pre-master-flip/ggml-sycl.cpp" "$SRC/ggml-sycl.cpp" > "$W/master_flip.delta.diff"
log "DIFF_RC=$? (1 = differences present, expected)"

log "STAGE 4: incremental rebuild (llama-server + llama-bench)"
sha256sum "$TREE/build-sycl/bin/llama-server" "$TREE/build-sycl/bin/llama-bench" "$TREE/build-sycl/bin/libggml-sycl.so" > "$W/pre_build_shas.txt" 2>/dev/null
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
TMPDIR="$HOME/build-tmp" cmake --build "$TREE/build-sycl" -j3 --target llama-server llama-bench > "$W/build.log" 2>&1
BUILD_RC=$?
log "BUILD_RC=$BUILD_RC"
if [ "$BUILD_RC" != 0 ]; then tail -25 "$W/build.log" | tee -a "$W/driver.log"; echo "BUILD=$BUILD_RC" > "$W/done.rc"; exit "$BUILD_RC"; fi
sha256sum "$TREE/build-sycl/bin/llama-server" "$TREE/build-sycl/bin/llama-bench" "$TREE/build-sycl/bin/libggml-sycl.so" > "$W/post_build_shas.txt" 2>/dev/null
{ echo "knob_strings_lib=$(strings "$TREE/build-sycl/bin/libggml-sycl.so" 2>/dev/null | grep -c 'GGML_SYCL_SPARSE_FA')"
  echo "knob_strings_exe=$(strings "$TREE/build-sycl/bin/llama-server" 2>/dev/null | grep -c 'GGML_SYCL_SPARSE_FA')"; } | tee "$W/knob_census.txt"

log "STAGE 5: zero-config behavior verification (P0 + Z1 fires + Z2 silent)"
OUT="$W/verify" bash "$W/w4_master_flip_verify.sh" > "$W/verify.log" 2>&1
VERIFY_RC=$?
log "VERIFY_RC=$VERIFY_RC"
echo "flip=$FLIP_RC build=$BUILD_RC verify=$VERIFY_RC" > "$W/done.rc"
log "FLIP_VERIFY_DONE flip=$FLIP_RC build=$BUILD_RC verify=$VERIFY_RC"
