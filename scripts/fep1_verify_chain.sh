#!/usr/bin/env bash
# fep1_verify_chain.sh — F-EP1 post-build verification chain (engine-op
# verify_chain.sh pattern): waits for build-fep1.done RC=0, then runs
#   S1 post-patch op-level harness (dump + SYCL-vs-CPU cross-check)   [GATE]
#   S2 bitwise pre/post dump comparison (the v3 contract)             [GATE]
#   S3 filtered test-backend-ops suite, post-patch tree libs
#   S4 PPL spot-check vs the recorded reference (eval_harness.py, S6 pattern)
# Stage logs: ~/arc-infer-fep1/logs/{harness-post,bitwise-compare,
# tbo-post-filtered,ppl-post,ppl-compare}.log + ppl/*.json|md.
set -uo pipefail
ROOT="$HOME/arc-infer-fep1"
LOGD="$ROOT/logs"
TREED="$HOME/llama.cpp_mainline/build-sycl/bin"
stamp() { date -u +%FT%TZ; }

echo "chain start $(stamp); waiting for build-fep1.done (10s poll, 6h cap)"
for _ in $(seq 1 2160); do
  [ -f "$LOGD/build-fep1.done" ] && break
  sleep 10
done
RC="$(cat "$LOGD/build-fep1.done" 2>/dev/null || echo missing)"
if [ "$RC" != "0" ]; then echo "CHAIN ABORT: build RC=$RC at $(stamp)"; exit 1; fi
echo "build RC=0 detected at $(stamp); pin=$(git -C "$HOME/llama.cpp_mainline" describe --tags 2>/dev/null) head=$(git -C "$HOME/llama.cpp_mainline" rev-parse --short HEAD 2>/dev/null)"

# oneAPI setvars with the nounset guard
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

echo "=== S1 post harness start $(stamp)"
cd "$ROOT" || exit 1
./test_mmvq_iq2xxs --dump "$ROOT/dumps/post" > "$LOGD/harness-post.log" 2>&1
S1=$?
echo "S1 rc=$S1 at $(stamp)"
grep -a "inst=40\|VERDICT" "$LOGD/harness-post.log" | tail -4 || true
[ $S1 -ne 0 ] && { echo "CHAIN ABORT at S1"; exit 1; }

echo "=== S2 bitwise compare start $(stamp)"
python3 - "$ROOT" > "$LOGD/bitwise-compare.log" 2>&1 <<'PYEOF'
import sys, os, hashlib, glob
root = sys.argv[1]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
def key(n):  # strip the pre_/post_ run prefix
    return n.split("_", 1)[1]
prek  = {key(os.path.basename(p)): p for p in glob.glob(os.path.join(root, "dumps", "pre_*"))}
postk = {key(os.path.basename(p)): p for p in glob.glob(os.path.join(root, "dumps", "post_*"))}
common = set(prek) & set(postk)
mismatch = sorted(k for k in common if sha(prek[k]) != sha(postk[k]))
missing  = sorted(set(prek) - set(postk))
extra    = sorted(set(postk) - set(prek))
print(f"pre_files={len(prek)} post_files={len(postk)} common={len(common)}")
print(f"bitwise_mismatches={len(mismatch)} missing={len(missing)} extra={len(extra)}")
for k in mismatch[:12]: print("  MISMATCH", k)
for k in missing[:6]:   print("  MISSING", k)
ok = not mismatch and not missing and bool(common)
print(f"== bitwise pre/post gate: {'PASS' if ok else 'FAIL'} "
      "(sycl dumps: the v3 restructure is value-preserving => identical; "
      "cpu dumps: backend untouched => identical)")
sys.exit(0 if ok else 1)
PYEOF
S2=$?
echo "S2 rc=$S2 at $(stamp)"
tail -6 "$LOGD/bitwise-compare.log" || true
[ $S2 -ne 0 ] && { echo "CHAIN ABORT at S2"; exit 1; }

echo "=== S3 filtered suite start $(stamp)"
"$TREED/test-backend-ops" -o MUL_MAT_ID,MUL_MAT,ADD_ID > "$LOGD/tbo-post-filtered.log" 2>&1
S3=$?
echo "S3 rc=$S3 at $(stamp) (exit code; FAIL-line diff vs pre-filtered done offline)"

echo "=== S4 PPL start $(stamp)"
mkdir -p "$ROOT/ppl"
UD="$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
python3 "$HOME/arc-infer-engine-op/eval_harness.py" ppl \
  --bin "$TREED/llama-perplexity" --model "$UD" \
  --label "fep1-post-$(date -u +%Y%m%dT%H%M%SZ)" \
  --ctx 512 --batch 512 --chunks 2 --ngl 99 --fa off \
  --timeout 1800 --log "$LOGD/ppl-post-raw.log" \
  --out "$ROOT/ppl/ppl.json" --md "$ROOT/ppl/ppl.md" > "$LOGD/ppl-post.log" 2>&1
S4=$?
echo "S4 ppl rc=$S4 at $(stamp)"
REF="$HOME/arc-infer-engine-slice/records/ppl_sycl.json"
if [ -f "$REF" ]; then
  python3 "$HOME/arc-infer-engine-op/eval_harness.py" compare \
    --a "$ROOT/ppl/ppl.json" --b "$REF" \
    --out "$ROOT/ppl/ppl_compare.json" --md "$ROOT/ppl/ppl_compare.md" > "$LOGD/ppl-compare.log" 2>&1
  echo "S4 compare rc=$? at $(stamp)"
  cat "$ROOT/ppl/ppl_compare.md" 2>/dev/null | head -20 || true
fi
echo "CHAIN DONE $(stamp)"
