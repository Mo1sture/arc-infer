#!/usr/bin/env bash
# role_probes.sh — single-role CPU-offload probes on VAL-APEX (pathology round 4).
# Logic: if a role's device path is pathological (> PCIe + split cost), moving
# JUST that role to CPU makes decode FASTER. Baseline band (same session, -p 0):
# ~1.1-1.3 t/s. Split overhead contaminates multi-op probes — directional only.
# ^output\.weight is the clean discriminator (1 op/token).
set -uo pipefail
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
BIN=$HOME/llama.cpp_mainline/build-sycl/bin
VAL=$HOME/models/Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3.gguf
probe() {
  local TAG="$1" OT="$2"
  local LOG=/tmp/roleprobe_$TAG.log
  echo "=== $TAG: -ot '$OT' ==="
  "$BIN/llama-bench" -m "$VAL" -r 1 -ngl 99 -fa 1 -p 0 -n 128 -ot "$OT" > "$LOG" 2>&1
  local rc=$?
  grep -E "tg128" "$LOG" | tail -1 || { echo "  FAILED rc=$rc"; tail -3 "$LOG"; }
}
probe out    '^output\.weight=CPU'
probe ssmout 'blk\.[0-9]+\.ssm_out\.weight=CPU'
probe attnqkv 'blk\.[0-9]+\.attn_[qkv]\.weight=CPU'
probe shexp  'blk\.[0-9]+\.ffn_(gate|up|down)_shexp\.weight=CPU'
probe hcup   'blk\.[0-9]+\.hc_(attn|ffn)_up\.weight=CPU'
echo ROLEPROBES_DONE
date -u +%FT%TZ
