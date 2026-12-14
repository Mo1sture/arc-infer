#!/usr/bin/env bash
# kv_q4_gpu_wait.sh — wait for the B50 to come back after the Proxmox power
# cycle (the wedge survived the guest reboot: PCI config 0xFF / "unknown header
# type 7f"), verify with the ladder smoke + the DPAS census (-v, the mechanism
# proof this build), then run the remaining kv-q4 phases via resume2's
# skip-if-done logic (PPL32k x3, PPL140k x2, S425_1). States:
#   ppl-done.state = KV-Q4-PPL-DONE rc=N   (all PPL Final estimates present)
#                    KV-Q4-PPL-PARTIAL rc=N (resume2 ran, some PPL missing)
#   gpu-wait.state = gpu-wait-timeout (8h cap) | gpu-wait-smoke-fail
set -uo pipefail
OUT="$HOME/arc-infer-kv-q4/OUT-1"
BIN="$HOME/arc-infer-kv-q4/bin-snapshot"
MODEL="$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/progress.log"; }

# phase 1: wait for the device (card1 back = QEMU power cycle done); 8h cap
for i in $(seq 1 96); do
    if ls /sys/class/drm/ 2>/dev/null | grep -q card1; then
        log "GPU-WAIT: card1 back after $i polls — proceeding"
        break
    fi
    sleep 300
done
if ! ls /sys/class/drm/ 2>/dev/null | grep -q card1; then
    log "GPU-WAIT: 8h cap — device still absent, exit"
    echo "gpu-wait-timeout" > "$OUT/gpu-wait.state"; exit 2
fi

# phase 2: ladder smoke (q4_0 512/8; 3 attempts)
set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
cd "$HOME/arc-infer-kv-q4" || exit 3
export LD_LIBRARY_PATH="$BIN:${LD_LIBRARY_PATH:-}"
rc=1
for attempt in 1 2 3; do
    timeout 300 ./bin-snapshot/llama-bench -m "$MODEL" -r 1 -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -p 512 -n 8 > "$OUT/smoke_post_powercycle.log" 2>&1
    rc=$?
    log "GPU-WAIT: post-power-cycle smoke attempt $attempt rc=$rc"
    [ "$rc" = 0 ] && break
    sleep 60
done
if [ "$rc" != 0 ]; then
    log "GPU-WAIT: smoke failed 3x — device not recovered, exit"
    echo "gpu-wait-smoke-fail" > "$OUT/gpu-wait.state"; exit 3
fi

# phase 3: DPAS census on this build (-v + GGML_SYCL_MKL_FA_DEBUG=1)
for spec in "q4-512-v:q4_0:512" "f16-512-v:f16:512" "q4-32k-v:q4_0:32768"; do
    IFS=: read -r label tier p <<< "$spec"
    if [ "$tier" = f16 ]; then kv="-ctk f16 -ctv f16"; else kv="-ctk $tier -ctv $tier"; fi
    GGML_SYCL_MKL_FA_DEBUG=1 timeout 600 ./bin-snapshot/llama-bench -v -m "$MODEL" -r 1 -ngl 99 -fa 1 $kv -p "$p" -n 8 > "$OUT/smoke_$label.log" 2>&1
    crc=$?
    names="$(grep -oE '\[FA-DISP\] #[0-9]+ [A-Z]+' "$OUT/smoke_$label.log" 2>/dev/null | awk '{print $3}' | sort | uniq -c | tr '\n' ' ')"
    log "GPU-WAIT: census $label (tier=$tier -p $p): rc=$crc kernels: ${names:-NONE}"
done

# phase 4: remaining phases (resume2 skip-if-done: PPL32k x3, PPL140k x2, S425_1)
./kv_q4_resume2.sh >> resume2b.log 2>&1
rc2=$?
if grep -q "Final estimate" "$OUT/ppl32k-f16.log" 2>/dev/null && grep -q "Final estimate" "$OUT/ppl32k-q8_0.log" 2>/dev/null && grep -q "Final estimate" "$OUT/ppl32k-q4_0.log" 2>/dev/null && grep -q "Final estimate" "$OUT/ppl140k-f16.log" 2>/dev/null && grep -q "Final estimate" "$OUT/ppl140k-q4_0.log" 2>/dev/null; then
    echo "KV-Q4-PPL-DONE rc=$rc2" > "$OUT/ppl-done.state"
else
    echo "KV-Q4-PPL-PARTIAL rc=$rc2" > "$OUT/ppl-done.state"
fi
log "GPU-WAIT: resume2 rc=$rc2; ppl-done.state=$(cat "$OUT/ppl-done.state")"