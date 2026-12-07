# GPU wedge incident — 2026-12-07 (first campaign)

Vulkan ctx2k arm: pp2048 completed (681.66 ± 1.65 t/s — valid data point),
then tg512 wedged the xe device (~19:54 UTC): dmesg "Kernel-submitted job
timed out seqno=50002" -> GT0 reset -> "Xe has declared device wedged,
needs recovery". Downstream arms degraded in order: energy_tg_only hit a
device-memory map failure (1.07 GB buffer, ErrorMemoryMapFailed);
energy_pp_only got "No devices found" -> silent llvmpipe CPU fallback,
0.48 t/s for 69 min (INVALID — archived); MTP probe died with "can not
find preferred GPU platform" (no GPU enumerable).

Recovery: DRM device reset + PCI FLR were NOT sufficient (driver reported
"reset done" but no re-enumeration); xe unbind/bind of 0000:01:00.0
restored it (minor PCODE mailbox warning at rebind; energy counters kept
running).

Contributing factor: 9 Vulkan ICDs present on the host, unpinned loader
probing all of them (freedreno/radeon/nouveau/virtio noise).

Re-run hardening (PR #4): VK_ICD_FILENAMES pin to intel_icd.json, GPU
preflight fail-fast, ARM_TIMEOUT with wedge-abort, ctx2k arm scheduled last.
