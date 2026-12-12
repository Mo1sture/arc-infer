# Host-side tuning recommendations — KVM host (Proxmox VE)

2026-12-12, probe-grounded from inside the guest. The user's lever (option 2 of
the 2026-12-12 steering menu): governor/clock/quota/core-pin on the KVM host —
the demonstrated lever on this dispatch-bound machine and the way to stabilize
the oscillating measurement windows. Agent runs the probe verification from the
guest side after each host change.

## Why (the recorded regime)

- The decode loop is ~1,900 GPU dispatches/token — on scarce vCPUs the HOST
  dispatch loop is the bottleneck (bad-window fingerprint: decode >> prefill
  depression, tg128 ~18% of healthy vs pp512 ~60%).
- The 2026-12-11 01:3xZ restructure (3 of 4 host cores affinity-pinned
  exclusively to this VM, 1 core to the other VM) lifted quiet-arm rates above
  the old machine-best but DEGRADED quiet persistence: windows oscillate around
  the 6.2s probe boundary, campaigns acquire QUIET then decay to MARGINAL
  (6.4-7.5s) within minutes.
- The 6.5-8.5s "idle floor" was NEIGHBOR-VM tax (suspendable; the 05:35Z
  suspension produced genuine quiet, and the 2026-12-12 08:36Z W4-ext campaign
  acquired a real quiet window 5.26-5.71s).
- Acceptance criterion (the recorded discipline): not a better average —
  PERSISTENCE. Goal = a window that holds >=30 min without decaying to MARGINAL.

## Grounding probes (2026-12-12 ~14:2xZ, guest-side battery)

- steal (vmstat st) = 0 across samples -> neighbor VM still suspended
- load 0.18, both lanes in light phases; GPU 11W pkg at idle (70W slot power —
  headroom is not the constraint)
- sha256-1GB probes 5.98 / 5.83 / 6.31s — straddling the 6.2 boundary (the
  oscillation regime is still visible with the host idle; secured quiet windows
  measured 5.26-5.71)
- no cpufreq driver in the guest -> frequency is entirely host-controlled
- no memory pressure (8.5G available, zero swap I/O); THP = madvise (default)

## The list (prioritized: expected effect on the dispatch-bound regime x cheapness; ONE change at a time)

### 1. KVM halt polling — `kvm.halt_poll_ns` (trivial, runtime, do first)

Each token = ~1,900 halt->wake cycles; halt polling keeps a halted vCPU briefly
spinning instead of exiting to the host scheduler — directly targets the
dispatch loop. Proxmox notes: the sysfs path is standard on any KVM/Proxmox VE
host; the runtime echo is EPHEMERAL — persist across boots with
`/etc/modprobe.d/kvm.conf`:

    options kvm halt_poll_ns=150000

(check the current value first: `cat /sys/module/kvm/parameters/halt_poll_ns` —
do not assume the default; also glance at `halt_poll_grow`/`halt_poll_shrink`
adaptive knobs). **OBSERVED 2026-12-12 (user, host shell): 200000** — already
within/at the top of the suggested 150-250us band (distro default or prior
config; either way NO raise needed — item 1 = verify-only). Remaining
halt-polling check: the grow/shrink adaptive knobs (`ls /sys/module/kvm/parameters/ | grep halt`);
**OBSERVED 2026-12-12 (user, host shell): grow=0 (disabled), shrink=2** — stock
adaptive behavior: effective poll starts at 200000, never grows, halves on each
ineffective (timed-out) poll; under the dispatch loop's short-wake pattern it
should stay near the static value (wakes caught during polling -> no shrink).
Optional stability experiment if oscillation persists after item 2:
`halt_poll_ns_shrink=0` (poll pinned at 200000 for the whole window; free while
the neighbor is suspended, slightly more host cycles wasted on long halts).
optional isolation experiment = 0 vs 200000 same-window A/B (low priority —
costs a measurement window). Runtime test if ever needed:
`echo 150000 > /sys/module/kvm/parameters/halt_poll_ns` (try 150000-250000).
Host-wide effect: all VMs on the box see it (guest
benefits; neighbor when resumed gets slightly more polling spin — usually
neutral-to-positive). Trade-off: spun cycles are wasted host CPU — free while
the neighbor is suspended. **Item 1 closed 2026-12-12 (verify-only, 200000 in
band); move to item 2.**

### 2. Host governor -> performance + sustained power-limit check (trivial-medium; the persistence lever)

N100 is a 6W-TDP part; sustained all-core decode can exceed PL1 -> frequency
oscillation = the "acquires QUIET then decays within minutes" fingerprint. On
the Proxmox host (Debian): `cpupower frequency-info` (package linux-cpupower),
set governor `performance` (`cpupower frequency-set -g performance` or the
sysfs scaling_governor), check `energy_performance_preference` = performance,
and if the board BIOS/cooling allows raise sustained PL1 (e.g. 8-10W).
Expected: frequency stability under sustained load -> windows HOLD.
**OBSERVED 2026-12-12 (user, host shell): governor = performance ALREADY,
intel_pstate active, hardware limits 700MHz-3.40GHz, boost supported+active,
CPU frequency 2.80 GHz asserted (single snapshot, not diagnostic) — governor
check CLEAN, nothing to change.** Remaining item-2 check = BIOS PL1 under
SUSTAINED load: run the guest-side probe battery while watching host per-core
MHz (`watch -n1 'grep MHz /proc/cpuinfo'` — host MHz is real, unlike the
frozen guest vCPU artifact); MHz decay during probes = power-limited (BIOS
check next); MHz holds = look at IRQ/affinity/quota instead. cgroup state:
VM 105 scope = /sys/fs/cgroup/qemu.slice/105.scope — verification pending
(cpu.max/cpu.weight/cpuset.cpus + parent qemu.slice/cpu.max + `qm config 105`
affinity/cpuunits/cores).

**POWER FIX detail (2026-12-12, public documentation).** Board = ASRock N100M
(docs/HOST.md, user-identified). Mechanism: PL1 (Long Duration Power Limit) =
the sustained package-power budget; when sustained load exceeds it the CPU
ratio is lowered "after a period of time" (ASRock's exact words) — that period
= TAU (Long Duration Maintained). The recorded oscillation fingerprint (acquires
QUIET, decays to MARGINAL within minutes) is the burst-then-throttle signature
on a 6W-spec part. Intel public spec: N100 TDP 6W, base 800MHz, turbo 3.4GHz
single-core; all-core turbo ratios 29x = ~2.9GHz (HWiNFO). ASRock factory
unlock on the sibling N100DC-ITX: PL1 ≈ 10W / PL2 15-25W (bgreview/HKEPC);
elefacts forum: N100M PL1 "likely 10W" (ASRock-team estimate, unconfirmed).
BIOS route (ASRock "Intel N100 Series — Software/BIOS Setup Guide" §3.3):
**OC Tweaker → CPU Configuration → Long Duration Power Limit (PL1) / Long
Duration Maintained (TAU) / Short Duration Power Limit (PL2)**; also Boot
Performance Mode → Turbo Performance. Caveat: the N100DC-ITX owner (kodinerds)
reported PL1/PL2 NOT adjustable on his BIOS version (TAU only) — check whether
the fields are writable on our N100M's BIOS version; if locked, use the Linux
route. Linux route (Proxmox host, no BIOS edit; powercap-utils):
`powercap-info -p intel-rapl` → read Constraint 0 (long_term) power_limit_uw +
time_window; if writable: `powercap-set -p intel-rapl -z 0 -c 0 -l 12000000`
(12W — rovingclimber's Proxmox-verified value: sustained freq 1.2→2.9GHz, 7z
2600→11000 MIPS) + persist via crontab `@reboot /usr/bin/powercap-set -p
intel-rapl -z 0 -c 0 -l 12000000`. wiedehopf's N100 testing: 15W = "a pretty
reasonable number... the default for most N100 mini PCs" (his table: 10W→15W
≈ +44% stockfish multi; don't go below 14W for efficiency). THERMAL CAVEAT:
passive cooling handled sustained 10W on the N100DC-ITX (81°C heatsink / 95°C
max core over 30-min Cinebench — elefacts); check chassis airflow before 12-15W.
VERIFICATION: host MHz watch under sustained 3-core load (decay = PL1 throttle
confirmed) → apply fix → `powercap-info` shows the new limit + MHz holds →
guest probe battery QUIET-holds (the running watch). Container note: raising
PL1 also mitigates the core-0 shared-budget effect on the trio's frequency.
**APPLIED 2026-12-12 (user, host): `powercap-set -p intel-rapl -z 0 -c 0 -l 12000000` SUCCEEDED — PL1 now 12W (powercap-info confirms power_limit_uw 12000000); the long_term constraint IS writable (no BIOS lock — the kodinerds locked-PL1 case does not apply to this N100M/BIOS version). Observed baseline: PL1 10W / TAU 27.98s / PL2 25W / peak 78W, core zone disabled. PERSIST: crontab `@reboot /usr/bin/powercap-set -p intel-rapl -z 0 -c 0 -l 12000000` (rovingclimber pattern) or a systemd oneshot (consistent with irq-pin.service). THERMAL WATCH: 12W exceeds the sibling board's passive-cooled 10W comfort (81-95°C over 30-min Cinebench) — monitor temps under sustained load; fall back to 10-11W or add airflow if thermal-limited. The 10W+28s-TAU pair was the burst-then-throttle signature matching the recorded oscillation fingerprint; 12W should make the 12-consecutive-QUIET bar reachable. If oscillation persists at 12W: 15W bump (wiedehopf "reasonable default") or the managed-NVMe-queue lever. Clean-read watcher re-arms after the host module compile completes.**

**BIOS UPDATE (2026-12-12, user): PL1=12W + TAU=128s set in the BIOS (OC Tweaker → CPU Configuration → Long Duration Power Limit / Long Duration Maintained) — powercap-info confirms power_limit_uw 12000000 + time_window_us 127926272 (128s). This is BIOS-PERSISTENT (survives reboot — supersedes the runtime powercap-set + crontab/service persistence, which are now redundant but harmless). The TAU bump 28s→128s is a further improvement: a longer window = more sustained power before throttling (the 10W+28s burst-then-throttle combo is fully gone; now 12W+128s = much more sustained). The fan (user-added to the CPU cooler) adds thermal headroom. The core + uncore zones remain disabled (the uncore zone appeared after the BIOS change but is disabled — no action needed). This is the final power state: 12W/128s, BIOS-persistent, fan-cooled. The 12-consecutive-QUIET bar should now be reachable (the oscillation fingerprint is addressed at both the power-budget and thermal levels).**

**15W RUNTIME UPDATE (2026-12-12, user): PL1 raised to 15W at runtime (`powercap-set -p intel-rapl -z 0 -c 0 -l 15000000`) — the efficient sweet spot (wiedehopf: 14-15W is the efficient range for the N100, +44% multi vs 10W). The runtime set is NON-PERSISTENT (reverts to the 12W BIOS value on reboot) — set the BIOS to 15W at the next reboot for persistence (the 128s TAU stays). Fan handles the thermals — watch thermal_zone0 under sustained load; back off to 12-13W if >90°C. The clean-read watch continues at 15W (probes were holding QUIET at 12W; the extra headroom should keep them quiet or improve).**

### 3. cgroup quota verify (trivial, check-only)

Confirm the VM's cgroup has no `cpu.max` below 3 cores (the real>>user throttle
signature was the 806MHz-cap era; the 01:3xZ restructure probably cleared it —
verify, don't assume). Proxmox 8+ = cgroup v2 unified: find the VM's scope via
`cat /proc/$(pgrep -f "kvm.*<vmid>")/cgroup`, then read that scope's `cpu.max`
and `cpu.weight`. Also note `cpu.weight` (Proxmox VM config `cpuunits`) for
this VM vs the neighbor for when the neighbor resumes.
**OBSERVED 2026-12-12 (user, host shell): CLEAN — VM 105 scope cpu.max =
"max 100000" (no quota), parent qemu.slice cpu.max = "max 100000", cpu.weight
= 100 (default), cpuset.cpus empty (pinning via qm affinity, not cpuset),
`qm config 105`: affinity 1,2,3 / cores 3 / sockets 1 — the 01:3xZ layout
confirmed (cores 1-3 exclusive to this VM; core 0 shared for host/neighbor/
media-server). No change needed. Confirm the neighbor's affinity/weight when
it resumes (it should sit on core 0 + low cpuunits).**

### 4. IRQ affinity + vCPU-thread pinning (medium; real lever on a 4-core box)

Move host IRQs (NIC/NVMe/passthrough MSI) off the 3 pinned cores
(`/proc/irq/*/smp_affinity`, or irqbalance if running — keep host housekeeping
on the shared core). Pin the vCPU threads with the Proxmox-native persistent
form: VM config `affinity` (`qm set <vmid> --affinity 0-2`) instead of raw
`taskset` — survives reboots, per-VM. Expected: fewer dispatch-loop interruptions
from host housekeeping + no vCPU migration across cores (cache/TLB locality).
**STATUS 2026-12-12: vCPU pinning DONE — `qm config 105` affinity 1,2,3
(Proxmox-native, persistent; the doc example "0-2" is superseded by the actual
layout: cores 1-3 exclusive to this VM, core 0 shared). Remaining half = IRQ
placement + co-tenant pinning: (a) `systemctl is-active irqbalance` — if
active it may spread IRQs across the pinned trio (disable, or pin high-rate
IRQs to core 0); (b) `qm list` + `pct list` — confirm every co-tenant (other
VM, media server) sits on core 0 (an unpinned co-tenant can bounce onto 1-3 =
a direct oscillation candidate); (c) NIC/NVMe IRQ distribution —
`grep -E 'eth|enp|nvme|ahci|xhci' /proc/interrupts` per-CPU columns (4-CPU
layout: $2-$5 = cpu0-3); high-rate IRQs on cpu1-3 -> pin to core 0 via
`/proc/irq/<N>/smp_affinity` (mask 1 = core 0; 2/4/8 = cores 1/2/3).**
**OBSERVED 2026-12-12 (user, host shell): irqbalance INACTIVE ✓; the IRQ table
is the oscillation smoking gun — enp6s0 (NIC) 2.27B interrupts on cpu1 (INSIDE
the pinned trio), nvme0q1-q4 ~131-134M each on cpu1/cpu2/cpu3, xhci_hcd 39M on
cpu3 — every high-rate IRQ steals dispatch cycles from the trio (bursty I/O =
bursty interrupts = the QUIET->MARGINAL decay fingerprint). FIX: pin to cpu0
(mask 1): `for n in 128 138 139 141 142 143; do echo 1 > /proc/irq/$n/smp_affinity; done`
(140 nvme0q1 already cpu0); runtime = reboot-lost — persist via a systemd
oneshot (Before=multi-user) or kernel cmdline. CO-TENANTS: 100 truenas-core +
112 DebianDesktop RUNNING — affinity check pending (`qm config 100/112 | grep
-iE 'affinity|cores|cpuunits'`; if unpinned they can bounce onto the trio =
the second oscillation candidate; pin to core 0 (`qm set <id> --affinity 0`) —
user's call on the co-tenant perf trade (TrueNAS ZFS + desktop VM on 1 core).**
**RESULT 2026-12-12: 3 of 6 IRQ pins LANDED — NIC enp6s0 (138, the 2.27B
steady thief), xHCI (128), NVMe admin queue (139, negligible) now on cpu0 ✓;
the 3 EPERM failures = the managed/per-CPU NVMe IO queues (q2/q3/q4 on
cpu1/2/3, ~131-134M each) — the kernel rejects smp_affinity writes for managed
IRQs (they follow the driver's CPU mapping; check
`cat /proc/irq/141/effective_affinity_list` to confirm). The systemd oneshot
snippet's `2>/dev/null` skips the managed ones automatically (pins what is
writable. DECISION: accept the managed queues for now and MEASURE — decode is
near IRQ-idle (the NVMe bursts are I/O spikes at model-load/write phases, not
steady decode; the NIC was the steady steal and is now pinned). If the probe
battery + persistence watch still show oscillation, next levers = reduce NVMe
IO-queue count / re-probe the mapping. Co-tenant affinity check (100/112)
still pending.**
**VERIFIED 2026-12-12 (host `smp_affinity_list`): 128/138/139/140 = 0 (cpu0 ✓
— NIC enp6s0 the 2.27B steady thief included); 141/142/143 = 1/2/3 (the
managed NVMe IO queues, EPERM as predicted — they follow the driver's CPU
mapping, not runtime-pinnable). Fix in effect as intended: steady IRQ theft
eliminated; remaining trio IRQs = bursty disk completions (decode near
I/O-idle; I/O-burst phases already I/O-bound). The systemd oneshot pins the
writable set at boot (managed ones auto-skipped via 2>/dev/null). **PERSISTENCE DONE 2026-12-12 (user): irq-pin.service created + enabled — the pins survive reboots.** 30-min watch
verdict pending: QUIET-hold in light phases = acceptance met; oscillation
persists -> reduce NVMe IO-queues / PL1 MHz-watch test next.**
**CO-TENANTS VERIFIED 2026-12-12: 100 truenas-core + 112 DebianDesktop BOTH
affinity 0 / cores 1 — the layout is fully clean and exclusive (trio 1-3 =
this VM only; core 0 = both co-tenants + host services + the IRQs pinned
today). No changes needed. Note: core 0 is busy by design (two 1-core VMs +
host + IRQ latency queueing) — the guest's exclusive trio does not see it
directly. The 14-25s probe battery mid-fix = trio SATURATION (tiers-lane
conversion ~1 core + the 2-proc sha256 pipeline ~2 cores on a 3-core
allocation), not an IRQ-fix failure — the 30-min watch samples the phases.**

### 5. Neighbor policy (free, proven)

Keep the other VM suspended during measurement windows (`qm suspend <vmid>` /
`qm resume <vmid>`) — that is what produced the 08:36Z genuine quiet window.
If resumed: keep it on the shared core only (`qm set <vmid> --affinity 3`) +
low `cpuunits`; same treatment for the media-server co-tenant.

### 6. Guest-side micro-levers (agent-testable from inside the guest)

- THP `madvise` -> `always` (runtime-writable, no reboot:
  `echo always > /sys/kernel/mm/transparent_hugepage/enabled`) — helps the
  mmap-heavy model streaming + PLE host-read path; verify with a same-window
  tg128 A/B at the next quiet window.
- Guest mitigations check (`/sys/devices/system/cpu/vulnerabilities/*` —
  `mitigations=off` can gain a few % on the dispatch loop; the user's security
  call on a private box).

### 7. Hugepages for guest RAM (medium-high, guest reboot — next maintenance window)

Host-side hugepage allocation for the ~9.4GB guest reduces host page-table
overhead + guest TLB misses; needs a host free-memory check first (host total
RAM unknown from inside the guest — if it is a 16GB box, pre-allocating 9.4G
of hugepages alongside the neighbor may be tight). Verify the exact Proxmox
knob for the host version (`qm set --help | grep -i huge` or node-level
`vm.nr_hugepages`).

### 8. GPU note (skip unless the host exposes it)

No freq sysfs under xe in the guest (intel_gpu_frequency is i915-era) — GPU
clock locking is host/BIOS-side; B50 is 70W slot-powered and idle at 11W pkg,
so power headroom is not the constraint.

## Verification recipe (per change — the recorded discipline)

~5 consecutive sha256-1GB probes (the campaign probe command, band-comparable:
<=6.2 QUIET / <=8.7 MARGINAL / <=13.0 DEGRADED) + one attribution snapshot
(vmstat st column + bracketed ps lane-pattern attribution + loadavg) + a
same-window tg128 arm where relevant. Stamp the era; one change at a time or
attribution is lost. Persistence >=30 min is the acceptance bar, not the
average.

## Suggested order

1 -> 2 -> 3 in one sitting (all cheap), then 4; 5 is standing practice; 6 the
agent tests at the next quiet window; 7 at the next reboot window. Tell the
agent after each host change and it runs the probe battery + persistence check
from inside the guest.
