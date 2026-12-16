# ngram/spec productization + extension — Lane A record (IN PROGRESS)

**Question**: turn the merged ngram spec-decoding win (results/ngram-spec/: +253.22%
all-rep / +310.9% steady on verbatim-echo code, 100% acceptance, def preset =
--spec-default 24/48/64) into a product surface: (1) workload-class preset matrix,
(2) long-context treo-class measurement within the 16GB B50 / 16G-RAM budget,
(3) verify-batch x W4 sparse-FA np-stacking interaction, (4) warm-map / JSON-collapse
guardrails, (5) serving-profile design additions.

**Lane**: arc-infer Lane A (docs/ROADMAP-20261216.md §A; PLAN.md 2026-12-16 03:5xZ
dispatch). Sole GPU lane (host measurement owner). Branch product/ngram-spec,
worktree ~/arc-infer-wt/ngram-product, off master eaca316.

**Input record**: results/ngram-spec/README.md (the merged lane's record — verdict
quantity, configs, workload classes, warm-map artifact, MTP_DV firing all cited there).

**Status**: PRE-REGISTRATION + tooling committed; build-state resolved; S
campaign launching. Decision rules in PRE-REGISTRATION.md (committed BEFORE
any data per the ceremony). Measurement campaigns: S (short-ctx class matrix),
L (long-context), N (np2 stacking).

## Stack pin + build-state resolution (2026-12-16)

- **RAM event**: guest 9.4G -> 16G (user-pulled; rebooted ~03:50Z 2026-12-16;
  verified live 03:57Z: MemTotal 15778504 kB, xe bound, zero wedge lines,
  zero stale procs, 43G disk free). Page-cache churn relaxed — QUIET windows
  more attainable.
- **Stack pins re-verified LIVE post-reboot** (never from docs): kernel
  7.0.0-48-generic; libze1 1.34.0-1~26.04~ppa1; libze-intel-gpu1
  26.40.40196.15-1~26.04~ppa1 (= the ngram record's pins — no drift).
- **Power cap state (RECORD ONLY)**: guest /sys/class/powercap EMPTY (intel_
  rapl modules loaded, no device node) — host PL1 not guest-visible; the
  03:50Z event was a GUEST reboot, so the host's 15W runtime value (set
  2026-12-12) is unaffected unless the host rebooted independently; BIOS
  12W/128s base per the 2026-12-12 record. Host-side tuning user-owned —
  not changed.
- **Tree/build resolution** (PRE-REGISTRATION §15 primary path EXECUTED):
  the host tree had drifted 3 commits forward (fused-ops stage-3 + fp16m
  knob-OFF) with MIXED exe/lib provenance (exe mtime 12-14 03:45 vs fp16m
  lib build 07:10 — the recorded lib/exe split-brain class). Resolution:
  checked out the RECORDED state (gate-up-merge @ 3fa2d131d — the ngram
  record's tree pin) and rebuilt build-sycl (Unix Makefiles generator —
  the first ninja attempt failed fast on the missing build.ninja, rc=1,
  corrected to make -j3; 29m20s 04:31:41->05:01:01Z, within the 60-min
  timebox; log ~/lane-ngram-build2.log). Result: libggml-sycl.so.1.2.0
  sha c25ec8eeb3b14fa4 -> **6cfcaf1b416650a5** (rebuilt); llama-server
  sha **7248584ccedd57d7** UNCHANGED across the relink — itself the proof
  the exe was already in the gate-up-merge state (the delta touched engine
  libs + scripts only); mixed provenance RESOLVED to a consistent recorded
  state.
- **GPU preflight (trivial-kernel RUN — the recorded wedge-class trap)**:
  post-build manual preflight 05:0xZ: llama-bench pp32/tg32 on the real
  model rc=0, pp32 213.66 / tg32 43.19 t/s (quiet control class), bench
  self-stamp `build: 3fa2d131d (13016)` — the recorded state runs kernels.
  (Binding + enumeration prove ALIVE, not EXECUTING — the RUN is the proof.)
- Per-campaign stack.txt (the campaign script stamps): tree head/branch,
  binary + LIB shas, model sha, request body, prompt/config inventory,
  gates, RAM event, power-cap state, preflight result.

## Verdict (FILLED AFTER CAMPAIGNS)

_pending_

## Workload-class preset matrix (FILLED AFTER CAMPAIGNS)

_pending_

## Provenance

_pending_
