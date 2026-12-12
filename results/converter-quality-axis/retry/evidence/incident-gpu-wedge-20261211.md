# HOST INCIDENT — GPU device wedge → D-state recovery hangs → lane pause (2026-12-11 18:45-19:0xZ)

Major record event. Full timeline + findings + decision framework. This incident
paused the imatrix lane at the 50.0% coverage bank; everything below is measured
from host state (dmesg/ps/sysfs/probes), not inferred.

## Timeline (all UTC, 2026-12-11)

| time | event |
|---|---|
| 18:37:18 | leg 9 launched (--chunk 52); orchestrator's relaunch sibling-check read CLEAR |
| ~18:44-45 | the F-EP2 **r5 sibling lane** becomes GPU-active: `llama-server -m UD-IQ2_XXS part-1 -ngl 99 -fa on -c 8192 --port 8205` (mainline tree) + icpx/clang builds (~95% ×2). Attribution note: the r5 lane arrived between this lane's 12:26Z dispatch and 18:44 — the board-clear stamp at dispatch was true when made |
| 18:45:30±30s | **CRASH #1**: leg-9 child aborts (rc=-6) — `ggml_sycl_error ← ggml_abort` in `ggml_backend_sycl_synchronize` + `ERROR: Failed to query context health, ctx_id: 5, ret: -1, treating as GPU hang` (evidence/crash-1-leg9-sycl-abort.md) |
| ~18:49 | dmesg: `xe 0000:01:00.0: [drm] Tile0: GT0: Kernel-submitted job timed out` → `*ERROR* CRITICAL: Xe has declared device 0000:01:00.0 as wedged` → `device wedged, needs recovery`. The device is WEDGED; every GPU platform enumeration fails (`-ngl` arg handler + `--list-devices`: "can not find preferred GPU platform") |
| 18:47:20-23 | orchestrator D5e: crash-relaunch → LEG 10 --chunk 53 (w52 = crash-skip) |
| 18:47-18:57 | **CRASH LOOP**: legs 11-29 (~32 s/cycle) — each child dies AT ARGUMENT PARSING (`error while handling argument "-ngl": can not find preferred GPU platform` → usage text → rc=1) → D5e relaunch → repeat. The inert D5e cap (documented 16:3xZ) never fires; each cycle's `s_leg = R+k+1` (k=0, no progress) **skips one window per cycle** — s_leg 53→72 = 19 windows lost to loop artifacts (w53-w71 never processed; the children died before ANY window work — pure artifact loss, not corpus decisions) |
| 18:57:57 | **LANE PAUSED by explicit PID**: orchestrator 117933 + child killed; 0 procs remaining confirmed. (Caught at 2-poll latency — the promised fast-crash-loop detection.) |
| 18:59:04 | **recovery attempt (the skill's recorded recipe)**: `echo 0000:01:00.0 \| sudo tee /sys/bus/pci/drivers/xe/unbind` → the unbind EFFECT applied (device detached: gone from the driver's dir; renderD128 vanished from /dev/dri) **but the teardown call hung in D-state** (documented class: "the unbind/bind recovery itself hangs in D-state — memunmap_pages / GPU-SVM pagemap teardown"). Stuck: tee 408113 + sh 408287, both D |
| ~19:00 | the r5 sibling's llama-server ALSO enters D-state (`dma_fence_default_wait`) — its in-flight GPU fences can never complete on a wedged/gone device → it blocks the pagemap teardown → the unbind hang and the server hang are one deadlock chain. Cross-lane impact recorded: the r5 lane's server was already GPU-broken (wedged device) before the unbind; the unbind made its process state uninterruptible |
| 19:03:19 | **bind attempt**: `echo ... \| sudo tee .../xe/bind` → HUNG in D-state too (410155) — serialized behind the stuck unbind teardown (PCI driver lock). Device stays absent; 4 D-state procs total (server + unbind×2 + bind×1) |
| 19:01-19:05 | **GPU-free execution probes** (the lane is CPU-only by design — could it run device-absent?): NO: `-ngl` absent → SYCL runtime init throws uncaught `std::runtime_error: can not find preferred GPU platform` → SIGABRT (rc=134); `LLAMA_ARG_N_GPU_LAYERS=0` env → same error at env handling; `ONEAPI_DEVICE_SELECTOR=`/`ZE_AFFINITY_MASK=`/`GGML_SYCL_DEV=`/`SYCL_POOL_DEVICE=` empties → all std::terminate. The error string is NOT in the tree's sources (Level-Zero runtime layer). **The whole stockpin build-sycl binary family is blocked while the device/L0 state is broken** |
| 19:05:03 | **llama-quantize WORKS** under the broken runtime (its own arg parser + pure-CPU quantize path — no SYCL init): reached real logic in the dry-run probe. The fallback finalize path (quantize on the banked imatrix) is viable NOW |
| 19:06:46 | alt-tree CPU builds inventoried for an S5 fallback: `~/llama.cpp_mainline/build/bin/` (tree b2f3b8b0d — the engine tree) and `~/stockllama.cpp/build/bin/` (b10643) both have llama-perplexity/cli/quantize (lib-path needs LD_LIBRARY_PATH=build/bin); neither tree's build/bin listing showed llama-imatrix in the first entries (imatrix continuation on an alt tree would need verification — not required for the fallback-B' path below) |

## Current state (19:07Z)

- **Lane PAUSED at the 50.0% bank**: 84,992 tokens (= at_42; windows 2-10 full +
  11 seam-50% + 12-15,17,19-23,25-29,31-33,35-42,44-48,50 full — 42 windows of
  the 83-window corpus; skips: w1 excluded, w16/18/24/30/34/43/49/51 spin, w52
  crash, w53-71 loop artifacts [recoverable by resetting s_leg to 53 on resume]).
- Bank files on host: `t2r/imatrix_t2r.gguf.at_42` + rolling (cmp-equal state);
  `full-q8.gguf` (55.9 GiB) INTACT for the quantize stage; state.json at
  s_leg=72 (loop-artifact offset — reset to 53 on resume, recorded).
- Device: UNBOUND (absent from xe; renderD128 gone); 4 D-state procs (r5 server +
  3 recovery writers); bind/unbind hangs = the skill's documented worst case
  ("only a host-side (QEMU) power cycle recovers" — for THAT incident; whether
  this one clears via kernel fence timeouts is unknown — the watch polls).
- r5 sibling: build still running (CPU phase unaffected); server D-state (its
  owner/parent will see the stuck process).

## Decision framework (pre-committed here, before the data arrives)

- **RECOVERY WATCH** (every ~10 min): D-state count, /dev/dri (renderD128 back?),
  xe bind state, dmesg recovery lines, enumeration probe (`--list-devices`).
- **On device recovery** → resume the lane: state surgery (s_leg 72→53 — the
  loop-artifact windows get their honest second chance; legs history stays in
  state.json append-only) + a crash-loop GUARD patch to the orchestrator
  (stall counter: ≥3 consecutive crash-relaunches with no new save →
  stop-and-use-partial — the cap the inert relaunch-counter was supposed to be)
  + orchestrator relaunch (verified via D2 lines + first save).
- **Decision point ~01:00Z** (outer-bound 02:44Z minus ~1.75h margin), if still
  blocked, in order:
  - **Fallback-B' (quantize-at-bank + alt-tree S5)**: quantize works NOW on
    stockpin (verified) with the banked 50% imatrix (types_decision = t2fix —
    blk.40 structural) → split → gates (python, unaffected) → S5 PPL arms on an
    alt-tree CPU build (mainline b2f3b8b0d preferred — the engine tree; both
    arms SAME binary = internally consistent same-window delta; the UD-control
    arm re-measurement validates the control class and quantifies any tree
    offset vs the stockpin-recorded 1.1028-1.1039). Verdict at 50.0% measured
    coverage — D8's INCONCLUSIVE floor is <50%, so a scoped verdict is possible
    but weak; all deviations stamped.
  - **Fallback-C (honest blocked record)**: if B' fails or time runs out —
    record the lane PAUSED-BLOCKED at 50% with the bank quantize-ready, the
    incident evidence, and the resume recipe (host power cycle → recovery watch
    → state surgery → relaunch). The verdict stays OPEN (not closed, not
    inconclusive — blocked), which is the honest third state.
- **Escalation for the final report**: if the device is still wedged at lane end,
  the user-level unlock is a host (QEMU) power cycle — the guest-side recovery
  writers are D-state and cannot be signalled; the r5 lane's server is collateral
  in the same deadlock.

## Lessons (for the record + any future lane)

1. A CPU-only (-ngl 0) lane on a build-sycl binary is NOT GPU-free: the common
   arg parser's -ngl handler AND the SYCL runtime init both require a healthy
   (or cleanly absent) L0 device state. The GPU-free execution assumption was
   false on this binary family — recorded so the next lane plans for it.
2. The crash loop consumed 19 windows in 10 minutes because the D5e cap is inert
   (launch_leg resets the counter). The guard patch on resume makes the cap real
   (stall-based, not launch-based). Fast-crash loops must be caught by monitoring
   within ~2 polls or they eat coverage at ~1 window/30s.
3. Concurrent SYCL usage from two trees (stockpin imatrix + mainline server)
   preceded the wedge; attribution is ambiguous (job timeout → wedged could
   originate from either lane's in-flight kernels). The unbind-while-a-D-state
   client-exists sequence deadlocked the recovery — the recorded recipe should
   gain a precondition: "check for D-state GPU clients (ps stat D + wchan
   dma_fence) BEFORE unbind; a stuck client makes the teardown hang."

## Addendum 19:09-19:11Z — fallback matrix validated + CPU-build insurance launched

- **Alt-tree probes (both dead for this model family)**: mainline build/bin
  (b2f3b8b0d) fails the UD artifact TOO (`unknown pre-tokenizer type: 'qwen4'`
  — the r5 lane's server may have been broken-from-birth on this tree; wedge
  attribution stays ambiguous between the lanes); stockllama build/bin (b10643)
  fails earlier (`unknown model architecture: 'qwen4exp'`). The qwen4/qwen4exp
  family loads ONLY on the stockpin tree (0570c9701) among host trees.
- **Mainline CPU-build llama-quantize WORKS** under the broken device (dry-run
  completed 858 ms with the real banked imatrix at_42 + t2fix type-file —
  quantize is tokenizer-agnostic and SYCL-init-free in that tree's config).
- **Winning fallback = Fallback-B''': CPU-only build of the STOCKPIN tree
  itself** (0570c9701, GGML_SYCL=OFF — same commit, device-independent, the
  same ggml-cpu arithmetic the -ngl 0 runs used; qwen4 tokenizer/arch present
  by construction). build_cpu_t2r.sh launched detached 19:10Z (-j2 under the
  r5 build's contention; targets: llama-imatrix/llama-quantize/llama-perplexity/
  llama-cli). It is BOTH the fallback enabler AND insurance: a second wedge
  while the r5 lane is GPU-active would otherwise kill the lane again.
- **Toolchain-swap mechanics pre-positioned (committed)**: T2R_BIN env override
  in the orchestrator + quantize + S5 drivers (default unchanged = build-sycl);
  the S5 VRAM gate now applies only to *build-sycl* binaries (non-SYCL builds
  have no VRAM reserve to protect — the gate would burn 15 min/arm pointlessly).
- **Resume decision rule (pre-committed)**: device recovered (enumeration probe
  passes 2× minutes apart) → resume on build-sycl (exact merged-protocol match);
  device still blocked at the ~00:30-01:00Z decision point → resume on
  build-cpu via T2R_BIN (full deviation stamp: build config only, same
  tree/commit; UD-control arm re-measurement validates the control class);
  both unavailable → Fallback-C (honest blocked record, verdict stays OPEN).
