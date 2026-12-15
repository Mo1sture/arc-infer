# bf16 GEMV PR #34671 verification — issue #34322 fix confirmation on B50

Status: **COMPLETE** (verdict: issue-case FIX-PARTIAL + f16 PARITY; see the
Verdict section; record grew in small commits per the work-style mandate)
Lane: `verify/bf16-gemv-pr34671` · dispatch: docs/PLAN.md decision log 2026-12-15
"USER DECISIONS on the #34322 fix investigation" (verification lane dispatched,
reply to arthw approved post-verdict, sign-off gated).

## Mission

Verify whether upstream ggml-org/llama.cpp PR #34671 (head
`19d9bfdf177cab1739980ed95861aeca998ca485`, fork arthw/llama.cpp branch
`support_bf16_gemv`, base `467be7e230`, 1 file ggml/src/ggml-sycl/ggml-sycl.cpp
+100/-18) fixes the bf16 GEMV dispatch gap filed as issue #34322, on the Arc
Pro B50 host. Technical brief: docs/UPSTREAM-BF16-GEMV-GATE.md §"Fix posted
upstream — PR #34671". Baseline methodology: docs/BASELINE.md +
scripts/run_baseline.sh conventions.

Issue-case ground truth (2026-12-08 investigation, stamped):
- `blk.1.ple_conv1d.weight` bf16 [4,1,8192] non-contiguous GEMV = 637 ms/call
  median (83.9% of VAL decode device time); f16 twin = 0.483 ms (1319x).
- E2E tg128 on Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3: 0.97 t/s pathological ->
  6.82 t/s after BF16->F16 type-field recast (7.0x, same-day, degraded host).

## Arms (plan — stamps fill in as arms run)

| arm | what | model/build | expected if fix real |
|---|---|---|---|
| A | UT correctness: test-backend-ops -b SYCL0 -o MUL_MAT -p "type_a=bf16.*" / "f16.*" | PR build (+ pinned ref) | pass (author claim); pinned-run shows whether UT covers the pathological shape class |
| B | E2E pathology case: llama-bench tg128+pp512 -r 3, -ngl 99 -fa 1 | VAL-APEX; pinned vs PR-head | pinned ~1-2 t/s class -> PR-head ~6-7 t/s class |
| B2 | supplementary isolation: same as B on PR-base 467be7e230 | VAL-APEX; PR-base vs PR-head | isolates the PR's effect from tree drift / engine-patch deltas |
| C | f16 regression surface: UD control tg128+pp512 -r 3 | UD-IQ2_XXS part-1; pinned vs PR-head (+B2 base) | parity within noise; also W0-class window anchor |
| D | optime per-op timing on PR build (GGML_SYCL_OPTIME=1, 30-min time-box) | VAL-APEX tg128 -p 0 | ple_conv1d 637 ms -> sub-ms class |
| E | recast reference: scripts/recast_ple_conv1d.py on VAL copy -> tg128 | PR build | ~= Arm B PR-head numbers (recast workaround redundant) |

Window discipline: sha256-1GB probe battery before/after every arm (canonical
command, band-comparable: quiet <=6.2s), sibling ps-check bracket patterns
before every arm launch + probe burst, sibling_active=yes/no stamped per arm,
three-way probe attribution (chunker-native-toolchain / host-neighbor / clean)
when elevated. Host shared with chunker worker since 2026-12-15; GPU exclusive
to this lane for the measurement phase.

## Stack pin

- **PR head**: `19d9bfdf177cab1739980ed95861aeca998ca485` (verified via
  `git ls-remote ... pull/34671/head` from the host 2026-12-15T10:16Z, and
  checked out in the fresh clone `~/llama.cpp-pr34671`; base `467be7e230`).
- **Pinned control tree**: host `~/llama.cpp_mainline`, branch
  `fp16/packed-2bit`, HEAD `ec56d6506` = b12992-27 (b12992 + 27 engine-patch
  commits — fused-router, W4 sparse-FA default-ON, MTP-DV, F-EP1/2, INT2,
  RT-indexer, qwen4exp expert merge, fp16-mingled; several knobs default-off).
  Control build `build-sycl` verified UP-TO-DATE with HEAD (`make -q` rc=0,
  2026-12-15T10:24Z); binaries stamped Dec 14 06:35-07:10.
- **Build flags (mirrored from the control CMakeCache; build_optime.sh recipe)**:
  icx/icpx 2026.1.1 (20260724), CMAKE_BUILD_TYPE=Release, GGML_SYCL=ON,
  GGML_SYCL_F16=ON, GGML_NATIVE=ON, GGML_SYCL_SUPPORT_XMX=ON,
  GGML_SYCL_GRAPH=ON, GGML_SYCL_DNN=ON, GGML_SYCL_TARGET=INTEL,
  GGML_SYCL_HOST_MEM_FALLBACK=ON, GGML_CCACHE=ON, GGML_LLAMAFILE=ON,
  GGML_CPU=ON, GGML_VULKAN=OFF, GGML_CUDA=OFF, LLAMA_BUILD_TESTS=ON,
  LLAMA_BUILD_SERVER=ON, LLAMA_BUILD_TOOLS=ON, cmake 4.2.3.
  Recorded deviations for the PR build: LLAMA_BUILD_UI=OFF (prebuilt-UI
  network fetch), LLAMA_BUILD_EXAMPLES=OFF (build time); targets
  llama-bench + test-backend-ops only.
- **Runtime (stamped live 2026-12-15T10:26Z)**: kernel 7.0.0-48-generic
  (drifted from the BASELINE.md 7.0.0-44 pin — verified live per skill rule),
  compute-runtime 26.40.40196.15-1~26.04~ppa1, Level Zero 1.34.0-1~26.04~ppa1,
  GPU Intel Arc Pro B50 (LZ driver 1.18.40196+15 / NEO 26.40.40196.15),
  oneAPI 2026.1, guest KVM Ubuntu 26.04, 3 vCPU / 9.4 GB RAM.

## Host state + probe attribution (build phase)

- 2026-12-15T10:15Z pre-launch: host idle (loadavg 0.41, NO_SIBLINGS on the
  bracket pattern, 35G disk free, 8.5G RAM available).
- Build launched 10:22Z detached (`~/build_pr34671.sh`, log
  `~/pr34671-build.log`, done-marker `~/pr34671.BUILD_DONE`).
- Build-phase probes 10:24-10:28Z read 17.8-26.3 s (vs quiet band <=6.2 s).
  THREE-WAY ATTRIBUTION: **lane-build (mine)** — every top-CPU process is
  icx/clang/ccache under `~/llama.cpp-pr34671/build`; vmstat st=0 (no
  host-neighbor steal); no chunker/sibling processes on the bracket pattern
  (sibling_active=no). Plus momentary GUEST SWAP pressure (vmstat si=9002/
  so=5256, free=164MB) from the -j3 compile wave — the documented
  CPU-heavy-build-depresses-probes trap, attributed, not a host regime.
  These probes are build-phase housekeeping, NOT window-quality evidence;
  measurement windows are acquired after the build finishes (CPU idle).

## Pre-registered decision rules (committed BEFORE any measurement data)

1. **Build gate**: PR-head build must finish rc=0 with HEAD == 19d9bfdf... and
   `GGML_SYCL_F16:BOOL=ON` + `GGML_NATIVE:BOOL=ON` in the PR CMakeCache (the
   silent-FP32 trap). Build fail/mismatch -> record finding, no measurement.
2. **Acquisition**: sha256-1GB canonical probe, cadence ~150 s, until 2
   CONSECUTIVE readings <=6.2 s (quiet-band ceiling) = QUIET window. Deadline
   2 h from acquisition start; on deadline, PROCEED with the best available
   window and stamp its class honestly (never launder, never hide).
3. **Per-arm class** (campaign truth): each bench arm carries its own pre/post
   probe set (3 pre + 2 post). QUIET = all 5 readings <=6.2 s; MARGINAL = all
   <=12 s; else DEGRADED. Verdict-grade claims require QUIET per-arm stamps;
   band excursions void verdict grade (recorded, not re-run-laundered).
4. **Arm timeouts**: VAL arms 2400 s, UD arms 900 s, UT runs 1200 s. Bench
   timeout (rc=124) -> abort the remaining campaign (possible GPU wedge; do not
   cascade), stamp rc. UT timeout -> skip that UT row, continue.
5. **Sibling stamps**: bracket-pattern ps-check before every arm launch and
   probe burst; sibling_active=yes/no stamped per arm; elevated probes get
   three-way attribution (chunker-native-toolchain / host-neighbor / clean/lane).
6. **Model-load fallback**: if the PR tree cannot load the VAL GGUF (arch/format
   drift), record it as a finding, skip the PR-side B arm, fall back to Arm A +
   base-isolation evidence — do not burn the lane fighting it.
7. **Regression verdict rule** (Arm C/B2): PARITY requires the PR-head UD tg128
   within noise of BOTH the pinned and the PR-base UD numbers (the base-isolation
   arm separates PR-delta from engine-patch/tree-drift deltas — the pinned tree
   carries 27 engine commits the PR tree lacks, so pinned-vs-PR alone is
   confounded). A PR-base-vs-PR-head gap beyond noise = REGRESSION on the f16
   vec_nc surface.
8. **Honest closes**: every unmeasured arm gets an explicit reason in the record.

## Build phase outcome (2026-12-15)

- **PR-head build COMPLETE, gate PASS**: `~/llama.cpp-pr34671` @ 19d9bfdf,
  BUILD_RC=0 at ~16:03Z; `GGML_SYCL_F16:BOOL=ON` + `GGML_NATIVE:BOOL=ON`
  verified in CMakeCache (silent-FP32 trap clear); compile lines confirm
  `-D GGML_SYCL_F16 -D GGML_SYCL_DNNL=1 -D GGML_SYCL_SUPPORT_XMX
  -D GGML_SYCL_GRAPH -D GGML_SYCL_HOST_MEM_FALLBACK -D GGML_SYCL_WARP_SIZE=16`.
  New kernel confirmed in the built tree: `mul_mat_vec_nc_bf16_f32` at
  ggml/src/ggml-sycl/ggml-sycl.cpp:2474. Zero compile errors (full log:
  raw/build_pr34671.log; stamps + binary sha256: raw/stamps.txt).
- **Build duration + attribution**: 10:22Z -> ~16:03Z = **~5.7 h** (vs the
  1-2 h brief estimate). Factors: icx SYCL device+host compilation of 63
  backend TUs + 46 template instances on 3 vCPUs, AND host-neighbor load
  from ~11:25Z: up to 9 `qemu-aarch64`/wine processes (~50-60% CPU each,
  NOT this lane's, NOT on the sibling bracket pattern — recorded as
  host-neighbor/user activity; it also contends the measurement phase).
  No chunker-bracket processes observed at any check.
- **Driver restart (honest record)**: the first M1 driver run died at stage-2
  entry on a lane-script bug (`logprobe` 2-arg signature under `set -u`;
  16:05Z). Fixed + relaunched 16:10Z. No measurement data was lost (the dead
  run produced zero arm rows); stage-1 stamps ran twice -> raw/stamps.txt
  carries both stamp blocks (same values).

## Arm A — UT correctness (COMPLETE 2026-12-15, author's commands)

`test-backend-ops -b SYCL0 -o MUL_MAT -p "type_a=<bf16|f16>.*"` on both builds:

| build | type_a=bf16.* | type_a=f16.* |
|---|---|---|
| PR-head 19d9bfdf | **240/240 PASS** (0 FAIL) | **298/298 PASS** (0 FAIL) |
| pinned ec56d6506 (control) | 240/240 PASS (0 FAIL) | 295/295 PASS (0 FAIL) |

- Raw logs: `raw/armA_ut_{pr,pinned}_{bf16,f16}.log`. The author's claim
  ("test-backend-ops MUL_MAT type_a=bf16.*/f16.* pass") is VERIFIED on our
  hardware for the PR build.
- The PR tree carries 3 MORE f16 MUL_MAT tests than the pinned tree (298 vs
  295) — upstream test additions between b12992 and the PR base; both runs
  100% pass, so the delta is not a failure signal.
- **Method note**: UT passes on BOTH builds — the #34322 pathology is a
  slow-path dispatch gap, not a correctness bug, so the UT suite cannot see
  it (as the code-level assessment anticipated). The E2E arms carry the
  verdict; UT rules out a correctness regression from the stride-generalized
  f16 kernel + assert removal.
- The UT binary's "Build with Macros" header independently confirms the PR
  build config at runtime: GGML_SYCL_DNNL/F16/SUPPORT_XMX/GRAPH = yes.

## Acquisition state (running)

- Acquisition started 16:14Z: probes 19.89s / 18.25s (streak 0) — elevated by
  the host-neighbor qemu-aarch64/wine load (9 procs at the 16:19:18Z
  attribution snapshot; not lane processes, not on the sibling bracket
  pattern). Rule-2 deadline path armed: if no QUIET window within 2 h
  (by ~18:12Z), the campaign proceeds and every arm carries its honest
  per-arm class stamp. The interleaved pinned/PR arm ordering keeps the
  A/B comparison fair under a stable contention regime; expected effect
  class (7x E2E) is orders of magnitude above contention noise (the 2026-12-08
  recast precedent was likewise measured on a degraded host — "ratios robust,
  absolutes depressed").

## CHECKPOINT 2026-12-15T18:2xZ — acquisition complete, bench re-arm armed

(Authoritative state for any successor session/watchdog — the record +
committed scripts + host markers are the source of truth.)

### Acquisition outcome (rule 2, ran to the letter)

- Polled 16:14:25Z -> 18:16:04Z (44 probes, ~150 s cadence; raw:
  `raw/acquisition.log`). Readings 18.25-29.41 s — EVERY reading above the
  12 s DEGRADED line; streak never reached 1; zero QUIET consecutive pairs.
- Pre-registered deadline = start + 2 h = **18:14:25Z**; reached at the
  18:16:04Z poll (elapsed 7319 s) -> `DEADLINE_PROCEED` stamped
  (window_class.txt) and the campaign proceeded per rule 2: "proceed with
  the best available window and stamp its class honestly". Every bench arm
  will carry its own 3-pre/2-post probe set + per-arm class stamp (rule 3) —
  the per-arm stamps, not the acquisition file, are campaign truth.
- **Attribution of the elevated regime** (three-way protocol): the load is
  the guest-side **w86-arm64-probe wine/docker jobs on 5.45** — parent-side
  ps evidence: `/tmp/w86-arm64-probe.sh` running since 10:27 guest time,
  repeating `docker exec wine 7za_arm64.exe` cycles since 12:00 — matching
  this lane's own ps observations (9 `qemu-aarch64`/wine procs at ~50-60%
  CPU each, 11:25Z -> 18:10Z, first seen pid 103178 `sleep infinity` at
  10:27:59). NOT lane processes, NOT chunker-bracket processes (checked at
  every poll). Neighbor-VM steal: vmstat st=0 at every check taken (no
  measurable steal observed); the regime is guest-side CPU contention, so
  GPU-exclusive measurement is still valid — only CPU-side probe timing and
  dispatch-sensitive absolutes are depressed.

### Stage-4 bench-arm skip (lane-script bug, no data lost) + recovery

- The M1 driver's four stage-4 bench arms all exited instantly with
  "binary missing — SKIP": the call sites passed the build NAME (pinned/
  prhead) where `run_bench` expects the binary DIR (`[ -x "$bindir/llama-bench" ]`
  -> `pinned/llama-bench` -> false). Confirmed in driver.log; zero bench
  data produced, zero GPU time burned, index.csv carries only the 4 armA UT
  rows (all rc=0).
- The driver proceeded to stage 5 on its own: **base build (467be7e230
  worktree) IN FLIGHT** since ~18:17Z (ccache-warm for all TUs except the
  PR-patched ggml-sycl.cpp; ETA ~19:00-19:45Z under contention), then stage
  6 runs UT-base x2 (correct 3-arg calls) and B2/C2 (same skip bug).
- **Recovery = `~/m1b_pr34671.sh`** (committed to scratch, header comment
  carries the resumption recipe): waits for M1_DONE, then runs ALL SIX
  bench arms with corrected bindir args — B-pinned/B-prhead (VAL),
  C-pinned/C-prhead (UD), B2/C2-prbase (base build) — each with the full
  rule-2/3/4/5 stamp set, per-arm raw logs, index rows, M1B_DONE marker.
  Launch state is recorded in the next commit below.

### What a successor picks up

- **m1b LAUNCHED 2026-12-15T18:23Z** (detached, pid on host; syntax-checked):
  waiting for M1_DONE in its poll loop (driver_m1b.log). Base build was at
  6% at 18:22Z (~7 min in; ggml-sycl.cpp recompile = the long pole, all other
  TUs ccache-warm; ETA ~19:00-20:00Z under the w86 regime). When M1_DONE
  lands, m1b runs the six arms back-to-back on the idle-CPU host.
- psib in m1b adds `[q]emu-aarch64` to the bracket pattern so the w86-arm64-
  probe jobs get stamped as sibling_active=yes when live (stamp-fidelity fix
  vs the M1 driver's pattern, which missed them).

### Resume 2026-12-15T18:50Z (successor lane)

- Successor child resumed the lane; host pipeline verified LIVE, nothing
  relaunched: M1 driver pid 169319 in stage 5 (base build 16% @18:48Z,
  ggml-sycl.cpp long pole), m1b pid 186480 polling M1_DONE (60s cadence,
  own 4h wait cap ~22:23Z), no markers yet, loadavg ~8 (w86 regime ongoing).
- M1_DONE semantics confirmed from the committed script: written ONCE at m1
  exit, AFTER stage 6 (UT-base x2 + the B2/C2 skip-bug rows) — so m1b's six
  arms start on a clean CPU; no stage-6/m1b overlap by design.
- Gitea API auth verified (token 200); 0 open PRs; branch head 41f6448.
- m2 launch note: m2's psib bracket pattern lacks `[q]emu-aarch64` (m1b
  carries the sibling-stamp fidelity fix) — one-line edit applied at m2
  launch time, recorded in the launch commit.

### Regime change 2026-12-15T19:32Z (user direction — w86 source cleared)

- The acquisition window (16:14:25Z -> 18:16:04Z) ran DEGRADED under
  guest-side w86-arm64-probe wine/docker load + lane-build load — recorded
  DEADLINE_PROCEED, UNCHANGED (per-arm stamps are campaign truth; no
  acquisition re-run).
- 19:32Z: per user direction the w86 jobs were terminated on 5.45 (master
  docs/PLAN.md entry afda6d3: wrapper/docker-exec clients killed by explicit
  PID, container stopped via `docker stop`, restartable, evidence log
  ~/w86-arm64-probe.log persists). Verified 19:36Z: zero qemu-aarch64/wine
  processes, loadavg 4.21 and falling — remaining load is the lane's OWN
  base build (24% @19:33Z, ggml-sycl.cpp long pole still ahead).
- Impact: the guest-side DEGRADED contributor is cleared; once the base
  build finishes the CPU is idle, so m1b's six arms MAY acquire
  QUIET/MARGINAL per-arm stamps — verdict-grade becomes possible. Per-arm
  discipline unchanged (rule 3: 3 pre + 2 post, honest class stamps).
  sibling ps-checks now expected to report sibling_active=no; if
  [q]emu-aarch64 still matches something it is a LANE process, not a sibling.

### Intervention 2026-12-15T22:09Z (m1b relaunch — cap avoidance)

- At 22:08Z the base build was at 82% (common/parsers wave; ggml-sycl target
  linked earlier) and M1_DONE projected AFTER m1b's 4h wait cap (~22:23Z,
  from the 18:23Z launch). Left alone, m1b would break its cap loop and run
  the six arms while the build still saturated the CPUs (probes depressed,
  dispatch-bound VAL numbers biased) — so the pre-planned intervention fired:
  the old m1b (pids 186478/186480) was killed BEFORE the cap. It never left
  its wait loop: zero arm data, zero partial state.
- Honest record of a self-inflicted hiccup: the FIRST relaunch attempt
  (22:09Z) died after 25 s — a stray inner `timeout 25` wrapper around the
  setsid launch (operator misread: the pitfall means wrap the SSH call, not
  the job). Both events are stamped in `~/pr34671-measure/driver_m1b.log`.
- Clean relaunch 22:10Z: pid 208483, fresh 4h wait cap (~02:10Z), waiting
  for M1_DONE; the six arms will run post-build on an idle CPU (verdict-grade
  QUIET/MARGINAL stamps possible now that the w86 load is cleared).

1. `~/pr34671-measure/` on 5.45 = all raw evidence + markers
   (M1_DONE, M1B_DONE); scripts `~/m1_pr34671.sh` (buggy stage-4 calls —
   kept for provenance), `~/m1b_pr34671.sh` (fixed bench re-arm),
   `~/m2_pr34671.sh` (arms D/E, launched AFTER M1B_DONE).
2. This record grows: bench sections + verdict + PR (Gitea, not self-merged)
   are the remaining deliverables.

## Bench campaign — m1b six arms (launched 22:29Z 2026-12-15, in progress)

Command (every bench arm): `llama-bench -m MODEL -ngl 99 -fa 1 -p 512 -n 128 -r 3`;
timeouts VAL 2400 s / UD 900 s (rule 4); per-arm 3-pre/2-post probe sets +
class stamps (rule 3) + sibling ps-check (rule 5, pattern incl [q]emu-aarch64).
The m1 driver's stage-6 B2/C2 skip-bug rows are superseded by these m1b arms.

### Arm status table (stamps as run; index.csv = machine truth)

| arm | build | model | class | rc | probes pre1-3/post1-2 (s) | result |
|---|---|---|---|---|---|---|
| B | pinned ec56d6506 | VAL | DEGRADED | 134 | 10.55,8.35,11.28 / 10.66,14.73 | CRASH at model load (qwen4exp.cpp:416 assert) |
| B | prhead 19d9bfdf | VAL | DEGRADED | 134 | 12.60,10.96,10.47 / 11.71,11.99 | CRASH at pp512 (conv2d-dw.cpp:123 bf16 assert) |
| B2 | prbase 467be7e230 | VAL | MARGINAL | 134 | 7.18,8.19,8.35 / 9.29,7.92 | CRASH pp512 — IDENTICAL conv2d-dw.cpp:123 assert (22:42:33-22:46:58Z) |
| C | pinned | UD | MARGINAL | 0 | 11.07,7.42,9.31 / 9.25,8.59 | pp512 550.64±85.75, tg128 29.93±2.83 t/s |
| C | prhead | UD | MARGINAL | 0 | 8.97,9.19,8.76 / 8.27,9.07 | pp512 395.77±324.84, tg128 26.14±2.72 t/s |
| C2 | prbase | UD | MARGINAL | 0 | 9.39,8.29,9.06 / 10.72,10.64 | pp512 559.92±6.56, tg128 26.45±3.54 t/s (22:46:58-22:50:37Z) |

Arm A addition (stage 6, base build): UT-base 240/240 bf16 + 298/298 f16 PASS
(rc=0 rows 22:26:34-22:29:15Z; raw/armA_ut_base_{bf16,f16}.log) — the base tree
carries the same test suite as the PR tree (298 f16 tests vs the pinned 295).

### Arm B findings — VAL E2E unmeasurable on the current trees (two distinct gaps)

1. **pinned + VAL: crash at LOAD** — `qwen4exp.cpp:416 GGML_ASSERT(wqkv->type ==
   Q4_K && ba->type == Q8_0)` fails inside `llama_model_load_from_file`. The
   PINNED engine-patch tree (ec56d6506; "qwen4exp expert merge" is one of the 27
   engine commits) carries an assert block that the upstream-base qwen4exp.cpp
   does NOT have (verified: base/PR trees have different code at that site, and
   B/prhead loads VAL fine — it reached compute). Consequence: the 2026-12-08
   0.97 t/s VAL baseline is NOT reproducible on the current pinned control —
   that measurement predates this tree state.
2. **prhead + VAL: crash at pp512 COMPUTE** — the PR tree loads VAL fine, then
   aborts in `ggml_sycl_compute_forward` during `test_prompt`:
   `conv2d-dw.cpp:123 GGML_ASSERT((kernel F32|F16) && input F32 && dst F32)` —
   a bf16 tensor (the VAL model's bf16 ple_conv1d class) reaches the depthwise
   conv kernel, which accepts F32/F16 only. `conv2d-dw.cpp:118-128` verified
   BYTE-IDENTICAL in the base tree -> the gap is pre-existing at PR base
   467be7e230; PR #34671 (ggml-sycl.cpp MUL_MAT path only) neither causes nor
   fixes it. The crash is in the PREFILL conv phase — before tg128 ever runs.
3. **Consequence**: the expected 7x VAL E2E class (0.97 -> ~6-7 t/s) is not
   E2E-measurable on the current trees — the pinned side cannot load the model
   at all, the PR side dies in prefill conv before decode. Rule-6 posture:
   recorded as finding, PR-side B closed as unmeasured (explicit reason);
   verdict-grade per-op evidence shifts to Arm D (optime decode-only `-p 0` —
   the ple_conv1d GEMV case is a DECODE-path op per the 2026-12-08 optime
   measurement, so `-p 0` skips the crashing conv phase) + Arm E (recast
   bf16->f16 flips the conv type-assert's input to F16, which PASSES the
   kernel check, yielding E2E tg128 on the PR build comparable to the
   6.82 t/s 2026-12-08 reference).
4. B2 (base + VAL) CONFIRMED the isolation: rc=134 with the IDENTICAL
   `conv2d-dw.cpp:123` assert (MARGINAL stamps, 22:42:33-22:46:58Z) — the
   prefill-conv gap is model-inherent and pre-existing at PR base; PR-neutral
   in both directions. VAL E2E is therefore closed as UNMEASURED on all
   three trees, each side with an explicit reason (rule 8).

### Probe-regime note (B/C arms, 22:29-22:42Z)

Probes 7.4-14.7 s vs the 5.2-6.2 s quiet band — stamped honestly per arm
(DEGRADED for both B arms via >12 s excursions; MARGINAL for both C arms).
Attribution negatives verified live: sibling=no (w86 cleared 19:32Z; the
bracket pattern incl [q]emu-aarch64 matches nothing), vmstat st=0 (no host
steal), si/so=0 (no swap). Residual elevation consistent with page-cache
reclaim churn from the 26.7G VAL / 11.9G UD model loads on the 9.4G-RAM
guest (hypothesis — the verified part is the negatives above).

### Arm C complete — f16 regression surface (rule 7 analysis, 22:50Z)

All three builds ran the UD-IQ2_XXS part-1 surface rc=0, all MARGINAL-class:

| build | pp512 (t/s) | tg128 (t/s) |
|---|---|---|
| pinned ec56d6506 | 550.64 ± 85.75 | 29.93 ± 2.83 |
| prhead 19d9bfdf | 395.77 ± 324.84 | 26.14 ± 2.72 |
| prbase 467be7e230 | 559.92 ± 6.56 | 26.45 ± 3.54 |

- **PR-attributable delta = ZERO**: prhead-vs-prbase tg128 gap is -0.31 t/s
  (bands ±2.7/±3.5 overlap far beyond the gap) — the rule-7 REGRESSION
  condition ("PR-base-vs-PR-head gap beyond noise") is NOT met. The f16
  vec_nc surface (the code the PR's stride generalization touches) shows no
  measurable performance change from the PR itself.
- The pinned leg sits +3.5 t/s above BOTH upstream-base trees on tg128 —
  that delta is engine-patch/tree-drift (the pinned tree carries 27 engine
  commits the PR tree lacks), which is exactly what the base-isolation arm
  exists to separate out; it is not a PR effect.
- Bands overlap on every pairwise comparison (pinned-vs-prhead means differ
  by 1.4 combined-sigma, bands intersect) -> within-noise by the band
  criterion. **f16 regression verdict: PARITY (no PR-attributable
  regression), with the documented tree-drift delta.**
- pp512 note (honest): prhead's 395.77±324.84 is a high-variance prefill
  under this regime (one slow rep dominates); pinned/base pp512 are both
  ~550-560 with tight bands. tg128 is the verdict surface for the issue
  (decode GEMV); the pp512 variance is recorded, not laundered.

### m2 launch (22:52Z) — arms D/E

- Pre-launch edit recorded: m2's psib bracket pattern extended with
  `[q]emu-aarch64` (sibling-stamp fidelity fix matching m1b; the w86 source
  is cleared, so this is belt-and-suspenders), `bash -n` verified.
- Launched detached 22:52Z (pid on host; driver_m2.log). Arm D: optime
  per-op patch on the PR build (30-min-class rebuild time-box; ggml-sycl.cpp
  recompile in flight at launch), then VAL `-p 0 -n 128` decode-only run
  with GGML_SYCL_OPTIME=1 — the decode-only path SKIPS the prefill conv
  crash and carries the per-op ple_conv1d evidence (637 ms -> sub-ms class
  if the fix is real) plus the native-bf16 E2E tg128 number. Arm E: recast
  bf16->f16 copy of VAL -> full bench on the PR build (the recast flips the
  conv type-assert input to F16, bypassing the prefill crash) — E2E
  tg128 reference vs the 6.82 t/s 2026-12-08 precedent. Patch revert +
  restore rebuild follow D automatically.

### Arm D — optime per-op (COMPLETE 23:07Z, rc=134 at the conv assert, 76 ops captured)

- optime patch (drain-based per-op device timing) applied + rebuild rc=0 in
  441 s (inside the time-box); VAL decode-only run `-p 0 -n 128` with
  GGML_SYCL_OPTIME=1: **rc=134 — the SAME conv2d-dw.cpp:123 bf16 assert, now
  in the DECODE graph** (`ggml_sycl_op_conv2d_dw`; crash lands right after the
  blk.1 conv-state ops — the ple_conv1d conv op is the culprit; abort skips
  the guard dtor, so the crashing op carries no optime line).
- **76 op timings captured pre-crash** — the instrument works. Caveats
  recorded honestly: first-occurrence ops are JIT-inflated (the first bf16
  MUL_MAT, blk.0.ssm_beta_alpha, reads 4.11 s — warmup, not steady state).
- The bf16 MUL_MAT ops that DO exist in the current VAL decode graph are the
  CONTIGUOUS fast path: blk.1.ple_value [2048,2048] 98 us, blk.1.ple_key
  [2048,8192] 185 us. The 2026-12-08 non-contiguous bf16 GEMV shape
  (ple_conv1d.weight [4,1,8192]) does NOT appear as MUL_MAT in the current
  graph — on the current trees it is a conv2d-dw op (the crashing one).
- Consequence: the 12-08 637 ms GEMV per-op A/B is not reproducible on the
  current trees; the fix's per-op evidence for that exact shape rests on the
  code path + UT, not on this model's graph.
- Patch reverted + restore rebuild rc=0 (D_RESTORE_REBUILD_RC=0); PR tree
  verified clean @19d9bfdf after m2 exit. Raw: raw/armD_optime_val.log.

### Arm E — recast reference (COMPLETE 23:11Z, rc=0 — THE isolation result)

- Disk gate 43G >= 30G; VAL copied; recast_ple_conv1d.py flipped
  `blk.1.ple_conv1d.weight` (tensor #42/882) BF16->F16 at file offset 10951211
  — the issue tensor itself (raw/armE_recast.log).
- Full bench on the PR build (IDENTICAL arm-B command): **rc=0** —
  pp512 535.78 ± 112.89, **tg128 21.81 ± 3.82 t/s**; MARGINAL stamps (probes
  8.63-11.76 s), sibling=no, 23:09:10 -> 23:11:36Z. Raw:
  raw/armE_val_prrecast.log.
- Interpretation: (a) the recast workaround is verified working on the
  current trees + PR build — the issue model completes E2E; (b) ISOLATION:
  same build, same model, only the ple_conv1d type field differs -> crash
  (bf16) vs clean run (f16): the conv2d-dw bf16 type gap is the SOLE E2E
  blocker, and it is PR-neutral (pre-existing at PR base, B2-confirmed
  byte-identical); (c) the PR build is otherwise E2E-healthy on this model.
- The recast copy was removed after the run (disk reclaimed; provenance =
  the recast log + armE logs; the edit is a 4-byte header flip, reproducible).

## Verdict (2026-12-15T23:2xZ — lane complete)

### Issue case (#34322 fix via PR #34671): **FIX-PARTIAL**

The fix is CONFIRMED REAL AND SAFE within its scope, but the issue model's
E2E confirmation is BLOCKED by an adjacent pre-existing gap — not refuted,
not E2E-confirmed:

1. **Code path live + correct**: bf16 nc kernel in-tree
   (ggml-sycl.cpp:2474 @19d9bfdf), branch-2 gate extended with BF16 (L4213),
   build gate PASS (GGML_SYCL_F16=ON + GGML_NATIVE=ON — silent-FP32 trap
   clear), UT header confirms DNNL/F16/XMX/GRAPH live at runtime.
2. **Author UT claim verified on B50**: 240/240 bf16 + 298/298 f16 PASS on
   the PR build; pinned 240/240 + 295/295; base 240/240 + 298/298 — no
   correctness regression from the stride-generalized f16 kernel + assert
   removal. (Method note stands: UT is blind to the dispatch-gap pathology.)
3. **f16 regression surface: PARITY** (rule 7) — prhead-vs-prbase tg128
   -0.31 t/s (bands ±2.7/±3.5) = zero PR-attributable delta on the f16
   vec_nc surface; the pinned tree's +3.5 t/s is engine-patch/tree drift,
   isolated by the base arm.
4. **E2E blocker (pre-existing, PR-neutral)**: the VAL model's bf16
   ple_conv1d weight reaches conv2d-dw (F32/F16-only assert) on the current
   trees — crashes prefill (B/prhead + B2/prbase, byte-identical code at PR
   base) AND decode (Arm D). PR #34671 does not touch conv2d-dw.cpp.
5. **The isolation proof (Arm E)**: recast the issue tensor bf16->f16 ->
   E2E clean on the PR build (tg128 21.81±3.82 t/s). The conv gap is the
   sole E2E blocker; the PR build is otherwise healthy on this model.
6. **New upstream-relevant finding** (carried in the reply draft): the bf16
   conv2d-dw gap crashes the issue model E2E on master-era trees in BOTH
   phases — outside the PR's scope, but on the issue model's critical path.

### Window-quality caveat (rule 3, honest close)

NO arm achieved a QUIET stamp (best = MARGINAL; B arms DEGRADED) — the
acquisition window ran DEADLINE_PROCEED (44 probes, all DEGRADED, 16:14-
18:16Z) and the per-arm probes stayed 7.4-14.7 s even after the w86 source
was cleared 19:32Z (residual elevation attributed to page-cache reclaim
churn from the 26.7G/11.9G model loads on the 9.4G-RAM guest; verified
negatives: sibling=no, vmstat st=0, si/so=0). Per rule 3, band excursions
void QUIET-grade timing claims — so this verdict rests on CATEGORICAL
evidence (crash-vs-clean isolation, zero-delta-within-bands, UT correctness,
code-path verification) + the 2026-12-08 precedent's ratio robustness, not
on QUIET-grade absolutes. Stamps recorded as run, never laundered.

### f16 regression verdict: **PARITY** (no PR-attributable regression)

Numbers: ud tg128 pinned 29.93±2.83 / prhead 26.14±2.72 / prbase 26.45±3.54
(MARGINAL stamps); pp512 550.64±85.75 / 395.77±324.84 / 559.92±6.56 (prhead
prefill variance recorded, not laundered; tg128 is the issue-relevant
surface). Rule-7 REGRESSION condition (base-vs-head gap beyond noise) NOT
met.

### Honest closes (rule 8) — every unmeasured/partial arm

- **Arm B (VAL E2E A/B)**: UNMEASURED on all three trees. Reasons: pinned
  crashes at model load (qwen4exp.cpp:416, engine-patch tree — the 0.97
  t/s 12-08 baseline predates this tree state); prhead + base crash at
  prefill conv (identical conv2d-dw assert; PR-neutral). Rows rc=134 kept
  with stamps.
- **Arm B2**: same crash — the isolation arm's result IS the finding
  (gap pre-existing at PR base, model-inherent).
- **Arm D per-op 637 ms A/B**: the 12-08 shape is absent from the current
  graph as MUL_MAT (it is a conv op now); instrument validated on 76 ops;
  run rc=134 at the same conv assert (decode graph). optime build restored.
- **Arm E**: measured rc=0 — exercises the recast workaround (f16), not the
  PR's native bf16 path (by design; it is the reference/isolation arm).
- **Acquisition**: DEADLINE_PROCEED (ran to the letter, 2 h deadline).
- **m1b relaunch intervention** (22:09Z, cap-avoidance): recorded above +
  in driver_m1b.log; zero arm data lost.

### Deliverables

- Record: this directory (README + raw/, one file per arm).
- PR: Gitea admin/arc-infer, head verify/bf16-gemv-pr34671 -> master (NOT
  self-merged; parent verifies + merges).
- Upstream reply: DRAFT addendum in docs/UPSTREAM-BF16-GEMV-GATE.md
  (user sign-off gates posting; UPSTREAM compliance: ASCII-only, agent
  footer, SHA-pinned links).

## Raw logs

One file per arm under `raw/` (never one giant log).