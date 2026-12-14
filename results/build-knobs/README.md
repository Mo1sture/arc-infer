# Build/runtime knob probes — B50 (branch `build/knobs`, 2026-12-14)

**Question** (research digest lever #4, docs/FRESH-LEVERS-20261213.md): do the
build/runtime knobs move the B50 engine?

- **(a) AOT spir64_gen bmg-g21 large-GRF build** — the current build is JIT
  (`GGML_SYCL_DEVICE_ARCH` empty); the tree CMakeLists (ggml-sycl, lines
  252-305) carries the spir64_gen AOT path with
  `-ze-opt-enable-auto-large-GRF-mode` (IGC picks the GRF size per kernel —
  the 256-register file feeds f16/bf16 to dpas with zero decode step, fewer
  ESIMD spills). **MODELLED +0-10% decode** (digest; not measured on B50).
- **(b) `GGML_SYCL_XMX_MAX_COLS=0`** — MoE prefill. **MEASURED B70** (issue
  #31068, Q5_K_M): 1122→1747 t/s @32K (+55%) — the multi-column XMX MMVQ path
  (#29864) regressed MoE prefill; MAX_COLS=0 turns it off, keeping single-column
  XMX (decode-neutral on B70: 53.5 vs 53.1).
- **(c) `SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1`** (+ the
  `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1` variant) — host-submit overhead on
  the N100. **MODELLED +0-5%** (digest).

**Verdict**: PLACEHOLDER — filled from arm_index.csv.

**Verdict grade**: PLACEHOLDER.

## Stack pin

- guest tree `~/llama.cpp_mainline` **3fa2d131d** (branch `gate-up-merge`;
  b13016 base) — the control build `build-sycl` (libggml-sycl sha
  `6cfcaf1b416650a5` — the SAME binary the KV-quant lane froze; w0 re-stamps
  the window on THIS build; the 45.16/741.44 anchor was 653ee8573
  pre-gate-up-merge — the ngram lane stamped w0 45.09 on this build state,
  -0.16% vs anchor)
- control build flags: `GGML_SYCL=ON GGML_SYCL_F16=ON GGML_NATIVE=ON
  GGML_SYCL_GRAPH=ON GGML_SYCL_HOST_MEM_FALLBACK=ON GGML_SYCL_SUPPORT_XMX=ON
  GGML_SYCL_DNN=ON GGML_SYCL_TARGET=INTEL`, `GGML_SYCL_DEVICE_ARCH` EMPTY (JIT),
  icx/icpx 2026.1, CMAKE_BUILD_TYPE=Release
- AOT build `build-aot`: the SAME flags + **`-DGGML_SYCL_DEVICE_ARCH=bmg-g21`**
  (B50 = Battlemage G21, lspci 8086:e212; ocloc device list confirms bmg-g21).
  Build env fixes needed on this box: `intel-ocloc` 26.40.40196.15-1~26.04~ppa1
  installed via apt (the oneAPI 2026.1 compiler install shipped WITHOUT ocloc —
  icpx warned "ocloc tool could not be found"; the apt pkg matches the
  compute-runtime generation) + `llvm-foreach` from
  `compiler/2026.1/bin/compiler/` added to PATH (icpx's AOT link step invokes
  it; not on the setvars PATH). CMake evidence: "spir64_gen AOT:
  -ze-intel-greater-than-4GB-buffer-required passed to ocloc" + "XMX dequant-
  GEMM sub-group size 16".
- compute-runtime 26.40.40196.15-1~26.04~ppa1, Level Zero 1.34.0, kernel
  7.0.0-48-generic, host kvm-host (ASRock N100M + `-cpu host` passthrough), B50
  card1 xe driver, PL1 15W runtime + TAU 128s (the 2026-12-12 tuned host)
- model Qwen4-35B-A3B-UD-IQ2_XXS (qwen4exp: 256 experts top-8, routed
  gate/up IQ2_XXS + down IQ2_XS, shared expert Q8_0)

## Protocol

- Vehicle: **llama-bench anchor form** `-ngl 99 -fa 1 -p 512 -n 128 -r 3` for
  every knob arm (the 45.16/741.44 anchor form — REPS=3 mean±std); depth pair
  `-p 32768 -n 128 -r 3` (the B70-comparable 32K shape for the MAX_COLS
  question).
- Arm matrix (rotation cancels drift): w0-ctrl → round1 [aot, maxcols0, immcmd,
  immcmdrelax] → round2 reversed [immcmdrelax, immcmd, maxcols0, aot] → round3
  [aot, maxcols0, immcmd, immcmdrelax] → d32k-ctrl + d32k-maxcols0 → w0-ctrl-2.
  One -b2 pre-registered re-run per violator (max 2).
- Knob arms are SAME-BINARY (build-sycl) env knobs — the F-EP2 knob precedent;
  the AOT arm is the only cross-binary arm (build-aot vs build-sycl, same tree,
  same flags except DEVICE_ARCH — the build axis IS the variable).
- Discipline = scripts/int2_e2e_ab.sh + the KV-quant lane's mesh: probe pre/post
  every arm, QUIET ≤6.2s classes, sibling mesh + self-exclusion, 12-CONSECUTIVE-
  QUIET acquisition + sibling clear at both points, all-arms-QUIET band, control
  gates (≥15 t/s, drift ≤10%, w0 floor 40).
- Sibling lane: the KV-quant campaign (arc-infer-kv) ran co-scheduled — its
  depth arms (98304 ctx) hit a MARGINAL violator while my AOT build compiled
  (nice 19); I SIGSTOP-paused the build tree for its three 98304 arms (its -b2
  re-run then read 43.64 t/s QUIET — clean replacement), resumed after the last
  depth arm. Overlap stamped per arm, not auto-voiding (the bar decides).

## Results

PLACEHOLDER — tables filled from arm_index.csv + raw logs.

## Verdicts

PLACEHOLDER.

## Raw artifacts

- guest `~/arc-infer-build-knobs/` (ab_driver.log, build_aot_driver.log,
  build-aot.log, ab/{stack.txt, window_class.txt, arm_index.csv, probes.log,
  progress.log, campaign_flags.txt, smoke_*.log, <arm>.log})
- scripts: `scripts/build_knobs_aot.sh` (the AOT build) +
  `scripts/build_knobs_ab.sh` (the campaign) — committed on this branch
