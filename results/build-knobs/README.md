# Build/runtime knob probes — B50 (branch `build/knobs`, 2026-12-14)

**Question** (research digest lever #4, docs/FRESH-LEVERS-20261213.md): do the
build/runtime knobs move the B50 engine?

- **(a) AOT spir64_gen bmg-g21 large-GRF build** — the production build is JIT
  (`GGML_SYCL_DEVICE_ARCH` empty); the tree CMakeLists (ggml-sycl lines
  252-305) carries the spir64_gen AOT path with
  `-ze-opt-enable-auto-large-GRF-mode` (IGC picks the GRF size per kernel —
  the 256-register file feeds f16/bf16 to dpas, fewer ESIMD spills).
  **MODELLED +0-10% decode** (digest; unmeasured on B50).
- **(b) `GGML_SYCL_XMX_MAX_COLS=0`** — MoE prefill. **MEASURED B70** (issue
  #31068, Q5_K_M): 1122→1747 t/s @32K (+55%) — the multi-column XMX MMVQ path
  (#29864) regressed MoE prefill; MAX_COLS=0 turns it off while keeping
  single-column XMX (decode-neutral on B70: 53.5 vs 53.1).
- **(c) `SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1`** (+ the
  `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1` variant) — host-submit overhead on
  the N100. **MODELLED +0-5%** (digest).

**Verdict**: **all three knobs stay as-is — none converts.**

- **(a) AOT: decode NEUTRAL (-0.25%), prefill weak-positive (+1.50%, 3/3
  samples above both w0 samples, ~1σ — report-only).** The modelled +0-10%
  steady decode gain does NOT materialize: the decode graph is dispatch- +
  bandwidth-bound, not ESIMD-compute-bound (the 256-reg/spill argument doesn't
  bite at tg128). The AOT effect that IS real: **first-run JIT-compile
  elimination** — single-rep smoke tg8 44.37 (AOT) vs 31.42 (JIT) / pp512 770.94
  vs 656.41; at the -r 3 anchor form (warmup absorbs the JIT step) it washes
  out. Serving angle: AOT removes the first-request JIT compile (cold-start
  latency) — the one place it wins. Build cost: ~100 min (ocloc link) vs ~25
  min JIT. **ADOPTION: keep JIT as the default build; AOT = optional
  cold-start build. No engine change (the tree path works as-is).**
- **(b) MAX_COLS=0: NEUTRAL overall.** pp512 -1.43% (3 samples 726.83-743.75);
  tg128 mean -4.77% dragged by one 39.65 outlier (median 43.77 = -1.7%);
  the B70-comparable 32K depth pair reads **+4.87%** (584.79→613.26, single
  pair — suggestive, not reproducible within the campaign). The B70 +55% does
  NOT convert, for the source-verified reason: the multi-column XMX MMVQ type
  list is **Q2_K..Q8_0 only** (common.hpp `ggml_sycl_xmx_supports_type`) —
  this model's routed experts are **IQ2_XXS/IQ2_XS**, NOT covered → the
  regressed path never fires here; MAX_COLS=0 only shifts the shared-expert
  Q8_0 single-column XMX MMVQ to the regular MMVQ. The 32K +4.9% single pair
  is the honest upside note (the B70 regression shape lives at 32K, where the
  per-ubatch expert token count lands in the 2-80 column range).
- **(c) immediate command lists: decode NEGATIVE-lean, prefill neutral.**
  tg128 mean -5.91% over 4 samples (41.09/38.03/44.95/43.49 — high variance,
  median -5.05%; two samples clearly below w0, one neutral). pp512 -1.05%
  (neutral). The modelled +0-5% does not convert — on this dispatch-bound
  (~1,900 dispatches/tok) graph the direct-submit path does not pay on the
  N100. **Relaxed-allocation variant (immcmdrelax): decode neutral (-0.34%,
  3 valid samples 44.10-44.89) + memory-pressure symptoms on the 16 GB card**
  — one transient OOM crash (rc=134, UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY in
  the pad memset; the post-campaign re-run passed clean: 44.10/731.68) + one
  outlier arm (pp512 478.15, wall 149 s vs the ~40 s norm). Keep defaults
  (both envs unset).

**Verdict grade**: **QUIET, verdict-grade YES.** Acquisition 03:52:05Z —
12 consecutive QUIET probes (3.49-4.26 s, dips 12/12, sibling clear at both
points, sib_waits=0). All 18 arms probe-post QUIET (3.50-4.82 s), **zero
violators** (campaign rc=0). Control gates PASS: w0 anchor **44.52 ± 0.11
t/s** (44.44/44.60 — ≥40 floor; the 45.16 anchor was 653ee8573 pre-gate-up-
merge — this build state reads 43.76-45.09 across lanes: KV w0 43.76, ngram
w0 45.09, mine 44.52 — consistent band), drift **0.36%** (≤10%).

## Stack pin

- guest tree `~/llama.cpp_mainline` **3fa2d131d** (b12992-24; branch stamp at
  campaign start `fused/latency-roles`, same commit as `gate-up-merge` — the
  tree HEAD did not move during the campaign)
- control build = **frozen snapshot** `~/arc-infer-build-knobs/bin-snapshot-jit`
  (libggml-sycl sha `6cfcaf1b416650a5` — the SAME binary the KV-quant lane
  froze; the ne00-fix lane rebuilt build-sycl mid-campaign (lib `59d339a724969c96`,
  dmmv stream_gemv gate ncols→ne00) — the snapshot keeps the A/B clean against
  it; cross-references: KV w0 43.76, ngram w0 45.09 on this build state)
- control flags: `GGML_SYCL=ON GGML_SYCL_F16=ON GGML_NATIVE=ON GGML_SYCL_GRAPH=ON
  GGML_SYCL_HOST_MEM_FALLBACK=ON GGML_SYCL_SUPPORT_XMX=ON GGML_SYCL_DNN=ON
  GGML_SYCL_TARGET=INTEL`, `GGML_SYCL_DEVICE_ARCH` EMPTY (JIT), icx/icpx 2026.1,
  Release
- AOT build `build-aot`: the SAME flags + **`-DGGML_SYCL_DEVICE_ARCH=bmg-g21`**
  (B50 = Battlemage G21, lspci 8086:e212; ocloc device list confirms bmg-g21).
  libggml-sycl sha `8c4f81dccdaa139b`. Box-env fixes needed (recorded, NOT tree
  changes): **`intel-ocloc` 26.40.40196.15-1~26.04~ppa1 installed via apt** (the
  oneAPI 2026.1 compiler install shipped WITHOUT ocloc — icpx warned "ocloc tool
  could not be found"; the apt pkg matches the compute-runtime generation) +
  **`llvm-foreach` from `compiler/2026.1/bin/compiler/` added to PATH** (icpx's
  AOT link step invokes it; not on the setvars PATH). CMake evidence stamped in
  stack.txt: "spir64_gen AOT: -ze-intel-greater-than-4GB-buffer-required passed
  to ocloc" + "XMX dequant-GEMM sub-group size 16". Build notes: the ESIMD-heavy
  mmvq.cpp OOM-killed the first two attempts (-j3/-j2 on the 9.1G box with the
  KV lane's bench resident) — -j1/nice-19 passed; the spir64_gen link (ocloc
  device-image merge) ran ~35-40 min.
- compute-runtime 26.40.40196.15-1~26.04~ppa1, Level Zero 1.34.0, kernel
  7.0.0-48-generic, host kvm-host (ASRock N100M, `-cpu host` passthrough), B50 card1
  xe driver, PL1 15W runtime + TAU 128s (the 2026-12-12 tuned host)
- model Qwen4-35B-A3B-UD-IQ2_XXS (qwen4exp: 256 experts top-8, routed gate/up
  IQ2_XXS + down IQ2_XS, shared expert Q8_0 — the type-coverage fact behind
  the MAX_COLS verdict)

## Protocol

- Vehicle: **llama-bench anchor form** `-ngl 99 -fa 1 -p 512 -n 128 -r 3` for
  every knob arm (the 45.16/741.44 anchor form — REPS=3 mean±std); depth pair
  `-p 32768 -n 128 -r 3` (the B70-comparable 32K shape for the MAX_COLS
  question).
- Arm matrix (rotation cancels drift): w0-ctrl → round1 [aot, maxcols0, immcmd,
  immcmdrelax] → round2 reversed [immcmdrelax, immcmd, maxcols0, aot] → round3
  [aot, maxcols0, immcmd, immcmdrelax] → d32k-ctrl + d32k-maxcols0 → w0-ctrl-2.
  Post-campaign manual re-runs (quiet probes, no sibling activity): immcmd-4
  (4th decode sample) + immcmdrelax-3b (OOM-crash confirm — passed clean).
- Knob arms are SAME-BINARY (frozen snapshot) env knobs — the F-EP2 knob
  precedent; the AOT arm is the only cross-binary arm (build-aot vs snapshot,
  same tree, same flags except DEVICE_ARCH — the build axis IS the variable;
  both pre-ne00-fix, so the dmmv gate fix is not a confound).
- Discipline = scripts/int2_e2e_ab.sh + the KV-quant lane's mesh: probe pre/post
  every arm, QUIET ≤6.2s classes, sibling mesh + self-exclusion, 12-CONSECUTIVE-
  QUIET acquisition + sibling clear at both points, all-arms-QUIET band, control
  gates (≥15 t/s, drift ≤10%, w0 floor 40).
- Sibling coordination (stamped, not auto-voiding): the KV-quant lane's 98304
  depth arms hit a MARGINAL violator while my AOT build compiled — I
  SIGSTOP-paused the build tree for its three 98304 arms (its -b2 re-run then
  read 43.64 t/s QUIET — clean replacement), resumed after. The ne00-fix lane's
  build-sycl rebuild ran co-scheduled (its clang/make processes are stamped via
  the sibling mesh; the frozen snapshot absorbed the binary swap).

## Results (QUIET verdict-grade window; t/s ± dev over 3 reps; w0 ref = 44.52 tg / 746.07 pp)

| arm | tg128 | pp512 | note |
|---|---|---|---|
| w0-ctrl / w0-ctrl-2 | 44.44 / 44.60 | 746.62 / 745.52 | window anchor, drift 0.36% |
| aot-1/2/3 | 44.97 / 43.38 / 44.88 | 759.33 / 761.55 / 750.81 | **tg -0.25% / pp +1.50% NEUTRAL** |
| maxcols0-1/2/3 | 43.76 / 43.78 / 39.65 | 743.75 / 726.83 / 735.62 | tg -4.77% mean (outlier-dragged; median -1.7%) / pp -1.43% NEUTRAL |
| immcmd-1/2/3/4 | 41.09 / 38.03 / 44.95 / 43.49 | 743.68 / 753.93 / 720.85 / 734.66 | tg -5.91% mean NEGATIVE-lean / pp -1.05% NEUTRAL |
| immcmdrelax-1/2/3b | 44.11 / 44.89 / 44.10 | 478.15* / 735.71 / 731.68 | tg -0.34% NEUTRAL / pp -1.66% excl. outlier; -3 crashed (OOM, rc=134) |
| d32k-ctrl / d32k-maxcols0 | 44.45 / 43.39 | **584.79 / 613.26 (pp32768)** | **+4.87% single pair** (B70-comparable shape; suggestive) |

\* immcmdrelax-1 pp512 478.15 = outlier (wall 149 s vs the ~40 s norm);
immcmdrelax-3 rc=134 (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY, transient — 3b
re-ran clean). Smoke (single-rep, -n 8): JIT tg8 31.42 / pp512 656.41 vs AOT
tg8 44.37 / pp512 770.94 — the first-run JIT-compile step AOT eliminates.

## Verdicts (flip bar ±3%; MEASURED unless labelled)

| knob | decode (tg128) | prefill (pp512/32K) | verdict |
|---|---|---|---|
| AOT spir64_gen bmg-g21 | -0.25% (3 samples) | +1.50% (3/3 above w0, ~1σ) | **NEUTRAL** (cold-start win: first-run JIT step gone — MEASURED smoke; steady-state modelled +0-10% did NOT convert) |
| XMX_MAX_COLS=0 | -4.77% mean / -1.7% median | -1.43% @512; **+4.87% @32K single pair** | **NEUTRAL** (B70 +55% did not convert — IQ2_XXS outside the multi-column type list, source-verified; 32K pair = the honest upside note) |
| immediate cmd lists | -5.91% mean (4 samples, high variance) | -1.05% | **NEGATIVE-lean decode** (modelled +0-5% did not convert) |
| + relaxed alloc limits | -0.34% (3 valid) | -1.66% excl. outlier | NEUTRAL + 16 GB memory-pressure symptoms (1 transient OOM crash + 1 outlier) |

**Adoption**: no changes — JIT build stays default (AOT = optional cold-start
build; the box-env ocloc/llvm-foreach fixes are recorded, not tree changes);
MAX_COLS / immediate-cmd-lists / relaxed-limits stay at tree defaults (unset /
80 / unset). The lever-#4 row of the digest closes: **0 of 3 knobs converts on
B50/IQ2_XXS** — consistent with the dispatch-bound reality (the knobs attack
compute/submit, not the ~1,900-dispatch wall).

## Raw artifacts

- repo `results/build-knobs/raw/`: arm_index.csv (18 rows), probes.log,
  progress.log, stack.txt, window_class.txt (QUIET), campaign_flags.txt
  (violators=0, aot_armed=1), smoke_jit.log, smoke_aot.log
- guest `~/arc-infer-build-knobs/`: ab_driver.log, build_aot_driver.log,
  build-aot.log (the full AOT build incl. the OOM attempts), ab/ (per-arm logs,
  OUT-1-style), bin-snapshot-jit/ (the frozen control)
- scripts: `scripts/build_knobs_aot.sh` (the AOT build) +
  `scripts/build_knobs_ab.sh` (the campaign) + `scripts/build_knobs_verdict.py`
  (the verdict computation) — committed on this branch
