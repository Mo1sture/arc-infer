# PACKAGING — the install/packaging recipe + the formalized release stamp

STATUS: SKELETON (operator-docs + packaging lane, 2026-12-17; docs/PLAN.md
decision log 13:5xZ dispatch entry). Grows in follow-up commits; every
quantitative claim cites its committed record (file + section).

Built from memo §5 (docs/PRODUCT-CONSOLIDATION-20261216.md §5, lines 391-475)
+ the §7.2 ratifications 4a (repo + scripts + docs + formalized release stamp,
NO binary packaging) and 5a (publish the censored measured ledger at release —
the §6 list, as a release-time action list).

## 1. What ships / what does NOT (the product surface)

[STUB — memo §5 lines 393-427. Ships: the serving profiles (scripts/data/
serving_profiles/*.yaml — the only launch surface), the operator docs (this
set + OPERATOR.md), the campaign/verification scripts (run_baseline.sh,
eval_harness.py, serving_dev.sh, engine_slice.sh, the campaign drivers, the
probe-gated window acquisition pattern), the pinned-tree recipe (§2-§5 below).
NOT ships: kernel-lab/ (internal validation tooling), internal campaign
scratch (guest ~/arc-infer-* OUT trees, scripts_tmp/), orchestration state.]

## 2. Tree-pin of record + production lineage stamps

[STUB — memo §5 lines 429-438. Stock pin of record: 0570c9701 =
b12992-1-g0570c9701 (docs/BASELINE.md pinned-stack table; the determinism-
bisect stock reference). Production lineage stamps: b2f3b8b0d (branch
fep2-codebook-dot + the W4/T-flip/master-flip working stack — the #90/#91
records), 3fa2d131d (branch gate-up-merge — kv-quant/kv-q4/ngram-spec
records), 99b823190 (branch fusion/stage1 — w4-remaining-cells), ec56d6506 =
b12992-27 (branch fp16/packed-2bit — the bf16-gemv pinned control: 27
engine-patch commits on the b12992 base).]

## 3. The patch-series subset for the release

[STUB — memo §5 lines 439-446. The release recipe = base pin + the series
subset matching the frozen knob matrix: engine-patches/ (0001-0005 router-
fused op + 0006-0008 fusion stage1-3) + engine-patches-sparsefa/ +
engine-patches-moecore/ (the moecore-for-fused-router piece). The held-off
knobs' series ship as patches but stay default-off: engine-patches-fep1/,
-fep2/, -int2/, -fp16m/, -mtpdv/, -rtindexer/ (each with its adoption-hold
record citation).]

## 4. Build-flag recipe + the silent-FP32 trap

[STUB — memo §5 lines 447-462. icx/icpx 2026.1.1 (20260724), cmake 4.2.3, the
full flag list (GGML_SYCL=ON GGML_SYCL_F16=ON GGML_NATIVE=ON
GGML_SYCL_SUPPORT_XMX=ON + GGML_SYCL_GRAPH=ON, GGML_SYCL_DNN=ON,
GGML_SYCL_TARGET=INTEL, GGML_SYCL_HOST_MEM_FALLBACK=ON, GGML_CCACHE=ON,
GGML_LLAMAFILE=ON, GGML_CPU=ON; LLAMA_BUILD_SERVER/TOOLS=ON — results/
bf16-gemv-pr34671/README.md stack pin mirrors the control CMakeCache).
THE SILENT-FP32 TRAP section: GGML_SYCL_F16=ON REQUIRED — the FP32 default
costs ~39% pp512 (705 -> 432) invisible in decode-only checks; verify
GGML_SYCL_F16:BOOL=ON in CMakeCache before trusting any number; pair with
-cpu host passthrough (libggml-cpu 0 -> 46,260 AVX2 instrs); oneAPI
setvars.sh sourcing with the set +u/-u wrap (the unbound-variable silent-death
class); the Vulkan ICD pin (VK_ICD_FILENAMES) for the Vulkan path.]

## 5. Model artifact recipe

[STUB — memo §5 lines 463-470 + docs/MODEL.md. UD-IQ2_XXS split GGUF: part
00001-of-00002 = the ~11 GiB body (bench + serving), part 2 = the PLE n-gram
table (~11.5 GB IQ4_NL, host-resident in serving via -ot
per_layer_token_embd=CPU + --ple); the docs/MODEL.md identity table; the
split-topology converter requirements (PLE-only part-2 + exact split.* KV
types — docs/QUANT-CO-DESIGN.md Recommendations #4; the loader-contract traps;
scripts/val_split_ple.py).]

## 6. Operational traps worth operator visibility

[STUB — curated from the records + the project skill's pitfall ledger, each
row cited: the wedge classes (USM host-pointer fault; the TIMEOUT-class
model-load wedge — guest-side recovery futile, host-side power cycle + the
verification ladder); the lib-vs-exe sha tracking (shared-lib pattern — an
exe-only grep is the recorded false-negative class); the census instrument
limits (llama-server emits no SCHED_DEBUG dumps); the GPU preflight rule
(RUN a trivial kernel — binding + enumeration prove ALIVE, not EXECUTING);
the env-knob scoping rule (export inside the detached launcher); the explicit-
PID discipline (never pkill -f).]

## 7. The FORMALIZED RELEASE STAMP (the release identifier)

[STUB — memo §5 lines 471-475 (§7.2 4a). The stamp = (tree pin + patch-series
subset + build flags + model sha256 + stack stamp) — the discipline every
record already uses (stack.txt; scripts/run_baseline.sh stamps automatically;
docs/BASELINE.md). Concrete stamp template + a worked example citing
results/batch-first/raw/run-20261216/stack.txt (the LIVE-collected precedent:
never pinned from docs). No new versioning machinery needed — formalize the
stamp as the release identifier.]

## 8. Public-narrative scope (§7.2 5a — release-time action list)

[STUB — memo §6 (lines 477-529) + §7.2 item 5a. The censored-ledger list as
a release-time ACTION list (the parent runs scripts/censor_public.sh after
merges — this lane pushes nothing to GitHub): the measured ledger items that
can be honestly claimed in censored form (the anchor + the retired-criterion
honesty signal; the W4 ladder; the capacity findings + the 2.0x refutation;
the workload-class spec result + the prose/JSON neutrality; the composite +
the MTP-off answer + the determinism contract; the closed-negative ledger as
an honesty feature; the upstream engagement #34322/#34671/#34941) + what
stays internal (LAN IPs/paths/hostnames; orchestration state; host-ops detail;
raw per-arm CSVs carrying host paths; the morning-brief/steering history).]