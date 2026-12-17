# PACKAGING — the install/packaging recipe + the formalized release stamp

STATUS: SKELETON (operator-docs + packaging lane, 2026-12-17; docs/PLAN.md
decision log 13:5xZ dispatch entry). Grows in follow-up commits; every
quantitative claim cites its committed record (file + section).

Built from memo §5 (docs/PRODUCT-CONSOLIDATION-20261216.md §5, lines 391-475)
+ the §7.2 ratifications 4a (repo + scripts + docs + formalized release stamp,
NO binary packaging) and 5a (publish the censored measured ledger at release —
the §6 list, as a release-time action list).

## 1. What ships / what does NOT (the product surface)

**What ships** (memo §5 lines 393-417):

1. **Serving profiles** — `scripts/data/serving_profiles/*.yaml` (the ONLY
   launch surface, docs/SERVING.md §3-4): `serving-dev.yaml` (productized
   single-stream, port 8120) + `slice-parity.yaml` (the regression anchor) +
   the §1 frozen profile set (`serve-product` / `serve-latency` /
   `serve-code` / `serve-longctx`, ports 8128/8129/8133/8134 — this lane) +
   the serve-batch family (8123-8127, lane C — results/batch-first/README.md
   §"Profile implementation"). Profiles carry the env allowlist with
   per-knob `pending|validated|rejected` status fields (docs/SERVING.md §7) —
   validation state is versioned data (a status flip is a one-line profile
   edit + commit).
2. **Operator docs** — the §2 outline set as implemented: docs/OPERATOR.md
   (knob-semantics table, determinism contract, capacity map, performance
   map, known-issues ledger) + this doc (the install/packaging recipe + the
   release stamp) + docs/RELEASE-GATES.md (the verification-gate spec), built
   on docs/SERVING.md + docs/ENGINE-SLICE.md + docs/MODEL.md +
   docs/BASELINE.md (the stack pin of record) + the memo's maps
   (docs/PRODUCT-CONSOLIDATION-20261216.md §2).
3. **Campaign/verification scripts** — the measurement + verification
   toolkit: scripts/run_baseline.sh (the stamped-baseline convention),
   scripts/eval_harness.py (ppl/determinism/compare/smoke/mtp-sample
   verdicts), scripts/serving_dev.sh (validate/serve/smoke/stop/handoff),
   scripts/engine_slice.sh, the campaign drivers (campaign_allover_launch.sh
   + parse, w4ext_*, ngram_spec_ab.sh, ngram_product_ab.sh, kv_q4_*,
   batch_first_campaign.sh + batch_first_verdict.py), and the probe-gated
   window acquisition pattern (the sha256-1GB probe discipline the records
   stamp — results/batch-first/PRE-REGISTRATION.md §1-§2).
4. **The pinned-tree recipe** — the engine-patches*/ series (§3) + the
   build-flag recipe (§4) + the model artifact recipe (§5; converter
   toolchain: scripts/convert_s1_validate.py / convert_s2_select.py /
   emit_split_gguf.py + the validators gguf_validate.py /
   vet_dispatch_coverage.py — the artifact-side gates, docs/CONVERTER.md).

**What does NOT ship (internal)** (memo §5 lines 419-427):

- `kernel-lab/` — the internal lab harness (exact-GGML-dequant microbench +
  runner scripts): validation tooling, not product surface.
- Internal campaign scratch — guest `~/arc-infer-*` OUT trees, `scripts_tmp/`;
  the committed `results/*/raw/` evidence trees stay repo records (committed)
  but are not part of the install surface.
- Orchestration state — PLAN.md decision-log mechanics, worktree layout,
  watchdog/heartbeat machinery — project state, not product.

## 2. Tree-pin of record + production lineage stamps

The engine is a PATCHED llama.cpp tree; the versioning story is tree pins +
patch series + build flags + the release stamp (§7), not a packaged binary
(§7.2 4a ratified: repo + scripts + docs + formalized release stamp).

- **Stock pin of record**: `0570c9701` = b12992-1-g0570c9701 (docs/BASELINE.md
  pinned-stack table — "llama.cpp SYCL build | pin b12992-1-g0570c9701,
  icx/icpx, GGML_SYCL=ON GGML_SYCL_F16=ON"; the determinism-bisect stock
  reference — docs/SERVING.md §6.1 + results/2026-12-09-quiet-campaign/).
- **Production lineage stamps** (each record stamps tree + branch + build —
  memo §5 lines 433-438):

| stamp | branch / state | the records stamped on it |
|---|---|---|
| `b2f3b8b0d` | fep2-codebook-dot + the W4/T-flip/master-flip working stack (the W4 implementation + the #84 T-flip as an uncommitted working-tree stack on that base — the provenance convention: stamps cite tree+stack) | the #90/#91 records (results/sparse-fa-w4-master-flip/README.md §2 "Live tree: HEAD b2f3b8b0d"; results/sparse-fa-w4-ext/ + FRONTIER-MAP.md stack stamp) |
| `3fa2d131d` | gate-up-merge (GGML_FUSE_GATE_UP default ON — the dispatch-ceiling lane's committed expert gate+up merge) | the kv-quant / kv-q4 / ngram-spec records (results/kv-quant/README.md "Tree / build @ 3fa2d131d"; results/ngram-spec/README.md stack pin; the batch-first campaign stack.txt tree=b12992-24-g3fa2d131d) |
| `99b823190` | fusion/stage1 | results/w4-remaining-cells/README.md ("Tree @ 99b823190 branch fusion/stage1") — the 140k x1 +149.84% cell's tree |
| `ec56d6506` | fp16/packed-2bit = b12992-27 (b12992 + 27 engine-patch commits) | the bf16-gemv pinned control (results/bf16-gemv-pr34671/README.md — the pinned-control tree: 240/240 bf16 + 298/298 f16 UT class) |

- **The anchor cell's build stamp**: `653ee8573` (tag f16-avx2-baseline —
  results/2026-12-12-host-tuning-baseline/README.md addendum 2026-12-13:
  the 45.16±0.08 / 741.44±8.73 anchor was measured on this build). Note the
  sha identity worth carrying: `653ee8573` is ALSO the moecore series' 0005
  commit — "llama: GGML_MOE_PERSISTENT default OFF (tg128 A/B verdict NO-GO)"
  (engine-patches-moecore/README.md provenance) — i.e. the anchor was
  measured on a tree state carrying the persistent-MoE op present but
  DEFAULT-OFF, consistent with the frozen knob matrix (§1 of
  docs/OPERATOR.md). Both records cite the sha; the identity is stated as
  fact from them, not inferred beyond.
- **The stamp discipline** (docs/BASELINE.md): "Every benchmark run must
  stamp: llama.cpp pin, compute-runtime, Level Zero, kernel, host, UTC
  timestamp (scripts/run_baseline.sh does this automatically)" — the
  per-campaign stack.txt files are the live instances of this discipline
  (§7; results/batch-first/raw/run-20261216/stack.txt is the worked example).

## 3. The patch-series subset for the release

All series are repo-committed (format-patch form, each with a README
provenance — memo §5 lines 439-446). The release recipe (memo §5 line
444-446): **base pin + the series subset matching the frozen knob matrix —
"sparsefa + moecore-for-fused-router + the fusion stages"; the held-off
knobs' series ship as patches but stay default-off.** Directory mapping of
that phrasing: engine-patches-sparsefa/ + engine-patches-moecore/ +
engine-patches/ (the router-fused op 0001-0005 + the fusion stages
0006-0008).

### 3.1 The release subset (ships, in the frozen knob state)

| series | contents | provenance (README) | release state |
|---|---|---|---|
| `engine-patches/` | 0001-0005 GGML_OP_ROUTER_FUSED (the production fused MoE router op: core decl + CPU reference + SYCL fused_1wg kernel + gated llama emission + serial-guard fix) + 0006-0008 fusion stage1-3 (shexp router+indexer qk / expert gate+up merge / small-k stream GEMV + ssm b+a merge) | base 0570c9701; series branch engine-op-router-fused, 5 commits format-patched (engine-patches/README.md) | SHIPS — production lineage: the fused-router op is verdict-grade +7.4% tg128 (docs/KERNEL-FUSION.md); the composite's legA3 runtime-knob leg (+11.3%, carrying the entire composite) includes it (results/campaign-allover/README.md §2.3) |
| `engine-patches-sparsefa/` | the sparse-FA / QSA indexer series: W2 GGML_OP_TOP_K_MASK SYCL kernel + W3 deterministic index-order 3-pass compaction (the determinism contract + loud overflow guard) | base 324f4e7c2 on F-EP1 3f185857e on engine-op c0589dc8c lineage (merge-order rule: both prior commits stay intact); design of record docs/SPARSE-FA.md + results/sparse-fa-design/ (PR #52); implementation results/kernel-sparsefa-impl/README.md | SHIPS — the W4 sparse-FA class's foundation. The W4 variant + master-flip state (the #90 zero-config default-ON) must be PRESENT in the release build: the flip is a 2-line change captured as a committed delta diff + pre-flip snapshots (results/sparse-fa-w4-master-flip/evidence/master_flip.delta.diff; rollback recipe = restore snapshot + rebuild), applied over the working-stack convention (tree+stack provenance stamps, §2). Gate A (docs/RELEASE-GATES.md §1) verifies the zero-config state at release time — both default sites (static-init + env-fallback) |
| `engine-patches-moecore/` | 0001-0005 GGML_OP_MOE_PERSISTENT (the persistent MoE decode core: decl + CPU reference + SYCL persistent kernel + gated emission + the default-OFF A/B-verdict commit) | base 99b823190 (fusion/stage1); series branch persistent/moe-core; tip 653ee8573 = "GGML_MOE_PERSISTENT default OFF (tg128 A/B verdict NO-GO)" (engine-patches-moecore/README.md) | SHIPS as patches — runtime stays **DEFAULT-OFF** (the adoption-hold posture): B=1 serving measured NO-GO -6.7% (results/persistent-engine-core/); NOT-FIRED under batch decode — a B=1 lever (results/batch-first/README.md persistent-op cell); the env knob is in the serving allowlist with "ships available, never defaulted on" (scripts/serving_config.py ENV_KNOBS) |

### 3.2 The held-off series (ship as patches, stay default-off)

| series | contents | adoption-hold record (the default-off basis) |
|---|---|---|
| `engine-patches-mtpdv/` | 0001 MTP fused draft-verify kernel + 0002 head-skip-catchup | MTP is shipped as the OPT-IN latency mode only (serve-latency; §7.2 3a); the fused kernel is the production form when opted in (results/mtp-posture-memo/README.md §2.4/H-2) |
| `engine-patches-fep1/` | 0001 MMVQ IQ2_XXS dot uint64 grid-entry load reduction | F-EP1 — the composite's tree-delta leg is flat -2.3% (results/campaign-allover/README.md legA2) |
| `engine-patches-fep2/` | 0001 F-EP2-A codebook dot | adoption hold: verdict-grade +0.09% NEUTRAL, FLIP-GATE STAYS-OFF (results/fe-p2-e2e-r5/RESULTS.md) |
| `engine-patches-int2/` | 0001 native INT2 DPAS expert path + GGML_SYCL_INT2 knob | adoption hold: steady-set +0.73% < +3.0% flip gate => STAYS-OFF (kernel +123-151% lab win does not convert — the dispatch-bound lesson; results/int2-e2e/README.md) |
| `engine-patches-fp16m/` | 0001 fp16-packed 2-bit expert + GGML_SYCL_FP16M knob | kernel-level negative: ESIMD-bound routes -29.7% to -41.8% vs control, all shapes both passes (results/fp16-packed-2bit/README.md) |
| `engine-patches-rtindexer/` | 0001-0003 GGML_OP_RT_INDEXER + Vulkan RT backend (Intel RTU ray query) + llama integration (GGML_RT_INDEXER knob) | opt-in, E2E NEUTRAL -0.5% @ tg128 (QUIET 12/12 verdict-grade; results/rt-sparse-attn-engine/) |

The governance rule these rows encode (memo §0; docs/OPERATOR.md §1.2):
component-proven kernels with undemonstrated or verdict-grade-NEUTRAL E2E
effects stay behind opt-in knobs with default OFF (the merge-before-adoption
pattern) — their series ship so the knobs remain available for re-measurement,
never defaulted on.

### 3.3 Apply mechanics (the series READMEs' conventions)

- Apply with `git am` (format-patch form); the READMEs carry the commit
  provenance (shas + messages) for regeneration.
- **cmake re-configure is REQUIRED after adding sources**: ggml-sycl's
  CMakeLists uses `file(GLOB *.cpp)` at configure time — new sources land
  only at configure time (verified: build.make carries the moe-persistent
  references after re-configure — engine-patches-moecore/README.md build
  notes; the engine-patches/ README's build note is the precedent).
- The `GGML_OP_COUNT` static asserts (ggml.c) pin the op count — bumped
  102 -> 103 by the moecore 0001 (an op-count assert failure is the
  signature of a series applied without the count bump).
- Shared-lib provenance rule: when a source flip lands in libggml-sycl.so,
  the EXE sha is UNCHANGED by design — track the LIB sha separately, and run
  knob-string censuses on the LIB (an exe-only grep is the recorded
  false-negative class: the #90 census read exe=0 / lib=8 —
  results/sparse-fa-w4-master-flip/README.md §4).

## 4. Build-flag recipe + the silent-FP32 trap

**Toolchain** (docs/BASELINE.md pinned-stack table + the bf16-gemv control
record): icx/icpx **2026.1.1 (build 20260724)**, cmake **4.2.3**,
CMAKE_BUILD_TYPE=Release.

**The flag recipe** (memo §5 lines 447-452; mirrored from the control
CMakeCache — results/bf16-gemv-pr34671/README.md "Build flags"):

```
GGML_SYCL=ON GGML_SYCL_F16=ON GGML_NATIVE=ON GGML_SYCL_SUPPORT_XMX=ON
GGML_SYCL_GRAPH=ON GGML_SYCL_DNN=ON GGML_SYCL_TARGET=INTEL
GGML_SYCL_HOST_MEM_FALLBACK=ON GGML_CCACHE=ON GGML_LLAMAFILE=ON
GGML_CPU=ON GGML_VULKAN=OFF GGML_CUDA=OFF
LLAMA_BUILD_SERVER=ON LLAMA_BUILD_TOOLS=ON LLAMA_BUILD_TESTS=ON
```

(The control record also lists the PR-build deviations LLAMA_BUILD_UI=OFF /
LLAMA_BUILD_EXAMPLES=OFF — recorded there, not part of the production
recipe.) Note: `GGML_SYCL_GRAPH=ON` is a COMPILE-time flag (graph support
compiled in); the RUNTIME knob `GGML_SYCL_ENABLE_GRAPH` stays OFF — the
graph-capture claim was refuted verdict-grade (docs/SERVING.md §7 UPDATE
2026-12-09; docs/OPERATOR.md §1.1). Build flags are not runtime knobs
(docs/OPERATOR.md §1.2).

### 4.1 THE SILENT-FP32 TRAP (the install doc's mandatory warning)

- **`GGML_SYCL_F16=ON` is REQUIRED for prefill.** cmake's default is FP32,
  which costs **~39% on pp512 (705 -> 432) while tg128 (decode) looks
  fine** — a build that silently drops the flag regresses prefill badly and
  is INVISIBLE in a decode-only check (results/2026-12-12-host-tuning-
  baseline/README.md addendum: "The mid-investigation pp512 'regression'
  (705->432) was purely the FP32/FP16 flag (F16=OFF), not the build or the
  CPU"; llama.cpp SYCL.md: "FP16 recommended"; memo §5 lines 453-459 — the
  trap is a build-flag trap, not a knob).
- **VERIFY `GGML_SYCL_F16:BOOL=ON` in CMakeCache before trusting any
  number** (the verification step; the same addendum + memo §5 line 458).
- **Pair with `-cpu host` passthrough** for the AVX2/faster-dispatch path:
  the passthrough removed the emulation tax and AVX2 sped the CPU dispatch
  path (libggml-cpu 0 -> 46,260 AVX2 instructions; the guest reports Intel
  N100 + AVX2/FMA/BMI2 instead of qemu64 — same addendum).

### 4.2 Environment-sourcing traps

- **oneAPI setvars.sh must be sourced, wrapped `set +u` / `-u`**: setvars.sh
  references unset variables — with nounset active, a violation inside the
  sourced file silently kills the script (the error is swallowed by the
  redirect): the recorded silent-death class. The wrap is implemented in
  scripts/run_baseline.sh:42-46 + scripts/serving_dev.sh:105-108 ("oneAPI
  setvars.sh trips nounset — run_baseline.sh:41-45"); memo §5 lines 461-462.
- **The Vulkan ICD pin applies ONLY to the Vulkan path**: pin
  `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json` — the system
  carries 9 ICDs and enumeration noise silently falls back to llvmpipe
  (scripts/run_baseline.sh:8,50-53 pins it for Vulkan runs; the committed
  raw copy carries ICD_JSON=/usr/share/vulkan/icd.d/intel_icd.json —
  results/2026-12-09-quiet-campaign/raw/quiet20261209r/scripts/
  run_baseline.sh:51). The silent-fallback cost class is recorded: a wedged
  device degraded an arm to "silent llvmpipe CPU fallback, 0.48 t/s for
  69 min (INVALID — archived)" (results/2026-12-07-baseline/
  incident_gpu_wedge_20261207/README.md). The SYCL path does not need the
  ICD pin (memo §5 line 462).

## 5. Model artifact recipe

**The artifact**: Qwen4-35B-A3B **UD-IQ2_XXS split GGUF** (the product
artifact — served throughout; docs/BASELINE.md addendum 2026-12-12). The
identity table of record is docs/MODEL.md (dumped with scripts/gguf_model_info.py
at the pinned tree; regenerate when the model changes):

| key | value (docs/MODEL.md identity table) |
|---|---|
| arch / quant | `qwen4exp` ("Qwen4-35B-A3B", general.size_label 256x23B); imatrix-tuned mixed (Unsloth), headline IQ2_XXS; general.file_type=19, split into 2 parts (911 + 1 tensors) |
| topology | 41 blocks / 2048 hidden / 248320 vocab; MoE 256 experts top-8 (expert FFN dim 512); hybrid 30 SSM/GDN + 11 full attention (full_attention_interval=4); GQA 16 q / 2 kv heads; RoPE freq_base 1e7, dimension_sections=[11,11,10,0], rope dim 64; hyper-connections count=4 low_rank=256 |
| PLE | per-layer n-gram embeddings (ngram_size 3, 16 heads × ~10M vocab, dim 128); the table lives in PART 2 as `per_layer_token_embd.weight` [128, 160003584] IQ4_NL (~11.5 GB) |
| MTP head | `nextn_predict_layers=1`; tensors nextn.{eh_proj, hc_head_up/down, enorm/hnorm/hc_head_norm} (the serve-latency opt-in mode's draft head) |
| context | metadata 1048576 (the user serves 140k-180k; the servable frontier is §3 of docs/OPERATOR.md — capacity is the measured wall, not the metadata) |

**Split accounting** (docs/MODEL.md roofline section, corrected 2026-12-07):
part 00001-of-00002 = the ~11.06 GiB BODY (fits the ~16.7 GiB device);
part 2 = the ~10.7 GiB PLE table alone; the full split = 21.78 GiB (what
llama-bench reports) exceeds the device, so the host-side component is the
PLE table. **Bench topology**: plain `-ngl 99` with no -ot overrides — the
body is VRAM-resident, PLE rows are lazy-read from host mmap (TENSOR_READ_
LAZY >4 GiB auto-lazy, llama-model-loader.cpp:1185-1210). **Serving
topology**: place the table explicitly — `-ot per_layer_token_embd=CPU` +
`--ple` (the convention every profile carries; docs/ENGINE-SLICE.md §3.4;
common/arg.cpp:2740-2744). PLE is TENSOR_READ_LAZY per-tensor -> CPU_Mapped
in ANY topology — the isolation is a LAYOUT requirement, not a perf fix
(measured; the gguf-split-surgery reference's finding).

**Split-topology converter requirements** (the proven loader contract —
docs/QUANT-CO-DESIGN.md Recommendations #4; hand-written split files fail
at load with "tensor not found" unless the loader-visible split metadata is
present):

- sibling expansion happens ONLY if the passed file's KV carries
  `split.count > 1`;
- `split.no` / `split.count` are UINT16 (type 2); `split.tensors.count` is
  INT32 (type 5) = the TOTAL across parts;
- a PLE-only part must contain EXACTLY ONE tensor named
  `per_layer_token_embd.weight`;
- validator: scripts/val_split_ple.py (the split-surgery validator);
  artifact-side gates: scripts/gguf_validate.py (the GGUF loader-contract
  validator) + scripts/vet_dispatch_coverage.py (the dispatch-coverage gate —
  rules-as-data; UNMEASURED is first-class, the tool never invents rates).

**Converter toolchain** (docs/CONVERTER.md; the S1-S5 pipeline):
scripts/convert_s1_validate.py + convert_s2_select.py + emit_split_gguf.py +
the run_*.sh drivers; fixture suite scripts/test_converter_stages.py. The
HF converter source note: newer llama.cpp trees carry convert_hf_to_gguf.py
as a THIN WRAPPER — the architecture registry + name/hparams mappings live in
the conversion/ package (grep the PACKAGE before concluding an arch is
unsupported). Type-size/containment tables must be derived from the pinned
build's libggml-base via C probe, NEVER hardcoded — GGUF tensor type IDs
drift across llama.cpp versions (removed types leave holes; the IQ range has
been renumbered): re-derive names from the pinned tree's ggml/include/ggml.h
enum before recording any numbers.

**Model stamp**: the campaign stack.txt files stamp the model sha
(`model_sha=514843cfeff9b3d6` — results/w4-remaining-cells/raw/*/stack.txt +
results/batch-first/raw/run-20261216/stack.txt: the part-1 sha, 16-hex-char
prefix form). The release stamp (§7) records the FULL sha256, LIVE-collected
at release time (never pinned from docs — results/batch-first/
PRE-REGISTRATION.md §0).

## 6. Operational traps worth operator visibility

Curated from the records — each row cites the record that owns it. These are
the traps that burned a campaign or produced a wrong verdict when unnamed.

1. **The wedge classes (three distinct ones — recovery differs).**
   (a) The 2026-12-07 incident class: a campaign arm wedged the xe device
   mid-run (dmesg "Kernel-submitted job timed out" -> GT0 reset -> "Xe has
   declared device wedged"); DRM device reset + PCI FLR were NOT sufficient;
   downstream arms degraded in order (device-memory map failure -> "No
   devices found" -> SILENT llvmpipe CPU fallback, 0.48 t/s for 69 min —
   INVALID, archived) (results/2026-12-07-baseline/
   incident_gpu_wedge_20261207/README.md). (b) The device-hang class at
   depth: the first PPL32K-f16 chunk hung the B50 (MMIO reads 0xffffffff /
   PCI config 0xFF "unknown header type 7f") -> the Proxmox HOST-side QEMU
   power cycle was required; guest-side recovery was futile (results/kv-q4/
   README.md §"Window + campaign events" — the S425_1 INFEASIBLE row is a
   wedge artifact, stamped not laundered). (c) The verification-ladder rule
   after ANY recovery: binding + enumeration prove the device ALIVE, not
   that kernels EXECUTE — run the ladder (fresh boot -> driver rebind ->
   sysfs bound-device list -> dmesg hung-task count -> sycl-ls enumeration
   -> trivial-kernel RUN with a magic-checked valid model) before trusting
   the device (results/ngram-product/PRE-REGISTRATION.md §0 +
   results/batch-first/PRE-REGISTRATION.md §0 — "the recorded wedge-class
   trap"; the w4-adopt lane's wedge-guarded verification re-run is the
   precedent — results/sparse-fa-w4-adopt/README.md).
2. **The server-campaign wedge guard**: a D-state process + frozen server
   log + never-healthy for several minutes -> abort the campaign fail-fast
   (HEALTH-FAIL + wedge-guard stamp in arm_index) instead of burning each
   arm's health-wait envelope on a dead device (scripts/batch_first_campaign.
   sh — the guard row; the preflight is "[0] stack stamp + trivial-kernel
   preflight (the wedge-class trap: RUN a kernel)").
3. **lib-vs-exe sha tracking (the shared-lib pattern)**: when a source flip
   lands in libggml-sycl.so, the EXE sha is UNCHANGED by design — track the
   LIB sha separately, and run knob-string censuses on the LIB: an exe-only
   grep is the recorded false-negative class (the #90 census read exe=0 /
   lib=8 — results/sparse-fa-w4-master-flip/README.md §4).
4. **Census instrument limits**: llama-server emits no GGML_SCHED_DEBUG
   graph dumps (llama-bench does — the W2/W4 census precedent), so a "0 op
   lines" census against llama-server is INCONCLUSIVE-BY-INSTRUMENT, not
   proven absence (results/batch-first/README.md persistent-op cell). The
   short-census artifact class: a short-census INERT reading was a
   slot-trickle artifact (resolved: FIRES-AT-NS8) — census instruments must
   use long-census (n_predict=64) or stamp the class REPORT-ONLY
   (results/sparse-fa-w4-ext/README.md C_stack8 + np8probe resolution;
   docs/OPERATOR.md §5 row 8).
5. **Explicit-PID discipline**: never `pkill -f` (the safety-hook class +
   the pgrep self-match class — the probe pattern sits in the probe shell's
   own argv); stop servers by explicit PID (the serving_dev.sh /
   engine_slice.sh convention — docs/SERVING.md §9 "explicit-PID stop
   (never pkill)"; the campaign drivers' orphan_sweep is explicit-PID kill +
   port settle — results/ngram-product/README.md campaign N attempt-2 fixes).
6. **The frozen-vCPU MHz artifact**: the guest's /proc/cpuinfo MHz is a
   FROZEN reporting artifact (constant across reboots and under load —
   806.400 MHz on all 3 vCPUs pre- AND post-reboot) — never judge host
   health from it; health verdicts come from real inference arms against the
   recorded bands + the sha256-1GB real-vs-user gap as the throttle
   signature (real >> user = quota/throttling; real ~= user but slow =
   genuinely slow vCPUs) (results/2026-12-08-postreboot-baseline/README.md;
   docs/BASELINE.md power methodology).
7. **A guest reboot does NOT necessarily clear KVM-host-side degradation**:
   if inference stays depressed after reboot, the cause sits above the guest
   (host cgroup quota on the qemu process, host governor/power cap, or
   neighbor-VM contention — none visible from inside the guest)
   (results/2026-12-08-postreboot-baseline/README.md).
8. **Probe-gated window discipline is load-bearing** (full spec:
   docs/RELEASE-GATES.md §3): acquisition stamps are NOT campaign truth —
   per-arm class-post stamps are (a window that passes 2-consecutive
   acquisition can die within MINUTES of the first arm); the w0 anchor must
   carry the SAME metric class as the campaign anchor being compared; rc=3
   DEFER is a valid stamped outcome, never laundered
   (results/batch-first/PRE-REGISTRATION.md §1-§3).
9. **Re-running a documented repro script**: override its output dir to a
   FRESH path (the OUT= env override — scripts/batch_first_campaign.sh
   `BASE_OUT="${OUT:-...}"` convention) so the new window's evidence never
   clobbers the previous window's logs — both records cite their own
   evidence (the campaign-workflow fresh-OUT rule).
10. **Disk churn**: check live df before disk-dependent decisions — free
    space churns with model artifacts (the HF source 117G + campaign/probe
    trees + build dirs); historical free-space constraints in older records
    are void (docs/BASELINE.md host-state section; docs/ROADMAP-20261216.md
    §F — the 43G-free/92%-used state + the SHARD-KEEP HF source, §5 ledger
    row 6).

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