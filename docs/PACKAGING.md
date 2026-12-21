# PACKAGING — the install/packaging recipe + the formalized release stamp

STATUS: IMPLEMENTED (operator-docs + packaging lane, 2026-12-17; docs/PLAN.md
decision log 13:5xZ dispatch entry). Sections §1-§8 complete; every
quantitative claim cites its committed record (file + section). Release-time
values (the §7.4 stamp's PENDING fields, the §8.1 actions) are marked.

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
| `cfba3269f` | t1-sync — the T1 XMX/GEMM sync stack (gate-up-merge 3fa2d131d + the 4 T1 picks 581c2aa59 -> 865c4b7dd -> 76efcc7fc -> cfba3269f; TREE-IDENTICAL to the bisect-tested stack a8dad79f9 per `git diff --quiet`) | **THE SHIPPING BUILD** — the release stamp's tree pin b12992-28-gcfba3269f (results/release-gate-t1sync-20261221/release-stamp.txt); the re-baseline + serving-switch record (results/t1-sync-20261220/README.md); the gate certification (results/release-gate-t1sync-20261221/README.md). Row added 2026-12-21 by the productize/release-cut lane — the table above predates the T1-sync landing, so the shipping build's own lineage row was missing (results/productize-release-20261221/VERIFICATION.md §2 defect 1; additive, no existing row altered) |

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

All series are repo-committed (format-patch form; 7 of the 9 series carry a
README provenance — memo §5 lines 439-446. **Accuracy note added 2026-12-21**
(productize/release-cut lane; results/productize-release-20261221/
VERIFICATION.md §3 defect 2): the two held-off series engine-patches-int2/ +
engine-patches-fp16m/ do NOT carry a series README — their provenance lives
in the results records cited in §3.2 (results/int2-e2e/README.md;
results/fp16-packed-2bit/README.md); and the int2 patch file lacks the
format-patch mail header (it starts at the diffstat — apply with `git apply`,
not `git am`, until the header is regenerated from the engine tree when the
host is next available; named follow-up, non-blocking: both knobs are
default-OFF adoption-hold series, the patch CONTENT is committed, and
neither ships in the frozen knob state). The fp16m patch DOES carry a proper
format-patch header.) The release recipe (memo §5 line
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
  provenance (shas + messages) for regeneration. (Exception recorded
  2026-12-21: the engine-patches-int2/ patch lacks the format-patch mail
  header — apply that one with `git apply` until the header is regenerated
  from the engine tree; §3 accuracy note.)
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

**The shipping build's LIVE flag set is the authoritative record for THIS
release** (added 2026-12-21, productize/release-cut lane —
results/productize-release-20261221/VERIFICATION.md §4 defect 3: the recipe
above mirrors the bf16-gemv CONTROL record's CMakeCache, and the shipping
build was configured from the bisect build-unit.sh proven set, which
differs). The stamped shipping build's flags, LIVE-collected
(results/release-gate-t1sync-20261221/release-stamp.txt build_flags field;
results/t1-sync-20261220/README.md §2): the same core set (GGML_SYCL=ON
F16=ON DNN=ON GRAPH=ON HOST_MEM_FALLBACK=ON SUPPORT_XMX=ON TARGET=INTEL
CPU=ON NATIVE=ON) PLUS GGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON + GGML_OPENMP=ON,
and with GGML_BUILD_TESTS=OFF / GGML_BUILD_EXAMPLES=OFF / LLAMA_BUILD_TESTS=OFF
/ LLAMA_BUILD_EXAMPLES=OFF (the recipe above lists LLAMA_BUILD_TESTS=ON —
the serving set ships without the test/example targets; the ONE tests-only
conflict file resolved during the T1 picks is not compiled in that
configuration — results/t1-sync-20261220/README.md §1). F16=ON is VERIFIED
in both records (the silent-FP32 trap gate: the t1-sync build log's
"GGML_SYCL_F16:BOOL=ON" + "F16=ON check: 1" lines; the gate record's per-arm
"GGML_SYCL_F16: yes" runtime-macro dumps). Reproduce the SHIPPING build with
the stamp's flag set; the recipe above remains the documented production
recipe for future builds (the two reconcile at the F16/SYCL core).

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
11. **The redeploy-script exec-bit rc=126 class** (added 2026-12-21,
    productize/release-cut lane — recorded since the trap list was curated):
    a user-facing serving restore can die with "Permission denied" rc=126
    when the redeploy script's exec bit is stripped between windows by
    something outside the lane (observed 2026-12-21: 775 -> 664, mtime
    unchanged, cause outside the lane; the lane restored serving manually
    ~3 min later — downtime as-run ~63 min incl the incident). The
    discipline that closes it: CHECK the exec bit before invocation AND
    invoke as `bash <script>` so the exec bit cannot matter (the handling
    the t2-stack lane then ran clean: "exec bit verified -rwxrwxr-x at
    window start AND invoked as `bash <script>` so the exec bit cannot
    matter (the #125 rc=126 class — did not fire)"). Records:
    results/inferzero-xunpack-20261221/README.md (the incident) +
    results/t2-stack-20261221/README.md §4 (the handling) + docs/PLAN.md
    2026-12-21 18:2xZ entry.
12. **The 16-token reasoning-budget smoke artifact — an empty "reply:" is
    NOT a failure** (added 2026-12-21, same lane): the redeploy/smoke
    completion can return `finish_reason=length` with `completion_tokens=16`,
    `content=""` and a non-empty `reasoning_content` — the Qwen4 thinking
    model consumed the whole max_tokens budget on reasoning tokens before
    answering. The mechanism is PROVEN (not a deploy failure): the smoke
    criterion is met by the mechanism evidence (bounded completion + health
    + geometry). An operator who sees the empty reply and assumes a broken
    deploy will chase a non-defect. Records: results/t1-sync-20261220/
    README.md §6.1 + results/release-gate-t1sync-20261221/README.md §9.6.

## 7. The FORMALIZED RELEASE STAMP (the release identifier)

**The rule** (memo §7.2 4a ratification: repo + scripts + docs + a
formalized release stamp — NO binary packaging; memo §5 lines 471-475): the
release identifier IS the stamp — (tree pin + patch-series subset + build
flags + model sha256 + stack stamp). This formalizes the discipline every
record already uses: scripts/run_baseline.sh stamps automatically (tree +
bin/bench/lib shas + model sha + kernel + cr/lz + compiler +
acquisition_class), every campaign record carries a stack.txt in its raw
tree, docs/BASELINE.md stamps the pinned-stack table. No new versioning
machinery — the stamp pattern IS the release identifier.

### 7.1 The stamp schema (every field LIVE-collected at release time)

```
release_stamp:
  date_utc:          <date -u +%FT%TZ>
  tree_pin:          <git describe --always + full sha of the release tree>
  patch_series:      <the §3 subset applied, each with its README provenance>
  build_flags:       <the §4 recipe; GGML_SYCL_F16:BOOL=*** VERIFIED in
                     CMakeCache — the silent-FP32 trap, §4.1>
  bin_sha:           <sha256 of llama-server/llama-cli (16-hex-char prefix form)>
  bench_sha:         <sha256 of llama-bench>
  lib_sha:           <sha256 of libggml-sycl.so — tracked SEPARATELY by
                     design: source flips leave the EXE sha unchanged (§3.3, §6.3)>
  model_sha256:      <FULL sha256 of the split GGUF part 1, sha256sum LIVE at
                     release time (the records stamp the 16-hex-char prefix
                     form — 514843cfeff9b3d6; the release stamp carries the
                     full sha)>
  kernel:            <uname -r>
  cr:                <intel-oneapi-compilers / runtime version (dpkg-query form)>
  lz:                <level-zero version>
  compiler:          <icx --version>
  acquisition_class: <QUIET / MARGINAL / DEGRADED — the window class of any
                     perf claim the release carries (RELEASE-GATES.md §3)>
  profiles:          <the 4 frozen profile files + their serving_config.py
                     --validate status (0 ERROR each)>
  verification:      <the RELEASE-GATES.md gate outcomes — the stamp is only
                     STAMPED after the gates pass (§0); a deferred gate is
                     stamped as DEFERRED, never laundered>
```

### 7.2 The discipline

- **LIVE-collected, never pinned from docs** — every value above is read
  from the release-time environment (git / sha256sum / CMakeCache / uname /
  dpkg-query / icx --version), exactly as run_baseline.sh does it
  automatically and as every campaign's stack.txt records (the batch-first
  precedent — §7.3). The one doc-pinned exception: the patch-series
  provenance shas come from the series READMEs (committed provenance).
- **Every record of the release build cites the stamp** — the stamp is the
  release identifier; campaign records, the release note, and the public
  narrative all cite it (the tree+stack pattern the records already use,
  now with a release-level identifier).
- **Perf claims inherit the acquisition_class** — a number with no window
  class is not verdict-grade (the window-class caveat discipline,
  OPERATOR.md §4; results/batch-first/PRE-REGISTRATION.md §2).
- **The stamp is written at release time** — §7.3 is the format worked
  example; §7.4 is the doc-time state of THIS release (values pending
  marked).

### 7.3 Worked example — the LIVE-collected precedent (a committed record)

The batch-first campaign's stack stamp (results/batch-first/raw/
run-20261216/stack.txt — committed, verbatim):

```
batch-first campaign stack stamp
date=2026-12-16T20:16:59Z
tree=b12992-24-g3fa2d131d head=3fa2d131d171704e8fd6f807923d9cd3c678ec89
bin_sha=7248584ccedd57d7 bench_sha=0a58d1fe7e905727 lib_sha=6cfcaf1b416650a5
model_sha=514843cfeff9b3d6
kernel=7.0.0-48-generic cr=26.40.40196.15-1~26.04~ppa1 lz=1.34.0-1~26.04~ppa1
acquisition_class=QUIET
```

Every field above was read LIVE from the host at campaign time (the
run_baseline.sh stamp block); the release stamp is the same pattern with
the release-specific fields (patch_series / build_flags / profiles /
verification) added.

### 7.4 The first release's stamp — doc-time state (SUPERSEDED 2026-12-21; kept verbatim as history)

> **RECONCILIATION (2026-12-21, productize/release-cut lane — the §7.4
> PENDING-field reconciliation; recorded, not silent — the decision is also
> in the PR body + the PLAN.md OUTCOME entry):** the release identifier of
> record is **results/release-gate-t1sync-20261221/release-stamp.txt** —
> the LIVE-collected stamp (§7.1 schema, every field filled; the
> `verification` field carries the Gate A/B/C outcomes; record
> results/release-gate-t1sync-20261221/README.md). The doc-time block
> below (2026-12-17) is SUPERSEDED by that stamp: its PENDING fields were
> filled by the release-gate lane against the SHIPPING build — tree pin
> b12992-28-gcfba3269f (full sha cfba3269f0cea14405044983b115c03d853418db,
> branch t1-sync), the FULL model sha256 514843cfeff9b3d6..., and the gate
> outcomes — NOT against the product/operator-docs merge sha this section
> had anticipated. The definitional decision (the stamp file's own header
> records it): the doc-time §7.4 stamp and the shipping-build stamp were
> always distinct artifacts — the release identifier IS the shipping-build
> stamp + the gate outcomes (the §7 rule: "the release identifier IS the
> stamp"); the product-surface release (the productize lane's landing)
> carries the release notes + the version-tag convenience pointer
> ALONGSIDE it and cites the stamp (docs/RELEASE-NOTES-v0.1.0.md §9). The
> doc-time block below is KEPT VERBATIM as the historical record — the
> stale-snapshot discipline: the supersession is stated, the PENDING values
> are NOT rewritten into the old block (never launder).

The product-surface release = this branch landing: the 4 frozen profiles +
the operator-doc set + the packaging recipe + the gate spec. The stamp at
doc time (release-time values marked PENDING — collected at merge per §7.2):

```
release_stamp (doc-time form — 2026-12-17, product/operator-docs lane):
  tree_pin:          PENDING (the merge sha of product/operator-docs;
                     production lineage per §2: stock 0570c9701 ->
                     b2f3b8b0d -> 3fa2d131d -> 99b823190 -> ec56d6506;
                     anchor build 653ee8573 = f16-avx2-baseline tag,
                     results/2026-12-12-host-tuning-baseline/ addendum)
  patch_series:      the §3.1 subset (engine-patches + sparsefa + moecore;
                     the #90 flip delta-diff present — Gate A verifies)
  build_flags:       the §4 recipe (GGML_SYCL_F16:BOOL=ON verified)
  model_sha256:      514843cfeff9b3d6 (16-hex prefix form, as recorded —
                     FULL sha256 PENDING, sha256sum LIVE at release)
  profiles:          serve-product / serve-latency / serve-code /
                     serve-longctx — all validate 0-ERROR, deterministic
                     builds (scripts/test_serving_config.py, this branch)
  verification:      PENDING — the follow-up host lane executes
                     RELEASE-GATES.md §1-§4 and stamps the results
```

## 8. Public-narrative scope (§7.2 5a — release-time action list)

**Mechanics** (memo §6 lines 479-487): the GitHub mirror (Mo1sture/
arc-infer, branch `public` as default) is a REGENERATED view —
scripts/censor_public.sh runs git filter-repo whole-history censoring from
master (the host-identifier maps: gpu-host -> gpu-host, gitea-host
-> gitea-host, kvm-host -> kvm-host, /home/* -> ~), re-attributes authors, and
verifies no full auth token leaked. Run it after EVERY push to master — it
drifts silently otherwise. **The release must re-run it post-merge.** This
lane pushes NOTHING to GitHub (the §7.2 5a scope: the parent runs the
censor after merges).

### 8.1 The release-time action list

1. Run the verification gates (RELEASE-GATES.md §1-§4 — the follow-up host
   lane's campaign); the release stamp (PACKAGING.md §7) is only stamped
   after they pass; a deferred gate is stamped DEFERRED, never laundered.
2. Fill in the release stamp's PENDING fields (§7.4) + commit.
3. Merge; then re-run scripts/censor_public.sh (post-merge, per the skill's
   dual-remote hygiene convention).
4. The public README narrative section = the censored ledger below (memo §6
   lines 489-513) — regenerated view, never a hand-edited fork.
5. The memo itself lives in internal docs/ (master); the public copy is the
   regenerated censored history, not a curated subset.

(STATUS annotation, 2026-12-21 productize/release-cut lane: item 1 DONE —
the gate ceremony executed by the release-gate lane
(results/release-gate-t1sync-20261221/); item 2 DONE — the stamp is STAMPED
(results/release-gate-t1sync-20261221/release-stamp.txt, the verification
field carrying the gate outcomes; §7.4 superseded-by-pointer per its banner);
item 3 PARENT-side POST-MERGE (recorded in the post-merge parent-step list:
merge -> cut+push the version tag -> re-run scripts/censor_public.sh ->
verify the public mirror -> action-log note); items 4-5 are regenerated-view
mechanics — no lane action.)

### 8.2 The measured ledger — what the public branch can honestly claim
(censored form; every number committed + public-safe once the censor maps
the host identifiers — memo §6 lines 489-507)

**REFRESHED 2026-12-21 (productize/release-cut lane).** The pre-refresh
form of this section cited the PRE-T1 anchor (tg128 45.16±0.08 / pp512
741.44±8.73) as "the product anchor" — STALE after the T1-sync landing
(PR #123) + the release-gate certification (PR #124) + the 2026-12-21
anchor ratification (the stale-snapshot drift class;
results/productize-release-20261221/VERIFICATION.md §8). The refreshed
ledger tells the lineage BOTH ways — old anchor -> the T1 XMX/GEMM lever ->
the new stamped anchor of record — and keeps the old numbers as stated
lineage. Never launder.

- **The stamped reference (the release identifier of record)**: the
  LIVE-collected release stamp — tree pin b12992-28-gcfba3269f (the 4 T1
  XMX/GEMM picks onto gate-up-merge), F16=ON verified (the silent-FP32 trap
  gate), the serving-binary shas (bin/bench/lib tracked separately by
  design), the FULL model sha256, the stack stamp (kernel/cr/lz/compiler),
  acquisition_class QUIET, and the verification field carrying the gate
  outcomes (results/release-gate-t1sync-20261221/release-stamp.txt).
- **Gate certification (RELEASE-GATES.md §1-§4, executed 2026-12-21)**:
  Gate A PASS — zero-config identity A1==A2 (sha 4f1439e9a8220728) + the
  W4 path FIRES with no env (fa_total=300/fa_ns2=150 = the #90 Z1 values);
  Gate B PASS for the deterministic class — 9/9 token-identical
  (deeed9481c86d0ea) — WITH the ppl_sample knife-edge caveat documented,
  not laundered (greedy determinism is prompt-regime-dependent on this
  thinking-model stack); Gate C PASS verdict-grade — re-anchor med pp512
  1065.64 / tg128 47.37, w0 45.93, 20/20 probes QUIET, zero excursions.
- **The anchor of record (ratified 2026-12-21)**: pp512 1065.64 / tg128
  47.37 (the Gate-C re-anchor medians; they reproduce the T1-sync medians
  1056.07/46.83 within +0.91%/+1.15%) on a 16 GB Arc-class GPU in a KVM
  guest — **+42.43% pp512 / +3.70% tg128 vs the RETIRED pre-T1 anchor**
  (the T1-sync-median basis, 1056.07/46.83; 741.44±8.73 / 45.16±0.08,
  build 653ee8573, tag f16-avx2-baseline — stated as historical lineage;
  the T1 XMX/GEMM sync is the step between; the Gate-C re-anchor basis
  would read +43.73%/+4.89%). The retired 2x/~85 t/s
  criterion stays stated as retired-and-unmet (the honesty signal), and the
  stamped build's tg128 47.37 sits ABOVE the ~45 t/s single-stream product
  criterion (results/morning-brief-2026-12-21.md §b/§d).
- The W4 batch ladder: +11.63/+34.84/+53.88% @32k/64k/96k np2 + 140k x1
  +149.84%, zero-config (default-ON since #90, certified by Gate A),
  verdict-grade, determinism-identity-verified.
- The capacity findings: servable KV frontier (f16 <=262,144; q8_0 286,720
  = 20.44 t/s; q4_0 393,216 = 17.69 t/s — 1.5x with the 2.0x refutation
  stated: 524,288 INFEASIBLE in three slot configs) + the
  decode-neutral-at-depth result (the A100 penalty does not reproduce on
  Xe2).
- The workload-class spec-decoding result: +253%/+311% on verbatim-echo
  code @ 100% acceptance, with the prose/JSON neutrality stated
  (workload-class honesty).
- The composite +8.7% over the pinned stock baseline + the MTP-off product
  answer (net-negative serving legs) + the determinism contract — with the
  Gate B shipping caveat carried (the identity class is deterministic 9/9;
  arbitrary-prompt greedy determinism is prompt-regime-dependent — the
  knife-edge finding documented, not laundered).
- The energy rail: ~0.845 tok/J on the pkg rail (healthy state — the ledger
  form; the baseline record's own form is ~0.85, the same measurement; the
  old 1.378 tok/J was the throttled state — the same record's caveat; every
  tok/J number carries its rail).
- **T2 stack-test status (STATUS-TOLERANT)**: the T1+T2 combined-stack test
  is REGRESSION-FLAGGED on pp512 (bimodal window; cross-run spread 20.67% —
  underpowered-to-resolve) + NEUTRAL on tg128 (verdict-grade); a
  confirmatory re-run is in flight — adjudication per
  results/t2-confirm-20261221/ when landed; adoption is NO under either
  resolution (serving stays on the T1-only stamped build).
- The closed-negative ledger AS an honesty feature: INT2/F-EP2/persistent-
  core/graph-capture/MTP-on-for-throughput/fp16-packed-2bit all measured
  and recorded — the conversion-wall synthesis is a publishable methodology
  story — PLUS the 2026-12-21 XUNPACK close: ARC_MOE_XUNPACK is
  net-negative at every NT on this card (-8.55/-8.74/-13.28/-24.00% vs the
  unset baseline at NT1/2/4/8, monotonic; the in-register decode costs its
  tiles more than the decode_w8 saving is worth)
  (results/inferzero-xunpack-20261221/).
- The upstream engagement: issue #34322 filed, PR #34671 verified on real
  hardware (FIX-PARTIAL + f16 PARITY), reply posted (comment 7754113746);
  #34941 filed (conv2d-dw bf16 gap) — public by nature; the findings
  carried in them are public-safe — PLUS the inferzero engagement: the #124
  ARC_MOE_XUNPACK NT-ladder answer + the #253 follow-up posted with user
  sign-off (results/inferzero-xunpack-20261221/ + the draft docs).

### 8.3 What stays internal (memo §6 lines 509-521)

- LAN IPs / guest paths / hostnames (the censor handles the mechanics; the
  narrative must not DEPEND on them — no "ssh to X" claims, no host-topology
  dependencies in public text).
- Orchestration state: cap history, watchdog/heartbeat, worktree layout, lane
  dispatch mechanics, user-interview decision provenance.
- Host-ops detail: BIOS/IRQ/powercap procedures, disk hygiene, the host-
  sharing coordination with sibling workstreams.
- Guest scratch paths + raw per-arm CSVs carrying host paths (the committed
  raw trees are internal-repo content; the public view is the regenerated
  censored history, not a curated subset).
- The morning-brief/steering history (internal planning artifacts).