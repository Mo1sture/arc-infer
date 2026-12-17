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