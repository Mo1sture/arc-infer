# Engine slice — single-stream decode + chunked prefill + MTP drafting (Phase 2 item #2)

> **Status note (2026-12-12):** the slice is delivered + host-verified
> (results/2026-12-08-engine-slice/; graph-capture + MTP-determinism UPDATE
> notes below are current). The engine tree has since moved on — base
> b12992-11-gb2f3b8b0d + the W4/fusion/MTP-DV working stack; current product
> state + roadmap: README.md + docs/ARCHITECTURAL-RETHINK-20261212.md. This
> doc remains the spec of record for the slice itself.

Spec of record for the Phase 2 engine vertical slice: **Qwen4-35B-A3B UD-IQ2_XXS**
served on the Arc Pro B50 (gpu-host) from the **pinned llama.cpp base
b12992-1-g0570c9701** (`~/llama.cpp_mainline`, Option A-lean per the 2026-12-08
decision log, docs/PLAN.md). Every non-obvious flag/semantic claim below is
cited to `file:line` in the pinned tree (verified by source read on the host,
2026-12-08). Tooling: `scripts/engine_slice.sh` (launch/smoke/probe),
`scripts/eval_harness.py` (correctness harness), `scripts/test_engine_slice.py`
(local no-GPU tests), fixture `scripts/tests/fixtures/ppl_sample.txt`.

Host verification record (stamped verdicts): `results/2026-12-08-engine-slice/README.md`.

## 1. Scope

IN:  one serving configuration (single stream, chunked prefill, MTP drafting
enabled, PLE host placement) + the correctness harness that verifies it
(perplexity vs reference, greedy determinism, MTP acceptance sampling) + the
bounded host verification run.

OUT: fused draft-verify kernel (Phase 2 kernel backlog — stock MTP is measured
net-negative, §4.3), serving-layer features (prefix/exact-cache reuse, context
tiers, structured output — separate Phase 2 items), multi-stream/concurrency
policy (this slice is deliberately `-np 1`; concurrency comes with the serving
item), perf campaigns (the host has been in and out of degraded windows; only
same-window A/B ratios are valid — results/2026-12-08-postreboot-baseline).

## 2. Artifact + stopgap policy

The slice serves the on-disk UD-IQ2_XXS split set:

- `~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` — body, 11,876,524,128 B,
  911 tensors, device-resident at `-ngl 99` (11.06 GiB fits the B50).
- `~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf` — PLE-only part,
  11,520,258,240 B, 1 tensor (`per_layer_token_embd.weight` IQ4_NL
  [128, 160003584], 10.7 GiB), auto-expanded as a split sibling when part-1 is
  passed (sibling expansion engages on `split.count > 1`; the PLE-only part is
  loader-legal via the `is_ple_only` path, src/llama-model-loader.cpp:645-658).
  The PLE tensor is `TENSOR_READ_LAZY` → `CPU_Mapped` in ANY topology (measured
  2026-12-08; docs/CONVERTER.md §1), so host residency of the table is a layout
  property, not something `-ot` creates — `-ot` makes the placement explicit
  (§4.4).

**Stopgap policy (Option A-lean):** the artifact passes both converter gates
(`results/converter-vetting/ud-iq2_xxs_vetting_20261208.md`):

- gate #1 loader contract (`scripts/gguf_validate.py`): **VALID, 19 pass / 0
  warn / 0 fail** — split KV exact types, set completeness, offset/alignment,
  PLE isolation in the PLE-only part-2.
- gate #2 dispatch coverage (`scripts/vet_dispatch_coverage.py`):
  **PASS-CONDITIONAL** — 67 role classes, **0 GAP / 0 GAP-RISK**, 4
  LATENCY-BOUND (router f32 + hc q4_K DMMV — the memo's fusion targets, not
  gaps), 50 UNMEASURED (knowledge gap, not a defect; blocks adoption only as a
  NEW format per memo rec #5).

Consequences for this slice: **no recast needed** (the recast stopgap exists
for the VAL bf16 `ple_conv1d` pathology; UD's `ple_conv1d` is the F16 FAST twin
at 0.484 ms/tok — same report, §Role-class rate matrix), and the slice runs
under the stock stopgap policy with the dispatch-coverage allowlist satisfied.
The 12-08 host-state caveat applies to any perf numbers recorded here: absolutes
are only comparable same-window (results/2026-12-08-postreboot-baseline); the
host re-verified healthy-class 2026-12-08 ~15:58Z (tg128 36.98, pp512 688.7)
after a transient contended morning window — every recorded number carries its
window stamp.

## 3. What the pinned base actually offers (grounding)

### 3.1 Chunked prefill in llama-server (b12992)

There is no `--chunked-prefill` flag; chunked prefill is the server's default
prompt-processing behavior, controlled by `-b`/`-ub` + slots:

- `-b, --batch-size` = **logical** maximum batch size for prompt processing
  (common/arg.cpp:1659-1664; default `n_batch = 2048`, common/common.h:480;
  must be ≥ 32 for BLAS per the same line's comment).
- `-ub, --ubatch-size` = **physical** maximum batch size
  (common/arg.cpp:1666-1671; default `n_ubatch = 512`, common/common.h:481).
- The server processes each slot's prompt in `n_batch`-sized chunks across
  successive `decode()` calls — tools/server/server-context.cpp:3626-3635:
  `int32_t n_batch = llama_n_batch(ctx_tgt); for (off = 0; off < batch.size();
  off = off_next) { n_tokens = std::min(n_batch, batch.size() - off); ... }`
  and on decode failure it retries with the (possibly shrunk) `n_batch`
  (server-context.cpp:3641-3647, "try again with the updated n_batch" — the
  context can lower `llama_n_batch` under memory pressure). A prompt longer
  than `-b` is therefore chunked automatically; `-b` ≥ prompt length degrades
  to single-shot.
- Continuous batching (`-cb`/`-nocb`, common/arg.cpp:2556-2562) is **on by
  default** (`cont_batching = true`, common/common.h:597 — "insert new
  sequences for decoding on-the-fly"); with `-np 1` it has nothing to
  interleave, but it stays on (default) so the slice config matches stock
  serving semantics.
- **Qwen4-specific chunk equivalence:** the PLE depthwise-causal-conv prepends
  the history of earlier ubatches so "a chunked prefill matches a single-shot
  one" (src/models/qwen4exp.cpp:1483-1485 comment; `hist = (kern-1)*dil` at
  :1486-1489, padded via `build_conv_state_at` at :1495-1499); conv/SSM state
  lives in recurrent-cache rows (qwen4exp.cpp:161 comment; state tensors via
  `get_s_l` / `build_rs` / `build_conv_state_at`, qwen4exp.cpp:1152-1163).
  I.e. the hybrid GDN/SSM + PLE-conv state machine is built to survive
  chunked prefill on this pin — the slice relies on that, and the harness's
  determinism + PPL checks are what verify it end-to-end on the real model.
- Embeddings caveat (not used by this slice): the server forces
  `n_batch = n_ubatch` when embeddings are enabled
  (tools/server/server.cpp:133-138).

### 3.2 Single stream = slots

`-np, --parallel` = number of **server slots**; in server mode the default is
auto (`common/arg.cpp:2529-2540`, "number of server slots (default: %d, -1 =
auto)"; `n_parallel = 1` default in common/common.h:484). Slot count is logged
at init ("initializing, n_slots = %d, n_ctx_slot = %d",
tools/server/server-context.cpp:1519-1520). The slice pins **`-np 1`**
explicitly: one slot = one stream = single-stream decode; per-slot context is
the full `--ctx-size` (no slot splitting), which keeps KV behavior identical to
the measured MTP-probe config (scripts/mtp_probe.sh:32-34 used `-np 1`,
ctx 8192, f16 KV).

### 3.3 MTP drafting

- `--spec-type` takes a comma-separated list of speculative-decode types
  (common/arg.cpp:4356-4363); the name **`draft-mtp`** maps to
  `COMMON_SPECULATIVE_TYPE_DRAFT_MTP` (common/speculative.cpp:76, printed back
  at :2940; implementation registered at common/speculative.cpp:1983).
- `--spec-draft-n-max N` = number of tokens to draft per step
  (common/arg.cpp:4223-4231; default `n_max = 3`, common/common.h:346;
  `n_min = 0` default, common/common.h:347). The slice uses **2** — the value
  from the measured 2026-12-07 probe (scripts/mtp_probe.sh:71), keeping this
  slice's numbers comparable to that record.
- The MTP/nextn head loads automatically when `draft-mtp` is in the spec
  types: `mparams.load_mtp = params.load_mtp || types ∋ DRAFT_MTP`
  (common/common.cpp:1727; `load_mtp` default false, common/common.h:613). The
  UD artifact carries the head in-file (`nextn_predict_layers=1`, `nextn.*`
  tensors — docs/MODEL.md §Model identity); no `--spec-draft-model` needed
  (that flag is for separate draft GGUFs, common/arg.cpp:4349-4355).
- **Acceptance instrumentation exists and is logged at default verbosity**
  (`verbosity = 3` = INFO, common/common.h:563): per slot,
  `"draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f"`
  (format string at tools/server/server-context.cpp:833, SLT_INF block
  :831-834, fed from `stats.n_draft_tokens / n_draft_accepted /
  n_draft_verif_steps`, server-context.cpp:814-816; per-position acceptance
  at TRACE, :835-837). Slot JSON also exposes speculative counters
  (server-context.cpp:848, `{"speculative", ...}`).
- **Expected result is honest, not heroic:** stock MTP measured **net-negative**
  on this model/hardware — 12.7 vs 28.8 t/s control despite 0.624 acceptance
  (results/2026-12-07-baseline.md §MTP; draft forwards re-stream mmap'd
  weights). The slice ENABLES drafting (it is the Phase 2 baseline config) and
  RECORDS acceptance + t/s vs a same-window control; the fix (amortized fused
  draft-verify, 4.3-4.7×/token measured in kernel-lab) is backlog, not this
  slice.

### 3.4 PLE placement + KV/FA flags

- `-ot, --override-tensor <pattern>=<buftype>[,...]` (common/arg.cpp:2740-2744;
  parser `parse_tensor_buffer_overrides`, common/arg.cpp:229-261 — pattern is
  matched against tensor names, buftype against `ggml_backend_buft_name`;
  `CPU` is the CPU buffer type). Serving convention (user's live pattern,
  docs/BASELINE.md §Host state changes; task brief): **`-ot
  per_layer_token_embd=CPU`** pins the PLE table explicitly to host memory.
  Benches with plain `-ngl 99` need no `-ot` (docs/MODEL.md §Roofline
  framework) — the slice serves, so it sets the convention explicitly.
- `--ple, --shard` (common/arg.cpp:3051-3060) adds EXTRA GGUF shards (e.g. the
  separate 40.9 GB `Qwen4-35B-A3B-ngram-BF16.gguf` used in some live services).
  **Not used by this slice**: the UD split set's PLE part is a split sibling,
  auto-loaded — passing `--ple` for it would be wrong (double-load).
- KV cache type defaults to f16 for K and V (common/common.h:617-618); the
  slice passes `--cache-type-k f16 --cache-type-v f16` explicitly (as the
  measured probe did, scripts/mtp_probe.sh:33) so the record is self-contained.
- `-fa on` (common/arg.cpp:1746-1758, `[on|off|auto]`): FA helps SYCL decode
  (+19%, results/2026-12-07-baseline.md §Findings #3) — on for the serving
  slice, matching the baseline `fa_on` arm.
- `--jinja` (common/arg.cpp:3754) for chat-template serving parity with the
  user's live pattern; smoke/determinism use the raw `/completion` endpoint so
  the template is not in the correctness path.
- Load mode: defaults (mmap) — no `--load-mode`/`--lazy-mode` overrides; the
  PLE tensor's lazy host-read is a tensor property (TENSOR_READ_LAZY), and
  part-1 is device-resident at `-ngl 99` regardless.

## 4. The slice configuration (exact)

`scripts/engine_slice.sh` builds and launches (SYCL path only — nothing
Vulkan-side is pinned or referenced; `--print-cmd` prints this without
launching, usable off-host for command-construction tests):

```text
$BIN/llama-server \
  -m ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
  -ngl 99 \
  --ctx-size ${CTX:-8192} \
  -fa on \
  --cache-type-k f16 --cache-type-v f16 \
  -np 1 \
  -b 2048 -ub 512 \
  -ot per_layer_token_embd=CPU \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --jinja \
  --host 127.0.0.1 --port ${PORT:-8100}
```

Env knobs (all optional): `MODEL`, `BIN` (default
`~/llama.cpp_mainline/build-sycl/bin`), `PORT` (default 8100 — avoids the
user's 8081 service and the 12-07 probe's 8099), `CTX` (default 8192, the
measured-probe value; bounded for slice verification, NOT the 140k-180k user
serving range), `OUT_DIR`, `EXTRA` (appended args), `SLICE_MTP=off` (drops the
two spec flags — the MTP A/B control arm), `SLICE_NGL` (default 99),
`SLICE_GRAPH=1` (exports `GGML_SYCL_ENABLE_GRAPH=1` — SYCL command-graph
capture/reuse; evidence + caveats in §4.1).

Rationale per choice:

| choice | value | why (citation) |
|---|---|---|
| streams | `-np 1` | single-stream slice; slot semantics §3.2 (arg.cpp:2529-2540) |
| chunked prefill | `-b 2048 -ub 512` | pin the tree defaults explicitly (common.h:480-481); chunk loop server-context.cpp:3626-3635; qwen4 chunk equivalence qwen4exp.cpp:1483-1486 |
| cont-batching | default on | common.h:597; no-op at `-np 1`, kept for stock semantics |
| MTP | `--spec-type draft-mtp --spec-draft-n-max 2` | §3.3; n-max 2 = measured-probe value (mtp_probe.sh:71); head auto-loads (common.cpp:1727) |
| PLE | `-ot per_layer_token_embd=CPU` | §3.4 serving convention (arg.cpp:2740-2744, :229-261) |
| KV | f16/f16 explicit | defaults are f16 (common.h:617-618); explicit for the record |
| FA | on | +19% SYCL decode (2026-12-07-baseline.md §Findings) |
| ctx | 8192 | bounded verification; matches probe config; user serving range is a later item |
| backend | SYCL/L0 only | runtime decided 2026-12-08 (PLAN Phase 1 exit); Vulkan has no llama-perplexity build (§5.2) |

### 4.1 SYCL graph-capture knob (`SLICE_GRAPH`) — evidence + caveats

`SLICE_GRAPH=1` exports `GGML_SYCL_ENABLE_GRAPH=1` to the server process
(SYCL command-graph capture/reuse, SYCL backend only). Env-only knob, no
config-file change; wired 2026-12-09 (engine-op session, commit 6f69271).
**Default OFF** — the flip is an evidence-gated decision; see the
recommendation at the end of this section and the stamped record
`results/2026-12-09-engine-op/` §A.

Evidence base:

| evidence | config | result | source |
|---|---|---|---|
| tg128 A-B-A, UD-IQ2_XXS, quiet window, bench | `-ngl 99 -fa 1`, REPS per A-B-A discipline | **+10.2–15.5%** graph-on (32.83/32.56/34.56 → 37.93/37.01 t/s) | results/2026-12-08-kernel-fusion/WINDOW-STATE.md |
| serving A/B (engine-op session) | slice server §4, MTP on, temp0/seed1234; run5 (chain S3) on the patched build, fused pinned OFF; CONTENDED window (probes 13–19 s) | smoke+mtp-sample PASS both arms; acceptance identical 0.655 (144/220); determinism diverged on BOTH arms (token-10 window-class noise — control arm included); t/s off 9.56 vs on 8.36 (contended single sample, −12.6%) | results/2026-12-09-engine-op/ §A.i |
| VAL-APEX tg128 arm (quant-tier generalization) | bench, probe-gated, REPS small | **DEFERRED — abort gate fired**: controls 0.76/0.90 t/s ≪ 15 (VAL ~24.9 GiB thrashing under host-RAM pressure + concurrent download); graph arm 0.83 between controls; A-B-A drift +18% | results/2026-12-09-engine-op/ §A.ii |

Validation caveats (recorded 2026-12-09; final verdict in the results dir):

1. **Window discipline**: the serving A/B ran in a contended window (concurrent
   user HF download + patched-tree build); per docs/HOST.md only same-window
   A/B ratios are evidence, absolute t/s is not.
2. **MTP-on determinism does not hold under the fixture-prompt protocol in
   contended windows — on the CONTROL arm too** (graph-off reference: 3×64
   greedy diverges at token ~9 across runs, different continuation shas =
   fp-noise class). This is a pre-existing MTP-class serving issue (cf.
   results/2026-12-08-mtp-attribution/ bimodality records), NOT a graph-capture
   regression; the graph A/B therefore compares arms on smoke + mtp-sample +
   cross-arm token stability rather than raw determinism-holds. MTP-off
   isolation (the clean determinism test): **S4 (chain) — diverged on BOTH graph arms under contention** (off: 3 shas, on: 2, cross-arm token-10) while the 12-08 quiet-window MTP-off record PASSed → window-class fp noise, not graph-specific; quiet-window graphs-on determinism remains untested.
3. **Startup incidents under build contention**: two graph-on server starts
   failed while `cmake --build build-sycl` was actively writing the very
   shared libs the server loads (run3: segfault at wild `ip 0xa` mid-startup +
   secondary GPU blitter fault from the dying process; run4: clean
   `libggml-cpu.so.1: file too short` load error). Pre-patch graph-on starts
   (run1/run2, build idle) succeeded. Class = build-tree/library contention,
   not proven graph-capture bug — clean re-run pending; if graph-on startup
   still faults on an idle tree, that is a hard caveat against the flip.
4. **Quant-tier generalization**: the +10–15% is measured on UD-IQ2_XXS; the
   VAL-APEX arm tests whether it generalizes (gated; may defer under
   contention — a deferred arm is recorded, not guessed).
   > **UPDATE 2026-12-09 (results/2026-12-09-quiet-campaign/ §6.5-6.7):**
   > quiet-window MTP-on determinism got tested and the picture moved
   > twice. Patched tree: diverged 3/3 in BOTH configs (serving-dev
   > graphs-on, slice-parity), quiet AND contended. Stock 12-08 pin
   > (0570c9701, rebuilt): PASS 3/3 identical (sha 201b79a0…) in probe 1,
   > then DIVERGED 3/3 in the confirm probe 10 minutes later, same
   > protocol/window class. The fp-noise/race-class framing ABOVE is
   > revived: MTP-on greedy determinism is not stably held by ANY build on
   > this machine/kernel; the series raises divergence to 100% of tonight's
   > observations but the build axis is not cleanly decisive. Stable
   > answer until a repeated-probe per-patch bisect lands:
   > determinism-sensitive serving = MTP-OFF (the isolation PASS above is
   > the only stable cell); MTP-on = best-effort.

Default-flip recommendation (final, 2026-12-09T05:5xZ): **KEEP DEFAULT OFF**.
Bench path: the 12-08 quiet A-B-A (+10.2–15.5%) supports flipping
`GGML_SYCL_ENABLE_GRAPH=1` for llama-bench campaigns. Serving path: the
contended serving A/B is −12.6% (single sample), MTP-on determinism diverges
on both arms (window-class — graphs exonerated but not validated), the VAL
tier deferred (gate), and the fused-op serving/perf evidence is
positive-but-inconclusive → flip gated on a quiet-window re-run (determinism
+ serving t/s + VAL with free host RAM). The knob stays available either way.
> **UPDATE 2026-12-09 (results/2026-12-09-quiet-campaign/ §6.3, §6.7-6.8):**
> every gate in that paragraph got run, in one quiet window on the recovered
> host — verdicts: serving-side graph A/B **+1.29% NEUTRAL** (drift 0.44%),
> VAL-bench graph **−0.3% NEUTRAL** (verdict-grade), UD-bench re-measure
> **−1.1% VERDICT-GRADE — refutes the +10.2–15.5% this bench-flip sentence
> relied on**, MTP-on determinism diverges on the patched tree (every
> observation; stock intermittent). **The bench-flip rationale is WITHDRAWN;
> KEEP DEFAULT OFF stands with no supporting path on any measured surface.**

## 5. "Correctness-verified" — operational definition

The slice is correctness-verified iff ALL of the following pass on the host,
recorded with the stamp convention of results/2026-12-08-postreboot-baseline
(host, UTC date, llama.cpp pin, compute-runtime, kernel, config/flags):

### 5.1 Greedy determinism (strict)

Fixed prompt, `temperature: 0`, fixed `seed`, `cache_prompt: false`, N tokens,
run R ≥ 2 times against the SAME server instance → the returned `tokens`
arrays (non-OAI `/completion` response, tools/server/server-task.cpp:332-336)
are **identical**. Any divergence = FAIL (this is a stability requirement of
the serving slice, and it also exercises chunked-prefill + MTP-verify state
paths repeatedly). Tooling: `eval_harness.py determinism`.

### 5.2 Perplexity vs reference (tolerance)

**Path choice: `llama-perplexity` directly** — it EXISTS in the pinned tree's
builds (`build-sycl/bin/llama-perplexity` and the CPU-only `build/bin/`
(GGML_SYCL=OFF, GGML_CPU=ON, gcc — build/CMakeCache.txt)), so no server-
logprobs or bench-pass fallback is needed (the alternatives stay documented in
the harness header). Semantics of the tool (tools/perplexity/perplexity.cpp,
all verified):

- input file via `-f` (common/arg.cpp:1793-1801); requires
  `tokens ≥ 2 * n_ctx` (perplexity.cpp:478-483); default `n_ctx = 512`
  (perplexity.cpp:1997); `n_parallel = max(1, n_batch/n_ctx)` with
  `GGML_ASSERT(n_batch < n_ctx || n_batch % n_ctx == 0)`
  (perplexity.cpp:505, :2016) → the harness runs `-c 512 -b 512` (n_seq = 1).
- scores the **second half** of each `n_ctx` window ("the model always has
  some context to predict the token", perplexity.cpp:528-539 comment,
  `first = n_ctx/2` at :540); `--chunks N` caps windows processed
  (perplexity.cpp:491-493; arg.cpp:1739-1745; default -1 = all,
  common/common.h:483).
- per-chunk output `[i]ppl,` (ppl_output_type 0, perplexity.cpp:625-635) and
  the final line `Final estimate: PPL = %.4lf +/- %.5lf` (perplexity.cpp:640-647).
  The harness parses both.
- **Vulkan is NOT a usable reference here**: `build-vulkan/bin` has no
  llama-perplexity (verified by listing, 2026-12-08). The dedicated CPU-only
  `build/` directory is ALSO unusable as-is: configured 2026-12-03 (pre-pin
  0570c9701 of 2026-12-04) and fails at model load with "unknown
  pre-tokenizer type: 'qwen4'" (stale-tree artifact, recorded
  results/2026-12-08-engine-slice/). The reference arm is therefore the
  **same pinned build-sycl binary with `-ngl 0`** — all tensors on the
  ggml-cpu backend (build-sycl is configured GGML_CPU=ON,
  build-sycl/CMakeCache.txt), same pin, same tokenizer, backend-only delta.
  This is strictly cleaner than a second build: the comparison isolates the
  SYCL device path vs the CPU path with zero version confound, and it is
  free of GPU contention (task brief).

Protocol: same fixture, same `-c/-b/--chunks`, same `-ot`, `-fa off` on BOTH
arms (FA-off keeps both backends on their shared non-FA path — FA kernels
differ per backend and would confound the numerics comparison; the FA-on
serving path is covered by §5.1/§5.3 instead), differing ONLY in `-ngl 99`
(SYCL device) vs `-ngl 0` (CPU reference) on the same binary.

**Tolerance (documented, pre-registered):** PASS iff
`|PPL_sycl − PPL_cpu| / PPL_cpu ≤ 0.02` (2% relative) on the final estimate,
AND per-chunk PPL deltas within the same 2% for every shared chunk. Rationale:
weights + tokenizer are bit-identical; only accumulation order / kernel paths
differ (f16 KV on both), so divergence should be small; 2% is loose enough for
f16-KV numerical noise yet tight enough to catch real defects (wrong placement,
wrong quant path, chunk-state bugs typically show ≥ 5-10% or garbage per-chunk
series). The harness reports the actual delta either way — the tolerance gates
the verdict, the numbers are the record. Absolute PPL is also sanity-bounded
(FAIL on PPL ≤ 1 or ≥ 1000 — a broken path, not a tight one).

Sample size on this host: `--chunks 2` at `-c 512` = 1024 tokens processed /
512 scored per arm (fixture ≈ 1.8k tokens — `scripts/tests/fixtures/ppl_sample.txt`,
7,215 B, sha256 `bb6b5357…c88c5`, Pride & Prejudice ch.1 excerpt, public
domain, deterministic). The CPU arm is the slow one (3 vCPU, 11 GiB mmap body
against 9.1 GiB RAM + 35 GiB swap — expect disk-bound behavior); it runs
detached with a bounded timeout and the wall time is recorded. If the CPU arm
cannot complete within its bound, the slice falls back to `--chunks 1` on BOTH
arms (re-running the cheap SYCL side) and the reduction is documented in the
results record — comparability requires identical flags, not identical chunk
counts across hosts.

### 5.3 MTP acceptance sample (recorded, honest)

One bounded generation (default 256 tokens) against the MTP-on slice server;
parse `draft acceptance = X (a/gen), mean len = Y` from the server log
(§3.3 citation) + decode t/s from the response `timings`. Then the SAME
generation against an MTP-off control server (`SLICE_MTP=off`, everything else
identical), back-to-back in the same window. Recorded: acceptance, mean len,
t/s both arms, delta. **No pass/fail gate** — stock MTP is expected
net-negative (12.7 vs 28.8 t/s on 2026-12-07, results/2026-12-07-baseline.md
§MTP); the slice's job is to baseline it on the current pin/host state and
hand the number to the fused-draft-verify backlog item. A PASS here would mean
"sampled and recorded", not "fast".

### 5.4 Smoke (launch health, not correctness)

`engine_slice.sh --smoke`: server reaches `/health`, one bounded
non-streaming OpenAI-compatible `/v1/completions` generation (route registered
at tools/server/server.cpp:195; request fields `prompt`/`n_predict`/
`temperature`/`seed`/`stream` per tools/server/server-schema.cpp:33,118,179 +
task params at server-task.cpp:68-73), and one **streaming** request printing
token deltas (SSE `data:` chunks). Smoke failure = launch/config failure,
reported as such (it does not gate §5.1-5.3 semantics, but a dead server
blocks them anyway).

## 6. Harness + tooling contract

- `scripts/eval_harness.py` — subcommands `ppl`, `determinism`, `compare`,
  `smoke`, `mtp-sample`, `self-check`. Every record-producing command emits a
  **stamped JSON** (`--out`) and optionally **markdown** (`--md`): stamp =
  host, UTC date, llama.cpp pin, compute-runtime, kernel, full config/flags
  (style: results/2026-12-08-postreboot-baseline/README.md + run_baseline.sh's
  STAMP line, scripts/run_baseline.sh:90). Schema v1.0:
  `{record_type, schema_version, status, stamp{...}, checks[...], detail}` —
  validated by `self-check` and by the test suite.
- `scripts/engine_slice.sh` — `serve` (default; background launch + pid/log
  files + printed exact command & stamp), `smoke`, `stop` (explicit PID kill —
  never pkill, host safety hook), `--bench-probe` (ONE short llama-bench arm
  `-p 512 -n 128 -r 1`, tools/llama-bench/llama-bench.cpp:560,567,994 —
  **default OFF**, only on the explicit flag, "if user window allows"),
  `--print-cmd` (dry-run; works off-host for command-construction tests).
  setvars sourced guarded (`set +u` around source — the oneAPI nounset trap,
  scripts/run_baseline.sh:41-45); GPU preflight via capture-then-match on
  `sycl-ls` (grep -q SIGPIPE trap, run_baseline.sh:59-63 lesson).
- `scripts/test_engine_slice.py` — LOCAL, no GPU: fixture sanity (sha256,
  size, tokenizability heuristics), flag-combination lint of the constructed
  slice command against `scripts/data/pinned_server_args.json` (534 flags
  extracted from the pinned tree's common/arg.cpp + tools/llama-bench, with
  pin provenance — no invented flags), PPL-output parser unit tests on
  synthetic logs, determinism-compare unit tests, verdict-JSON schema
  validation, and `--host-dry` (validates `engine_slice.sh --print-cmd`
  construction locally).
- `scripts/data/pinned_server_args.json` — the flag table (provenance-stamped;
  re-extract per engine pin — same rule as the type-size table,
  docs/CONVERTER.md §Open items #3).

## 7. Host verification protocol (bounded-GPU discipline)

Shared-with-care GPU: short correctness probes only (minutes-scale), no
multi-arm campaigns, nothing that could wedge the device (the historical
tg512@ctx2k Vulkan wedge was Vulkan-side; SYCL has been stable — scripts/
run_baseline.sh v3 preflight kept). Sequence that keeps t/s measurements clean
(serialized; CPU-heavy PPL never overlaps GPU t/s arms):

1. `--print-cmd` on host → stamp of record for the config.
2. `serve` (MTP on) → health → smoke → determinism ×R → MTP-on generation
   (256 tok) → `stop` (explicit PID).
3. `serve` with `SLICE_MTP=off` → same generation (control, same window) →
   `stop`.
4. PPL SYCL arm (`-ngl 99`, `-fa off`, `--chunks 2 -c 512 -b 512`) — server
   stopped first so VRAM is free (two 11 GiB bodies do not fit).
5. PPL CPU arm (`build/bin/llama-perplexity -ngl 0`, identical flags) —
   detached, bounded timeout, wall time recorded; progress checked via the
   output file, not log content (detached-job buffering lesson, skill).
6. `compare` → verdict JSON/MD; everything lands in
   `results/2026-12-08-engine-slice/` with raw logs + the stamp of each run.

## 8. Known limits / honesty ledger

- **MTP is expected net-negative on stock** — recorded, not fixed here (§3.3,
  §5.3). The acceptance sample is a baseline for the fused draft-verify item.
- **PPL reference is CPU-path, not a separate build** — Vulkan has no
  llama-perplexity and the dedicated `build/` dir is stale (pre-pin, fails
  qwen4 tokenizer load); the reference is `-ngl 0` on the SAME pinned binary
  (§5.2, updated after the host run exposed the stale build — recorded in
  results/2026-12-08-engine-slice/).
- **CPU PPL is slow on this host** (3 vCPU, mmap thrash potential) — bounded
  timeout + documented fallback (§5.2); wall time is part of the record.
- **PPL runs with `-fa off`** by design (§5.2) — they verify weights/math/
  chunk-state, not the FA kernel path; FA-on correctness rides on §5.1
  (determinism across repeated chunked+speculative passes) and the upstream
  FA tests.
- **Host-state volatility**: 2026-12-08 saw a contended morning window
  (tg128 6.51 = 18% of healthy) and a healthy quiet window (~16:00Z, tg128
  36.98). Correctness verdicts are host-state-independent; every t/s number
  here carries its window stamp and is only comparable same-window
  (results/2026-12-08-postreboot-baseline §Valid uses).
- **ctx 8192 ≠ user serving range** (140k-180k): this slice verifies the
  decode/prefill/MTP machinery at bounded ctx; long-ctx KV tiers are the
  serving-layer item (PLAN Phase 2 #3).
- Nothing in this slice patches the base: Option A-lean = patched base is
  FUTURE work scoped to measured gaps (docs/PLAN.md decision log 2026-12-08);
  the slice runs the pin as-is, stopgaps per §2.
