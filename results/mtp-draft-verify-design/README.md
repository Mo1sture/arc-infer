# MTP fused draft-verify — design record (Phase 2 kernel backlog item 3, 2026-12-09)

**Workstream**: the MTP fused draft-verify kernel design — backlog item 3 of the
Phase 2 kernel list (docs/PLAN.md:179-183 "items 3-4 (MTP fused draft-verify —
4.73×/token measured, F-EP4 records the B=8 gate/up fix direction; sparse FA)").
**Branch**: `feature/mtp-draft-verify-design` (off master 3d42add).
**Mode**: DESIGN-ONLY child — no GPU measurement, no host builds (sibling F-EP1
owns the host GPU + build tree + measurement windows this session). Product =
this record + `docs/MTP-DRAFT-VERIFY.md` + `IMPLEMENTATION-BRIEF.md` + an
off-host-tested schedule model (`scripts/mtp_dv_*`).
**Source RE tree**: `~/llama.cpp_stockpin` @ `0570c9701` (the stable reference
pin; every stock-tree citation below was read over read-only ssh on 2026-12-09
unless marked "record-cited"). The engine tree (`~/llama.cpp`, sibling in flux)
was NOT used for citations, per the coexistence rules.

Status legend (CONVERTER.md §4 house pattern): **MEASURED** = tool-backed number
with a committed evidence file · **DERIVED** = arithmetic from MEASURED inputs
(formula shown) · **RECORDED** = cited from a merged record · **DESIGNED** =
this increment, not built · **UNMEASURED** = deferred, marked as such ·
**HYPOTHESIS** = testable claim, verification plan required.

Dependency state at design time: **F-EP1 decision NOT landed in master** —
`results/kernel-fep1/` absent from this worktree; the sibling worktree
(`~/arc-infer-wt/kernel-fep1`, branch `feature/kernel-fep1-integration`)
carried first an UNCOMMITTED in-flight patch series
`engine-patches-fep1/0001-ggml-sycl-MMVQ-IQ2_XXS-dot-uint64-grid-entry-load-re.patch`
+ `test_mmvq_iq2xxs.cpp` whose header states "the v3 restructure is
value-preserving by construction … the lab gate 2048/2048 bit-identical"
(read 2026-12-09T13:3xZ local time). **UPDATE (read 2026-12-09T22:1xZ, after
the initial draft):** the sibling has since COMMITTED its record (head
`2690c07`, unmerged, marked record-in-progress with PENDING markers) and its
§1.1 explicitly **CHOSES v3 (bitwise-exact)** for the production MMVQ IQ2_XXS
dot — and documents a design-relevant finding: **v3b has NO production
analogue** because the production dot is q8_1-INT arithmetic with the group
scale applied once per group at the end (`vecdotq.hpp:1566-1567`) — production
"already IS the factored int-accum structure v3b approximates on the fp path …
nothing to factor". Status stays **OBSERVED-UNCONFIRMED** for this design (the
sibling record is unmerged and its verdict pending), but the observation is now
stronger than a patch-title lean, and it feeds the §3.5 activation-arithmetic
refinement: the production fused kernel should match F-EP1's landed arithmetic
(int-accum form ⇒ v3 weight-side entry-extract; the fp MODE branches remain the
lab/WI-1 structure + the recorded alternate branch). Per the task dependency
note, this design carries **BOTH** wall-fix branches and marks the swap point
(§3.5); the implementation child reads `results/kernel-fep1/` (merged state)
before WI-2 and lets the landed decision set the default.

---

## 0. Plain-English summary (user-facing)

**What was asked:** design the fused draft-verify kernel for this model's MTP
speculative decoding (the model carries its own next-token "MTP head"), fixing
the two recorded problems with stock MTP — the net-negative bench economics
under stock conditions, and the bimodal healthy/collapse behaviour — and turning
the measured 4.73×/token expert-read amortization into an implementable design
plus a host-validation plan a later GPU child executes. No GPU work this
increment; the product is the design + brief.

**What the source reading found (all cited, §2):**

1. **Stock MTP works like this**: a second `llama_context` (type MTP) over the
   SAME model (weights shared, never reloaded —
   `common/speculative.cpp:3278-3289`). Per accepted round the driver runs a
   catch-up decode plus up to `n_max` **sequential one-token** draft forwards
   (`draft()` loop, `common/speculative.cpp:2290-2393`), each with **host-side
   sampling** (`:2325`), a hidden-state row fetch (`:2326`), a full-vocab logits
   readback (~0.97 MiB/step), and a two-context graph switch. The verify
   forward then scores the k+1 draft tokens in ONE batched pass
   (`tools/server/server-context.cpp:655-683`).
2. **Per draft step the graph re-reads 383.46 MiB of device weights** (the MTP
   block blk.40's 45.74 MiB active + the 337.72 MiB head, dominated by the
   333.4 MiB Q5_K `output.weight` logits GEMV read every single draft step) =
   **19.8% of a trunk token's 1936.1 MiB** budget (docs/QWEN4-SEMANTICS.md
   §5/§8, RECORDED; shapes re-verified at the pin: `src/models/qwen4exp.cpp:590-679`).
3. **Why the 12-07 bench was net-negative (12.7 vs 28.8 t/s despite 62.4%
   acceptance)**: NOT mmap weight re-streaming — the 10.78 GiB body is
   VRAM-resident and the SYCL backend hard-fails a load that overflows
   (`ggml-sycl/common.cpp:152-186`). Round byte cost ≈ 3.0 GiB ≈ 1.6× the
   control's per-token bytes while producing ≈ 2.4 tokens, so pure bandwidth
   accounting predicts MTP *faster*; the measured 0.44× therefore isolates
   **per-forward fixed cost** — serialization, logits D2H + host sampling,
   2-context graph switching, QSA/mask machinery (docs/QWEN4-SEMANTICS.md §5:337-349,
   RECORDED; derived ≈35 ms/forward beyond bytes, DERIVED-estimate basis stated
   there). The 12-08 attribution record then corrected the whole question:
   stock MTP is **bimodal** — 9/9 healthy runs (+18-52%, acceptance 0.52-0.80)
   vs two historical collapses (~0.4×) that share only GPU-state-anomaly
   context (post-unbind/bind recovery; post-7.5h idle); mechanism UNVERIFIED
   (results/2026-12-08-mtp-attribution/README.md, RECORDED).
4. **The verify batch's expert path is not the fast path today**: the fused
   MMVQ MoE kernel only fires at B=1 (`ggml-sycl.cpp:5639` — `ne12 != 1`
   disqualifies; `:5793-5797`). A B>1 verify batch falls to the device-scheduled
   grouped GEMM (`:5769-5777`, `:5805`) or, failing that, a **per-expert loop
   with a full host sync per node** (ids D2H + `stream->wait()`,
   `ggml-sycl.cpp:5838-5848`) — 120.9 expert nodes per token's worth of layers
   (results/kernel-expert-path/README.md §1.1, RECORDED). This RE finding is
   new this increment: it is the concrete serialization surface the fused
   kernel removes, and it is why the amortized-read prize lands on the verify
   side.
5. **The amortization prize is measured but bounded**: lab fused probes show
   B tokens sharing one expert set cut per-token expert cost **4.73× at B=8**
   (IQ2_XS down: 33.2 → 7.0 µs/token) and 2.6× at B=4; IQ2_XXS gate/up hit a
   **local-memory wall at B=8** (172.6-173.4 µs = 12.5 GB/s = 5.6% of roofline
   vs 60.9 µs at B=4 — the `accs[8]+xptr[8]+w[32]` per-thread structure
   spills; results/2026-12-07-gemv-roofline.md:244-267, MEASURED; fix
   direction recorded as F-EP4: row-tiling/smem staging + the v3b block
   structure, results/kernel-expert-path/README.md:380-385).

**The design (§3):** two layers. **(A) A fused batched expert-read kernel** —
backend-internal, eligibility-gated inside the existing `MUL_MAT_ID` SYCL
dispatch (NO new GGML_OP; the MMVQ path is the in-tree precedent for
backend-internal kernel selection) — that groups the verify batch's (token,
expert) pairs by expert id, reads each distinct expert's weight block ONCE, and
accumulates into per-token accumulators: the 4.73× structure, generalized from
the lab's shared-set probe to production's per-token-distinct ids, with the
B=8 gate/up wall fixed (row-tiling + smem staging + v3/v3b dequant blocks) and
a B-threshold structure switch. **(B) An engine-controlled draft path** — the
draft loop restructured so the engine owns scheduling, buffer residency,
warmup, and (where the in-tree backend-sampling + device-h-row paths allow)
the per-step sampling/sync — removing the fixed-cost class and the
GPU-state-context dependence that the collapses correlate with.

**Honesty bounds on the prize (§3.3):** the 4.73× is the measured
**shared-expert-set ceiling** at B=8. Production verify batches have per-token
distinct top-8 ids; realized amortization = f(router overlap across the batch),
bracketed by [1×, ceiling] and **instrumented, not assumed** (WI-4 counts
distinct-vs-total experts per verify batch). At the slice's n_max=2 (B=3) the
ceiling class is the lab's B=2-4 rows (down ~4.3×, gate/up ~2.6×); E2E t/s
effect is **double-digit-% class IF overlap is high AND the verify expert path
is the bottleneck** — both UNMEASURED; WI-0/WI-4 measure them first and the
go/no-go is set on the realized numbers (expected-effect arithmetic, §3.3).

**Determinism / collapse angles (§5-§6):** the engine-controlled path is
**designed** to be collapse-immune (explicit buffer ownership + round-start
residency checks + engine-fired warmup + no per-step host sync) — stated as
design intent with a verification plan (the attribution record's repro
protocol, monitored-window-only), NOT as fact. A fused, fixed-order,
engine-scheduled path is a **HYPOTHESIS candidate** for restoring bit-exact
greedy MTP-on (the SERVING.md §6.1 contract's open cell); verification plan =
fixture protocol × n≥3 fresh instances × cross-window + an output-preservation
gate (fused MTP-on greedy output == MTP-off greedy output, token-for-token).

**Bottom line:** the design is pointer-complete for an implementation child:
numbered work items with file:function targets, correctness gates, and
measurement plans (§9); a host-validation protocol with window gating, both
A/B legs, drift gates, and stamping (§7); a risk list including the USM/LZ/
fault-wedge/VRAM/F-EP1-merge-order items (§8); and the wall-fix shipped in two
variant branches with the swap point marked (§3.5). Nothing here is claimed
measured beyond the cited records.

---

## 1. Scope, inputs, and the questions this record answers

IN: stock-MTP source RE at the pin (RE question 1); the fused draft-verify
kernel design incl. the B=8 wall fix in both variant branches (question 2);
acceptance-rate instrumentation design (question 3); the collapse-immunity
argument + verification plan (question 4); the determinism hypothesis +
verification plan (question 5); the risk list (question 6); the
host-validation protocol; the implementation brief.

OUT (recorded, not silently skipped): sparse FA (backlog item 4, sibling
design); the F-EP1 production integration itself (sibling, in flight); graph
capture (solidified default-OFF, docs/RESUME-20261209.md:28-33); the
draft-side model/converter levers (blk.40 requant, output.weight vocab-split —
§10 follow-ups); multi-candidate/tree drafting (WI-7, algorithm change).

Read-first inputs (all in-repo): the MTP truth record
(results/2026-12-08-mtp-attribution/README.md), measured-facts (skill
references/measured-facts.md — the MTP + expert-path bullets), the expert-path
record (results/kernel-expert-path/README.md §1.1/§2/§3/§4/§5), the engine-slice
record (results/2026-12-08-engine-slice/README.md — acceptance 0.655 + slice
config), docs/SERVING.md §2/§6/§6.1/§9, docs/PLAN.md:110-116 (the Phase-1 MTP
item: amortized weight reads + acceptance-rate instrumentation; nextn.* Q4_K/F32
head tensors; nextn_predict_layers=1), docs/MODEL.md (MTP head + expert
shapes), docs/QWEN4-SEMANTICS.md §5/§8 (draft economics + traffic budget),
docs/HOST.md + docs/RESUME-20261209.md:26-27 (window discipline),
results/2026-12-09-engine-op/README.md §B (the fused-op landing precedent +
build/fault lessons), results/2026-12-07-gemv-roofline.md:244-298 (the
amortization measurements + budget), kernel-lab/src/gemv_bench.cpp (the lab
machinery: :195-298 v3/v3b blocks, :429-489 fusedBn kernels, :1001-1046 v2k,
:1085-1112 expert_fused_h).

---

## 2. Stock-path RE (question 1) — cited at 0570c9701, read 2026-12-09

### 2.1 Driver architecture

| element | citation (stockpin) | what it is |
|---|---|---|
| type registration | `common/speculative.cpp:76` | `{"draft-mtp", COMMON_SPECULATIVE_TYPE_DRAFT_MTP}` |
| impl class | `common/speculative.cpp:1925-2455` | `common_speculative_impl_draft_mtp` |
| ctor | `:1970-2057` | n_embd width assert vs target; `n_mtp_layers` (qwen4exp = 1, `src/models/qwen4exp.cpp:592` assert); draft sampler chain top_k=10; backend-sampling chains (`llama_set_sampler`, in-tree, default ON — `common/common.h:352` `backend_sampling = true`, `common/arg.cpp:4297-4302`); `llama_set_embeddings_nextn(ctx_tgt/dft, …)`; **dev_rows** = `llama_set_embeddings_nextn_dev(ctx_tgt,true) && llama_set_ctx_state_src(ctx_dft,ctx_tgt)` (h-rows stay on device when the backend supports it) |
| draft context | `common/speculative.cpp:3278-3289` | "creating MTP draft context against the target model" — `llama_init_from_model(model_tgt, cparams)`: a **second context over the same `llama_model`**; weights shared, never reloaded |
| head auto-load | `common/common.cpp:1727` | `load_mtp` forced when DRAFT_MTP ∈ spec types |
| `process()` | `:2098-2243` | per-target-batch **catch-up decode** on ctx_dft: pairs every target token with its right-shifted h (`llama_process(ctx_dft, DECODE)` at `:2187`); collects the verify h-rows (`:2204-2240`); dev_rows path keeps them on device |
| `draft()` | `:2245-2409` | `while (n_drafting > 0)` `:2290`: per step — seed batch with (id_last, pending_h) `:2283-2285`; **one 1-token forward** `llama_process(ctx_dft, DECODE)` `:2307`; **host sampling** `common_sampler_sample` `:2325`; h-row fetch `llama_get_embeddings_nextn_ith` `:2326`; p_min early stop `:2340-2345`; candidate append; n_max stop |
| `accept()` | `:2411-2431` | fetches the pending h row for the next round |
| draft memory | record-cited: `src/llama-model.cpp:3460-3467` (docs/QWEN4-SEMANTICS.md §5) | layer-40-only attn+indexer KV for the draft context; no recurrent state |

### 2.2 The draft graph and its per-step weight traffic

`graph_mtp` — `src/models/qwen4exp.cpp:590-679` (built for
`LLM_GRAPH_TYPE_DECODER_MTP`, dispatched `:338-339`; asserted single block
`:592`). Per draft step it runs, in order: input h = the trunk's HC-wide
residual `t_h_nextn` `[n_embd_out=8192, T]` (`:612` input; trunk side exposes
it at `:566-568`) → `hnorm`/`enorm` RMS → **`eh_proj` [4096,2048] Q4_K** over
`concat(e_norm, h_norm)` (`:649`) → blk.40 runs exactly like a trunk full-attn
layer (hc mixes → QSA `build_layer_attn` with the draft context's own layer-40
attn+indexer caches → hc_combine → hc_mix → `build_layer_ffn` **MoE** →
hc_combine) → updated residual becomes the next step's h (`:665-667`) → head
mixer (`nextn.hc_head_*`) → **`output.weight` Q5_K [2048,248320] logits**
(`:669-678`). MTP tensors created at `:322-334` (`load_block(il, mtp_flags)`
`:324`; `nextn.eh_proj` `:327`; enorm/hnorm/hc_head_{norm,down,up} `:328-333`).

Per-draft-step device weight traffic (RECORDED, docs/QWEN4-SEMANTICS.md
§5:334-336 + §8:534,553,557 — shapes re-verified at the pin):

| item | MiB/step | note |
|---|---|---|
| blk.40 active | 45.741 | experts Q4_K **13.5** (432 MiB stack × 8/256 — the MTP block is the format outlier: Q4_K experts vs the trunk's IQ2 family, §8:51,56-58), attn/hc/indexer/nextn-head the rest |
| head | 337.719 | **`output.weight` Q5_K 333.4 MiB read EVERY draft step** + output_hc 4.25 + norm |
| **total** | **383.460** | = **19.8%** of a trunk token's 1936.129 MiB budget (§8:554,557) |
| + logits D2H | ~0.97 | 248320×F32 per draft step, for host sampling |

### 2.3 The verify path and the B>1 expert-dispatch reality (RE finding, new)

The server builds the verify batch as **ONE** decode of k+1 tokens
(`tools/server/server-context.cpp:655-683` — `spec_i_batch` = sampled token +
each draft token; `GGML_ASSERT(spec_i_batch.size() == n_draft + 1)` at
`:4911`), then sample-and-accept (`:4894-4999`; greedy =
`common_sampler_sample_and_accept_n`). Trunk weights are read once for the
whole batch — the verify side is already batch-amortized for the NON-expert
roles; the expert roles are the question.

At the pin, the SYCL `MUL_MAT_ID` dispatch (`ggml-sycl.cpp:5778-5848`, read):

- **B=1 (decode + every draft step)**: `ne12 == 1` → fused MMVQ path
  (`:5793-5797`), eligibility `:5633-5651` (requires `ne12 == 1`, ids
  `[n_ids,1]`, f32 src1/dst, contiguous), type gate `mmvq.cpp:2743-2772`
  (IQ2_XXS `:2758`, IQ2_XS `:2759` eligible), kernel `mmvq.cpp:2665-2741`
  (1 warp/row, grid `(1, n_experts_used=8, ceil(nrows))`,
  `GGML_SYCL_MMV_Y=1` `common.hpp:185-186`), IQ2 insts `:2870+`. **2 device
  launches per node** (q8_1 pre-kernel + MMVQ).
- **B>1 (the verify batch)**: MMVQ is **ineligible by construction**
  (`:5639` `if (ne12 != 1) return false`) → the device-scheduled grouped
  dequant GEMM (`:5769-5777` eligibility — `src1->ne[2] != 1`,
  `GGML_SYCL_MMID_SCHED_DEVICE` default-on `:125`/`:462`; IQ2 types gated by
  `ggml_sycl_xmx_gather_type_enabled` `fused-gemm.hpp:89-108`, mask default
  `~0` = all-on `common.hpp:102`, `fg_visit_type` covers IQ2_XXS/XXS
  `fused-gemm.cpp:1092-1093`) → else the **per-expert loop fallback with a
  full host serialization per node**: ids D2H memcpy + `stream->wait()`
  (`:5838-5848`), then per-expert launches.
- Consequence (DESIGNED-claim basis): every verify forward pays either the
  grouped-GEMM schedule build or 120.9-class per-node host syncs (node count
  RECORDED from the expert-path census §1.1/§1.2), and **neither path is the
  amortized fused-read structure**. Which branch fires for IQ2 at the pin is
  window/state-dependent (shape gates at `fused-gemm.cpp:1443-1476`) — WI-0
  censuses it on-host before any kernel work.

### 2.4 Why the stock bench was net-negative — the honest causal chain

Three records, in order, each correcting the last (this is the citation chain
the design rests on):

1. **12-07 baseline (MEASURED)**: `--spec-type draft-mtp --spec-draft-n-max 2`
   = **12.7 t/s vs 28.8 control** (0.44×) despite acceptance **0.624**
   (141/226, mean len 2.25) — results/2026-12-07-baseline.md:40-58. The
   working diagnosis at the time: "draft forwards re-stream mmap'd weights".
2. **Semantics RE (RECORDED, docs/QWEN4-SEMANTICS.md §5:337-349)**: the
   mmap-re-stream hypothesis is **REFUTED for part-1** — the 10.78 GiB body is
   VRAM-resident (§7/§10), the SYCL BMG VRAM check hard-fails an overflowing
   model-buffer load (`ggml-sycl/common.cpp:152-186`, default-on
   `ggml-sycl.cpp:154`/`:488` — re-verified at the pin), and the only host
   reads per draft step are the 1.1 KiB `token_embd` row gather (input layer
   always CPU, `src/llama-model.cpp:1942-1944` — re-verified); PLE is not in
   the MTP graph at all. Round byte cost ≈ 1.89 GiB (verify forward, weights
   read once for the whole k+1-token batch) + (1+2.25)×0.375 GiB (draft-side
   forwards) ≈ **3.0 GiB ≈ 1.6× the control's per-token bytes while producing
   ≈2.4 tokens** → pure bandwidth accounting predicts MTP *faster* per token.
   The measured 0.44× therefore isolates **per-forward fixed cost**
   (DERIVED-estimate, basis stated in the record: ≈35 ms/forward of
   serialization/sync/QSA-at-draft-cache-size/logits-readback beyond bytes).
   The draft-side re-reads that DO exist are device-side: 383.46 MiB/step ×
   ~3.25 draft-side forwards/round (1 catch-up + n_max=2 steps) ≈ 1.22 GiB/round
   — real VRAM traffic, not mmap page-ins.
3. **12-08 attribution (RECORDED, results/2026-12-08-mtp-attribution/)**: the
   question is **bimodal**, not bimodal-in-the-sense-of-era: 9/9 MTP-on runs
   healthy that day (+18-52% over controls, acceptance 0.52-0.80, both slice
   and stock configs); the two historical collapses (12-07: 12.7; 15:44Z:
   13.6) share only **GPU-state-anomaly context** (post-unbind/bind wedge
   recovery; post-7.5h-GPU-idle). Config, window, sampling/trajectory, and
   fresh-server-first-gen all ruled out (E1-E3). Mechanism UNVERIFIED;
   leading suspect = "draft-path weights/buffers evicted or re-streamed after
   idle/reset" — consistent with the 12-07 diagnosis read as a *state-triggered*
   event rather than a steady-state one. Methodology lesson carried into §7:
   **the request body (temp/seed/cache_prompt/n_predict) is an experimental
   variable — stamp it with every MTP measurement.**

Net reading the design must serve: the fused path attacks **all three surfaces
at once** — (a) the draft-side byte traffic (383 MiB/step, of which the expert
role is 13.5 MiB and the logits head 337.7 MiB), (b) the per-forward fixed
costs (the sync/D2H/sampling/graph-switch class — the structural part exists
in BOTH eras), (c) the GPU-state-context dependence (residency/warmup owned by
the engine — §5).

### 2.5 What an amortized design must keep resident / do (RECORDED lever list)

docs/QWEN4-SEMANTICS.md §5:350-359 (the record's own list, adopted as design
constraints): resident — all of part-1 body, specifically blk.40 (464 MiB full;
its **Q4_K expert stack 432 MiB is the single biggest draft-read item;
requantizing to the IQ2 family would cut draft-step bytes ~4×** — a
model/converter lever, §10), `eh_proj`+nextn head (6.8 MiB), `output.weight`
(333 MiB — read **every draft step**; "a smaller draft-vocab projection or
vocab-parallel split is the biggest lever" — model/converter, §10),
`token_embd` (host, trivial). Structural — batch/fuse draft steps instead of
1-token forwards with host sync; use the device-resident h-row path (dev_rows)
and backend sampling to avoid per-step logits D2H; fuse/enable the top-k mask
on SYCL; skip the per-round catch-up forward where the draft KV can be advanced
in-graph. **This design implements the structural items it can without
changing the algorithm (WI-3) and records the model-side levers as follow-ups
(WI-6/§10) — it does not pretend a kernel patch captures them.**

---

## 3. The fused draft-verify architecture (question 2) — DESIGN

### 3.1 Two layers, one round

```
                 engine-controlled draft-verify round (WI-3)
 ┌───────────────────────────────────────────────────────────────────────┐
 │  residency check + warmup primitive (round start)                     │
 │  draft steps: engine-submitted ctx_dft forwards, backend sampling,    │
 │               dev_rows h-passing, no per-step host logits D2H         │
 │        ── blk.40 expert reads: B=1 stock MMVQ path in v1 (Q4_K;       │
 │           fused Q4_K variant = WI-6 follow-up)                        │
 │  verify forward: ONE batched trunk pass over k+1 tokens               │
 │        ── expert MUL_MAT_ID nodes (B>1): ┌─────────────────────────┐  │
 │           fused batched expert-read kernel (WI-1/WI-2)  ◄── the    │  │
 │           group-by-expert, read-once, B-accumulator structure: the │  │
 │           4.73× substrate + the B=8 wall fix                        │  │
 │           + zero host syncs (ids consumed on device)                │  │
 │           └─────────────────────────┘                               │
 │  accept + counters (WI-4): overlap, amortization realized, per-phase │
 └───────────────────────────────────────────────────────────────────────┘
```

Layer A (the kernel) is where the measured 4.73× amortization lands; layer B
(the driver) is where the fixed-cost class and the collapse-suspect land. They
are independent enough to land in either order (the kernel alone improves the
verify forward even under the stock driver; the driver alone removes syncs
even on the stock grouped path) but the design ships them as one round so the
instrumentation (§4) can attribute each effect.

### 3.2 Where the fused op sits in the graph — decision of record

**Decision: NO new GGML_OP. The fused expert-read kernel is a backend-internal,
eligibility-gated kernel selection inside the existing `ggml_sycl_mul_mat_id`
dispatch, selected for the B>1 case alongside (not instead of) the existing
device-sched and per-expert paths.**

Precedent analysis (the question the task asks — new op vs fusion-pass
consumer, both precedents in results/2026-12-09-engine-op/):

| option | precedent | cost | verdict |
|---|---|---|---|
| **backend-internal kernel selection** | the MMVQ fused path ITSELF (`ggml-sycl.cpp:5633-5717` — an eligibility gate + kernel swap inside `mul_mat_id`, no op, no graph change); the device-sched grouped GEMM (`:5769-5777` + `fused-gemm.cpp`) | new SYCL kernel file + eligibility gate + dispatch branch + env override; other backends decline via `supports_op` default (dsv4_hc precedent: "metal lacks dsv4_hc and the tree works") | **CHOSEN** — op semantics unchanged (same src0/src1/ids/dst layout as MUL_MAT_ID); no `GGML_OP_COUNT` static-assert churn (ggml.c:1124/:1242 — the engine-op build-failure lesson, results/2026-12-09-engine-op/README.md:221-223); no CPU-reference obligation; no llama-graph emission machinery |
| new GGML_OP (e.g. `GGML_OP_MTP_DV_EXPERT`) | ROUTER_FUSED: 5-patch series `engine-patches/0001-0005` (ggml core enum/ctor/name/desc/symbol + OP_COUNT×2 + backend-meta case + CPU ref impl + serial-guard fix c0589dc8c + SYCL kernel + gated llama emission with contract gate/cparams flag/resolve_fused_ops probe/env override) | the full 5-patch machinery + the topk-moe NULL-fragility class risk if emission interacts with passes | **recorded fallback** — revisit only if WI-0's census shows the dispatch-internal route cannot express the batching (e.g. the verify batch's expert nodes split across backends, or a graph-level round op becomes necessary for draft-verify scheduling) |
| fusion-pass consumer | topk-moe (`ggml-sycl/topk-moe.cpp:546-549` `ggml_sycl_fuse_topk_moe` — a schedule-time pass consuming a node CHAIN) | pass surface + the recorded fragility class (engine-op §B.ii: NULL-deref on truncated tail chains) | **rejected for v1** — the expert path is already ONE node per (layer, projection); there is no chain to fuse; the fusion here is intra-kernel (batched reads), not inter-node |

Env/config surface (ROUTER_FUSED precedent, lighter form): `GGML_SYCL_MTP_DV=0/1`
override for A/B (the `GGML_ROUTER_FUSED=0` pattern) + a cparams-flag path
recorded but not required in v1 (the backend gate alone is sufficient for the
A-B-A; a profile-level flag can ride the serving config later). CPU/other
backends: unchanged stock paths (the fused kernel is a SYCL optimization).

### 3.3 The amortization model — measured ceiling vs production realization (honesty core)

**Measured (MEASURED, results/2026-12-07-gemv-roofline.md:244-267; raw CSVs
committed in results/kernel-expert-path/raw/):** the lab's `fusedBn` probe =
"B tokens share ONE expert set; weight block dequantized once → B
accumulators" (gemv_bench.cpp:1085-1112 `expert_fused_h` + :429-489
`row_iq2_*_fused<B>`):

| shape | gatherB1 µs/tok | fusedB2 | fusedB4 | fusedB8 | amort B4 | amort B8 |
|---|---|---|---|---|---|---|
| expert_gate_iq2xxs [2048,512]×256 | 39.2 | 20.9 | 15.2 | **21.6 (WALL: 172.9 µs total, 12.5 GB/s, 5.6% roof)** | 2.57× | 1.81× |
| expert_up_iq2xxs | 39.3 | 20.8 | 15.2 | **21.6 (WALL: 172.6-173.4 µs)** | 2.58× | 1.82× |
| expert_down_iq2xs [512,2048]×256 | 33.2 | 15.0 | 7.7 | **7.0 (clean)** | 4.30× | **4.73×** |

Context rows (same source): gatherB8 (per-token DISTINCT ids, no sharing) =
35.8-37.1 µs/tok ≈ gatherB1 — **batching alone amortizes nothing**; the win is
exclusively the shared read. Byte accounting basis (DERIVED, §8 formula
re-verified at the pin): one IQ2_XXS [2048,512] expert slice = 4096 blocks ×
66 B = 270,336 B; one IQ2_XS [512,2048] slice = 4096 × 74 = 303,104 B;
per-token top-8 expert reads/layer = 2×8×270,336 (gate+up) + 8×303,104 (down)
= 6.4375 MiB (matches docs/QWEN4-SEMANTICS.md §8:523-525 worked example).

**Production realization (the honest part):** the verify batch's B=k+1 tokens
each carry their OWN router top-8 selection (per-token distinct ids — the
`gatherB8` condition), with **partial overlap** between the trunk token and its
draft continuations (draft tokens are predictions from the same hidden-state
region — overlap is plausible, NOT established). The fused kernel's structure
exploits whatever overlap exists: group (token,slot) pairs by expert id (the
tree's own `mmid_counting_sort_rows` `ggml-sycl.cpp:5718-5764` is the in-tree
grouping precedent), read each DISTINCT expert's rows once, accumulate into all
tokens that selected it. Then:

```
realized byte-amortization = (B × 8) / |distinct experts across the batch|   ∈ [1, B]
```

— exactly 1× when all ids are disjoint (no worse than a batched gather, still
wins the sync removal), exactly the lab ceiling when all tokens share a set.
The 4.73×/2.6× numbers are the **ceiling end** of that bracket, measured at
B=8/B=4 under full sharing. **The overlap is therefore a first-class
instrumented quantity (WI-4: distinct-vs-total counter per verify batch), not
an assumption** — and the off-host schedule model
(`scripts/mtp_dv_amortization_model.py`, tested) computes the byte-amortization
exactly from id sets and maps it to a time expectation anchored on the lab
curve, flagging the anchor as an ESTIMATE between measured points.

**Expected-effect class (DERIVED, basis shown; UNMEASURED end-to-end):**
expert role = 264-277.5 MiB/tok = 13.8-14.3% of the 1936.1 MiB budget and
~5.02 ms/tok of the 29.97 ms/tok decode-time model (16.8%) —
results/2026-12-07-gemv-roofline.md:277-287 + docs/QWEN4-SEMANTICS.md §8:559
(RECORDED). At full-overlap ceilings for B=3 (interpolating the lab's B=2/B=4
rows: down ~4.3×, gate/up ~2.6×) the verify-side expert role cost drops toward
~1/2.6-1/4.3 of current → role -60..-75% → **-3.0..-3.8 ms/tok ≈ +10-13% t/s
class** IF (a) overlap is high, (b) the verify expert path is the bottleneck
of the verify forward, and (c) the lab rate converts to production 1:1 (the
expert-path record's open conversion risk, §3.2 of that record). With partial
overlap ρ the realized amortization scales as `1 + ρ·(ceiling-1)` (byte-model
identity; the model script computes it exactly). At realistic ρ the class is
single-digit-% up to the ceiling. **The go/no-go is set on the WI-0 census +
the WI-4 overlap counter + the per-phase split — measured, not asserted.** The
sync-removal term (120.9-class host syncs per verify round at the 20-80 µs/op
serialized-floor class = 2.4-9.7 ms/round, DERIVED from the optime floor
discount, results/kernel-expert-path/README.md §1.4) stacks on top and is
era-independent (it exists in the healthy era too — it is structural).

### 3.4 The B=8 gate/up local-memory wall — root cause + fix design

**Root cause (RECORDED, results/2026-12-07-gemv-roofline.md:259-263 + code
re-verified at kernel-lab/src/gemv_bench.cpp:1086-1112, :429-457):** the fused
kernel's per-work-item live state is `float accs[B]` + `const float* xptr[B]`
+ a materialized `float w[32]` per ib32 group + the B×32-FMA loop. At B=8 on
the IQ2_XXS gate/up shape (K=2048 → nblk=8 blocks/row × 8 ib32 × 4 grid
lookups — the longest per-row chain of the three production shapes) the
structure exceeds the per-thread register budget and **spills to local
memory**: measured 172.6-173.4 µs total (12.5 GB/s = 5.6% of the 224 GB/s
roof) vs fusedB4's 60.9 µs total for the SAME weight bytes — a 2.84× time
increase for 2× the tokens (per-token WORSE than B=4). The down shape (IQ2_XS,
K=512, nblk=2) does not wall at B=8 (54.7-56.3 µs, 44.3 GB/s, 4.73× amort) —
the wall is IQ2_XXS-gate/up-specific (the longer block chain keeps the spilled
state live longer). B=5-7 is UNMEASURED (the lab probed 2/4/8 only).

**Fix design (the F-EP4 recorded direction, engineered —
results/kernel-expert-path/README.md:380-385: "row-tiling/smem staging + the
v3b block structure"; UNMEASURED as a kernel until WI-1):**

1. **smem staging**: stage the dequantized weight tile (the 32-weight `w`
   group, or a row-tile of groups) in LOCAL memory once per (slot,row,block)
   and read from smem for all B token accumulators — moves `w[32]` out of
   per-thread registers into per-WG smem. `accs[B]` stay in registers (B≤8
   floats — fits); `xptr[B]` become stride computations (`x + t*K` — zero
   pointer registers). Budget gate (WI-1 correctness/measurement item):
   `smem_per_WG × WGs_per_CU ≤ device local_mem_size` — a device-property
   check, recorded as a gate not an assumption (the B50's local-mem size is a
   `device::get_info` query at kernel init; the production MMVQ path's own
   local-mem gate precedent: `fused-gemm.cpp:1461-1463`).
2. **row-tiling**: split the N=512 output rows across more work-items so each
   handles a row-tile × B tokens with bounded live state; keeps the grid at
   full coverage (the production MMVQ grid is already full-coverage at 4096 WGs
   — results/kernel-expert-path/README.md §4: "the v2k distribution does NOT
   transfer; only the compute-structure fixes do" — the fused kernel inherits
   that grid shape; the v2k split-K lesson applies to the B=1 gather, not here).
3. **v3/v3b block structure (the MODE template)**: the dequant block inside
   the fused kernel is `template <int MODE>` exactly like the lab's
   `row_iq2_*_m<MODE>` (gemv_bench.cpp:195-298): MODE=1 (v3) loads each
   32-weight group's grid entry ONCE as uint64 + register byte-extracts
   (arithmetic order preserved — bitwise-identical output on little-endian,
   lab gate 2048/2048); MODE=2 (v3b) additionally factors the per-group scale
   out of the inner product (`acc += db*inner` — one fewer fp mul per weight,
   shorter dependency chain, AND reduced live registers: no `w[32]`
   materialization — the re-association is ~1e-7 rel class, lab gates
   1.5-1.8e-7 rel). **The v3b structure is part of the wall fix, not just a
   rate improvement** — it shrinks the live set that spills.
4. **B-threshold structure switch (DESIGNED)**: B≤4 → direct `accs[B]`
   structure (measured fine at B=2/4 on all three shapes); B≥5 → wall-fixed
   structure (smem staging + tiling + MODE blocks). The threshold is a
   compile-time constant; B=5-7 is the UNMEASURED band, so the conservative
   reading (wall-fixed structure for ALL B≥5) is the design default, with
   WI-1's lab A/B at B∈{2,3,4,5,8} as the gate that confirms or moves it.
   Production v1 runs B=n_max+1 (B=3 at the slice's n_max=2 — in-spec for the
   direct structure today); the wall fix is the B=8 headroom (n_max≤7) and the
   recorded-prize realization (the 4.73× number IS the B=8 point).

### 3.5 The two variant branches + the swap point (pending F-EP1)

| | branch A — v3 (bitwise-exact) | branch B — v2kv3b (re-associated) |
|---|---|---|
| block structure | uint64 grid-entry load + register byte-extracts; arithmetic order preserved (gemv_bench.cpp:219-229 MODE=1; production analogue: vecdotq.hpp:1555 byte-pointer dot → uint64-entry, the in-tree IQ2_XS precedent at :1590/:1603) | + factored group scale `acc += db*inner` (gemv_bench.cpp:206-218 MODE=2) |
| correctness contract | **BITWISE** vs stock path (lab gate precedent 2048/2048 bit-identical, results/kernel-expert-path §2.2; production gate: PRE/POST-PATCH dump equality — the sibling's `test_mmvq_iq2xxs.cpp --dump` pattern) | **≤1e-7 rel** tolerance class (lab 1.5-1.8e-7; production precedent 1.49e-7 SYCL / 1.49e-8 CPU, engine-op record §B.ii) + E2E PPL parity (rel-delta ≤0.02 precedent: ENGINE-SLICE 1.1030 vs 1.1028) |
| lab rate evidence (verdict window) | v2kv3 +20.9-24.2% (gate/up/down) | v2kv3b up to +25.5% (down); gate/up +21-23.5% |
| determinism angle | bitwise-stable AND equal-to-stock by construction — the strongest candidate for the §6 determinism hypothesis | deterministic per-build (fixed order) but re-associated — equal-to-itself, not equal-to-stock |
| wall-fix role | entry-extract cuts the grid-table L1 loads 8×→1× per group; shorter chain | additionally removes the `w[32]` materialization (smallest live set) — the strongest spill relief |

**Swap point (marked):** the dequant-block routine inside the fused kernel is
the `MODE` template parameter — ONE function, two instantiations
(gemv_bench.cpp:195-298 is the reference shape; the production kernel ships
both behind the template + an env/compile-time default). The amortization
structure (expert grouping, row-tiling, smem staging, B-threshold, sync
removal) is **identical in both branches** — the task's dependency note holds:
the amortization STRUCTURE is independent of F-EP1's choice. What F-EP1's
decision sets is: (a) which MODE is the production DEFAULT (so the B=1 decode
dot and the B>1 fused kernel use one arithmetic — no two dequant structures in
one tree), and (b) which correctness gate is the release criterion (bitwise vs
1e-7+PPL). **Decision location: `results/kernel-fep1/`** — absent from master
at design time (2026-12-09); the sibling's committed record §1.1 (head
`2690c07`, unmerged, in-progress) explicitly chooses v3 + documents that v3b
has no production analogue on the int path (header note above) — the
implementation child reads the MERGED state before WI-2 and records the choice
in the validation record. Fallback if the merged decision is absent at
implementation time: ship both modes, default MODE=1 (v3) per the observed
signal, and let the landed decision flip the default — a one-line change + the
corresponding gate selection, never a redesign.

**Activation-arithmetic refinement (added after reading the sibling's §1.1,
2026-12-09T22:1xZ):** the production fused kernel (WI-2) must state which
activation arithmetic it uses, and it should MATCH F-EP1's landed form.
Production MMVQ pre-quantizes activations to q8_1 (one pre-kernel) and dots in
INT arithmetic with the group scale applied once per group
(`vecdotq.hpp:1566-1567`) — in that form the accumulation is ALREADY factored
and **v3b's scale-factoring is a no-op** (the sibling's finding: "nothing to
factor"); the v3 weight-side entry-extract (uint64 grid-entry load + register
byte-extracts) is the transferable restructure, and it is bitwise-exact. The
lab's fp32-activation form (the fusedBn probes, gemv_bench.cpp:429-489) is
where the v3/v3b fp branch distinction is real — that is the WI-1 lab structure
and the recorded alternate branch. Consequence for WI-2: prefer the **int-accum
form with v3 weight-side entry-extract** as the production default if F-EP1
lands v3 (matches the B=1 path's arithmetic class ⇒ bitwise-comparable outputs
across B=1 and B>1 — the strongest determinism posture, §6); keep the fp MODE
template for the lab/wall-fix work and as the recorded branch-B alternate. The
swap point is unchanged: it is still the one template parameter, and the
amortization structure around it does not move.

### 3.6 VRAM budget (risk-list item, designed here)

Body residency: part-1 = 11.06 GiB (10.78 GiB VRAM-resident per
docs/QWEN4-SEMANTICS.md §7; device ~16.7 GiB per docs/MODEL.md:68-72; HOST.md
clinfo 15.13 GiB global — both numbers carried as recorded, not reconciled).
The fused path adds **NO new resident tensors**: kernel scratch comes from the
existing compute pool (`ggml_sycl_pool_alloc` precedent — `mmvq_fused`
`ggml-sycl.cpp:5683`; the grouped schedule's tile buffers are already pool-
allocated), smem staging is per-WG local memory (no global cost), and the
per-token accumulator/partials buffers are B×8×N f32 per node (≤128 KiB at
B=8,N=512 — trivial). The BMG VRAM check (`ggml-sycl/common.cpp:152-186`,
default-on) gates MODEL-buffer loads only (`type == GGML_SYCL_MEM_BUFFER`
`:160`) — pool scratch does not trip it, but WI-2's correctness gate includes
a load-time VRAM-delta check (fused-vs-stock ≈ 0) so the claim is verified,
not assumed. The draft context's KV (layer-40 attn+indexer) + trunk KV at
ctx 8192 (~0.26 GiB, docs/SERVING.md §5.1 sizing) are unchanged by this design.

---

## 4. Instrumentation design (question 3)

### 4.1 Existing surfaces (cited — the fused path extends, never replaces)

| surface | citation | today |
|---|---|---|
| acceptance log line | `tools/server/server-context.cpp:831-835` | `SLT_INF "draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f"` — parsed by `scripts/eval_harness.py:534-538` (`parse_acceptance` regex) |
| per-position acceptance | `:836-838` (TRC) | "acc per pos = (…)" |
| slot stats counters | `server-context.h:432` (`n_accepted_per_pos`), `server-context.cpp:4991-4999` | `n_draft_accepted`, `n_draft_verif_steps`, per-pos counts (resized to n_max) |
| draft totals | `:3919` | `slot.stats.n_draft_tokens += draft.size()` |
| /metrics (Prometheus) | `:5143-5163` (`metrics_on_prediction`) | n_draft_tokens/accepted/verif_steps/per-pos aggregated; `--metrics` arg.cpp:3661-3667 |
| slot JSON | `:843-850` (`to_json`) | `{"speculative", can_speculate()}` — a BOOL; the draft counters are NOT in the slot JSON today |
| harness record schema | verdict-schema-v1.0 JSON+MD (ENGINE-SLICE §6 contract) | every harness command emits stamped records |

### 4.2 New counters the fused path must expose (DESIGNED)

| counter | what it proves | landing |
|---|---|---|
| **`spec_expert_overlap`** — distinct experts selected across the verify batch vs B×8 total (per round; cumulative in slot stats) | the REALIZED amortization (turns the §3.3 ceiling bracket into a measured per-run number; `realized = B×8/distinct`) | slot stats + per-round TRC line + /metrics + slot-JSON extension |
| `spec_draft_steps`, `spec_catchup_skipped` | the draft-side scheduling effect (WI-3) — how many forwards/round, how many catch-ups skipped in-graph | same surfaces |
| `spec_fused_kernel_calls`, `spec_fused_weight_bytes_saved` | the fused kernel actually fired + the byte amortization realized vs the stock path (runtime proof of §3.3) | same surfaces |
| per-phase device-vs-host time split (draft / verify / accept) | the fixed-cost attribution (§2.4's ≈35 ms/forward class, decomposed per era) — tooling: the optime guard pattern (re-apply `optime.diff`, results/2026-12-08-tier-envelope/pathology-investigation/optime/FINDINGS.md §Repro; F-EP3 precedent) | log line + record (not slot JSON — too high-rate) |
| residency-check + warmup-fired flags (round start) | the §5 collapse-immunity mechanism is observable | TRC + record |

### 4.3 Serving-contract exposure (what the engine must expose for SERVING.md §2/§6)

- The acceptance log-line format stays parse-compatible (the harness regex
  keeps working); new fields ride a NEW TRC/INF line pattern + the slot-JSON
  extension (backward-compatible: the `"speculative"` bool stays; a
  `"spec_draft"` sub-object is added — the §9 slot-API contract lesson
  (action-as-query-param) is unaffected since these are read-side fields).
- /metrics gains the new counters (Prometheus surface, `--metrics`).
- **Stamping discipline (the attribution record's lesson, §Implications 4):**
  every MTP-on measurement record carries temperature/seed/cache_prompt/
  n_predict + window class + sha probes + stack stamp. The harness record
  schema already stamps the request body; the fused-path counters join the
  same record (verdict-schema-v1.0 + the new fields).
- The serving posture policies (sampling-pin / warmup-lead / tail-risk —
  docs/SERVING.md §6) govern the fused path UNCHANGED; WI-3's engine-fired
  warmup primitive makes the `mtp_lead` policy testable inside the engine
  (§5) but does not replace the serving-layer policy until validated.

---

## 5. Collapse-immunity (question 4) — design intent + verification plan, NOT fact

**What stock does that is GPU-state-context-dependent (the correlation,
RECORDED):** both historical collapses followed a GPU-state anomaly
(post-unbind/bind wedge recovery; post-7.5h-idle) — attribution record §Combined
evidence; mechanism UNVERIFIED; leading suspect = draft-path weights/buffers
evicted or re-streamed after idle/reset. The stock draft path is a host loop
(`speculative.cpp:2290-2393`) submitting per-step forwards whose buffers/KV/
graph state live in device contexts with NO residency knowledge — it trusts
the driver/queue state to be warm, and pays the per-forward fixed-cost class
(§2.4) whenever it is not. The load-time BMG VRAM check
(`ggml-sycl/common.cpp:152-186`) gates LOADS only — nothing re-validates
residency at round time, and the load-time warmup run
(`common.cpp:1514-1553`, record-cited docs/SERVING.md §6) "does not exercise
the draft path" (the gap the serving-layer `mtp_lead` stopgap exists for).

**What an engine-controlled draft path changes (DESIGNED — the four surfaces):**

1. **Explicit buffer ownership + round-start residency check**: the engine
   owns the draft path's buffers (blk.40 + head + output + draft KV) and
   verifies residency at round start (a device-memory delta query — the
   `g_ggml_sycl_dev_alloc_bytes` accounting precedent, `ggml-sycl/common.cpp:152-160`)
   instead of trusting idle-survived state. Closes the eviction suspect by
   construction: a cold draft path is DETECTED at round start, not discovered
   as a 0.4× token rate.
2. **Engine-fired warmup primitive**: the throwaway warmup lead becomes an
   engine call (draft-path-exercising, unlike the load-time warmup — the §6
   gap), so the mitigation is testable inside the engine and the serving
   policy's `mtp_lead` becomes redundant-if-validated rather than a stopgap.
   (E3's rising within-session trend 35.8→45.5 t/s is the LEAD, UNVERIFIED —
   attribution record §E3.)
3. **No per-step host sync**: the fused submission (WI-3) removes the
   serialization surface a cold/slow context would stall on (the §2.4
   fixed-cost class — structural in both eras).
4. **Fixed graph structure per draft step**: no 2-context graph switching per
   step beyond the unavoidable ctx_tgt/ctx_dft round boundary; the draft
   graph is built once and reused (the graph-mtp build is already shape-stable
   at B=1 — `qwen4exp.cpp:590-679`).

**Verification plan (how the claim gets tested — the attribution record's
protocols, run against fused vs stock):**

- **V-C1 collapse-repro (OPTIONAL, monitored window only, user-approved)**:
  xe unbind/bind 0000:01:00.0 → first MTP generation → expect collapse if the
  GPU-state hypothesis holds (attribution record §Repro; ~10 min;
  wedge-recovery procedure documented — QEMU power-cycle is the ONLY recovery
  for a wedge, results/2026-12-07-baseline/incident_gpu_wedge_20261207/, so
  this step is deliberately NOT automated and bounded). Run fused-vs-stock,
  **n≥3 repeats each** (the lottery lesson: "determinism/intermittent-class
  claims need REPEATED probes before any causal verdict" —
  docs/RESUME-20261209.md conventions). Verdict classes: fused survives where
  stock collapsed → immunity CONFIRMED (upgrade intent→verified); fused
  collapses too → the mechanism is NOT draft-path state (device-global) →
  record updated, the immunity claim WITHDRAWN.
- **V-C2 long-idle observation**: first-MTP-after-natural-long-idle on both
  paths (the 15:44Z collapse context, without the forced reset).
- **V-C3 warmup-mitigation test**: idle → throwaway 32-tok generation → real
  MTP generation vs cold-first (attribution §Repro; tests surface 2).
- Until V-C1..3 run, every collapse-immunity statement in this record and in
  docs/MTP-DRAFT-VERIFY.md carries **DESIGNED/HYPOTHESIS** status.

---

## 6. Determinism hypothesis (question 5) — HYPOTHESIS, verification plan required

**The open cell (RECORDED, docs/SERVING.md §6.1 — the contract of record):**
bit-exact greedy serving WITH MTP-on is UNAVAILABLE; MTP-on = best-effort;
MTP-off = the only stable determinism cell. Evidence: the fixture-protocol
probes diverged 3/3 on the patched tree in BOTH configs (quiet + contended);
the stock 12-08 pin was INTERMITTENT (PASS 3/3 identical, then DIVERGED 3/3
ten minutes later, same protocol/window class) → **fp/race class**; the build
axis is directional-not-decisive; the per-patch bisect was DEFERRED by user
decision 2026-12-09 with the explicit note "revisit at a phase boundary **if
the fused draft-verify kernel does not land first**" (§6.1) — **this design is
that phase-boundary candidate.**

**The hypothesis (HYPOTHESIS — marked, not claimed):** a fused,
engine-scheduled draft-verify path could restore bit-exact greedy MTP-on,
because it removes the recorded race/fp surfaces:

1. **Fixed accumulation order**: the fused kernel's arithmetic order is fixed
   by construction — the v3 branch (§3.5) is bitwise-exact vs stock by
   construction; the v3b branch is deterministic-per-build (fixed order, just
   re-associated). No atomics/nondeterministic-reduction class IF the kernel
   ships a fixed grouping order (the counting-sort grouping must be
   order-stable — a WI-2 design constraint: stable sort by (expert, token),
   recorded).
2. **Backend sampling determinism**: the draft sampling moves to the device
   sampler chain (in-tree, default-on — `common.h:352`; `llama_set_sampler`
   `speculative.cpp:2004-2018` region): deterministic top-k on device with
   the sampler RNG reset to the seeded state per round (the ctor resets smpls
   per `begin()` — `speculative.cpp:2077-2082` region; the load-time-warmup
   RNG-reset precedent `common.cpp:1514-1553`).
3. **No host-loop race surface**: the per-step host sampling + h-row memcpy
   (the stock race suspects) is removed by the engine-scheduled submission
   (WI-3) + dev_rows h-passing (no D2H/H2D reorder window).
4. **The fp/race class caveat (honesty)**: the divergence root cause is
   UNLOCATED (the bisect was deferred) — the fused path might inherit a
   device-side fp nondeterminism the RE has not seen. The v3 branch is the
   defense (bitwise-exact by construction); the verification below is what
   decides.

**Verification plan (V-D, required before any contract claim):**

- **V-D1 fixture protocol**: `eval_harness.py determinism --repeats 3
  --n_predict 64` (temp0/seed1234/cache_prompt=false — the measurement
  posture, SERVING.md §6/§9 step 3) on fused MTP-on, QUIET window, **n≥3
  FRESH server instances** (the intermittent lesson — one PASS proves
  nothing; the 12-09 record: PASS 3/3 then DIVERGE 3/3).
- **V-D2 output-preservation gate (the stronger test)**: fused MTP-on greedy
  output == **MTP-off greedy output**, token-for-token, at temp0. Speculative
  decoding is output-preserving at greedy; any divergence is an
  acceptance/kernel bug, not just nondeterminism. (Precedent that the gate is
  meaningful: the engine-slice record's MTP-on determinism PASS 3×64
  token-identical under the full config incl. MTP, 12-08 quiet.)
- **V-D3 same-window stock-MTP control re-run** (never assume the control —
  the intermittent class) + **cross-window repeat** (the PASS-then-DIVERGE
  ten-minutes-later class demands a second window).
- Verdict: V-D1×n ∧ V-D2 ∧ V-D3 across instances/windows → the §6.1 open cell
  becomes a **candidate for restoration** (the contract flip is a
  parent/serve-doc decision at merge time, not this record's to make —
  SERVING.md §6.1 is the contract of record and stays MTP-off until the flip
  is decided); FAIL/DIVERGE → the fused path inherits the fp/race class →
  the MTP-off contract stands and the finding is recorded (negative results
  close the deferred bisect's question cheaply: "does a structural fix remove
  the race surface? no/yes").

---

## 7. Host-validation protocol (the implementation child's execution plan)

Executable skeleton: `scripts/mtp_dv_validate.sh` (dry-run tested off-host;
the GPU arms call the existing harness scripts). Protocol of record:

### 7.0 Preconditions
- F-EP1 decision landed (`results/kernel-fep1/` read; MODE default chosen +
  recorded) OR the fallback rule applied (§3.5).
- Build-tree window agreed with the F-EP1 owner: **F-EP1 owns the host build
  tree + GPU this session** — the fused kernel's builds must not run
  concurrently with F-EP1's (the engine-op lesson: "Build completion is the
  serialization point for ALL remaining GPU validation"; the server binaries
  LOAD from the build tree being written → run3/run4 arm failures,
  results/2026-12-09-engine-op/README.md:87,242-247). Narrowed `--target`
  builds; detached jobs with done/rc markers (RESUME conventions).
- Host health: load, no chunker agent (RESUME-20261209.md:54-56 coordination
  warning — check with the user before host GPU/build work).

### 7.1 Window gating (the discipline, cited)
- sha256-1GB probes ×3 pre-flight (`mtp_ab_probe.sh:28-33` pattern;
  `fused_perf_ab.sh` probe pattern). Bands on record: **QUIET ~5.3-6.2 s**
  (docs/RESUME-20261209.md:27 "~5.3s"; HOST.md:81-82 "5.8 s" quiet / "9-16 s"
  contended; kernel-expert-path gate "<7.0 s QUIET", band 5.5-6.2; attribution
  5.45-6.20) vs **CONTENDED 9-16 s** (HOST.md) to **13-30 s**
  (RESUME-20261209.md:27). Gate: all probes <7.0 s → QUIET, proceed;
  7-13 s → marginal, defer; >13 s → contended, abort. Re-probe post-window.
- **Gated-arm abort: any arm <15 t/s → the numbers are not comparable, the
  campaign is marked ABORTED** (RESUME-20261209.md:27 "gated arm, abort <15
  t/s"; fused_perf_ab.sh abort-gate pattern: controls ≥15 t/s, drift ≤10%).
  The 15 t/s floor sits below the healthy-class controls (28.8-47.3 t/s across
  eras, RECORDED) and below the collapse class (12.7-13.6) — a <15 arm IS a
  collapse-class event, and for the fused path it additionally triggers V-C1.

### 7.2 Correctness-first ordering (timing is gated on checks by construction — the kernel-expert-path §2.2 pattern)
1. **Op-level gates (WI-1/WI-2)**: fused vs stock MUL_MAT_ID on production
   shapes B∈{2,3,4,5,8} × gate/up/down × 40 rotating instances (seed 1234+inst,
   engine-op data-gen convention); MODE=1 bitwise dump-gate (the
   `test_mmvq_iq2xxs.cpp --dump` PRE/POST-PATCH pattern); MODE=2 ≤1e-7 rel +
   PPL; harness rules carried from the engine-op S1 lessons: `no_alloc=true`
   (scheduler pass-1 trap), USM `tensor_set/get` I/O only (host-invisible
   device buffers — defect #2), poison-ids for in-place mechanisms, pad+gid
   guards (LZ non-uniform WG class).
2. **Acceptance-parity gate (WI-3)**: fused draft tokens == stock draft tokens
   on greedy prompts + acceptance-counter parity (the 0.655-identical-on-two-
   instances precedent, engine-slice record) — the fused path must not change
   draft quality.
3. **E2E PPL gate**: llama-perplexity vs reference, rel-delta ≤0.02
   (ENGINE-SLICE precedent 1.1030 vs 1.1028).
4. **Determinism fixture (V-D)**: §6 plan — runs in this protocol, quiet
   window, n≥3 instances.

### 7.3 Perf A-B-A (same window, BOTH legs)
- Arms: **[fused-MTP-on, stock-MTP-on, no-MTP]** × mirrored passes (A-B-A per
  pair). **Both A/B legs matter** (task requirement + the engine-op lesson:
  the contended-window +29-34% was amplification — the honest number is the
  healthy-window one): the fused arm must beat **stock-MTP** (the fusion
  prize) AND **no-MTP** (the MTP value) — same window, back-to-back.
- Drift gates: control-arm drift ≤10% between mirrored passes (target ≤1%;
  the expert_ab verdict ran 0.0-0.2%); cross-pass direction agreement ≤5 pp
  flag (3.3 pp precedent, kernel-expert-path §3.1).
- Stamps per run: kernel/release, compute-runtime, LZ/UR, icpx version, model
  path + sha256-prefix, all binary sha256-prefixes (the `stack.txt` pattern,
  results/kernel-expert-path/raw/expert_ab_verdict_20261209/stack.txt), window
  class + probe values, **request body (temp/seed/cache_prompt/n_predict)** —
  the attribution §Implications-4 lesson, non-negotiable.
- Acceptance recording: parse the draft-acceptance line per run
  (`eval_harness.py parse_acceptance`) + the new WI-4 counters (overlap →
  realized amortization; the §3.3 bracket resolves to a number here).
- Generation bound: ≤256 tok per arm (the mtp-sample posture); n_predict
  stamped.
- Harness: `eval_harness.py mtp-sample --log <server.log>` for the MTP arms
  (the SERVING.md §9 step-6 pattern); llama-bench tg128 A-B-A for the
  bench-path leg (`fused_perf_ab.sh` pattern).

### 7.4 Optional steps (monitored, user-approved, bounded)
- V-C1 collapse-repro (§5) — GPU-state mutation; wedge recovery is
  QEMU-power-cycle-only; NOT part of the standard protocol.
- V-C2/V-C3 idle/warmup tests (§5).
- The graph-capture interaction probe (GGML_SYCL_ENABLE_GRAPH on/off × fused —
  recorded: capture is default-OFF-solidified, RESUME-20261209.md:28-33; the
  fused kernel must be capture-safe or exclude graphs — a WI-2 risk note, §8).

### 7.5 Records
`results/<date>-mtp-dv-validation/` with: raw logs + CSVs + `stack.txt` +
`probes.log` + driver log + verdict-schema-v1.0 JSON+MD per run + the WI-4
counter extracts + the V-D/V-C verdicts. The record is the product; a PASS
here does NOT cover multi-slot concurrency, long-ctx, or the model-side levers
(§10).

---

## 8. Risk list (question 6)

| # | risk | basis (cited) | design-to-avoid / mitigation |
|---|---|---|---|
| R1 | **USM-only kernel args** — ggml-sycl allocates `usm::alloc::device` buffers, host-INVISIBLE; raw `memcpy`/`->data` I/O from the host → wild fault | engine-op record §B.ii defect #2 (fault @0xffffffffff402000, addr2line-confirmed); fix = backend `tensor_set/get` API | the fused kernel takes device pointers only; the test harness uses `ggml_backend_tensor_set/get` + `no_alloc=true` (defect #1 — scheduler pass-1 treats arena data as pre-allocated → NULL leaf buffer → compute fault); both recorded as gate rules in WI-1/WI-2 |
| R2 | **LZ non-uniform WG rejection** — Level Zero rejects/aborts non-uniform workgroup launches | the lab's standing pattern: `pad_to(total, blk)` + `if (gid >= total) return;` (gemv_bench.cpp:1028-1030, :1061-1062); roofline-campaign lesson | the production kernel pads the nd_range to WG multiples + guards every gid; the WI-1 correctness suite runs under the LZ selector (the lab's verdict-window selector) so the class is caught pre-production |
| R3 | **Fault/wedge cascade** — a device fault can wedge the card; recovery is QEMU power-cycle-ONLY | results/2026-12-07-baseline/incident_gpu_wedge_20261207/README.md; the attribution repro protocol is "monitored window only, deliberately not automated" (SERVING.md §6); engine-op S1: a truncated-chain shape crashed the in-tree topk-moe pass (NULL-deref) — pass/shape fragility is a real fault class | (a) the standard protocol never mutates GPU state (no unbind/bind; V-C1 is optional/user-approved); (b) bounded generations ≤256 tok; explicit-PID stop (never pkill — mtp_ab_probe.sh:50-57 pattern); health probes around every arm; (c) **conservative eligibility gates that bail to the stock path on any unexpected shape** — the fused kernel is never the only path (the stock grouped/per-expert paths remain as fallbacks, §3.2); (d) the engine-op build-tree lesson (binaries load from the tree being written → arm failures mid-campaign) — builds serialized with the F-EP1 owner |
| R4 | **VRAM budget** — fused batch reads vs the 11.06 GiB body residency; the BMG VRAM check hard-fails an overflowing model-buffer load | §3.6; ggml-sycl/common.cpp:152-186 (default-on :154/:488); MODEL.md:68-72; QWEN4-SEMANTICS §7 | no new resident tensors; pool scratch only (`ggml_sycl_pool_alloc` precedent); smem is per-WG; WI-2 gate includes a load-time VRAM-delta check (fused-vs-stock ≈ 0) — verified, not assumed |
| R5 | **F-EP1 interaction / merge order** — the sibling is patching the MMVQ IQ2 compute structure (vecdotq.hpp:1555 dot; mmvq.cpp) in the production B=1 path NOW; the fused kernel adds a B>1 branch in the SAME dispatch region (ggml-sycl.cpp:5778-5848) + may share the dequant-block structure | sibling worktree state observed 2026-12-09 (engine-patches-fep1/0001, then committed record §1.1 head 2690c07 unmerged — chooses v3, documents v3b-has-no-production-analogue); engine-op 5-patch precedent | **merge order: F-EP1 lands first** (it is in flight and owns the host); the fused kernel rebases on it; the shared surface is the dequant-block MODE structure (§3.5 — one arithmetic, two branches, the default follows F-EP1; activation-arithmetic refinement: prefer the int-accum form with v3 weight-side entry-extract in production); textual-conflict risk in ggml-sycl.cpp is real but the functions are adjacent-not-identical (F-EP1: the B=1 dot in vecdotq.hpp/mmvq.cpp; fused: a new B>1 branch + eligibility) → rebase + re-run the op-level gates after merge; the implementation child checks `results/kernel-fep1/` FIRST |
| R6 | **Overlap dependence** — the 4.73× is the shared-set ceiling; production realization = f(router overlap), UNMEASURED | §3.3 (bracket [1×, ceiling]; gatherB8 ≈ gatherB1 proves batching-alone amortizes nothing) | the overlap counter (WI-4) is a first-class deliverable; the go/no-go is set on the realized number; the kernel structure is no-worse-than-gather at ρ=0 (it degenerates to a batched grouped read + the sync removal) |
| R7 | **Acceptance-quality regression** — the fused path must not change draft quality | the draft loop's sampler chain/p_min/dev_rows semantics (speculative.cpp:2325-2345) | WI-3 gate: identical draft tokens + acceptance-counter parity vs stock on greedy prompts (the 0.655-identical precedent); p_min/n_min/early-stop semantics carried over exactly (a silent drift changes the economics) |
| R8 | **B>1 dispatch census unknown** — which branch the verify batch's expert nodes take today (grouped GEMM vs per-expert loop + sync) is shape/state-gated; the nodes might split across backends | §2.3 (eligibility gates :5639/:5769-5777/:5805/:5838-5848); the engine-op census lesson (the router chain was SYCL-assigned but the indexer TOP_K_MASK split to CPU — splits are invisible without GGML_SCHED_DEBUG=2) | **WI-0 is a no-code RE gate that runs FIRST**: census a verify decode at the pin; if the nodes split or the fused route cannot express the batching → the new-GGML_OP fallback (§3.2) is revisited with the census evidence |
| R9 | **Graph-capture interaction** — GGML_SYCL_ENABLE_GRAPH + the fused kernel's pool scratch / stream-wait patterns | capture is default-OFF-solidified (RESUME-20261209.md:28-33 — refuted as a win: −1.1% bench re-measure, neutral serving); the per-expert loop's `stream->wait()` (:5847) is capture-unfriendly | the fused design does NOT depend on graph capture; WI-2 records a capture-safety note (no host syncs in the fused path = capture-friendlier than the fallback, but untested — the §7.4 probe settles it if anyone flips capture) |
| R10 | **Draft-side experts are Q4_K, not IQ2** — blk.40's expert stack (13.5 MiB/step active, 432 MiB full) is the format outlier; the v1 fused kernel covers the trunk IQ2 verify path only | §2.2 (QWEN4-SEMANTICS §8:51,56-58); gemv_bench.cpp:419 (the lab has row_q4_K dequant — a fusedBn Q4_K variant is new kernel work) | scope decision of record: v1 = IQ2 verify-side (the measured prize); the Q4_K draft-expert fusion + the blk.40 requant lever (~4× draft-step byte cut, §5:352-353) + the output.weight vocab-split lever ("the biggest lever", §5:354-355) are WI-6/§10 follow-ups — recorded, not silently dropped |

---

## 9. Numbered work items (the implementation child's sequence)

Format: target file:function → change → expected effect class → correctness
gate → measurement plan. Effect classes: AMORT (expert-read amortization),
SYNC (host-serialization removal), FIXED (per-step fixed-cost removal),
OBS (instrumentation), RE (knowledge, no code).

**WI-0 — verify-batch dispatch census (RE, no code, runs FIRST).**
Target: host, `GGML_SCHED_DEBUG=2` + `llama-bench -v` (the engine-op S9
pattern — bench nulls the log callback without -v, results/2026-12-09-engine-op/
README.md:69,476) on a verify decode at the pin. Change: none. Effect: RE —
(a) which MUL_MAT_ID branch B>1 IQ2 takes today (:5805 grouped vs :5838
per-expert+sync), (b) split-freeness of the verify batch's expert nodes.
Gate: census log committed under results/mtp-draft-verify-design/raw/.
Measurement: node counts per branch. Output decides whether §3.2's
backend-internal route holds or the new-op fallback is revisited (R8).

**WI-1 — lab wall-fix prototype (kernel-lab/src/mtp_dv_fused.cpp — new file;
extends the existing machinery, does NOT edit gemv_bench.cpp which is
parent/sibling-adjacent).**
Change: the fused batched expert-read kernel generalized from
`expert_fused_h` (gemv_bench.cpp:1085-1112): expert-grouped (token,slot) pairs
(counting-sort pattern, ggml-sycl.cpp:5718-5764), read-once-per-distinct-expert,
B accumulators; the §3.4 wall fix (row-tiling + smem staging + MODE-template
dequant blocks reusing `row_iq2_*_m<1|2>` :195-298); the B-threshold structure
switch (§3.4-4). Formats: IQ2_XXS (gate/up) + IQ2_XS (down) v1.
Effect: AMORT + wall removal. Expected: B=8 gate/up 172.6-173.4 µs → ≤
fusedB4-class per-token (≤15.2 µs/tok × 8 = ≤121.6 µs total, i.e. the wall
gone); B=8 down preserves 4.73×; B=5-7 band characterized (UNMEASURED today).
Correctness gate: (a) MODE=1 bitwise vs the double-accum reference on identical
packed bytes (§2.2 harness pattern — 2048/2048 precedent); (b) MODE=2 ≤1e-7
rel; (c) production shapes B∈{2,3,4,5,8} × 3 shapes × 40 rotating instances
(seed 1234+inst); timing gated on checks by construction.
Measurement: same-window A/B vs the committed gatherB1/fusedB4/fusedB8
baselines (expert_ab.sh probe-gated pattern; REPSMS=400; drift gate; LZ
selector; the R2 pad+gid pattern under LZ).

**WI-2 — production fused kernel (ggml/src/ggml-sycl/mtp-dv.cpp — new file;
+ ggml-sycl.cpp:5778-5848 dispatch branch + eligibility gate).**
Change: the WI-1 kernel productized: USM device-pointer args only (R1);
pad+gid guards (R2); pool scratch (`ggml_sycl_pool_alloc` precedent :5683);
**zero host syncs** (ids consumed on device — removes the :5838-5848 D2H+wait
per node); stable grouping order (the §6 determinism constraint); eligibility
gate sibling to `mmvq_eligible` (:5633-5651) + `device_sched_eligible`
(:5769-5777): ne12>1 ∧ IQ2_XXS/XXS/XS ∧ f32 ∧ contiguous ∧ ids i32 [8,B] ∧
shape gates; env override `GGML_SYCL_MTP_DV=0/1`; MODE default per F-EP1
(§3.5 — read results/kernel-fep1/ first); other backends decline (supports_op
default). Effect: AMORT + SYNC (120.9-class syncs/round). Correctness gate:
`test_mtp_dv_fused.cpp` (the engine-op test_router_fused/test_mmvq_iq2xxs
harness pattern — no_alloc=true, tensor_set/get I/O, poison-ids, both
backends where applicable, tolerance class per MODE, bitwise dump-gate for
MODE=1, PRE/POST-PATCH equality) + the load-time VRAM-delta check (R4).
Measurement: op-level device-time A/B + optime per-node (F-EP3 tooling) +
E2E (WI-5). **Merge-order: after F-EP1 lands (R5); rebase + re-run gates.**

**WI-3 — engine-controlled draft path (common/speculative.cpp + tools/server/server-context.cpp).**
Change: (a) the draft() loop (:2245-2409) restructured — engine-submitted
round scheduling without per-step host sampling round-trips where the backend
chain allows (backend_sampling enforced, common.h:352; llama_set_sampler
:2004-2018 region), dev_rows enforced (:2049-2056), per-step logits D2H
removed (the 0.97 MiB/step class); (b) round-start residency check for the
draft path (the §5-1 mechanism — closes the idle-eviction suspect); (c)
engine-fired warmup primitive (the §5-2 mechanism — the mtp_lead gap); (d)
catch-up skip where the draft KV can advance in-graph (§2.5 lever); (e) the
verify-batch formation unchanged (:655-683) but routed through the WI-2
kernel; (f) the WI-4 counters hooked at the round boundary. Effect: FIXED +
collapse-suspect mitigation + SYNC. Correctness gate: identical draft tokens
+ acceptance-counter parity vs stock MTP on greedy prompts (R7); the V-D
determinism fixture (§6). Measurement: WI-5 A-B-A + the per-phase timing
split. **Scope guard: no algorithm change — the same sequential draft
semantics (multi-candidate/tree = WI-7, recorded).**

**WI-4 — instrumentation (tools/server/server-context.{cpp,h} + scripts/eval_harness.py).**
Change: the §4.2 counters (overlap/distinct-experts, draft-steps,
catchup-skipped, fused-calls, bytes-saved, per-phase split, residency/warmup
flags) on the §4.3 surfaces (log-line-adjacent TRC + backward-compatible
slot-JSON extension + /metrics); harness parse extension (optional fields;
the :534-538 regex + :661-668 self-test pattern); request-body stamping per
the attribution lesson. Effect: OBS (no t/s). Correctness gate: counter
monotonicity + old-log parse regression. Measurement: the counters read out
during WI-5 — **the overlap counter resolves the §3.3 bracket to a number;
the go/no-go input.**

**WI-5 — host validation (the §7 protocol; scripts/mtp_dv_validate.sh
skeleton).** The verdict gate. Correctness-first ordering; window gating;
A-B-A both legs; drift gates; stamps; acceptance + overlap recording; V-D
determinism fixture; optional V-C (monitored, user-approved).

**WI-6 (P2, recorded follow-up).** blk.40 Q4_K fused draft-expert variant
(the lab has row_q4_K dequant — gemv_bench.cpp:419; 13.5 MiB/step active —
small absolute) + the draft-step byte levers: blk.40 expert requant
Q4_K→IQ2 (~4× draft-step byte cut, QWEN4-SEMANTICS §5:352-353) +
output.weight vocab-split/smaller draft-vocab projection ("the biggest
lever", §5:354-355) — model/converter decisions, out of kernel scope.

**WI-7 (P3, recorded follow-up).** Multi-candidate/tree draft extension
(B>1 draft batch → the draft-side amortization becomes real; algorithm +
acceptance-semantics change; gated on WI-3/WI-4 data).

---

## 10. Open questions / follow-ups (recorded, not silently skipped)

- The healthy-era per-forward fixed-cost split is UNMEASURED (the attribution
  ruled out config/window/sampling but did not decompose the per-forward cost
  in the healthy era — the ≈35 ms/forward figure is the 12-07-era DERIVED
  estimate). WI-4's per-phase timing measures it; until then the FIXED-effect
  class is bounded by the structural sync inventory only.
- The router-overlap distribution across verify batches is UNMEASURED (the §3.3
  bracket's ρ). WI-4 measures it; the schedule model
  (scripts/mtp_dv_amortization_model.py) accepts measured id sets and reports
  the realized amortization exactly.
- The B=5-7 wall band is UNMEASURED (the lab probed 2/4/8). WI-1 characterizes
  it; the B-threshold default is conservative until then (§3.4-4).
- F-EP2 (different-arithmetic expert dot — the ceiling bound +63.6-67.3% lab)
  and F-EP5 (v2k reduce attribution) carry out of the expert-path record
  (results/kernel-expert-path/README.md §5) — they compose with, but do not
  block, this design.
- Sparse FA (backlog item 4) is the sibling design; the fused draft-verify
  kernel's verify-side KV reads are unaffected (the draft context owns
  layer-40 attn+indexer KV only — §2.1).
- The determinism bisect campaign (deferred by user decision 2026-12-09,
  SERVING.md §6.1) can be closed cheaply by V-D regardless of outcome
  (negative results answer "does a structural fix remove the race surface?").

---

## 11. Honesty ledger

| claim | status | evidence |
|---|---|---|
| stock MTP driver/graph/verify mechanics | RE-VERIFIED | §2 citations, read at 0570c9701 on 2026-12-09 |
| 383.46 MiB/draft-step, 19.8% of budget | RECORDED | QWEN4-SEMANTICS §5/§8 (shapes re-verified at the pin) |
| 12.7 vs 28.8 @ 0.624 (12-07); bimodal 9/9 healthy + 2 collapses; mechanism UNVERIFIED | RECORDED | baseline record + attribution record |
| mmap-re-stream refuted for part-1; per-forward fixed cost dominates the 0.44× | RECORDED (DERIVED-estimate basis in the record) | QWEN4-SEMANTICS §5:337-349 |
| B>1 verify expert path ≠ MMVQ; grouped-or-per-expert+sync | RE-VERIFIED (branch census pending = WI-0) | §2.3 citations |
| 4.73×/token @ B=8 down, 2.6× @ B=4; gate/up B=8 wall 172.6-173.4 µs = 12.5 GB/s | MEASURED (lab, committed CSVs) | roofline record :244-267 + kernel-expert-path raw/ |
| wall root cause = accs[8]+xptr[8]+w[32] spill | RECORDED + code-verified | roofline record :259-263; gemv_bench.cpp:1086-1112, :429-457 |
| wall-fix direction (tiling/smem/MODE blocks) | DESIGNED (fix itself UNMEASURED as a kernel) | F-EP4 pointer, kernel-expert-path §5:380-385 |
| v3 bitwise / v3b 1e-7 branch contracts | MEASURED (lab gates) | kernel-expert-path §2.2/§3.1 |
| F-EP1 leans v3 | OBSERVED-UNCONFIRMED | sibling worktree patch-0001 title + test header (13:3xZ), then its COMMITTED record §1.1 (head 2690c07, unmerged, in-progress) explicitly choosing v3 + documenting v3b-has-no-production-analogue on the int path (read 22:1xZ) |
| realized amortization = f(overlap) ∈ [1×, ceiling] | DERIVED (byte-model identity) + the overlap is UNMEASURED → WI-4 | §3.3 |
| +10-13% t/s class at full overlap | DERIVED (budget model; conversion risk stated) | §3.3; UNMEASURED E2E |
| collapse-immunity | DESIGNED + HYPOTHESIS (V-C1..3 pending) | §5 |
| determinism restoration | HYPOTHESIS (V-D pending) | §6 |
| fused kernel adds no resident VRAM | DESIGNED (VRAM-delta gate in WI-2) | §3.6 |

---

## 12. Files + reproduction

```bash
# this record + the design of record + the brief
ls results/mtp-draft-verify-design/ docs/MTP-DRAFT-VERIFY.md
# off-host-tested schedule model (RPi-native, stdlib only, no GPU):
python3 scripts/mtp_dv_amortization_model.py --selftest
python3 scripts/test_mtp_dv_amortization_model.py -v
# validation-protocol skeleton (dry-run prints the gated plan; no GPU needed):
bash scripts/mtp_dv_validate.sh --dry-run
# host validation (the GPU child, §7): scripts/mtp_dv_validate.sh (no --dry-run)
```

Companions: `docs/MTP-DRAFT-VERIFY.md` (the design of record — durable spec),
`results/mtp-draft-verify-design/IMPLEMENTATION-BRIEF.md` (the self-contained
brief for the later GPU child), `scripts/mtp_dv_amortization_model.py` +
`scripts/test_mtp_dv_amortization_model.py` (the schedule/wall-budget model +
suite), `scripts/mtp_dv_validate.sh` (the validation driver skeleton).
Parent-consolidated docs NOT touched by this increment: docs/PLAN.md,
docs/KERNEL-FUSION.md, docs/SERVING.md, all pre-existing results/**.