# MTP-DRAFT-VERIFY — fused draft-verify design of record (Phase 2 kernel backlog item 3)

Spec of record for the **MTP fused draft-verify kernel** — Phase 2 kernel
backlog item 3 (docs/PLAN.md:179-183). Design-only increment 2026-12-09
(branch `feature/mtp-draft-verify-design`): no GPU measurement, no host builds
(sibling F-EP1 owns the host this session). Full source RE with file:line
citations, the evidence chain, the work-item table, and the host-validation
protocol live in the design record: **`results/mtp-draft-verify-design/README.md`**
(cited below as "the record"); the self-contained execution brief for the
later GPU child is **`results/mtp-draft-verify-design/IMPLEMENTATION-BRIEF.md`**.
Every non-obvious claim about the pinned tree is cited to `file:line` at
`0570c9701` (`~/llama.cpp_stockpin`, read over read-only ssh 2026-12-09) or
to a merged record. Honesty statuses per the CONVERTER.md §4 ledger pattern:
MEASURED / DERIVED / RECORDED / DESIGNED / UNMEASURED / HYPOTHESIS /
OBSERVED-UNCONFIRMED.

Companions: the MTP truth record (results/2026-12-08-mtp-attribution/README.md),
the expert-path record (results/kernel-expert-path/README.md — F-EP1..F-EP5),
the amortization measurements (results/2026-12-07-gemv-roofline.md:244-298),
the draft-economics RE (docs/QWEN4-SEMANTICS.md §5/§8), the serving contract
(docs/SERVING.md §2/§6/§6.1/§9), the schedule model
(scripts/mtp_dv_amortization_model.py — off-host tested).

## 1. Scope + status

IN: stock-MTP source RE; the fused draft-verify kernel design (amortized
expert reads + the B=8 gate/up wall fix in two variant branches); acceptance
instrumentation; the collapse-immunity + determinism verification plans; the
host-validation protocol; the implementation brief.
OUT (recorded): sparse FA (item 4, sibling design); F-EP1's own integration
(sibling, in flight); graph capture (default-OFF-solidified —
docs/RESUME-20261209.md:28-33); model/converter-side draft levers (record §10
follow-ups WI-6); multi-candidate/tree drafting (WI-7).

**Development-only increment status.** The design + brief + off-host-tested
schedule model land here; everything GPU-facing is **implementation pending**
— the work items (record §9) are pointer-complete, not built. No host number
is claimed by this document.

## 2. The problem, in the records' own corrected terms

Stock MTP (`--spec-type draft-mtp`, head auto-load common/common.cpp:1727) is
a second `llama_context` (type MTP) over the SAME model — weights shared,
never reloaded (common/speculative.cpp:3278-3289). Per accepted round: a
catch-up decode + up to `n_max` **sequential one-token** draft forwards
(`draft()` loop common/speculative.cpp:2290-2393), each with host-side
sampling (:2325), an h-row fetch (:2326), a ~0.97 MiB full-vocab logits D2H,
and a two-context graph switch; then ONE batched verify forward over the k+1
tokens (tools/server/server-context.cpp:655-683). The draft graph
(`graph_mtp`, src/models/qwen4exp.cpp:590-679) re-reads **383.46 MiB of device
weights per step** (blk.40 active 45.74 MiB — experts Q4_K 13.5 of it — + head
337.72 MiB, dominated by the 333.4 MiB Q5_K `output.weight` GEMV read every
draft step) = **19.8% of a trunk token's 1936.1 MiB budget**
(docs/QWEN4-SEMANTICS.md §5:334-336/§8:553-557, RECORDED; shapes re-verified
at the pin).

Three corrections shape the design (the citation chain, record §2.4):

1. The 12-07 net-negative (12.7 vs 28.8 t/s @ 0.624 acceptance —
   results/2026-12-07-baseline.md:40-58, MEASURED) was diagnosed then as
   "draft forwards re-stream mmap'd weights"; the semantics RE **refuted the
   literal mmap re-stream for part-1** (10.78 GiB body VRAM-resident; the
   SYCL BMG VRAM check hard-fails an overflowing load,
   ggml/src/ggml-sycl/common.cpp:152-186) — round bytes ≈3.0 GiB ≈1.6× control
   for ≈2.4 tokens predicts MTP *faster*, so the measured 0.44× isolates
   **per-forward fixed cost** (serialization, logits D2H + host sampling,
   2-context switching, QSA machinery; ≈35 ms/forward DERIVED-estimate, basis
   in the record) (docs/QWEN4-SEMANTICS.md §5:337-349, RECORDED).
2. The 12-08 attribution closed the question as **bimodal**: 9/9 healthy runs
   (+18-52%, acceptance 0.52-0.80) vs two historical collapses (~0.4×) sharing
   only GPU-state-anomaly context (post-unbind/bind; post-7.5h-idle);
   mechanism UNVERIFIED, leading suspect = draft-path weights/buffers evicted
   or re-streamed after idle/reset (results/2026-12-08-mtp-attribution/,
   RECORDED). Methodology lesson: the request body is an experimental variable
   — stamp it with every MTP measurement.
3. **New RE finding (this increment, record §2.3):** the verify batch's expert
   path is not the fast path — the fused MMVQ MoE kernel fires only at B=1
   (`ne12 != 1` disqualifies, ggml-sycl.cpp:5639; dispatch :5793-5797), so a
   B>1 verify batch falls to the device-scheduled grouped GEMM (:5769-5777,
   :5805) or a **per-expert loop with a full host sync per node** (ids D2H +
   `stream->wait()`, :5838-5848) — 120.9-class expert nodes per token's worth
   of layers (results/kernel-expert-path/README.md §1.1, RECORDED). Which
   branch fires is shape/state-gated → WI-0 censuses it before any kernel work.

The measured prize (MEASURED, results/2026-12-07-gemv-roofline.md:244-267 +
raw CSVs): lab fused probes — B tokens sharing one expert set, weights read
once — cut per-token expert cost **4.73× at B=8** (IQ2_XS down: 33.2 → 7.0
µs/token), 4.30× at B=4; IQ2_XXS gate/up amortize 2.6× at B=4 but **wall at
B=8** (172.6-173.4 µs total = 12.5 GB/s = 5.6% roof vs 60.9 µs at B=4 — the
`accs[8]+xptr[8]+w[32]` per-thread structure spills to local memory;
root-cause record + kernel-lab code re-verified, gemv_bench.cpp:1086-1112/
:429-457). Fix direction recorded as F-EP4: row-tiling/smem staging + the v3b
block structure (results/kernel-expert-path/README.md:380-385). Batching alone
amortizes nothing (gatherB8 ≈ gatherB1) — the win is exclusively the shared
read.

## 3. Architecture (DESIGNED — the decision of record)

**Two layers, one engine-scheduled round** (diagram + detail: record §3.1):

- **Layer A — fused batched expert-read kernel** (the 4.73× substrate): for
  the B>1 verify batch, group (token,slot) pairs by expert id (the in-tree
  counting-sort precedent ggml-sycl.cpp:5718-5764), read each DISTINCT
  expert's weight rows ONCE, accumulate into per-token accumulators. Exploits
  whatever router overlap exists between the trunk token and its draft
  continuations; degenerates safely to a batched grouped read (no worse than
  gather) at zero overlap — and still removes the per-node host syncs.
- **Layer B — engine-controlled draft path**: the draft loop restructured so
  the engine owns scheduling, buffer residency (round-start check), warmup
  (engine-fired primitive), and per-step sampling/sync removal (the in-tree
  backend-sampling chain common/common.h:352 default-on + dev_rows h-passing
  common/speculative.cpp:2049-2056 region) — attacking the fixed-cost class
  and the GPU-state-context dependence (the collapse suspect) together.

The layers are independently landable (kernel alone improves the verify
forward under the stock driver; driver alone removes syncs on the stock
grouped path) but ship as one round so WI-4 instrumentation can attribute
each effect.

### 3.1 Op placement: NO new GGML_OP (decision + precedent analysis, record §3.2)

The fused kernel is a **backend-internal, eligibility-gated kernel selection
inside the existing `ggml_sycl_mul_mat_id` dispatch** (ggml-sycl.cpp:5778-5848)
for the B>1 case, alongside (not instead of) the existing grouped/per-expert
paths. The in-tree precedent is the MMVQ fused path itself (:5633-5717 — an
eligibility gate + kernel swap, no op, no graph change). Rejected alternatives,
with the precedents that frame them: a **new GGML_OP** (the ROUTER_FUSED
5-patch machinery — engine-patches/0001-0005, incl. the GGML_OP_COUNT static
asserts ggml.c:1124/:1242 + the CPU-reference obligation + gated emission;
results/2026-12-09-engine-op/README.md §B) is the recorded **fallback** if
WI-0's census shows the dispatch-internal route cannot express the batching;
a **fusion-pass consumer** (the topk-moe pattern ggml-sycl/topk-moe.cpp:546-549)
is rejected for v1 — the expert path is already one node per (layer,
projection); there is no chain to fuse, and the pass carries the recorded
NULL-fragility class. Env/config surface: `GGML_SYCL_MTP_DV=0/1` A/B override
(the GGML_ROUTER_FUSED pattern). Other backends decline unchanged
(supports_op default — the dsv4_hc precedent).

### 3.2 Amortization model — ceiling vs realization (the honesty core, record §3.3)

```
realized byte-amortization = (B × 8) / |distinct experts across the batch|  ∈ [1, B]
```

The 4.73×/2.6× lab numbers are the **shared-expert-set ceiling** (full
overlap) at B=8/B=4. Production verify batches have per-token distinct top-8
ids with partial, UNMEASURED overlap → **the overlap is a first-class
instrumented quantity (WI-4), not an assumption**; the off-host schedule model
(scripts/mtp_dv_amortization_model.py, tested) computes the byte-amortization
exactly from id sets and maps it to a time expectation anchored on the lab
curve (anchors marked ESTIMATE between measured points). Expected-effect class
(DERIVED, basis: the 29.97 ms/tok budget model — expert role 5.02 ms/tok =
16.8%; results/2026-12-07-gemv-roofline.md:277-287): at full-overlap ceilings
for B=3 (interpolating the lab's B=2/B=4 rows) the verify-side expert role
drops toward ~1/2.6-1/4.3 → **-3.0..-3.8 ms/tok ≈ +10-13% t/s class** IF
overlap is high AND the verify expert path is the bottleneck AND the lab rate
converts 1:1 (the expert-path record's open conversion risk) — all three
UNMEASURED; the sync-removal term (120.9-class host syncs/round at the 20-80
µs/op floor class = 2.4-9.7 ms/round, DERIVED from the optime floor discount)
stacks on top and is era-independent. **The go/no-go is set on the WI-0 census
+ WI-4 overlap counter + per-phase split — measured, not asserted.**

### 3.3 The B=8 wall fix + the two variant branches (record §3.4-3.5)

Fix design (the F-EP4 direction, engineered): **smem staging** of the
dequantized weight tile (moves `w[32]` out of per-thread registers into per-WG
local memory; `accs[B]` stay in registers; `xptr[B]` become stride
computations; smem-budget gate = a device-property query, recorded as a gate)
+ **row-tiling** (bounded live state per work-item, full-coverage grid — the
v2k split-K distribution does NOT transfer: the production MMVQ grid is already
full-coverage, results/kernel-expert-path/README.md §4) + **MODE-template
dequant blocks** (the v3 entry-extract cuts grid-table L1 loads 8×→1× per
group; the v3b factored scale additionally removes the `w[32]` materialization
— the strongest spill relief) + a **B-threshold structure switch** (B≤4 direct
`accs[B]` — measured fine; B≥5 wall-fixed — the conservative default over the
UNMEASURED B=5-7 band, confirmed-or-moved by WI-1's lab A/B at B∈{2,3,4,5,8}).

| | branch A — v3 (bitwise-exact) | branch B — v2kv3b (re-associated) |
|---|---|---|
| structure | uint64 grid-entry load + register byte-extracts; arithmetic order preserved (gemv_bench.cpp:219-229; production analogue vecdotq.hpp:1555 → the in-tree IQ2_XS uint64 precedent :1590/:1603) | + factored group scale `acc += db*inner` (gemv_bench.cpp:206-218) |
| correctness contract | **BITWISE** vs stock (lab gate 2048/2048; production PRE/POST-PATCH dump equality — the sibling test_mmvq_iq2xxs --dump pattern) | **≤1e-7 rel** (lab 1.5-1.8e-7; production precedent 1.49e-7 SYCL) + E2E PPL parity (≤0.02 rel-delta precedent) |
| lab rate (verdict window) | v2kv3 +20.9-24.2% | v2kv3b up to +25.5% |
| determinism angle | bitwise-stable AND equal-to-stock by construction — strongest candidate for §5 | deterministic-per-build, re-associated — equal-to-itself, not stock |

**Swap point (marked):** the dequant-block routine is the `MODE` template
parameter — one function, two instantiations; the amortization structure
(grouping, tiling, staging, threshold, sync removal) is **identical in both
branches**. F-EP1's production choice (decision location
`results/kernel-fep1/` — absent from master at design time; the sibling's
COMMITTED record §1.1, head `2690c07` unmerged/in-progress, explicitly chooses
v3 and documents that **v3b has no production analogue** — the production dot
is q8_1-INT arithmetic with the group scale already factored per group,
`vecdotq.hpp:1566-1567`, "nothing to factor" = **OBSERVED-UNCONFIRMED** until
merged) sets (a) which MODE is the production default — one arithmetic per
tree — and (b) which gate is the release criterion. **Activation-arithmetic
refinement (record §3.5):** the production fused kernel should match F-EP1's
landed form — prefer the **int-accum form with v3 weight-side entry-extract**
(bitwise-comparable across B=1/B>1 = the strongest determinism posture); the
fp MODE branches remain the WI-1 lab structure + the recorded alternate.
Fallback if the merged decision is absent at implementation time: ship both,
default MODE=1 per the observed signal, flip on landing — a one-line change +
gate selection, never a redesign.

### 3.4 VRAM budget (record §3.6)

No new resident tensors: pool scratch only (`ggml_sycl_pool_alloc` precedent
ggml-sycl.cpp:5683), smem is per-WG, accumulator/partials buffers ≤128 KiB at
B=8. The BMG VRAM check (common.cpp:152-186, default-on) gates MODEL-buffer
loads; WI-2's gate includes a load-time VRAM-delta check (fused-vs-stock ≈ 0)
so the claim is verified against the 11.06 GiB body residency (docs/MODEL.md:68-72).

## 4. Instrumentation (DESIGNED — record §4)

Existing surfaces extended, never replaced: the acceptance log line
(server-context.cpp:831-835, parsed by eval_harness.py:534-538), per-pos TRC
(:836-838), slot stats counters (:4991-4999), /metrics (:5143-5163), slot JSON
(:843-850 — today only a `"speculative"` bool). New counters the fused path
must expose: **`spec_expert_overlap`** (distinct-vs-total per verify batch →
the realized amortization; resolves the §3.2 bracket to a number),
draft-step/catch-up-skip counts, fused-kernel invocations + weight-bytes-saved,
the per-phase device-vs-host time split (the fixed-cost attribution — optime
guard tooling), residency-check + warmup-fired flags. Landing: TRC/INF lines +
backward-compatible slot-JSON extension + /metrics; harness parse extension;
**request-body stamping per the attribution lesson (non-negotiable)**. The
serving posture (SERVING.md §6 policies) governs the fused path unchanged.

## 5. Collapse-immunity + determinism (DESIGNED + HYPOTHESIS — record §5-§6)

**Collapse-immunity (design intent + verification plan, NOT fact):** the
engine-controlled path changes four surfaces vs stock — explicit draft-buffer
ownership + **round-start residency checks** (closes the idle-eviction suspect
by construction; the load-time VRAM check gates loads only), an
**engine-fired warmup primitive** (the mtp_lead gap — the load-time warmup
"does not exercise the draft path", SERVING.md §6; E3's rising trend is the
unverified lead), **no per-step host sync**, and a **fixed per-step graph
structure**. Verification: V-C1 the attribution repro protocol (unbind/bind →
first MTP gen — monitored window only, user-approved, QEMU-power-cycle-only
recovery makes it deliberately un-automated) fused-vs-stock n≥3; V-C2
long-idle observation; V-C3 the warmup-mitigation test. Verdict classes are
pre-registered (record §5): survival-where-stock-collapsed upgrades the claim;
collapse-too withdraws it (the mechanism would be device-global, not
draft-path state).

**Determinism (HYPOTHESIS — the §6.1 open cell):** SERVING.md §6.1's contract
(MTP-on best-effort; MTP-off the only stable cell; fp/race class; bisect
deferred "revisit at a phase boundary if the fused draft-verify kernel does
not land first" — this design is that candidate) hypothesizes that a fused,
fixed-order, engine-scheduled path could restore bit-exact greedy MTP-on:
fixed accumulation order (v3 bitwise by construction; **stable grouping order
is a WI-2 design constraint**), backend-sampling determinism (seeded RNG reset
per round), and removal of the host-loop race surfaces (per-step host sampling
+ h-row memcpy). Verification V-D: fixture protocol 3×64 × **n≥3 fresh
instances** × cross-window (the intermittent lesson — PASS-then-DIVERGE needs
repetition) + the stronger **output-preservation gate** (fused MTP-on greedy
output == MTP-off greedy output, token-for-token — speculation is
output-preserving at greedy, so any divergence is a bug) + same-window
stock-control re-run. Outcome either way closes the deferred bisect's
question cheaply; the contract flip (if it passes) is a parent/serve-doc
decision at merge time, not this document's to make.

## 6. Host-validation protocol (DESIGNED — executable skeleton scripts/mtp_dv_validate.sh; detail record §7)

- **Window gating**: sha256-1GB probes ×3 pre/post; QUIET ~5.3-6.2 s (gate
  <7.0 s) vs CONTENDED 9-16 s (HOST.md:81-82) to 13-30 s
  (RESUME-20261209.md:27); marginal 7-13 s → defer. **Gated-arm abort <15
  t/s** (collapse-class event; for the fused arm it additionally triggers V-C1).
- **Correctness-first ordering** (timing gated on checks by construction):
  op-level gates (B∈{2,3,4,5,8} × 3 shapes × 40 instances; MODE=1 bitwise
  dump-gate; MODE=2 ≤1e-7+PPL; the engine-op S1 harness rules — no_alloc=true,
  USM tensor_set/get I/O, poison-ids, pad+gid guards) → acceptance-parity
  (fused draft tokens == stock on greedy prompts) → E2E PPL (≤0.02 rel-delta
  precedent) → V-D determinism fixture.
- **Perf A-B-A, same window, BOTH legs**: [fused-MTP-on vs stock-MTP-on] AND
  [fused-MTP-on vs no-MTP] — the fused arm must beat the stock MTP economics
  (the fusion prize) and the no-MTP control (the MTP value); mirrored passes;
  drift gates (controls ≤10%, target ≤1%; direction agreement ≤5 pp flag);
  full stack stamps + **request-body stamps** per run; acceptance + overlap
  recorded (the §3.2 bracket resolves here); generations ≤256 tok.
- **Build serialization with F-EP1** (it owns the build tree + GPU; the
  engine-op lesson: server binaries load from the tree being written) +
  **merge order: F-EP1 lands first**, the fused kernel rebases + re-runs its
  gates (record §8 R5).
- Records: results/<date>-mtp-dv-validation/ (raw logs/CSVs + stack.txt +
  probes.log + driver log + verdict-schema JSON+MD + counter extracts + V-D/V-C
  verdicts).

## 7. Work items (summary — full table with gates: record §9)

| # | item | target | effect class |
|---|---|---|---|
| WI-0 | verify-batch dispatch census (RE, runs FIRST — decides op placement, R8) | host GGML_SCHED_DEBUG=2 census | RE |
| WI-1 | lab wall-fix prototype (fusedBn generalized: expert-grouped read-once + tiling/smem/MODE + B-threshold) | kernel-lab/src/mtp_dv_fused.cpp (new) | AMORT + wall removal |
| WI-2 | production fused kernel (USM args, zero host syncs, stable grouping, eligibility gate, env override; MODE default per F-EP1) | ggml-sycl/src/mtp-dv.cpp (new) + ggml-sycl.cpp:5778-5848 branch | AMORT + SYNC |
| WI-3 | engine-controlled draft path (scheduling, residency check, warmup primitive, sync removal, catch-up skip) | common/speculative.cpp + tools/server/server-context.cpp | FIXED + collapse-suspect mitigation |
| WI-4 | instrumentation (overlap/distinct-experts + the rest, §4) | server-context.{cpp,h} + eval_harness.py | OBS |
| WI-5 | host validation (§6 protocol) | scripts/mtp_dv_validate.sh + harness | verdict |
| WI-6 | P2 follow-up: blk.40 Q4_K fused variant + draft-step byte levers (requant ~4×; output.weight vocab-split) | recorded, model/converter-side | — |
| WI-7 | P3 follow-up: multi-candidate/tree drafting (draft-side amortization becomes real) | recorded, algorithm change | — |

## 8. Risk register (summary — full table with citations: record §8)

R1 USM-only kernel args (host-invisible device buffers → wild fault; the
engine-op defect #2 class) · R2 LZ non-uniform WG rejection (pad + gid guards —
the lab's standing pattern) · R3 fault/wedge cascade (QEMU-power-cycle-only
recovery → design-to-avoid: no GPU-state mutation in the standard protocol,
bounded generations, explicit-PID stop, conservative eligibility gates that
always bail to the stock path, build serialization) · R4 VRAM budget (no new
resident tensors; VRAM-delta gate) · R5 F-EP1 interaction / merge order
(F-EP1 first; shared MODE structure; rebase + re-gate) · R6 overlap dependence
(4.73× is the ceiling; realization instrumented; no-worse-than-gather at ρ=0)
· R7 acceptance-quality regression (parity gate) · R8 B>1 dispatch census
unknown (WI-0 first; new-op fallback recorded) · R9 graph-capture interaction
(capture-safe-or-exclude note; capture is default-OFF-solidified) · R10
draft-side experts are Q4_K (v1 scope = IQ2 verify-side; the Q4_K variant +
model levers recorded as WI-6).

## 9. Honesty ledger (detail: record §11)

RE-VERIFIED: the stock mechanics + the B>1 dispatch reality (§2-§3 citations).
RECORDED: the economics chain, the amortization/wall measurements (lab,
committed CSVs), the branch contracts (lab gates). OBSERVED-UNCONFIRMED: the
F-EP1 v3 lean. DESIGNED: the architecture, the wall fix (UNMEASURED as a
kernel), the instrumentation, the validation protocol. DERIVED: the realized-
amortization identity + the +10-13% t/s class (UNMEASURED E2E; conversion
risk stated). HYPOTHESIS: collapse-immunity (V-C pending), determinism
restoration (V-D pending). UNMEASURED: the overlap distribution, the B=5-7
wall band, the healthy-era fixed-cost split, the E2E effect.

## 10. Known limits / not finished

- Design-only increment: nothing GPU-facing is built or measured here; the
  work items are pointer-complete, not executed.
- The realized amortization is bracket-bounded, not point-estimated, until
  WI-4 measures the overlap; the +10-13% class carries the lab→production
  conversion risk explicitly.
- The collapse mechanism is UNVERIFIED (the immunity design is intent + plan);
  the determinism restoration is a hypothesis with a pre-registered plan.
- The draft-side model/converter levers (blk.40 requant, output.weight
  vocab-split — the record's §5 lever list) are out of kernel scope and stay
  follow-ups; a kernel-only landing does NOT capture the 333 MiB/step logits
  read, which the record names "the biggest lever".
- B=5-7 wall band UNMEASURED; the B-threshold default is conservative until
  WI-1 characterizes it.
- The F-EP1 branch default is OBSERVED-UNCONFIRMED at design time; the
  swap-point rule (§3.3) is what keeps the design decision-independent.

---

## 11. Status append (2026-12-12 — kernel landed; stage-2 lane in flight)

The "implementation pending" status above is superseded:

- **WI-2 kernel LANDED** (results/kernel-mtpdv-impl/, engine-patches-mtpdv/):
  fused draft-verify kernel built + applied on the host tree; production flow
  verified. E2E verdict-grade campaign (QUIET window): **leg 1 fused-vs-stock
  +4.1% VERDICT-GRADE**; leg 2 fused-vs-nomtp **−4.4%** (MTP net-negative on
  t/s for this workload — recorded honestly); tok/J +10.6% for the MTP path.
  Correctness: G6 kernel-vs-kernel 400/400 PASS (both ids layouts); S2 TBO
  pre/post STATUS-IDENTICAL PASS; S3 PPL spot-check PASS (1.1022 vs ref
  1.1030). The composite MTP economics are OPEN (−4.4/−11.5% vs no-MTP stock)
  — the fused DV must clear the no-MTP baseline.
- **Stage 2 lane IN FLIGHT** (docs/ARCHITECTURAL-RETHINK-20261212.md §4: MTP
  fused draft-verify is the batch-first driver, 1.5–2.5× at depth expected):
  branch mtp/fused-draft-verify, record results/mtp-fused-dv/ — verdict-grade
  quiet A/B vs the no-MTP baseline.
- The 4.3–4.7×/token fused amortization (B=4–8, measured kernel-lab) and the
  62.4% stock acceptance remain the design's evidence base; the acceptance-
  dependent 1.5–2.5× band is the stage-2 expectation, not yet a product claim.
