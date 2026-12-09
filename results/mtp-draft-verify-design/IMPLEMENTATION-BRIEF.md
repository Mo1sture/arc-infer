# IMPLEMENTATION BRIEF — MTP fused draft-verify (for the later GPU child)

Self-contained execution brief for the child that implements + validates the
MTP fused draft-verify design on the B50 host. Written 2026-12-09 by the
design-only child; branch `feature/mtp-draft-verify-design`. You do the GPU
work; the design is done. **Read this first, then the design record**
(`results/mtp-draft-verify-design/README.md` — citations, evidence chain,
work-item table §9, risk register §8) **and the design of record**
(`docs/MTP-DRAFT-VERIFY.md`). The off-host schedule model
(`scripts/mtp_dv_amortization_model.py` + its test suite) is already committed
and tested — extend it, don't rewrite it.

## 0. Mission in one paragraph

Implement the fused draft-verify path for Qwen4-35B-A3B UD-IQ2_XXS MTP
speculation: (A) a fused batched expert-read kernel that turns the verify
batch's expert reads into read-once-per-distinct-expert amortized reads (the
measured 4.73×/token ceiling at B=8, realization = f(router overlap),
instrumented), including the B=8 IQ2_XXS gate/up local-memory wall fix in BOTH
variant branches (v3 bitwise-exact / v2kv3b re-associated) with the swap point
following F-EP1's landed decision; (B) the engine-controlled draft path
(residency checks, warmup primitive, sync removal); (C) the instrumentation
(overlap/amortization counters); then validate per §7 of the record:
window-gated, correctness-first, A-B-A with BOTH control legs. Nothing here is
measured yet — every effect class is a hypothesis until your records say
otherwise.

## 1. Hard constraints (coexistence + honesty)

- **F-EP1 owns the host** (GPU + build tree + measurement windows) while it is
  in flight. Check its state FIRST: `results/kernel-fep1/` (the LANDED, merged
  decision: v3 bitwise-exact vs v2kv3b re-associated for the production MMVQ
  IQ2 path) + the sibling worktree `~/arc-infer-wt/kernel-fep1`
  (branch `feature/kernel-fep1-integration`; at design time its COMMITTED
  record §1.1 head `2690c07` — unmerged, in-progress — explicitly chooses v3
  and documents that v3b has NO production analogue: the production dot is
  q8_1-INT arithmetic with the group scale already factored per group,
  `vecdotq.hpp:1566-1567`; its verification chain = S1 harness gate / S2
  bitwise gate / S3 suite / S4 PPL, pre-patch baseline PASS). If
  `results/kernel-fep1/` has landed in master: read it, adopt its MODE as the
  fused kernel's production default + its gate as the release criterion,
  record the choice in your validation record. If not: ship BOTH modes,
  default MODE=1 (v3) per the observed signal, and mark the default as
  provisional. **Activation arithmetic (record §3.5 refinement):** the
  production fused kernel should MATCH F-EP1's landed form — prefer the
  int-accum form with v3 weight-side entry-extract (bitwise-comparable across
  B=1/B>1 = the strongest determinism posture); the fp MODE template stays the
  WI-1 lab structure + the recorded branch-B alternate.
- **Merge order: F-EP1 lands first**; your kernel branch rebases on it and
  re-runs the op-level gates after the merge (the dispatch region
  ggml-sycl.cpp:5778-5848 is adjacent-not-identical to F-EP1's targets —
  record §8 R5). Build serialization: narrowed `--target` builds; the server
  binaries LOAD from the build tree being written (engine-op run3/run4 arm
  failures lesson) — never build while a server arm is running; detached jobs
  with done/rc markers.
- **No host writes outside your worktree/results**; no killing host processes
  you don't own; explicit-PID stops only (never pkill).
- **Honesty contract**: MEASURED/DERIVED/RECORDED/DESIGNED/UNMEASURED/
  HYPOTHESIS/OBSERVED-UNCONFIRMED statuses on every claim; every number
  carries config + stack + window stamps; request body (temp/seed/
  cache_prompt/n_predict) stamped with EVERY MTP measurement (the attribution
  record's lesson — E2 showed the body changes the economics).

## 2. Execution sequence (WI order; gates block what follows)

### WI-0 — census FIRST (RE, no code, ~30 min host)
`GGML_SCHED_DEBUG=2` + `llama-bench -v` (bench nulls the log callback without
-v) on a verify decode at the pin, UD model, MTP-on, slice config. Determine:
(a) which MUL_MAT_ID branch the B>1 verify batch's IQ2 expert nodes take today
— device-sched grouped GEMM (ggml-sycl.cpp:5805) vs per-expert loop + host
sync (:5838-5848); (b) whether those nodes split across backends (the engine-op
census lesson — splits are invisible without the debug log). Output: a census
log committed under `results/mtp-draft-verify-design/raw/`. **Gate:** if the
nodes split or the dispatch-internal route cannot express the batching → STOP
and revisit op placement (the new-GGML_OP fallback, record §3.2 — the
ROUTER_FUSED 5-patch machinery is the template) before writing any kernel.

### WI-1 — lab wall-fix prototype (kernel-lab, host GPU, correctness-first)
New file `kernel-lab/src/mtp_dv_fused.cpp` (do NOT edit gemv_bench.cpp —
parent/sibling-adjacent; include/reuse its pieces): the fused batched
expert-read kernel generalized from `expert_fused_h` (gemv_bench.cpp:1085-1112)
+ `row_iq2_*_fused<B>` (:429-489):
- expert-grouped (token,slot) pairs (counting-sort pattern, production
  precedent ggml-sycl.cpp:5718-5764 `mmid_counting_sort_rows`), read-once-per-
  distinct-expert, B accumulators;
- the wall fix (record §3.4): smem staging of the dequantized weight tile
  (budget gate = `device::get_info<local_mem_size>` query at init — the
  production local-mem gate precedent fused-gemm.cpp:1461-1463), row-tiling
  (full-coverage grid; v2k split-K does NOT transfer — the production MMVQ
  grid is already full-coverage), MODE-template dequant blocks (reuse the
  `row_iq2_*_m<1|2>` shapes gemv_bench.cpp:195-298: MODE=1 v3 entry-extract,
  MODE=2 v3b factored scale), B-threshold switch (B≤4 direct, B≥5 wall-fixed
  — conservative over the UNMEASURED B=5-7 band);
- the R2 pattern: `pad_to(total, blk)` + `if (gid >= total) return;` under the
  LZ selector.
**Correctness gates (timing is gated on checks by construction):** MODE=1
BITWISE vs the double-accum reference on identical packed bytes (the §2.2
harness pattern — 2048/2048 precedent); MODE=2 ≤1e-7 rel; production shapes
gate/up/down × B∈{2,3,4,5,8} × 40 rotating instances (seed 1234+inst,
engine-op data-gen convention). **Measurement:** same-window A/B vs the
committed gatherB1/fusedB4/fusedB8 baselines (the expert_ab.sh probe-gated
pattern; REPSMS=400; drift gate; quiet window). Expected (UNMEASURED until
you run it): B=8 gate/up wall gone (172.6-173.4 µs → ≤ fusedB4-class per-token);
B=8 down preserves 4.73×; the B=5-7 band characterized.

### WI-2 — production fused kernel (host builds — after F-EP1 lands/rebases)
New file `ggml/src/ggml-sycl/mtp-dv.cpp` + the dispatch branch + eligibility
gate in `ggml-sycl.cpp:5778-5848` (sibling to `mmvq_eligible` :5633-5651 +
`device_sched_eligible` :5769-5777): ne12>1 ∧ IQ2_XXS/XXS/XS ∧ f32 src1/dst ∧
contiguous ∧ ids i32 [8,B] ∧ shape gates. Carry from the WI-1 kernel: USM
device-pointer args ONLY (R1 — the engine-op defect #2 class: host-invisible
device buffers; the test harness uses `ggml_backend_tensor_set/get` +
`no_alloc=true`, defect #1); pad+gid guards (R2); pool scratch
(`ggml_sycl_pool_alloc` precedent :5683); **zero host syncs** (ids consumed on
device — this removes the :5838-5848 D2H+wait per node, the SYNC prize);
**stable grouping order** (stable sort by (expert, token) — the §6
determinism constraint); `GGML_SYCL_MTP_DV=0/1` env override; MODE default per
F-EP1 (§1). Other backends decline unchanged (supports_op default).
**Correctness gate:** `test_mtp_dv_fused.cpp` (the engine-op test_router_fused
/ sibling test_mmvq_iq2xxs harness pattern — both backends where applicable,
tolerance class per MODE, MODE=1 bitwise PRE/POST-PATCH dump equality) + the
load-time VRAM-delta check (fused-vs-stock ≈ 0 — R4; the BMG VRAM check
ggml-sycl/common.cpp:152-186 gates model-buffer loads).
**Measurement:** op-level device-time A/B + optime per-node (re-apply
optime.diff — results/2026-12-08-tier-envelope/pathology-investigation/optime/
FINDINGS.md §Repro; F-EP3 tooling) + E2E in WI-5.

### WI-3 — engine-controlled draft path (host edits)
`common/speculative.cpp` + `tools/server/server-context.cpp` (record §9 WI-3):
(a) the draft() loop (:2245-2409) restructured — engine-submitted round
scheduling without per-step host sampling round-trips where the backend chain
allows (backend_sampling default-on common.h:352; llama_set_sampler
:2004-2018 region), dev_rows enforced (:2049-2056), per-step logits D2H
removed (the 0.97 MiB/step class); (b) round-start residency check for the
draft path (the §5-1 collapse-suspect closure — a device-memory delta query,
the `g_ggml_sycl_dev_alloc_bytes` accounting precedent); (c) engine-fired
warmup primitive (the mtp_lead gap — the load-time warmup does not exercise
the draft path, SERVING.md §6); (d) catch-up skip where the draft KV can
advance in-graph (QWEN4-SEMANTICS §5:356-359 lever); (e) the verify-batch
formation unchanged (:655-683) but routed through the WI-2 kernel; (f) the
WI-4 counters hooked at the round boundary. **Scope guard: NO algorithm change
— the same sequential draft semantics (multi-candidate/tree = WI-7, recorded,
not yours).** **Gate:** identical draft tokens + acceptance-counter parity vs
stock MTP on greedy prompts (R7 — the 0.655-identical-on-two-instances
precedent) + the V-D determinism fixture (§4 below).

### WI-4 — instrumentation (host edits)
`tools/server/server-context.{cpp,h}` + `scripts/eval_harness.py` (record §4):
the counters — `spec_expert_overlap` (distinct-vs-total per verify batch →
the REALIZED amortization; resolves the design's [1×, ceiling] bracket to a
number — this is the go/no-go input), draft-step/catch-up-skip counts,
fused-kernel invocations + weight-bytes-saved, per-phase device-vs-host time
split, residency/warmup flags. Surfaces: TRC/INF lines adjacent to the
acceptance log line (:831-838 — keep it parse-compatible), backward-compatible
slot-JSON extension (:843-850 — the `"speculative"` bool stays), /metrics
(:5143-5163). Harness: optional-field parse extension (the :534-538 regex +
:661-668 self-test pattern). **Gate:** counter monotonicity + old-log parse
regression.

### WI-5 — host validation (§5 below; scripts/mtp_dv_validate.sh skeleton)
The verdict gate. Correctness-first ordering; window gating; A-B-A BOTH legs;
drift gates; stamps; acceptance + overlap recording; V-D determinism; optional
V-C collapse-repro (monitored, user-approved).

## 3. The design in five lines (if you read nothing else)

1. The verify batch (B=k+1 tokens, ONE batched trunk pass —
   server-context.cpp:655-683) currently misses the fast expert path: MMVQ
   fires only at B=1 (ggml-sycl.cpp:5639/5793-5797); B>1 falls to the grouped
   GEMM or a per-expert loop with a host sync per node (:5838-5848).
2. Your kernel: group (token,expert) pairs by expert id, read each distinct
   expert's rows ONCE, accumulate into B per-token accumulators, zero host
   syncs — the lab's fusedBn structure (4.73×/token ceiling at B=8, IQ2_XS
   down) generalized to production's per-token-distinct ids.
3. The B=8 IQ2_XXS gate/up wall (accs[8]+xptr[8]+w[32] spill — 172.6-173.4 µs
   = 12.5 GB/s) is fixed by smem staging + row-tiling + MODE blocks + a B≥5
   structure threshold; both MODE branches ship, F-EP1's landed decision sets
   the default + the gate (swap point = the MODE template parameter).
4. The engine-controlled draft path removes the per-step fixed-cost class
   (host sampling, logits D2H, syncs, graph switching) + the GPU-state-context
   dependence (residency checks, engine-fired warmup) — collapse-immunity is
   DESIGN INTENT until V-C verifies it.
5. Realized amortization = (B×8)/|distinct experts| ∈ [1, B] — instrument the
   overlap (WI-4); the go/no-go is set on measured overlap + the per-phase
   split, never on the ceiling.

## 4. Verification plans you must run (pre-registered — record §5-§6)

- **V-D determinism (required before any contract claim):** fixture protocol
  `eval_harness.py determinism --repeats 3 --n_predict 64` (temp0/seed1234/
  cache_prompt=false) on fused MTP-on, QUIET window, **n≥3 FRESH server
  instances** (the intermittent lesson — one PASS proves nothing) + cross-
  window repeat + the **output-preservation gate** (fused MTP-on greedy output
  == MTP-off greedy output, token-for-token — speculation is output-preserving
  at greedy) + same-window stock-MTP control re-run. PASS ×n → the SERVING.md
  §6.1 open cell becomes a restoration CANDIDATE (the contract flip is a
  parent/serve-doc decision, not yours); FAIL → record it (it closes the
  deferred bisect's question cheaply either way).
- **V-C collapse-repro (OPTIONAL, monitored window only, user-approved):**
  xe unbind/bind 0000:01:00.0 → first MTP gen (the attribution §Repro
  protocol), fused-vs-stock n≥3 each. QEMU power-cycle is the ONLY wedge
  recovery — this step is deliberately un-automated. Verdict classes
  pre-registered (record §5): survive-where-stock-collapsed → immunity
  CONFIRMED; collapse-too → WITHDRAWN (mechanism is device-global).
- **V-C2/V-C3:** long-idle first-MTP observation; idle→throwaway-32-tok→real
  warmup-mitigation test (E3's lead is unverified — you may verify it).

## 5. Host-validation protocol (executable skeleton: scripts/mtp_dv_validate.sh)

- **Window gating:** sha256-1GB probes ×3 pre/post (mtp_ab_probe.sh:28-33
  pattern). QUIET ~5.3-6.2 s (gate <7.0 s) vs CONTENDED 9-16 s (HOST.md:81-82)
  to 13-30 s (RESUME-20261209.md:27); marginal 7-13 s → defer. **Gated-arm
  abort <15 t/s** (a <15 arm IS a collapse-class event — for the fused arm it
  additionally triggers V-C1).
- **Correctness-first:** op-level gates (WI-1/WI-2) → acceptance-parity (WI-3)
  → E2E PPL (llama-perplexity vs reference, ≤0.02 rel-delta — the ENGINE-SLICE
  1.1030-vs-1.1028 precedent) → V-D. Timing is gated on checks by construction.
- **Perf A-B-A, same window, BOTH legs:** [fused-MTP-on vs stock-MTP-on] AND
  [fused-MTP-on vs no-MTP] — back-to-back, mirrored passes. The fused arm must
  beat the stock MTP economics (the fusion prize) AND the no-MTP control (the
  MTP value). Drift gates: controls ≤10% between mirrored passes (target ≤1%;
  the expert_ab verdict ran 0.0-0.2%); cross-pass direction agreement ≤5 pp
  flag. The engine-op lesson: contended-window amplification (+29-34% vs an
  honest +7.4%) — only the healthy-window number is the product number.
- **Stamps per run:** kernel/release, compute-runtime, LZ/UR, icpx, model path
  + sha256-prefix, binary sha256-prefixes (the stack.txt pattern), window
  class + probe values, **request body** (temp/seed/cache_prompt/n_predict).
- **Bounded:** generations ≤256 tok/arm; one server instance per arm;
  explicit-PID stop; health probes around every arm; no campaigns beyond the
  protocol.
- **Records:** `results/<date>-mtp-dv-validation/` — raw logs/CSVs + stack.txt
  + probes.log + driver log + verdict-schema-v1.0 JSON+MD per run + the WI-4
  counter extracts + the V-D/V-C verdicts + the F-EP1 decision readout (§1).

## 6. What "done" looks like

- WI-0 census committed; op placement confirmed or the fallback trigger fired.
- WI-1 lab A/B verdict-grade (quiet window, drift-gated, correctness-first) +
  the B=5-7 band characterized + the wall-fix measured (or refuted — an honest
  negative is a result).
- WI-2 production kernel op-level PASS both gates (MODE per F-EP1) + VRAM
  delta ≈ 0 + merged after F-EP1 with re-run gates.
- WI-3 acceptance-parity PASS + V-D run (any outcome, recorded).
- WI-4 counters live + the overlap number recorded (the bracket resolved).
- WI-5 the A-B-A verdict with BOTH legs + full stamps → the design's expected
  effect class (+10-13% t/s at full overlap — DERIVED) is confirmed, bounded,
  or refuted by YOUR numbers.
- The validation record + a plain-English summary committed; the design record
  updated in place with the measured outcomes (statuses upgraded DESIGN→
  MEASURED or kept with the negative recorded).

## 7. Pointers (the map)

| what | where |
|---|---|
| design record (citations, WI table, risks, protocols) | results/mtp-draft-verify-design/README.md |
| design of record (durable spec) | docs/MTP-DRAFT-VERIFY.md |
| this brief | results/mtp-draft-verify-design/IMPLEMENTATION-BRIEF.md |
| schedule/wall-budget model (tested, extend-don't-rewrite) | scripts/mtp_dv_amortization_model.py + scripts/test_mtp_dv_amortization_model.py |
| validation driver skeleton (dry-run tested) | scripts/mtp_dv_validate.sh |
| stock-MTP truth record (bimodality, stamping lesson) | results/2026-12-08-mtp-attribution/README.md |
| expert-path record (F-EP1..F-EP5, lab machinery, dispatch RE) | results/kernel-expert-path/README.md |
| amortization measurements + budget model | results/2026-12-07-gemv-roofline.md:244-298 |
| draft economics + traffic budget | docs/QWEN4-SEMANTICS.md §5/§8 |
| serving contract (MTP posture, determinism cell, slot API) | docs/SERVING.md §2/§6/§6.1/§9 |
| fused-op landing precedent + build/fault lessons | results/2026-12-09-engine-op/README.md §B + engine-patches/0001-0005 |
| window discipline | docs/HOST.md + docs/RESUME-20261209.md:26-27 |
| F-EP1 decision (CHECK FIRST) | results/kernel-fep1/ (landed) or the sibling worktree (in flight) |