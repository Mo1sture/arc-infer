# Architectural rethink — dispatch elimination and the path from ~45 to the ~124 t/s roofline class

**Status**: design memo (options analysis + recommendation). Lane: architectural
rethink, steering option 5 (user selection 2026-12-12, "lets start on 3";
docs/PLAN.md decision log). Branch `docs/ARCHITECTURAL-RETHINK-20261212`,
base master e604569. Host gpu-host (Arc Pro B50 16 GB, xe, KVM guest).
**Modelled numbers are labelled modelled throughout; no product claims without
measurement.**

## TL;DR

The machine's character is measured: decode is host-dispatch-bound (~1,900
dispatches/token; the serial-submit class ≈ the whole token period), and
**isolated kernel speed does not convert through that loop** (F-EP2 lab
+42–49% → E2E ~neutral; graph capture neutral on all three paths). The proven
lever is **call-count reduction** (router +7.4%, TOP_K_MASK +4.66%, W4 batch
+11.6–53.9% — all verdict-grade). The ~124 t/s roofline is a **modelled**
ceiling (250 GB/s-class kernels uniform across roles; best measured GEMV is
159.8 GB/s = 71% of spec → uniform-rate ceiling ~80 t/s). **Recommendation:
hybrid, staged** — (1) now: the remaining measured latency-bound fusion
patches (+10–25% class, proven conversion), (2) next: MTP fused draft-verify
as the batch-first driver (1.5–2.5× at depth, acceptance-dependent), (3)
gated: a minimal persistent-kernel prototype to de-risk dispatch elimination
beyond fusion (graph capture was neutral; a persistent kernel removes the
host loop itself, not just the launch tax). First concrete step: the
kernel-lab persistent-kernel prototype (go/no-go pre-registered below).

---

## 1. Current state (measured, post host-tuning)

Post-tuning baseline (results/2026-12-12-host-tuning-baseline/, QUIET tier,
verdict grade; PL1 15 W + TAU 128 s + IRQ pins + exclusive core trio):

| metric | value | note |
|---|---|---|
| SYCL tg128 | **40.85 ± 0.41 t/s** | +11–21% above the old quiet band (34.87–36.98) |
| SYCL tg512 | **40.44 ± 0.58 t/s** | energy arm |
| SYCL pp512 | 705.29 ± 9.83 | prefill flat across eras (never the issue) |
| Vulkan tg128 | 38.25 ± 0.50 | incumbent flip: SYCL now leads |
| tok/J (pkg rail) | ~0.85 | 47.8 W pkg over decode; healthy decode trades ~2.4× power for ~2× throughput |

- **Exit anchor**: ~45 t/s single-stream (true-quiet band 44.02–44.97, #79);
  the old ≥2×/~85 anchor retired as exhausted (#83).
- **W4 sparse-FA batch win** (the largest in the project, zero-config default
  since #90): aggregate **+11.63% @32k / +34.84% @64k / +53.88% @96k np2**
  (verdict-grade, results/sparse-fa-w4-ext/); the win GROWS with context;
  ctx-scaling penalty cut ~3.9×.
- **Servable-KV frontier** (measured bracket): total-KV >196,608 ≤262,144
  tokens; servable 32k×2/×4, 64k×2, 96k×2, 140k×1, 8k×8/×4; **140k×2 NOT
  servable** on 16 GB; np8 capacity plateaus np4 (−0.9%) — the +8.6%
  batch-capacity finding stops at 4 streams.
- **Role-level headroom** (QUANT-CO-DESIGN §5, optime discovery PR #92):
  production kernels run 5–24 GB/s on latency-bound shapes and 19–83 on
  bandwidth-bound ones, vs harness-achievable 37–160 on the same shapes →
  **2–4× role-level headroom the stock stack does not take**. The 50
  previously-UNMEASURED role classes are now measured (vetting gate PASS);
  the remaining LATENCY-BOUND classes are the fusion targets: shexp router
  (standalone f32 GEMV, 1.43 ms/tok), indexer q/k bf16 (48 µs/call flat =
  pure call-count latency), ssm_beta_alpha small-N (5.9 GB/s), hc_up small-K
  (26 GB/s production vs 106 isolated), ~14 CPU-side norm-weight MUL classes.

## 2. The roofline class (~124 t/s) and the honest conversion band

**The model** (kernel-lab, results/2026-12-07-gemv-roofline.md): per-token
weight budget 1915.8 MiB × 250 GB/s-class kernels → **124.4 t/s (modelled) =
3.7× the stock class**. The budget cross-validates the semantics doc's
1936.1 MiB at 98.9%.

**The honest band — modelled vs measured**:

| uniform rate (GB/s) | ms/tok | t/s | status |
|---|---|---|---|
| 250 | 8.04 | **124.4** | **modelled** — the §7 ceiling; assumes 250 GB/s-class kernels across ALL roles |
| 224 (spec) | 8.97 | 111.5 | spec roof |
| 159.8 | 12.57 | **79.5** | **measured best** GEMV (router_f32, 71% of spec) — the uniform-rate ceiling if every role hit the best-ever measured rate |
| 120 | 16.74 | 59.7 | mid-band |
| 100 | 20.09 | 49.8 | |
| ~82 | 24.5 | 40.8 | **today** (40.85 t/s implied effective) |

- d2d copy measured 310 GB/s (> 224 spec) says the spec is conservative; but
  the copy engine is not a GEMV pattern. **124 t/s assumes 250 GB/s-class
  kernels across roles — aggressive at the margin; re-verify per role as
  kernels land** (QUANT-CO-DESIGN §7 caveat, carried).
- **Staging** (§7): (a) artifact-side stopgap → UD class (DONE); (b) upstream
  bf16-GEMV-gate fix (FILED ggml-org/llama.cpp#34322); (c) engine kernels on
  top-gap roles → **60–90 t/s class**; (d) fused MTP + sparse FA → **100+ t/s
  class at depth**.
- **Conversion discipline** (the project's durable lesson): lab per-role
  ceilings are NOT product t/s gains. F-EP2: lab +42–49% → E2E ~neutral
  (inverts in-graph, occupancy/scheduling). W2 sparse-FA: degraded-window
  +15.7% → quiet-window **+4.66%** (the honest product number). Every design
  below carries its conversion band + stacking ledger vs the exit anchor.

**Stacking ledger vs the ~45 t/s anchor** (the honest end-to-end expectation):

| stage | lever | expected band | evidence |
|---|---|---|---|
| 1 | remaining latency-class fusion | **+10–25% → ~45–55 t/s** | measured: router +7.4%, TOP_K_MASK +4.66%; remaining classes ~3–6 ms/tok true wall of 24.5 (floor-inflated serialized scale) |
| 2 | MTP fused draft-verify (batch-first) | **1.5–2.5× at depth → 60–90+ t/s** | 4.3–4.7×/token amortization measured (B=4–8); 62.4% stock acceptance; fused DV +4.1% vs stock-MTP; composite MTP economics OPEN (−4.4/−11.5% vs no-MTP) |
| 3 | persistent kernel (dispatch eliminated) | structural lever toward 60–124 | **unproven on this stack** (graph capture neutral); de-risk by prototype (§5) |
| — | sparse FA / QSA | KV-viability at depth, not single-stream rate | W4 batch wins measured; W1 single-stream neutral (decode not KV-bound) |

No single lever crosses the 124 ceiling alone; 60–90 (stage c) is the
evidence-backed single-stream target, 100+ (stage d) needs MTP + sparse FA at
depth. 124 stays a **modelled** ceiling.

## 3. Dispatch elimination — why graph capture was neutral, and what a persistent-kernel / batch-first redesign means

**The dispatch class (measured)**: ~1,900 dispatches/token stock (optime
logged 2,421 nodes/tok UD); launch overhead 12.3–13.0 µs/kernel (LZ; the
2026-12-12 probe reproduces 12.83–12.97 µs). Serial-submit scale:
1,900 × 12.8 µs ≈ **24.4 ms/tok ≈ the whole token period at 40.85 t/s**
(24.5 ms). Ops overlap device work, so this is the serial-submit scale (the
ratio is the claim), but it says the host loop is the binding constraint —
consistent with the contention signature (decode collapses to 18% of healthy
under host contention while prefill holds 60%) and with host tuning lifting
decode +11–21% (the demonstrated lever on this dispatch-bound regime).

**Probe (2026-12-12, results/2026-12-12-architectural-rethink/, DEGRADED
window — tax % are upper bounds, dev robust)**: the host tax (wall − dev)
concentrates exactly where fusion targets:

| shape | class | dev µs | wall µs | tax |
|---|---|---|---|---|
| router_f32 [2048,256] | latency-bound small-N | 13.0 | 40.6 | **+212%** |
| expert_gate stream [2048,512] | small isolated | 9.8 | 23.9 | **+144%** |
| attn_kv_q6k [2048,512] | latency-bound small-N | 16.6 | 26–39 | **+59–137%** |
| hc_up_q4k [256,8192] | small-K | 11.0 | 11.4 | +4% |
| ssm_out_q6k [4096,2048] | device-bound | 167 | 174 | +4% |
| expert gatherB1 | production gather | 41.1 | 41.3 | +0% |

Reading: dispatch elimination is a **small-op lever, not a large-op lever**.
The device-bound and gather shapes already pay ~0% tax; the small-N /
small-isolated classes pay +59–212% on top of device time.

**Why graph capture was neutral here** (measured, three paths): serving
**+1.29%**, VAL bench **−0.3%**, UD bench graph_ratio **−1.1%** (verdict-grade
re-measure, drift 0.0–0.8%; results/2026-12-09-quiet-campaign/ §6.8) — the
earlier +10–15% was window-inflation in the dispatch-starved era. Mechanism:
the tree's capture (ggml_backend_sycl_graph_compute, ggml-sycl.cpp:7219–7325)
(a) rejects oneDNN MUL_MAT / FLASH_ATTN_EXT and host-waiting ops → incomplete
captured subset; (b) is fragmented per CPU-split MoE chain; (c) re-finalizes
on shape churn (prefill↔decode, PLE). Most importantly: **graph replay removes
the per-launch host tax but keeps the host loop** (scheduler, buffer
management, event sync, per-node bookkeeping). On a recovered host the launch
tax was not the binding constraint — the loop was. KEEP-OFF stands.

**What a persistent-kernel / batch-first redesign means concretely on this
stack**:
- **Today's per-token launch pattern**: each ggml node → 1+ kernel launch from
  the host (~46 dispatches/layer × 41 layers), each paying 12.3–13 µs submit +
  scheduler bookkeeping.
- **Persistent kernel**: a resident kernel that stays on the device and loops
  over work items (op/layer queue) — the host submits once (or a few times)
  per token / layer group, and the device-side loop pulls the next work. On
  SYCL/LZ: a work-group loop with device-side work queue, or a command graph
  with device-side loop/conditional nodes. On the llama.cpp graph API: one
  graph per layer group (or per decode step) with a custom op that loops
  internally, instead of one graph node per op.
- **Batch-first**: process B tokens per launch (MTP verify B=4–8) — fused
  multi-token expert reads amortize **4.3–4.7×/token** (measured kernel-lab,
  IQ2_XS down B=8; 2.6× B=4; gate/up B=8 hits a local-mem wall, follow-up F2).
  This is the natural batch-first driver: the draft-verify step IS the batch.
- **Shape**: per-layer persistent kernel (41 layers × 1–2 launches) or a
  fully-fused decode step (1–4 launches/token). Effort: M for a prototype on
  the dominant roles (expert gather + router + hc), L–XL for the engine core.
- **The cautionary tale**: graph capture (the partial version — batch launches,
  keep the loop) was neutral. A persistent kernel removes the loop itself;
  whether THAT converts on this stack is the open question the prototype
  answers (§5). F-EP2's inversion is the failure mode to watch: isolated
  rates can invert in-graph.

## 4. Options analysis

### (a) Patch-llama.cpp fusion — router/small-op fusion first, then expert-path maintenance, then MTP fused draft-verify (the §6 engine-kernel priority)

- **What**: extend the proven fused-op pattern (GGML_OP_ROUTER_FUSED,
  5-patch series precedent) to the remaining measured latency-bound classes:
  shexp router (standalone f32 GEMV, 1.43 ms/tok), indexer q/k bf16 (48 µs/call
  flat = pure call-count latency, NOT a format gap), ssm_beta_alpha small-N
  (5.9 GB/s), hc_up small-K (26 GB/s production vs 106 isolated), norm-weight
  device fusion (~14 CPU-side MUL classes, small gain). Then expert-path
  maintenance (F-EP1 landed +1.8%; F-EP2 closed ~neutral).
- **Expected gain**: **+10–25% class → ~45–55 t/s** (measured: router +7.4%,
  TOP_K_MASK +4.66%; remaining classes ~3–6 ms/tok true wall of 24.5).
  Conversion: **proven** (every converted win so far is call-count reduction).
- **Effort**: S–M per op (precedent exists; op registration + emission +
  probe + CPU fallback).
- **Risk**: LOW — the path is proven; the main risk is the F-EP2 inversion
  class (lab → in-graph), mitigated by verdict-grade quiet-window gates.
- **Falsifies it**: if the fused remaining classes do not show **≥ +3% tg128**
  in a quiet verdict window (control anchor ≥42, drift ≤10%), the fusion lever
  is exhausted → the persistent-kernel prototype becomes the next step.

### (b) Persistent-kernel engine — batch-first, dispatch eliminated

- **What**: a resident-kernel decode core (per-layer or per-decode-step),
  batch-first (MTP verify B=4–8 as the batch driver), host loop removed.
  Either a new engine core (Option C from scratch) or deep ggml-sycl surgery.
- **Expected gain**: structural lever toward **60–124 t/s** (removes the
  ~24 ms/tok serial-submit class; the roofline band becomes reachable IF
  dispatch is the binding constraint after fusion). **Unproven on this stack**
  (graph capture neutral is the cautionary tale; F-EP2 inversion is the
  failure mode).
- **Effort**: M for a prototype (expert gather + router + hc), L–XL for the
  engine core.
- **Risk**: HIGH — the largest unknown; isolated rates invert in-graph (F-EP2);
  occupancy/scheduling on the device-side loop; correctness surface.
- **Falsifies it**: if a minimal persistent-kernel prototype does not beat
  per-call launch by **≥ 1.5× same-window wall** (or inverts in-graph like
  F-EP2), dispatch elimination beyond fusion does not convert on this stack →
  fusion-only path, anchor stays ~45–55.

### (c) Hybrid — patched llama.cpp control plane + persistent/fused kernels on the hot decode chain (batch-first)

- **What**: keep Option A-lean (patched llama.cpp) as the control plane; land
  the fusion patches (a) first; drive batch-first via MTP fused draft-verify
  (the draft-verify step IS the batch); keep the persistent-kernel prototype
  (b) as a gated option, promoted only if the 60+ t/s single-stream class is
  required and stages 1–2 stall below it.
- **Expected gain**: staged — stage 1 **+10–25% → ~45–55**; stage 2
  **1.5–2.5× at depth → 60–90+**; stage 3 structural toward 60–124 (gated).
  Stacking ledger in §2.
- **Effort**: S–M (stage 1) + M (stage 2, fused DV landed +4.1% vs stock-MTP;
  composite economics open) + M–L (stage 3 prototype).
- **Risk**: LOW–MEDIUM — each stage carries its own verdict-grade gate; the
  stages are complementary (fusion reduces node count, making any
  dispatch-elimination mechanism more effective — KERNEL-FUSION §2 note).
- **Falsifies it**: if stages 1–2 both land and single-stream stays <55 t/s,
  the 60+ class needs the persistent shape (promote b); if the prototype
  inverts, fusion-only is the ceiling.

## 5. Recommendation + first concrete step

**Recommendation: (c) hybrid, staged.** Fusion patches are the proven lever
(call-count reduction converted every time); MTP fused draft-verify is the
batch-first driver (1.5–2.5× at depth); the persistent kernel is the
structural north star, de-risked by a minimal prototype before any engine-core
bet. The ~124 t/s roofline stays a **modelled** ceiling; the evidence-backed
single-stream target is **60–90 t/s** (stage c), 100+ at depth (stage d).

**First concrete step (smallest experiment that de-risks the recommendation):
a minimal persistent-kernel prototype in kernel-lab.** Rationale: the open
question the whole rethink hinges on is whether dispatch elimination beyond
fusion converts on this stack (graph capture was neutral; F-EP2 inverted). The
cheapest decisive test is a resident-kernel variant of the dominant decode
role(s), same-window wall vs per-call launch, one quiet window:

- **Scope**: routed-expert gather (dominant decode role, 264 MiB/tok) + one
  small-op chain (the router_f32 [2048,256] class, the +212% tax shape) as a
  persistent / work-group-loop kernel; same-window wall vs the current
  per-call launch path.
- **Pre-registered go/no-go**: persistent variant beats per-call by **≥ 1.5×
  same-window wall** (host tax eliminated + no occupancy loss) → promote
  persistent kernel to the project's north star (stage 3 active); else
  fusion-only path (anchor ~45–55, stage 3 dormant). QUIET window required
  (2 consecutive sha256-1GB probes ≤6.2 s); DEGRADED → re-stamp, no verdict.
- **Effort**: ~1–2 days (kernel-lab harness exists; one kernel variant + one
  A-B window).
- **Carry the F-EP2 lesson**: measure in-graph context (the production decode
  graph), not just isolated — the inversion class is the failure mode.

**Parallel (ready to dispatch, no de-risk needed)**: the shexp-router +
indexer q/k fusion patch series (stage 1) — measured targets, proven pattern,
verdict-grade quiet A-B gate (≥ +3% tg128). This is the immediate +10–25%
class lever while the prototype decides the north star.

## 6. What would falsify the whole rethink

If (i) the remaining fusion classes land < +3% AND (ii) the persistent-kernel
prototype inverts (< 1.5× or in-graph negative), then the ~45–55 t/s class is
the practical single-stream ceiling on this stack, the 124 t/s roofline stays
modelled-only, and the project's forward path is the batch/serving regime
(W4 wins, batch capacity) + depth (MTP + sparse FA), not single-stream decode.

## Provenance

- Measured state: results/2026-12-12-host-tuning-baseline/ (QUIET tier,
  verdict grade); results/sparse-fa-w4-ext/ (W4 record, PR #91);
  results/optime-discovery/ (50 role classes, PR #92);
  results/2026-12-07-gemv-roofline.md (kernel-lab roofline);
  docs/QUANT-CO-DESIGN.md §5/§6/§7 (rate matrix, Option A-lean, headroom).
- Dispatch probe: results/2026-12-12-architectural-rethink/ (DEGRADED window,
  honest stamp; tax upper bounds, dev robust).
- Graph-capture neutrality: results/2026-12-09-quiet-campaign/ §6.8;
  docs/KERNEL-FUSION.md §2 option 3 (UPDATE 2026-12-09).
- Conversion-band discipline: results/fe-p2-design/ (F-EP2 inversion),
  results/kernel-sparsefa-impl/ §9 (W2 +15.7% → +4.66% correction).
- Stack pins: llama.cpp b12992-11-gb2f3b8b0d, compute-runtime 26.40.40196.15,
  Level Zero 1.34.0, kernel 7.0.0-44-generic, xe driver.