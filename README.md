# arc-infer

A Battlemage XMX-native LLM inference engine for Intel Arc Pro B-series GPUs, targeting
the **Arc Pro B50** (16 GB, 70 W). Goal: ninfer-class specialization for Qwen models —
MTP speculative decoding, aggressive quantization, OpenAI-compatible serving — rebuilt
from the ground up around Intel's Xe2 matrix hardware (XMX/DPAS) to maximize
**performance per watt**, not ported from CUDA.

Status: **engine live — measured product state reached; staged roadmap in flight.**
Single-stream decode ~41–45 t/s (exit anchor reached, QUIET-window verdict grade) plus
the project's largest measured win: the **W4 sparse-FA batch gain** — aggregate
**+11.63% / +34.84% / +53.88%** at 32k/64k/96k (np2, verdict grade, zero-config default
since PR #90). The architectural rethink landed **GO** on the persistent kernel
(1.81×/1.83× combined in-graph, PR #94) — stage 3 active. See
[docs/PLAN.md](docs/PLAN.md) (decision log) and
[docs/ARCHITECTURAL-RETHINK-20261212.md](docs/ARCHITECTURAL-RETHINK-20261212.md)
(the staged roadmap memo).

## Current state (measured)

Product target: **Qwen4-35B-A3B**, UD-IQ2_XXS GGUF (2-split, ~11 GiB model body),
served from the patched-llama.cpp base **b12992-11-gb2f3b8b0d** + engine working stack
(W4 sparse-FA flip, fusion stage 1, MTP fused draft-verify, F-EP1/EP2 expert-path
patches) on host gpu-host (Arc Pro B50, xe driver, KVM guest).

| metric | value | stamp |
|---|---|---|
| SYCL tg128 (single-stream) | **40.85 ± 0.41 t/s** | QUIET, verdict grade, 2026-12-12 post host-tuning (results/2026-12-12-host-tuning-baseline/) |
| Exit anchor | **~45 t/s** single-stream | true-quiet band 44.02–44.97 (#79); reached |
| SYCL tg512 / pp512 | 40.44 ± 0.58 / 705.29 ± 9.83 t/s | QUIET, same record |
| tok/J (pkg rail, decode) | ~0.85 | QUIET, same record |
| **W4 sparse-FA batch gain** (aggregate, np2) | **+11.63% @32k → +34.84% @64k → +53.88% @96k** | verdict grade, QUIET acquisition (results/sparse-fa-w4-ext/, PR #91) — the win GROWS with context; zero-config default since #90 |
| Context-scaling penalty 32k→96k | −32.7% (W4 off) → **−8.4% (W4 on)** | same record — W4 cuts the penalty ~3.9× |
| Roofline class | **~124 t/s** | **modelled** (250 GB/s-class kernels uniform across roles; results/2026-12-07-gemv-roofline.md) |
| Evidence-backed single-stream target | **60–90 t/s** (stage c), **100+ at depth** (stage d) | ARCHITECTURAL-RETHINK §2 stacking ledger |

**Servable frontier (measured, 16 GB)**: 32k×2, 32k×4, 64k×2, 96k×2, 140k×1, 8k×8,
8k×4 — total-KV budget >196,608 ≤262,144 tokens. **Not servable**: 140k×2 (the
device cannot hold two 140k caches), np4+ at 64k+, np8 at grid contexts, np16.
Batch capacity plateaus at np4 (the +8.6% single→4-stream finding does not extend
to 8). Record: results/sparse-fa-w4-ext/FRONTIER-MAP.md.

## What has landed

- **W4 sparse-FA batch win** — the largest in the project's history; the gather
  shortcut removes the KV-read share that grows with context. Master knob
  `GGML_SYCL_SPARSE_FA` default ON (zero-config) since #90; T-knob
  `GGML_SYCL_SPARSE_FA_T` selects the variant. Records: results/kernel-sparsefa-impl/
  (W1–W3), results/sparse-fa-w4-adopt/ (#89), results/sparse-fa-w4-master-flip/ (#90),
  results/sparse-fa-w4-ext/ (#91). Remaining cells (140k×1, 8k×8/×4) in flight.
- **Architectural rethink → staged hybrid (GO)** — dispatch elimination is the
  structural lever: the persistent-kernel prototype beat per-call launch by
  **1.81×/1.83× combined in-graph** (two mirrored passes, DEGRADED window,
  drift-gated; ≥1.5× bar). Router role (the +212% tax shape): 7.1×/6.6×
  (30 → 196 GB/s); expert role: 1.49× (occupancy recovery, 78 → 116 GB/s); the
  persistent router is 2.9× faster than the fusion-only path. F-EP2's inversion
  class did NOT occur. Memo: docs/ARCHITECTURAL-RETHINK-20261212.md (PR #93);
  prototype: results/persistent-kernel-proto/ (PR #94).
- **Fusion stage 1 (#96)** — shexp router gate row + indexer q/k merge (knobs
  `GGML_SHEXP_FUSED` / `GGML_INDEXER_QK`, default ON). Honest verdict: **GATE-FAIL
  at QUIET** (+0.2% < +3% bar — the ~13 µs launch tax is hidden in a quiet window),
  but stage1 tg128 is **window-stable** (42.66–43.43, spread ≤1.2%) while base
  swings 28.9–43.2 — fusion cuts host-dispatch sensitivity — and wins **+2.6 to
  +19.4% under host contention**. Op-level correctness PASS both backends; E2E
  greedy output identical. Record: results/fusion-stage1/.
- **Quality axis CLOSED (#95)** — the per-tier PPL ladder is measured and
  **NOT monotonic in bpw**: Q3_K (+1.10% Δ′ vs UD, near parity) beats both IQ3_S
  (+3.25%, same 3.4375 bpw) and Q4_K (+1.98% — dominated: worse AND bigger,
  19.26 vs 15.18 GiB part-1). No tier beats UD (+12.55% for the T2R IQ2_XXS
  converter tier). Product picks: **Q3_K = quality pick** (best near-parity tier
  that nearly fits B50, host fallback for KV), **IQ2_XXS = VRAM-fit pick** (only
  comfortable full-offload tier). Record: results/converter-quality-axis/tiers-extra/.
- **Optime discovery (#92)** — the 50 previously-UNMEASURED role classes are
  resolved (31 device-measured + 19 honest-stamped); dispatch-coverage vetting
  gate PASS. Production kernels run 5–24 GB/s on latency-bound shapes vs
  harness-achievable 37–160 → the 2–4× role-level headroom the stock stack does
  not take is now mapped. Record: results/optime-discovery/.
- **MTP fused draft-verify (kernel landed)** — leg 1 **+4.1% verdict-grade** vs
  stock MTP; leg 2 −4.4% vs no-MTP (composite MTP economics still OPEN); 4.3–4.7×
  /token fused amortization measured at B=4–8. Record: results/kernel-mtpdv-impl/;
  patches: engine-patches-mtpdv/.
- **Host tuning** — PL1 15W runtime + TAU 128s + IRQ pins + exclusive core trio
  fixed the oscillating measurement windows (12 consecutive QUIET probes) and
  lifted decode +11–21% over the old quiet band. Record + method:
  docs/HOST-TUNING-20261212.md, results/2026-12-12-host-tuning-baseline/.

## Staged roadmap (the hybrid, per the rethink memo)

| stage | lever | expected band | status |
|---|---|---|---|
| 1 | remaining latency-class fusion | +10–25% → ~45–55 t/s | stage 1 landed (#96) — GATE-FAIL at QUIET, contention win; lever exhausted at QUIET grade, persistent kernel decides the path |
| 2 | MTP fused draft-verify (batch-first) | 1.5–2.5× at depth → 60–90+ t/s | kernel landed (+4.1% vs stock MTP); **lane in flight** (composite economics open) |
| 3 | persistent-kernel engine core (dispatch eliminated) | structural lever toward 60–124 | prototype **GO** (#94); **engine-core lane in flight** — the north star |
| — | sparse FA / W4 | KV-viability at depth, batch regime | shipped zero-config (#90); remaining-cells lane in flight |

No single lever crosses the 124 t/s roofline alone; 124 stays a **modelled**
ceiling. Conversion discipline carried throughout: lab per-role ceilings are not
product t/s gains (F-EP2 lab +42–49% → E2E ~neutral; W2 +15.7% degraded → +4.66%
quiet). Every design carries its conversion band + stacking ledger vs the ~45 t/s
anchor.

## Target hardware

| Spec | Arc Pro B50 |
|---|---|
| Architecture | Intel Xe2 (Battlemage, BMG-G21), TSMC N5 |
| Compute | 16 Xe cores, 128 XMX engines, 170 peak INT8 TOPS, 10.65 TFLOPS FP32 |
| Memory | 16 GB GDDR6, 128-bit, 224 GB/s, ECC |
| Power | 70 W TBP, no power connector (slot-powered), 2-slot low profile |
| Host | PCIe 5.0 x8 |

## Why this exists

On NVIDIA, ninfer demonstrated that a single-model-specialized engine (MTP drafting,
custom quantization, CUDA-graph decode, prefix caching) beats general stacks by a wide
margin per watt. On Intel Arc the closest equivalents today are: vLLM-XPU / OpenVINO
(general serving stacks), llama.cpp SYCL (general engine with XMX kernels), and
arcint (llama.cpp + Intel kernel patches for B60/B70). Nothing yet combines
ninfer-style Qwen specialization with a Battlemage-XMX-native kernel and runtime path
on the 70 W B50. That is the gap this project targets — and the measured dispatch
class (~1,900 dispatches/token; serial-submit scale ≈ the whole token period) is
exactly why the engine work centers on call-count reduction (fusion, W4) and,
next, dispatch elimination (persistent kernel).

## Repository map

| path | what |
|---|---|
| `docs/PLAN.md` | decision log + phased plan (the living record — lanes update it) |
| `docs/ARCHITECTURAL-RETHINK-20261212.md` | staged-roadmap memo (options analysis, GO recommendation) |
| `docs/HOST-TUNING-20261212.md` | host-side tuning of record (PL1/TAU/IRQ/affinity) |
| `docs/QUANT-CO-DESIGN.md` | quant-format co-design study (rate matrix, headroom, staging) |
| `docs/SPARSE-FA.md` / `docs/KERNEL-FUSION.md` / `docs/MTP-DRAFT-VERIFY.md` | kernel workstreams — design of record + status appendices |
| `docs/ENGINE-SLICE.md` / `docs/SERVING.md` / `docs/CONVERTER.md` / `docs/MODEL.md` | engine slice, serving layer, converter/quality, model reference |
| `docs/QWEN4-SEMANTICS.md` | model semantics (architecture facts with citations) |
| `results/` | stamped measurement records — one directory per lane/campaign (window class + verdict grade on every number) |
| `engine-patches*/` | host-tree patch series (git format-patch + provenance README each) |
| `kernel-lab/` | DPAS/GEMV microbenchmarks + the persistent-kernel prototype (`src/persistent_proto.cpp`) |
| `scripts/` | campaign drivers, verdict parsers, contract suites |

## Repository conventions

- `master` is the mainline; work lands via feature branches and PRs on Gitea
  (`http://gitea-host:3000/admin/arc-infer`).
- Every commit is pushed to the Gitea remote.
- **Honesty convention**: measured numbers carry their window class
  (QUIET / MARGINAL / DEGRADED, sha256-1GB probe-stamped) and verdict grade;
  modelled numbers are labelled *modelled*; A/B claims are same-window with
  drift gates; lab→product conversion bands are stated, not assumed.
- Research claims in docs carry numbered citations resolved in
  [docs/RESEARCH.md](docs/RESEARCH.md) §Sources.
- Planned license: Apache-2.0 (matching the ninfer ecosystem it interoperates with).