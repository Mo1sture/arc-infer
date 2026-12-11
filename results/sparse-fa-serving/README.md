# sparse-fa-serving — batch-serving regime measurement of sparse FA (W4/W5 lane)

**Lane**: batch-serving sparse FA (the "unmeasured long-context prize") — PLAN.md
continuation-queue item (7): "W4/W5 batch-serving sparse FA (design results/
sparse-fa-design/)". Slot 1 of cap-2 re-dispatch (previous attempt died to a
model repetition loop after read-only exploration; this worktree was verified
untouched at master 8ef0dcb before re-dispatch).

**Date opened**: 2026-12-10 (branch `sparse-fa/batch-serving` off master `8ef0dcb`).
**Owner**: sole host-GPU owner (F1-retry lane closed DEFERRED rc=2, PR #74;
chunker suspended off gpu-host by user directive ~02:2xZ 2026-12-11 —
co-tenancy WATCH still stamped per arm, not auto-voiding).

## Deliverables (from the dispatch brief)

- (a) **Batch-serving measurement**: does sparse FA win where concurrent KV
  reads contend? At whatever window grade is honestly earned.
- (b) **W4 re-open gate verdict**: does the mask path matter in the
  batch-serving regime after W1-W3? (docs/SPARSE-FA.md:292-301 — "re-open
  only if long-ctx serving shows the mask path matters after W1-W3".)
- (c) **W5 coordination assessment**: indexer bf16 GEMV dispatch gap
  (SPARSE-FA.md:303-317, R11) — cite + upstream state; NO upstream actions.
- (d) **Measurement plan + pre-registration** (deliverable even if no window
  ever arrives): serving-mode regime, ctx ladder w/ per-arm ctx stamps (R9:
  sparse path INERT below n_kv 5120), same-window knob A/B
  (GGML_SYCL_SPARSE_FA states), variance-aware thresholds, abort/re-run
  rules, save points, pit-check, outer-bound timestamps, honest DEFER.

## Cited design-of-record (never re-derived)

- `docs/SPARSE-FA.md` — architecture, W1-W5 definitions, parity contract,
  risks R1-R12, §9 plain-English, §10 implementation status.
- `results/sparse-fa-design/README.md` — gap-census record.
- `results/kernel-sparsefa-impl/README.md` — W1-W3 landed results:
  - W1 ctx-ladder **NEUTRAL** (single-stream decode is NOT KV-bandwidth-bound;
    0-2%; batch-serving win explicitly left UNMEASURED = this lane).
  - W2 SYCL TOP_K_MASK **+4.66% tg128 VERDICT-GRADE** (quiet-window
    amendment; census −220 nodes/token verified; the +15.7% degraded quote
    is void as a product number).
  - W3 determinism compaction **6/6 token-sha + 91/91 contract**.
- `results/2026-12-11-new-era-baseline/` + `results/fe-p2-design/IMPL-LOG.md`
  D12/D13 — window/era discipline; host rebooted 2026-12-11 ~01:25:14Z with
  CPU-affinity restructure = ERA BOUNDARY (bands/rules unchanged, absolute
  rates not comparable across it; stamp it).
- `docs/SERVING.md` + `scripts/eval_harness.py` + `scripts/serving_dev.sh` —
  serving-mode regime, slot-state contract (action = QUERY param).

## Record structure (grows in small commits)

| file | content | status |
|---|---|---|
| `README.md` | this index + final verdict summary | SKELETON |
| `IMPL-LOG.md` | D-numbered decision log (pre-registration first) | D0+D1 landed |
| `PLAN.md` | measurement plan + pre-registered decision rules | **D1 PRE-REGISTERED (frozen)** |
| `W5-ASSESSMENT.md` | W5 coordination assessment (deliverable c) | LANDED (citations verified live) |
| `raw/` | raw evidence per arm/run (OUT-dir discipline) | EMPTY (pitcheck running) |

Instruments (this branch, `scripts/`): `sparse_fa_batch_serving.sh`
(phases pitcheck/census/campaign/verdict) + `sparse_fa_batch_client.py`
(N concurrent clients + concurrency_ratio) + `sparse_fa_batch_verdict.py`
(frozen D1 verdict rules + W4 gate table + fixture dry-run; dry-run PASS
pre-launch per the pit-check rule).

## Era stamp (applies to every number this lane produces)

Post-2026-12-11T01:25:14Z reboot + CPU-affinity restructure = **ERA B**.
QUIET bar ≤6.2s (2 consecutive); MARGINAL ≤8.7; dips stochastic +
time-clustering. **D5 regime-change amendment (parent-verified):** the 6.5-8.5s
"idle floor" characterized in results/2026-12-11-new-era-baseline/ was
NEIGHBOR-VM TAX — suspendable, not inherent host overhead. The user suspended
the other KVM VMs ~05:2xZ; probes then read 5.3-5.8s (QUIET) directly. This
lane's campaign acquired QUIET windows at 05:54Z + 06:05Z inside the new
regime. Bands/rules unchanged; absolute rates not comparable across the
01:25Z era boundary (stamp it).

---

## VERDICT (final — see IMPL-LOG.md D0-D8+ for the decision trail)

**Headline: the "unmeasured long-context prize" of sparse FA is measured, and
it does not exist in the batch-serving regime with the current op contract —
not because the win is small, but because the sparse-gather path is
STRUCTURALLY UNREACHABLE there.** The upstream kernel is gated to single-token
decode (`fattn-sparse.cpp:214`, `Q->ne[1] != 1 ⇒ return false`); concurrent
batch decode runs T = n_slots tokens per ubatch, so the path is inert for the
bulk of concurrent steps. W4 re-open gate: **RE-OPEN (revised scope)**.

### (a) Batch-serving measurement — the structural finding + the A/B

**Census (D4, window-independent mechanism evidence, H1-BULK-INERT):**
single-slot control fires the path every decode step (310 [FA-SPARSE] lines);
the 2- and 4-slot concurrent arms fire only **40 lines = 4 decode steps × 10
QSA layers** while the request walls genuinely overlap (concurrency_ratio
1.97 / 3.91) ⇒ **firing fraction 6.25% (np2) / 3.1% (np4)**. Log-position
proof: the FA-line cluster sits AFTER a slot's `release` line and BEFORE the
survivor's final timing ⇒ the path fires only in the **solo tail** (T=1 after
a slot finishes); the BULK of concurrent decode is T=N batched ⇒ inert.

**Batch A/B (D8/D9, verdict-grade, quiet window — campaign COMPLETE, abort=0):**
ALL FOUR batch cells are **VERDICT-GRADE NEUTRAL** (frozen 5% neutral band,
drift <0.6% every cell): **C2 (4×8k) −1.11%**, **C3 (2×32k) +0.67%**,
**C4 (4×32k) +0.77%**, **C1 (2×8k) −3.12%**. This is the empirical
confirmation of the census across every batch geometry: sparse FA neither wins
nor loses resolvable throughput in the concurrent regime — exactly as
H1-BULK-INERT predicts (the path is inert for the bulk of concurrent decode).
C1's −3.12% is the largest in-band delta (stable A arms, drift 0.46%) — a
possible small loss at 2×8k that does NOT clear the pre-registered resolvable
threshold and is not corroborated by C2/C3/C4 (scatter ±3% around zero =
noise); recorded honestly, not hidden. C0 (1×8k single-stream, the
W1-continuity anchor) = **RESOLVABLE-LOSS (−6.2%)** — the sparse gather's
per-token overhead is EXPOSED in a quiet window single-stream (refines W1's
contended-window +0.9% neutral; the W2-amendment "overhead-class effects are
what bad windows inflate" lesson).

**Batch-serving capacity finding (the real serving signal, orthogonal to
sparse FA):** 4 concurrent 8k streams deliver **agg ~36.5 t/s > single-stream
33.6 t/s (+8.6% aggregate from 1→4 streams)** — concurrent batching raises
aggregate throughput (weight-read amortization); sparse FA is neutral on top.

### (b) W4 re-open gate — RE-OPEN (revised scope), quadruple evidence-backed

Census (mechanism: H1-BULK-INERT, firing fraction 3-6%) + perf (ALL 4 batch
cells verdict-grade NEUTRAL). The batch prize is unreachable by the current T==1-gated op
contract REGARDLESS of the mask residual — a **W4-class T>1-capable
index-direct selection + gather** is the only route into the regime where the
win was predicted. (Design sketch: docs/SPARSE-FA.md:292-301.) No W4 kernel
work without measurement evidence — the measurement now exists and says
re-open-with-revised-scope.

### (c) W5 coordination assessment — see W5-ASSESSMENT.md

Citations only (no upstream action). #34322 OPEN/0-comments (verified live).
F16-only GEMV gate stands at the pin; a constrained bf16 DNNL GEMM path
coexists at ggml-sycl.cpp:3320. NEW batch-regime note: T>1 turns the indexer
GEMVs into small GEMMs whose bf16 dispatch is UNMEASURED (open scope question).
R11's 2.30 ms/tok persists across every regime.

### Per-cell table

| cell | geometry | verdict | delta | drift | window | provenance |
|---|---|---|---|---|---|---|
| C0 | 1×8k single | RESOLVABLE-LOSS | −6.2% | 1.96% | QUIET | run-1 (D6) |
| C2 | 4×8k batch | **NEUTRAL** | −1.11% | 0.52% | QUIET | run-2 (D8) |
| C3 | 2×32k batch | **NEUTRAL** | +0.67% | 0.58% | QUIET | run-2 (D9) |
| C4 | 4×32k batch | **NEUTRAL** | +0.77% | 0.20% | QUIET | run-2 (D9) |
| C1 | 2×8k batch | **NEUTRAL** | −3.12% | 0.46% | QUIET | run-2 (D9) |

140k×≥2 slots = VRAM-INFEASIBLE f16 (≥17.7 GiB vs 16 GB) — a serving-capacity
finding; 140k single-stream already measured NEUTRAL (W1 +2.2%).

## Plain-English summary (the user reads this first)

**The question.** Sparse attention (Qwen4's indexer keeps the top ~2048 KV
cells per token instead of all of them) was designed to cut memory traffic at
long context. It was proven NEUTRAL for single-user decoding (W1: one user at
a time isn't limited by reading the KV cache). The open hope was **batch
serving** — many users at once, all reading the KV cache, so cutting each
user's KV read should add up to higher total throughput. That regime was never
measured. This lane measured it.

**What we found (the honest headline).** In batch serving, the sparse-attention
shortcut **doesn't turn on for most of the work**. The GPU kernel that does the
"gather only the selected KV rows" trick was built (upstream) to handle ONE
token at a time. When the server decodes 2 or 4 requests simultaneously, it
batches their tokens together (4 tokens at once), and the shortcut sits that
out — it only runs when a single request is decoding alone. We measured this
directly: with 4 requests decoding together, the shortcut fired on ~3% of the
steps (only the brief moment when 3 requests finished and 1 was still going).
So the KV-traffic saving it promises never applies to the concurrent work —
the "long-context prize" is **structurally out of reach**, not merely small.

**The numbers say so.** The head-to-head test (4 concurrent 8k-context
requests, sparse on vs off, in a quiet measurement window) came out
**NEUTRAL** (−1.1%, well inside noise) — exactly what the mechanism predicts.
Single-user at 8k was actually a slight **loss** (−6.2%) in a quiet window:
the gather step has a small per-token cost that's invisible when the machine is
struggling but shows up when it's running clean.

**What IS valuable here (two real findings).** (1) **Batching itself works**: 4
concurrent requests deliver ~36.5 tokens/sec aggregate vs ~33.6 for one — total
throughput rises with concurrency (the model's weights are read once and shared
across the batch). That's the number a serving product needs, and it has
nothing to do with sparse attention. (2) **The fix is now precisely scoped**: a
"W4-class" change — making the selection+gather work for batched (multi-token)
steps — is the ONLY way to reach the batch regime's saving. The gate to re-open
that work is met, with the mechanism and the measurement both on record.

**What it is NOT.** Not "sparse attention is refuted" — single-stream it was
already neutral, and the batch neutrality is a *reachability* result (the path
can't fire), not a "we tried and it was tiny" result. Not a reason to abandon
long-context serving — batching delivers real aggregate throughput; it's a
reason the sparse-attention kernel needs a batch-capable redesign (W4) before
it can help multi-user serving.

**W5 (the indexer's slow matrix-multiplies).** A separate, pre-existing
dispatch bug (bf16 weights miss the fast path, ~2.3 ms/token) that affects
every regime including batch. Already filed upstream (issue #34322, open). We
noted one new scope question for it (batched steps turn those multiplies into a
different shape whose speed is unmeasured) but took no upstream action — that's
the parent/user's call.
