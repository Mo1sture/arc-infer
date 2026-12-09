# sparse-fa-design — gap census + design record + validation plan (backlog item 4)

**Date**: 2026-12-09 · **Branch**: `feature/sparse-fa-design` (off master `3d42add`)
**Scope**: DESIGN-ONLY child — no GPU measurement, no host builds (sibling F-EP1
owns the host GPU + build tree this session). Product = this record +
`docs/SPARSE-FA.md` (design of record) + `IMPLEMENTATION-BRIEF.md` (the numbered
work order a later GPU child executes) + `scripts/sparse_fa_mask_semantics.py`
(RPi-runnable contract tests, 68/68 PASS).
**Method**: read-only source RE over ssh of `~/llama.cpp_stockpin` @ `0570c9701`
(the stable citation pin = b12992-1-g0570c9701), the engine tree of record
`~/llama.cpp_mainline` @ `c0589dc8c`, and the user fork `~/llama.cpp` @
`46cbf0e95` (drift check); repo records (optime CSVs, sched census raw logs,
baseline env dumps); arithmetic pinned by the test script. Every number is
cited or marked *(est.)* with basis — honesty ledger at §6.

---

## 1. Plain-English summary

(Extended version: docs/SPARSE-FA.md §9.)

- Qwen4's 11 full-attention layers select the top 2048 KV cells (+3-cell tail)
  via a QSA indexer — but the engine then runs **dense** attention over the
  whole KV cache: the selection mask zeroes softmax terms without saving reads.
  At the user's 140k-180k serving ctx that is ~2.7 GiB/token of KV reads —
  more than the 1.9 GiB of weights — of which the selection itself says ~98.5%
  is unnecessary (QWEN4-SEMANTICS §9).
- The fix already exists upstream (`fattn-sparse.cpp`, env `GGML_SYCL_SPARSE_FA`,
  default 0) **and is already in the engine tree of record** — it has never
  been enabled or measured on this stack (every logged arm dumped `: 0`), and
  it is silently inert below ~5k ctx (MIN_RATIO gate), so casual bench A/Bs
  would show nothing.
- Three gaps stand between "exists" and "shipped": (1) never validated here;
  (2) the fused keep-list builder op (`GGML_OP_TOP_K_MASK`) has no SYCL kernel
  → probe-disabled at startup → production falls back to a ~23-node/layer
  device chain (~220 nodes/token) with O(n_kv) mask traffic; (3) the upstream
  gather is atomic-order (run-to-run fp drift) → would break the MTP-off
  determinism contract if flipped naively; plus a silent overflow drop-guard.
- EV verdict: **do now, sequenced after F-EP1** — it is the long-context/
  serving lever (−94.5% of KV bytes @ 140k, est. ~16-17 ms/tok saved —
  UNMEASURED, basis cited), NOT the short-ctx bench lever (gated off at bench
  ctx; the exit anchor stays with expert-path/MTP/dequant work).

## 2. Gap census (cited; RE question-by-question)

### 2.1 Where QSA/sparse-FA lives in the pinned tree, and why it's off (Q1)

| piece | location (stockpin @ 0570c9701, all read 2026-12-09) | state |
|---|---|---|
| QSA selection graph | `src/models/qwen4exp.cpp:795-956` (`build_qsa_sel`), n_sel formula `:804`, fused emission `:894-902`, fallback chain `:905-955` | live; fused half dead on SYCL (below) |
| dense QSA attention | `src/models/qwen4exp.cpp:959-1016` (`build_attn_qsa`), n_sel hint `:1007` → `src/llama-graph.cpp:3261-3262` → `ggml.h:2308-2312` | live; reads ALL n_kv cells |
| indexer KV cache + host bookkeeping | `src/llama-memory-hybrid-idx.cpp:51-72, 600-606, 631-639, 750-1003` (QWEN4-SEMANTICS §2 citations re-verified at file level) | live; CPU-side per token (unchanged by this design) |
| fused keep-list op | enum `ggml/include/ggml.h:417`; ctor decl `:2592-2598`; CPU reference `ggml/src/ggml-cpu/ops.cpp:11869-11953` | **no SYCL kernel** — `ggml-sycl.cpp:7861-7866` supports_op ends `default: false` (TOP_K itself IS supported: `:6435, 7805, 3555`) |
| probe/resolve machinery | `src/llama-context.cpp:157` (probe decl), `:314-316` (defaults), `:644-720` (`resolve_fused_ops`), `:714-717` (ftkm resolve) | disables ftkm on SYCL at ctx init — warning in every server log (results/2026-12-07-baseline/mtp_server_mtp_{on,off}.log) |
| **sparse-gather FA** | `ggml/src/ggml-sycl/fattn-sparse.cpp` (268 ln) + `.hpp`; hook `fattn.cpp:324-326`; env gates `ggml-sycl.cpp:496-498` + log `:634-636`; doc `docs/backend/SYCL.md:838-840` | **exists, default OFF, never measured here**; upstream history: added `cd74ef627` (#28796, 2026-09-25), ordering fix `8115b4c31` (#30812), graph record/replay `7377bada8` (#28725) — all in the pin |
| engine-tree presence | mainline @ c0589dc8c: present (inherits the pin; `grep SPARSE_FA` = 6 hits) · `~/llama.cpp` unsloth fork @ 46cbf0e95: **absent entirely** (no fattn-sparse, no TOP_K_MASK op, no fused emission — grep-verified) | implement on mainline; never on the fork |

**Why disabled by default — verdict: UNMEASURED + 3 unmet preconditions**
(docs/SPARSE-FA.md §3): never enabled in any stamped campaign (100% of repo env
dumps show `GGML_SYCL_SPARSE_FA: 0` — results/2026-12-07-baseline/*.log:49-51,
2026-12-08-postreboot-baseline/*.log, converter-tier1/s5/*.log); inert below
n_kv 5120 (`fattn-sparse.cpp:165-168` MIN_RATIO=2 ⇒ OFF at bench-default ctx —
R9 misread risk); paired fused op probe-disabled (§2.3 above); hardening gaps
R4/R5/R7/R8 unaddressed. **Not** a measured-bad verdict — there is no perf or
correctness record for it on B50 in any era.

### 2.2 What the indexer path costs today (Q2) — with a census correction

**Correction to results/2026-12-09-engine-op §A.0** (raw data right, labels
wrong — details docs/SPARSE-FA.md §2.4): of the 9 graph dumps in
`raw/scheddbg_n4.log`, dumps 0–3 (3204 nodes, 10 TOP_K_MASK + 10 indexer CPU
splits each) are the **`resolve_fused_ops` probe graphs** — built once at
context init while `fused_top_k_mask` was still true (resolve INFO/WARN lines
interleave at log lines 1578/4958/8338/11718/11719/15099-15100); dumps 4–8
(3424 nodes) are the **production decode graphs**: TOP_K_MASK nodes = 0,
CPU splits = 1 each (the input-layer split present in every graph), and the
full indexer + mask + FA chain sits on **SYCL0**. The 3424−3204 = 220 =
10 layers × 22 net nodes IS the fallback mask chain replacing the fused node.
So "the real CPU splits per decode are the indexer TOP_K_MASK nodes" holds for
the startup probe graphs only; steady-state decode has no indexer CPU splits.
(The MTP server logs show the same disable at startup incl. layer 40.)

**Steady-state per-decode cost of the QSA selection role** (UD; serialized
optime scale from results/2026-12-08-tier-envelope/pathology-investigation/
optime/agg_UD.csv — inflates absolutes ~1.2-2×+, ratios robust; E2E wall
share UNMEASURED for every row):

| role | calls/tok | per-call med | tok cost (serialized) | note |
|---|---|---|---|---|
| `indexer.q_proj` MUL_MAT **bf16** [2048,512] | 10.08 | 109 µs | 1.215 ms | oneMKL-direct/generic class ≈ 19 GB/s effective — the bf16 dispatch-gap family (docs/UPSTREAM-BF16-GEMV-GATE.md; cf. 25× router, 1319× ple_conv1d) |
| `indexer.k_proj` MUL_MAT **bf16** [2048,128] | 10.08 | 99 µs | 1.085 ms | same class ≈ 5 GB/s effective |
| LIGHTNING_INDEXER (score) | 10.08 | 50-56 µs | 0.534 ms | + pool gather traffic n_kv×640 B/tok (semantics §9: 5 MiB @8k, 88 MiB @140k) |
| TOP_K (radix select) | 10.08 | 62-72 µs | 0.681 ms | |
| pool scatter SET_ROWS | 10.08 | 46-52 µs | 0.486 ms | |
| **fallback mask chain** | ~230 nodes | 26-83 µs/op floor class | **~6-14 ms/tok** *(est.: 220-240 nodes × the per-op floor band; rows scatter across the '-' bucket under truncated node names — band, not a point; O(n_kv) traffic on top: ~3× mask bytes/layer/token, semantics §9)* | W2 replaces with 10 kernels |
| **role total (named rows)** | | | **~4.0 ms/tok + mask chain** (≈3.6% of device for the named rows; mask-chain band on top) | dense FA KV read is the ctx-scaling term: 160 MiB @8k → 2.7 GiB @140k (semantics §9) |

**The 10/decode-dump CPU-split cost class** (the brief's starting evidence,
re-stated honestly): in the probe graphs each indexer split = D2H of
top_k [512]i32 + score [n_pool]f32, CPU mask build, H2D of mask [n_kv]f16 —
at 140k that class would be ~140 KB D2H + ~280 KB H2D per layer per token
*(est. from shapes; the probe graphs only ever ran at startup ctx, so their
measured cost is negligible and UNMEASURED at scale)*. In steady state this
cost does not occur — it was never a per-decode tax. The real per-decode
taxes are the rows above + the dense KV read.

### 2.3 The compressed-KV read path (Q3)

`compress_ratios=4` compresses the **scoring key space**, not the cache
(QWEN4-SEMANTICS §2): cache rows store `raw key | pooled key` side by side
(`qwen4exp.cpp:838-843`, `kpool_row=2`); blocks of 4 consecutive cells are
scored by one pooled key (mean → RMSNorm → RoPE at first-member position,
`:849-868`); scoring reads ≈n_kv/4 × 128 elems (the 4× win, already live);
top-512 pools → 2048 cells + 3 tail = n_sel 2051 (`:804`). The **main KV
cache is full per-cell K/V** and today's FA reads all of it (mask ≠ bandwidth
saving). Kernel work needed to make selection save bandwidth — the three
pieces, mapped to work items:
1. **indexer gather / sparse attention read** = `fattn-sparse.cpp` compact +
   gather + re-dispatch (exists; W1 enable+validate; n_kv_g = 2560 @ production
   constants, engages iff n_kv ≥ 5120, read ratio 31% @8k → 1.79% @140k —
   pinned by test T4);
2. **top-k mask fusion** = SYCL `GGML_OP_TOP_K_MASK` kernel (W2; kills the
   220-node chain + O(n_kv) mask-build traffic + the probe-disable oddity);
3. **determinism/overflow hardening** = W3 (index-order compaction; loud
   overflow guard) — prerequisite for the determinism contract.
W4 (deferred end-state): index-direct fused selection — no [n_kv] mask at all.

### 2.4 Win envelope (Q4) + SSM-layer share (Q5)

Full analysis + tables: docs/SPARSE-FA.md §6/§7. Headlines:
- bench ctx (≤5k): **~0** from W1 (gated off); W2 alone low-single-digit %
  class *(est.; anchor = router-fusion −240 nodes/tok → verdict-grade +7.4%,
  results/2026-12-09-quiet-campaign S2)*.
- 140k serving: KV read 2.7 GiB → ~50 MiB/token (−94.5%); ≈56% of the total
  per-token byte budget (weights 1936 MiB + KV 2.7 GiB + state 120 MiB);
  est. ~16-17 ms/tok FA-side saving *(est. basis: B70-measured VEC 832 µs @
  kv=65536 D=256 ⇒ ~160 GB/s class, fattn.cpp:279-281 × semantics §9 bytes;
  UNMEASURED on B50 — the validation campaign replaces it)*.
- attention share honesty: sparse FA touches the 11 QSA layers' **KV-read**
  term only — attn weight traffic (213.3 MiB/tok) and the indexer GEMVs
  (25 MiB/tok + the bf16 dispatch tax §2.2) are NOT reduced by it; the 30 SSM
  layers (609.6 MiB/tok weights + 120 MiB/tok state) are untouched (adjacent
  workstream, inventoried not designed — docs/SPARSE-FA.md §4 inventory).
- expected-value case **now vs later**: NOW = the user's serving pattern IS
  140k-180k (the regime where it's the biggest single lever), the kernel is
  already in-tree (marginal cost = validation + a backend-only op + a
  determinism patch), and it clears two standing confusions (probe-disable,
  census artifact). LATER = the short-ctx exit anchor (≥2× incumbent ≈ 85 t/s
  class) is untouched by W1 and only precedent-bounded by W2; F-EP1 (+3-4%
  E2E projected, verdict-grade lab) and MTP fusion (4.73×/tok measured) are
  the larger short-ctx levers and F-EP1 is in flight (build serialization).
  **Verdict: do now, after F-EP1 lands; sold as the long-context lever +
  structural cleanup, not the bench-speed lever.**

### 2.5 Risk list (Q6)

12 risks R1-R12 with mitigations: docs/SPARSE-FA.md §8 (device-wedge cascade
→ ops discipline; LZ uniform-WG padding; USM-only args; silent overflow drop;
atomic-order determinism vs the MTP-off contract; probe/graph-shape re-stamp;
graph-capture untested; quantized-KV untested; ctx-threshold misread; host
kpool bookkeeping persists; bf16 GEMV tax persists; tree drift / wrong target
tree).

## 3. Design + work items

docs/SPARSE-FA.md §4 (W1 enable+validate / W2 SYCL TOP_K_MASK op / W3
determinism+overflow / W4 deferred index-direct / W5 bf16-GEMV coordination +
adjacent inventory). Each item carries target file:function, change, effect
class (BW/OPS/LAT/QA), correctness gate, measurement plan — the brief expands
them into the executable order.

## 4. Host-validation protocol for the implementation child (summary)

Full text + scripts: `IMPLEMENTATION-BRIEF.md` §V. Core gates (all precedented
in stamped records):
- **window gating**: sha256-1GB probe before/after every arm — quiet band
  ~5.3-6.2 s (records: 5.34-5.45 ×8 kernel-expert-path; 5.50-5.83
  kernel-fusion) vs contended 13-30 s (engine-op); gated bench arm **abort
  < 15 t/s**; A-B-A same-window only; control-drift gate (controls ≥15 t/s,
  drift ≤10% — quiet-campaign S2 gate pattern); never mix eras in one verdict.
- **stack stamps**: scripts/run_baseline.sh-style stamp (host/kernel/pin/CR/LZ/
  oneAPI/compiler/build/window/probes) on every log.
- **effective-config verification**: env exported INSIDE the detached launcher
  (setsid nohup pattern; the ARM_ORDER fall-through lesson); post-launch
  /proc/<pid>/environ check of `GGML_SYCL_SPARSE_FA` (+ parser dry-run with
  `sed 's/[^0-9.].*//'` extraction before launch; OUT= dir override per
  campaign; explicit-PID kills only).
- **tok/J**: 1 Hz `/sys/class/drm/card1/device/hwmon/hwmon0/energy{1,2}_input`
  (µJ) per arm — the fa_on 12-09 arm precedent (pkg 21.01 W ≈ 12-08's 21.12 W
  ⇒ real efficiency gain, not a power artifact).
- **sparse-specific**: ctx-ladder 2k/8k/32k/140k mandatory (R9: a default-ctx
  A/B proves nothing — 2k arm NEUTRAL *is* the expected result and a check,
  not a failure); first-decode `GGML_SYCL_SPARSE_FA_DEBUG=1` overflow/finite
  verification at every ctx (then OFF for measured arms — the flag's
  memcpy+wait serializes); GGML_SCHED_DEBUG=2 + llama-bench `-v` census
  re-stamp after W2 (expect TOP_K_MASK=10/dump on SYCL0, nodes 3424→~3204);
  PPL parity vs stamped reference 1.1030 tol 0.02 (engine-op S6 invocation);
  determinism MTP-off fixture 3×64, **n≥2-3 repeated sessions per build
  state** (the determinism-lottery lesson, quiet-campaign §6.7); MTP-on
  acceptance re-check post-change (optional arm).
- **correctness-first ordering**: op-level bit-exact gates (W2 vs CPU golden —
  discrete output class) BEFORE any timing; the harness refuses to time on
  failure (kernel-lab exit-5 discipline).

## 5. Deliverables + reproduction

| file | what |
|---|---|
| `results/sparse-fa-design/README.md` | this record (census + verdict + protocol summary) |
| `docs/SPARSE-FA.md` | design of record (architecture, W1-W5, parity contract, risks, plain-English §9) |
| `results/sparse-fa-design/IMPLEMENTATION-BRIEF.md` | the numbered self-contained work order for the GPU child |
| `scripts/sparse_fa_mask_semantics.py` | QSA selection + compaction + threshold contract tests — pure stdlib, RPi-runnable: `python3 scripts/sparse_fa_mask_semantics.py` → **68/68 PASS** (2026-12-09, this worktree) |

kernel-lab: **no changes** (decision + rationale: the RPi cannot run SYCL, the
contract value is fully pinned by the Python suite, and a kernel-lab CMakeLists
append would be a shared-file edit for zero testable gain — the W2 kernel
belongs in the engine tree where it compiles against the real op, following the
ROUTER_FUSED precedent). `kernel-lab/CMakeLists.txt` untouched ⇒ no append-only
edit to flag.

Reproduction (design-stage): all ssh reads were read-only
(`grep/sed/cat/git log` on the three host trees); the optime aggregation is
reproducible from `results/2026-12-08-tier-envelope/pathology-investigation/
optime/agg_UD.csv`; the census correction from
`results/2026-12-09-engine-op/raw/scheddbg_n4.log` (dump boundaries: lines
1711/5091/8471/11852/15243/18812/22381/25815/29244; warning line 15099-15100);
the test script runs anywhere.

## 6. Honesty ledger (UNMEASURED / UNVERIFIED register)

| claim | status | basis |
|---|---|---|
| sparse-FA never enabled/measured on B50 | VERIFIED (absence) | 100% of repo env dumps `: 0`; no record in any results/ era |
| MIN_RATIO ctx threshold (ON iff n_kv ≥ 5120 @ production constants) | VERIFIED (source + test T4) | fattn-sparse.cpp:165-168 arithmetic, pinned |
| production decode = 3424 nodes, indexer chain all-SYCL0, 220-node mask chain | VERIFIED (census re-read) | scheddbg_n4.log dumps 4-8 + dump-diff arithmetic |
| probe-graph misclassification of the engine-op CPU-split claim | VERIFIED (log structure) | dump node counts + resolve-line interleaving (§2.2) |
| indexer bf16 GEMV 109/99 µs, 2.30 ms/tok serialized | CITED (stamped optime) | agg_UD.csv rows; serialized scale caveat carried |
| mask-chain ~6-14 ms/tok serialized | **ESTIMATE (band)** | 220-240 nodes × 26-83 µs floor band; rows name-truncated; E2E UNMEASURED |
| FA-side saving ~16-17 ms/tok @ 140k | **ESTIMATE** | B70-measured VEC rate class (fattn.cpp:279-281) × semantics §9 bytes; B50 rate UNMEASURED — validation campaign replaces it |
| W2 short-ctx gain low-single-digit % | **ESTIMATE** | router-fusion +7.4% verdict-grade precedent (the only anchor); QSA-mask share UNMEASURED E2E |
| overflow headroom 509 slots / hint exactness | VERIFIED (arithmetic + T3) | n_sel vs n_kv_g; tail-overlap only reduces |
| determinism breakage from atomic compaction | DERIVED (source-level) | fattn-sparse.cpp:46-54 + fp accumulation-order argument; device-level drift UNMEASURED (W3 gate will measure it) |
| quantized-KV × sparse interaction | UNTESTED | f16 is the stamped baseline; noted R8 |
| graph-capture compatibility | UNTESTED | upstream #28725 support exists; never run on this stack; graphs KEEP-OFF |