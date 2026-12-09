# IMPLEMENTATION BRIEF — sparse-FA / QSA-indexer (backlog item 4)

**For**: the GPU implementation child (Phase 2 kernel workstream).
**Authored**: 2026-12-09, design-only child (branch `feature/sparse-fa-design`).
**You need only**: this brief + `docs/SPARSE-FA.md` (design of record) +
`results/sparse-fa-design/README.md` (census/verdict) + the records they cite.
No GPU measurement or host build was done for the design — every host number
you will produce is NEW evidence; the design's estimates are marked *(est.)*
and must be replaced by your stamped measurements.

---

## 0. Preconditions (read before touching anything)

- **Engine tree of record**: host `ubuntuai@gpu-host` (key auth) →
  `~/llama.cpp_mainline` @ `c0589dc8c` (branch `engine-op-router-fused` =
  pin `0570c9701` + 5 ROUTER_FUSED commits). The sparse-gather FA
  (`ggml/src/ggml-sycl/fattn-sparse.{cpp,hpp}` + `fattn.cpp:324` hook +
  env gates `ggml-sycl.cpp:496-498`) is ALREADY in this tree — **W1 needs no
  port**. Do NOT target `~/llama.cpp` (unsloth fork @ `46cbf0e95`): it lacks
  the entire QSA-fused stack (verified 2026-12-09; results/kernel-expert-path/
  README.md §1.1 records the tree-of-record ruling). `~/llama.cpp_stockpin`
  @ `0570c9701` = read-only citation reference.
- **Stack stamp of record** (re-verify live, never trust docs): oneAPI 2026.1
  (icx/icpx 2026.1.1 20260724), compute-runtime 26.40.40196.15, Level Zero
  1.34.0, kernel 7.0.0-4x (drifts with apt — check), build = build-sycl
  Release icpx GGML_SYCL=ON GGML_CPU=ON ccache. Source setvars.sh with the
  `set +u / set -u` guard for anything touching SYCL.
- **Coexistence**: check `git -C ~/llama.cpp_mainline log --oneline -3` +
  `git worktree list` before starting — if F-EP1 (expert-path MMVQ integration)
  is still in flight, your builds serialize with its build tree (the
  engine-op run3/run4 library-contention class: never build while a server
  process loads from the same tree; check `ps aux | grep [l]lama`). Prefer a
  separate worktree + own build dir if the sibling tree is dirty.
- **Read first** (in order): docs/SPARSE-FA.md (§2 current path, §4 work
  items, §8 risks) → results/sparse-fa-design/README.md (§2 census + §6
  honesty ledger) → `python3 scripts/sparse_fa_mask_semantics.py` (run it —
  68/68 PASS expected; it pins the contract you implement against) →
  the skill's measured-facts + host-ops references.
- **Model facts**: QSA = 11 layers (trunk 3,7,…,39 + MTP blk.40), indexer 4
  heads × 128 dim, top_k 2048, kpool 4, n_sel = 2051, GQA 16q/2kv d=256,
  f16 KV baseline. UD model:
  `~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` (bench with part 1,
  plain `-ngl 99`). PPL reference: **1.1030** (stamped 12-08 invocation:
  ctx=512 batch=512 chunks=2 ngl=99 fa=off; engine-op record S6).

## W0 — Baseline re-stamp (S, ~30 min GPU)

0.1 Reproduce the steady-state decode census on the CURRENT tree (the design's
    §2.4 numbers are from the 12-09 raw log; re-stamp on your build):
    `GGML_SCHED_DEBUG=2 build-sycl/bin/llama-bench -v -m <UD p1> -r 1 -ngl 99
    -fa 1 -p 0 -n 4 > census.log` (the `-v` trigger is mandatory — bench nulls
    the log callback without it, engine-op §A.0). Classify dumps: production
    decodes = 3424-node graphs with 0 TOP_K_MASK + 1 CPU split; probe graphs =
    3204-node with 10 TOP_K_MASK + 11 CPU splits (README §2.2 method).
0.2 One quiet-window tg128 control (UD, `-ngl 99 -fa 1`, REPS per campaign
    discipline) + sha256-1GB window probes + energy counters — your A/B anchor.
    Abort gate: control < 15 t/s ⇒ window contended ⇒ stop, re-schedule.
0.3 Gate check: `GGML_SYCL_SPARSE_FA=1` at DEFAULT ctx must change NOTHING
    (MIN_RATIO gate — test T4 pins ON ⟺ n_kv ≥ 5120). A tg128 default-ctx A/B
    showing a difference means the gate logic drifted — investigate before W1.

## W1 — Enable + validate the upstream sparse-gather FA (P1, the fast path)

1.1 **Enable**: `GGML_SYCL_SPARSE_FA=1` exported INSIDE the detached launcher
    (the ARM_ORDER fall-through lesson). First-decode verification arm:
    `GGML_SYCL_SPARSE_FA_DEBUG=1` + `-n 8` at EACH validation ctx (2k/8k/32k/
    140k): every `[FA-SPARSE]` line must show `finite` == n_sel (2051, less
    only by tail-overlap) and NO `OVERFLOW`; the flag's memcpy+wait serializes
    — keep it OFF in all measured arms.
1.2 **Correctness gates** (before any timing):
    - logit/output parity sparse-on vs sparse-off at ctx ≥ 8192: llama-bench
      pp/tg run both arms, compare a fixed-prompt completion (server, greedy,
      return_tokens:true) token-identical or within f16-accumulation class
      (W3 not yet landed ⇒ order-drift possible: record max token-position
      divergence, do NOT gate on bit-exactness yet — that gate belongs to W3);
    - llama-perplexity both arms vs reference 1.1030 (tol 0.02) + on-vs-off
      cross-check (the two arms must agree within tol of each other);
    - smoke: server serve + one completion, explicit-PID stop, no orphans.
1.3 **Perf campaign**: ctx-ladder A-B-A, same window, per §V protocol:
    ctx ∈ {2048, 8192, 32768, 143360} × arm ∈ {off, on} (+ optional MTP-on
    acceptance arm at 140k). Expect: 2k NEUTRAL (gate off — record it as the
    check it is), 8k ≈ −69% KV bytes, 140k ≈ −94.5% KV bytes; t/s deltas
    UNMEASURED — the design's *(est.)* ~16-17 ms/tok @ 140k (SPARSE-FA.md §6)
    is your hypothesis to confirm/refute, not a target to hit. tok/J both
    arms (energy{1,2}_input 1 Hz). Drift gate: controls within 10%.
1.4 **Record**: results/sparse-fa-validation/ (new dir — yours): stamped
    tables (ctx × arm × t/s × tok/J × probes × finite-overflow verdicts),
    raw logs, the census re-stamp, and an explicit UNMEASURED→MEASURED
    replacement of every *(est.)* row it touches.
1.5 **Stop conditions**: overflow at any ctx ⇒ W3 first (do not tune margin
    silently — margin is a production contract knob, default 256); parity
    failure ⇒ bisect against the dense path at fixed prompt (compaction
    order is the prime suspect pre-W3); window never quiet ⇒ record and
    defer (do NOT quote contended-window absolutes).

## W2 — SYCL `GGML_OP_TOP_K_MASK` kernel (P1, structural; M effort)

2.1 **Scope**: backend-only patch to `~/llama.cpp_mainline` — the op, CPU
    reference, graph emission (`qwen4exp.cpp:894-902`) and probe
    (`llama-context.cpp:157, 714-717`) ALL exist. Follow the ROUTER_FUSED
    5-patch precedent (`engine-patches/0001..0004` + README, results/
    2026-12-09-engine-op §B) minus the ggml-core/CPU-emission patches:
    - `ggml-sycl.cpp`: `supports_op` case `GGML_OP_TOP_K_MASK` next to
      `GGML_OP_TOP_K` (`:7805`) + compute dispatch case next to `:6435`;
    - new `ggml-sycl/top-k-mask.{hpp,cpp}` (GLOB'd by CMake — verify it lands
      in the build graph: compile_commands.json entry, the engine-op B.i lesson);
    - semantics = CPU reference `ggml-cpu/ops.cpp:11869-11953` EXACTLY:
      per row — init −inf across n_kv; for each pick p in top_k: skip if
      p ∉ [0, n_pick), skip if score[p] == −inf (invisible pool; `!(s > -inf)`
      also skips NaN), keep blocks[k][p] ∀k ∈ [0, n_blk); keep extra[j] ∀j
      (range-checked); keeps copy the mask value (idempotent duplicates).
      Pinned by `scripts/sparse_fa_mask_semantics.py` T1/T2 — port those
      fixtures (uniform/dup/invisible/overlap/sentinel/OOB) as device tests.
2.2 **Kernel constraints** (tree lessons, non-negotiable):
    - nd_range padded to WG multiples + in-kernel gid guards (LZ rejects
      non-uniform WGs — skill pitfall; fattn-sparse.cpp:36-39 is the idiom);
    - USM device pointers ONLY (tensor->data under SYCL compute + pool alloc;
      host-pointer kernel args = the 2026-12-08 wedge class);
    - no host waits/memcpys inside (graph-capture safety; the fattn-sparse
      debug path is the anti-example);
    - output is discrete (keep-value / −inf) ⇒ **bit-exact vs CPU golden is
      achievable** — gate on exact equality (no fp tolerance; the FMA lesson
      engine-op §B.ii-5 doesn't apply to pure data movement);
    - test-harness I/O via backend tensor_set/get with a no_alloc=true ctx
      (engine-op S1's three defects: pre-alloc pass, USM invisibility, CPU
      threadpool nth — all avoided by following that record's fixes).
2.3 **Gates**: op-level bit-exact (fixtures × n_kv ∈ {512, 8192, 143360} ×
    f16+f32 mask) → E2E: PPL 1.1030±0.02 → census re-stamp (SCHED_DEBUG=2 +
    `-v`: expect TOP_K_MASK=10/dump ON SYCL0, mask-chain nodes 0, decode graph
    3424→~3204 — README §2.4 method; the probe must now log "enabled", not
    "not supported") → determinism MTP-off n≥2-3 (with W1 off first, then
    W1+W2) → tg128 A-B-A short-ctx (expected: small positive — the design's
    low-single-digit % *(est.)*, anchor = router-fusion +7.4% verdict-grade).
2.4 **Risk gates**: the topk-moe fusion pass is NULL-fragile on truncated
    tails (engine-op §B.iv-4) — TOP_K_MASK is a leaf emission (no fusion-pass
    interaction expected), but run the S9-style hybrid-shape check once.
    Graph capture: verify no capture-compat rejection appears if
    GGML_SYCL_ENABLE_GRAPH is ever set (R7; graphs are KEEP-OFF — bounded).

## W3 — Determinism hardening + overflow guard (P1, S effort; gates any flip)

3.1 **Deterministic compaction**: replace the atomic `fetch_add` compaction
    (fattn-sparse.cpp:29-56) with index-order (stable) compaction — 2-pass
    stream compaction (per-block finite count → prefix sum → scatter) or a
    single workgroup-ordered scan; same SET, deterministic order ⇒ deterministic
    FA accumulation ⇒ the MTP-off contract (SERVING.md §6.1) survives. Cost:
    one extra mask read (n_kv×2 B; 280 KB @ 140k — negligible vs 2.6 GiB saved).
    Keep the unordered fast path ONLY behind an env flag if you want it
    (default = deterministic).
3.2 **Overflow guard**: keep the drop-guard (`:52-54`) but make the failure
    loud in validation: debug-build assert or a one-shot host-visible flag on
    count > n_kv_g (the DEBUG print exists but requires the flag + a sync —
    design something that cannot silently corrupt a production run).
3.3 **Gates**: greedy 3×64 fixture determinism, MTP-off, SPARSE_FA=1,
    **n≥2-3 repeated sessions per build state** (the determinism-lottery
    lesson — quiet-campaign §6.7: never close a determinism verdict on one
    run); then the W1 parity suite re-run (parity should now be bit-exact
    across repeated runs — upgrade the 1.2 gate accordingly).
3.4 **Only after W3**: the serving-profile flip (serving_config.py
    ENV_KNOBS `GGML_SYCL_SPARSE_FA` status pending→validated) becomes
    evidence-backed — that file is SHARED (parent consolidates): propose the
    one-line status edit in the PR body, don't silently merge-conflict it.

## W4 — Index-direct fused selection (P2, DEFERRED)

Do not start until W1-W3 are recorded. Design sketch lives in SPARSE-FA.md §4
W4 (score+top_k+pool_idxs+tail_idxs → compacted indices directly, no [n_kv]
mask; gather-FA consuming indices). Re-open only if the long-ctx record shows
the residual O(n_kv) mask write/scan (~2.7 MiB/tok @ 140k) matters.

## W5 — Indexer bf16 GEMV dispatch coordination (P2, separate fix class)

The indexer q/k_proj GEMVs are bf16 and run the oneMKL-direct/generic class
(109/99 µs/call serialized; 2.30 ms/tok; README §2.2). Fix = the upstream
bf16-gate change (docs/UPSTREAM-BF16-GEMV-GATE.md; Option A-lean decision
carries it) — NOT a sparse-FA kernel item. Action: check whether the engine
tree already carries the gate fix (it did NOT as of 2026-12-09: mainline =
pin + router-fused series only); if not, coordinate with the parent (it is
also an upstream-filing candidate). After any fix: re-measure the two optime
rows against the lab F16 GEMV class (5-20 µs *(est.)* for 512 KiB / 2 MiB).

## V. Host-validation protocol (the gates, verbatim from stamped records)

- **Window gating**: sha256-1GB probe before/after every arm — quiet ≈ 5.3-6.2 s
  vs contended 13-30 s; record both per arm. Gated bench arm: **abort < 15
  t/s** (a healthy-arm misfire burns the window — dry-run the gate regex
  against the last real log line; extract numbers with `sed 's/[^0-9.].*//'`,
  the "± dev" tail breaks float()).
- **A-B-A same-window only**; controls ≥ 15 t/s AND control drift ≤ 10% or
  the campaign is directional-not-verdict (quiet-campaign S2 gate pattern);
  never mix eras/windows in one verdict — stamp everything.
- **Stack stamp** on every log (run_baseline.sh pattern: host/kernel/pin/CR/LZ/
  oneAPI/compiler/build config/window state/probe times).
- **Detached execution**: `setsid nohup ./x.sh >log 2>&1 </dev/null &` (plain
  nohup+& hangs ssh); wrap the launch ssh in `timeout 25`, verify in a SEPARATE
  ssh call; env knobs exported INSIDE the launcher script; post-launch
  /proc/<pid>/environ verification of the effective arm config; `OUT=` dir
  override so re-runs never clobber prior evidence.
- **Process discipline**: explicit-PID kills only (never pkill -f / pgrep -f
  self-match); stop detached servers on every failure path (orphan-held VRAM
  OOMs the next stage); preflight = RUN a trivial kernel (enumeration alone
  missed the wedge class); no kill -9 / pkill while a faulted kernel may be
  in flight (wedge → QEMU power-cycle-only recovery).
- **tok/J**: 1 Hz sysfs `energy{1,2}_input` (µJ) per arm; tok/J = tokens /
  Δpkg_J; report both rails.
- **Sparse-specific additions**: ctx-ladder mandatory (R9); DEBUG flag on for
  the first-decode verification arm ONLY; SCHED_DEBUG census re-stamp after
  W2; PPL + determinism gates as per W1-W3 above; MTP-on arm optional but
  stamp the request body (temp/seed/n_predict are experimental variables).

## VI. File ownership for the implementation child (parallel-merge safety)

- YOU OWN (new): `results/sparse-fa-validation/**`, `engine-patches/`
  additions (if the W2 series is stored repo-side — follow the engine-op
  pattern), any `scripts/sparse_fa_*` additions.
- SHARED (propose, don't silently edit): `docs/SPARSE-FA.md` status lines,
  `scripts/serving_config.py` ENV_KNOBS status field (W3.4), `docs/PLAN.md`
  decision log (parent appends), `kernel-lab/CMakeLists.txt` (only if a lab
  target becomes genuinely necessary — the design child judged it wasn't).
- FORBIDDEN while F-EP1 is in flight: host build tree of the sibling,
  `ggml/src/ggml-sycl/vecdotq.hpp` / `mmvq.cpp` (F-EP1's files), any host
  process kill.

## VII. Expected deliverable shape

A stamped record that (a) replaces every *(est.)* in SPARSE-FA.md §6 with
measured numbers or refutes it, (b) lands W1 (+W2/W3 if scoped) behind
correctness gates with the census re-stamp proving the graph-shape claims,
(c) states the serving-product verdict at 140k in t/s + tok/J with window
stamps, and (d) leaves the tree mergeable (PR, not merged; parent verifies).
Time-box guidance: W0+W1 ≈ one session (validation campaign is the long pole);
W2 ≈ M (op kernel + gates + census); W3 ≈ S after W2. Honest partial > rushed
integration (the F-EP1 time-box clause precedent).