# engine-op — integration steps A+B of docs/KERNEL-FUSION.md §6 (2026-12-09)

Session record: worktree `~/arc-infer-wt/engine-op`, branch
`feature/engine-op` (off master 22addd4). Host campaign + builds ran on the
B50 host while a user HF download (`~/hf_download.sh`, Qwen4-35B-A3B BF16,
55 files, started 23:34:40Z) kept the window CONTENDED all session
(sha256-1GB probes 13-30 s vs quiet 5.5-6.2 s; load 6-10 on 3 vCPUs).
Every timing number below carries that stamp — same-window A/B ratios remain
valid, absolute t/s does not (docs/HOST.md discipline).

## Stack stamp (all runs)

| item | value |
|---|---|
| host | ubuntuai@gpu-host (B50 KVM guest, shared N100) |
| kernel | 7.0.0-44-generic |
| llama.cpp pin | b12992-1-g0570c9701 (~/llama.cpp_mainline) |
| compute-runtime | 26.40.40196.15-1~26.04~ppa1 |
| level-zero | 1.34.0-1~26.04~ppa1 |
| oneAPI | 2026.1 (icx/icpx 2026.1.1 20260724) |
| build | build-sycl Release, icpx/icx, GGML_SYCL=ON GGML_CPU=ON GGML_SYCL_GRAPH=ON, ccache |
| window | CONTENDED (download) — probes 13-30 s, logged per arm |
| record dates | session 2026-12-08T23:30Z → 2026-12-09T00:xxZ (crossed midnight UTC → dir named 2026-12-09) |

## STEP A — GGML_SYCL_ENABLE_GRAPH validation + wiring

### A.0 Contradiction found while validating: the top-k chain is NOT on CPU splits

Pre-flight placement census (`GGML_SCHED_DEBUG=2`, llama-bench `-v`, UD
part-1, `-p 0 -n 4 -r 1 -ngl 99 -fa 1`, raw: `raw/scheddbg_n4.log`, host
/tmp/scheddbg_n4.log, 23:31-23:33Z) refutes docs/KERNEL-FUSION.md §1.3's
mechanism inference:

- The full MoE router chain is assigned **SYCL0**: decode-graph nodes
  #550 MUL_MAT(ffn_moe_logits ← blk.N.ffn_gate_inp.w) → #551 SOFT_MAX →
  #553 ARGSORT → #555 GET_ROWS → #557 SUM_ROWS → #558 CLAMP → #559 DIV,
  all `[SYCL0]` inside one split (log lines ~2037-2050 region, per-layer).
- The ONLY CPU splits in the decode graph are the **sparse-attention
  indexer** TOP_K_MASK nodes (40 instances across layers 3,7,…,39 ×4 graph
  dumps; split census: 9× "CPU # 0 inputs", 40× "CPU # 3 inputs
  [node_*, indexer_top_k-*, indexer_score-*]", 49× SYCL0 splits).
- Why the chain is invisible to per-node optime census: the in-tree SYCL
  fusion pass `ggml_sycl_fuse_topk_moe` (ggml/src/ggml-sycl/topk-moe.cpp,
  upstream #25217) consumes SOFT_MAX→RESHAPE→ARGSORT→VIEW→GET_ROWS→
  RESHAPE→SUM_ROWS→CLAMP→DIV→RESHAPE into ONE fused kernel dispatched under
  the SOFT_MAX node's window (the consumed nodes are skipped → no per-node
  rows; the SOFT_MAX row's 106.7 µs includes the fused kernel). Corroborating
  in-tree evidence: build_moe_ffn comment "call early so that topk-moe can be
  used" + "the fused top-k kernels write the router ids together with the
  weights" (llama-graph.cpp moe_random_routing block); detection pattern
  matches the cgraph expansion order verified in the dump.
- Consequences: (1) §1.3's "up to 80 device↔host split boundaries/tok from
  the router" is RETRACTED — the router makes no splits; the splits belong to
  the indexer path (separate fusion candidate, out of scope); (2) step B's
  emission design is UNAFFECTED (the fused op replaces GEMV+softmax+tail
  either way — and now provably lands where the eager tail already ran);
  (3) the 25× router GEMV gap stands (optime CSVs: ffn_gate_inp MUL_MAT f32
  med 334.0 µs UD / 258.0 VAL — re-verified from
  results/2026-12-08-tier-envelope/.../optime/agg_UD.csv this session).
- Evidence level: placement dump + zero-dispatch census + detection-pattern
  match + in-tree comments (triangulated; no runtime fusion log line exists).
  Optional decisive check (not run this session): tg128 A/B with
  GGML_SYCL_ENABLE_FUSION=0 vs 1 on the pre-patch build.
- Baseline router-role census (`scripts/count_router_census.py` on
  `raw/scheddbg_n4.log`; 9 graph dumps = 4 decode + 5 prefill-class): per
  decode dump — gemv (`ffn_moe_logits` MUL_MAT)=40, gemv_shexp
  (`shared_expert_gate` MUL_MAT)=40, softmax (`ffn_moe_probs` SOFT_MAX)=40,
  argsort=40, tail_moe (GET_ROWS/SUM_ROWS/CLAMP/DIV w/ ffn_moe names)=160,
  topk_mask (indexer TOP_K_MASK)=10 **decode dumps only** (layers
  3,7,…,39). Router-role visible nodes = 320/dump; the fused-op replacement
  subset (the chain) = 280/dump. Census gotchas recorded: the shexp GEMV
  weight truncates to `blk.N.ffn_gate_inp_s` in dumps (fixed-width) and its
  SIGMOID consumer shares the output-name prefix — the classifier matches
  MUL_MAT lines only (first version double-counted 80/dump).

### A.i Serving-config A/B (engine slice, UD part-1, MTP on, temp0/seed1234)

Driver: `scripts/ab_graph_serve.sh` (OFF control → ON, same window, per-arm
window probes, effective-env check via /proc/<pid>/environ, warmup lead per
results/2026-12-08-mtp-attribution mitigation). Campaign runs:

| run | window (UTC) | probes (pre/post, s) | outcome |
|---|---|---|---|
| run1 | 23:45:38-23:48:09 (off), 23:48:28-23:51:24 (on) | 13.1/13.0 class | determinism harness FAIL (HTTP 400 — fixture not deployed + no --prompt-file; driver bug, fixed); smoke PASS both arms; mtp-sample PASS both arms — acceptance IDENTICAL 0.655 (144/220), mean len 2.31; t/s 9.48 (off) vs 9.31 (on) |
| run2 | 23:53:04-23:56:50 (off), 23:56:50-… (on) | 14.5 class | fixture deployed; **determinism DIVERGED on control arm** (runs 0,1 sha 201b79a0… identical; run 2 diverged at token ~9); env check WORKED (arm on: GGML_SYCL_ENABLE_GRAPH=1 verified); arm-on records lost to an archive race (operator error — driver archive/relaunch overlap; see A.iii) |
| run3 | 00:01:39-00:07:28 (off), 00:07:28-00:10:20 (on) | 14.5/20.8, 22.1/… | warmup lead added; control arm determinism STILL diverged (same token-9 branch point, different continuation sha 74761783…); smoke/mtp PASS; **arm-on FAILED: server segfault mid-startup** (dmesg: `llama-server[215482]: segfault at a ip 0xa` after resolve_fused_ops+threadpool-init logs; secondary GPU bcs fault + engine-reset -ENOENT from the dying process; device recovered — sycl-ls clean at 00:14Z) |
| run4 | 00:16:15-00:16:51 (on only, ARM_LIST=on) | 22.05 pre | **arm-on FAILED at exec: `libggml-cpu.so.1: file too short`** — the patched build was actively relinking the shared libs the server loads. Diagnosis: run3+run4 = build-tree/library contention class (run1/run2 graph-on starts succeeded with build idle); NOT a proven graph-capture bug. Clean re-run pending build completion (GGML_ROUTER_FUSED=0 exported for the re-run so the arm isolates the graph variable against the pre-patch runs 1-3) |
| run5 (chain S3, patched build #4/#5, **fused pinned OFF both arms** via GGML_ROUTER_FUSED=0) | 04:50:26-04:54:21 (off), 04:54:21-04:58:06 (on) | 19.3/16.4, 14.5/13.7 — CONTENDED | env checks ✓ (off: unset, on: =1 via /proc environ). **determinism rc=1 BOTH arms** (off: run0 sha 959120f5 diverges at token 10 — 10679 vs 495; runs 1,2 = 201b79a0; on: 3 distinct shas 201b79a0/91c8e9ad/37eee496, run0 = the off arm's stable sha). smoke PASS both (148 chars, usage identical 32/5/37). mtp-sample PASS both — **acceptance IDENTICAL 0.655 (144/220), mean len 2.31** (= 12-08 record); t/s off 9.56 vs on 8.36 (**-12.6% — contended single sample, OPPOSITE sign to the quiet bench +10.2-15.5%; flagged, not verdict-grade**). cross-arm compare: first divergence token 10 (same family as within-arm) |

**Determinism finding (control arm, graphs OFF)**: greedy 3×64 on the 4KB
fixture prompt diverges at token index ~9 (prefix tokens 0-8 identical:
2005, 3710, 628, 381, 279, 7063, 314, 421, 749; then run-2 branch). Reproduced
across run2 + run3 with different divergence continuations (fp-noise class),
with warmup lead, MTP on, temp0/seed1234. The 2026-12-08 engine-slice
determinism PASS (17:15Z, quiet window, unknown shorter prompt) does not
contradict: the divergence is protocol/window-dependent and lives in the
PRE-EXISTING serving path (control arm!) — MTP-class (draft/verify batch-shape
churn × near-tie logits; cf. results/2026-12-08-mtp-attribution bimodality
records). Isolation test (MTP off, graphs on/off): chain S4 (04:58-05:03Z) — determinism diverged on BOTH graph arms (off: 3 distinct shas; on: 2; cross-arm first divergence token 10 — same family); records: host `~/arc-infer-engine-slice/mtpoff_det_{off,on}/`.

Cross-arm token comparison: run3's arm-on was lost (startup failure); run5 (chain S3): off-vs-on first divergence at token 10 — the identical family as the within-arm divergence (window-class noise; both arms also diverge among themselves).

**Determinism verdict (consolidated, 05:1xZ)**: the token-10 divergence is
**window-class fp noise in the serving path** — evidence: (a) 12-08 quiet-
window records PASS (incl. MTP-off: results/2026-12-08-engine-slice/raw/
mtp_off_20261208T172036Z.json status PASS); (b) tonight's contended window
diverges on EVERY arm tested — graphs off/on × MTP on/off (runs 2/3/5 + S4
MTP-off isolation 04:58-05:03Z: off-arm 3 distinct shas, on-arm 2, cross-arm
first divergence token 10 — identical family); (c) PRE-PATCH runs 2/3 control
arm diverged → not the fused op, not graph capture. Near-tie at token 10
flips under contention-driven fp perturbations (cf. the MTP-attribution
bimodality class). **Graph-neutrality under contention: supported** (identical
divergence family both arms). **Quiet-window graphs-on determinism: UNTESTED**
→ deferred re-run gates the default flip.

smoke: PASS both arms (148 chars, identical usage 32/5/37; stream 32 deltas).
mtp-sample: PASS both arms; acceptance identical to the 12-08 record
(0.655 = 144/220, mean len 2.31) in runs 1 AND 5 (both arms; pre-patch AND patched binaries — acceptance stable across the patch); run3 arm-on: no records (startup failure).

### A.ii VAL-APEX tg128 A/B (quant-tier generalization) — **DEFERRED (gate aborted)**

Chain S7, 05:12:24-05:26:46Z, window CONTENDED throughout (probes
12.7-18.0 s). Driver `scripts/val_ab_graph.sh` (A-B-A, -r 1/arm, invocation
per pathology-investigation prod_runs.sh:7):

| arm | tg128 t/s | probe pre/post (s) |
|---|---|---|
| ctrl-1 (graph=0) | 0.76 | 18.0/15.2 |
| graph-1 (graph=1) | 0.83 | 15.0/12.7 |
| ctrl-2 (graph=0) | 0.90 | 12.9/14.3 |

**Abort gate fired**: controls 0.76/0.90 t/s ≪ 15 t/s → numbers NOT
comparable (the script's own gate). A-B-A control drift 0.76→0.90 (+18%)
swamps any graph effect; graph arm sits between the controls. Cosmetic
script note: the gate-check's grep expects `tg128 <num>` but llama-bench
prints `tg128 | num ± …` → the `MISSING ctrl*.log` lines in s7-val.log are
that regex miss; the ARM lines carry the real numbers.

Cause hypothesis (stamped, not proven): VAL-APEX ~24.9 GiB > B50 VRAM
17.1 GiB → tail lives in host RAM (9.1 GiB guest); with the concurrent HF
download's pressure the decode thrashes CPU↔GPU at ~1 t/s (the 12-08 VAL-era
runs predate the download pressure).

Verdict: quant-tier generalization of the +10.2-15.5% graph evidence is
**untested — deferred** to a quiet-window re-run with free host RAM
(repro: scripts/val_ab_graph.sh). Recorded, not guessed.

### A.iii Wiring + process notes

- `scripts/engine_slice.sh`: SLICE_GRAPH=1 → exports GGML_SYCL_ENABLE_GRAPH=1
  (commit 6f69271); stamp carries graph=<0|1>; default OFF (flip is an
  evidence-gated decision → recommendation in §A.iv).
- Docs: docs/ENGINE-SLICE.md §4.1 (evidence + caveats).
- Operator-error log (honesty): run2's arm-on records were moved by an
  archive/relaunch race mid-campaign (harness writes failed: emit() does not
  mkdir); run3 = the clean canonical MTP-on campaign. Run3' launch briefly
  collided with a stray survivor (port 8100) — resolved by explicit-PID kills;
  no data from the collided window is used.
- Default-flip recommendation (provisional 05:1xZ; finalize after S5-S8):
  **KEEP DEFAULT OFF**. Bench path: 12-08 quiet A-B-A +10.2-15.5% supports
  flipping for llama-bench campaigns. Serving path: tonight's contended
  single sample is -12.6% (opposite sign), determinism is window-class-noisy
  on both arms, and quiet-window graphs-on serving validation is still
  missing → flip gated on a quiet-window re-run (determinism + tg128-style
  serving A/B) + the fused-op E2E/perf verdicts (S5/S8).

## STEP B — production fused router op (GGML_OP_ROUTER_FUSED)

### B.0 Design (citations)

- Precedent map (dsv4_hc, verified file:line this session): ggml.h:414-417 op
  enum + :2552-2580 ctor decls; ggml.c:1099-1101 name table, :1216-1218 desc/
  symbol table, :6734-6786 ctor; ggml-backend-meta.cpp:1192 case; CPU:
  ggml-cpu.c:2254 dispatch/:2446 n_tasks, ops.cpp:11695+ impl, ops.h:109
  decls, ggml-cpu.cpp:425+ supports_op; SYCL: dsv4-hc.{hpp,cpp}:199+ op
  entries, ggml-sycl.cpp:6173-6180 dispatch/:7660+ supports; llama:
  llama-cparams.h:43-48 flags, llama-graph.h:51-58 LLM_FUSED_OP enum +
  :1005-1080 fused-node machinery, llama-context.cpp:139-165 probes/:309-316
  defaults/:643-720 resolve_fused_ops, qwen4exp.cpp:398-403 gated emission.
- New op: GGML_OP_ROUTER_FUSED — x [2048,1] f32, w [2048,256] f32 (MUL_MAT
  layout), ids i32 [8,1] written IN-PLACE (producer-less leaf; scheduler
  pass-4 "4.cur" ggml-backend.cpp:1704-1719 assigns it to the op's backend),
  dst = weights f32 [8,1] → reshape_3d (free view op, ggml_is_view_op
  ggml-backend.cpp:1168) to the [1,8,T] shape the expert MUL consumes.
- Math = lab prototype fused_1wg arm (router_fusion.cpp:277-365, arithmetic
  order preserved: 4-chain ILP accum, ascending reduce, tree softmax,
  rank-based top-8 value-DESC/index-ASC, thread-0 clamp-path norm) — single
  1024-thread workgroup, one launch. Golden = kernel-lab router_ref.h
  chain_ref (double-accum) — the CPU backend impl is a bit-exact port of it
  (one golden, shared).
- Emission: build_moe_ffn contract gate (softmax gating, no biases, no groups,
  clamp-path norm eps<=0, f32 contiguous, T==1 decode, N=256/topk=8, il>=0,
  no bench random routing, cparams.fused_router) + resolve_fused_ops probe
  (auto_ftkm pattern) + env override GGML_ROUTER_FUSED=0 for A/B. CPU
  fallback = unchanged eager chain; other backends decline (supports_op
  default) → CPU placement or probe-disable (dsv4_hc precedent: metal lacks
  dsv4_hc and the tree works).
- v1 scope exclusions (documented follow-ups): shexp gate row (stays eager:
  MUL_MAT+SIGMOID+MUL ~103 µs/layer), fused_2k 2-launch upgrade (31.35 µs lab
  vs fused_1wg 59.90 µs — needs scratch-buffer leaf), T>1 generalization,
  indexer-path CPU splits (the REAL split source per A.0).

### B.i Patch series + host tree state

- Series: `engine-patches/0001..0004-*.patch` (+ README.md + test_router_fused.cpp)
- Base 0570c9701; host branch `engine-op-router-fused`; commits:
  `8d3d0c5e7` (ggml core) / `83004e1e0` (ggml-cpu ref) / `70af6d8f0`
  (ggml-sycl kernel) / `55bee63c5` (llama emission, amended from a553976b1 at
  03:05Z — n_expert_used() call fix, see build failure #2 below); format-patch
  regenerated from the host commits into engine-patches/ (00:2xZ, re-scp'd 03:05Z).
- **Series is 5 commits**: `c0589dc8c` ggml-cpu serial-guard fix (04:3xZ,
  S1 finding §B.ii-3 — production-relevant: the CPU fallback path
  would have aborted too).
- git status BEFORE (23:59:04Z): master @ 0570c9701, ` M ggml-sycl.cpp`
  (optime +72 WIP), `?? out.txt` (user's — untouched). Optime WIP preserved:
  `git stash` ("GGML_SYCL_OPTIME instrumentation (pre-engine-op; preserved
  also as arc-infer results/2026-12-08-tier-envelope/.../optime.diff)" —
  stash@{0} verified 2026-12-09T00:1xZ).
- git status AFTER (post-commit, 2026-12-09T00:2xZ): only `?? out.txt`
  (user's file, untouched) — patch content fully committed on the branch.
- Build fix during apply: ggml.c static asserts GGML_OP_COUNT 101→102 (two
  sites, :1124/:1242) — the tree pins the op count; first build failed on it
  (RC=2, build log kept), fixed in 0001 + relaunched.
- Build graph check: ggml-sycl/CMakeLists.txt uses `file(GLOB *.cpp)` at
  configure time; verified router-fused.cpp IS in the graph (build.make: 13
  references; compile_commands.json: 3 entries) — no re-configure needed.
- Build failure #2 + fix (03:01-03:05Z): build #2 (relaunch after the assert fix)
  ran clean through the whole ggml side (incl. router-fused.cpp.o @01:15Z) then
  failed RC=2 at llama-context.cpp:332 — `hparams.n_expert_used > 0` but the
  pinned tree declares `uint32_t n_expert_used(uint32_t il = 0) const` at
  llama-hparams.h:505 (member FUNCTION; tree convention llama-graph.cpp:1779
  calls it). One-line fix → commit amended (a553976b1→55bee63c5) → series
  regenerated + re-copied → build #3 relaunched 03:05Z (incremental; old log
  kept as build-engine-op-run1-failed.log). Chain gate worked as designed
  (aborted on RC=2, relaunched, waiting for the new done file).
- Build #3: in progress (cmake --build build-sycl -j3, icpx; log
  build-engine-op.log; prior phases 0 errors). Interim milestone
  2026-12-09T02:38Z: **router-fused.cpp.o compiled clean** (01:15Z, 147 KB)
  and ggml-sycl.cpp.o fresh (00:17Z); template-instances 41/46 rebuilt;
  fattn wave nearly done. dmesg 02:21Z shows only a benign QEMU console
  vblank-timeout WARNING (drm_fb_helper_damage_work under load — not a
  compute fault; xe clean). **Build ETA is the serialization point for
  ALL remaining GPU validation** — the server binaries load from the same
  build tree being written (run3/run4 arm-on failures, §A.iii). Build
  completion: **#4 RC=0 @~04:13Z** — build #3 (full targets) reached 76%
  @04:05Z 0-errors then was KILLED and relaunched narrowed (#4:
  `--target llama-bench llama-server llama-perplexity` — test binaries
  not needed by any stage; saved ~30-60 min) → RC=0 ~04:13Z; build #5
  (`--target ggml-cpu`, guard fix c0589dc8c) RC=0 ~04:35Z. #3's log not
  preserved (progress-only); #4 log = build-engine-op.log, #5 =
  build-ggml-cpu-fix.log. Chain-gate validated twice (aborted on RC=2;
  aborted on S1 test failure) exactly as designed.

### B.ii Op-level correctness (test_router_fused)

**PASS — correctness milestone** (manual S1-equivalent, host, ~04:39Z,
window CONTENDED — correctness unaffected; builds #4+#5 RC=0):

| mode | instances | ids mismatches | weights vs golden max_abs | tol | verdict |
|---|---|---|---|---|---|
| SYCL (sched SYCL+CPU, op on SYCL0) | 40 | **0** | **1.490e-07** | 1e-5 | **PASS** |
| CPU-only (sched CPU) | 40 | **0** | **1.490e-08** | 2e-6 | **PASS** |

Production shapes (K=2048, N=256, topk=8, T=1) × 40 rotating instances
(seed 1234, W~N(0,0.02), x~N(0,1) — lab data generation mirrored); ids EXACT
both backends; producer-less-leaf in-place-ids mechanism verified under the
real scheduler (poison 0x5A → op-written ids correct on readback); USM
device-buffer I/O via ggml_backend_tensor_set/get.

**S1 debugging journey — 3 defects found by the first scheduler-run of this
design (2 test-harness fixes, 1 production patch fix):**

1. **Test: `no_alloc=false` ctx** → scheduler pass-1 ("assign backends to ops
   with pre-allocated inputs", ggml-backend.cpp:1518) treated arena data as
   pre-allocated; leaf `buffer` stayed NULL → SYCL compute fault at
   ggml_sycl_compute_forward+0x44 (`mov 0x70(%rax)` on NULL — objdump +
   addr2line confirmed; GGML_SYCL_DEBUG pinpointed `dst=node_0,
   op=ROUTER_FUSED`). Fix: `no_alloc=true` (the production pattern).
2. **Test: raw memcpy/->data I/O** → ggml-sycl allocates `usm::alloc::device`
   buffers — host-INVISIBLE (ggml_sycl_malloc_device) → wild libc write fault
   @0xffffffffff402000. Fix: backend tensor_set/get API. (The lab prototype
   never hit this: direct kernel launches, no scheduler/buffers.)
3. **PATCH fix c0589dc8c (production-relevant): CPU impl asserted
   `ith==0&&nth==1`** — but the CPU threadpool passes GRAPH-level `nth`
   (tp->n_graph) to EVERY node (ggml-cpu.c compute loop builds params once
   per pool thread; per-node n_tasks is work-size planning only). All 4
   threads hit GGML_ASSERT (×4 messages — the tell). Fix = tree-convention
   serial guard `if (params->ith != 0) return;` (cf. sum_rows_f32:1496).
   Without it the CPU FALLBACK would abort in production too.

**Test redesign (finding 4 — in-tree pass fragility; recorded, NOT fixed —
out of scope):** the hybrid graph (fused op + eager tail chain in one split)
crashed the in-tree topk-moe fusion pass — NULL-deref inside
`ggml_sycl_fuse_topk_moe` (fault@0x50, addr2line-confirmed): the pass's
detection expects the FULL production tail incl. the trailing RESHAPE; the
test chain truncated at DIV. Production is safe both ways (fused emission
removes the chain; no-emission graphs always carry the full tail — 12-08 +
tonight's baseline censuses). The hybrid shape ALSO corrupted the CPU-mode
heap (double free after ~27 instances — suspected ggml_cpu_try_fuse_ops
traversal on the same shape). Test now runs fused-op-ONLY graphs (golden ≡
production semantics by construction — router_ref.h cites production
file:line); the eager production path stays covered E2E by S5 (op ON vs OFF
at server level). **Follow-ups:** harden topk-moe detection against
truncated/nonstandard tails; ops.cpp's "Bit-exact mirror" comment is now
known-overclaim (finding 5).

5. **FMA contraction vs bit-exactness**: the CPU impl is a line-by-line
   transcription of router_ref.h (verified diff-free this session: GEMV
   double-accum, softmax_ref double-round path, topk_ref tie-break, norm
   clamp path all identical) yet drifts ~1e-8 vs the g++-compiled golden —
   the icx -O3 lib build contracts the double-accum GEMV to FMA; the g++ -O2
   baseline test TU (no -march → no FMA) does not. Cross-toolchain
   bit-exactness is unachievable for this arithmetic; gates are tolerance-
   based (CPU 2e-6 / SYCL 1e-5; measured 1.49e-8 / 1.49e-7, ids exact).
   README "bit-exact" claim corrected accordingly.

### B.iii E2E correctness (fused on/off) — **PASS** with window-class caveat

Chain S5+S6, 05:03-05:12Z, window CONTENDED (probes 13-17 s):

- **S5 fused_det_ab** (MTP off, graphs off, warmup lead, fixture prompt,
  temp0/seed1234): both arms serve + generate clean (no crash/hang/fault);
  env verified via /proc/<pid>/environ (fused0: =0, fused1: =1).
  Determinism rc=1 on BOTH arms (fused0: 2 distinct shas; fused1: 3 — the
  same token-10 window-class family as §A.i/S4: every arm tested tonight
  diverges there; not an op effect). Cross-arm compare: first divergence
  token 10 (= the within-arm family point; fused-vs-eager ulp differences
  sit below tonight's contention noise floor).
- **Emission-state note**: server.log carries no "router" lines in either
  arm (resolve/emission logging below info level) — op emission is
  confirmed by the S9 census node counts (ROUTER_FUSED expected 40/dump on
  the fused1 arm), not by log lines.
- **S6 PPL** (llama-perplexity, fused ON = production default; invocation
  matches the 12-08 reference stamp exactly: ctx=512 batch=512 chunks=2
  ngl=99 fa=off, fixture default): **PPL 1.1037 vs reference 1.1030 →
  rel_delta 0.00063 (tol 0.02) PASS**; per-chunk worst rel delta 0.0008
  (chunk 1) PASS. The fused router preserves production model behaviour
  end-to-end. Harness auto-stamped the patched tree (describe
  b12992-6-gc0589dc8c) — provenance clean.

### B.iv Perf A/B + call-count census

Baseline (pre-patch, `raw/scheddbg_n4.log` + `scripts/count_router_census.py`,
method in §A.0): **280 chain nodes/decode-dump** (gemv 40 + softmax 40 +
argsort 40 + tail_moe 160) + 40 shexp GEMV + 40 shexp SIGMOID (v1 keeps
both) + 10 indexer TOP_K_MASK (decode only). Doc-prediction mapping (§6-B
"285→81 calls/tok"): the doc's 285.2 is an optime-CSV-based role roll-up
(`agg_UD.csv`: the `router` group = 80.62 calls/tok = the two GEMVs only —
40.3125×2 @ 334.0/103.0 µs med; the softmax/tail/glue rows land in the "-"
bucket) and counts **kernel calls**, while the sched census counts **graph
nodes** — different units; both reported, neither converted. Expected
post-patch (fused_1wg v1): ROUTER_FUSED=40/dump replacing the 280 chain
nodes (the topk-moe pass then finds nothing left to consume); shexp
GEMV+SIGMOID, glue and the indexer path unchanged (documented v1 exclusions).
Post-patch census (S9, `GGML_SCHED_DEBUG=2` + llama-bench `-v`,
`count_router_census.py`; raw/s9-census-fused{0,1}.log):

| per decode-dump | baseline (scheddbg_n4) | fused0 (op disabled) | fused1 (op ON) |
|---|---|---|---|
| chain nodes (gemv+softmax+argsort+tail) | 280 | 280 | **0** |
| ROUTER_FUSED | 0 | 0 | **40** |
| nodes_total (decode) | 3204 | 3204 | **2964** (net −240 = 280−40 ✓) |
| gemv_shexp / topk_mask (indexer) | 40 / 10 | 40 / 10 | 40 / 10 (unchanged ✓) |

- **Emission VERIFIED**: 40 ROUTER_FUSED nodes/dump (1/trunk layer), chain
  fully replaced. fused1 arm = 8/10 graph dumps fused; 2 dumps (3424-node
  shape) keep the eager chain — the T==1/contract gate holds non-decode
  shapes eager BY DESIGN (never break what the gate doesn't cover).
- **Safety VERIFIED**: fused0 arm census == pre-patch baseline exactly (all
  9 dumps, every count) — disabling the op changes nothing.
- Doc mapping (§6-B "285→81"): doc units = optime KERNEL calls (fused_2k =
  2 launches/layer → 80.6); v1 = fused_1wg (1 launch/layer → the doc's own
  40.3 floor, §4.1); graph-node level measured here: 280→40/decode-dump (7×
  reduction). Kernel-call-level confirmation needs the optime instrumentation
  (stashed WIP — out of scope v1, follow-up).

**Perf (S8, `fused_perf_ab.sh`, UD tg128 A-B-A, REPS=1/arm; window
CONTENDED — probes 13.1-19.2 s; the download's verify stage was reading
125 GB concurrently):**

| arm | tg128 t/s | probe pre/post (s) |
|---|---|---|
| fused0-1 | 6.80 | 13.9/14.7 |
| fused1-1 | **7.73** | 14.2/13.7 |
| fused0-2 | 5.52 | 13.1/19.2 |

Abort gate fired (control 6.80 ≪ 15 t/s; UD itself runs 5× under its quiet
32-37 t/s baseline — host I/O pressure). Control drift −18.8% (6.80→5.52)
exceeds the +13.7% fused effect → **direction positive, NOT verdict-grade**.
Verdict: **PERF PENDING quiet-window re-run** (repro: scripts/fused_perf_ab.sh);
the design prediction (router-role serialized 27.5→1.3 ms/tok, §4.1) awaits
clean measurement and is NOT claimed here.

## Contradictions / corrections summary

1. KERNEL-FUSION.md §1.3 mechanism ("CPU backend splits") — REFUTED for the
   router chain (A.0): chain is SYCL0-assigned; invisibility = topk-moe
   fusion pass consumption; real CPU splits = indexer TOP_K_MASK path.
2. MTP-on serving determinism does NOT hold under the fixture-prompt
   protocol in contended windows — control arm included (A.i) — pre-existing
   MTP-class issue, not graph-related; warmup lead alone does not fix it;
   MTP-off isolation (S4): determinism diverged on BOTH graph arms under contention — window-class, not MTP-specific, not graph-specific (§A.i verdict).
3. (process) topk-moe fusion (#25217) existing in-tree was NOT reflected in
   KERNEL-FUSION.md §2 Option-2 framing ("no existing pass") — partially
   stale: a tail-only pass exists (no GEMV absorption, detection order
   requires the SOFT_MAX start); the new op supersedes it for qwen4 emission.
4. **NEW finding (S1, §B.ii): the in-tree topk-moe fusion pass is NULL-fragile
   on truncated tail chains** (`ggml_sycl_fuse_topk_moe` fault@0x50) —
   production graphs always carry the full tail so it never fires there, but
   future graph shapes near the pattern should be treated as pass hazards.
   Follow-up, not fixed (scope).
5. **Claim correction (own, §B.ii-5): "bit-exact CPU mirror of the golden" is
   unachievable across toolchains** (FMA contraction: icx -O3 lib vs g++ -O2
   test TU); gates are tolerance-based with measured ulp-level drift
   (1.49e-8 CPU / 1.49e-7 SYCL, ids exact).
6. **Tree contract learned (S1, §B.ii-3): CPU compute params carry
   graph-level nth** — per-node n_tasks is planning-only; serial ops guard
   `ith != 0` (sum_rows_f32:1496 convention). The patch's original assert
   violated this (fixed c0589dc8c).

## Validation chain (post-build, autonomous)

`scripts/verify_chain.sh` (deployed `~/arc-infer-engine-op/verify_chain.sh`,
launched detached **2026-12-09T00:20:20Z** host clock, log
`~/arc-infer-engine-op/verify-chain.log`) waits for `build-engine-op.done`
(RC=0 gate; 3h cap → **6h after 01:40:46Z relaunch** — build ETA measured
~05:30Z under ggml.h-dirty full SYCL recompile at ~0.65 .o/min with the
user download still running; first instance's log kept as
`verify-chain-run1-cap3h.log`, killed pre-stage = no side effects), then
runs stages: **S1** op-level test (GATE — abort
chain on failure) · **S2** fused-on+graph-on smoke (graph-capture × fused-op
compat) · **S3** run5 graph campaign (both arms, `GGML_ROUTER_FUSED=0`
exported so the arm isolates the graph variable vs pre-patch runs 1-3) ·
**S4** MTP-off determinism isolation (`mtp_off_det_ab.sh`) · **S5** fused
det A/B (`fused_det_ab.sh`, MTP off + graphs off) · **S6** PPL fused-on vs
the 12-08 reference (`records/ppl_sycl.json`, tol 0.02; invocation matches
the reference stamp: ctx=512 batch=512 chunks=2 ngl=99 fa=off) · **S7** VAL
A/B (`val_ab_graph.sh`) · **S8** UD tg128 fused A-B-A (`fused_perf_ab.sh`) ·
**S9** census fused0 vs fused1 (`GGML_SCHED_DEBUG=2`, llama-bench `-v`
trigger per §A.0). Stage logs: `~/arc-infer-engine-op/verify-logs/s{1..9}-*.log`.
Repo and host clocks verified consistent at launch (raw/ file mtimes 16:20
PST = 00:20Z host = chain launch stamp).

Chain instance history: run1 (00:20:20Z, killed pre-stage at 01:40Z when
the build ETA passed its 3h cap → cap raised to 6h; log
verify-chain-run1-cap3h.log) → run2 (01:40:46Z; aborted at the BUILD
gate on build #2's RC=2; log verify-chain-run2-s1fail.log) → S1 run
MANUALLY 04:2x-04:39Z (found+fixed the 3 §B.ii defects) → run3
(04:40:34Z, log verify-chain.log): detected the RC=0 build, S1 gate
green, stages S2-S9 proceeding autonomously.

## Reproduction

All commands on the host (ubuntuai@gpu-host) unless marked; oneAPI
setvars sourced with the `set +u/-u` guard for anything touching SYCL.

```sh
# §A.0 placement census (pre-patch baseline; trigger discovery: llama-bench
# nulls the ggml log callback unless -v — that was the earlier "no output")
cd ~/llama.cpp_mainline && set +u && source /opt/intel/oneapi/setvars.sh && set -u
GGML_SCHED_DEBUG=2 build-sycl/bin/llama-bench -v \
  -m ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
  -r 1 -ngl 99 -fa 1 -p 0 -n 4 > /tmp/scheddbg_n4.log 2>&1   # → raw/scheddbg_n4.log
python3 scripts/count_router_census.py <log>                   # repo-side

# Step A serving campaigns (runs 1-5): drivers under ~/arc-infer-engine-op/
#   ARM_LIST=on GGML_ROUTER_FUSED=0 bash ab_graph_serve.sh   # single-arm retry
#   bash mtp_off_det_ab.sh      # MTP-off determinism isolation (graphs off/on)
#   bash val_ab_graph.sh         # VAL-APEX tg128 gated A-B-A
# Step B (chain stages S1-S9): bash verify_chain.sh          # waits build, gates S1
#   S1: g++ -O2 -std=c++17 -I ~/llama.cpp_mainline/ggml/include -I kernel-lab-src \
#       test_router_fused.cpp -o test_router_fused -L build-sycl/bin \
#       -lggml -lggml-base -lggml-cpu -lggml-sycl -Wl,-rpath,$PWD/build-sycl/bin
#       ./test_router_fused && ./test_router_fused --cpu-only
#   S8: bash fused_perf_ab.sh    # UD tg128 A-B-A fused 0/1/0, probe-gated
#   S9: GGML_SCHED_DEBUG=2 GGML_ROUTER_FUSED=0|1 llama-bench -v ... -n 4

# Host patch tree state (before/after in §B.i)
git -C ~/llama.cpp_mainline status --short && git -C ~/llama.cpp_mainline stash list
git -C ~/llama.cpp_mainline log --oneline -5   # branch engine-op-router-fused

# Build (exact config): cmake --build ~/llama.cpp_mainline/build-sycl -j3
#   (Release cache from 12-08: icpx/icx, GGML_SYCL=ON GGML_CPU=ON GGML_SYCL_GRAPH=ON,
#    ccache; log: ~/arc-infer-engine-op/build-engine-op.log, RC file: .done)
```

Repo-side analysis: `scripts/count_router_census.py` (decode-dump router-role
node counts); campaign/chain logs pulled to `raw/` at session end.

## Raw files

Repo `raw/` (this dir):
- `scheddbg_n4.log` — pre-patch §A.0 placement census baseline (5.2 MB)
- `ab_graph_serve.log`, `ab_graph_serve_run1.log`, `_run2.log`,
  `_run3-aborted.log`, `_run4.log` — campaign driver logs (runs 1-4)
- `s9-census-fused0.log` / `s9-census-fused1.log` — S9 census logs
  (5.2 / 5.5 MB; §B.iv tables derive from these)

Host-side (retained on the B50 host, paths stamped):
- `~/arc-infer-engine-op/verify-chain*.log` (run1-cap3h / run2-s1fail / run3)
  + `verify-logs/s{1..9}-*.log` (all stage logs incl. s1 test outputs,
  s3 campaign, s4/s5 determinism driver logs, s6 PPL raw, s7 VAL, s8 perf)
- `~/arc-infer-engine-op/build-engine-op*.log` + `.done` (builds #2-#5)
- `~/arc-infer-engine-slice/`: `ab_graph_off_run{1,2,3}/`,
  `ab_graph_on_run{1,2}/`, `ab_graph_on_run3_segfault/`,
  `ab_graph_on_run4_loadfail/`, `ab_graph_off/`+`ab_graph_on/` (run5),
  `mtpoff_det_{off,on}/` (S4), `fuseddet_fused{0,1}/` (S5),
  `fusedgraph_smoke/` (S2), `fusedppl/` (S6), `val_ab_graph/` (S7),
  `fused_perf/` (S8), `records/` (12-08 reference records)
- Host tree: `~/llama.cpp_mainline` branch `engine-op-router-fused`
  (5 commits) + stash@{0} optime WIP + user's untracked `out.txt` untouched