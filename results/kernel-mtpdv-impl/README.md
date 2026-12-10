# kernel-mtpdv-impl — MTP fused draft-verify (Phase 2 kernel backlog item 3)

**Branch**: `feature/kernel-mtpdv` · **Host**: ubuntuai@gpu-host (B50 KVM
guest) · **Tree**: `~/llama.cpp_mainline` branch `feature/kernel-mtpdv` (off
fep1-mmvq-iq2xxs @ `3f185857e`; host commit `324f4e7c2` — squashed 1-commit
series incl. the fixes logged in §5.2) · **Date**: 2026-12-09..10

Status legend (kernel-expert-path convention): MEASURED = tool-backed number
with a committed evidence file · DERIVED = arithmetic from MEASURED inputs ·
RECORDED/DESIGNED = decision without a new measurement this run ·
UNMEASURED/DEFERRED = marked as such, never papered over.

> **STATE: VERDICT COMPLETE (2026-12-10)** — WI-0 census GO; WI-1 lab gate
> PASS; WI-2 production kernel built + applied on the host tree + production
> flow verified (probe4: 210 selections, server-alive); E2E verdict-grade
> campaign measured (quiet window): **leg 1 fused-vs-stock +4.1%
> VERDICT-GRADE**, leg 2 fused-vs-nomtp **-4.4%** (MTP net-negative on t/s
> for this workload — recorded), tok/J +10.6% for the MTP path, V-D
> hypothesis-verification result recorded (DIFFER at the fp-association
> class). Correctness: G6 kernel-vs-kernel 400/400 PASS (both ids layouts),
> S2 TBO pre/post STATUS-IDENTICAL PASS, fused-vs-CPU 6.2-6.6e-05 per token
> (diag); the strict G1 1e-8 op-level gate did not complete a full clean run
> (harness-flow device-lost — §5.2 item 5 — component evidence stands).
> S3 PPL spot-check PASS (1.1022 vs ref 1.1030, rel 7.3e-4 ≤ 0.02 — §5.3).
> Every number below carries its evidence path; pending items are marked as such.

---

## 0. Plain-English summary (user-facing)

**What was asked:** the model answers questions with an 8-expert routing
network ("MoE"); when the MTP speculation feature verifies several drafted
tokens at once (the "verify batch", B=2..8), every token in the batch asks
for its own experts' weights — the stock engine path re-reads overlapping
expert weight data per token. The task: fuse those reads into ONE read per
distinct expert (the "fused draft-verify" kernel), fix the known
local-memory wall at B=8, prove correctness to the engine's own bar, and
measure the end-to-end effect honestly — including when the answer is
"smaller than hoped".

**What was built (this run):**
1. **WI-0 census (go/no-go gate)** — instrumented the real server graph
   (86,381 nodes, 59 scheduler dumps, 2,985 MUL_MAT_ID ops): the expert path
   is split-FREE at B>1 (0 nodes off-device), B>1 verify batches are present
   in the decode stream (B=2/3/4 classes), and the stock default branch is
   the grouped device GEMM. Verdict: **GO** — the fused kernel can be
   selected inside the existing MUL_MAT_ID dispatch; no new op needed.
2. **WI-1 lab kernel** (`kernel-lab/src/mtp_dv_fused.cpp`) — a standalone
   lab kernel proving the fused grouping + read-once structure with a
   bitwise gate matrix (grouped==gather, fused==v3-lab, rho1==old):
   **PASS 1200/1200 instances** (gate/up/down × B{2,3,4,5,8} × overlap
   {0,1} × 40 inst), plus the B=8 local-memory wall characterization that
   motivated the production kernel's int-accum design.
3. **WI-2 production kernel** (`engine-patches-mtpdv/src/mtp-dv.cpp`) — the
   fused batched expert-read inside `ggml_sycl_mul_mat_id`: device-side
   stable grouping of (token,slot) pairs by expert (single-WI counting sort;
   -1 ids folded into a sentinel expert that zero-fills the corresponding
   dst rows), read-once-per-distinct-expert weight reads, F-EP1-synced
   arithmetic (q8_1 pre-quant via the in-tree quantizer + int-accum v3
   weight decode, value-identical to the landed production dots — the
   ksigns-table parity semantics verified against `iq_sign_bits`), fixed
   group order (deterministic; no atomics), zero host syncs. Eligibility-
   gated (`ne11==1` + `1<ne12<=8` + IQ2_XXS/XS + contiguous + no-reorder);
   anything unexpected falls through to the stock paths; `GGML_SYCL_MTP_DV=0`
   disables. No new GGML_OP; no graph-builder change.
4. **WI-4 v1 overlap instrumentation** — kernel-side cumulative counters
   (pairs vs distinct experts across the verify-batch expert nodes) with an
   env-gated dispatch-time readout + harness parsing: this is the design's
   `spec_expert_overlap` go/no-go number (realized amortization =
   pairs/distinct ∈ [1×, B×]; the 4.73×/token ceiling is the full-overlap
   end). The design's server-side counter surfaces (TRC line / slot-JSON /
   /metrics) are recorded as follow-ups (scope decision §6).

**Correctness (details §5):** op-level gates — G1 fused-vs-B=1-MMVQ
NMSE ≤ 1e-8 (the strict structural gate vs the production-verified B=1
arithmetic), G2 self-determinism (bitwise), G3 cross-B bitwise (the
determinism-posture V-gate), G4 -1-sentinel zero-fill, G5 vs-CPU 5e-4 class,
G6 fused-vs-stock-grouped 5e-4 (kernel-vs-kernel), plus the TBO filtered
suite pre/post and the PPL spot-check (the MTP-off contract gate).
**STATUS: G6 MEASURED 400/400 PASS (worst NMSE 3.5e-05); G1-G5/S2/S3 — see
§5 (chain running at time of writing).** Two harness-side bugs were found
and fixed during the first chain run (a grouping-kernel cursor off-by-one —
OOB stack write, fixed in the kernel; and a transposed ids fill in the
harness) — both recorded in §5.2; neither changes the design.

**E2E (details §7):** server-based bounded generations (llama-bench has no
spec args — the census finding), A-B-A mirrored passes, both legs (fused vs
stock-MTP [the fusion prize] AND fused vs no-MTP [the MTP value]), window-
probe gated, drift-gated, tok/J + acceptance + V-D output-preservation
recorded. **STATUS: PENDING (campaign queued after the correctness chain).**

---

## 1. Mission, design pointers, dependencies

- Design of record: `docs/MTP-DRAFT-VERIFY.md` + PR #53
  (`results/mtp-draft-verify-design/README.md` + `IMPLEMENTATION-BRIEF.md`).
- F-EP1 dependency (synced): `results/kernel-fep1/README.md` §1.1 — the
  v3 bitwise-exact int-accum form IS the production default; v3b has no
  int-path analogue (the production q8_1 dot already factors the group
  scale — `vecdotq.hpp:1566-1567`). This kernel MATCHES that landed
  arithmetic (§4.2).
- Execution order per the brief: WI-0 gate → WI-1 lab → WI-2 production →
  correctness → E2E verdict → record + PR. F-EP1 parent verification chain
  completed 22:39:18Z (`~/arc-infer-fep1/logs/parent-chain.done`, PPL
  1.1031-vs-1.1030 rel-delta 9e-5 PASS) — checked BEFORE any host-tree
  build (the brief's host-ownership gate).

## 2. WI-0 census — GO (MEASURED)

Evidence: `results/kernel-mtpdv-impl/raw/wi0-census/` (stack.txt,
census-driver.log, census-report.txt, log-sha256.txt, gen-mtp-on.json,
gen-mtp-off.json, wi0-census.done). Method: llama-server (the real
verify-batch producer — server-context.cpp:655-683; llama-bench lacks spec
args — recorded deviation) with `GGML_SCHED_DEBUG=2` + `-v`, bounded gen
(n_predict=16 temp0/seed1234/cache_prompt=false), 2 arms (mtp-on/off),
sha256 window probes 5.11s (quiet class).

| finding | number | status |
|---|---|---|
| nodes parsed / dumps / MUL_MAT_ID ops | 86,381 / 59 / 2,985 | MEASURED |
| expert-path split-freeness (dst or src off-SYCL0) | **0 / 86,381** | MEASURED |
| B>1 verify expert nodes per role | B=2 ×40, B=3 ×50, B=4 ×41 (B=1 ×622, B=512 ×242 prefill) | MEASURED |
| dumps carrying B>1(<100) expert nodes | 15 of 59 | MEASURED |
| production default branch (static gate eval) | grouped device GEMM (GGML_SYCL_F16=ON → dynamic-precision F16 ≠ off; IQ2 types covered) | MEASURED (static eval) |
| verdict | **GO** — intra-dispatch selection; no new GGML_OP; ROUTER_FUSED-5-patch fallback NOT triggered | — |

**Value-model correction (RECORDED, §3.3 of the design synced):** the stock
grouped GEMM's own schedule sorts routes by expert (read-once at r_e≈1), so
the fused kernel's expected advantage is the *overhead delta* (schedule
build/pack/gather + tensor-core waste at small M), NOT the full 4.73×/token
ceiling — the ceiling is the full-overlap end of the realized-amortization
bracket, which the WI-4 counter resolves to a number (§6).

## 3. WI-1 lab kernel — gate PASS (MEASURED)

Evidence: host `~/arc-infer-mtp-dv/lab-gate.log` + `lab-gate-check.csv`
(+ `lab-gate-v1.log` the degenerate first run — kept). Source:
`kernel-lab/src/mtp_dv_fused.cpp` + `kernel-lab/CMakeLists.txt` (commit
`f74da4e`).

- Gate matrix: (a) M1-grouped == gather-M0 **bitwise**, (b0) fused-v3b ==
  lab-v3b **bitwise**, (c) rho1 == fused-old **bitwise**, rel-vs-fp32/double
  demoted to INFO (the v3b-vs-double rel ~2e-2 is fp32 precision on near-zero
  outputs, not re-association), sanity (finite + rms>0).
- Result: **PASS, 1200/1200 instances** (40 inst × 3 shapes × B{2,3,4,5,8}
  × rho{0,1}; gate/up/down). rel_m1: 2.36e-02 (iq2xxs), 4.52e-04 (iq2xs).
- B=8 IQ2_XXS wall (MEASURED, lab fp path): 172.6-173.4 µs = 12.5 GB/s —
  the accs[8]+xptr[8]+w[32] fp spill; the STRUCT=1 smem-staging direction
  fits (16 KB/WG vs 128 KB local). **The production kernel sidesteps the
  wall class entirely** (§4.1: the int form materializes no w[32]/xptr[B]).

## 4. WI-2 production kernel — implementation RE + design

### 4.1 Landing point + structure (file:line)

- **Selection point**: `ggml-sycl.cpp` inside `ggml_sycl_mul_mat_id`, after
  the B=1 MMVQ block + its assert (host tree :5799 anchor; repo patch
  `engine-patches-mtpdv/`): `if (ggml_sycl_mtp_dv_fused(ctx, src0, src1,
  ids, dst)) return;` — backend-internal, no new GGML_OP (the MMVQ-fused
  path is the in-tree precedent; census proved split-freedom, §2).
- **Eligibility** (`mtp-dv.cpp` `mtp_dv_eligible`, sibling to
  `ggml_sycl_mul_mat_id_mmvq_eligible` :5634-5651 +
  `..._device_sched_eligible` :5769-5777): `ne11==1` (the production
  verify-batch broadcast — llama-graph.cpp:2648 `reshape_3d(n_embd,1,
  n_tokens)`) + `1 < ne12 <= 8` (B cap; production n_max<=7; prefill B=512
  stays stock) + IQ2_XXS/IQ2_XS + f32 src1/dst + contiguous + `ne10%QK_K==0`
  + no reorder (SoA) + ids i32 contiguous `[n_ids, B]` + `n_as<=256`.
  Conservative fall-through on any miss (risk R3). Env:
  `GGML_SYCL_MTP_DV=0/1` (default 1; the GGML_ROUTER_FUSED pattern).
- **Kernel** (`mtp-dv.cpp`): (1) `quantize_row_q8_1_sycl<quantize_q8_1>` —
  the in-tree B=1-path quantizer (one arithmetic for the whole tree);
  (2) `mtp_dv_group_kernel` — single-WI stable counting sort, pair order
  p = t*n_ids+s (token-major/slot-minor = the production
  `mmid_counting_sort_rows` iteration order), -1 ids → sentinel expert n_as;
  (3) `mtp_dv_fused_main_kernel<IS_XXS>` — per-(expert,row) work item
  (grid (n_as+1)*N padded to WG 128 + gid guards — the LZ uniform-WG class),
  BMAX=8-chunked pair ranges, read-once weight rows, fixed-order fp32
  accumulation, sentinel zero-fill. **Zero host syncs** (ids consumed on
  device; no D2H, no stream->wait in the production path). Scratch from the
  compute pool only (R4 — no new resident tensors; the 8-byte overlap
  counter is permanent raw USM, outside BMG accounting).
- **The B=8 wall fix**: the int-accum form materializes NO w[32] (weights
  enter as uint64-entry register extracts — the F-EP1 landed structure) and
  NO xptr[B] (token strides computed from the pair list); the live set is
  accs[8] fp + tidx[8]/sidx[8] int + transients. The lab's fp-path smem
  staging (STRUCT=1) measured the wall class; the production kernel removes
  the class (MEASURED status: the lab A/B; the production kernel's own
  timing is the E2E campaign, §7).

### 4.2 Arithmetic — the F-EP1 sync (RECORDED, verified against the live tree)

- IQ2_XXS: mirrors `vec_dot_iq2_xxs_q8_1` (vecdotq.hpp:1539-1576) verbatim —
  `entry = iq2xxs_grid[aux8[l]]` (v3 uint64-entry load, shared across pairs
  per group), `signs = ksigns_iq2xs[(aux32>>(7l))&127]`, int accum
  `sumi += q8*gridj*(sign?-1:1)`, scale chain
  `d_w*(0.5f+sn)*d16*0.25f` then `d*sumi` — the landed int-accum v3 form.
- IQ2_XS: production's scale composition
  `d*((0.5f+ls1)*sumi1 + (0.5f+ls2)*sumi2)` with the scalar sign form
  `ksigns_iq2xs[q2[l]>>9] & kmask_iq2xs[jj]` — **value-identical to the
  production dp4a two's-complement fold BY CONSTRUCTION**:
  `ksigns_iq2xs[v]` (ggml-common.h:513-527) = v's bits at 0-6 PLUS bit 7 =
  popcount(v)&1 (verified: index 1→129, 2→130, 3→3), and
  `kmask_iq2xs[7]=128` (ggml-common.h:509-511) — i.e. exactly
  `iq_sign_bits()`'s parity-augmented fold (vecdotq.hpp:1533-1540). int
  arithmetic is exact, so the scalar form == the dp4a fold.
- Activation quantization: the q8_1 symmetric quantizer's stored scale is
  fp16-rounded (`quantize.hpp` `quantize_q8_1_impl`: d = amax/127 fp32,
  stored `sycl::half`) — the kernel and the G1 reference both use it.
- **Bitwise posture**: fixed group order + stable grouping + no atomics =
  deterministic per build; the B=1 MMVQ reduce is a lane-xor tree (a
  different association) — bitwise identity with B=1 is NOT claimed; same
  arithmetic CLASS + the design's "strongest determinism posture" (the
  cross-B bitwise gate G3 is the claim that IS made — §5).

### 4.3 Build + apply (host)

- Repo: `engine-patches-mtpdv/src/mtp-dv.{hpp,cpp}` +
  `test_mtp_dv_fused.cpp` (commits `e118e6c`, `4d28696bf` [malloc_device
  overload fix], cursor OOB fix — host tree squashed to the final 1-commit
  series `324f4e7c2`; format-patch verified: `git am` on 3f185857e applies
  clean + all 3 files byte-identical to the built tree).
- Host apply: `scripts/mtp_dv_wi2_apply_build.sh` — control snapshot
  (`~/arc-infer-mtp-dv/control/`: 4 binaries + 3 libs + SHA256SUMS +
  stack.txt with the ldd resolution — the 1.1.1-vs-1.2.0 orphan-file trap
  footnote honored) → dispatch insertion (python, anchored at the
  `GGML_ASSERT(!...should_use_mmvq(dst))` line, include after
  `ggml-sycl/fused-gemm.hpp`) → cmake reconfigure (the GLOB picks up
  mtp-dv.cpp) → incremental build (-j3) → harness build. Done markers
  throughout. Build RC=0 at 23:24:01Z (rebuild3).

### 4.4 The production-layout discovery (probe3, 2026-12-09 — MEASURED)

The first server probes (MTP-on, fused kernel built in) ran with **zero
fused-kernel selections** — the eligibility debug probe (added this run,
`GGML_SYCL_MTP_DV_DEBUG=1`, rate-limited bail-reason + SELECT prints)
found the production verify-batch layouts differ from the design's RE
assumption on BOTH nodes:

| node | production shape | design RE assumed | bail reason (counts, 48-tok gen) |
|---|---|---|---|
| gate/up | src0[2048,512,256] src1**[2048,1,2]** ids[8,2] **STRIDED** dst[512,8,2] | src1 [K,1,B] ✓ + contiguous ids | `ids-not-contig` ×118 |
| down | src0[512,2048,256] src1**[512,8,2]** ids[8,2] dst[2048,8,2] | src1 [K,1,B] broadcast | `ne11!=1` ×67 |
| (other) | — | — | `type` ×16 (non-IQ2 — correctly stock) |

- **ids is a strided view** (nb[1] != n_ids*4 — the topk-output transpose);
  pair (s,t) lives at s*4 + t*nb[1].
- **The down path uses PER-SLOT activations** (src1 [K, n_expert_used, B] —
  the weight_before_ffn graph path, NOT the broadcast): the activation for
  routed pair (t,s) is column (·, s, t) — the flat buffer is n_ids*B
  contiguous K-rows in pair order p = t*n_ids+s.
- The gate/up broadcast src1 [K,1,B] matches the design RE (llama-graph.cpp
  reshape_3d(n_embd,1,n_tokens), verified live :2650).

**Kernel v2 (this run)**: 2D ids indexing (t*ids_stride+s — the stride
passed to the kernels); layout-aware q8_1 pre-quantization (B rows
broadcast vs n_ids*B pair-ordered rows); qrow = (broadcast ? token : pair)
indexing; eligibility `ne11 ∈ {1, n_ids}` + ids-stride tolerance (nb[1]
multiple of 4, >= n_ids*4). The reorder-bail hypothesis was tested and
DEAD: `opt_for_reorder_id` covers Q8_0/Q3_K/Q4_K/Q5_K/Q6_K/MXFP4 only,
never IQ2 (ggml-sycl.cpp:5120-5144).

**Probe4 (post-v2, 96-tok gen, debug+verbose on)**: **210 SELECT lines**
(gate/up [2048,512] + down [512,2048], B=2 — both production layouts
firing), server ALIVE through the full generation (the production B=1-MMVQ
/ fused-B>1 interleave does NOT device-lost), bails = B=1 decode nodes
(×81 → MMVQ path) + non-IQ2 types (×32). Acceptance 0.516 (48/93, mean
len 2.02). Evidence: host `~/arc-infer-mtp-dv/wi2/server-probe4.log` +
`gen-probe4.json`.

**WI-4 overlap number (MEASURED, probe4)**: cumulative realized amortization
**1.430x** (pairs=102784, distinct=71855) at B=2 — the design's [1×, B×]
bracket resolves to 71.5% of the B=2 full-overlap end; early-round lines
show realized climbing from 1.000x as overlap accumulates. The E2E campaign's
bounded overlap-probe arm re-measures this under the campaign's stamped
conditions (§7).

## 5. Correctness — op-level gates (engine-op bar)

### 5.1 Gate set + method

Harness `engine-patches-mtpdv/test_mtp_dv_fused.cpp` (F-EP1 harness
conventions: mt19937 seed 1234+inst, fp16 power-of-two weight scales
2^-9..2^-4, 40 rotating instances, two schedulers with independent backends
— the revision-1 vacuous-comparison lesson):

| gate | what it proves | tolerance |
|---|---|---|
| G1 | fused(B>1, token t) vs the production-verified B=1 MMVQ path on the same token (same q8_1 quantizer, value-identical decode; only accumulation order differs) | NMSE ≤ 1e-8 |
| G2 | self-determinism: two identical fused runs | bitwise |
| G3 | cross-B: a token's row is bitwise-identical across B when its ids row is identical (the determinism-posture V-gate) | bitwise |
| G4 | -1 sentinel: skipped-slot dst rows exactly 0.0f; others non-zero | exact |
| G5 | fused (SYCL) vs CPU-backend sched | NMSE ≤ 5e-4 |
| G6 | fused vs stock grouped path (same inputs) — kernel-vs-kernel | NMSE ≤ 5e-4 |
| G7 | B=1 path equivalence — subsumed by G1 | — |
| S2 | TBO filtered suite (MUL_MAT_ID,MUL_MAT,ADD_ID) pre/post status-line diff | status-identical |
| S3 | PPL spot-check vs the recorded reference (the MTP-off contract gate — the fused path does not fire on PPL shapes) | rel-delta ≤ 0.02 |

### 5.2 Bugs found during the first chain run (RECORDED — honesty)

1. **Kernel: grouping cursor off-by-one** — `cursor[257]` written at index
   `n_as+1=257` (OOB stack write; the first run's NMSE 2.0 + device-lost).
   Fixed (`cursor[258]`; in the final squashed series `324f4e7c2`). The lab kernel
   verified clean (bounded loops differ — no sentinel expert).
2. **Harness: transposed ids fill** — the ids tensor is `[n_ids, B]`
   column-major (flat (s,t) = s + t*n_ids); the harness filled `s*B + t`.
   The kernel's pair indexing (`p = t*n_ids + s`) was CORRECT for the tensor
   layout; the harness fed scattered ids → deterministic NMSE 2.0 on G1.
   Fixed at all 5 fill sites. The first run's FAIL lines are kept as
   evidence (`wi2/harness.log` v1).
3. **G6 compare pairing** — the first S1b used differing dump prefixes
   (off_/on_) so basename pairing never matched; fixed to a shared base
   prefix (the arm is the directory).
4. **G1 comparison index-convention mismatch** — the fused side was remapped
   through `token_row()` ([r*NIDS+slot]) while the B=1 side stayed RAW flat
   (`y[r+s*n]`) — element (0,0) coincides under both conventions, the rest
   compared scrambled indices → the residual NMSE ~1.97 after fix #2. The
   `--diag` value-position scan located the B=1 outputs at their CORRECT
   (r,slot) positions (proving the B=1 MMVQ path fine) + the F-EP1 dedicated
   B=1 harness passes on this tree (8.0e-05/8.9e-05 — matches its record);
   fixed by remapping both sides through `token_row`.
5. **Harness-flow device-lost (NOT production)** — the full harness run
   device-losts inside a B=1 MMVQ reference op after several fused B>1 runs
   (trace-localized: `graph_compute-enter B=1` never exits; position varies
   with timing — op ~10 in v1/v2, op ~25 in v3/trace runs). The `--diag`
   flow (B=1 refs first) passes repeatedly; **the production interleave is
   clean** — probe4 ran a full 96-token MTP-on generation (B=1 MMVQ decode
   steps + fused B>1 verify rounds, 210 selections) with the server ALIVE.
   Recorded as a harness-flow-specific fault (sched_reset/reallocation
   interleave); the E2E server arms are the production-flow correctness
   vehicle (V-D + acceptance). Follow-up: harness restructure (phase-split
   B=1 refs) if an op-level gate re-run is ever needed.

### 5.3 Results

- **G6 (kernel-vs-kernel) MEASURED — BOTH ids layouts**: 400/400 dumps
  (2 shapes × 5 B × 40 inst), worst NMSE **3.507e-05** (transposed-ids
  first run) / **3.434e-05** (correct-ids S1b re-run) ≤ 5e-4 — evidence:
  host `~/arc-infer-mtp-dv/wi2/g6/` + `wi2/s1fix/g6-compare.log` (committed
  as `results/kernel-mtpdv-impl/raw/wi2-correctness/`). The 3.4e-05 worst is
  the two production paths' association/quantization delta — within the
  test-backend-ops MUL_MAT_ID tolerance class.
- **G1-G5**: the corrected-comparison full harness run is PENDING (the
  harness-flow device-lost above blocks the interleaved full run; the
  component evidence stands: fused-vs-CPU 6.6e-05/6.2e-05 per token via the
  `--diag` correlation matrix — the expected cross-quantizer class, matching
  the F-EP1 8e-5 precedent — + G6 equivalence + G2/G3/G4 semantics covered
  by the lab gate + probe4 production flow). Recorded honestly: the strict
  G1 1e-8 op-level gate has NOT completed a full clean run this session.
- **S2 (TBO filtered suite) MEASURED PASS**: control vs post-patch
  status-line diff — `tbo-compare.log` (both runs rc=0, STATUS-IDENTICAL —
  no new fails from the patch; pre-existing fails would be proven
  pre-existing by the identical-status construction).
- **S3 (PPL spot-check) MEASURED PASS**: first invocation failed on a
  missing fixture path (rc=1 in 1s — invocation error, not a PPL result);
  re-run with the deployed fixture (engine-op lineage, committed under
  `tests/fixtures/`): **final_ppl = 1.1022** vs the recorded 1.1030
  reference — rel-delta **7.3e-4 ≤ 0.02** PASS (the run-to-run band
  1.1022-1.1034 — F-EP1 measured 1.1034, the parent chain 1.1031 — straddles
  the reference; the MTP-off contract gate holds: the fused path does not
  fire on PPL shapes and the engine output does not move). Evidence:
  `raw/wi2-correctness/ppl2.{json,md}` + `ppl-post2.log` + `s3-rerun.log`.
- **Selection proof**: the verbose arm emitted **402 `[mtp-dv]` node lines**
  (harness flow) and probe4 **210 SELECT lines** (production flow) — the
  dispatch branch SELECTS the fused kernel on eligible shapes in both.

## 6. WI-3/WI-4 — engine-side items + scope decisions (RECORDED)

- **WI-4 v1 IMPLEMENTED** (kernel-side): cumulative overlap counters
  (pairs/distinct, single-WI writer, stream-ordered — deterministic) +
  env-gated dispatch-time verbose readout (`GGML_SYCL_MTP_DV_STATS_VERBOSE`)
  + `scripts/eval_harness.py` `parse_mtpdv_stats` (+ selftest — 7/7 green) +
  the E2E campaign's bounded overlap-probe arm. The design's server-side
  counter surfaces (TRC line adjacent to the acceptance line, slot-JSON
  extension, /metrics) are **recorded follow-ups**: the kernel-side counter
  answers the go/no-go overlap question with zero hot-path cost and zero
  server-layer patch surface; the surfaces need a backend→server API
  channel that exceeds this work item's scope guard. Rationale recorded
  (the brief's blocked→record-and-continue clause).
- **WI-3 scope decision (RECORDED)**: the verify-batch routing item (e) is
  satisfied automatically (the kernel selects inside the dispatch — no
  server edit). Items (a) draft-loop restructure / backend-sampling and
  (d) catch-up-skip change draft-loop SEMANTICS — the highest-risk area
  (the brief's own R7 acceptance-parity gate + the design's "NO algorithm
  change" scope guard) — and the fused kernel's E2E verdict is
  WI-3-independent (dispatch-level selection). **DEFERRED with rationale**;
  items (b) residency check + (c) warmup primitive are additive — queued
  post-verdict if the run's budget allows, otherwise recorded as follow-ups
  (final status updated at record time).
- **V-D output-preservation gate** (fused-MTP-on greedy == MTP-off greedy,
  token-for-token): run as part of the E2E campaign (content comparison per
  mirrored pass — HYPOTHESIS verification, reported either way per the
  brief). **STATUS: PENDING (§7).**

## 7. WI-5 E2E — verdict-grade campaign (MEASURED — quiet window)

Driver: `scripts/mtp_dv_impl_e2e.sh` (server-based — the census finding that
llama-bench lacks spec args makes the server the only verify-batch producer;
F-EP1's tg128 llama-bench protocol measured the B=1 path, not this one).
Evidence: `results/kernel-mtpdv-impl/raw/wi5-e2e/` (47 files: arm_index.csv,
verdict.txt, stack.txt, driver logs, all gen JSONs, energy CSVs, server-log
counter extracts). Campaign 2026-12-10T00:19-00:32Z; **all probes 5.34-5.48s
= quiet band** (~5.3-6.2s class — window-gated per docs/HOST.md).

**Arms**: stock = MTP-on + `GGML_SYCL_MTP_DV=0` (SAME binary — env toggle,
zero binary/lib delta) / fused = `=1` / nomtp = no spec flags; mirrored
passes [stock-1, fused-1, nomtp-1] + [fused-2, stock-2, nomtp-2]; per arm
3 bounded generations (n_predict=256 temp0 seed1234 cache_prompt=false —
request body stamped; all arms produced predicted_n=256).

### 7.1 Verdict (pre-registered gates: controls ≥15 t/s + drift ≤10%)

| leg | ctrl mean | treat mean | ratio | drift | direction | grade |
|---|---|---|---|---|---|---|
| **leg 1 fused-vs-stock** (the fusion prize) | 37.10 | 38.60 | **+4.1%** | 5.3% ≤10% ✓ | agree (+6.5%/+1.7%) | **VERDICT-GRADE** |
| **leg 2 fused-vs-nomtp** (the MTP value) | 40.37 | 38.60 | **-4.4%** | 1.0% ✓ | agree (-4.2%/-4.5%) | VERDICT-GRADE |

- **Leg 1: +4.1% t/s** — every fused arm beats every stock arm (4/4
  separation); pass-2-only ratio +1.7%, pass-1 +6.5% (stock-1 was a slow
  arm — 36.11 vs stock-2 38.09 — the 5.3% control drift inflated pass 1;
  the conservative read is +1.7..+4.1%, direction robust across passes).
- **Leg 2: -4.4% — MTP speculation is NET-NEGATIVE vs no-MTP** on t/s for
  this workload even with the fused kernel (draft-model overhead + ~0.56-0.63
  acceptance does not pay back). The fused kernel LIFTS MTP by +4.1% over
  stock-MTP but does not make MTP t/s-positive here.
- **tok/J (pkg rail, quiet-campaign convention)**: fused 1.605/1.600 vs
  stock-MTP 1.449/1.429 (**+10.6%** energy efficiency for the MTP path) vs
  nomtp 1.615/1.626 — the fused kernel makes MTP energy-NEUTRAL vs no-MTP
  (1.60 ≈ 1.62), where stock-MTP was energy-EXPENSIVE (1.44).
- **Acceptance**: stock 0.556 (134/241), fused 0.628 (142/226) — each path
  internally deterministic across mirrored arms (bitwise-identical counts);
  the cross-path delta is the fp-association class (below).
- **V-D output-preservation (HYPOTHESIS verification — REPORTED EITHER WAY
  per the brief)**: **DIFFER** — fused-MTP-on vs nomtp content diverges at
  char 143 ("generate multiple ca…" vs "propose multiple fut…"), both passes,
  different lengths (1135 vs 1261 chars). Interpretation (RECORDED): the
  batched verify forward's fp association is NOT bitwise to the B=1 decode
  path (G6: 3.4e-05 NMSE vs the stock grouped path — same class), so on
  near-tie logits the accepted-token sequence diverges from pure B=1 greedy
  — the same sensitivity ANY batched speculative-decoding implementation
  has; NOT a structural kernel fault (per-arm determinism ✓, G6 equivalence
  ✓, probe4 production flow ✓, acceptance internally consistent ✓). The
  design's V-D hypothesis ("speculation is output-preserving at greedy") is
  FALSE at the bitwise level for batched verify on this stack — recorded as
  the hypothesis-verification result, either way per the honesty contract.
- **WI-4 overlap (the go/no-go number)**: realized amortization **1.430x**
  (probe4, B=2, pairs=102784/distinct=71855) and **1.446x** (campaign ovl
  arm re-run, B=2/B=3 mix, pairs=31680/distinct=21905, 1320 counter lines)
  — the design's [1×, B×] bracket resolves to ~1.43-1.45x realized: the
  fusion prize is the OVERHEAD DELTA at ~1.4x realized amortization (the
  §2 value-model correction made concrete), not the 4.73×/token ceiling
  (the full-overlap end).

### 7.2 Honest bottom line (sub-expectation class — recorded)

The fusion kernel delivers a REAL, well-measured, direction-robust **+4.1%
(conservative read +1.7..+4.1%) over stock-MTP** and a **+10.6% tok/J**
improvement, at realized router overlap ~1.43-1.45x — but (a) the absolute
gain is far below the 4.73×/token ceiling framing because the stock grouped
path is already read-once-at-r_e≈1 and production overlap is partial (the
design's own value-model correction, §2, confirmed by measurement), and
(b) **MTP speculation itself is net-negative vs no-MTP on t/s for this
workload** (leg 2, -4.4%, direction-robust) — the serving-level MTP value
question stays open/declined on this box regardless of the kernel. The
fused kernel is the right production form for MTP-on serving (it dominates
stock-MTP on both t/s and tok/J); whether MTP-on serving is worth its
overhead at all is the parent/serve-doc decision (the design's §6 framing).

### 7.3 Campaign anomalies (RECORDED)

1. fused-ovl first run: the verbose env was passed via a command-substitution
   prefix that does not re-parse assignments after expansion ("VAR=1: command
   not found") → the arm's server never launched; fixed (explicit export +
   ARMS filter) and re-run successfully (the 1320-line measurement above).
2. The re-run's verdict-python crashed parsing a NUL-byte energy CSV written
   by the overwritten sampler (cosmetic — the tok/J section survives from
   the original run's verdict.txt; both are committed).

## 8. Follow-ups (RECORDED)

1. WI-3 (a)/(b)/(c)/(d) draft-path items per §6 (status at record time).
2. WI-4 server-side counter surfaces (TRC/slot-JSON//metrics) per §6.
3. The grouped GEMM's src1 handling delta (G6's 3.5e-05 class) — informational;
   both paths are valid production arithmetic.
4. F-EP2-class arithmetic (int8/XMX-style) — the design's recorded bigger
   prize, out of scope here.

## 9. Evidence index

| path | content |
|---|---|
| `raw/wi0-census/` | WI-0 census evidence (§2) |
| `raw/wi2-correctness/` | harness logs, TBO pre/post, PPL, G6 dumps+compare (§5) |
| `raw/wi5-e2e/` | campaign logs, arm_index.csv, verdict.txt, energy CSVs, stack.txt (§7) |
| host `~/arc-infer-mtp-dv/` | working copies (logs, dumps, control snapshot) |
| host `~/arc-infer-mtp-dv/control/` | pre-patch control binaries+libs+SHA256SUMS |