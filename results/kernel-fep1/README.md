# kernel-fep1 — production integration of the expert-path dequant restructure (F-EP1)

**Workstream**: F-EP1 = the production-integration step of the arc-infer kernel
workstream (Battlemage XMX engine, Intel Arc Pro B50 in a KVM guest). Carries
the expert-path backlog item (results/kernel-expert-path/, PR #51) from
"integration pending" to a verdict: patch the MMVQ IQ2 compute structure with
the lab's v3 dequant restructure, engine-op-precedent correctness, and an E2E
verdict-grade tg128 A-B-A + tok/J measurement on UD-IQ2_XXS.
**Branch**: `feature/kernel-fep1-integration` (off master 3d42add).
**Host tree**: `~/llama.cpp_mainline` branch `fep1-mmvq-iq2xxs` @ `3f185857e`
(engine-op series 5/5 `c0589dc8c` + F-EP1 1/1).
**Date**: 2026-12-09/10 · **Host**: ubuntuai@gpu-host (B50 KVM guest).

Status legend (kernel-expert-path convention): MEASURED = tool-backed number
with a committed evidence file · DERIVED = arithmetic from MEASURED inputs ·
UNMEASURED/DEFERRED = marked as such, never papered over.

> **STATE (record-in-progress)**: this record is written incrementally; every
> `PENDING` marker is resolved before the PR, or the section states the
> deferral explicitly.

---

## 0. Plain-English summary (user-facing)

PENDING — written last (the section the user reads).

## 1. Integration RE — pointer verification + patch design (file:line)

All pointers from results/kernel-expert-path/README.md §4 verified against
the LIVE tree (host `~/llama.cpp_mainline` @ c0589dc8c, branch
engine-op-router-fused; `git describe` b12992-6-gc0589dc8c) on 2026-12-09:

| element | verified state (file:line, live tree) |
|---|---|
| dispatch | ggml-sycl.cpp:5779 `ggml_sycl_mul_mat_id` → :5793-5797 `ne12==1` → `ggml_sycl_mul_mat_id_mmvq_fused` (:5661-5717) ✓ |
| eligibility | :5634-5651 `ggml_sycl_mul_mat_id_mmvq_eligible` (ne12==1, f32 src1+dst, contiguous src1, ne10%QK8_1==0, ids i32 nb[0]==4 + ne[1]==1, ne11==1‖n_ids) + :5654-5658 `should_use_mmvq` + type gate mmvq.cpp:2743+ (`GGML_TYPE_IQ2_XXS` :2758, `IQ2_XS` :2759-2760 region) ✓ |
| kernel structure | mmvq.cpp:2665-2721 `mul_mat_vec_q_moe` (1 warp/row; per-row warps stride `blocks_per_row` quant blocks; int dots vs pre-quantized q8_1 activation; warp-xor reduce; lane0 writes) + :2723-2741 launch: grid (1, n_experts_used, ceil(nrows/GGML_SYCL_MMV_Y)), block (1, GGML_SYCL_MMV_Y, WARP_SIZE); GGML_SYCL_MMV_Y=1 (common.hpp:185-186) → **full coverage confirmed** (gate/up: 8×512 = 4096 WGs) — the v2k split-K distribution does NOT transfer ✓ (as §4 predicted) |
| IQ2 insts | mmvq.cpp:2869-2870 `launch_mul_mat_vec_q_moe<QK_K, QI2_XXS/2, block_iq2_xxs, VDR_IQ2_XXS_Q8_1_MMVQ, vec_dot_iq2_xxs_q8_1_moe>`; wrapper mmvq.cpp:16-19 forwards to `vec_dot_iq2_xxs_q8_1` ✓ |
| patch target | vecdotq.hpp:1541-1568 `vec_dot_iq2_xxs_q8_1`: byte-pointer grid pattern at **:1555** (`(const uint8_t *)(iq2xxs_grid + aux8[l])` + per-weight byte FMA loop :1558) ✓ — the lab-baseline pattern v3 improves |
| in-tree precedent | `vec_dot_iq2_xs_q8_1` (vecdotq.hpp:1571+): uint64-entry loads (`iq2xs_grid[q2[l] & 511]`) + sign-fold + dp4a — the uint64-entry pattern exists in the same file ✓ (§4 pointer :1590/:1603 region = the IQ2_XS dot body) |
| format facts | QI2_XXS=16 (ggml-common.h:142-143, QR2_XXS=4) → MMVQ template qi=8, vdr=1 (VDR_IQ2_XXS_Q8_1_MMVQ=1, vecdotq.hpp:1524) → iqs ∈ [0,8) = 8 groups of 32 weights per 256-block; block_iq2_xxs = {ggml_half d; uint16_t qs[32]} = 66 B — structurally identical to the lab's row_iq2_xxs (kernel-lab/src/gemv_bench.cpp:300-329) ✓ |

### 1.1 Variant choice: v3 (bitwise-exact) — and WHY there is no v3b analogue here

**Chosen: v3 entry-extract restructure, bitwise-exact. v3b: no production
analogue exists — documented, not skipped.**

- The production dot is **q8_1-int arithmetic**: `sumi` int accumulation with
  the group scale applied ONCE per group at the end
  (`const float d = (float)bq2->d * (0.5f + aux32) * bq8_1[ib32].ds[0] *
  0.25f; return d * sumi;` — vecdotq.hpp:1566-1567). The lab's v3b
  ("factor the per-group scale db out of the inner product",
  gemv_bench.cpp:206-218 `acc += db*inner`) restructures a PER-WEIGHT fp
  scale chain (`w = db * (float)g[j]` per weight, :225/:236) that the
  production int path **does not have** — production already IS the factored
  int-accum structure v3b approximates on the fp path (results/kernel-expert-path
  §4 "scale-factoring fix … where the arithmetic allows (int-accum class)" —
  the arithmetic already allows it here; nothing to factor).
- Task decision rule: prefer bitwise-exact v3 unless v3b shows a material
  additional gain in the SAME window. There is no production v3b to measure
  (the restructure it denotes is a no-op on the int path), so the rule
  resolves to v3; determinism-friendliness agrees (bitwise-exact output ⇒
  pre/post-patch token-identical decode, no re-association noise class).
- The v3 restructure itself: per 32-weight group, replace 8 grid-table byte
  loads (`grid[j]`, j=0..7) with ONE uint64 entry load
  (`iq2xxs_grid[aux8[l]]`) + 8 register byte-extracts
  (`(uint8_t)((entry >> (8*j)) & 0xff)`). Value-identical on little-endian;
  `gridj` keeps the uint8_t type of `grid[j]` so the int arithmetic
  (`q8[j] * gridj * (±1)`, ascending-l/j order) is unchanged ⇒ **bitwise-exact
  output** (the lab gate: 2048/2048 floats bit-identical, gemv_bench.cpp
  MODE==1 vs MODE==0; production gate: §3.1 pre/post dump comparison).
- Lab evidence being transferred (results/kernel-expert-path §3.1, verdict-
  grade quiet window): v2kv3 +20.9-24.2% / v2kv3b ≤+25.5% vs same-window
  baseline on all three expert shapes. **The v2k half does NOT transfer**
  (full-coverage grid already); only the v3 compute-structure half does — and
  §3.2's conversion risk stands: production's int path may already capture
  part of the tax (measure, don't assume).

### 1.2 Patch scope

ONE function patched (`vec_dot_iq2_xxs_q8_1`), covering BOTH IQ2_XXS GEMV
call sites: the MMVQ MoE decode path (via `vec_dot_iq2_xxs_q8_1_moe`,
mmvq.cpp:16-19) and the non-MoE `mul_mat_vec_q_iq2_xxs_q8_1` (mmvq.cpp:412-445,
B>1/ne12>1 GEMV). The other two byte-pointer occurrences in the SYCL backend
are deliberately OUT of scope (minimal-patch principle, §4 "minimal
production patch"): fused-gemm.cpp:475 (prefill-only XMX grouped-dequant GEMM —
patching it would change prefill numerics, outside the decode verdict) and
dequantize.hpp:469 (dequantize/repack kernel — off the decode hot path).

### 1.3 Runtime path confirmation (honesty note)

The MMVQ launcher carries no GGML_SYCL_DEBUG print (mmvq.cpp:2723-2741
submit-only), so "the patched dot executes in production" is established by:
(a) the source-level eligibility chain above — the harness graph and the UD
decode graph satisfy every condition by construction (ids i32 [8,1], shared
f32 activation ne11=1, IQ2_XXS in the type list); (b) the op-level harness
(§3.1) runs exactly that shape through the real scheduler + SYCL backend;
(c) E2E tg128 (decode T=1 ⇒ MMVQ-eligible) is the functional product
measurement (§4); (d) the harness device-time A/B (§3.1) is a corroborating
signal, stamped as such (NOT verdict-grade).

## 2. Patch series

- `engine-patches-fep1/0001-ggml-sycl-MMVQ-IQ2_XXS-dot-uint64-grid-entry-load-re.patch`
  — `git format-patch` from host commit `3f185857e` (branch `fep1-mmvq-iq2xxs`
  off `c0589dc8c`), regenerated-if-amended convention per engine-patches/README.md.
- Diff: 1 file, +15/−2 (ggml/src/ggml-sycl/vecdotq.hpp) — byte-pointer grid
  load → uint64 entry load + register extracts, with the design comment
  citing this record.
- Applied to the host tree; incremental rebuild via
  `scripts/fep1_build.sh` (targets llama-bench + llama-perplexity +
  test-backend-ops; ggml-sycl is their dependency): PENDING — build stamp.
- Control snapshot (pre-patch, for the A/B): `~/arc-infer-fep1/control/`
  (llama-bench + llama-perplexity + all bin/*.so*, SHA256SUMS + stack.txt:
  pin b12992-6-gc0589dc8c, kernel 7.0.0-48-generic, taken 2026-12-09T21:26:53Z).

## 3. Correctness

### 3.1 Op-level harness — test_mmvq_iq2xxs.cpp (both backends, production shapes)

Design (engine-patches-fep1/test_mmvq_iq2xxs.cpp, test_router_fused.cpp
mechanism precedent): production-shape MUL_MAT_ID graphs — gate/up
IQ2_XXS [2048, 512, 256] (the PATCHED dot) + down IQ2_XS [512, 2048, 256]
(unpatched adjacency/regression control) — activation layout = production
decode (shared f32 b [K,1,1], ids i32 [8,1] distinct-in-[0,256)), 40 rotating
instances (seed 1234+inst·7919, engine-op convention), synthetic format-valid
packed weights (exact fp16 pow2 scales 2^-9..2^-4 so both backends convert d
identically). Two schedulers with independent backends: [SYCL, CPU] (op →
SYCL) and [CPU] (reference). Gates: NMSE ≤ 5e-4 (test-backend-ops
MUL_MAT_ID class) + finite/nonzero sanity + **pre/post-patch bitwise dump
comparison** (the v3 contract) + device-time medians (corroborating only).

Harness revision note (honesty): revision 1 reused the SYCL scheduler for
both runs (the "CPU" reference was a second SYCL run — a vacuous 0.0 gate)
and its dump filenames collided across backends; both fixed before any
evidence was recorded (the two-scheduler design is documented in the source).

**Pre-patch run (MEASURED, logs/harness-pre.log + dumps/pre_*, 2026-12-09T21:3xZ):**
- VERDICT: **PASS** — 40/40 instances × 2 shapes, 0 fails.
- SYCL-vs-CPU-backend: gate_up max_nmse **8.011e-05**, down **8.876e-05**
  (tol 5e-4) — the expected difference class is the activation-quantization
  asymmetry (SYCL MMVQ q8_1 symmetric vs CPU q8_K-family path); max_abs
  outliers (3.78/2.80 on outputs of rms ~2-3) and max_rel zero-denominator
  artifacts (7.5e2/2.3e3) stamped, NMSE is the meaningful gate.
- Device-time medians (graph_compute only, corroborating A/B signal):
  gate_up **6.151 ms**, down **6.112 ms** per instance (SYCL).

**Post-patch run (MEASURED — chain S1/S2, logs/harness-post.log +
bitwise-compare.log, 2026-12-09T22:06-22:07Z, post-patch tree libs):**
- VERDICT: **PASS** — 40/40 instances × 2 shapes, 0 fails; SYCL-vs-CPU
  max_nmse 8.011e-05 / 8.876e-05 (identical to pre-patch values — expected:
  the SYCL path is bitwise-unchanged by the patch).
- **BITWISE PRE/POST GATE: PASS — 160/160 dump files sha256-identical,
  0 mismatches, 0 missing** (80 SYCL + 80 CPU per revision). The v3
  restructure is value-preserving in production exactly as designed:
  pre-patch SYCL output ≡ post-patch SYCL output, bit-for-bit, on all
  production-shape instances (the CPU dumps also identical — backend
  untouched). Determinism contract: decode outputs are token-identical
  pre/post patch (no re-association noise class — the v3b rationale made
  concrete).
- Device-time medians (corroborating signal, stamped NOT verdict-grade):
  gate_up 6.160 ms (pre 6.151, +0.15%), down 6.107 ms (pre 6.112, −0.08%)
  — FLAT within the window's noise. Interpretation: the ~6.1 ms per-instance
  graph_compute window is dominated by non-kernel overhead (scheduler
  machinery, pre-kernel, buffer/event handling); any kernel-level delta from
  the restructure is below this window's resolution. The product-level
  measurement is the E2E tg128 A-B-A (§4) — recorded here so the flat lab-
  window signal is not over-read in either direction.

### 3.1.1 Binary/library provenance (stamps for every run above)

| artifact | pre-patch (control) | post-patch (tree) |
|---|---|---|
| pin | b12992-6-gc0589dc8c | b12992-7-g3f185857e |
| libggml-sycl.so.1.2.0 sha256 (prefix) | `6c273f55b8b3b031…` (snapshot 21:26:53Z) | `8ad47a341e8a8606…` (built 22:05:55Z) |
| llama-bench sha256 (prefix) | `52d955d26c0418cd…` | `52d955d26c0418cd…` (host binary unchanged — the patch is device-side; the LIB differs) |
| build | — | RC=0 22:05:55Z, logs/build-fep1.log |

Provenance verification: the pre-patch suite/harness processes were
/proc/<pid>/maps-checked to libggml* from `~/arc-infer-fep1/control/`
(SO.1 → 1.2.0 = 6c273f55); the post-patch S3 process maps-checked to the
tree's `bin/libggml-sycl.so.1.2.0` (8ad47a34). **Quirk footnote (traps the
next reader too)**: `bin/libggml-sycl.so.1.1.1` is an ORPHAN from Dec 4
(stale SOVERSION file; the live chain is .so → .so.1 → .so.1.2.0, symlinks
recreated by each build). sha-comparing the 1.1.1 files compares the same
orphan on both sides — always compare/cite the **1.2.0** files.

### 3.2 test-backend-ops suites — pre-existing baseline + pre/post comparison

Full-suite pre-patch baseline (MEASURED, logs/tbo-pre-suite.log, control libs
/proc/maps-verified, 2026-12-09T21:4xZ):
- **11 pre-existing tolerance FAILs**: SIGMOID/HARDSIGMOID bf16, ERR
  1.26e-7..6.86e-7 vs 1e-7 tol, SYCL0 backend section (lines 532-625).
- **PRE-EXISTING ABORT**: `GGML_ABORT` in `ggml_sycl_op_bin_bcast<op_add(float,float)>`
  (SYCL backend, ADD op) kills the full run before the CPU0 phase —
  backtrace committed context; control-lib provenance verified via
  /proc/<pid>/maps (all libggml* mapped from ~/arc-infer-fep1/control/).
  NOT caused by F-EP1 (pre-patch code); the full suite cannot complete on
  this tree at either revision — recorded, scope excludes fixing it.
- No GPU-side errors around the abort (host-side GGML_ASSERT class; dmesg clean).

Filtered runs (`-o MUL_MAT_ID,MUL_MAT,ADD_ID` — the ops exercising the
patched dot family; ADD verified excluded by the filter, 0 `ADD(` lines;
plain-ADD abort above does not fire under the filter):
- **pre-patch (control libs, MEASURED — logs/tbo-pre-filtered.log +
  raw/tbo-pre-filtered.log, sha256 384a3d0e9726a96a…, completed 2026-12-09T22:0xZ):
  PASS** — "Backend SYCL0: OK" / "2/2 backends passed" (CPU backend
  skipped-by-default = suite's own verdict line), 3670 test OK lines,
  **0 FAIL**; IQ2 coverage present (199 iq2_xxs-family test lines, 1310
  MUL_MAT_ID lines) — the patched-dot family is covered by this filter.
- post-patch (tree libs, MEASURED — chain S3, raw/tbo-post-filtered.log,
  completed 2026-12-09T22:15:43Z, rc=0): **PASS — identical to baseline**
  ("Backend SYCL0: OK" / "2/2 backends passed", OK=3670, **FAIL=0** —
  same counts as the pre-patch run). NO regression in the patched-dot
  op family (MUL_MAT_ID/MUL_MAT/ADD_ID incl. IQ2 coverage).

### 3.3 E2E PPL spot-check — PASS (MEASURED — chain S4)

Invocation mirrors engine-op S6 exactly (eval_harness.py ppl, UD-IQ2_XXS
model, ctx=512 batch=512 chunks=2 ngl=99 fa=off, timeout 1800):

| quantity | value |
|---|---|
| post-patch PPL | **1.1034** (raw/ppl.json + ppl.md; stamp: pin b12992-7-g3f185857e, kernel 7.0.0-48-generic, CR 26.40.40196.15-1~26.04~ppa1, 2026-12-09T22:16:14Z) |
| reference | 1.1030 ± 0.02441 (~/arc-infer-engine-slice/records/ppl_sycl.json, 2026-12-08T17:30Z; engine-op S6 band 1.1030-1.1037) |
| rel_delta | **0.00036** (tol 0.02) → **PASS**; per-chunk worst rel delta 0.0004 (chunk 2) → PASS |

Scope note (stamped, honest): teacher-forced chunk forwards exercise the
prefill/non-MMVQ MUL_MAT_ID paths; the patched DECODE dot (MMVQ T=1) is
gated by §3.1 (bitwise pre/post, 160/160) + §4 (E2E tg128) — PPL is the
model-pipeline sanity gate as specified, not the decode-path gate.

## 4. E2E verdict-grade tg128 A-B-A + tok/J

PENDING — driver `scripts/fep1_perf_ab.sh` (fused_perf_ab.sh discipline:
probe-gated sha256-1GB per arm + campaign, gate regex dry-run against real
llama-bench pipe-format lines BEFORE launch — done, and the gate arithmetic
reproduces the quiet-campaign S2 verdict numbers exactly: controls
39.65/38.20 + fused 41.81 → drift 3.7%, +7.4%, VERDICT-GRADE). Arms:
ctrl = control snapshot (flat dir, LD_LIBRARY_PATH-prepended), treat =
post-patch tree. UD-IQ2_XXS, `-r REPS -ngl 99 -fa 1 -p 0 -n 128` (plain
-ngl 99 bench convention). Gates pre-registered: controls ≥ 15 t/s AND
control drift ≤ 10% ⇒ VERDICT-GRADE else NOT (data kept + labelled).
tok/J = tg128 t/s ÷ mean pkg W (energy2_input = pkg rail, µJ counters, 1 Hz
sampling; quiet-campaign collect_results.py convention — whole-window mean
includes model load, an estimate, stamped). Mirrored second pass per
MIRRORS=2 if the window holds.

## 5. Verdict + follow-ups

PENDING.

## 6. Reproduction

PENDING — finalized at record close (host command sequence + evidence paths).
