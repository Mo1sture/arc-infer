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
**Date**: 2026-12-09 · **Host**: ubuntuai@gpu-host (B50 KVM guest).

Status legend (kernel-expert-path convention): MEASURED = tool-backed number
with a committed evidence file · DERIVED = arithmetic from MEASURED inputs ·
UNMEASURED/DEFERRED = marked as such, never papered over.

> **STATE: COMPLETE (2026-12-09)** — every section MEASURED with committed
> evidence; the recorded follow-ups in §5 are deferrals by policy (honesty
> / time-box clause), not unfinished measurement.

---

## 0. Plain-English summary (user-facing)

**What was asked:** take the faster kernel the lab proved (+21-25% on the
model's "expert" sub-network shapes, measured in a dedicated microbenchmark)
and put it into the production engine, then measure whether the real model
actually gets faster — with the same correctness bar the previous engine
patches set.

**What was done:**
1. **Found the exact production spot** (source-verified, file:line in §1):
   decode-time expert math runs through one quantized "dot product" function
   (`vec_dot_iq2_xxs_q8_1`). The lab's winning trick — load each 8-byte
   lookup-table entry ONCE and unpack it in registers instead of eight
   separate 1-byte memory reads — was a 2-line, 1-file change. The in-tree
   sibling function (IQ2_XS) already used this pattern, so the patch follows
   an in-file precedent.
2. **Chose the safest variant on evidence:** the bitwise-exact one. The
   lab's second, faster-but-slightly-reordered variant ("v3b") turns out to
   have NOTHING to port: production's integer math already applies scales
   once per group (exactly the structure v3b approximates on the floating
   point path). So: no re-association noise, **bit-for-bit identical
   outputs** — proven, not claimed: 160/160 output files sha256-identical
   pre vs post patch on production shapes, both backends.
3. **Correctness (all PASS, engine-op bar):** op-level harness on the real
   production expert shapes (40 instances × gate/up + down, SYCL and CPU
   backends, NMSE ~8e-5 vs the 5e-4 class); the existing op-test suite shows
   zero regressions in the patched family (3670 checks, identical pre/post;
   the suite's full-run crash + 11 bf16 tolerance fails were PROVEN
   pre-existing on the pre-patch libs — recorded, not fixed, out of scope);
   perplexity spot-check 1.1034 vs the 1.1030 reference (rel delta 0.0004,
   tolerance 0.02).
4. **The product number — E2E tg128 A-B-A, verdict-grade quiet window**
   (probes 5.4-6.4 s vs the 13-30 s contended class; 6 arms, mirrored
   passes; gates: controls ≥15 t/s ✓, drift 2.9% ≤10% ✓):
   **control 40.93 t/s mean → patched 41.68 t/s mean = +1.8%**, with every
   patched arm beating every control arm (6/6 separation, patched cluster
   spread 0.3%). First-ever tok/J measurement for this path: 2.05 → 2.10
   tok/J (+2.3%, same direction; power flat).

**The honest bottom line:** +1.8% is a REAL, well-measured gain in the
expected direction — but it is **smaller than the +3-4% projection**, which
assumed the lab's kernel-level +21-25% would transfer 1:1 to production. It
doesn't fully: production's integer dot product already avoids part of the
work the lab's floating-point baseline paid (it scales once per group, not
per weight), so there is less tax left for this restructure to remove. The
expert-path record said "measure, don't assume" — measured, recorded as a
legitimate sub-expectation verdict, and **stopped there per the task's
honesty clause**: the bigger prize (a different arithmetic — int8/XMX-style —
worth up to +63-67% at the kernel level per the lab's ceiling probes) is
recorded as follow-up **F-EP2**, not chased in this run.

**What lands:** a 1-commit patch series (repo-committed, applied to the host
engine tree, built + verified), the correctness + E2E evidence under
`results/kernel-fep1/`, and docs status updates. Decode output is
token-identical pre/post patch (bitwise-exact kernel change).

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
  test-backend-ops; ggml-sycl is their dependency): **RC=0, 2026-12-09T22:05:55Z**
  (raw/build-fep1.log; pin b12992-7-g3f185857e; ~28 min — the header change
  forces the fattn TU wave, ccache-cold for vecdotq.hpp consumers).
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

## 4. E2E verdict-grade tg128 A-B-A + tok/J — MEASURED (quiet window)

**Campaign**: 2026-12-09T22:20:09-22:25Z (host clock) · driver
`scripts/fep1_perf_ab.sh` (fused_perf_ab.sh discipline: per-arm sha256-1GB
probes + pre-registered gates; gate regex dry-run against real llama-bench
pipe-format lines BEFORE launch — done, and the gate arithmetic reproduces
the quiet-campaign S2 verdict numbers exactly: controls 39.65/38.20 +
fused 41.81 → drift 3.7%, +7.4%, VERDICT-GRADE). UD-IQ2_XXS,
`-r 3 -ngl 99 -fa 1 -p 0 -n 128` (plain -ngl 99 bench convention),
MIRRORS=2 → 6 arms (ctrl-1, treat-1, ctrl-2, treat-2, ctrl-3, treat-3).
ctrl = pre-patch control snapshot (flat dir, LD_LIBRARY_PATH-prepended);
treat = post-patch tree.

**Window (stamped)**: **QUIET** — sha256-1GB probes: campaign pre/post
5.38/5.59 s; per-arm 5.35-5.59 s except treat-2 pre 6.43 s (band edge,
< 7.0 gate); load 0.17 (1-min) at launch. Stack: kernel 7.0.0-48-generic ·
CR/LZ 1.34.0-1~26.04~ppa1 (driver stamp line) · pin b12992-7-g3f185857e
(treat) / b12992-6-gc0589dc8c (ctrl) · libggml-sycl.so.1.2.0 sha256
`8ad47a34…` (treat) / `6c273f55…` (ctrl) · llama-bench `52d955d2…` BOTH
(host binary identical — the patch is device-side; the libs differ) ·
arm→lib mapping demonstrated post-hoc with the arms' exact LD_LIBRARY_PATH
env (ldd: ctrl env → control/libggml-sycl.so.1; tree env →
bin/libggml-sycl.so.1) + the §3.1.1 /proc/maps precedent.

**Results (tg128 t/s = 3-rep arm means; raw/e2e/arm_index.csv + arm logs +
energy CSVs committed)**:

| arm | tg128 t/s | probes pre/post (s) | rc | W_pkg | tok/J (pkg) |
|---|---|---|---|---|---|
| ctrl-1  | 40.28 ± 1.98 | 5.35/5.46 | 0 | 19.44 | 2.072 |
| treat-1 | 41.63 ± 1.45 | 5.39/5.49 | 0 | 19.47 | 2.139 |
| ctrl-2  | 41.04 | 5.59/5.52 | 0 | 19.95 | 2.058 |
| treat-2 | 41.66 | 6.43/5.38 | 0 | 19.71 | 2.113 |
| ctrl-3  | 41.46 | 5.52/5.36 | 0 | 20.45 | 2.027 |
| treat-3 | 41.76 | 5.52/5.39 | 0 | 20.38 | 2.049 |

Gates (pre-registered): controls ≥ 15 t/s ✓ (40.28-41.46) · control drift
≤ 10% ✓ (**2.9%** = (max−min)/mean) → driver's own verdict line:
**VERDICT-GRADE**.

**Effect**: treat mean 41.68 vs ctrl mean 40.93 = **+1.8% t/s** (+1.6% vs
ctrl median 41.04; +0.5% vs ctrl max 41.46). Direction: **6/6 arm
separation** (every treat > every control); treat cluster spread 0.3%
(41.63-41.76) vs control spread 2.9% (ctrl-1 the low outlier; controls
trend upward across the campaign) — the two mirrored passes agree. Rep-level
dev tails (±1.4-2.0 t/s) are the same order as the effect: **direction
robust, magnitude sub-expectation** (stamped, not spun).

**tok/J (pkg rail) — FIRST production measurement for this workstream** (the
lab deferred tok/J here: no token stream in a microbench): method = tg128
t/s ÷ mean pkg W over the arm window (energy2_input = pkg rail, µJ counters,
1 Hz sampling; whole-window mean includes model load — quiet-campaign
collect_results.py convention, an ESTIMATE, stamped). ctrl mean **2.052**
(2.027-2.072), treat mean **2.100** (2.049-2.139) = **+2.3% tok/J class,
same direction as t/s**; power comparable (W_pkg 19.4-20.5 both arms — the
effect is rate, not power). Card rail recorded alongside (33.4-34.4 W, flat).

**Verdict (honesty clause invoked)**: **+1.8% t/s verdict-grade small
positive — SUB-EXPECTATION class.** The projection was +3-4% t/s IF the lab
rates convert 1:1; measured conversion is PARTIAL — consistent with the
flagged risk (§1.1): production's q8_1-int dot already applies the group
scale once per group (the factored structure the lab's re-associated v3b
approximates on the fp path), so production captures part of the dequant
tax up front and the byte-load→entry-load restructure yields a smaller
kernel-level delta than the lab's fp-gather v2kv3 (+20.9-24.2% on the
gather implementation). The lab record never claimed 1:1 transfer (§3.2
"measure, don't assume") — measured: +1.8%, real direction, verdict-grade
window. **F-EP2 (different-arithmetic dot toward the 97-100%-roof ceiling,
+63.6-67.3% lab bound) is the recorded upside — STOP here per the
time-box/honesty clause; no micro-tuning chase, no forced win.**

## 5. Verdict + follow-ups

**VERDICT: F-EP1 COMPLETE** — integration landed (1-commit series, applied,
built), correctness verdict-grade PASS (op-level both backends + **bitwise
pre/post contract 160/160 identical** + filtered-suite parity + PPL rel
0.00036), E2E **+1.8% t/s verdict-grade** (quiet window, gates pass, 6/6
directional separation, mirror-consistent) = **sub-expectation class →
recorded as a legitimate verdict, F-EP2 marked as the upside bound, STOP**.

Backlog consequence: expert-path item 2 moves from "lab-CLOSED /
integration-pending" to **CLOSED-integrated** — the v3 restructure is in
the production MMVQ IQ2_XXS path, bitwise-exact (token-identical decode),
suite-clean, PPL-clean, worth +1.8% t/s E2E on UD-IQ2_XXS decode.

Follow-ups (recorded, not silently skipped):
- **F-EP2 (P1, ceiling) — different-arithmetic expert dot** (int8/q8_1
  weight-side path or ESIMD/XMX): lab ceiling probes bound the prize at
  +63.6-67.3% lab-level (141-142 / 213-218 GB/s = 63-97% roof), now with
  the measured production context that the restructure class yields +1.8%
  E2E. The residual is the compute chain itself — only different arithmetic
  closes it. UNMEASURED as a kernel.
- **F-EP3 (P2) — per-call device-time decomposition + the gate-vs-up
  asymmetry** (140 vs 88 µs median at identical shape, UNEXPLAINED;
  tooling: optime.diff re-application, stash@{0} both host trees +
  committed diff). Also the tool to attribute the +1.8% per-node if desired.
- **F-EP4 (P2) — B=8 gather/fused with the v2kv3b structure** (MTP
  draft-verify substrate; F2 wall + fix direction recorded in
  results/kernel-expert-path §5). Untouched this run.
- **F-EP5 (P3) — v2k reduce-kernel attribution.** Untouched.
- **Pre-existing suite findings (recorded, NOT fixed — out of scope):**
  test-backend-ops full-run GGML_ABORT on ADD(float,float) SYCL bin_bcast +
  11 bf16 SIGMOID/HARDSIGMOID 1e-7-tolerance FAILs (§3.2) — the full suite
  cannot complete on this tree at EITHER revision (pre-patch proven via the
  control libs); the filtered runs gate the patched-dot family instead.
- MTP fused draft-verify + sparse FA: out of scope per brief (backlog items
  3-4, recorded follow-ups only, untouched).

## 6. Reproduction

```bash
# host (B50), oneAPI setvars with the set +u/-u guard for anything SYCL:
# 0. trees: engine tree of record = ~/llama.cpp_mainline branch fep1-mmvq-iq2xxs
#    (c0589dc8c engine-op 5/5 + 3f185857e F-EP1 1/1); control snapshot =
#    ~/arc-infer-fep1/control/ (SHA256SUMS + stack.txt stamped 21:26:53Z).
# 1. patch series (repo-committed): engine-patches-fep1/0001-*.patch
cd ~/llama.cpp_mainline && git am engine-patches-fep1/0001-*.patch   # or the committed branch
# 2. build (incremental; fattn TUs recompile — vecdotq.hpp is header-included):
bash ~/arc-infer-fep1/fep1_build.sh fep1        # RC file: logs/build-fep1.done
# 3. verification chain (S1 harness gate / S2 bitwise gate / S3 suite / S4 PPL):
bash ~/arc-infer-fep1/fep1_verify_chain.sh      # waits build-fep1.done; logs/verify-chain.log
# 4. op-level harness standalone:
cd ~/arc-infer-fep1 && ./test_mmvq_iq2xxs --dump dumps/<tag>   # 40 inst x 2 shapes, both backends
# 5. E2E verdict-grade A-B-A (probe-gated; REPS/MIRRORS env):
REPS=3 MIRRORS=2 bash ~/arc-infer-fep1/fep1_perf_ab.sh         # logs/e2e-ab.log + e2e/
# evidence of record: results/kernel-fep1/raw/ (chain logs, suite logs, dumps
# manifest, e2e arm logs + energy CSVs) — dumps themselves retained on host
# (~/arc-infer-fep1/dumps/, manifest committed).
```
