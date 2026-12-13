# RT sparse-attention feasibility probe — can Intel's RT units do the JUNO++ mapping?

**Lane**: rt-sparse-attn (branch `rt/sparse-attn`) · **Date**: 2026-12-13 · **Status**: CLOSED — feasibility verdict delivered
**Continuation**: engine integration (GGML_OP_RT_INDEXER) + tg128 A/B verdict (NEUTRAL −0.5%, QUIET 12/12) → results/rt-sparse-attn-engine/
**Question**: can the Arc Pro B50's 16 Intel RT units (Xe2/Battlemage) execute sparse attention —
the JUNO++ "ray-tracing core for LLM sparse attention" concept — or is the Intel RTU fixed-function
BVH-traversal-only? (Addendum to docs/BATTLE-MAGE-CAPABILITIES.md, commit a74a5f3.)

## Verdict

**FEASIBLE — conditional yes.** The Intel RTU executes the sparse-attention intersection mapping in
hardware on the B50, with no silicon changes needed: the mapping requires exactly what the Xe2 RTU
provides — fixed-function ray-box/ray-triangle intersection + BVH traversal, plus programmable
any-hit/hit shaders on the XVE for candidate recording and hit-distance. Measured on the guest
(Mesa ANV, Vulkan ray query): **2.3-2.45× faster than the XVE software BVH at 32k boxes**,
logarithmic scaling in box count (vs linear for software), ~5 µs steady-state dispatch latency at
the decode shape (16 rays × 32,768 boxes). The Intel RTU is *not* fixed-function-BVH-only in the
sense that matters: box/triangle intersection is fixed-function, but the similarity-match mapping
(JUNO++/RTSpMSpM) needs no custom intersection math — boxes + any-hit counting + tMax threshold +
hit distance are all native.

**Not a W4-class lever on its own.** The natural engine target is the Qwen4 lightning-indexer stage
(pooled-key candidate scoring): recorded 2.42 ms/tok (~10% of ~25 ms/tok decode, optime campaign,
~128-ctx) + a pooled-key read that grows to ~9 MiB/layer (~99 MiB/tok across 11 QSA layers) at
140k ctx. RT replaces the full read with KB-scale BVH traversal + candidate scoring. Honest band:
~+8-10% E2E ceiling at short ctx, growing at >64k where the indexer share grows — same growth shape
as W4 but a smaller base. Conditions: amortized BVH rebuild (Mesa has no incremental AS update),
an approximate-recall quality gate (128→3D projection), Vulkan-backend integration (SYCL has no
native RT API), and a ctx gate (RT launch overhead loses below ~8-32k).

## Method

1. **Research**: JUNO (arXiv 2312.01712) + JUNO++ (ACM TACO 22(4) Art.133) mapping details,
   RTSpMSpM (ISCA 2025, escalab/RTSpMSpM), Spectral-AI (JordiSilvestre/Spectral-AI, Zenodo 19457287),
   Intel Xe-HPG whitepaper + Arc RTRT developer guide + Intel GameDev "Scalable Real-Time Ray
   Tracing" deck + Intel Tech Tour Xe2 deck (RTU specs), B50 ARK specs.
2. **Kernel probe** (cheap, single C++ file + 3 compute shaders, on the guest): the same scene
   traced three ways — RTU hardware ray query (VK_KHR_ray_query against an AABB BLAS/TLAS),
   XVE software BVH (manual traversal + slab box test), XVE brute force. Window: QUIET, verdict-grade.

## Key research facts

### Intel RTU architecture (Xe2 / Battlemage)

| fact | value | source |
|---|---|---|
| RTUs on B50 | 16 (1 per Xe core), + TSU per Xe core | Intel ARK B50 specs; Xe-HPG whitepaper |
| Xe2 RTU intersection rate | **18 box/clk + 2 triangle/clk** per RTU, 3 traversal pipelines, 16 KB BVH cache | Intel Tech Tour Xe2 deck; hardwareand.co B-series slides; HWCooling analysis |
| Xe1 (Alchemist) for comparison | 12 box/clk + 1 triangle/clk, 2 traversal pipelines | Xe-HPG whitepaper |
| B50 peak (modelled) | 16 × 18 × 1.7 GHz = **489.6 Gbox/s**; 16 × 2 × 1.7 = **54.4 Gtri/s** | spec clock 1700 MHz (ARK), labelled modelled |
| Programmability | traversal + box/triangle intersection = fixed-function; ray-gen/miss/any-hit/closest-hit/intersection shaders = programmable on XVE; procedural hit groups supported (any-hit + intersection merged at compile time) | Intel RTRT developer guide; GameDev deck |
| Hit info | RTU writes hit state (t, primitive id) to the ray stack; TSU coalesces divergent hit dispatches into SIMD groups | Intel RTRT developer guide |

### The three NVIDIA studies → what the mapping actually needs

- **JUNO++** (TACO 2025, RTX 4090): PQ-subspace ANNS — queries → rays, codebook/key entries →
  pre-built boxes/spheres in a BVH; inside/outside check = ray-box intersection; **hit distance
  reused as a distance proxy**; distance threshold → ray tMax; any-hit records candidates;
  top 1-3% retention (RetrievalAttention) ≈ identical accuracy. Sparse attention = `Locate` (RT) +
  exact `QK` over retained keys: 46% q×kᵀ latency cut at ≥512k ctx; 54% latency at 90% recall
  (2.7% retained). RT pipeline launch overhead is significant at short ctx → long-context only.
- **RTSpMSpM** (ISCA 2025): SpMSpM as ray-**box** intersection (box width 0.4, integer grid);
  hit shader does the MAC. 1.85× over cuSPARSE software; the extra 3.06× comes from two
  NVIDIA-only silicon tweaks (ray-box-2d multiply during intersection; row-accumulation engine) —
  **not needed for the base mapping**, so 1.85× is the transferable number.
- **Spectral-AI** (RTX 5070 Ti): token embeddings → 3D projection, expert routing via BVH
  traversal; 113-218× routing speedup, 13.4M queries/s; "Inception Engine" nests 4 IA-S levels
  for an effective 12-dim semantic space (bypasses native 3D). Reddit-thread caveat: accelerates
  routing only, not expert compute.

**Required primitives → Intel RTU**: boxes (fixed-function, 18/clk — Intel's strongest rate),
any-hit counting (programmable), tMax threshold (native ray parameter), hit distance (RTU hit
info), BVH traversal (3 fixed pipelines). **All present. No custom intersection shader needed**
(the procedural-intersection path exists on Intel too, for custom primitives, at shader-dispatch cost).

### Guest-tree status (verified at pin 653ee8573)

`grep -rin 'ray'` over ggml/src, src/, common/, tools/: **zero RT references in ggml-sycl and
ggml-vulkan** (only hits: the Adreno OpenCL backend's `-qcom-ray-tracing-kernel` option). The
a74a5f3 addendum's "the guest tree only *queries* RT capability" slightly overstates — the tree
does not even query RT; it is fully unexplored in-tree. (Correction recorded here, not in the doc.)

## Probe measurements (B50, Mesa ANV 26.2.4, Vulkan 1.4.354, ray query vs software)

Scene: N random boxes (half-size 0.05) in a 2×2×1.1 volume; rays from the z=-1 plane along +z,
tMax 3.0 (JUNO++ query-ray mapping; hits = boxes whose x/y slab interval contains the ray).
Steady state = 64 dispatches × 16,384 rays in one command buffer (amortizes first-use overhead).

| nBoxes | RTU ray-query | XVE software BVH | XVE brute force | RTU/SW | RTU/brute |
|---|---|---|---|---|---|
| 1,024 | 3,232 Mray/s (5.07 µs/disp) | 2,460 Mray/s | 500 Mray/s | 1.31× | 6.5× |
| 8,192 | 3,242 Mray/s (5.05 µs/disp) | 1,323 Mray/s | 123 Mray/s | 2.45× | 26.3× |
| 32,768 (r1/r2/r3) | 2,109 / 3,138 / 3,284 Mray/s | 903-1,430 Mray/s | 41-44 Mray/s | **2.30-2.34×** | 50.8-74.1× |
| 32,768, **16 rays** (decode shape) | 5.09 µs/disp | 9.34 µs/disp | 284.8 µs/disp | 1.84× | 56× |

- **Sanity** (hits/ray, RTU vs software vs brute): 0.012-0.013 @1k, 0.090-0.096 @8k,
  0.336-0.373 @32k, 5.5 @16-ray-decode — the RTU counts genuine intersections; sparse scenes
  (hit rates 0.01-0.35%) mirror attention sparsity.
- **Scaling**: RTU rate is ~N-flat (BVH depth logarithmic) while software BVH degrades
  (2,460 → 1,323 → ~1,100-1,430 Mray/s) and brute collapses (500 → 123 → 44) as N grows —
  the RTU's advantage *grows with context*, the same shape as the W4 lever.
- **Implied box rate** (modelled): 3.3 G ray/s × ~30-50 box tests/ray (BVH depth ~11-13 levels +
  leaf tests) ≈ 100-165 Gbox/s ≈ 20-34% of the 489.6 Gbox/s peak — traversal-latency bound,
  as expected for sparse scenes. Label: modelled, not measured.
- **BVH build cost** (Mesa software build, one-shot submit+wait): BLAS 1.53 ms @1k / 1.90 ms @8k /
  **3.21 ms @32k** boxes (+ TLAS 0.39-0.70 ms). ~1.4-1.5 ms is a fixed driver floor. No incremental
  AS update in Mesa ("ANV does not yet have support for AS updates without a full rebuild" —
  genX_acceleration_structure.c) → **per-token rebuild is unaffordable; amortize** (pools grow
  ~1 per 4 tokens: rebuild every T tokens → 3.2/T ms/tok; T=16 → 0.2 ms/tok) or hybrid
  (static BVH over frozen prefix + exact XMX scoring of the recent window).
- **First-use overhead**: 2-dispatch runs show 77-105 µs/dispatch (pipeline warmup) vs ~5 µs at
  64 dispatches — the ~5 µs figure is the steady-state per-dispatch floor (ray-query setup +
  traversal); decode-shape latency is floor-dominated, which is fine for a ~1,900-dispatch/tok
  profile only if the op count stays low (1 dispatch/layer/token = 11 extra dispatches, +0.6%).

### Window stamp + verdict grade

- Pre-measurement battery: **12/12 consecutive QUIET probes, 3.18-3.23 s** (bar ≤6.2 s) —
  well below the historical 5.2-6.2 s quiet band (post host-tuning era; 2026-12-12 baseline noted
  the tuned host lifts the whole machine). Re-probe after measurement: 3.20-3.23 s — window held
  throughout. **Verdict grade: QUIET.** All numbers above are from this window.
- Stack: guest llama.cpp 653ee8573 (tree pin; probe is standalone Vulkan, not llama.cpp),
  Mesa 26.2.4-1ubuntu1~26.04.1 (intel_icd.json → libvulkan_intel.so), device
  "Intel(R) Arc(tm) Pro B50 Graphics (BMG G21)", Vulkan 1.4.354, B50 graphics clock 1700 MHz (ARK spec).

## Analysis → engine mapping

**Where RT fits in Qwen4-35B-A3B sparse attention** (docs/SPARSE-FA.md model facts): the engine is
already two-stage sparse — pooled-key scoring (lightning indexer, 4 heads × 128-dim, n_pool = n_kv/4)
→ top-512 pools → 2051-cell exact FA. The RTU replaces **stage 1**: pooled keys → boxes in a BVH,
4 indexer-head queries → rays, hits → candidates (top-k semantics via threshold tuning; JUNO++'s
1-3% retention range brackets our 512/35k ≈ 1.5%). Stage 2 (exact FA over selected cells) stays XMX.

**Expected band** (honest conversion): indexer op recorded at 2.42 ms/tok (~10% of decode) at
~128-ctx, growing with ctx (pooled-key read ~9 MiB/layer @140k → ~99 MiB/tok across 11 layers ≈
0.44 ms/tok at 224 GB/s alone, plus dispatch latency). RT path: ~5 µs traversal × 11 layers +
amortized rebuild (0.2 ms/tok at T=16) + candidate scoring ≈ 0.26-0.5 ms/tok → **~+8-10% E2E
ceiling at short ctx, larger at >64k** where the indexer share grows. Single kernel, does not
cross a stacked exit bar alone — router-fused-class lever (+7.4% precedent), not W4-class.

**Follow-up candidate (bigger base)**: the MoE router — ROUTER_FUSED recorded 3.24 ms/tok
(~13% of decode), and expert routing is the same ANNS pattern (Spectral-AI: 113-218× routing
speedup on NVIDIA). Same probe methodology applies; not measured here.

**Caveats / what adoption needs**:
1. **BVH update policy** — Mesa full-rebuild-only; amortize (T=16-64) or hybrid frozen-prefix.
   Build floor ~1.4-1.5 ms is driver overhead; an Intel-official-driver or hardware-build path
   could improve it (unverified).
2. **Approximation gate** — 128-dim → 3D projection loses exact dot product; JUNO++ tolerates
   (90% recall at 2.7% retention), but our top-k selection needs a per-layer recall/PPL gate
   before adoption (quality-axis precedent).
3. **Backend integration** — SYCL has no native RT API; the RT op lands in the **Vulkan backend**
   (build-vulkan exists on the guest; tg128 38.25 vs SYCL 40.85 = ~6% backend gap to absorb) or
   via SYCL↔Vulkan interop. llama.cpp supports per-op device assignment → indexer op can stay
   device-assigned to Vulkan while the rest stays SYCL (verify dispatch cost of the split).
4. **Ctx gate** — RT pipeline launch overhead (JUNO++ Fig. 9b) loses below ~8-32k; keep the XMX
   indexer path for short ctx, switch >32k (where W4 already fires).
5. **Decode utilization** — B=1 gives only 4 rays (indexer heads) against 16 RTUs: latency-bound,
   not throughput-bound; measured 16-ray dispatch ≈ same ~5 µs floor, so decode is fine, but the
   throughput win is a prefill/batch story (as with everything RT).

**Bottom line**: Intel RTU = yes for the mapping (fixed-function boxes suffice; hit shaders
programmable); measured 2.3-2.45× over same-GPU software at 32k boxes; ~5 µs decode-shape latency;
advantage grows with N. Adoption = indexer-stage replacement at >32k ctx with amortized rebuild +
quality gate; expect single-digit % E2E, growing with context. The RT+SpMSpM-style silicon tweaks
are NVIDIA-only and not needed. TSU helps the ray-pipeline hit path (coalescing) but is not
critical for the count mapping.

## Reproduction

```bash
# guest (gpu-host), from this directory:
glslc --target-env=vulkan1.2 -O rt_rayquery.comp -o rt_rayquery.spv   # + rt_sw_bvh, rt_sw_brute
g++ -O2 -std=c++17 rt_probe.cpp -lvulkan -o rt_probe
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json        # pin the ICD (9 ICDs present)
./rt_probe 32768 16384 64    # steady-state throughput (nBoxes raysPerDispatch dispatches)
./rt_probe 32768 16 64       # decode shape (16 rays/dispatch)
```
Raw logs: `run_abc.log` (first pass, pre-sanity-patch) + `run_final.log` (final, with RTU sanity
readback + build timings). Probe battery: 12× `head -c 1G /dev/urandom | sha256sum` timing.

## Sources

- JUNO: arXiv 2312.01712 (mapping: queries→rays, entries→pre-built boxes/spheres, hit-distance as
  distance proxy, threshold→tMax, inner-product support, RT-tensor pipelining; RTX 4090).
- JUNO++: ACM TACO 22(4) Art.133 2025, doi 10.1145/3768585 (Locate+QK interfaces; 46% q×kᵀ cut;
  54% latency at 90% recall; ≥512k ctx suitability; RT launch overhead).
- RTSpMSpM: ISCA 2025, doi 10.1145/3695053.3731072 + github.com/escalab/RTSpMSpM (box mapping;
  1.85× cuSPARSE; ray-box-2d + row-accumulation = NVIDIA-only tweaks, +0.2% area).
- Spectral-AI: github.com/JordiSilvestre/Spectral-AI + Zenodo 19457287 (3D projection + BVH
  routing; 113-218×; Inception Engine 4-level nested IA-S; routing-only caveat, issue #2).
- Intel Xe-HPG whitepaper (RTU/TSU, Xe1 rates 12 box/1 tri per clk); Intel RTRT developer guide
  (RTU functional overview, TSU, procedural hit groups); Intel GameDev 2023 "Scalable Real-Time
  Ray Tracing" deck (1 tri/clk Xe1); Intel Tech Tour Xe2 deck + hardwareand.co B-series slides
  (Xe2 RTU: 3 traversal pipelines, 18 box + 2 tri per clk); HWCooling Battlemage analysis
  (16 KB BVH cache, AMD/NV comparison); Intel ARK B50 specs (16 RTU, 1700 MHz).
- Mesa ANV BVH build source (genX_acceleration_structure.c: software build, no incremental update).
- Repo: docs/BATTLE-MAGE-CAPABILITIES.md (a74a5f3 addendum); docs/SPARSE-FA.md (model facts);
  results/optime-discovery/README.md (LIGHTNING_INDEXER 2.42 ms/tok, 26-27 µs/call; ROUTER_FUSED
  3.24 ms/tok); results/sparse-fa-w4-ext/README.md (W4 win growth shape).