# rt-sparse-attn engine — RT indexer integration + tg128 A/B verdict

**Verdict: E2E NEUTRAL at tg128 (−0.5%, QUIET-window 12/12, verdict-grade).** The
Intel RTU executes the JUNO++ ray×box mapping correctly in-graph (quality gate
PASS: coherent output, **no repetition loop** — the prior lane's failure mode does
not reproduce; greedy output identical to the XMX path at the smoke prompt), but
the indexer savings do not convert at tg128: the per-token SYCL↔Vulkan boundary
copies + per-token dispatch + amortized initial BVH rebuild cancel the ~2 ms/tok
stage-1 saving. The probe's kernel-level 2.3-2.45× (results/rt-sparse-attn-probe)
holds in-graph but is overhead-bound at short ctx. The knob lands **opt-in**
(`GGML_RT_INDEXER=0` default; `GGML_RT_INDEXER_MIN_KV=8192` keeps the XMX
lightning-indexer below 8k ctx). Bar: verdict-grade QUIET A-B; controls ≥ 34.9 t/s
class; drift ≤ 10%.

Continuation of the feasibility probe (results/rt-sparse-attn-probe, commit
156cf5e — verdict FEASIBLE). This record: the engine integration (GGML_OP_RT_INDEXER
+ Vulkan RTU backend + qwen4exp gate), the build fixes that made it link, and the
verdict-grade tg128 A/B.

## What was built

`GGML_OP_RT_INDEXER` — ONE op replacing stage 1 of the two-stage sparse attention
(pooled-key scoring + top-k selection) with hardware BVH traversal, writing the
keep/-inf f16 mask directly with top_k_mask-identical tail semantics:

- **ggml core + CPU reference** (patch 0001): op enum + ctor (GGML_OP_COUNT
  103→104), name/symbol tables; stateless CPU reference (deterministic JL-style
  3D projection, slab ray-box, 2-level histogram top-k — bit-exact with the
  Vulkan shader; hit set is BVH-structure independent so reference == RTU path).
- **Vulkan backend** (patch 0002): `rt_box.comp` (fresh-pool key → 3D JL projection
  → AABB at the pool slot) + `rt_traverse.comp` (per-token workgroup: hardware
  ray query vs the TLAS + brute-force of the not-yet-rebuilt window + 2-level
  histogram selection + keep/-inf mask scatter). Per-layer persistent BVH state;
  amortized full rebuild every `rebuild_step` fresh pools (PREFER_FAST_TRACE —
  Mesa has no incremental AS update). Ray query via VK_KHR_ray_query.
- **llama integration** (patch 0003): cparams (`rt_indexer`, `rt_indexer_min_kv`,
  `rt_indexer_half_size`, `rt_indexer_tmax`, `rt_indexer_rebuild_step`) + env knobs
  (`GGML_RT_INDEXER`, `GGML_RT_INDEXER_MIN_KV`, `GGML_RT_INDEXER_HALF`,
  `GGML_RT_INDEXER_TMAX`, `GGML_RT_INDEXER_REBUILD`); qwen4exp gate
  `rt_indexer && flash_attn && n_kv >= rt_indexer_min_kv` → `indexer_rt_sel`.
  The XMX lightning-indexer path stays for short ctx / A-B.

### Build fixes (Vulkan-HPP dynamic dispatch)

The system libvulkan loader (1.4.341) exports only ~269 bootstrap symbols — the
AccelerationStructure KHR functions are **not** raw-C-linkable, and the tree uses
`VULKAN_HPP_DISPATCH_LOADER_DYNAMIC 1` with strong HPP types. Fixed by routing
through the Vulkan-HPP method forms: `Device::createAccelerationStructureKHR`
(enhanced mode, C struct converts implicitly by ref),
`Device::getAccelerationStructureBuildSizesKHR` / `CommandBuffer::buildAccelerationStructuresKHR`
(pointer variant + `vk::AccelerationStructureBuildTypeKHR::eDevice` + layout-compatible
`reinterpret_cast` for the C structs), `Device::destroyAccelerationStructureKHR`
(handles convert implicitly, TYPESAFE_CONVERSION=1).

## Measurement (verdict-grade, QUIET 12/12)

Same binary (`build-rt`: GGML_SYCL=ON + GGML_VULKAN=ON), env arms, A-B-A-B-A-B,
REPS=3. Config: `-ts 1` (all layers on device 0 = SYCL/XMX main path; the RT op
runs on the Vulkan backend = RTU — both backends compiled in; default no-`-ts`
splits the model 50/50 across SYCL+Vulkan because SYCL does not set `device_id`,
so no dedup), `GGML_RT_INDEXER_MIN_KV=512` so the RT path fires on the tg128
decode tokens (n_kv 512..640; the pp512 prefill at n_kv=0 stays XMX — clean pp
comparison), `-p 512 -n 128 -fa 1 -ngl 99`, Qwen4-35B-A3B-UD-IQ2_XXS.

| arm | RT | tg128 t/s |
|---|---|---|
| ctrl-1 | 0 (XMX) | 44.30 |
| treat-1 | 1 (RTU) | 44.04 |
| ctrl-2 | 0 | 44.21 |
| treat-2 | 1 | 44.21 |
| ctrl-3 | 0 | 44.21 |
| treat-3 | 1 | 43.87 |

- **mean_control = 44.24** (drift 0.2%) · **treat_mean = 44.04** · **ratio = −0.5% → NEUTRAL**
- Window: 12/12 QUIET probes (3.30–3.84 s ≤ 6.2 s) — **QUIET class, verdict-grade**;
  gates: controls ≥ 15 t/s ✓, drift ≤ 10% ✓.
- Anchor note: ctrl mean 44.24 vs the f16-avx2 baseline anchor 45.16 (build-sycl)
  — the build-rt binary (SYCL+Vulkan, int2 stack) sits ~2% lower; the A/B is
  internal (same binary, same config) so the −0.5% ratio is the valid verdict.
- Script: `scripts/rt_perf_ab.sh` (knob/shape/-ts corrected this lane).

### Quality gate (PASS)

llama-cli smoke, temp 0, 96 tokens, prompt "Describe the process of photosynthesis
in detail:", `GGML_RT_INDEXER_MIN_KV=1` (RT fires from token 2 at short ctx):
**RT on and RT off produced identical coherent greedy output** — no repetition
loop (the prior lane's failure mode does not reproduce on this build/shape). At
short ctx (~100 n_kv) the RT path is slower (26.1 vs 33.5 t/s generation) —
launch overhead, consistent with the ctx gate (RT loses below ~8-32k).

## Interpretation

- The RTU executes the mapping in-graph correctly (probe feasibility holds); the
  E2E effect at tg128 is neutral because the integration overhead (11 layers ×
  per-token SYCL→Vulkan input copies + Vulkan→SYCL mask copy + descriptor update +
  2 dispatches, plus the one-time 11× BVH build amortized over 128 tokens) eats
  the ~2 ms/tok stage-1 saving the probe projected.
- **Expected band (>64k ctx, modelled — not measured):** the pooled-key read grows
  to ~9 MiB/layer (~99 MiB/tok across 11 QSA layers) at 140k ctx where the BVH
  traversal (KB-scale) wins more; the probe's "+8-10% at short ctx, growing at
  >64k" band shrinks to neutral at tg128 on this hardware. >64k E2E is not
  measurable on the B50 with this model (35B weights + >64k KV > 16 GB).
- The ctx gate (MIN_KV=8192 default) keeps the XMX indexer below 8k — the RT path
  is the long-ctx lever, landing opt-in.

## Provenance

- Guest tree `~/llama.cpp_mainline`, branch `rt/sparse-attn` @ `f847b39b1`:
  - `fb9cd2828` ggml: GGML_OP_RT_INDEXER op + CPU reference
  - `71f712938` ggml-vulkan: RT indexer backend (RTU ray query)
  - `f847b39b1` llama: RT indexer integration (cparams + knobs + qwen4exp gate)
  - base `2a926d27f` (int2 DPAS) on `653ee8573` — RT patches touch
    ggml-core/cpu/vulkan/llama files (no overlap with the int2 ggml-sycl changes).
- Series: `engine-patches-rtindexer/` (3 patches, `git format-patch` of the above).
- Raw logs: `raw/rt_perf_ab_campaign.log`, `raw/arm_index.csv`, `raw/ctrl-1.log`,
  `raw/treat-1.log` (guest `~/arc-infer-rt/e2e/`).
