# engine-patches-rtindexer/ — host-tree patch series for the RT sparse-attention indexer

Versioned patch series for `~/llama.cpp_mainline` on the B50 guest: the Intel RTU
(Xe2 ray-tracing units) executing the JUNO++ ray×box sparse-attention mapping as
`GGML_OP_RT_INDEXER`, replacing stage 1 of the Qwen4 lightning-indexer (pooled-key
scoring + top-k selection) with hardware BVH traversal. Follows the
`engine-patches-moecore/` precedent (patch + README committed to the repo,
applied to the host checkout).

## Provenance

- Base: `2a926d27f` (native INT2 DPAS expert path, branch `int2/e2e` on the host
  tree) on `653ee8573` (pin b12992 lineage). The RT patches touch ggml-core /
  ggml-cpu / ggml-vulkan / llama files — no overlap with the int2 ggml-sycl
  changes — so they apply cleanly on `653ee8573` as well.
- Series branch: `rt/sparse-attn` (host tree) @ `f847b39b1`, 3 commits,
  `git format-patch`:
  - `fb9cd2828` ggml: GGML_OP_RT_INDEXER op + CPU reference
  - `71f712938` ggml-vulkan: RT indexer backend (RTU ray query)
  - `f847b39b1` llama: RT indexer integration (cparams + knobs + qwen4exp gate)
- Files: `0001-*.patch` … `0003-*.patch` (regenerate if the series is amended).
- Build notes: the `GGML_OP_COUNT` static asserts (ggml.c) pin the op count —
  bumped 103 → 104 in 0001. The new Vulkan shaders (`rt_box.comp`,
  `rt_traverse.comp`) are registered in `vulkan-shaders-gen.cpp` (0002). The
  acceleration-structure calls use the Vulkan-HPP dynamic-dispatch method forms
  (the system libvulkan loader does not export the raw-C `vk*KHR` AS symbols;
  strong HPP types — see the record's build-fix note).

## Patch contents (logical deliverables)

1. **ggml core + CPU reference** (0001): `GGML_OP_RT_INDEXER` — op enum + ctor
   decl (ggml.h), name/symbol tables + ctor impl (ggml.c), GGML_OP_COUNT 103→104.
   Ctor signature: `ggml_rt_indexer(ctx, q[F32], pooled_new[F32], rep[I64],
   pool_mask[F16], blocks[I32], extra[I32], n_kv, n_top_pool, kpool, half_size,
   tmax, rebuild_step, il)` → `[n_kv, n_tokens]` F16 keep/-inf mask (op params
   0..5 = n_top_pool, kpool, half_size, tmax, rebuild_step, il). Stateless CPU
   reference (ggml-cpu/ops.cpp): deterministic JL-style 3D projection (integer
   hash, bit-exact with the shader), slab ray-box test, 2-level histogram top-k
   (16-bit-prefix threshold, ties kept in full) — the hit set is BVH-structure
   independent, so the reference matches the RTU path. Dispatch + supports_op in
   ggml-cpu.c.
2. **Vulkan backend** (0002): `rt_box.comp` (fresh-pool keys → 3D JL projection →
   AABB written at the pool slot; padded entries skipped) + `rt_traverse.comp`
   (one workgroup per token: hardware ray query vs the TLAS — min hit distance
   over heads + visibility gate — then brute-force of the not-yet-rebuilt window,
   2-level histogram selection, keep/-inf mask scatter + tail cells).
   `ggml_vk_rt_indexer` (ggml-vulkan.cpp): per-layer persistent BVH state keyed
   by `il`; one-time BLAS/TLAS + instance buffer + descriptor set (TLAS at
   binding 0); amortized full rebuild every `rebuild_step` fresh pools
   (PREFER_FAST_TRACE — Mesa has no incremental AS update); ray query via
   VK_KHR_ray_query. Push-constant structs (ggml-vulkan-push-constants.h) +
   state struct (ggml-vulkan-types.h) + shader registration
   (vulkan-shaders-gen.cpp).
3. **llama integration** (0003): cparams (`rt_indexer`, `rt_indexer_min_kv`,
   `rt_indexer_half_size`, `rt_indexer_tmax`, `rt_indexer_rebuild_step`;
   llama-cparams.h) + env knobs (`GGML_RT_INDEXER` default off,
   `GGML_RT_INDEXER_MIN_KV` default 8192, `GGML_RT_INDEXER_HALF` 0.15,
   `GGML_RT_INDEXER_TMAX` 4.0, `GGML_RT_INDEXER_REBUILD` 4; llama-context.cpp).
   qwen4exp.cpp gate `rt_indexer && flash_attn && n_kv >= rt_indexer_min_kv` →
   `indexer_rt_sel` (the op result is the mask, fed straight to flash attention);
   the XMX lightning-indexer path stays for short ctx / A-B.

## Verdict

tg128 A-B (verdict-grade, QUIET 12/12): **NEUTRAL −0.5%** (ctrl 44.24 mean,
drift 0.2%; treat 44.04). Quality gate PASS (no repetition loop; greedy output
identical to XMX at the smoke prompt). The RTU executes the mapping in-graph;
the E2E effect is overhead-bound at short ctx (SYCL↔Vulkan boundary copies +
per-token dispatch + amortized BVH build cancel the stage-1 saving). Expected
band grows at >64k ctx (modelled — not measurable on the B50 with this model).
Record: results/rt-sparse-attn-engine/. PR opened, NOT self-merged.
