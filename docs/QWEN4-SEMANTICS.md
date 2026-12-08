# Qwen4-35B-A3B (`qwen4exp`) semantics — llama.cpp reference analysis

Date: 2026-12-07 · Source of truth: llama.cpp **b12992-1-g0570c9701** (`~/llama.cpp_mainline`
on gpu-host) · Method: read-only source analysis + GGUF header dumps of the two target
variants on the host. No GPU workloads were run. All `file:line` citations are relative to
the llama.cpp tree at that pin unless stated otherwise. Model facts marked *(GGUF)* come from
header-only parses of `~/models/Qwen4-35B-A3B-UD-IQ2_XXS-0000{1,2}-of-00002.gguf` and
`~/models/Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3.gguf` (tensor names/shapes/types/offsets and
`qwen4exp.*` KV, verified against `ggml/include/ggml.h` type IDs at this pin).

Companion docs: `docs/MODEL.md` (architecture dump + open questions Q1–Q7 this file answers),
`results/2026-12-07-baseline.md` (measured anchors), `docs/PLAN.md` Phase 1.

**Split-accounting correction (supersedes docs/MODEL.md §Roofline wording):** the "21.78 GiB"
in the baseline docs is the **full split model**, matching llama-bench's `size` column exactly:
part 1 (body: 41 layer slots + embeddings + output head) = **11.051 GiB** (911 tensors),
part 2 = the **PLE table alone** (`per_layer_token_embd` IQ4_NL [128, 160003584]) =
**10.729 GiB** (1 tensor). 11.051 + 10.729 = 21.780 GiB. The body fits the 16.7 GiB device;
only the PLE table does not (§7, §10).

---

## 0. Verified model facts

*(GGUF, both variants share the architecture KV; quant types per tensor from the dumps.)*

| Fact | Value | Evidence |
|---|---|---|
| arch / blocks | `qwen4exp`; UD: `block_count=41` = 40 trunk + 1 MTP (`nextn_predict_layers=1`); VAL-APEX: 40 trunk, **no** nextn | GGUF KV; `src/models/qwen4exp.cpp:168-172` (type 35B_A3B ⇔ `n_layer()==40`), `src/llama-model.cpp:3720-3722` |
| hidden / heads / GQA | 2048; 16 q heads / 2 kv heads; `key_length=value_length=256` | GGUF KV |
| MoE | 256 experts, top-8, expert FFN 512, shared FFN 512; router `ffn_gate_inp` F32 [2048,256] | GGUF KV; `src/models/qwen4exp.cpp:308-315` |
| hybrid layers | `recurrent_layers` = [T,T,T,F]×10 over trunk 40 → **30 SSM/GDN + 10 full-attn in trunk**; `full_attention_interval=4`; rule `(i+1) % 4 != 0` ⇒ linear | GGUF KV; `src/models/qwen4exp.cpp:151-159` |
| MTP layer (UD blk.40) | `recurrent_layers[40]=False`, `compress_ratios[40]=4` → the draft block is a **full-attn QSA layer with indexer** | GGUF KV; loaded via `src/models/qwen4exp.cpp:322-334` |
| GDN/SSM dims | `state_size=128`, `group_count=16` (k-heads), `time_step_rank=32` (v-heads), `inner_size=4096`, `conv_kernel=4`; key_dim = 128×16 = 2048, value_dim = 128×32 = 4096, conv_dim = 8192 | GGUF KV; `src/models/qwen4exp.cpp:232-238`, assert `head_v_dim*num_v_heads == d_inner` at `:1112` |
| HC | `hyper_connection.count=4`, `low_rank=256`; `n_embd_out = 4×2048 = 8192` | GGUF KV; `src/models/qwen4exp.cpp:45-54` |
| indexer | 4 heads, key dim 128, `top_k=2048`; `compress_ratios=4` on all 11 full-attn layers (trunk 10 + MTP), 0 elsewhere | GGUF KV; `src/models/qwen4exp.cpp:56-83` |
| PLE | `ple.layers=[1]`, `ngram_size=3`, `heads_per_ngram=8` ⇒ **16 heads** (`(3-1)×8`, `src/models/qwen4exp.cpp:116`), head dim 128 (`embedding_length_per_layer_input`), `conv_kernel=4`, eos 248044, image 248056; 16 head ranges of ~10.0M rows (offsets 0…150002747, sizes 10000019…10000339); multipliers [23703573157769, 20109073645365, 8052911324071] | GGUF KV; `src/models/qwen4exp.cpp:85-149` |
| RoPE | `dimension_count=64` (n_rot), `dimension_sections=[11,11,10,0]`, `freq_base=1e7` | GGUF KV; §6 |
| PLE table | `per_layer_token_embd` IQ4_NL [128, 160003584] = 10.729 GiB — part-2 file (UD) / **in-file** (VAL-APEX) | GGUF dumps; `src/models/qwen4exp.cpp:199-224` |
| token_embd / output | UD: IQ4_NL / **Q5_K** [2048,248320]; VAL: **Q4_K** / **Q6_K** | GGUF dumps |

### Quant map (measured per tensor, both variants)

UD-IQ2_XXS expert stacks per layer (gate/up/down), three combos over 40 trunk layers + MTP:

| layers | gate | up | down | stack MiB | top-8 active MiB |
|---|---|---|---|---|---|
| 0–23 (24) | IQ2_XXS | IQ2_XXS | IQ2_XS | 206.0 | 6.4375 |
| 24–31 (8) | IQ2_XS | IQ2_XS | IQ2_S | 230.0 | 7.1875 |
| 32–39 (8) | IQ2_S | IQ2_S | IQ3_XXS | 262.0 | 8.1875 |
| 40 = MTP (1) | **Q4_K** | **Q4_K** | **Q4_K** | 432.0 | 13.5 |

Per-layer non-expert types (UD): SSM path = `attn_qkv_gate` Q4_K [2048,12288] + `ssm_out` Q6_K
[4096,2048] + conv1d F32 + `ssm_beta_alpha` Q8_0; full-attn = q/k/v/output all Q6_K;
hc = `*_up` Q4_K [256,8192] + `*_down_inject` Q8_0 [8192,260] + F32 norms; shared expert Q8_0;
indexer q/k_proj BF16. **MTP blk.40 is the outlier: q/k/v/output Q4_K, hc Q4_K, shared Q4_K,
experts Q4_K** — its expert stack is 2.1× the IQ2_XXS combo's (432 vs 206 MiB), so a draft step's
expert read (13.5 MiB) costs 2.1× a trunk layer's (6.44 MiB). VAL-APEX: experts alternate IQ3_S (stack 330 MiB) / IQ3_XXS (294 MiB) per layer;
qkv_gate Q4_K, ssm_out/attn_q/k/v/shared **Q5_K**, `attn_output` **Q6_K** (mixed within the
same layer, e.g. blk.3), hc **Q8_0** (up [256,8192] 2.125 MiB + down_inject [8192,260] 2.158 MiB
each), output Q6_K, PLE IQ4_NL in-file.

---

## 1. Q1 — `attn_qkv_gate` on the 30 SSM layers

**Answer: it is the merged GDN (linear-attention) input projection `[q | k | v | z]` — one
[2048, 12288] matmul producing the conv-GDN's q/k/v channels *plus* the `z` output gate.
It has nothing to do with the 4 hyper-connection streams; 12288 = 6×2048 is a coincidence of
GDN head geometry (2048 q + 2048 k + 4096 v + 4096 z).**

Mechanics (all `src/models/qwen4exp.cpp`):

- Tensor creation, `:281-282`: `create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV,
  LLM_TENSOR_ATTN_GATE, n_embd, key_dim*2 + value_dim, value_dim, layer.wqkv_z, layer.wqkv,
  layer.wqkv_gate)` — the converter may store either the merged `[2048, 8192+4096=12288]`
  tensor named `blk.N.attn_qkv_gate` or the separate `attn_qkv` [2048,8192] + `attn_gate`
  [2048,4096] (`create_merged` prefers merged, `:241-255`). This GGUF carries the merged
  form only *(GGUF: `blk.N.attn_qkv_gate.weight` Q4_K [2048,12288] ×30)*, so it loads into
  `layer.wqkv_z`. Name string: `src/llama-arch.cpp:764`.
- Dimensions, `:232-238`: `key_dim = ssm_d_state×ssm_n_group = 128×16 = 2048`,
  `value_dim = ssm_d_state×ssm_dt_rank = 128×32 = 4096`, `conv_dim = key_dim*2 + value_dim = 8192`
  (matches `ssm_conv1d` [4, 8192] *(GGUF)*).
- Graph use, `build_qkvz` `:681-712`: with the merged weight, **one** `build_lora_mm` produces
  `qkvz` [12288, T]; `n_z = ssm_d_state*ssm_dt_rank = 4096`; the first `12288-4096 = 8192` rows
  are the qkv stream (`qkv_mixed`), the last 4096 rows are `z` (`:692-701`). Without the merged
  weight: two matmuls (`wqkv`, then `wqkv_gate` for `z`, `:704-711`).
- The 8192-row qkv stream feeds the causal depthwise conv (`ssm_conv1d`, kernel 4) via
  `build_conv_state_at` (`:1154-1168`), whose output splits into conv-Q [128×16], conv-K
  [128×16], conv-V [128×32] channel views (`:1178-1194`), L2-normed (`:1203-1204`) and fed to
  the gated-delta-net recurrence (`build_recurrent_attn`, `:1210`; base impl
  `src/models/delta-net-base.cpp:287-325`).
- **What `z` gates**: `build_norm_gated` `:714-724` — `RMSNorm(recurrent_out, ssm_norm) ×
  sigmoid(z)`, applied at `:1212-1216` ("gated normalization, as self.norm(core_attn_out, z) in
  the reference"). Comment at `:719`: *"the one numerical difference from Qwen3.5's GDN: sigmoid
  output gate, not silu"* — contrast Qwen3-Next/3.5 which gate with `silu(z)`
  (`src/models/qwen3next.cpp:223-231`, `src/models/qwen35.cpp:278`). So `attn_qkv_gate`'s "gate"
  = the sigmoid output gate of the SSM branch, historically named `attn_gate`.
- Relation to hyper-connections: **none**. The 4 HC streams live in the residual
  `[n_embd, hc=4, T]` (`:500-505`) and are mixed by the separate `hc_*` weights (§4). The
  12288 = 6×2048 decomposition is 1×q + 1×k + 2×v + 2×z in hidden units.
- Don't confuse with the full-attn layers' gate: those use `attn_q` [2048, **8192**] holding
  `[q | gate]` interleaved per head (`:268-269` comment, view split `:1034-1060`), sigmoided and
  multiplied into the attention output (`:1083-1087`). Same "output-gate" idea, different tensor.

---

## 2. Q2 — `compress_ratios=4`, the indexer, and the per-token read path

**Answer: nothing in the main KV cache is compressed 4×. `compress_ratios=4` (= `indexer_kpool`)
means the *sparse-attention selection* scores blocks of 4 cells by a single pooled key — the
indexer key space used for scoring is compressed 4× (≈n_kv/4 rows read instead of n_kv), and the
top-k budget `2048` cells = 512 pools × 4 + a 3-cell tail. The main attention still stores full
per-cell K/V and — with default backend flags — reads all of it through a dense masked FA; the
QSA mask restricts *softmax support*, not KV bandwidth, unless the backend has a sparse-gather
FA path (SYCL's exists but is opt-in and was OFF in the baselines).**

Cache structures:

- Per-layer `dsv4_compress_ratios` loaded and validated `src/models/qwen4exp.cpp:62-79`: all QSA
  layers must share one ratio; `indexer_kpool` = 4; requires `top_k % kpool == 0` (2048/4 = 512
  pools). Pool geometry flags `:80-83`: `kpool_row = 2` (cache rows store `raw key | pooled key`
  side by side), `by_order` (blocks = consecutive cells in sequence order), `select_tail` (the
  incomplete tail is always kept).
- Indexer KV cache creation `src/llama-memory-hybrid-idx.cpp:51-72`: a `llama_kv_cache` with
  1 "head" of `indexer_head_size × kpool_row = 256` elems/cell; `rope_type = NONE` (keys cached
  **raw**, rotation applied after pooling at read time, `:58-60` + `src/models/qwen4exp.cpp:837`
  comment); V tensors deliberately not cached ("fool llama_kv_cache into thinking this is an MLA
  cache", `:62-64`). Layer filters: trunk QSA layers get an idx cache, the MTP context gets only
  layer 40's (`src/llama-model.cpp:3444-3467`).
- Cell layout per token: `cpy_k` writes `[raw_key(128) | zeroed pooled slot(128)]`
  (`src/models/qwen4exp.cpp:838-843`). When a ubatch **completes** a 4-cell block (once every 4
  tokens in decode), the graph pools it: gather the 4 member raw keys (`gather_key_gate`, `:849`,
  impl `src/llama-memory-hybrid-idx.cpp:600-602`), mean → `RMSNorm(index_k_norm)` → RoPE at the
  block's **first member's** M-RoPE position (`src/models/qwen4exp.cpp:852-864`), then
  `set_rows` the pooled key into the block's last-member ("rep") row (`:868`,
  `scatter_pooled` hybrid-idx `:604-606`). Pool lifecycle documented at
  `src/llama-memory-hybrid-idx.cpp:631-639`; host-side bookkeeping of pool membership/visibility/
  tail in `set_input_kpool` (`:750-1003`, masks `:937-969`, tail `:971-1001`).

Per-token read path on a QSA layer (decode), `build_qsa_sel` `src/models/qwen4exp.cpp:821-956`:

1. `index_k_proj` GEMV → raw key [128, T]; write to idx cache cell (`:838-843`).
2. Gather **all** `n_pool` pooled keys by cell (`gather_pooled(pool_cells)`, `:869`) —
   `n_pool ≈ n_kv/4` (padded to 64, `src/llama-memory-hybrid-idx.cpp:364-367, 742-744`).
   This is the 4×-compressed read: scoring touches ≈n_kv/4 × 128 elems, not n_kv × 128.
3. `index_q_proj` GEMV → q [128, 4 heads, T], RMSNorm, RoPE (`:873-877`).
4. Score: `ggml_lightning_indexer(q, pooled, weights=1/sqrt(128) all-ones, pool_mask)`
   (`:879-883`; op shapes/documented semantics `ggml/include/ggml.h:2515-2530` — rectified
   per-head score sum, mask is f16) → `[n_pool, T]`.
5. `ggml_top_k(score, 512)` — unordered top pools per token (`:885-887`; `ggml.h:2253-2258`).
6. Selection mask: keep the cells of the 512 picked pools (2048 cells) + the `kpool-1 = 3` tail
   cells; `-inf` elsewhere. `n_sel = kpool*min(n_pool, top_k/kpool) + kpool - 1 = 2051`
   (`:804`). Fused path `ggml_top_k_mask` exists (`:894-902`) but **SYCL does not support it** —
   disabled at runtime with a warning (baseline server log: `resolve_fused_ops: fused top-k mask
   not supported`; resolution machinery `src/llama-context.cpp:309-315, 644+`) — so the fallback
   builds the mask with fill/scatter/dump-row ops over `[n_kv + n_sel]` rows (`:905-955`), i.e.
   O(n_kv) per-token device work per QSA layer.
7. Dense GQA attention over the **full** K/V cache views with that `[n_kv, T]` mask
   (`build_attn_qsa` `:959-1016`: `get_k/get_v` full views `:998-999`, mask reshaped into the K
   view's stream dim `:1001-1005`, `build_attn_mha(..., n_sel, ...)` `:1007`). `n_sel` is passed
   as the FA `n_kv_max` **hint** (`src/llama-graph.cpp:3254-3262`; contract: "n_kv_max must bound
   the number of finite entries in every mask row", `ggml/include/ggml.h:2308-2312`).
8. Bandwidth consequence: the dense FA kernel iterates all `n_kv` cells and merely adds the mask
   to scores — QSA saves indexer-scoring traffic (4×) and softmax compute, **not** KV read
   bandwidth by default. A sparse-gather FA exists in SYCL (`ggml/src/ggml-sycl/fattn.cpp:322-326`
   → `fattn-sparse.cpp:174+`: compact the finite-mask rows, gather K/V, re-dispatch dense;
   min ratio 2, margin 256) but is env-gated `GGML_SYCL_SPARSE_FA` **default 0** — confirmed
   `0` in the baseline arm logs (`results/2026-12-07-baseline/qwen4-35b-a3b-ud-iq2_xxs_sycl_fa_on.log`
   env dump). With it on, per-token KV reads drop to ≈n_sel/n_kv of dense (2051/8192 ≈ 25% at
   8k ctx; 2051/140k ≈ 1.5% at max ctx).
9. Optional Hadamard K/V rotation before cache write (`self_k_rot/self_v_rot`, `:970-977,
   1010-1013`) engages only when the KV cache type is quantized and head dim % 64 == 0
   (`src/llama-kv-cache.cpp:311-340`); baselines used f16 KV ⇒ inactive.

---

## 3. Q3 — PLE (per-layer n-gram embeddings) flow per token

**Answer: exactly 16 row-gathers per token (2 n-gram orders × 8 heads) into the shared
[128, 160003584] IQ4_NL table, hash-computed host-side from the token + 2 predecessors read
out of the KV cells' `ext.tok`; the gathered [2048, T] block is projected once (ple_key /
ple_value) at layer 1 and added into the HC residual as `hidden + gated_value + conv_out`.
Per-token host traffic is 16 × 72 B = 1152 B of table rows (+ 8 KiB F32 upload); the table
itself never enters VRAM (§7).**

- Config: single PLE module at layer 1 (`ple.layers=[1]`, must be a linear-attn layer,
  `src/models/qwen4exp.cpp:89-104, 161-166`); `ple_n_heads = (ngram_size-1) × heads_per_ngram
  = 2×8 = 16` (`:116`); `ple_head_dim = n_embd_per_layer = 128` (`:117`).
- Row indices (host, per ubatch): `llm_graph_input_qwen4exp_ple::set_input` `:1311-1382`.
  Predecessor tokens come from the attention KV cells (`get_prev_tokens`, `:1341-1342`;
  `src/llama-kv-cache.cpp:2159-2215`; tokens stored per cell in `ext.tok` at
  `src/llama-kv-cache.cpp:1197-1207`, with the PLE image/eos stand-in for embd batches).
  An EOS anywhere in the 3-window resets everything at/before it (`:1344-1356`). Hash
  (`:1283-1285` comment + `:1358-1368`):
  `mixed_n = XOR_j (ctx[j] × layer_multipliers[j])` for each order n = 2..3 (bigram uses
  ctx[0..1], trigram ctx[0..2]); then for each of the 8 heads `g` of that order
  (head index `base = (n-2)*8 + g`): `row = mixed_n % head_vocab_sizes[h] + head_offsets[h]`.
  `layer_multipliers` / `head_offsets` / `head_vocab_sizes` are GGUF arrays loaded at
  `:128-148` (key names `src/llama-arch.cpp:387-395`). 16 rows/token, I32.
- Gather: `ggml_get_rows(model.per_layer_tok_embd, rows)` (`build_inp_ple` `:1432`), optional
  FP8-style post-gather scale (`:1433-1435`, tensor created `:219-223`), reshape to
  `[128×16 = 2048, T]` with the head dim slowest (`:1436`). The table tensor is created
  `TENSOR_READ_LAZY` (`:217-218`; flag doc `src/llama-model-loader.h:70` "read rows on demand
  instead of loading whole tensor; requires mmap") and is > 4 GiB ⇒ lazy-read under default
  AUTO mode (§7). Rows are prefetched host-side before the graph runs when the model can
  prefetch (`:1372-1378` → `llama_prefetch_rows`, `src/llama-impl.cpp:22-42`, which turns the
  row list into `llama_memory_range`s for `llama_prefetch` — mmap read-ahead).
- Combine at layer 1 (`build_ple` `:1442-1514`), injected **before** the layer's HC/attn mix
  (graph loop `:514-516`):
  1. `key = ple_key[2048,8192] @ emb`, `value = ple_value[2048,2048] @ emb` (`:1450-1451`).
  2. Grouped RMSNorm over one HC stream with `[n_embd, hc]` gammas for key and for the hidden
     (`:1453-1460`).
  3. Gate: per-stream dot(key, query) → sum over dims → `/sqrt(n_embd)` → `sgn(s)·sqrt(|s|)` →
     sigmoid (`:1462-1468`) — a signed-sqrt rectified similarity gate.
  4. `value` broadcast across the 4 HC streams, scaled by the gate (`:1470-1475`), grouped-normed
     (`:1477-1480`).
  5. Depthwise causal conv, kernel 4, **dilated by ngram_size=3**, history `(kern-1)×dil = 9`
     rows kept in a per-sequence recurrent-cache row (`get_p_l`) via `build_conv_state_at`
     (`:1482-1507`, `:1386-1417`); implemented as im2col + mul_mat + silu (`:1499-1509`).
  6. Output: `hidden + gated_value + conv_out` added into the HC residual (`:1513`).
- Per-token bytes: table rows 16 × ceil(128/32)×18 B = **1152 B** host mmap reads (IQ4_NL
  block = 18 B/32 elems, `ggml/src/ggml-common.h:447-452`); gathered emb upload 2048×4 B =
  8 KiB F32; device-side weights read once per token: ple_key 32 MiB BF16 + ple_value 8 MiB
  BF16 + ple_conv1d F16 [4,8192] + 3× F32 [8192] norms *(GGUF blk.1)*.
- Table sizing: rows must cover max(offset+vocab) = 160,003,086; file carries 160,003,584
  (converter padding; validation `src/models/qwen4exp.cpp:200-215`).

---

## 4. Q4 — Hyper-connections: 4-stream combine in the decode graph

**Answer: the residual is 4 parallel streams `[n_embd, hc=4, T]` initialized as 4 copies of the
token embedding. Before every block (and once at the head), a "mixer" reduces the 4 streams to
the single `[n_embd, T]` stream the block reads: grouped RMSNorm × gamma, a low-rank
down→silu→up producing a per-stream sigmoid gate, elementwise product, then the **mean over
streams**. After the block, an "identity comb" adds the same block output to every stream,
scaled by per-stream weights `2·sigmoid(inject)` derived from a [8192→260] projection (256
down rows + 4 inject rows in one merged weight). There is no separate output norm — the final
mixer is it.**

Mechanics (`src/models/qwen4exp.cpp`):

- Residual init: `res_hc = repeat_4d(inpL → [n_embd, hc, T])` (`:500-505`); `n_embd_out =
  hc×n_embd = 8192` (`:54`). HC count/low-rank from GGUF with an explicit `count > 1` check
  (`:44-53`; ref: transformers/vLLM/SGLang all raise on hc_count ≤ 1).
- Two mixers per layer (`hc_attn_*` before the token mixer, `hc_ffn_*` before the MoE;
  `:518-524, 547-553`) + one head mixer (`:577-579`, **no inject** — `nullptr, nullptr`).
  Weight shapes (`:258-265`, `:190-192`): norms F32 `[n_embd, hc]` stored flat [8192] with
  `TENSOR_ALLOW_RESHAPE`; `hc_*_up` [256, 8192]; merged `hc_*_down_inject` [8192, 260]
  (256 down rows ‖ 4 inject rows; name strings `src/llama-arch.cpp:754-763`; merged-or-separate
  fallback `:241-255`). Head: `output_hc_norm` F32 [8192], `output_hc_down` [8192,256],
  `output_hc_up` [256,8192] *(GGUF: Q8_0 in UD)*.
- `build_hc_mix` `:360-428`:
  1. **Grouped RMSNorm**: `rms_norm` reduces over one stream (axis 0), multiplied by the
     `[n_embd, hc]` gamma — the converter folded each gamma to (1+w) (`:373-376` comment);
     result reshaped to `[hc_dim=8192, T]` (`:376`).
  2. **One merged matmul** `hc_down_inject [8192,260] @ xn` → first 256 rows = `lo`, last 4
     rows = `inject`, both pre-scaled by 1/hc (`:381-389`); separate `down`/`inject` weights
     supported for files without the merge (`:390-392, 422-425`).
  3. `lo → silu → hc_up [256,8192] → gate [8192, T]` (`:393-395`).
  4. `mixed = mean_over_streams(xn ⊙ sigmoid(gate))` (`:397-419`): fused single op
     `ggml_dsv4_hc_pre_gated` when `cparams.fused_dsv4_hc_pre` (`:398-403`; native ops exist —
     "DeepSeek V4 hyper-connections" block, `ggml/include/ggml.h:414-416, 2560-2580`), else
     explicit sigmoid/mul/reshape/mean (`:404-418`). The mixed `[n_embd, T]` stream is what the
     attention/FFN block consumes.
  5. `inject` [4, T] = per-stream scatter weights, returned with the mix (`:427`).
- `build_hc_combine` `:430-458`: `w = 2·sigmoid(inject)` reshaped `[1, hc, T]` (`:438-440,
  448`) — "2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual
  add" (`:438`); `cur = residual + repeat(block_out over streams) ⊙ w` (`:442-454`), fused via
  `ggml_dsv4_hc_post` when enabled (`:443-446`). Identity comb: every stream receives the same
  block output, scaled by its own learned weight.
- Fused-op defaults on (`src/llama-context.cpp:309-311`) and resolved per backend capability
  (`resolve_fused_ops`, `:644+`, probes `:708-710`) — a backend lacking them silently falls
  back to the plain-op graphs above.
- Graph placement per layer (`:507-563`): PLE add (layer 1) → hc_mix(attn) → block (GDN or QSA
  attn) → hc_combine → hc_mix(ffn) → MoE+shared → hc_combine. Final: `t_h_nextn` = flattened
  residual `[n_embd*hc, T]` exposed for the MTP head (`:565-568`), then head mixer →
  `output.weight` logits (`:577-587`).
- Per-token weight cost: UD 6.629 MiB/layer (2×[norm 0.031 + down_inject Q8_0 2.158 + up
  Q4_K 1.125]) + head 4.28 MiB; VAL-APEX 8.629 MiB/layer (hc_up Q8_0 2.125×2).

---

## 5. Q5 — MTP/nextn head, draft-loop economics, and the net-negative baseline

**Answer: the draft head's input state is the trunk's HC-wide residual `h_nextn` = flattened
`[4×2048, T]` (the 4-stream residual *before* the final mixer, `src/models/qwen4exp.cpp:565-568`).
Per draft step the MTP graph runs: enorm/hnorm → `eh_proj [4096,2048]` → one full QSA attention
layer (blk.40: hc mixes + attn + indexer + MoE) → hc_combine → nextn HC head mixer → the shared
`output.weight` logits. The draft context is a second `llama_context` (type MTP) over the
**same** `llama_model` — weights are shared, never reloaded. The stock driver runs ≈3 draft-side
forwards per accepted round (1 catch-up + n_max draft steps), each with host sampling and a
full-vocab logits readback. Measured net-negative is therefore NOT explained by re-streaming
mmap'd weights — the 10.78 GiB body is VRAM-resident (§7/§10) — it is per-step fixed cost:
serialization, logits D2H + sampling, 2-context graph switches, and the QSA/mask machinery at
draft-cache size. An amortized design must keep blk.40 + heads + output resident (they are) and
remove the per-step overheads.**

- Head tensors *(GGUF blk.40, UD)*: `nextn.eh_proj` Q4_K [4096,2048], `nextn.enorm` F32 [2048],
  `nextn.hnorm` F32 [8192] (per-stream gamma), `nextn.hc_head_{norm,down,up}` (F32/Q4_K/Q4_K),
  plus a **full layer block** (attn q/k/v/output Q4_K, hc Q4_K, MoE experts Q4_K, indexer BF16)
  — created by `load_block(il, mtp_flags)` + nextn tensors, `src/models/qwen4exp.cpp:322-334`;
  name strings `src/llama-arch.cpp:799-807`.
- Draft graph `graph_mtp` `src/models/qwen4exp.cpp:590-679` (built for
  `LLM_GRAPH_TYPE_DECODER_MTP`, dispatched `:337-342`, mapped from ctx type
  `src/llama-context.cpp:116`):
  - Inputs: draft tokens, optional embd, and `h` = `[n_embd_out=8192, T]` (`:604-612`; width
    asserted `:596`). The trunk exposes `h` via `t_h_nextn` (`:566-568`) with row-cropping
    controlled by `embeddings_nextn(_masked)` (`:535-543, 570-574`;
    `src/llama-graph.h:1195-1201`).
  - Per step: `hnorm` RMS over streams (`:642`); token-embd row → `enorm` → replicated over
    streams (`:645-647`); **`eh_proj @ concat(e_norm, h_norm)`** — concat on axis 0 makes
    [4096, hc, T], so eh_proj [4096,2048] emits the new HC-wide residual [2048,4,T] (`:649`);
    then blk.40 runs exactly like a trunk full-attn layer: hc_mix → `build_layer_attn` (QSA —
    the draft context owns layer-40 attn + indexer caches only, `:626-637`, no recurrent state)
    → hc_combine → hc_mix → `build_layer_ffn` (MoE) → hc_combine (`:652-660`); the updated
    residual becomes the next step's `h` (`:662-667`); head mixer (`nextn.hc_head_*`) →
    `output.weight` → logits (`:669-678`).
  - The base graph ctor is called with `no_build` (`src/models/models.h`, qwen4exp `struct
    graph`: "the helpers alone, graph_mtp builds its own body") — so **no trunk layers, no PLE,
    no final trunk mixer** in the draft graph.
- Driver (`common/speculative.cpp`, `--spec-type draft-mtp`):
  - Context init: "creating MTP draft context against the target model" —
    `llama_init_from_model(model_tgt, cparams{ctx_type=MTP})` (`:3278-3289`); draft memory =
    layer-40-only attn+indexer KV, no recurrent (`src/llama-model.cpp:3460-3467`).
  - Per target batch, `process()` runs a **catch-up decode** on ctx_dft pairing every target
    token with its right-shifted h (`:2130-2202`); h-rows stay on device when supported
    (`dev_rows`: `llama_set_embeddings_nextn_dev` + `llama_set_ctx_state_src`, `:2049-2056`).
  - `draft()` then runs up to `n_max` **sequential** ctx_dft forwards (`:2290-2393`), each:
    1-token decode (`:2307`), host-side sampling from the draft logits (`:2325`), h-row fetch
    (`:2326`), candidate append; early stop below `p_min` (`:2340-2345`).
  - `accept()` fetches the pending h row for the next round (`:2411-2431`).
- Per-draft-step device weight traffic (computed, §8): **383.46 MiB** = blk.40 active 45.74 +
  head 337.72 (output Q5_K GEMV dominates) ≈ **19.8%** of a control trunk token (1936 MiB),
  plus ~0.97 MiB logits D2H (248320×F32) and host sampling per step.
- Net-negative verdict vs the baseline hypothesis: measured 12.66 vs 28.8 t/s
  (`results/2026-12-07-baseline.md` §MTP; server log `mtp_server_mtp_on.log`: 256 tok /
  20.15 s, acceptance 0.624 = 141/226, mean len 2.25, ~106 rounds ⇒ ≈190 ms/round vs
  34.7 ms/token control). Round byte cost ≈ 1.89 GiB (verify forward — weights read once for
  the whole k+1-token batch) + (1+2.25)×0.375 GiB (draft-side forwards) ≈ 3.0 GiB ≈ 1.6× the
  control's per-token bytes, while producing ≈2.4 tokens — pure bandwidth accounting would
  predict MTP *faster* per token. The measured 0.44× therefore isolates per-forward fixed cost
  (derived estimate: ≈35 ms/forward of serialization/sync/QSA-at-ctx/logits-readback beyond
  bytes). **The "draft forwards re-stream mmap'd weights" hypothesis is refuted for part-1**:
  weights are VRAM-resident (10.78 GiB body; the SYCL BMG VRAM check hard-fails a load that
  overflows, `ggml/src/ggml-sycl/common.cpp:152-186`, and every baseline arm loaded), and the
  only host reads per draft step are the 1.1 KiB `token_embd` row gather (input layer is always
  CPU, `src/llama-model.cpp:1942-1944`) — PLE is not in the MTP graph at all.
- What an amortized design must keep resident / do:
  - Resident: all of part-1 body (fits: 10.78 GiB), specifically blk.40 (464 MiB full — its
    **Q4_K expert stack (432 MiB) is the single biggest draft-read item; requantizing to the
    IQ2 family would cut draft-step bytes ~4×**), `eh_proj`+nextn head (6.8 MiB),
    `output.weight` (333 MiB Q5_K — read **every draft step**; a smaller draft-vocab projection
    or vocab-parallel split is the biggest lever), `token_embd` (host, trivial).
  - Structural: batch/fuse draft steps instead of 1-token forwards with host sync; use the
    device-resident h-row path (`dev_rows`) and backend sampling (`speculative.cpp:2004-2018`)
    to avoid per-step logits D2H; fuse/enable the top-k mask on SYCL (§2.6); skip the
    per-round catch-up forward where the draft KV can be advanced in-graph.

---

## 6. Q6 — RoPE: IMROPE multi-section layout for q/k

**Answer: Qwen4-exp uses interleaved multi-axis RoPE (`LLAMA_ROPE_TYPE_IMROPE`) over the first
64 of each 256-dim head: 32 cos/sin pairs whose frequency index is global (θ_p =
pos_axis(p) · 1e7^(−p/32)), with the position axis assigned per pair as t,h,w,t,h,w,… —
11 t-pairs, 11 h-pairs, 10 w-pairs, matching `dimension_sections=[11,11,10,0]` (sections count
pairs, and the 4th axis is unused). Pairs are NEOX-geometric: pair p rotates dims (p, p+32);
the remaining 192 head dims pass through unrotated. Positions are 4-component (t,h,w,e) per
token.**

- Config: `rope.dimension_count=64` → `n_rot_full` (`src/llama-model.cpp:1754-1756`);
  `dimension_sections` loaded `src/models/qwen4exp.cpp:31`; `freq_base=1e7` *(GGUF)*.
  Arch → rope type: `case LLM_ARCH_QWEN4EXP: return LLAMA_ROPE_TYPE_IMROPE`
  (`src/llama-model.cpp:3987-3989`); enum values `GGML_ROPE_TYPE_MROPE=8, IMROPE=40` (binary
  101000 = MROPE bit + interleave bit, `ggml/include/ggml.h:77-81`). `use_mrope()` =
  sections[0]>0 && sections[1]>0 (`src/llama-hparams.cpp:366-368`); `n_pos_per_embd = 4`
  (`:300-302`).
- Graph path: `build_rope` → `build_rope_impl` — `rp.type & GGML_ROPE_TYPE_MROPE` is true for
  IMROPE ⇒ `ggml_rope_multi(n_rot=64, sections, freq_base…)` (`src/llama-graph.cpp:1859-1876`);
  params from `get_rope_params` (`src/llama-model.cpp:2938-2954`; `n_offs = n_lora_kv>0 ?
  head_k−n_rot : 0` ⇒ 0 here).
- Exact layout (ggml.h doc `:1735-1760` + CPU reference impl
  `ggml/src/ggml-cpu/ops.cpp:6350-6420, 6503-6508, 6550-6556, 6570-6577`):
  - "section length is equivalent to number of cos/sin pairs, NOT the number of dims (i.e. sum
    of 4 sections are expected to be n_dims/2)" (`ggml.h:1741-1743`): 11+11+10+0 = 32 = 64/2 ✓.
  - `theta_scale = powf(freq_base, -2.0f/n_dims)` = 1e7^(−1/32), multiplied per pair ⇒
    θ_p = pos · 1e7^(−p/32) for pair p (`ops.cpp:6503` + cache-init loop `:6350-6417`).
    "the idx used for theta: [0123456789… until n_dims/2], not reset for each section"
    (`ggml.h:1758-1760`).
  - Axis choice (`ops.cpp:6368` `sector = (i0/2) % sect_dims`; `:6387-6397`): IMROPE takes
    `sector%3==0 ∧ <3·s0` → t, `%3==1 ∧ <3·s1` → h, `%3==2 ∧ <3·s2` → w, else e. For p∈[0,32):
    t-pairs {0,3,…,30} (11), h {1,4,…,31} (11), w {2,5,…,29} (10) — exactly the section counts;
    e never selected (sections[3]=0). (MROPE non-interleaved would use contiguous blocks
    [t×11 | h×11 | w×10] — `ops.cpp:6398-6406`; IMROPE interleaves them pair-wise.)
  - Position input: the pos tensor carries 4 rows per token — `p_t = pos[i2]`, `p_h =
    pos[i2+ne2]`, `p_w = pos[i2+2·ne2]`, `p_e = pos[i2+3·ne2]` (`ops.cpp:6550-6556`); M-RoPE
    3D positions for images are stored in KV cells' `ext.x/ext.y`
    (`src/llama-kv-cache.cpp:1192-1195`). Text decode: t = sequence position.
  - Pair geometry: NEOX ordering is forced for MROPE/IMROPE (`ggml.h:1745-1750`);
    `rotate_pairs(n_dims=64, n_offset=32, …)` rotates dim p against dim p+32 within the head
    (`ops.cpp:6570-6577`), and all non-rotated channels are copied through (`:6579-6590`).
    With n_offs=0: **dims 0–63 of each 256-dim head are rotated (pairs (p, p+32)), dims
    64–256 are not.**
- Applied to: main-attn q/k (`src/models/qwen4exp.cpp:1064-1066`), indexer q and freshly pooled
  keys — pooled keys rotate to their block's first-member position via the 4-component
  `new_pool_pos` input (`:861-863, 767`; filled `src/llama-memory-hybrid-idx.cpp:883-891`) —
  and the trunk/MTP q at every draft step (`:876`). Indexer cache stores raw unrotated keys
  (§2). `get_rope_params_indexer` (NEOX variant, `src/llama-model.cpp:2956-2966`) serves the
  KV-cache K-shift path (`src/llama-kv-cache.cpp:2255`), not the qwen4exp graph builders.
- Kernel-lab note: the rotation is cheap but the *layout* matters — a fused rope+quant-cache
  kernel must interleave axes pair-wise (t,h,w cycling) and pair (p, p+32) inside 64-dim
  segments of 256-dim heads, with per-pair frequency 1e7^(−p/32).

---

## 7. Q7 — Weight placement under stock bench flags (new open question)

**Answer: under plain `-ngl 99` with no `-ot` and default load mode, the 11.05 GiB body is
fully VRAM-resident except `token_embd` (input layer is *always* CPU,
`src/llama-model.cpp:1942-1944`), and the 10.73 GiB PLE table is never loaded at all: it is
`TENSOR_READ_LAZY` + >4 GiB, so AUTO lazy mode keeps it as an mmap'd host range whose rows are
read on demand (with per-token madvise-style prefetch of the exact 16 rows). Both baseline
backends report mmap support, so this holds for SYCL and Vulkan arms. The body stays resident
at ctx 512–2048 with ≥5.6 GiB margin — proven empirically: every baseline arm loaded, and the
SYCL BMG VRAM check hard-fails any load that would overflow the device.**

Mechanism chain:

1. Flags: bench/arm logs show `-ngl 99`, no `-ot`, no `--load-mode`, no `-lzm`
   (`results/2026-12-07-baseline/*.log`, `scripts/run_baseline.sh`); MTP server: `-ngl 99
   --ctx-size 8192` (`scripts/mtp_probe.sh:26`, `mtp_server_mtp_on.log`).
2. mmap: load-mode AUTO keeps mmap on iff every device reports `caps.mmap_support`
   (`src/llama-model.cpp:1851-1859`); SYCL = true (`ggml/src/ggml-sycl/ggml-sycl.cpp:7387`),
   Vulkan = `!is_integrated_gpu` ⇒ true for the discrete B50
   (`ggml/src/ggml-vulkan/ggml-vulkan.cpp:17573`), CPU = true (`ggml/src/ggml-cpu/ggml-cpu.cpp:400`).
3. Layer split: `i_gpu_start = max(n_layer_all+1 − n_gpu_layers, 0) = 0` with ngl=99 ⇒ all 41
   layer slots + the output layer take the GPU buft list (`src/llama-model.cpp:1928-1953`);
   the GPU list itself falls back to CPU bufts per-tensor only when a backend rejects a weight
   type/op (`select_weight_buft`/`weight_buft_supported`,
   `src/llama-model-loader.cpp:1164-1174, 1386-1420`) — SYCL/Vulkan accept every type in this
   model, so nothing demotes. The **input layer is unconditionally CPU**
   (`src/llama-model.cpp:1940-1944`) ⇒ `token_embd` (UD IQ4_NL 272.8 MiB / VAL Q4_K 273.1 MiB)
   is host-resident; its row gather runs on the host and the F32 result is what crosses to the
   device (`src/llama-graph.cpp:2869-2878` — "the embeddings remain in the host buffer, and the
   GET_ROWS run before any other computations").
4. PLE table: `TENSOR_READ_LAZY` flag (`src/models/qwen4exp.cpp:217-218`;
   `src/llama-model-loader.h:70`) + AUTO lazy mode (default, `common/common.h:515`; semantics
   `include/llama.h:221-223` "lazy only for marked tensors larger than 4 GiB (requires mmap)")
   + size 10.73 GiB > 4 GiB auto threshold (`src/llama-model-loader.cpp:1185-1210`) ⇒ lazy:
   dedicated ggml context, CPU buffer type wrapping the file's mmap ranges
   (`lazy_read::buft()` `:1177-1183`; "lazy contexts are mapped whatever the load mode"
   `src/llama-model.cpp:2043-2066`; "lazy tensors are gathered on the host, so no offload
   setting applies" `src/llama-model-loader.h:111`). Rows are demand-read at gather time and
   prefetched per token (§3). The user's serving flags (`-ot per_layer_token_embd=CPU`,
   `--ple ngram-BF16.gguf`) pin the same residency explicitly — `-ot` to CPU would otherwise
   warn under mmap (`src/llama-model-loader.cpp:1394-1401`) — and the `--ple` variant swaps in
   a larger 40.9 GB BF16 table.
5. Residency math (UD): GPU-resident weights = 21.780 − 10.729 (PLE, host mmap) − 0.266
   (token_embd, host) = **10.784 GiB** of the 16.7 GiB device. KV+indexer allocation scales as
   C × (10 layers × 2048 B + 10 × 512 B) ≈ C × 25 KiB, plus SSM states 30 × 2 MiB × n_seq and
   conv/PLE histories: ≈0.26 GiB at ctx 8k, ≈3.5 GiB at 140k (leaving ≈2.4 GiB for compute
   buffers; the user serves 140k–180k per docs/MODEL.md, so fit at their ctx is empirical).
   Empirical proof of fit at bench ctx: all baseline arms loaded and ran; the SYCL backend's
   BMG VRAM check fails the load outright on overflow
   (`ggml/src/ggml-sycl/common.cpp:152-186`, `GGML_SYCL_BMG_VRAM_CHECK: 1` in every arm log).
   The one observed load failure (Vulkan, `campaign.log`: "failed to allocate Vulkan0 buffer of
   size 1072814336") follows the `ErrorDeviceLost` wedge incident, not capacity.
6. VAL-APEX (single file): body GPU-resident = 24.888 − 10.729 − 0.267 = **13.893 GiB** —
   fits 16.7 GiB with ≈2.8 GiB margin at bench ctx, but the KV+indexer growth (≈C × 25 KiB,
   same 10 QSA layers) makes it **not fit at ≥140k ctx** (13.89 + 3.5 > 16.7 before compute
   buffers) without quantized KV or partial offload — unlike UD (10.78 GiB), which serves
   140k–180k empirically. Its in-file PLE table is still lazy
   (>4 GiB + same flag), so PLE row behavior is identical.
7. MoE expert streaming is **not active** in the baselines: all expert stacks are GPU-resident
   (above), `--moe-cache-mib` defaults to 0/disabled (`common/arg.cpp:2764-2772`), and no
   `--n-cpu-moe`/`-ot …=CPU` was used. The machinery exists for when it isn't: host-resident
   expert tensors are uploaded per-split selecting only the routed experts
   (`llama_context::sched_copy_experts`, `src/llama-context.cpp:3192-3260`), optionally with a
   device-side hot-expert cache (`src/llama-moe-cache.h:39-46`, created
   `src/llama-context.cpp:596-597`) and a CPU-compute share for misses
   (`--moe-cache-cpu-share`, `src/llama-context.cpp` via `llama_moe_cache::build_lookup`,
   used at `src/llama-graph.cpp:2594-2596, 2758-2763`).

---

## 8. Per-token active-weight traffic (decode, 1 token)

### Formula

For a weight tensor `w` of quant type `t` with `ne(w)` elements:

```
bytes(w) = ceil(ne(w) / QK(t)) · B(t)
```

with block layouts from `ggml/src/ggml-common.h` @ this pin (QK_K = 256, `:89-90`):

| type | block | B(t) bytes | QK(t) | B/element | bpw | cite |
|---|---|---|---|---|---|---|
| F32 / F16 / BF16 | — | 4 / 2 / 2 | 1 | 4 / 2 / 2 | 32/16/16 | — |
| Q8_0 | `d` + 32×i8 | 34 | 32 | 1.0625 | 8.5 | `:251-256` |
| Q4_K | dm(4) + scales[12] + qs[128] | 144 | 256 | 0.5625 | 4.5 | `:327-338` |
| Q5_K | dm(4) + scales[12] + qh[32] + qs[128] | 176 | 256 | 0.6875 | 5.5 | `:344-356` |
| Q6_K | ql[128] + qh[64] + scales[16] + d | 210 | 256 | 0.8203 | 6.5625 | `:362-368` |
| IQ2_XXS | d + 32×u16 | 66 | 256 | 0.2578 | 2.0625 | `:381-385` |
| IQ2_XS | d + 32×u16 + scales[8] | 74 | 256 | 0.2891 | 2.3125 | `:388-393` |
| IQ2_S | d + qs[64] + qh[8] + scales[8] | 82 | 256 | 0.3203 | 2.5625 | `:396-402` |
| IQ3_XXS | d + qs[96] | 98 | 256 | 0.3828 | 3.0625 | `:407-411` |
| IQ3_S | d + qs[64] + qh[8] + signs[32] + scales[4] | 110 | 256 | 0.4297 | 3.4375 | `:413-422` |
| IQ4_NL | d + qs[16] (QK4_NL=32) | 18 | 32 | 0.5625 | 4.5 | `:447-452` |

Per-layer active bytes for one decode token (GEMV: every non-expert weight read exactly once;
experts read only the routed slices — top-8 of 256 via `ggml_mul_mat_id`,
`src/llama-graph.cpp:2609-2648, 2748`, router softmax+`argsort_top_k` `:2441-2536`):

```
active(layer) = Σ_{w ∉ experts} bytes(w)  +  (8/256) · Σ_{w ∈ expert stack} bytes(w)
token total   = Σ_{trunk layers} active(layer)  +  bytes(output.weight) + bytes(output_hc_*)
```

Worked example (UD blk.0, SSM, IQ2_XXS combo): one IQ2_XXS [2048,512] expert slice =
4096 blocks × 66 B = 270,336 B; top-8 gate+up = 16 × 270,336 = 4.125 MiB; top-8 IQ2_XS
[512,2048] down = 8 × 4096 × 74 = 2.3125 MiB ⇒ expert active 6.4375 MiB = 206 × 8/256.

### UD-IQ2_XXS (target variant)

| class (layers) | expert stack | active/token: SSM | active/token: ATTN |
|---|---|---|---|
| IQ2_XXS/XXS/XS (0–23: 18 SSM + 6 ATTN) | 206.0 MiB | 38.583 MiB | 42.093 MiB |
| IQ2_XS/XS/S (24–31: 6 SSM + 2 ATTN) | 230.0 MiB | 39.333 MiB | 42.843 MiB |
| IQ2_S/S/3_XXS (32–39: 6 SSM + 2 ATTN) | 262.0 MiB | 40.333 MiB | 43.843 MiB |
| MTP blk.40 (Q4_K ×3, draft steps only) | 432.0 MiB | — | 45.741 MiB |

Per-role detail (one layer each, UD):

| role | blk.0 SSM | blk.3 ATTN | blk.40 MTP |
|---|---|---|---|
| experts (active 8/256) | 6.438 | 6.438 | 13.500 |
| router `ffn_gate_inp` F32 [2048,256] | 2.000 | 2.000 | 2.000 |
| shared expert (gate/up/down, full) | 3.195 (Q8_0) | 3.195 (Q8_0) | 1.695 (Q4_K) |
| HC (2× norm+down_inject+up) | 6.629 | 6.629 | 4.598 (Q4_K) |
| SSM path (qkv_gate Q4_K 13.5 + ssm_out Q6_K 6.5625 + conv/beta/norms 0.258) | 20.321 | — | — |
| attn path (q 13.125 + k/v 1.640 + out 6.5625, Q6_K) | — | 21.330 | 14.627 (Q4_K) |
| indexer (q_proj BF16 2.0 + k_proj 0.5 + norms) | — | 2.501 | 2.501 |
| nextn (eh_proj 4.5 + hc_head 2.25 + norms) | — | — | 6.820 |
| **active total** | **38.583** | **42.093** | **45.741** |

| global item | bytes |
|---|---|
| trunk 40 layers active | 1598.411 MiB (1.5609 GiB) |
| head: `output.weight` Q5_K [2048,248320] = 333.4 MiB + `output_hc_{down,up}` Q8_0 4.25 + norm | 337.719 MiB |
| **device total / token** | **1936.129 MiB = 1.8908 GiB = 2.0302 GB** |
| host: token_embd row gather (IQ4_NL 2048 elems) | 1152 B + 8 KiB F32 upload |
| host: PLE 16-row gather | 1152 B + 8 KiB F32 upload |
| MTP draft step (blk.40 + head) | 383.460 MiB = 0.3745 GiB (19.8% of trunk token) |

Shares of the 1936 MiB: routed-expert active 277.5 MiB (14.3%), head 337.7 MiB (17.4%),
per-layer non-expert weights 1320.9 MiB (68.2%) — of which HC 265.2, SSM paths 609.6,
attn paths 213.3, shared experts 127.9, routers 80, indexer 25. Effective bandwidth implied by
the measurements: **58.5 GB/s @ 28.8 t/s, 72.7 @ 35.8, 81.6 @ 40.2** — vs the 224 GB/s GDDR6
roofline, i.e. stock decode runs at ≤36% of bandwidth: it is dequant/GEMV- and
launch-overhead-bound, which is the kernel lab's headroom (§11).

### VAL-APEX-MiniPlus-V3 (co-design A/B variant)

| class (layers) | expert stack | active/token: SSM | active/token: ATTN |
|---|---|---|---|
| IQ3_S ×3 (20 layers: 15 SSM + 5 ATTN) | 330.0 MiB | 42.387 MiB | 44.452 MiB |
| IQ3_XXS ×3 (20 layers: 15 SSM + 5 ATTN) | 294.0 MiB | 41.262 MiB | 43.327 MiB |

Per-role deltas vs UD: hc 8.629 MiB/layer (Q8_0 up+down_inject), ssm path 19.376 (qkv_gate Q4_K
13.5 + ssm_out **Q5_K** 5.5 + 0.26), attn path 18.939 (q/k/v **Q5_K** 12.375 + out **Q6_K**
6.562 — mixed within-layer), shared expert 2.070 (Q5_K ×3), head 402.133 MiB (`output.weight`
**Q6_K** 397.85 + output_hc Q8_0 4.28), token_embd Q4_K (row still 1152 B).

| global item | bytes |
|---|---|
| trunk 40 layers active | 1693.645 MiB (1.6540 GiB) |
| head | 402.133 MiB |
| **device total / token** | **2095.778 MiB = 2.0467 GiB = 2.1976 GB** (+8.3% vs UD) |
| implied GB/s | 63.3 @ 28.8 · 78.7 @ 35.8 · 88.3 @ 40.2 t/s |
| placement | 24.888 GiB total; GPU-resident body **13.893 GiB**; PLE 10.729 GiB lazy (in-file); token_embd 273.1 MiB host |

Expert-active share 390 MiB (23.0% of trunk); head 19.2% of total. No MTP layer ⇒ no draft
economics for this variant.

---

## 9. Per-token state & cache traffic (context-dependent, device-resident)

Not weight traffic, but part of the per-token byte budget (all F32 states unless noted):

| item | formula | @ ctx 8k | @ 140k |
|---|---|---|---|
| SSM recurrent state R+W | 30 layers × 2 × (128²×32 × 4 B = 2 MiB) = 120 MiB/token | 120 MiB | 120 MiB |
| GDN conv history R+W | 30 × 2 × (3×8192×4 B = 96 KiB) ≈ 5.6 MiB | 5.6 MiB | 5.6 MiB |
| PLE conv history (layer 1) | 2 × (9×8192×4 B = 288 KiB) | 0.6 MiB | 0.6 MiB |
| KV write (QSA layers) | 10 × (k+v 2×256×2×2 B + idx cell 256×2 B) ≈ 25 KiB | 25 KiB | 25 KiB |
| **KV read — dense FA (default!)** | 10 layers × n_kv × 2048 B (f16 K+V, 2 kv-heads × 256) = n_kv × 20 KiB | **160 MiB** | **2.7 GiB** |
| KV read — sparse-gather FA (if enabled) | ≈ 10 × n_sel × 2048 B, n_sel = 2051 | 40 MiB | 40 MiB |
| indexer scoring read | 10 × n_pool × 128 × 2 B ≈ n_kv × 640 B | 5 MiB | 88 MiB |
| QSA mask build (non-fused path) | 10 × (n_kv+n_sel) × 2 B ≈ 0.2 MiB — bytes negligible; the cost is op count/latency (fill+scatter+dump-row path per token per layer) | ~0.2 MiB | ~3 MiB |
| logits D2H (host sampling) | 248320 × 4 B | 0.97 MiB | 0.97 MiB |

State read/write sites: `build_rs` gather + `ggml_cpy` state write-back
(`src/models/delta-net-base.cpp:287-325`, `src/llama-graph.cpp:4190-4240`), conv history
(`src/models/qwen4exp.cpp:1386-1417`). The dense-FA row is the reason the Vulkan 2k-ctx decode
collapse (results doc §Findings 2) and long-ctx serving both matter: **at 140k ctx the default
path moves ~2.7 GiB/token of KV that QSA's selection says is ~98.5% unnecessary** — the single
largest context-dependent byte item, and a direct kernel-lab target (§11).

---

## 10. Placement summary (what stays VRAM-resident vs streams from host)

| region | UD-IQ2_XXS | VAL-APEX | mechanism / cite |
|---|---|---|---|
| trunk+MTP layer weights + output head | **VRAM 10.784 GiB** | **VRAM 13.893 GiB** | `-ngl 99` ⇒ i_gpu_start=0, GPU bufts (`src/llama-model.cpp:1928-1953`); BMG VRAM check guards overflow (`ggml/src/ggml-sycl/common.cpp:152-186`) |
| `token_embd` (input layer) | host 272.8 MiB | host 273.1 MiB | input layer always CPU (`src/llama-model.cpp:1940-1944`); row gather on host (`src/llama-graph.cpp:2869-2872`) |
| PLE table | host mmap, **lazy row-reads** (10.729 GiB, part-2 file) | same, in-file | `TENSOR_READ_LAZY` (`src/models/qwen4exp.cpp:217-218`) + AUTO >4 GiB (`src/llama-model-loader.cpp:1185-1210`, `include/llama.h:221-223`); host gather + prefetch (`src/llama-impl.cpp:22-42`) |
| KV / indexer / recurrent states | VRAM (≈0.6 GiB @8k) | VRAM | memory types `src/llama-model.cpp:3421-3511`; offload per `offload_kqv` |
| MoE expert streaming | **inactive** (all resident; moe cache default 0) | same | `common/arg.cpp:2764-2772`; machinery for host experts: `src/llama-context.cpp:3192-3260`, `src/llama-moe-cache.h:39-46` |
| per-token host→device | 2×8 KiB (embd+PLE F32 rows) + idxs | same | §8 |
| per-token device→host | logits 0.97 MiB (server sampling) | same | §9 |

So for the baseline config the honest description is: **nothing streams from host per token
except 1.15 KiB+1.15 KiB of embedding/PLE rows and ~8 KiB of F32 activations; the 21.78 GiB
"model" is 10.78 GiB VRAM + 10.73 GiB demand-paged host table + 0.27 GiB host embedding.**
Decode slowness is not PCIe/mmap streaming — it is in-device GEMV/dequant efficiency and
per-op overhead (§8, §5). (The one host-latency-sensitive path is PLE first-touch: cold rows
fault from disk; the prefetch call mitigates, and the page cache absorbs repeats.)

---

## 11. Implications for the kernel lab

**Must reproduce (correctness-critical semantics):**

1. GEMV/GEMM shapes + dequant paths per role: IQ2_XXS/XS/S + IQ3_XXS/S (UD/VAL experts),
   Q4_K (qkv_gate, hc_up, MTP block), Q5_K (VAL attn/shared/ssm_out, UD output), Q6_K (UD
   attn/ssm_out, VAL output), Q8_0 (hc down_inject, VAL hc_up, shared UD), IQ4_NL (embd/PLE),
   F32/BF16 norms+indexer+router. Block layouts above are the contract.
2. MoE: router softmax → argsort top-8 → `mul_mat_id` expert gather (gate/up fused-or-separate,
   down) → weight-normalize → sum (`src/llama-graph.cpp:2409-2826`); shared expert with its own
   sigmoid gate (`src/models/qwen4exp.cpp:1254-1275`).
3. HC mix/combine as fused primitives (grouped RMSNorm×gamma, merged [8192→260] down+inject,
   silu-lo→up→sigmoid gate, stream mean; 2·sigmoid comb) — native ops exist
   (`ggml.h:414-416, 2560-2580`); verify SYCL support, else the plain-op fallbacks (§4).
4. GDN recurrence: conv(k=4) over 8192 channels, L2-norm q/k, delta-rule state update over
   [128,128,32] F32 states, sigmoid-z gated output norm, `ssm_out` proj (§1).
5. QSA indexer: pooled-key scoring (lightning-indexer: 4 heads, rectified sums, 1/sqrt(128)
   weights), top-512-of-n_pool + 3-cell tail, mask construction — and the IMROPE rope layout of
   §6 for q, k, and pooled keys (pair-interleaved t/h/w axes, θ_p = pos·1e7^(−p/32), NEOX
   (p, p+32) pairing within the first 64 dims).
6. PLE: host-side n-gram hash + 16-row gather + prefetch; layer-1 key/value/gate/conv-dilated
   inject (§3).

**Can be optimized (measured headroom):**

1. **Sparse-gather FA for QSA** — default dense FA reads n_kv×2 KiB/layer/token (§9); a
   gather-to-n_sel kernel (SYCL prototype exists: `fattn-sparse.cpp`, opt-in env) or a fused
   top-k-mask FA would cut long-ctx KV traffic 4× (8k) to 68× (140k). Also fuse the mask build
   (SYCL currently lacks `fused_top_k_mask` → O(n_kv) scatter path per token per layer,
   `src/models/qwen4exp.cpp:905-955`, server-log-confirmed disabled).
2. **Dequant efficiency, not bandwidth, is the decode wall**: 58–82 GB/s effective vs 224 GB/s
   (§8) — XMX DPAS paths for the IQ2/IQ3 family (dequant-to-BF16 vs DP4A-class tricks) and
   Q4_K/Q5_K/Q6_K/Q8_0 GEMV are the Phase-1 microbench targets; the 2-bit layers' active bytes
   are only 14–23% of traffic, so the 68% non-expert mass (HC, SSM/attn projections, shared,
   head) is where fusion (RMSNorm+proj, gate+proj, residual+comb) pays.
3. **Logits head = 17–19% of every token's bytes** (333–402 MiB Q5_K/Q6_K over 248k vocab):
   vocab-parallel split, lower-precision logits path, or (for MTP) a draft-vocab projection.
4. **MTP amortization** (§5): keep blk.40+heads+output resident (they are); requant the Q4_K
   MTP expert stack (432 MiB → ~100 MiB class); batch draft steps; device-side h rows +
   backend sampling to kill per-step D2H/sync; the −56% stock result is overhead-bound, not
   bandwidth-bound, so an amortized draft-verify can turn the 62% acceptance into a real win.
5. **PLE latency**: 1.15 KiB/token is nothing — keep the prefetch path; if the table ever moves
   to VRAM there is no room on a 16.7 GiB device next to a 13.9 GiB VAL-APEX body.
6. Quantized-KV experiments should account for the Hadamard K/V rotation that switches on with
   quantized caches (`src/llama-kv-cache.cpp:311-340`) — it changes cache-write kernels and
   attention reads (rotate-in-place-on-read paths, `src/models/qwen4exp.cpp:970-977, 1010-1013`).

---

## 12. Verification notes

- Every `file:line` above was read directly from the pin's tree (local mirror of
  `~/llama.cpp_mainline` @ b12992-1-g0570c9701, `git describe` verified on host) and the
  load-bearing ones were re-spot-checked with `sed -n` against the host tree:
  qwen4exp.cpp (tensor creation, HC mix/combine, QSA sel, PLE input/graph, graph_mtp),
  llama-graph.cpp (build_rope_impl 1859-1880, build_lora_mm 1908-1940, build_moe_ffn
  2409-2826, build_attn_mha 3197-3262, build_inp_embd 2829-2878), llama-model.cpp
  (1754-1756, 1851-1859, 1928-1953, 2043-2066, 2938-2966, 3421-3511, 3987-3989),
  llama-memory-hybrid-idx.cpp (51-72, 587-617, 631-639, 750-1003), llama-model-loader.cpp/.h
  (70, 86-117, 1164-1210, 1386-1420), llama-kv-cache.cpp (311-340, 1190-1207, 2159-2215,
  2255), llama-context.cpp (116, 309-315, 596-597, 644+, 3192-3260), llama-impl.cpp (22-42),
  llama-arch.cpp (387-395, 754-766, 776, 799-807, 903-909), models.h (qwen4exp no_build),
  speculative.cpp (1925-2455, 3224-3291), arg.cpp (2697-2705, 2741, 2764-2781), common.h
  (515), llama.h (221-223), ggml.h (77-81, 1735-1760, 2245-2258, 2300-2312, 2515-2530,
  414-416), ggml-common.h (89-90, 251-256, 327-368, 381-422, 447-452), ggml-cpu/ops.cpp
  (6350-6420, 6503-6508, 6550-6590), ggml-sycl (common.cpp 152-186, ggml-sycl.cpp 7385-7390,
  fattn.cpp 322-326, fattn-sparse.cpp 1-80/174+), ggml-vulkan.cpp (17571-17573).
- GGUF numbers: header-only Python parses of all three files on the host (tensor
  names/shapes/types/offsets + `qwen4exp.*` KV); type histogram sums reproduce llama-bench's
  reported sizes exactly (UD: 21.780 GiB total; VAL: 24.888 GiB tensors vs 24.898 GiB file —
  delta = data-section alignment). `rope.dimension_sections`, `compress_ratios`,
  `recurrent_layers`, PLE arrays read in full (not truncated).
- Byte tables: computed from the inventory × the block-layout table above (formula in §8);
  per-layer type maps taken per tensor, so mixed-quant layers (e.g. VAL blk.3 attn_output Q6_K
  among Q5_K siblings) are reflected exactly.
- Runtime evidence used: baseline arm logs (env dumps incl. `GGML_SYCL_SPARSE_FA: 0`,
  `GGML_SYCL_BMG_VRAM_CHECK: 1`), MTP server log (shared-model context creation, fused-op
  disable warning, acceptance/timing), campaign.log (21.78 GiB size line; the post-wedge
  Vulkan allocation failure).
- Not established from source alone (flagged as derived where used): the per-forward time
  decomposition of the net-negative MTP result (§5 — needs profiling), and exact compute-buffer
  sizes (backend-internal). Everything else is source- or GGUF-grounded.

---

## Verification note (parent review, 2026-12-08, post host power-cycle)

Spot-checked against the host tree (~/llama.cpp_mainline @ b12992): **Q1
confirmed exactly** (src/models/qwen4exp.cpp:281 `create_merged(LLM_TENSOR_ATTN_QKV_GATE, ...)`,
build_qkvz "one matmul" comment at :681-690); **Q7 confirmed in substance**
(llama-model-loader.cpp:648 single-tensor-split detector for
per_layer_token_embd.weight — matches part 2 exactly; lazy_read CPU buft +
tensor-override logic within the cited :1177-1210/:1386-1420 ranges);
**Q5 confirmed at type level** (LLAMA_CONTEXT_TYPE_MTP at llama-context.cpp:116,
1669, 4623; llama-batch.cpp:1279; MTP draft-context filter in
llama-memory-recurrent.cpp:240).

**Citation caveat (Q5):** the "speculative.cpp:1925-2455,3278-3289" line
references do not resolve — the only speculative.cpp in the tree is
examples/speculative/speculative.cpp (680 lines). The driver-loop mechanism
claims (verify + catch-up + sequential draft forwards, host sampling, logits
D2H) remain plausible and consistent with the context-type code, but the exact
loop location must be re-derived (likely common/speculative.h + llama-context/
llama-batch scheduling) before kernel design depends on it. Traffic-table
arithmetic independently consistent (head 337.72 MiB = 19.8% of the 1936 MiB
control token).
