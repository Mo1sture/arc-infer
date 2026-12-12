# OPTIME DISCOVERY ROWS — filling the 50 UNMEASURED role classes

**Lane**: optime/discovery-rows (steering option 4, user-approved queue 2026-12-12)
**Worktree**: ~/arc-infer-wt/optime-discovery (branch off master b479b8e)
**Host**: gpu-host (Arc Pro B50 16GB, xe driver, KVM guest) — GPU owner lane
**Sibling**: quality-axis-tiers (CPU-only) — ps-check before every batch, sibling_active stamped per row
**Status**: SKELETON — record grows in small commits (in progress)

## Mission

Gate#2 of the converter vetting (results/converter-vetting/ud-iq2_xxs_vetting_20261208.md,
2026-12-08) is PASS-CONDITIONAL: 0 GAP, but **50 UNMEASURED role classes** (595 tensors)
= the knowledge-gap list. This lane measures each with GGML_SYCL_OPTIME per-op device
timing on the UD-IQ2_XXS artifact, re-runs scripts/vet_dispatch_coverage.py, and records
UNMEASURED -> MEASURED transitions. Discovery data, NOT product verdicts — no t/s
product claims from these rows.

## Method (carried from the pathology investigation)

- Instrument: `GGML_SYCL_OPTIME=1` drain-based per-op timing patch (RAII guard in
  `ggml_backend_sycl_graph_compute_impl`; queue-drain ctor/dtor + host wall — the v1
  empty-event bracket measured ~0 on oneAPI 2026.1 dpct default_queue). Method found
  the 1319x bf16-GEMV dispatch gap; see
  results/2026-12-08-tier-envelope/pathology-investigation/optime/FINDINGS.md.
- **s1 extension (this lane)**: the 2026-12-08 patch logged src0 only; the norm/bias
  weight classes (vector_1d role class) are consumed as **src1** of their ops, so they
  were never attributable. This lane extends the guard to log `s1=<name> t1=<type>` and
  the aggregator attributes weight-role rows from src1 (ops whose src1 is a weight:
  RMS_NORM-family + bias adds). MUL_MAT src1 = activation (not a weight) — filtered by
  name pattern (.weight/.bias suffix + ssm_a).
- Bench: tg128 `-p 0 -n 128 -r 1 -ngl 99` (+ `-fa 1` as the 2026-12-08 campaign;
  sparse-FA master is now ON but inert at kv=128 < 5120). MTP-head classes (blk.40.* +
  nextn.*) measured in a separate `--spec-type draft-mtp` server run (idle in the
  plain-census graph).
- Bias notes carried: serialized-drain floor ~20-80 us/op common-mode; ratios robust,
  absolutes inflate ~1.2-2x; same-window comparisons are the valid claim.

## Stack

- Base tree: ~/llama.cpp_mainline @ b2f3b8b0d + W4 working-stack mods; build-sycl
  libggml-sycl.so.1.2.0 = **f38354fdd13ecff1** (W4-flipped base, optime guard present,
  built 2026-12-12T08:01Z). Pass-1 rows: this build as-is (s0-only guard).
- s1 build: tree copy + guard extension, build-s1/ (TBD: sha + build stamp).
- Model: ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf (full split set loads;
  PLE part-2 lazy/host-resident).
- Aggregator: op_aggregate.py + s1 extension (this lane's copy in raw/).

## Window discipline (band honesty)

- Probe before every run: sha256-1GB (`head -c 1G /dev/urandom | sha256sum`), QUIET
  = 2 consecutive <=6.2s; MARGINAL <=8.7, DEGRADED <=13.0, CONTENDED >13.0 — stamped
  per run/row, honest stamps preferred over forced rows.
- Sibling ps-check (bracket patterns) before every batch; sibling_active=yes/no per row.
- Fresh OUT dir per attempt on host (~/arc-infer-optime-discovery/), never clobber.

## Rows (50 UNMEASURED classes — fills as measured)

Convention: GB/s computed from EXACT GGUF tensor bytes (dims x type-table bpp,
scripts/data/ggml_type_sizes.json) x calls/tok, over the per-token MEDIAN (steady
state) — the 2026-12-08 matrix's group-budget GB/s under-reported (e.g. attn_q old
"19.47 GB/s" vs exact-byte 144.8); exact bytes are the honest convention for these
rows. Per-call medians carry the serialized-drain floor (~20-80 us common-mode).
Window stamps: P1 = pass-1 run (2026-12-12T16:21-16:23Z, build-sycl f38354fdd13ecff1,
s0-only guard): pre-probe 8.91/10.84/10.45s (DEGRADED — own rsync copy co-tenant),
post 6.89/6.88s (MARGINAL); sibling_active=no (ps-clean); ratios valid, absolutes
inflate ~1.2-2x (known bias). No t/s product claims.

### Pass-1 measured (15 classes — s0 MUL_MAT/MUL_MAT_ID dispatch, P1 window)

| role class | type | shape | op | c/tok | med us/call | tok med ms/tok | exact MiB/tok | GB/s (tokmed) | candidate |
|---|---|---|---|---|---|---|---|---|---|
| blk.N.attn_q.weight x10 | Q6_K | [2048x8192] gemv_large | MUL_MAT | 10.08 | 96 | 0.958 | 132.3 | 144.8 | FAST |
| blk.N.attn_k.weight x10 | Q6_K | [2048x512] gemv_small_n | MUL_MAT | 10.08 | 26 | 0.267 | 8.3 | 32.5 | FAST (floor-bound) |
| blk.N.attn_v.weight x10 | Q6_K | [2048x512] gemv_small_n | MUL_MAT | 10.08 | 27 | 0.293 | 8.3 | 29.6 | FAST (floor-bound) |
| blk.N.attn_output.weight x10 | Q6_K | [4096x2048] gemv_large | MUL_MAT | 10.08 | 59 | 0.602 | 66.2 | 115.2 | FAST |
| blk.N.ssm_out.weight x30 | Q6_K | [4096x2048] gemv_large | MUL_MAT | 30.23 | 60 | 1.802 | 198.4 | 115.4 | FAST |
| blk.N.ssm_beta_alpha.weight x30 | Q8_0 | [2048x64] gemv_small_n | MUL_MAT | 30.23 | 24 | 0.719 | 4.0 | 5.9 | LATENCY-BOUND (small-N) |
| blk.N.ffn_down_shexp.weight x40 | Q8_0 | [512x2048] gemv_small_k | MUL_MAT | 40.31 | 30 | 1.225 | 42.8 | 36.7 | FAST (floor-bound) |
| blk.N.ffn_gate_shexp.weight x40 | Q8_0 | [2048x512] gemv_small_n | MUL_MAT | 40.31 | 38 | 1.534 | 42.8 | 29.3 | FAST (floor-bound) |
| blk.N.hc_attn_up.weight x40 | Q4_K | [256x8192] gemv_small_k | MUL_MAT | 40.31 | 45 | 1.815 | 45.3 | 26.2 | LATENCY-BOUND (existing rule; DMMV inversion narrowed) |
| blk.N.hc_ffn_up.weight x40 | Q4_K | [256x8192] gemv_small_k | MUL_MAT | 40.31 | 45 | 1.819 | 45.3 | 26.1 | LATENCY-BOUND (existing rule) |
| blk.N.hc_attn_down_inject.weight x40 | Q8_0 | [8192x260] gemv_small_n | MUL_MAT | 40.31 | 38 | 1.534 | 87.0 | 59.5 | FAST |
| blk.N.hc_ffn_down_inject.weight x40 | Q8_0 | [8192x260] gemv_small_n | MUL_MAT | 40.31 | 38 | 1.510 | 87.0 | 60.4 | FAST |
| blk.N.indexer.q_proj.weight x11 | BF16 | [2048x512] gemv_small_n | MUL_MAT | 10.08 | 48 | 0.487 | 20.2 | 43.4 | LATENCY-BOUND (small-N) |
| blk.N.indexer.k_proj.weight x11 | BF16 | [2048x128] gemv_small_n | MUL_MAT | 10.08 | 48 | 0.480 | 5.0 | 11.0 | LATENCY-BOUND (small-N; flat us vs q_proj N=512 = pure latency, NOT a format gap) |
| blk.N.ple_key.weight x1 | BF16 | [2048x8192] gemv_large | MUL_MAT | 1.01 | 195 | 0.195 | 32.3 | 173.8 | FAST (bf16 healthy at large shape — ple_value control consistency) |
| output_hc_up.weight x1 | Q8_0 | [256x8192] gemv_small_k | MUL_MAT | 1.01 | 34 | 0.034 | 2.1 | 66.2 | FAST |
| output_hc_down.weight x1 | Q8_0 | [8192x256] gemv_small_n | MUL_MAT | 1.01 | 37 | 0.037 | 2.1 | 60.8 | FAST |

(17 rows: 15 previously-UNMEASURED classes with rate rows + ple_key/output_hc_*
re-stamps; ffn_up_shexp Q8_0 still missing — see gap notes.)

### Pass-1 structural observations

- **Router is now ROUTER_FUSED** (engine fused-router op, kernel-fusion lane): the
  ffn_gate_inp.weight F32 MUL_MAT role no longer dispatches standalone — per-block
  `hc_mixed-N` ROUTER_FUSED rows at ~77 us/call x 40.3 = ~3.1 ms/tok combined
  (vs the old unfused 15.05 + 4.84 ms/tok f32 router classes under host anomaly).
  ffn_gate_inp_shexp.weight (the shexp router) STILL dispatches standalone f32 GEMV:
  37 us/call x 40.3 = 1.43 ms/tok. The s1 build will confirm whether ROUTER_FUSED
  consumes ffn_gate_inp.weight as src1 (weight attribution).
- **Expert group re-stamp** (host recovered vs 2026-12-08 anomaly): gate 2.91 /
  up 2.52 / down 2.92 ms/tok (old 6.67/4.36/4.42) — type sets now iq2_s/iq2_xs/
  iq2_xxs (gate/up) and iq2_s/iq2_xs/iq3_xxs (down); byte-proportional, healthy.
- **output.weight re-stamp**: 1.633 ms/tok, exact-byte 216 GB/s (old 1.702 / 
  150.1 budget-derived) — vocab GEMV healthy, unchanged class.
- **Aggregator fix**: the 2026-12-08 LINE_RE dropped every row whose tensor name
  carried a " (reshaped)"-style annotation (~50.8K/276K pass-1 rows, all cache_*
  GET_ROWS); op_aggregate_s1.py parses 100% of rows (276,426/276,426).

### Coverage map (50 classes -> resolution path)

- **Pass-1 measured (15)**: #2/5/7/10 (attn q/k/v/output Q6_K), #13/16 (shexp
  gate/down Q8_0), #21/24 (hc inject Q8_0), #27/29 (indexer q/k_proj BF16),
  #36 (ple_key BF16), #41 (ssm_beta_alpha Q8_0), #45 (ssm_out Q6_K), #46/48
  (output_hc down/up Q8_0) — table above.
- **Gather stamp (2)**: #49/50 (token_embd / per_layer_token_embd IQ4_NL) —
  CPU-side row gather outside SYCL scope; rule `gather_iq4_HOST_SIDE_FAST`
  added (graph-head REPEAT(input_embed) observation + kernel-lab 2026-12-07
  host-gather measurement).
- **s1 build (15)**: vector_1d norms #3/8/22/25/26/28/37/38/39/40/43/44/47
  (attn_q/k_norm, hc_attn/ffn_norm, indexer q/k_norm, ple_norm_conv/key/query,
  ssm_a, ssm_dt.bias, ssm_norm, output_hc_norm — consumed as src1 of their ops;
  the s0-only guard could never attribute them) + #42 (ssm_conv1d F32 — check
  SSM_CONV fused-op src1) + #19 (ffn_up_shexp Q8_0 — no standalone row in either
  pass; check fused-path src1, else honest "not independently dispatched" stamp).
- **MTP server run (18)**: blk.40.* Q4_K #1/4/6/9/11/12/14/15/17/18/20/23 +
  nextn.* #30-35 (eh_proj Q4_K, hc_head_up/down Q4_K, enorm/hnorm/hc_head_norm
  F32) — idle in the plain census (MTP OFF is the product default); fired by
  `--spec-type draft-mtp --spec-draft-n-max 2` server run.

### Custom/fused op totals (pass-1 context, node-level rows)

| op | rows | total ms/tok | call med range | note |
|---|---|---|---|---|
| ROUTER_FUSED | 40 | 3.24 | 76-79 us | engine fused router (replaces ffn_gate_inp F32 GEMV) |
| LIGHTNING_INDEXER | 10 | 2.42 | 26-27 us | sparse-attn indexer op (11 full-attn layers) |
| DSV4_HC_POST/PRE | 80 | 2.06 | 21-26 us | hyper-connection pre/post ops |
| GATED_DELTA_NET | 30 | 1.18 | 34-38 us | GDN delta-net op |
| SSM_CONV | 30 | 0.72 | 19-22 us | fused conv1d (ssm_conv1d.weight dispatch path) |

All at/near the drain floor — healthy. ple_value mean 18.02 ms/tok (%dev 20.5)
is the FIRST-TOKEN one-time PLE prep (5.6 s old-campaign class); steady-state
tokmed 0.092 ms/tok (median filters it, as designed).

## Gap classes found (format x shape-class watch)

TBD — the durable lesson: rank suspects by per-op timing, not bytes alone.

## Vetting transition

TBD — vet_dispatch_coverage.py re-run with new rows: UNMEASURED -> promoted counts.

## Upstream candidates (PROPOSE-ONLY; filing follows user confirmation, precedent #34322)

TBD.

## Raw evidence

- Host: ~/arc-infer-optime-discovery/ (run logs, probes, stamps)
- Repo: raw/ (aggregated CSVs, probe logs, window stamps)