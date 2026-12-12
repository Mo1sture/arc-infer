# OPTIME DISCOVERY ROWS — filling the 50 UNMEASURED role classes

**Lane**: optime/discovery-rows (steering option 4, user-approved queue 2026-12-12)
**Worktree**: ~/arc-infer-wt/optime-discovery (branch off master b479b8e)
**Host**: gpu-host (Arc Pro B50 16GB, xe driver, KVM guest) — GPU owner lane
**Sibling**: quality-axis-tiers (CPU-only) — ps-check before every batch, sibling_active stamped per row
**Status**: COMPLETE — 50/50 classes resolved (31 device-measured + 19 honest-stamped); vetting gate PASS-CONDITIONAL -> PASS (0 UNMEASURED); PR opened (not self-merged)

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

- Base tree: ~/llama.cpp_mainline @ b2f3b8b0d + W4 working-stack mods.
- Pass-1 build: build-sycl libggml-sycl.so.1.2.0 = **f38354fdd13ecff1** (W4-flipped
  base, s0-only optime guard, built 2026-12-12T08:01Z).
- s1 build (in-place incremental on the base tree): guard extended to log src[1]
  (+ s2..s9 in pass-3) — lib **09adec0347b65c8b** (pass-2) then **1b21ace32c3b1912**
  (pass-3 + MTP, s2-s9 census). The edit lives inside the env-gated guard: unset
  behavior unchanged; the W4 working stack's lib sha transitions are recorded here.
  (A tree-copy build was abandoned mid-flight: ccache misses on path-dependent
  compile args, ~2.3 TUs/min — in-place incremental was the only viable path.)
- Model: ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf (full split set
  loads; PLE part-2 lazy/host-resident).
- Aggregator: op_aggregate_s1.py (this lane; s0+s1+s2-s9 parsing, space-tolerant
  names — parses 276,426/276,426 pass-3 rows vs the 2026-12-08 aggregator's 82%).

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

### Pass-3 re-stamp (single stack: lib 1b21ace32c3b1912, s2-s9 guard, P3 window)

Window P3 = 2026-12-12T16:48-16:49Z, pre-probe 6.96/7.05/7.00s (MARGINAL), post
6.80/7.00s (MARGINAL); sibling_active=no. All 15 classes re-measured; per-call
medians agree with pass-1 within ±2 us (attn_q 96 us both; hc_attn_up 43-44;
ssm_out 59-60; indexer 46-51) — cross-window variance is small; tokmed shifts
±0.02-0.05 ms/tok (window band). Pass-3 = the row source of record (single
stack); pass-1 retained as the variance cross-check. P2 (lib 09adec, probes
9.3-9.7 DEGRADED) reproduced pass-3 within noise — discarded as a third window
of the same measurement.

### s1-attributed rows (the src[1] extension — classes the s0 guard could never see)

| role class | op (via src1) | type | c/tok | med us/call | tok med ms/tok | verdict |
|---|---|---|---|---|---|---|
| blk.N.ffn_gate_inp.weight (main router) | ROUTER_FUSED | F32 | 40.31 | 76 | 3.093 | LATENCY-BOUND (existing rule; fused: ~3.1 ms/tok total vs old unfused 15.05+4.84 anomaly-era) |
| blk.N.ssm_conv1d.weight | SSM_CONV | F32 | 30.23 | 20 | 0.641 | FAST (floor-bound) |
| blk.N.ssm_dt.bias | ADD | F32 | 30.23 | 19 | 0.601 | FAST (floor-bound; the only norm/bias weight reaching SYCL as a src in the plain graph) |

### MTP-head rows (18 classes — draft-mtp server run, MTP window)

Window MTP = 2026-12-12T16:52-16:57Z, pre-probe 11.14/9.54/11.21s (DEGRADED),
post 9.00s (MARGINAL); sibling_active=no; 128 tokens, ~156 draft-verify steps
(2.2 tok/step, acceptance class), prefill ~7 tok included. Per-call medians are
the robust metric (batched verify + draft context; token-split falls back —
mean_ms_tok per generated token in raw/agg_MTP.csv).

| role class (blk.40) | type | shape | med us/call | exact GB/s | n | verdict |
|---|---|---|---|---|---|---|
| attn_q.weight | Q4_K | [2048x8192] | 115 | 82.1 | 156 | FAST |
| attn_k.weight | Q4_K | [2048x512] | 44 | 13.4 (floor) | 156 | FAST |
| attn_v.weight | Q4_K | [2048x512] | 53 | 11.1 (floor) | 156 | FAST |
| attn_output.weight | Q4_K | [4096x2048] | 88 | 53.6 | 156 | FAST |
| ffn_gate_exps.weight (top-8) | Q4_K | [2048x512x256] | 110 | 43.0 | 156 | FAST |
| ffn_up_exps.weight (top-8) | Q4_K | [2048x512x256] | 86 | 52.3 | 156 | FAST |
| ffn_down_exps.weight (top-8) | Q4_K | [512x2048x256] | 78 | 57.7 | 156 | FAST |
| ffn_gate_shexp.weight | Q4_K | [2048x512] | 65 | 9.1 (floor) | 156 | FAST |
| ffn_down_shexp.weight | Q4_K | [512x2048] | 63 | 75.0 | 156 | FAST |
| hc_attn_up.weight | Q4_K | [256x8192] | 58 | 162.7 | 156 | FAST |
| hc_ffn_up.weight | Q4_K | [256x8192] | 54 | 175.0 | 156 | FAST |
| hc_attn_down_inject.weight | Q4_K | [8192x260] | 61 | 154.8 | 156 | FAST |
| hc_ffn_down_inject.weight | Q4_K | [8192x260] | 61 | 154.8 | 156 | FAST |
| nextn.eh_proj.weight | Q4_K | [4096x2048] | 104 | 362.7 | 156 | FAST |
| nextn.hc_head_up.weight | Q4_K | [256x8192] | 54 | 175.0 | 103 | FAST |
| nextn.hc_head_down.weight | Q4_K | [8192x256] | 76 | 124.2 | 103 | FAST |
| nextn.enorm / hnorm / hc_head_norm | F32 | [2048]/[8192]/[8192] | host-side | - | 0 SYCL refs | FAST (host-side stamp) |

(17 rows: 14 NEW MTP-head classes device-measured — attn q/k/v/output, exps
gate/up/down, shexp gate/down, hc inject attn/ffn, nextn eh_proj/hc_head_up/
hc_head_down — + hc_up attn/ffn as re-stamps of the already-measured 41-tensor
Q4_K class (blk.40 members) + the 3 nextn norms as one host-side row. The MTP
head is healthy across the board — 9.1-362.7 GB/s, small-N floor-bound at the
low end. blk.40.ffn_gate_inp also fires standalone in the MTP graph (f32,
150 us/call, n=209) — the main-router fusion does not cover the MTP head;
class already covered by the router rule. ffn_up_shexp Q4_K (the 18th MTP
class): not-dispatched stamp, see the norm/bias section.)

### Norm/bias host-side stamps (14 classes)

The F32 norm weights (attn_q/k_norm x11, hc_attn/ffn_norm x41, indexer q/k_norm
x11, ple_norm_conv/key/query x1, ssm_norm x30, output_hc_norm x1, nextn
enorm/hnorm/hc_head_norm x1) are applied via **CPU-assigned small MULs outside
the SYCL graph**: build_norm = weightless ggml_rms_norm + weight mul (llama-
graph.h:2026-2045), and the scheduler keeps the small f32 weights host-side —
the weight tensors never appear as a src of any SYCL node (pass-3 + MTP src
census: 0 hits across s0-s9). The SYCL-visible part is the weightless RMS_NORM
(floor-bound). Exception measured: **ssm_a** runs as a SYCL MUL (28 us/call,
floor-bound) in the MTP server graph but is CPU-side in the plain decode graph
(dual stamp). Verdict FAST (host-side, no device dispatch gap) — same convention
as the gather class. ffn_up_shexp (Q8_0 x40 + Q4_K x1): never referenced as a
src in either graph — fused into the shexp FFN chain (build_ffn LLM_FFN_PAR);
gate/down_shexp dispatch standalone and measure healthy. Not-dispatched stamp.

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

### Coverage map (50 classes — ALL RESOLVED)

- **Device-measured, plain graph (17)**: 15 s0 classes (pass-3 table source) +
  s1: ssm_conv1d (SSM_CONV), ssm_dt.bias (ADD).
- **Device-measured, MTP graph (15)**: blk.40.* Q4_K (12) + nextn.eh_proj /
  hc_head_up / hc_head_down Q4_K (3) — draft-mtp server run.
- **Host-side stamps (16)**: 14 F32 norms (11 plain + 3 nextn) + ssm_a (dual:
  CPU plain / 28 us SYCL MUL in MTP graph) + 2 gather (token_embd /
  per_layer_token_embd — CPU-side row gather).
- **Not-dispatched stamps (2)**: ffn_up_shexp Q8_0 x40 + Q4_K x1 (fused into
  the shexp FFN chain; 0 SYCL src references in both graphs).

17 + 15 + 16 + 2 = 50 ✓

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

**No new dispatch-GAP class.** The 1319x bf16 tiny-K GEMV (ple_conv1d [4,1,8192],
filed upstream as llama.cpp#34322) remains the ONLY gap in the artifact; its f32
shape-twin (ssm_conv1d) dispatches via the fused SSM_CONV op at 20 us/call
(floor-bound, healthy) — reinforcing that the gap is the bf16 dispatch path, not
the shape. Findings from the format x shape sweep:

1. **Budget-artifact correction**: the 2026-12-08 matrix's group-budget GB/s
   under-reported split groups — attn_q q6_K "19.47 GB/s" vs exact-byte
   **144.8 GB/s** (7.5x); output.weight "150.1" vs exact **216**. The new rows
   use exact GGUF bytes (dims x type-table bpp) — the honest convention.
2. **Three new LATENCY-BOUND classes** (not gaps): indexer q/k_proj bf16
   (flat 46-51 us/call across N=128->512 = pure call-count latency; bf16 is
   healthy at large shape — ple_key 173.8 GB/s) and ssm_beta_alpha q8_0 small-N
   (5.9 GB/s, 24 us/call). Fusion/call-count targets, same reading as the
   router class.
3. **MTP head healthy**: 9.1-362.7 GB/s across 15 measured classes; small-N
   floor-bound at the low end (attn_k/v, shexp gate).
4. **Router fusion mitigated the main router's latency class**: ROUTER_FUSED
   ~3.1 ms/tok total vs the old unfused f32 GEMV 15.05+4.84 ms/tok
   (anomaly-era); the shexp router still dispatches standalone (1.43 ms/tok).
5. **Norm weights are CPU-side** (14 classes): small f32 MULs kept host-side by
   the scheduler — a device-side fusion opportunity (fold the weight into the
   RMS_NORM kernel) worth ~14 x floor per token; engine-side, not a gap.

## Vetting transition

Re-run: `vet_dispatch_coverage.py v1.1` on the UD artifact with rates =
old agg_UD.csv + agg_VAL.csv (2026-12-08) + **agg_UD2.csv (pass-3, this lane)
+ agg_MTP.csv (draft-mtp, this lane)** -> report
`ud-iq2_xxs_vetting_20261212.md` (host /tmp/vet2, 2026-12-12T16:58:53Z).

| verdict | 2026-12-08 (classes/tensors) | 2026-12-12 (classes/tensors) | delta |
|---|---|---|---|
| GAP | 0 / 0 | 0 / 0 | - |
| GAP-RISK | 0 / 0 | 0 / 0 | - |
| LATENCY-BOUND | 4 / 164 | 7 / 216 | +3 (indexer q/k bf16, ssm_beta_alpha q8_0) |
| FAST | 4 / 33 | 51 / 576 | +47 |
| FAST-VERIFIED | 9 / 120 | 9 / 120 | - |
| UNMEASURED | **50 / 595** | **0 / 0** | **-50** |
| **gate** | **PASS-CONDITIONAL** | **PASS** | fully covered, no gaps |

The 50 UNMEASURED classes: 47 promoted FAST, 3 promoted LATENCY-BOUND. Rules
added: 18 (9 part-1 + 9 part-2 in scripts/vet_dispatch_coverage.py, each citing
its measurement + window stamp) + 3 re-stamp annotations (hc_up DMMV inversion
narrowed, ROUTER_FUSED dispatch, expert re-stamp). Test suite: 41/41 pass
(PLE gather fixture expectation updated to the new rule).

## Upstream candidates (PROPOSE-ONLY; filing follows user confirmation, precedent #34322)

1. **No new GAP class to file** — the bf16 tiny-K GEMV (#34322, filed 2026-12-10,
   awaiting) remains the only gap; this lane's ssm_conv1d f32 twin measurement
   (fused SSM_CONV, 20 us, healthy) strengthens its "dispatch path, not shape"
   reading. No new issue material from the 50-class sweep.
2. **Optime patch s1-s9 src logging** (engine-local, minor): the src[1]/src[2+]
   extension that made the norm/bias/fused-op weight classes attributable —
   candidate to fold into the patch if it is ever proposed upstream; also the
   aggregator space-name parsing fix (the 2026-12-08 LINE_RE silently dropped
   ~18% of rows whose tensor names carried " (reshaped)"-style annotations).
3. **Norm-weight device fusion** (engine-side observation, not upstream): 14
   F32 norm classes apply via CPU-assigned small MULs — folding the weight into
   the RMS_NORM kernel would remove ~14 host-side ops/token. Small gain class;
   record it, don't file.

## Raw evidence

- Host: ~/arc-infer-optime-discovery/ — run1 (pass-1, s0 build), run2_attempt1_rc127
  (wrong build path, archived), run2 (pass-2, s1 build), run3 (pass-3, s2-s9
  build, ROW SOURCE), run_mtp (draft-mtp server, ROW SOURCE), build/build2 logs,
  launcher logs with probes + shas.
- Repo raw/: agg_UD_pass1_s0.{csv,txt} (pass-1 cross-check), agg_UD2.csv (pass-3
  rows of record), agg_MTP.{csv,txt} (MTP rows), pass1_launcher.log (probes/shas).
- Vetting report: ud-iq2_xxs_vetting_20261212.md (this dir).
- Aggregator: op_aggregate_s1.py (this dir).

## Final summary (rows-per-class / gaps / transitions / follow-ups)

- **Rows-per-class: 50/50** — 31 device-measured (17 plain-graph: 15 s0 + 2 s1;
  14 MTP-graph Q4_K) + 19 honest stamps (17 host-side: 11 plain norms + 3 nextn
  norms + ssm_a dual + 2 gather; 2 not-dispatched: ffn_up_shexp Q8_0/Q4_K).
  The ffn_gate_inp s1 row re-stamps the already-measured router class (3.093
  ms/tok fused vs 19.9 ms/tok unfused anomaly-era).
- **Gap classes: 0 new** (1319x bf16 tiny-K remains the only gap; #34322 filed).
- **Vetting: UNMEASURED 50 -> 0; gate PASS-CONDITIONAL -> PASS** (47 FAST +
  3 LATENCY-BOUND promotions; 18 rules + 3 annotations added; tests 41/41).
- **Window honesty**: all three runs landed MARGINAL/DEGRADED (probes 6.8-11.2s;
  no QUIET window this session — the host oscillates around the 6.2s boundary).
  Ratios/rankings robust (same-instrument, same-window comparisons); absolutes
  carry the known ~1.2-2x serialization inflation. No t/s product claims.
- **Follow-up (not forced)**: a clean QUIET-band re-run of the 31 device-measured
  classes would tighten absolutes (the 1319x class was found under contention
  too — these rows are discovery-grade either way); ssm_conv1d's GEMV-class
  dispatch remains unmeasured separately (fused SSM_CONV is the production path);
  the MTP run's token-split fell back (per-call medians used) — a longer MTP
  generation would enable per-token medians.
- **PR**: opened on optime/discovery-rows (NOT self-merged; parent verifies +
  merges per the standing protocol).