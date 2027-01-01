# Lane: prompt-side moe_gateup (IQ2_XXS) on Arc Pro B50 — RECON NOTES
# Stage 0 complete 2027-01-01 ~20:20 host time. Branch kernel/moe-gateup-prompt @ 2ea2962 (clone of serving tree, untouched).

## TARGET (from #295 gap table)
moe_gateup prompt-side: "20% of prompt time at 8% of XMX peak, 44% of memory bandwidth" — most XMX-starved kernel.
Lane = IQ2_XXS moe_gateup PROMPT side. AVOID: moe_gateup_q MXFP4/NVFP4/IQ4_XS decode-table (catduckgnaf/rizagp),
hc_down1/hc_up1 (lact-lab), A770 moe_down_q (danielstevens277), Xe-LPG trio (iluebbe), headq-rabitq (beatcollector),
gemv_bf16/ARC_STREAMS_QZ (catduckgnaf).

## HOST FACTS (verified)
- B50 = Kind Xe2HPG, 128 EUs, 16-lane XMX, driver 26.40.40196.15, device 0xE212 (BMG-G21 die).
- Measured peaks (runz --prof tool): int8 28.6 TOPS DP4a, 160.6 TOPS XMX, 217 GB/s raw stream.
- Serving: master 2ea2962, fast mode, chunk 4096, ctx 262144, pid 109171 (pidfile ~/arc-infer-serving/inferzero-server.pid).
- Model: Qwen4-35B-A3B UD-IQ2_XXS: gate/up IQ2_XXS (41 layers headline; histogram IQ2_XXS x48, IQ2_XS x40, IQ3_XXS x8 —
  mixed types per layer), down IQ2_XS. n_embd 2048, n_ff_exp 512, 256 experts, top-8, 40 layers loaded.
- Clone build: ~/kernel-moe-gateup-20270101/src/bin/{runz,serverz} built OK 2027-01-01 20:02.

## BASELINE PROFILE (contended — server up; labels/structure valid, absolutes not verdict-grade)
logs/prof-baseline-*.log (runz --text-file 4K-real-text --prof --chunk 4096):
  prompt 5000 tok, GPU total 3193.2 ms:
  moe_gateup  642.72 ms 20.1% (392 launches) 63.5 GB/s 29%  31.17 TOPS DP4a+XMX 25%   <-- TARGET, matches gap table 20%
  moe_down    391.08 ms 12.2% (196)         65.2 GB/s 30%  25.62 TOPS XMX 25%          (adjacent, same kernels)
  decode_w8   273.75 ms  8.6% (1094)       198.7 GB/s 92%                            (healthy, not a target)
  per-type (moe_gateup label):
    IQ2_XXS up   169.43 ms (120) 79.9 GB/s 36.29 TOPS XMX
    IQ2_XXS gate 155.00 ms (120) 74.7 GB/s 39.67 TOPS XMX
    IQ2_XS  up    84.00 ms (40)  52.4 GB/s 24.32 TOPS XMX
    IQ2_S   up    82.24 ms (36)  49.2 GB/s 22.21 TOPS XMX
    IQ2_XS  gate  78.08 ms (40)  48.0 GB/s 26.17 TOPS XMX
    IQ2_S   gate  73.98 ms (36)  46.8 GB/s 24.69 TOPS XMX
  (moe_down: IQ2_XS 241.82/120, IQ2_S 91.33/40, IQ3_XXS 57.93/36)
  decode_w8 by type: IQ2_XXS gate 50.65/up 50.07 (96 each), IQ2_XS/IQ2_S/IQ3_XXS smaller.
  Dense reference on same card: gemm_qkv 100.58 TOPS XMX (63%) — headroom proof.
Contended-run caveats: expert cache 0.27 GiB (3%), SSD streamed 19.3 GB during prompt, ensure() 26.2 s host —
  engine itself warned "not representative". Clean numbers only in a serving-stop window.

## ROUTE MAP (prompt-side experts on B50 fast mode — from boot log + code)
Boot log lines: "expert GEMMs of prompt chunks on XMX from the raw rows (ARC_MOE_RG_XMX=1)",
"moe_rg on XMX for IQ2_XXS experts: the same results as DP4a bit for bit" (+ IQ3_XXS),
"the prompt's experts with one scale a column and a token, 16-lane XMX (ARC_MOE_ONE)",
"HC mixers of prompt chunks: int8, two passes (ARC_HC_W8=1)", "fast W8 decode (ARC_W8_FAST=3)",
kernel builds at boot: gemm -DMOE_TILES -DQTYPE=100 -DXMX -DTP=8 (plain, 896 B spill) + TILE_RD64 (640 B) +
TILE_RD64+TILE_FSC (640 B) — the lean-tile family for per-16-scale W8 (IQ2_XS/IQ2_S layers).
Three prompt paths under the "moe_gateup" prof label (stage label; engine_moe.h:520, expert.h:1556):
  P1 moe_one (moe_one.cl): IQ2_XXS layers where ARC_MOE_ONE eligible — one weight scale/column + one act scale/token,
     sums kept in DPAS accumulators over all K (the efficient form; KL-checked, NOT bit-exact class). decode_w8_one
     feeds it (decode_w8 | IQ2_XXS rows). moe_one_res=0 in fast mode.
  P2 moe_rg XMX (decode_moe.cl moe_rg -DRG_XMX -DRG_SC32, RG_TM=16, RG_TH=16, 256 GRF): IQ2_XXS/IQ3_XXS layers not
     on P1 — raw rows decoded in registers (decode32 grid lookups), per-32 scales, bit-for-bit vs DP4a (first-use check).
  P3 decode_w8 + gemm.cl MOE_TILES lean tiles (QTYPE=100/101, XMX, TILE_RD64/TILE_FSC lean forms): IQ2_XS/IQ2_S layers
     (per-16 weight scales; w8_variant 0 -> layout 100; IQ2_XXS would be 101 but goes P1/P2).
Down projection (moe_down label): same P1/P2/P3 mix (IQ2_XS/IQ2_S/IQ3_XXS downs).
Gen-side (NOT our lane): ExpertSmall moe_gateup_q/moe_down_q per-tile + moe_rg T<320 exclusion.

## MECHANISM (why 8-25% of XMX peak — QUEUE.md line 47 analysis, confirmed in source)
Per-32 (P2) / per-16 (P3) scales force the DPAS accumulator to drain every 32 values:
per 64 values + 16 slots, only 2-4 useful DPAS stand among ~200 other instructions:
  - P2 (moe_rg XMX, decode_moe.cl 1250-1290): per 64-value chunk per 8-token group: 16 scattered 2-byte activation
    reads (intel_sub_group_block_read_us, each touching up to 16 cache lines), 2 decode32 grid-lookup decodes,
    2 DPAS (rg_mad), 16 int8 unpacks, ~32 float fma/mul + per-superblock scalar asc gathers (avl/avh [K/32][M] layout).
  - P3 (lean tile, gemm.cl 700-706 + 817-840): per-16 weight scales -> 4 zero-padded DPAS per 64 values (50% lane
    waste) OR TILE_FSC float-combined; asc gathers lane-at-a-time (E1: 1024 cache lines/tile/col-group, as many as
    weights+acts rows); 896/640 B register spills at 256 GRF.
P1 (moe_one) already avoids the drain (sums in DPAS over all K) — that is the format's known win + KL cost.

## LEVER CANDIDATES (bit-exact first; KL-class = catduckgnaf territory, avoid)
T1 (env, zero code): ARC_MOE_RG_TM=32/64 — moe_rg XMX tiles of 32/64 slots, weight rows read+decoded once for 2-4x
   more slots; bit-exact by construction (same slots, same steps). B50 default 16 (moe_rg_tm=16, no env in launcher).
   Affects P2 only. Needs mtiles2_ (alloc when moe_rg_tm_want()!=16). MEASURE FIRST.
T2a (kernel, bit-exact): E1 — transposed activation-scale layout (asct_) for the P3 lean tiles' asc gathers
   (gemm.cl 700-706 MOE_TILES branch): one 8-float load/lane/superblock vs per-lane scalar gathers. QUEUE estimate
   20-40 ms of a B70's 206 ms gate/up+down at 4K. Affects P3 gate/up AND down (shared kernel; down = bonus).
T2b (kernel, bit-exact): activation reads for P2 moe_rg XMX — stage the tile's 16 slots' act rows in local memory
   (or block-read) instead of 16 scattered 2-byte global reads per chunk per token-group. Instruction-pressure cut.
T2c (kernel, bit-exact): weight prefetch for P2 (WPF precedent in gemm.cl: intel_sub_group_block_prefetch, "results
   too" — loads unchanged).
T2d (kernel): spill reduction for P3 lean tiles (896/640 B at 256 GRF; TILE_RD64 already cut 896->640).
T3 (config sweep, bit-exact): ARC_MOE_RG_XMX 0/1, ARC_MOE_ONE 0/1, ARC_MOE_LEAN 0/1, ARC_MOE_RG_FOLD, ARC_MOE_W8_INLINE,
   ARC_MOE_TILE_TWO (TILE_TWO: two-pass values+residual in one launch, weights read once) — check what B50 runs today.
AVOID (KL-class / claimed): E7 one-scale expansion (catduckgnaf PR #297), moe_gateup_q decode tables, hc_*, headq.

## GATES (CONTRIBUTING.md §2, verified in-tree)
1. Bit-exact: runz --dump-logits before/after, files identical (same-result changes; -D option off => identical to base).
2. KL vs f32 (tools/ref_forward.cpp, runz --kl-ref / --kl-decode): mean <= 0.015, report max, prose AND code;
   fast mode may reach ~0.05 on code; same top token >= 98% outside reference near-ties.
3. Existing tests: ./build.sh test_<name> (tests/test_*.cpp; e.g. test_expert_types.cpp — no GPU needed);
   tools/gemm_check.cpp (GEMM layer check); bench/pp_kit (kit checks bit-for-bit vs engine forms).
4. Style rule: NO new kernels — add -D build options to existing kernels, default off, bit-identical without (CONTRIBUTING 3.4).

## INSTRUMENTS
- runz model --text-file F --prof --chunk 4096: per-kernel + per-type/ms table (used above).
- runz --bench-pp N: synthetic tokens (mis-routes MoE — E2 note; use real text for verdicts).
- bench/pp_kit {moe|slab|narrow}: model-free kernel-form timing + bit-for-bit checks (slab = decode_w8/tile/both/
  decoding-tile; narrow = catduckgnaf's E7 probe tool; moe = moe_rg kit part).
- bench/moe_bench model.gguf [l0] [layers] [steps] [gu_defs] [dn_defs] [file]: direct kernel timing (check usage first).
- tools/gemm_check: GEMM layer check on this card (contributor kit).
- probe.py battery (serving A/B): shapes 4K x2 / 32K(36K) / 96K(106K)+gen64, cold cache-busted, LABEL arg,
  appends probe-results.tsv; t/s from server.log lines. Window template: ~/inferzero-master-ab-20270101/mtp-ab-window.sh.
- Restore: bash ~/chunk8192-ab-20261229/serve-screen-master.sh --ctx 262144 (canonical; screen serve-inferzero).
- Watchdog: append DO-NOT-INTERVENE to LOCAL ~/.hermes/scripts/arc-infer-watchdog-actionlog.md before stops.

## OPEN QUESTIONS (resume here)
- [ ] Which of P1/P2/P3 each of the 40 layers takes (per-layer plan; maybe a debug env prints routes).
- [ ] moe_rg XMX loop tail (decode_moe.cl 1290-1410: epilogue, res[tq] combine, rowscale) — read before T2b/T2c.
- [ ] Lean-form selection logic (expert.h moe_lean_form ~1841, gemm.cl TILE_TWO/2D/FSC guards) — which form runs per type.
- [ ] moe_one.cl tile shape (is there headroom? probably not — efficient form already).
- [ ] T1 sweep (RG_TM 32/64) + T3 env sweeps on lab instrument (contended OK for relative).
- [ ] Then implement best bit-exact kernel change(s) behind -D (default off), lab A/B, gates, then serving window.
- [ ] DECISION-RULE file BEFORE any A-B-B-A data. Watchdog block before stops. END-UP restore canonical after EVERY window.

## FILE MAP
- Lane dir: ~/kernel-moe-gateup-20270101/ (src clone, logs/, this notes file = RECON.md)
- Mirror: ~/arc-infer/results/inferzero-kernel-moe-gateup-20270101/ (local; parent commits)
- Draft comment: ~/arc-infer/docs/INFERZERO-295-KERNEL-LANE-DRAFT.md (style: INFERZERO-295-CONTRIB-DRAFT.md)
- Kernel sources: zero/kernels/{gemm.cl, decode_moe.cl, decode.cl, moe.cl, moe_one.cl}; strategies: zero/gemm/strategies/{expert.h, expert_x.h, expert_xm.h}; defaults: zero/gemm/kind_defaults.h; types: zero/gemm/expert_types.h, src/quants.h.
## STAGE 1 FINDINGS (2027-01-01 ~20:30 host) — sweep 1 + route composition CORRECTION
Sweep 1 (logs/sweep/, 8 configs x 2 passes, contended, runz --prof 4K-real-text; pass1=JIT-warm labeled):
- base: GPUtot ~3089-3145 ms, moe_gateup 642-654, moe_down 387-395, decode_w8 268-347 (cache-warm drift).
- noone (ARC_MOE_ONE=0): moe_gateup 1064->1231 (+66-89%), GPUtot +17-28% => **moe_one (P1) carries the stage; decisive**.
- noxmx (RG_XMX=0): neutral (+/-3%) => P2 (moe_rg XMX) is a MINORITY of the stage.
- rg32/rg64 (ARC_MOE_RG_TM): IQ2_XXS gate/up WORSE (rg64 +13% stage) => T1 DEAD (register pressure at RG_TH=RG_TM).
- lean0/lean1/grf128 vs base: within noise pass-1; pass-2 drift confounded (+-7% between identical-behavior configs)
  => host noise 3-9% class confirmed on this rig; config knobs EXHAUSTED; kernel-level work is the path.
- Pass-2 drift warning: identical-behavior configs (base vs lean1) diverged up to 11% between runs => only
  interleaved warm medians + the serving window are verdict-grade. Sweep = directional only.

ROUTE COMPOSITION CORRECTION (from noone/rg32/rg64 deltas + boot log + launcher read):
- On B50 fast, NEARLY ALL prompt-side moe_gateup ms is **P1 = moe_one tiles (moe_one.cl, ARC_MOE_ONE default-on)**:
  IQ2_XXS 322 ms + IQ2_XS 162 + IQ2_S 156 ~= 640 ms of the 653 ms stage. P3 lean tiles ~0 in base (the boot
  QTYPE=100 builds = xmx_check suite, not the serving path); P2 moe_rg XMX = small IQ2_XXS/IQ3_XXS subset (~60-80 ms).
- moe_one launcher facts (expert.h moe_one()): 16-lane default cols=64 -> -DNC=4, 256 GRF (kGrf256), wg_sg=1;
  ARC_MOE_ONE=16/32/64 overrides cols; moe_one_t8 = x8-only (off B50); decode_w8_one feeds wq/wh (one scale a column);
  grid (N/nc, ny), lws (16,1); launch labeled moe_gateup/moe_down; WRES/Q2 off in fast 1-pass.
- moe_one tile structure (moe_one.cl): sums stay in DPAS accumulators over all K (the efficient form - no per-32 drain);
  per 64-value step c: per sub-group 16 scattered 64B activation reads (ARD per token row, 2 halves) + NC x 2 block
  reads of 512B weights + NC x 2 x 2 DPAS (i8_i8_k32 chained). NO prefetch anywhere. Activation rows re-read by every
  column-group work-group (redundancy = N/64 x per tile) - the WG_SG>1 SLM staging exists for 8-lane only
  ("#error WG_SG > 1 requires 8-lane XMX"; A770 measured +13.6% there, 2-pass).
- acc is int8 = vector of 8 int32 (OpenCL C: int8 = 8 ints) - per-token int32 sums, overflow-safe over K. CONFIRMED.

REVISED LEVER MAP (bit-exact, prompt-side moe_gateup = P1 dominant):
- M1 (IMPLEMENTED, building): -DONE_PF=W weight prefetch in moe_one (ARC_MOE_ONE_PF=1/2, default off; WPF precedent,
  bit-exact by construction). Branch kernel/moe-gateup-prompt, commit pending.
- M2 (next if M1 insufficient): WG_SG staging port to 16-lane (activation rows staged in SLM, W sub-groups share;
  8-lane precedent +13.6%, bit-identical claim in-comment) - structural, biggest potential, more work.
- M3 (sweep 2, running): ARC_MOE_ONE=16/32/64 (cols a sub-group takes; B580 kit: "16 and 32 are faster there" at 128
  regs; B50 default 64 at 256) + ONE_T8=1. Zero code.
- M4 (minority paths, after P1): ASCT transposed scales for moe_rg XMX (P2) + lean tiles (P3) - the original T2a;
  asct_ buffer + asc_transpose kernel already exist; gather sites: gemm.cl:716, decode_moe.cl:1243 (clone line nos).
- GATES reminder: dump-logits bit-exact (off==base, on==base for M1/M2/M4); ocloc spill counts (tools/kernel_isa.sh,
  bmg-g21/g31); style test on added lines.
