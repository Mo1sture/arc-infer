# Window state + stack stamps — kernel-fusion measurements, 2026-12-08

## Host / stack (stamped at measurement time)
- host=ubuntuai (gpu-host, B50 passthrough KVM guest), kernel=7.0.0-44-generic
- icx = Intel(R) oneAPI DPC++/C++ Compiler 2026.1.1 (2026.1.1.20260724)
- compute-runtime = 26.40.40196.15-1~26.04~ppa1, level-zero = 1.34.0-1~26.04~ppa1
- device = level_zero:gpu:0 "Intel Arc Pro B50 Graphics", 128 CU, max_wg=1024,
  UR driver 1.18.40196+15, gmem 17095M
- production A/B binary: ~/llama.cpp_mainline/build-sycl (b12992-1-g0570c9701,
  build 0570c9701 (12993)), model UD-IQ2_XXS split GGUF (part 1 of 2)
- lab binary: ~/kernel-lab/build/router_fusion (built 2026-12-08T21:39-21:47Z
  from feature/kernel-fusion @ afec7af — the exact committed source; the
  21:48Z measurement run used this binary)

## GPU health probes (sha256-1GB; quiet < ~6.2 s, contended 9-16 s)
- 21:36:22Z  5.50 s  (pre-quick-runs; no llama processes)
- 21:48:28Z  5.83 s  (PRE, lab A/B batch)
- 21:48:39Z  5.66 s  (POST, lab A/B batch)
- 21:49-21:53Z production A/B ran inside the same quiet stretch (no post-probe
  re-run; no other GPU tenants in session; probes bracket the lab batch)
- Window state: QUIET. GPU-exclusive session (no other children running).

## Lab A/B (router_fusion, reps_ms=400, 21:48:38Z, quiet)
- raw log: rf_final.log, csv: rf_final.csv (CSVFUS rows; schema in
  kernel-lab/README.md)
- correctness: ALL PASS before timing (gate: exit 5 on any FAIL)
  - weights max_abs ≤ 1.19e-7 (tol 3.43e-4), gate ≤ 1.79e-7, ids exact
    (0 mismatches, 0 tie-boundary events) on 40 production-shape instances
  - fixtures F1(uniform-tie)/F2(dominant)/F3(boundary near-tie) PASS on all
    3 arms (dev-vs-golden w ≤ 2.98e-8)
- timing medians (dev = event-bracketed; wall = host submit loop):
  - split_emul (6 launches): med 47.71 µs, sd 52.61, p95 214.58, wall 70.99
  - fused_2k   (2 launches): med 31.35 µs, sd  2.58, p95  32.50, wall 32.05
  - fused_1wg  (1 launch)  : med 59.90 µs, sd  1.71, p95  61.77, wall 60.14
- superseded earlier passes (kept for the record): serial-tail design flaw
  measured 121-150 µs/chain at 21:40-21:44Z (quick mode) — see
  docs/KERNEL-FUSION.md §5 for what it taught.

## Production graph-capture A/B (UD tg128, llama-bench -p 0 -n 128 -r 1 -ngl 99 -fa 1)
- raw logs: ab_ctrl.log, ab_graph.log (first pair); A-B-A pair below
- 21:49:11Z control  : 32.83 t/s
- 21:49:47Z graph    : 37.93 t/s   (GGML_SYCL_ENABLE_GRAPH=1)
- 21:51:45Z control  : 32.56 t/s
- 21:52:18Z graph    : 37.01 t/s
- 21:52:51Z control  : 34.56 t/s
- delta: +10.2% … +15.5% (median +12.4%), env-var only, zero code change.
  No "graph id reused" debug lines in these runs (needs GGML_SYCL_DEBUG);
  earlier 20:2xZ probe (-n 6) observed capture+reuse working and one
  topology-update exception (re-finalize path exercised, run exited 0).

## Baselines cited (not re-measured this session unless noted)
- optime per-op census: results/2026-12-08-tier-envelope/pathology-investigation/
  optime/{agg_UD.csv,agg_VAL.csv,FINDINGS.md} (serialized drain scale)
- QUANT-CO-DESIGN §5 matrix: router ffn_gate_inp f32 ×40.3 = 19.9 ms/tok UD
  (= tok_med 15.054 + shexp 4.835; mean-based would be 16.566+5.440=22.0)
- lab FP32 GEMV same shape: 13.12 µs / 159.8 GB/s (2026-12-07 campaign);
  re-verified TODAY in-window via gemv_bench --shape router_f32: best
  152.5 GB/s (68.1% roof) — baseline holds.
- launch overhead: 13.50 µs/empty-kernel (submit+wait) measured in-window
  today (gemv_bench probe section, ab_ctrl.log header region).
