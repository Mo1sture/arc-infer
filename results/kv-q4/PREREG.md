# KV q4_0 capacity-tier verification — pre-registration (committed BEFORE measurement)

PR #107 follow-up (results/kv-quant/README.md, merged acde4f0): the **q4_0 tier**
(`-ctk q4_0 -ctv q4_0`, native llama.cpp) as the **very-long-context serving tier**.
Three measurements:

- **(a) capacity ceiling** — max context that fits 16 GB with the 35B weights:
  single-stream (np1) binary ladder + slot-count separation at 524,288 total tokens
  (np1 vs np2 vs np8 re-stamp). PR #107 bracket: FEASIBLE 393,216 (T96_4) /
  INFEASIBLE 524,288 (T64_8, np8) — the ceiling lives between; np8's failure may be
  per-slot SSM-state overhead, not total-KV.
- **(b) long-ctx decode** — verdict-grade 64k (5 rounds × 3 tiers) + 140k (2 rounds ×
  3 tiers), f16/q8_0/q4_0: the A100 **55%-of-f16@64K** per-step-dequant penalty check
  on Xe2 FA_DPAS direct read (PR #107: 32k/64k single-rep inside ±2%, 96k contention-
  compressed; this lane makes 64k verdict-grade and adds the 140k headline depth).
- **(c) long-ctx quality** — PPL wiki.test.raw at the **32k window** (all tiers — the
  sharper gate PR #107 pre-registered: "a 32k-context PPL pass would be the sharper
  q4_0 quality gate") + **140k window** (f16/q4_0 bracket ends) + greedy long-ctx
  completion divergence check.

- **Model**: Qwen4-35B-A3B-UD-IQ2_XXS (part 00001-of-00002, `-ngl 99`)
- **Tree / build**: `~/llama.cpp_mainline` @ `3fd18f83e` (branch `fused/latency-roles`;
  PR #109 head content — fused-ops stage 3, decode-NEUTRAL), **build-sycl** (Unix
  Makefiles; libggml-sycl sha `59d339a724969c96…`, built 2026-12-14T03:44Z; all tree
  sources ≤ lib mtime — build current w.r.t. checkout). FROZEN copy of `build-sycl/bin`
  → `~/arc-infer-kv-q4/bin-snapshot` (flag-only A/B, no cross-binary confound; also
  gives the sibling mesh its self-exclusion marker). Build flags: GGML_SYCL_F16=ON,
  XMX; W4 zero-config — `GGML_SYCL_SPARSE_FA=1` + `GGML_SYCL_SPARSE_FA_T=1` defaults
  (source-verified ggml-sycl.cpp:505/507); `GGML_SYCL_FEP2` default 0 (common.hpp:856)
  pinned explicit on server cells. Long-ctx arms carry the sparse-FA interaction (recorded).
- **w0 anchor**: RE-STAMPED on this build (PR #107's 43.76 t/s was the snapshot build
  3fa2d131d; the fused-ops delta is decode-NEUTRAL but the build moved). Floor ≥ 40.
- **Window class**: VERDICT-GRADE QUIET = 12-consecutive sha256-1GB probes ≤ 6.2 s +
  sibling clear at both points; all-arms-QUIET band, ONE pre-registered re-run per
  violator (`-b2` REPLACES, max 2 total).
- **KV bytes/token** (PR #107 PREREG, modelled): f16 22.0 KiB / q8_0 11.7 / q4_0 6.19.
  Budget: 16 GiB card − ~11.06 GiB body − compute/graph buffer − per-slot SSM/GDN state.

## Gates (pre-registered)

| gate | rule |
|---|---|
| w0 | ≥ 40 t/s tg128 on this build (else window-SUSPECT caveat, report-only) |
| capacity | report max single-stream FEASIBLE ctx (ladder); slot separation at 524,288 (np1/np2/np8); ratio vs f16 ceiling 262,144 = 1.0× |
| decode 64k | verdict-grade mean±sd (5 samples/tier); q4_0 ratio vs f16 — A100 55% check; PR #107 q4_0 gate: min depth ratio ≥ 80%; noise band ±3% |
| decode 140k | 2 rounds/tier (PR #107 depth convention was single-rep; 2 exceeds it); ratio vs f16, same-window |
| PPL 32k | q4_0 Δ ≤ +1.5% vs f16, q8_0 ≤ +0.5% (PR #107 gates); report ± err |
| PPL 140k | f16 vs q4_0 bracket ends; same gates |
| greedy 32k | divergence check (temp 0, 24 tok, ~22k-token wiki prompt) — identical vs first-divergence |

## Arm set

- smoke: `GGML_SYCL_MKL_FA_DEBUG=1` census q4_0/f16 @512 + q4_0 @32k (DPAS/VEC proof
  on THIS build; FA-SPARSE firing count at 32k).
- w0: f16 `-p 512 -n 128` (window stamp, floor 40).
- d64k: rounds 1..5 × [f16, q8_0, q4_0], `llama-bench -p 65536 -n 128 -r 1` (15 arms).
- capacity cells (llama-server; load rc 0 + health + mini-gen rc 0 = FEASIBLE; load
  fail = INFEASIBLE honest), all q4_0, ascending total:
  S140_1 (1×143,360) · S393_1 (1×393,216) · S458_1 (1×458,752) · S524_1 (1×524,288) ·
  N2_262_2 (2×262,144) · T64_8_rs (8×65,536 re-stamp) · S589_1 (1×589,824) ·
  S655_1 (1×655,360) · S786_1 (1×786,432).
- d140k: rounds 1..2 × [f16, q8_0, q4_0], `-p 143360 -n 128 -r 1` (6 arms).
- comp-long: `llama-cli --temp 0 --seed 42 -n 24 -c 32768`, 90 KB wiki prompt, per tier.
- ppl32k: `llama-perplexity -f wiki.test.raw -c 32768 -b 512 --chunks -1` per tier
  (sha `173c87a5…`; ~10 chunks of 32k — the long-window quality pass).
- ppl140k: `-c 143360 -b 512 --chunks -1`, f16 + q4_0 (serving-tier window bracket).

## Exit

rc: 0 = complete | 2 = DEFERRED (no clean window in cap) | 3 = arm-band violation
standing | 4 = WEDGE-ABORT. Record: `results/kv-q4/README.md`. PR (no self-merge).