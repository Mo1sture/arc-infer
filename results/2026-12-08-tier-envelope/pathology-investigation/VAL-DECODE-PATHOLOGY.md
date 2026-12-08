# VAL-APEX decode pathology — investigation record (2026-12-08)

Status: **root cause narrowed to one survivor hypothesis; confirmation sweep in
flight.** All tests stamped: host gpu-host (Arc Pro B50, xe driver,
oneAPI 2026.1, compute-runtime 26.40.40196.15, Level Zero 1.34.0, llama.cpp
pin b12992 build 0570c9701, kernel 7.0.0-44-generic).

## Symptom

| model | tier | tg128 (fa_on) | tg128 (fa_off) | tg512 @ctx2k | pp512 | pp2048 |
|---|---|---|---|---|---|---|
| UD-IQ2_XXS (split, 21.78 GiB) | IQ2_XXS/XXS experts | 35.8 ± 0.9 | 30.1 | 33.5 ± 1.8 | 673.5 ± 7.1 | 789.4 ± 1.9 |
| VAL-APEX-MiniPlus-V3 (single file, 24.89 GiB) | IQ3_S/IQ3_XXS experts | 3.01 ± 0.46 | 3.00 ± 0.02 | 2.91 ± 0.05 | 515.6 ± 24.7 | 609.3 ± 11.5 |
| VAL-APEX re-run `-ot per_layer_token_embd=CPU` | " | 2.36 ± 0.46 | 1.99 ± 0.21 | 2.56 ± 0.20 | 515.9/449.6/541.9 | 579.3 ± 32.6 |
| VAL-APEX re-split UD-style (part-1+part-2) | " | **1.81 ± 0.42** | — | — | 453.8 ± 6.5 | — |
| VAL-APEX server path (probe, ctx 2048) | " | **0.50 t/s** (1990 ms/token, 55 tok) | — | — | 874.7 ms/token (6-tok prompt) | — |

- Prefill only mildly affected (1.2–1.4× slower); decode 10–15× slower.
- Decode is context-length independent (tg128 ≈ tg512@2k) → not KV/QSA-size.
- Effective per-token weight bandwidth: 2095.8 MiB (semantics-doc traffic) ÷
  333–555 ms = **3.8–6.3 GB/s** vs UD's ~60–70 GB/s effective and the 224 GB/s
  device roofline. Server path: 2095.8 MiB ÷ 1990 ms ≈ 1.05 GB/s.

## Elimination chain (each test stamped; raw logs alongside this file)

| # | hypothesis | test | evidence | verdict |
|---|---|---|---|---|
| 1 | PLE table placement via `-ot` | full 5-arm campaign re-run with `-ot per_layer_token_embd=CPU` (tag `qwen4-35b-a3b-val-apex-ple-host`) | tg unchanged (1.99–2.59) | ❌ |
| 2 | host/disk streaming (body or PLE refaulting per token) | server probe, 1 Hz sampling of `/proc/PID/stat` majflt/minflt + RSS across a 64-token generation (`val_probe_out.log`) | majflt ~1/s, minflt ~2.5/s, RSS 392 MB during decode → no fault storm, no host residency | ❌ |
| 3 | fused-top-k CPU fallback splitting the graph per token | compare `resolve_fused_ops` lines in UD vs VAL server logs | both models: "assigned to device CPU" **and** "not supported, set to disabled" → op disabled in both (llama-context.cpp:315/716 resolve once at ctx creation) | ❌ common-mode |
| 4 | GGUF file topology (in-file PLE vs UD-style PLE-only part-2; loader `is_ple_only` path, llama-model-loader.cpp:647) | `scripts/val_split_ple.py` surgery → part-1 (881 tensors, split.* KV injected) + part-2 (PLE only, byte-identical size to UD's part-2: 11,520,258,240 B); verified 881/0/1 tensors + exact offsets | tg128 **1.81 ± 0.42** — no recovery (slightly worse than single-file) | ❌ |
| 5 | weight placement/overflow (body not VRAM-resident) | both models' servers at `-lv 4`: `load_tensors` buffer report | identical CPU_Mapped footprints (272.81 MiB embd + **10,986.57 MiB PLE in BOTH**) and identical compute buffers (155.13/20.26 MiB); VAL body fully on SYCL0 (14,225.96 MiB) vs UD (10,578.81 MiB) | ❌ placement 100% identical |
| 6 | per-token workload difference via hparams | diff all `qwen4exp.*` KV (UD part-1 vs VAL) | 36/39 keys identical — every PLE/SSM/indexer/HC param; diffs = block_count 41→40 + nextn_predict_layers only | ❌ |
| 7 | backend support/gating gap for IQ3-family | source audit ggml-sycl: `GGML_SYCL_XMX_GATHER_TYPES_DEFAULT = ~0` (all 15 types on by default), fused-gemm eligibility lists IQ3_S/IQ3_XXS with IQ2 family, reorder tables + mmvq lists include them; expert shapes identical UD vs VAL ([2048,512,256]×256, fiff 512) | no gating difference on paper | ❌ (paper) |
| 8 | **production IQ3-family expert kernel path slow** | SURVIVOR — see analysis below; env-knob sweep in flight | implied ~1.4–1.5 GB/s effective on the expert role fits observed 333–555 ms/token | ⏳ |

## Survivor analysis (hypothesis 8)

- VAL is the only on-disk Qwen4 whose hot decode path is dominated by 3-bit
  IQ experts: band map from tensor dump — blk.0–9 = IQ3_S, blk.10–29 = IQ3_XXS,
  blk.30–39 = IQ3_S (`val_offsets.txt` / `p1_offsets.txt`). 432 MB/token of
  expert traffic = 20.6% of the 2095.8 MiB budget, served by 120 `mul_mat_id`
  calls/token (40 layers × 3 projections).
- Arithmetic: if those calls run at ~1.4–1.5 GB/s effective (vs UD's IQ2-family
  roles at ~60–70 GB/s effective), experts alone account for ~290–310 ms/token
  ≈ the observed 333–555 ms budget. Everything else in VAL's hot path
  (Q4_K qkv_gate, Q5_K ssm_out/shared, Q6_K output/attn, Q8_0 hc) is proven
  fast in production by UD running at 30+ t/s with the same formats in similar
  shapes (Q5_K logits 269 MB/token, Q6_K ssm_out ×30).
- kernel-lab measured IQ3_S GEMV at 37.9–41.6 GB/s with OUR harness kernels —
  production llama.cpp SYCL kernels for this type are implied ~10× slower
  ("enabled" ≠ "optimized" in the fused-gemm/mmid dispatch for iq3_s layouts).

## Env-knob sweep results (2026-12-08T03:21Z, complete)

5 configs × tg128 REPS=2, VAL single file, `-p 0 -n 128` (logs:
`envsweep_*.log` in this directory):

| config | tg128 (t/s) |
|---|---|
| baseline band (campaign/split runs, `-p 512`) | 1.8–3.0 |
| `GGML_SYCL_PRIORITIZE_DMMV=1` | 1.28 ± 0.10 |
| `GGML_SYCL_MMID_ESIMD=0` | 1.30 ± 0.00 |
| `GGML_SYCL_MMVQ_WIDE=0` | 1.14 ± 0.02 |
| `GGML_SYCL_DYNAMIC_PRECISION=BF16` | 1.19 ± 0.04 |
| `GGML_SYCL_XMX_GATHER_SHAPES=0` | 1.08 ± 0.07 |

**No recovery from any knob** — all five expert-path selectors converge on the
same ~830 ms/token band (tight σ). Two readings: (a) every IQ3_S expert-kernel
implementation on this stack is equally slow, or (b) the bottleneck is not the
expert kernel selection at all. The slightly lower band vs campaign runs is
consistent with `-p 0` (no prefill context) vs `-p 512`, or session drift;
it does not affect the verdict. No env workaround exists among these five.

Control check: `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` is NOT a valid IQ3_S
control — `inkling2_loop` architecture with Q2_0/IQ1_S experts (the IQ3_S in
its name applies elsewhere); different graph and formats.

## Round 2 (in flight): -ot format-band bisection + traces

Directional logic: moving a role group to CPU leaves time ~unchanged iff that
group was already ~PCIe-class slow on device; a fast group moved to CPU makes
decode 25%+ slower. Runs (`~/kernel-lab/round2.sh`, REPS=1):
- `ot_exps`: ALL experts → CPU (`ffn_(gate|up|down)_exps=CPU`)
- `ot_xxs`: IQ3_XXS band (blk.10–29) experts → CPU
- `ot_sband`: IQ3_S band (blk.0–9, 30–39) experts → CPU
- `memtrace`: `GGML_SYCL_MEMTRACE=1` capture
- `sycldebug`: `GGML_SYCL_DEBUG=1 GGML_SYCL_DEV_DEBUG=1` capture

GGML_PERF/LLAMA_PERF do NOT exist as cmake options in this tree (checked
2026-12-08); if bisection is inconclusive, definitive per-op timing needs
custom instrumentation (patch ggml-sycl event timing around MUL_MAT_ID, or
link production backend ops into a kernel-lab harness).

Knobs still untested (round 3 if needed): `GGML_SYCL_MMID_SCHED` (unbounded
bit), `GGML_SYCL_ENABLE_FUSION=0`, `GGML_SYCL_ENABLE_DNN`, `GGML_SYCL_USM_SYSTEM`,
`GGML_SYCL_ENABLE_VMM=0`, `GGML_SYCL_XMX_MAX_COLS`, `GGML_SYCL_ENABLE_GRAPH=1`
(default 0!), `GGML_SYCL_BMG_VRAM_CHECK`.

## Implications (independent of final root cause)

1. **Quant co-design (open PLAN item):** the bytes axis (+8.3% VAL traffic) is
   NOT the dominant term — per-format production-kernel maturity is. A tier's
   real cost = bytes × (1 / production-kernel-rate-for-that-format), and the
   kernel-rate term varies ~10–40× across formats on this stack. The (d)
   recommendation memo must be built on production-kernel benchmarks per
   format, not roofline percentages alone.
2. **Engine design (Phase 2):** XMX-native expert kernels are the core
   differentiator — kernel-lab already shows 37–42 GB/s is achievable for IQ3_S
   shapes vs ~1.5 implied in production. The converter's format-support matrix
   must ship with per-format production-vs-ours kernel benchmarks.
3. **Artifact layout:** UD-style PLE isolation (part-2 = PLE-only file) is
   proven harmless-to-neutral and is required for the loader's PLE-only path.
   Converter must emit split topology with correct `split.*` KV keys:
   `split.no` UINT16 (type 2), `split.count` UINT16 (type 2),
   `split.tensors.count` INT32 (type 5) = TOTAL tensors across parts; loader
   expands sibling splits only when `split.count > 1` is present in the passed
   file (llama-model-loader.cpp ~600–640); part-2 must contain exactly one
   tensor named `per_layer_token_embd.weight` for the PLE-only path
   (llama-model-loader.cpp:647–648).
4. **Tooling added:** `scripts/val_split_ple.py` (verified GGUF surgery),
   `scripts/gguf_model_info.py` offsets mode (per-tensor offsets + INFO_END +
   FILE_SIZE), `-lv 4` placement-probe pattern, `~/kernel-lab/val_placement_probe.sh`
   + `lv4_probe.sh` (host).

## Raw evidence (this directory)

- `val_split_bench.log`, `val_split.log` — surgery split + verdict bench (1.81 t/s)
- `val_probe_out.log`, `val_probe_server.log` — server probe: timings, majflt/minflt/RSS samples, fused-top-k lines
- `lv4_val.log`, `lv4_ud.log` — `-lv 4` placement reports (buffer sizes both models)
- `p1_offsets.txt`, `p2_offsets.txt`, `val_offsets.txt` — tensor dumps (surgery verification + expert band map)
- `ud_kv.txt`, `val_kv.txt` — qwen4exp.* KV dumps (hparam diff)
- campaign-1 stamped logs: `../qwen4-35b-a3b-val-apex_sycl_*.{log,energy.csv}` (PR #13)
- env-sweep logs: `../pathology-investigation/envsweep_*.log` (land with the sweep commit)
