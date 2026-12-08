# VAL-APEX decode pathology — investigation record (2026-12-08)

Status: **RESOLVED 2026-12-08 — root cause: bf16 GEMV dispatch gap on
blk.1.ple_conv1d (637 ms/tok = 83.9% of VAL device time; 1319× UD's f16 twin
at 0.48 ms). Expert hypothesis REFUTED by per-op timing (iq3 = 1.23× iq2,
healthy). Verdict + mechanism + rate matrix: optime/FINDINGS.md (pulled to
this directory) + docs/QUANT-CO-DESIGN.md §3/§5. Recast confirmation bench
in flight.** Investigation history below (9 hypotheses, 7 eliminated en
route) retained as the method record. All tests stamped: host gpu-host (Arc Pro B50, xe driver,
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

## Round 2 results (2026-12-08T03:53Z, complete)

### -ot format-band bisection (tg128 REPS=1, `-p 0`; same-session baseline ~1.1–1.3)

| run | moved to CPU | tg128 (t/s) |
|---|---|---|
| ot_exps | ALL experts (40 layers) | **0.16 ± 0.00** |
| ot_xxs | IQ3_XXS band (blk.10–29) | 0.79 ± 0.00 |
| ot_sband | IQ3_S band (blk.0–9,30–39) | 0.81 ± 0.00 |

Moving expert tensors to CPU is catastrophic (5–7× slower) — far beyond what
PCIe bandwidth alone explains (432 MB/token ÷ 1.7 GB/s ≈ 254 ms). Each
cross-device expert boundary costs ~7+ ms of graph-split/sync overhead (all
experts: ~120 ops/token × ~45 ms ≈ 5.4 s/token ≈ the observed 6.25 s).
Consequence: `-ot` bisection cannot exonerate OR convict the on-device expert
kernels — CPU-side cost swamps the signal. Expert placement is not a tunable.

### Traces

- `GGML_SYCL_MEMTRACE=1`: emits no per-transfer lines (65-line log = runtime
  env dump + results only). Valuable side-effect: full runtime knob state
  captured (`round2_memtrace.log`) — XMX_GATHER_TYPES=-1 (all on) and
  SHAPES=255 confirmed live; ENABLE_GRAPH=0 despite GGML_SYCL_GRAPH compiled
  in; SPARSE_FA=0; DYNAMIC_PRECISION=F16 (F16 build); MMID_SCHED=1;
  XMX_MAX_COLS=80; oneDNN/MKL FA on; BMG_VRAM_CHECK=1; USM_SYSTEM=0.
- `GGML_SYCL_DEBUG=1 GGML_SYCL_DEV_DEBUG=1`: 101 MB / 870,582 lines for one
  tg128 run (raw stays on host: /tmp/round2_sycldebug.log). Line-shape census
  → per-token op volume (via host-scripts/op_profile.py):

  | op | /token |
  |---|---|
  | mul_mat | ~439 |
  | scale | ~204 |
  | UNARY | ~165 |
  | dsv4_hc_pre/post (HC fused ops) | ~161 |
  | sigmoid | ~152 |
  | add | ~126 |
  | **mul_mat_id (expert routing)** | **~121** (= 40 layers × 3 projections ✓) |
  | cpy / mul / silu | ~95 / ~94 / ~83 |
  | concat / fill / set_rows | ~61 / ~51 / ~50 |
  | dequantize_mul_mat_vec (DMMV) | ~52 |

  ≈ **1,854 op calls per token** → at the observed ~830 ms/token that is
  ~0.45 ms per op.

## Hypothesis 9 (new): per-token op volume / host dispatch overhead

VAL's graph executes ~1,854 ops/token. If per-op host-side cost (dispatch,
event sync, buffer management) is ~0.45 ms, that alone accounts for ~830
ms/token — no slow kernel required. Discriminator (round 3, in flight):
same census on UD-IQ2_XXS. If UD also runs ~1,854 ops/token at 30+ t/s
(≈0.018 ms/op), op volume is NOT the differentiator and the cost sits in
specific VAL kernels (the shape/type-level profile comparison then localizes
it); if UD's graph is materially smaller, the extra ops ARE the pathology.
Tools: host-scripts/op_profile.py + round3.sh (host: /tmp/op_profile.py,
~/kernel-lab/round3.sh).

## Round 3 results (2026-12-08T04:05Z, complete) — hypothesis 9 REJECTED

Op census comparison (profiles: `val_op_profile.txt`, `ud_op_profile.txt`;
raw UD debug log `round3_ud_debug.log`, 883,580 lines):

1. **Per-token op counts are IDENTICAL** (mul_mat 439.41/tok, mul_mat_id
   120.94/tok, scale 204.59, sigmoid 152.18, add 125.98, HC fused 80.62×2,
   … — equal to 2 decimals; UD's 41st block is the idle MTP head without
   spec flags). UD runs ~1,900 ops/token at 30–36 t/s (≈0.017 ms/op); VAL
   runs the same count at 0.18–0.45 ms/op. Op volume is not the
   differentiator → **hypothesis 9 rejected**.
2. **Debug-run timing decomposition** (both runs log-floor-dominated,
   ~875K lines × ~40µs ≈ 35–39 s): UD total 39.3 s → device ≈ 31 ms/token
   (healthy ✓); VAL total 106.7 s → device ≈ **560 ms/token (pathology
   confirmed independently of campaign numbers)**.
3. **Triple-level diff (role/type/path)** — all role differences are pure
   type swaps at identical shapes and op counts, plus two path changes:
   - experts: iq2_xxs/iq2_xs → **iq3_s/iq3_xxs** mul_mat_id, 432 MB/tok
   - output.weight (logits): q5_K → **q6_K** [2048→248320], 335 MB/tok
   - ssm_out ×30: q6_K → q5_K (166 MB); attn q/k/v ×10: q6_K → q5_K (81 MB)
   - hc_up ×80: UD q4_K via `quantize_row_q8_1` DMMV → VAL q8_0 plain mul_mat
   - shared-expert up: both `mul_mat_glu_dmmv_esimd`, q8_0 → q5_K
   - ssm_beta_alpha: UD q8_0 plain → VAL **bf16 via `to_fp16_sycl` DMMV**
     (small, ~2.6 MB/tok)
   - UD-only utility ops: fill[515]/cpy[259] @10/tok (indexer-related)

   Candidate ranking by (bytes × suspicion): #1 iq3 experts (432 MB, only
   hot role unique to VAL, mul_mat_id path unproven for iq3 in production);
   #2 output q6_K (335 MB, same shape proven fast as q5_K in UD — type
   kernel swap); #3 ssm_out q5_K (166 MB); #4 hc q8_0-plain path (189 MB).

## Round 4 results (2026-12-08T04:36Z, complete) — suspects #2/#3/#4 eliminated

Single-role CPU-offload probes (tg128 REPS=1, `-p 0`; same-session baseline
~1.1–1.3 t/s; logs `roleprobe_*.log` on host):

| probe | role(s) moved to CPU | tg128 |
|---|---|---|
| out | `^output.weight` (q6_K logits, 1 op/tok) | 0.62 |
| ssmout | ssm_out ×30 (q5_K) | 0.60 |
| attnqkv | attn q/k/v ×10 (q5_K) | 0.72 |
| shexp | shared experts ×120 (q5_K) | 0.49 |
| hcup | hc_up ×80 (q8_0 plain path) | 0.47 |

No role got faster on CPU — every probe landed ~2× SLOWER than baseline,
within ~1.5× of each other. Reading: any `-ot` CPU placement incurs a large
COMMON graph-partition penalty (~700 ms/token even for a 1-op move — far
above round-2's 7–45 ms/op split estimate; the penalty scales with the
reconfigured graph, not op count), and role-specific device cost is a
second-order signal on top. No probe shows the signature of a >300 ms device
pathology being removed (that would appear as a probe clearly faster than
its siblings). Suspects #2 (output q6_K), #3 (ssm_out q5_K), #4 (hc
q8_0-plain) eliminated as sole causes with medium-high confidence;
**#1 (iq3-family expert mul_mat_id, 432 MB/tok) stands** — the only hot
role unique to VAL and the one whose CPU probe was penalty-dominated
(ot_exps: 0.16).

Caveat: round-3 profiles were top-60-capped — output.weight lines may be
absent from the diff; uncapped re-dump + kernel-path string diff on the raw
logs in flight (host: /tmp/forensic.sh → *_op_profile_full.txt) to close
that gap before final verdict.

## Round 5 — VERDICT (2026-12-08T06:00Z): GGML_SYCL_OPTIME instrumented rebuild

Per-op device timing added to ggml-sycl (env-gated RAII drain guard in
ggml_backend_sycl_graph_compute_impl, +73 lines, zero change when unset;
v1 empty-event bracketing failed — dpct default_queue events do not order
behind submitted kernels on oneAPI 2026.1 — preserved as evidence). tg128
runs on both models, GPU exclusive. Full record: optime/FINDINGS.md.

**Root cause: `blk.1.ple_conv1d.weight` — ONE bf16 MUL_MAT (GEMV) per token,
src0 [4,1,8192] → dst [1,1,8192] (64 KB): median 637 ms/token = 83.9% of
VAL's steady-state device time (763.9 ms/tok). UD's f16 twin of the
identical shape: 483 µs — 1319×.** Mechanism: the GEMV fast-path chain
(ggml-sycl.cpp:5256–5271: mul_mat_vec_p021 / mul_mat_vec_nc / batched
to_fp16_nc) is gated on `src0->type == GGML_TYPE_F16`; the non-contiguous
bf16 weight falls to a generic per-element path (637 ms ≈ 8192 × 78 µs).
bf16 is NOT universally slow (ple_value [2048,2048] bf16 = 117 µs) — it is
the [4,1,8192] non-contiguous GEMV shape class.

**Expert hypothesis REFUTED:** iq3_s/iq3_xxs mul_mat_id = 19.0 ms/tok steady
(19–24 GB/s implied on 432 MiB) vs UD iq2 15.5 — 1.23× = the byte-traffic
delta + IQ3 dequant tax; 2.5% of device time. VAL-minus-ple = 122.8 ms/tok ≈
UD's 135.5 (common-mode floor) → every other VAL role already runs at UD-class
rates. Controls pass (qkv_gate q4_K 5.0 vs 4.5; output q6_K 148 GB/s).
Secondary bf16 item: ssm_beta_alpha [2048,64] ×30 spike tail (mean 35.1 vs
median 3.2 ms/tok). Prior eliminations explained: op-count census blind
(identical 1 call/token — a RATE diff at identical shape/count); -ot PLE
probes masked (single small tensor under the ~700 ms/token split penalty);
bytes-ranked suspect lists cannot see a 64 KB latency bug.

Host-state anomaly (documented by the run): prod re-runs same day gave VAL
0.97 / UD 8.06–8.89 t/s vs recorded 1.8–3.0 / 30–36 — BOTH depressed 2–4×
(majflt ~1400/s PLE mmap refault from NVMe + /proc/cpuinfo pinned 806.4 MHz
idle AND under load — host vCPU cap or frozen reporting in the KVM guest;
9.4 GB RAM vs 23–27 GB models, kswapd active). Ratios from back-to-back
same-instrument runs are robust; absolutes need re-measure after host
baseline recovery. dmesg clean (no xe faults).

Fix hierarchy: (1) model-side 4-byte recast BF16→F16 on ple_conv1d
(scripts/recast_ple_conv1d.py — type field is u32 in tensor-info; both types
2 B/elem so offsets/alignment untouched; applied to val-split part-1,
verified type=F16; CONFIRMED — Round 6 below); (2) upstreamable backend
gate fix (extend F16-only GEMV fast paths to BF16 or route around them);
(3) engine-side dispatch-coverage vetting (rate matrix = allowlist tool).

## Round 6 — CONFIRMATION (2026-12-08T06:29Z): the recast fixes the pathology

4-byte recast (`ple_conv1d` BF16→F16 on val-split part-1; verified
type=F16) + campaign-protocol benches on the stock binary, same degraded-host
day, back-to-back with an UD control:

| run | pp512 | tg128 |
|---|---|---|
| VAL unmodified (bf16 conv) | 229.60 ± 84.27 | 0.97 ± 0.02 |
| **VAL recast (f16 conv)** | **433.59 ± 91.61** | **6.82 ± 0.47** |
| UD control (same day) | 472.37 ± 12.07 | 8.07 ± 0.04 |

**tg 0.97 → 6.82 t/s = 7.0× from the recast alone** (prefill 1.9×). VAL-recast
reaches 84.5% of UD's same-day decode (consistent with VAL's +8.3% byte
traffic) and 92% of UD's same-day prefill. The per-op measurement's
prediction — "fixing ple_conv1d alone restores VAL to ~UD-class rates" — is
**CONFIRMED**. Host-state caveat: every number is depressed 2–4× today
(806 MHz vCPU cap + PLE mmap refault storm, Round 5); the healthy-host
expectation for VAL-recast is UD-class (~30 t/s) — re-measure after host
recovery.

Record hygiene: the first "VAL-fixed" log is actually the UNMODIFIED file
(an scp slip at launch mislabeled it — renamed `confirm_val_unmodified.log`);
the true recast run is `confirm_val_recast.log`. Investigation artifacts
reclaimed post-confirmation: val-split GGUFs (26.7 GB, disk 98%→87%);
reproduce with `scripts/val_split_ple.py` + `scripts/recast_ple_conv1d.py`
(~10 min total).

### Round 6 addendum — host-recovery re-measure (2026-12-08T07:28Z): host
still degraded; CPU-side, NOT RAM

Idle-host UD re-measure (campaign fa_on arm, stock binary, nothing else
running): **tg128 5.70 ± 0.31, pp512 463.94 ± 21.36** — below the morning
control (8.07 / 472.4) and 5–6× under the recorded healthy baseline
(30.4–35.8 / 673.5). Diagnostics stamped: pgmajfault delta during run =
**0** (refault storm ruled out as the cause — the morning's RAM pressure
was a symptom, not the driver); cpuinfo pinned 806.400 MHz pre AND post;
`sha256sum` 1 GB probe = 16.15 s real / 8.71 s user (**64 MB/s, ~54% CPU
utilization** — 5–10× under any sane x86 single-core rate; the real>user
gap fits cgroup quota throttling); /proc/stat steal delta 3.4% of total
(cumulative 781,923 ticks); no cpufreq sysfs in guest (QEMU, hypervisor
flag set). Verdict: the vCPUs genuinely run ~806 MHz-class slow and/or are
quota-throttled — **host-side** (KVM host governor/power cap, other-VM
contention, or the VM's cpu.max quota). Action belongs to the KVM host
owner; until recovered, absolutes on this stack are depressed 2–6× and only
same-window ratios are valid. The recast confirmation (Round 6) stands —
its VAL/UD comparison was same-window back-to-back.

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
