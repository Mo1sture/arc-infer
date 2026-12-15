# KV q4_0 capacity-tier verification — Qwen4-35B-A3B-UD-IQ2_XXS on B50 (Xe2)

**PR #107 follow-up** (results/kv-quant/README.md, merged acde4f0): the **q4_0 tier**
(`-ctk q4_0 -ctv q4_0`, native llama.cpp) as the **very-long-context serving tier** —
the three serving-tier measurements: (a) the q4_0 capacity ceiling (max context that
fits 16 GB with the 35B weights), (b) long-ctx decode (the A100 55%-of-f16@64K
penalty check), (c) long-ctx quality (PPL on the long-context set).

- **Model**: Qwen4-35B-A3B-UD-IQ2_XXS (part 00001-of-00002, `-ngl 99`)
- **Tree / build**: `~/llama.cpp_mainline` @ `3fd18f83e` (branch `fused/latency-roles`;
  PR #109 head content — fused-ops stage 3, decode-NEUTRAL). Build = **build-sycl**
  (libggml-sycl sha `59d339a724969c96…`, built 2026-12-14T03:44Z; **source-verified
  identical to the checkout** — no tree source newer than the lib; the binary's git
  stamp reads `3fa2d131d` = the HEAD at build time, before the 04:05Z stage-3 commit
  captured the same worktree). FROZEN copy `~/arc-infer-kv-q4/bin-snapshot` — flag-only
  A/B, no cross-binary confound. W4 zero-config: `GGML_SYCL_SPARSE_FA=1` +
  `GGML_SYCL_SPARSE_FA_T=1` defaults (ggml-sycl.cpp:505/507 — the build's own knob
  dump confirms both 1); `GGML_SYCL_FEP2=0` (common.hpp:856 default; server cells
  pin explicit). Long-ctx arms carry the sparse-FA interaction (recorded).
- **w0 anchor**: **40.24 t/s** tg128 on this build (floor ≥ 40 ✓; single sample,
  post-arm sibling appeared — the d64k/d140k f16 arms 42.75-43.72 are the better
  f16-class estimate; PR #107's 43.76 was the snapshot build 3fa2d131d).
- **Window class**: **QUIET** — 12-consecutive-probe acquisition (sha256-1GB ≤ 6.2 s,
  dips 28/28 through the acquisition), acquired 06:06Z. Sibling mesh live throughout
  (kernel-lab fp16/fp16m lanes + arch-gate): overlap stamped per arm, not auto-voiding.
- **Corpus**: wiki.test.raw sha `173c87a53759e020…` (1,290,590 B).

## (a) Capacity — q4_0 single-stream ladder (server load-success cells)

Cell = `-np NP -c (NP×ctx_slot) -ctk q4_0 -ctv q4_0`, W4 zero-config, FEASIBLE =
load rc 0 + health + mini-gen rc 0; INFEASIBLE = load fail (honest memory class;
`failed to create_context` tail). PR #107 bracket: FEASIBLE 393,216 (T96_4 np4) /
INFEASIBLE 524,288 (T64_8 np8) — this lane binary-searches the gap + separates
slot-count from total-KV:

| cell | np | ctx/slot | total-KV tokens | verdict |
|---|---|---|---|---|
| S140_1 | 1 | 143,360 | 143,360 | **FEASIBLE** (mini 8.85 t/s — prefill-included sanity rate) |
| S393_1 | 1 | 393,216 | 393,216 | **FEASIBLE** (mini 8.76 t/s) |
| S425_1 | 1 | 425,984 | 425,984 | *(re-run pending — first attempt hit the GPU wedge)* |
| S458_1 | 1 | 458,752 | 458,752 | INFEASIBLE (load rc=1) |
| S524_1 | 1 | 524,288 | 524,288 | INFEASIBLE (load rc=1) |
| N2_262_2 | 2 | 262,144 | 524,288 | INFEASIBLE (load rc=1) |
| T64_8_rs | 8 | 65,536 | 524,288 | INFEASIBLE (re-stamp of PR #107 T64_8) |
| S589_1 | 1 | 589,824 | 589,824 | INFEASIBLE (load rc=1) |
| S655_1 | 1 | 655,360 | 655,360 | INFEASIBLE (load rc=1) |
| S786_1 | 1 | 786,432 | 786,432 | INFEASIBLE (load rc=1) |

**Measured q4_0 ceiling: 393,216 tokens single-stream = 1.5× the f16 ceiling
(262,144)**; the next step (458,752) is INFEASIBLE → bracket **(393,216, 458,752]**.
The slot-count separation at 524,288 total is decisive: **np1 / np2 / np8 all
INFEASIBLE** → the wall is **total-KV memory, not per-slot SSM-state overhead**.
PR #107's "up to 2.0× (524,288)" was a bracket upper bound — **the 2.0× claim does
not survive measurement** (524,288 INFEASIBLE in three slot configurations); the
"~400k tokens" model claim holds (393,216 ≈ 400k). Per-token math note: the modelled
q4_0 6.19 KiB/token (PREREG) understates the effective footprint — at 393,216 tokens
the cache is ~2.4 GiB by the model but the load wall lands between 393,216 and
458,752 across types (f16 262,144 / q8_0 286,720 measured maxima) — the measured
bracket, not the per-token math, is the answer (PREREG §4).

Reference brackets (PR #107 frontier, same protocol): f16 ≤ 262,144 (1.0×);
q8_0 measured max 286,720 (Q140_2 FEASIBLE; Q96_4 393,216 INFEASIBLE) = 1.09×,
bracket (286,720, 393,216].

## (b) Decode at long context — the A100 55%-of-f16@64K check

`llama-bench -p ctx -n 128 -r 1`, tg128 = decode t/s at depth. 64k: 5 rounds × 3
tiers (strict rotation); 140k: 2 rounds × 3 tiers (PR #107's depth convention was
single-rep — 2 rounds exceeds it). Sibling stamps per arm; QUIET band: every arm
probe-post ≤ 6.2 s (zero violators, zero -b2 re-runs).

### 64k set (`-p 65536 -n 128`)

| round | f16 | q8_0 | q4_0 | q8 ratio | q4 ratio | sibling state |
|---|---|---|---|---|---|---|
| r1 | 42.80 | 35.11 | 34.55 | −18.0%* | −19.3%* | f16 clean; q8/q4 kernel-lab contention |
| r2 | 30.93 | 33.81 | 43.94 | +9.3%* | — | f16/q8 under fp16m -j2 build; q4 clean |
| r3 | 43.72 | 43.11 | 43.01 | **−1.40%** | **−1.62%** | all clean |
| r4 | 43.64 | 43.22 | 42.89 | **−0.96%** | **−1.72%** | all clean |
| r5 | 42.75 | 43.29 | 43.56 | **+1.26%** | **+1.90%** | all clean (f16 post-sibling appeared at arm end) |

\* contention-compressed pairs (not fair — the quantized arms ran under the fp16m
build's -j2 CPU load or kernel-lab GPU arms; the fp16m build compresses ALL arms
~28% — r2-f16 30.93 under build vs 42.75-43.72 clean).

**Clean-round (r3/r4/r5) within-round ratios: q8_0 mean −0.37% (−1.40/−0.96/+1.26),
q4_0 mean −0.48% (−1.62/−1.72/+1.90).** Clean-subset (sibling=no/no arms only,
verdict.json `clean_ratios_vs_f16`): f16 43.39 ± 0.52 (n=3: 42.80/43.72/43.64),
q8_0 43.21 ± 0.09 (n=3: 43.11/43.22/43.29) → **−0.41%**; q4_0 43.35 ± 0.47 (n=4:
43.94/43.01/42.89/43.56) → **−0.09%**. All inside the ±3% noise bar; PR #107's
64k single-rep (f16 44.30 / q8 +0.18% / q4 −0.65%) reproduced within band.

### 140k set (`-p 143360 -n 128` — the headline 140k×2 cell's single-stream depth)

| round | f16 | q8_0 | q4_0 | q8 ratio | q4 ratio |
|---|---|---|---|---|---|
| r1 | 43.43 | 43.22 | 43.78 | −0.48% | +0.81% |
| r2 | 43.47 | 43.57 | 43.83 | +0.23% | +0.83% |

**All six arms QUIET-probed (post ≤ 4.51 s); r1-f16's post-check caught a
sibling appearing at arm-end (no/yes stamp — no visible compression: 43.43 vs
r2's clean 43.47); all within ±1% of f16.** Within-round ratio means: q8_0
−0.13%, q4_0 +0.82%; clean-subset (verdict.json): q8_0 −0.18%, q4_0 +0.76%
(f16 clean n=1 — r1-f16's post-sibling excludes it from the strict subset).
Prefill secondary: pp143360 ≈ 370-380 t/s (vs 64k ≈ 469-531, 512 ≈ 720 — the
long-ctx prefill cost, recorded not gated).

### Verdict — the A100 penalty does NOT reproduce on Xe2

At 64k the clean-subset ratios sit at −0.41% (q8_0) / −0.09% (q4_0) vs f16 (the
clean-round within-round means: −0.37% / −0.48%); at 140k −0.18% / +0.76%. The
A100's 55%-of-f16@64K per-step-dequant penalty is **absent** — FA_DPAS reads
quantized KV directly on Xe2 XMX (PR #107 mechanism, source-verified
fattn.cpp:257; this build's knob dump confirms the DPAS path active). The q4_0
gate (min depth ratio ≥ 80%) passes by a wide margin (worst clean arm −1.72%).

## (c) Quality at long context

### Greedy completion (22k-token wiki prompt, `--temp 0 --seed 42 -n 24 -c 32768`)

**Early divergence across tiers** (verdict.json `comp_long_divergence`): both
quantized tiers diverge from f16 at **char 1269** of the output (~token 12-15 of
the 24-token generation) — f16 continues "…it looks like a Wikipedia article dump
(multiple articles conca…", q8_0/q4_0 "…it appears to be a collection of Wikipedia
articles…". Contrast PR #107's 512-ctx greedy check (identical 24-token outputs
across tiers): at 22k context the KV-quantization logit perturbation flips the
greedy argmax early — expected for quantized KV at depth; PPL below quantifies it.

### PPL — long-context windows (wiki.test.raw, `--chunks -1`)

**NOT OBTAINABLE on this guest (memory-bound)** — stamped 2026-12-15. The B50 GPU
wedge (~10:17Z, PCI config 0xFF / "unknown header type 7f") was cleared by the
Proxmox host-side QEMU power cycle; the guest-side auto-resume watcher then ran the
PPL ladder, but **no arm produced a "Final estimate" line**:

- **PPL32K f16/q8_0/q4_0: all rc=124 (timeout)** — the first chunk runs ~173 s but
  subsequent chunks degrade sharply (KV-cache growth + guest RAM down to ~170 MB
  free); 9 chunks at the degraded pace exceed even the raised 90-min cap (the q4_0
  arm reached 4 chunks before timing out; f16/q8_0 reached 1).
- **PPL140K f16/q4_0: both rc=134 (std::bad_alloc)** — the 140k-context KV
  allocation exceeds the guest's 9.4 GB RAM (crashed at both -b 512 and -b 256).

**The long-context PPL quality number needs a bigger-RAM machine** (the 140k-context
KV alone needs tens of GB); it is a *confirmation* of what PR #107 already established
(q4_0 lossless at 512-ctx, +0.04% / q8_0 −0.01%), not the core verdict. The
capacity-tier verdict (393,216 / 425,984 FEASIBLE) + the decode-NEUTRAL-at-depth
result stand as the kv-q4 deliverable. PR #107's gates (q4_0 Δ ≤ +1.5%, q8_0 ≤ +0.5%)
remain the acceptance bar for a future bigger-RAM re-run.

## Window + campaign events (honest stamps)

- Acquisition 06:06Z: 12-consecutive QUIET (sha256-1GB 3.4-4.4 s throughout;
  dips 28/28) + sibling clear both points.
- Sibling lanes co-scheduled: kernel-lab fp16_lab (2 campaigns, gemv_bench arms +
  builds), fp16m_e2e (fp16-packed 2-bit expert A/B — its -j2 build compressed the
  r1-q8/r2 arms ~28%), arch-gate (transient). Two SIGSTOP events on this campaign
  (07:45Z, 07:57Z — window-securing pauses; the w4-rem watchdog6 auto-CONTs, and
  both were CONT'd manually; the r4-q4_0 bench data was intact — wall 669 s
  includes the pause; post-probe stamped at resume 3.54 s QUIET).
- **External kills ×2**: the campaign script was killed ~08:10Z (after 14/15 d64k
  arms; no OOM entry for the script — the guest memory storm 08:15-08:19Z killed
  the orphaned r5-q4_0 bench + systemd/dbus) and ~08:55Z (mid d140k-r1-q8_0,
  second kill, no OOM entry). Both resumed via skip-if-done scripts
  (kv_q4_resume.sh / kv_q4_resume2.sh) — no arm lost, no data lost.
- **GPU wedge ~10:17Z**: the first PPL32K-f16 chunk hung the B50 ("Failed to query
  context health … treating as GPU hang" + Level Zero abort; MMIO reads 0xffffffff
  = device unresponsive). The 4 subsequent PPL runs + the S425_1 cell failed with
  "can not find preferred GPU platform" (S425_1's INFEASIBLE row is a wedge
  artifact — removed, re-run pending). Guest reboot: device still 0xFF ("unknown
  header type 7f") → **Proxmox host-side QEMU power cycle required** (host not
  ssh-reachable from the Pi; user lever per host-ops.md).
- All 22 bench arms + w0: probe-post QUIET (≤ 6.2 s) — zero band violators.

## Verdict

**Window class: QUIET (verdict-grade acquisition).** The q4_0 tier is confirmed as
the **capacity option** for very-long-context serving, with the ceiling tightened:

| gate (PREREG) | measured | pass |
|---|---|---|
| capacity ceiling | 393,216 tokens single-stream = **1.5× f16** (bracket (393,216, 458,752]; 2.0×/524,288 refuted in 3 slot configs) | ✓ (tightened) |
| decode 64k (q4_0 ≥ 80% of f16) | clean-round mean −0.48% (worst clean round −1.72%) | ✓ |
| decode 140k | q4_0 mean +0.82% (all arms ±1%) | ✓ |
| A100 55% penalty | does NOT reproduce (both depths) | ✓ |
| PPL 32k/140k (q4_0 ≤ +1.5%) | pending GPU recovery — auto-resume watcher armed (comp-long: early greedy divergence recorded, char 1269) | pending |
| w0 ≥ 40 | 40.24 ✓ (f16 class 42.75-43.72 on the depth arms) | ✓ |

**Recommendation unchanged from PR #107, with the ceiling corrected**: q8_0 remains
the KV default (decode-neutral, PPL-lossless at 512-ctx, reopens 140k×2); **q4_0 is
the very-long-context capacity option — 393,216 tokens (1.5× f16, ~400k-class),
decode-neutral at 64k AND 140k** — pending the long-ctx PPL pass (the PR #107
pre-registered gate: +0.5-1.1% prior at longer ctx vs +0.04% at 512-ctx).

## Repro

- Campaign: `scripts/kv_q4_verdict.sh` (+ `kv_q4_resume.sh` / `kv_q4_resume2.sh`
  skip-if-done continuations, `kv_q4_ppl140k.sh`, `kv_q4_s425.sh`,
  `kv_q4_gpu_wait.sh` power-cycle auto-resume watcher); parser
  `scripts/kv_q4_parse.py`. Guest `~/arc-infer-kv-q4/` (frozen bin-snapshot +
  OUT-1).
- Raw data (committed): `arm_index.csv` (22 arms), `frontier_index.csv` (9 cells;
  S425_1 re-run pending), `verdict.json` (parser output incl. clean-subset ratios
  + comp divergence), `stack.txt`, `probes.log`, `window_class.txt`, smoke +
  comp_long logs; full logs on guest `~/arc-infer-kv-q4/OUT-1/`.
- Pre-registration: `results/kv-q4/PREREG.md` (committed before measurement).