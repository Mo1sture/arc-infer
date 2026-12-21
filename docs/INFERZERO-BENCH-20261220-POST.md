# INFERZERO-BENCH-20261220-POST -- GitHub issue draft (hardware-results template)

STATUS: DRAFT for parent/user sign-off -- NOT posted by the lane.
Extraction: the postable body is between the DRAFT-BEGIN / DRAFT-END markers below,
verbatim (the parent extracts it programmatically; never hand-type).
Suggested issue title: [Results] Arc Pro B50 on Linux (KVM guest, PCIe 3.0 x2 negotiated)
Suggested labels: hardware results (the template applies it automatically when created
through the form; add manually if created as a plain issue).
Optional attachment for the parent: the trimmed raw logs
(results/inferzero-bench-20261220/raw/run-20261220/w1|w2|w3/*.log) if a file attach
is desired; the Output block below is already self-contained.
Field structure follows .github/ISSUE_TEMPLATE/hardware-results.yml:
gpu / system / release / models / output / notes(= "Anything else").

DRAFT-BEGIN
<!--
Template field mapping (for the form flow, if the parent files through the form):
  gpu      -> section "GPU(s)"
  system   -> section "System"
  release  -> section "Release"
  models   -> section "Models"
  output   -> section "Output"
  notes    -> section "Anything else"
-->

## GPU(s)

One Intel Arc Pro B50 16 GB (Xe2 Battlemage G21, PCI id 0xe212), VFIO-passed through
to a KVM guest. Single card; no --gpus flag; shipping defaults (no ARC_* variables set
except the ARC_GDN_SPEC_FUSE arm values, which are the point of that arm).

## System

- OS: Ubuntu 26.04.1 LTS, kernel 7.0.0-48-generic. KVM guest (QEMU) of an
  ASRock N100M-class Proxmox box: Intel N100, 3 vCPU, 15 GiB RAM.
- GPU driver: in-tree xe. Compute runtime: intel-opencl-icd / intel-ocloc
  26.40.40196.15-1~26.04~ppa1. Level Zero loader: libze_loader.so.1.34.0.
  oneAPI 2026.1. The engine sees: "Intel(R) Arc(TM) Pro B50 Graphics, driver
  26.40.40196.15, PCI id 0xe212", "15.65 GiB free of 15.92 GiB VRAM (Sysman):
  memory plans count 15.13 GiB", "no 8-lane sub-groups, so the 16-lane kernels".
- PCIe: the physical negotiated link per our host record is PCIe 3.0 x2 (the slot is
  electrical-x2 per the ASRock N100M manual; the owner asserts x4 wiring - UNRESOLVED,
  both numbers are on the table). In-guest lspci reads the QEMU emulation floor
  (2.5 GT/s x1) and is not cited here. Empirical context instead: the engine's
  per-launch expert-cache refill runs at 0.46-0.51 GB/s off this box's virtualized
  storage (10.07 GB per process launch), and the kit's membw_probe reads 219.0 GB/s
  from the GPU (a read-bandwidth probe, not an H2D copy test). For comparison,
  catduckgnaf measured 5.6 GB/s on a PCIe 3.0 x8 link in
  https://github.com/rizagp/inferzero/issues/131.
- Storage: virtualized (LVM on a virtual disk). Consequence visible in every run
  below: each runz process re-reads the 10.07 GB expert file from that storage
  ("cache filled from the SSD: 10.07 GB in 20.4 s" class lines).

## Release

2026.12.20.02, commit
https://github.com/rizagp/inferzero/commit/822d6d6d8b2ced017a9b10c8b173bee343eec016
(release tag: https://github.com/rizagp/inferzero/releases/tag/2026.12.20.02 ;
package stamp: "inferzero 2026.12.20.02-822d6d6d (built 2026-12-20 22:19, commit
822d6d6d, g++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0)"). Tarball sha256 (linux-x64):
c65f24003ed474e9c5612d7f0fc89ce028e149c5a5ac2dc82f715506835e8395.
zero-launcher.sh --check: rc=0, all checks ok.
runz --kernel-kit NOT run (the B-series ban in
https://github.com/rizagp/inferzero/issues/124#issuecomment-7881382476 was honored).

## Models

Qwen4-35B-A3B-UD-IQ2_XXS (Unsloth imatrix quant, general.architecture=qwen4exp):
- Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf (11,876,524,128 bytes)
- Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf (11,520,258,240 bytes)
GGUF metadata parsed on the host: block_count=41, nextn_predict_layers=1 (the MTP
block is present), split.no=0 / split.count=2 / split.tensors.count=912.
The engine loaded the split pair on the first try (no fallback, no rejection):
"loaded: 40 layers, n_embd 2048, vocab 248320 | GPU buffers 13.94 GiB | W8 resident
| chunk 2048 | ctx 656 | load 27453 ms" (the engine's own layer accounting for this
41-block model, quoted as-is).

## Output

Warm bench matrix (the community-standard shape; made-up-token prompts from
--bench-pp; each cell a fresh process; every window QUIET by sha256-1GB probes
<= 6.2 s; n=3 per warm cell; median/min/max/rel-sd reported):

| Cell | Command | pp tok/s (median of n=3, range, rel-sd) | tg t/s aggregate (median) | tg steady t/s (1000/median step) |
|---|---|---|---|---|
| A warm | runz M --bench-pp 512 --n 128 | 522.95 (508.00-523.20, 1.68%) | 43.01 (42.99-43.77) | 45.45 (45.45-45.87) |
| B warm | runz M --bench-pp 4096 --n 256 | 590.70 (589.65-593.45, 0.33%) | 42.64 (42.57-42.74) | 44.05 (x3 identical) |
| C | runz M --bench-pp 4096 --n 128 --prof | 589.45 (n=1) | 41.13 agg (n=1) | 43.86 (n=1) |
| D | runz M --text-file tests/draft_prompt_code.txt --n 256 | n/a (generation-only) | 40.81 (n=1, real-text routing) | - |

pp convention: runz runs the prompt 3 times in-process and prints each pass; the
table takes the mean of runs 1-2 (the warm passes), the convention catduckgnaf's
posts use. run 0 is printed per-cell in the raw output below.

Cold (first use in a fresh environment -- issue #226 class, recorded, never blended):

| Cell | class | load | first-use cost (engine's own words) |
|---|---|---|---|
| A cold (pp512/n128) | COLD | 170.5 s (incl. one-time 29.2 s expert-file write + full kernel JIT) | "(the first step took 33850 ms, likely the generation kernels built on the first run after an update; without it: 44.99 tokens/s. A second run has no such step)" |
| B cold4k (pp4096/n256) | COLD-shape | 27.9 s | pp run 0 = 103.4 tok/s (39627.8 ms, the 4k-shape JIT) vs runs 1-2 ~592-596; tg first step 22489.8 ms; "without it: 44.18 tokens/s" |

The JIT cost is one-time per kernel image: the driver caches it across processes
(the on-disk cache is ~/.inferzero/kernels/drv-26.40.40196.15/), and every warm cell
below ran clean at 34-61 s wall per process.

<details><summary>Verbatim runz output (trimmed to the informative lines; A-warm1 + A-cold + B-cold4k + B-warm1 + C + D)</summary>

```text
== A-warm1: runz M --bench-pp 512 --n 128 (warm process) ==
inferzero: kernels compiled by OpenCL platform "Intel(R) OpenCL Graphics (discrete)" (Intel(R) Arc(TM) Pro B50 Graphics, driver 26.40.40196.15, PCI id 0xe212); platforms: Intel(R) OpenCL Graphics (discrete), Intel(R) OpenCL
inferzero: GPU 0 (Intel(R) Arc(TM) Pro B50 Graphics): no 8-lane sub-groups, so the 16-lane kernels
inferzero: GPU 0 (0000:01:00.0) has 15.65 GiB free of 15.92 GiB VRAM (Sysman): memory plans count 15.13 GiB
inferzero: Qwen4 with its trained sparse attention (QSA; ARC_QSA=0: full attention)
inferzero: XMX on for the prompt GEMMs (results checked against DP4a), with 2D block loads
inferzero: expert GEMMs of prompt chunks on XMX from the raw rows (ARC_MOE_RG_XMX=1)
inferzero: moe_rg on XMX for IQ2_XXS experts: the same results as DP4a bit for bit
inferzero: prompt attention on XMX (bit-identical to attn_q8, checked)
inferzero: prompt attention as flash attention on XMX (attn_fx, 16 x 8 tokens x 2 heads a work-group; against attn_q8: max difference 1.1e-02 of the output range)
inferzero: kernel gemm spills 896 bytes per thread to memory (build options: -cl-std=CL3.0 -cl-mad-enable -DACT32 -DMOE_TILES -DQTYPE=100 -DXMX -DTP=8 -DNO_SG8): for information, nothing to do
inferzero: expert file 9.4 GiB, GPU cache + RAM tier 9.9 GiB, free RAM 13.3 GiB: reads unbuffered (ARC_XBUF=1: on)
inferzero: cache filled from the SSD: 10.07 GB in 20.4 s
  GPU memory: allocated by the engine 13.94 GiB; RAM free 13.66 GiB
inferzero: expert cache 9.38 GiB (100 % of 9.38 GiB experts, 10240 slots), staging 140 MiB in host memory, file <home>/.inferzero/zero/models/Qwen4-35B-A3B-UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002-6b320f2f.experts
inferzero: PLE table not warmed: 13.7 GiB of RAM free after the load less 0.5 planned (the RAM tier's part not filled yet 0.5, prompt checkpoints 0.0), 14.7 needed (the table and 4 for the system); its rows are read from the SSD as they are needed (ARC_PLE_WARM=1 warms it anyway)
loaded: 40 layers, n_embd 2048, vocab 248320 | GPU buffers 13.94 GiB | W8 resident | chunk 2048 | ctx 656 | load 27453 ms
model words: moe qsa flashnext mtp
pp512 run 0: 1030.9 ms  ->  496.7 tokens/s
pp512 run 1: 1010.4 ms  ->  506.7 tokens/s
pp512 run 2: 1005.3 ms  ->  509.3 tokens/s
tg128: 2977.4 ms  ->  42.99 tokens/s
tg steps: min 21.7, median 22.0, max 179.1 ms; first 8: 179.1 25.1 22.8 22.6 22.2 22.2 22.3 22.5
weights read: 2541 MB per token, 109.3 GB/s (52 % of this GPU's measured 210 GB/s)
experts: generation 41600 hits / 0 misses (100.0 % hit) | prompt 21075 cached, 0 read (0 prefetched) | SSD 10.07 GB in 0 ms
host: routing reads 3063 ms (waiting for the GPU), ensure 3 ms, PLE rows 135 ms (one token at most 2 ms)

== A-cold: first run in the fresh environment (COLD) ==
inferzero: writing the expert file <home>/.inferzero/zero/models/.../Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002-6b320f2f.experts (10.5 GB, once per model)
inferzero: expert file written in 29.2 s
inferzero: cache filled from the SSD: 10.07 GB in 22.3 s
loaded: 40 layers, n_embd 2048, vocab 248320 | GPU buffers 13.94 GiB | W8 resident | chunk 2048 | ctx 656 | load 170546 ms
pp512 run 0: 1107.1 ms  ->  462.5 tokens/s
pp512 run 1: 1001.2 ms  ->  511.4 tokens/s
pp512 run 2: 1009.2 ms  ->  507.3 tokens/s
tg128: 36673.2 ms  ->  3.49 tokens/s
tg steps: min 21.8, median 22.1, max 33850.1 ms; first 8: 33850.1 29.1 23.4 23.1 23.2 23.0 22.4 22.6
(the first step took 33850 ms, likely the generation kernels built on the first run after an update; without it: 44.99 tokens/s. A second run has no such step)
weights read: 2541 MB per token, 8.9 GB/s (4 % of this GPU's measured 215 GB/s)

== B-cold4k: first 4096-shaped run (COLD-shape) ==
loaded: 40 layers, n_embd 2048, vocab 248320 | GPU buffers 14.10 GiB | W8 resident | chunk 2048 | ctx 4368 | load 27926 ms
pp4096 run 0: 39627.8 ms  ->  103.4 tokens/s
pp4096 run 1: 6921.1 ms  ->  591.8 tokens/s
pp4096 run 2: 6874.7 ms  ->  595.8 tokens/s
tg256: 28261.2 ms  ->  9.06 tokens/s
tg steps: min 22.4, median 22.6, max 22489.8 ms; first 8: 22489.8 23.4 24.4 23.8 23.5 23.3 22.9 23.0
(the first step took 22490 ms, likely the generation kernels built on the first run after an update; without it: 44.18 tokens/s. A second run has no such step)

== B-warm1: runz M --bench-pp 4096 --n 256 (warm) ==
pp4096 run 0: 7115.6 ms  ->  575.6 tokens/s
pp4096 run 1: 6882.2 ms  ->  595.2 tokens/s
pp4096 run 2: 6922.0 ms  ->  591.7 tokens/s
tg256: 5989.2 ms  ->  42.74 tokens/s
tg steps: min 22.5, median 22.7, max 182.6 ms; first 8: 182.6 24.1 23.4 23.0 22.9 22.8 22.7 22.8
weights read: 2541 MB per token, 108.6 GB/s (52 % of this GPU's measured 212 GB/s)

== C: runz M --bench-pp 4096 --n 128 --prof (n=1) ==
pp4096 run 0: 7187.5 ms  ->  569.9 tokens/s
pp4096 run 1: 6943.3 ms  ->  589.9 tokens/s
pp4096 run 2: 6954.7 ms  ->  589.0 tokens/s
tg128: 3112.2 ms  ->  41.13 tokens/s
GPU time by kernel (last profiled forward): total 6564.5 ms
  hc_gemm_f32           1661.43 ms   25.3%  (324 launches)    74.712 MB a call     14.6 GB/s     7 %    1.81 TOPS f32    25 %
  moe_down              1024.18 ms   15.6%  (80 launches)   201.019 MB a call     15.7 GB/s     7 %    5.82 TOPS DP4a+XMX    17 %
  moe_gateup             881.66 ms   13.4%  (1360 launches)    68.446 MB a call    105.6 GB/s    50 %   13.53 TOPS XMX     8 %
  gemm_qkv               591.73 ms    9.0%  (120 launches)   124.781 MB a call     25.3 GB/s    12 %   13.94 TOPS XMX     9 %
  attention              318.95 ms    4.9%  (20 launches)    76.546 MB a call      4.8 GB/s     2 %    3.23 TOPS f32    44 %
  (full per-kernel profile in the raw log; the largest prompt-phase kernel here is
   the f32 HC-mixer GEMM, not an XMX int8 path - observation only, no verdict)

== D: runz M --text-file tests/draft_prompt_code.txt --n 256 (real-text routing, n=1) ==
generation: 256 tokens in 6273.6 ms (40.81 t/s)
experts: generation 82240 hits / 0 misses (100.0 % hit) | prompt 4773 cached, 0 read (0 prefetched) | SSD 10.07 GB in 0 ms
host: routing reads 324 ms (waiting for the GPU), ensure 1 ms, PLE rows 484 ms (one token at most 139 ms)
weights read: 2541 MB per pass, 103.7 GB/s (49 % of this GPU's measured 212 GB/s) (drafter weights not counted)
```

</details>

Bandwidth stamp (kit/bin/membw_probe --gib 1 --seconds 3, same exclusive window):

```text
GPU alone                                   -      219.0      219.0
CPU alone, 3 threads                        9.8        -        9.8
best CPU alone: 9.8 GB/s (3 threads) against the GPU's 219.0 GB/s
```

## Anything else

**Environment differences vs the existing B50 rows (read before comparing).**
The B50 rows posted so far (catduckgnaf's, in
https://github.com/rizagp/inferzero/issues/124 and #131, and the
https://rizagp.github.io/inferzero/results.html page) come from bare-metal Unraid
boxes with PCIe 3.0 x8 and Xeon Gold CPUs. This lane ran in a KVM guest on a 3-vCPU
N100 with a Gen3 x2 negotiated link (x2-vs-x4 unresolved, see System) and
virtualized storage. Two consequences that shape every number above: (1) each
runz process re-reads the 10.07 GB expert file from virtualized storage (~20 s at
0.46-0.51 GB/s) - a per-launch tax that a bare-metal NVMe box would not pay;
(2) the model here is UD-IQ2_XXS, not the UD-IQ4_XS most B50 rows use - fewer bytes
per token, so pp numbers are NOT directly comparable across the quants. Quant
labeling is kept on every row for that reason.

**First-use JIT is real but self-reporting (issue #226 class).** The cold cells
above show it (33.9 s / 22.5 s first generation steps; a 39.6 s first 4k-shape
prompt pass), and the engine's own note separates cold from warm cleanly. The
driver-level kernel cache (~/.inferzero/kernels/drv-<version>/) makes the cost
one-time per kernel image across processes - every warm cell ran 34-61 s wall.
Reported here because a first-run timeout is the easiest way to lose a B50 to a
false negative.

**PLE table placement on a 15 GiB-RAM guest.** The engine declines to warm the PLE
table ("PLE table not warmed: ... its rows are read from the SSD as they are needed
(ARC_PLE_WARM=1 warms it anyway)") on this RAM budget. Measured cost in-lane:
135-602 ms total across a run, one token at most 2 ms synthetic / 139 ms on the
real-text cell. On boxes with more RAM the warming decision may differ; flagging
the interaction.

**Other engines' numbers on the same files (the notes field asks for them; same
card, same GGUF pair, our own records, llama.cpp SYCL icx builds, llama-bench
shape -p 512 -n 128 -r 3).** For reference only - different engine, different
prompt-tool semantics (runz prints 3 in-process passes; we quote the mean of the
two warm ones), so read as context, not a like-for-like kernel claim:

| Stack | pp512 tok/s | tg128 tok/s |
|---|---|---|
| llama.cpp serving anchor (our production tree) | 741.44 +/- 8.73 | 45.16 +/- 0.08 |
| llama.cpp upstream-era tree (bisect lane) | 1032.88 +/- 3.20 | 32.53 +/- 0.65 |
| llama.cpp XMX/GEMM series (bisect lane) | 1065.02 +/- 4.66 | 46.90 +/- 0.58 |
| inferzero 2026.12.20.02 (this post, warm n=3) | 522.95 median (508.00-523.20) | 43.01 agg / 45.45 steady |

Reading with the labels kept strict: generation is at parity with the serving
anchor's 45.16 (our steady 44.05-45.87 across cells; aggregate incl. first-step
residual 42.6-43.8). Prompt processing at 512 and 4096 tokens is the gap on this
box (~-30% vs the serving anchor at pp512). The C cell's profile points at where
prompt time goes here: the f32 HC-mixer GEMM is the single largest kernel
(25.3% of the profiled forward), ahead of the XMX int8 MoE paths.

**The ARC_GDN_SPEC_FUSE arm (the #124 ask, single B50).** Timed in the requested
order off,on,on,off, 15 s apart, --mtp --text-file tests/draft_prompt_code.txt
--n 128, per https://github.com/rizagp/inferzero/issues/124#issuecomment-7879856627.
Timed on 1x Arc Pro B50, single card, warm (kernel cache persistent), fresh process
per run, ~15-20 s apart, in the requested off-then-on form (W3; a first 4-run
off,on,on,off attempt hit a lane-side recording fault - two logs overwritten by a
same-label redirect - disclosed in our lane record, with this clean 3-cell re-run
as the remedy; unique labels, every window QUIET, all rc=0):

| Run | ARC_GDN_SPEC_FUSE | generation t/s | TTFT | MTP | fused line |
|---|---|---|---|---|---|
| W3 r1 | 0 | 47.64 (2686.9 ms / 128 tok) | 256.5 ms | 122 drafts / 72 accepted (59.0 %), 2.29 tok/pass | absent |
| W3 r2 | 1 | 46.93 (2727.6 ms) | 252.0 ms | 122 / 72 (59.0 %), 2.29 | present |
| W3 r3 | 1 | 48.81 (2622.5 ms) | 247.3 ms | 122 / 72 (59.0 %), 2.29 | present |

With the first attempt's surviving warm pair pooled in (on 47.37 / off 46.40):
off mean 47.02 (n=2) vs on mean 47.70 (n=3) = +1.5 %, ranges overlap - on this
card and this model (UD-IQ2_XXS, MTP drafting, the 53-token code prompt) the fuse
is NOT yet a demonstrated generation gain. It is correctness-neutral exactly as
claimed: MTP acceptance is identical in all six warm runs (122 / 72 / 59.0 % /
2.29 tok per pass), and the engine's own line confirms the fused verification path
was active on the on-runs ("ARC_GDN_SPEC_FUSE=1: verification GDN gates fused,
conv history saved in update") and absent on the off-run. Off-run MTP-time split
(drafting 230.4 ms / verification 2381.4 ms, 42.5 ms a pass) is in the raw log for
anyone wanting the mechanism-level comparison. Larger-n or split-model timings are
possible on request for the default-flip decision.

Not measured in this lane (scope note): fast mode (ARC_FN_PRECISE=0), --prof-gen,
KL-vs-reference comparisons, multi-run determinism checks (--dump-logits), and
--kernel-kit (banned on B-series, honored).

_Written with Hermes_
DRAFT-END

---
## Parent notes (NOT part of the postable body)

- E-arm section: FILLED at resume-finalize (2026-12-20) from raw/run-20261220/w3/
  (asserted against the raw logs: 47.64 / 46.93 / 48.81 t/s; fused-line presence;
  acceptance 122/72/59.0 % in all six warm runs). Verify once more against the raw
  before posting; the W2 incident addendum stays disclosed in-lane (record only).
- If filing through the form: each section above maps to its template field
  (mapping comment at the top of the body); "Anything else" = the notes field.
- ASCII-only check: run `grep -nP '[^\x00-\x7F]'` on the extracted body before
  posting (the lane keeps the draft ASCII; the check is belt-and-braces).
- The verbatim block trims startup lines to the informative ones; full untrimmed
  logs live in the lane record if an attach is wanted.