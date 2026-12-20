# inferzero 2026.12.20.02 on Arc Pro B50 — benchmark lane record (2026-12-20)

Lane: results/inferzero-bench-20261220 (branch results/inferzero-bench-20261220).
TYPE: REPORTING lane — community benchmark record + upstream issue draft. Not a
GO/NO-GO verdict lane; the bars are measurement-quality bars (PRE-REGISTRATION.md).

STATUS: COMPLETE (W1+W2+W3 all cells rc=0; every window QUIET). Lane paused mid-drafting
per user directive 2026-12-20 ~19:0xZ and finalized at resume (~21:4xZ) by the parent
(no re-dispatch); host rebooted post-lane, artifacts intact. No GitHub posting —
drafts only (docs/INFERZERO-BENCH-20261220-POST.md + docs/INFERZERO-124-COMMENT-DRAFT.md).

## 1. Software under test

- inferzero 2026.12.20.02, tag commit 822d6d6d8b2ced017a9b10c8b173bee343eec016
  (resolved via GitHub API refs/tags/2026.12.20.02; release published 2026-12-20T15:20:04Z).
- Tarballs (host ~/inferzero-bench-20261220/dl/, sha256 in raw/run-20261220/tarball-sha256.txt):
  linux-x64 c65f24003ed474e9c5612d7f0fc89ce028e149c5a5ac2dc82f715506835e8395,
  kit bd680b6097f22722fcfa5f612fa67a887b0ba9c17ce150d9d41c63dd8bf4565f.
- PREBUILT.txt stamp: built 2026-12-20 22:19, g++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0
  (release binaries are g++-built, not icx).
- zero-launcher.sh --check: rc=0, all ok (raw/run-20261220/zero-launcher-check.txt).
- Tooling: engine/bin/runz (bench cells), kit/bin/membw_probe (bandwidth stamp, cell G).
- FORBIDDEN AND NOT RUN: runz --kernel-kit (B-series ban, rizagp #124 comment
  2026-12-20T05:45:42Z — "It lost the GPU on every 16-lane card").

## 2. Environment (full stamps: raw/run-20261220/env-stamp.txt)

- KVM guest (QEMU) of an ASRock N100M-class Proxmox box; B50 VFIO-passthrough.
  Ubuntu 26.04.1 LTS, kernel 7.0.0-48-generic; 3 vCPU (Intel N100); 15 GiB RAM;
  / 501 G at 93% used, VIRTUALIZED storage.
- GPU: Intel Arc Pro B50 16 GB (Xe2 Battlemage G21, 8086:e212 @ 01:00.0, drm card1,
  renderD128), driver xe; engine sees "Intel(R) Arc(TM) Pro B50 Graphics, driver
  26.40.40196.15, PCI id 0xe212"; "15.65 GiB free of 15.92 GiB VRAM (Sysman): memory
  plans count 15.13 GiB"; "no 8-lane sub-groups, so the 16-lane kernels".
- Runtimes: L0 loader libze_loader.so.1.34.0; compute-runtime intel-opencl-icd +
  intel-ocloc 26.40.40196.15-1~26.04~ppa1; oneAPI 2026.1.
- PCIe: docs/HOST.md record = physical negotiated link Gen3 x2 (~1.6-1.8 GB/s
  effective); x2-vs-x4 wiring UNRESOLVED (user asserts x4; the record stands).
  In-guest lspci LnkSta = QEMU emulation floor, NOT cited. Empirical cross-checks
  below (load-time derivations + membw probe) — no direct H2D copy test in this lane.
- VRAM sysfs: this kernel/driver exposes NO mem_info_vram_used (verbatim "No such
  file or directory" for both /sys/class/drm/card1/device/ and debugfs dri/1);
  VRAM-free checks used process-absence + fuser renderD128 + engine-load-success.
- VRAM-free verification evidence per window: w1 STOP_DONE "proc_left=[none]
  port8080_listeners=0 renderD128_holders=0" (same shape in w2).

## 3. Model

- P1 (the serving model, ran successfully — no fallback needed):
  Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf (11,876,524,128 B) +
  -00002-of-00002.gguf (11,520,258,240 B). qwen4exp, 41 blocks, MTP block present
  (qwen4exp.nextn_predict_layers=1), split.count=2, Unsloth imatrix quant.
- P2/P3 not needed (P1 loaded clean on first try; verbatim success path in the logs).
- Engine load accounting (verbatim, A-warm1): "loaded: 40 layers, n_embd 2048, vocab
  248320 | GPU buffers 13.94 GiB | W8 resident | chunk 2048 | ctx 656 | load 27453 ms"
  — the engine counts 40 loaded layers for this 41-block model (recorded as-is; the
  engine's own accounting, not re-derived here). "model words: moe qsa flashnext mtp".

## 4. Weight placement / streaming behavior (verbatim engine lines)

- Expert cache fully GPU-resident: "expert cache 9.38 GiB (100 % of 9.38 GiB experts,
  10240 slots), staging 140 MiB in host memory"; "the RAM tier lowered from 7.0 to
  0.5 GiB: the experts the GPU's cache does not hold (0.0 GiB)".
- Per-process expert-cache refill from virtualized SSD: "cache filled from the SSD:
  10.07 GB in 22.3 s" (A-cold) / "in 20.4 s" (A-warm1) — 0.46-0.51 GB/s observed
  range across the lane. This ~20 s refill happens on EVERY process launch (the
  in-GPU cache does not persist across processes; the on-disk expert file does).
- PLE table (part 2) NOT warmed: "PLE table not warmed: 13.9 GiB of RAM free after
  the load less 0.5 planned (...), 14.7 needed (the table and 4 for the system);
  its rows are read from the SSD as they are needed (ARC_PLE_WARM=1 warms it anyway)".
  Measured cost in-lane: "host: ... PLE rows 135 ms (one token at most 2 ms)" (A-warm1,
  synthetic), up to "PLE rows 484 ms (one token at most 139 ms)" (D-text, real text).
- XMX used for prompt GEMMs after the start-up check: "XMX on for the prompt GEMMs
  (results checked against DP4a), with 2D block loads"; MoE expert GEMMs too:
  "expert GEMMs of prompt chunks on XMX from the raw rows (ARC_MOE_RG_XMX=1)" +
  "moe_rg on XMX for IQ2_XXS experts: the same results as DP4a bit for bit".
  No ARC_NO_XMX hint anywhere (env stamp: ARC env empty = shipping defaults).
- Prompt attention: "prompt attention on XMX (bit-identical to attn_q8, checked)" and
  "prompt attention as flash attention on XMX (attn_fx, 16 x 8 tokens x 2 heads a
  work-group; against attn_q8: max difference 1.1e-02 of the output range)".
- QSA on by default: "Qwen4 with its trained sparse attention (QSA; ARC_QSA=0: full
  attention)". DeltaNet ahead-products on: "DeltaNet with its products made ahead
  (ARC_GDN_AHEAD), pieces of 2048 tokens: checked against gdn_chunk".
- Kernel spills (informational, engine says "nothing to do"): "kernel gemm spills 896
  bytes per thread to memory (... -DXMX ...)" and 640-byte variants.
- Generation weight reads (engine's own counter): "weights read: 2541 MB per token,
  109.3 GB/s (52 % of this GPU's measured 210 GB/s)" (A-warm1); expert hits 100 %
  ("generation 41600 hits / 0 misses").
- JIT kernel cache location: ~/.inferzero/kernels/drv-26.40.40196.15/ (131 MB after
  W1; persists across processes — B-warm1 clean after A-cold JIT proves it); expert
  file under ~/.inferzero/zero/models/... (9.8 GB tree total).

## 5. Bench matrix results (W1; commands + stats per PRE-REGISTRATION)

Prompt source: engine default --bench-pp (made-up tokens) for A/B/C — the community
standard shape. Caveat (runz --help): made-up tokens "use few of a MoE model's
experts"; D quantifies the real-text delta on our side. llama.cpp anchors use
llama-bench's synthetic prompt — cross-engine deltas carry this caveat.

### Cold vs warm (reported separately, never blended)

| Cell | class | load (s) | pp runs (tok/s) | tg (t/s) | notes |
|---|---|---|---|---|---|
| A-cold (pp512/n128) | COLD | 170.5 | r0 462.5 / r1 511.4 / r2 507.3 | agg 3.49; first step 33850.1 ms JIT; engine cold-excl note 44.99 | one-time 29.2 s expert-file write + full kernel JIT; step med 22.1 ms |
| B-cold4k (pp4096/n256) | COLD-shape | 27.9 | r0 103.4 (39627.8 ms, 4k-shape JIT) / r1 591.8 / r2 595.8 | agg 9.06; first step 22489.8 ms JIT; cold-excl note 44.18 | generation kernels at 4k ctx depth JIT on first use |

Engine's own cold/warm reporting (verbatim, A-cold): "(the first step took 33850 ms,
likely the generation kernels built on the first run after an update; without it:
44.99 tokens/s. A second run has no such step)" — issue #226 class, self-reported.
Driver-level kernel cache makes the cost ONE-TIME per kernel image (B-warm1 clean).

### Warm sets (n=3 per cell; median/min/max/rel-sd; ALL windows QUIET 3.4-5.6 s)

| Cell | metric | median | min | max | rel-sd |
|---|---|---|---|---|---|
| A-warm (pp512/n128) | pp tok/s (mean of process runs 1-2) | 522.95 | 508.00 | 523.20 | 1.68% |
| A-warm | tg128 aggregate t/s | 43.01 | 42.99 | 43.77 | 1.03% |
| A-warm | tg128 steady t/s (1000/median step) | 45.45 | 45.45 | 45.87 | 0.53% |
| A-warm | load s | 27.45 | 24.97 | 29.55 | 8.39% |
| B-warm (pp4096/n256) | pp tok/s (mean of runs 1-2) | 590.70 | 589.65 | 593.45 | 0.33% |
| B-warm | tg256 aggregate t/s | 42.64 | 42.57 | 42.74 | 0.20% |
| B-warm | tg256 steady t/s | 44.05 | 44.05 | 44.05 | 0.00% |
| B-warm | load s | 30.38 | 28.56 | 30.71 | 3.87% |

Per-rep detail: A-warm pp means 508.00 / 523.20 / 522.95; tg agg 42.99 / 43.77 / 43.01;
steady 45.45 / 45.87 / 45.45. B-warm pp means 593.45 / 589.65 / 590.70; tg agg 42.74 /
42.57 / 42.64; steady 44.05 x3. No cell breached the contamination bar (rel-sd > 20%
or rep > 2x median) — no F-remedy cells needed. Raw: raw/run-20261220/w1/*.log +
*.stamp; re-parse with parse_runz.py (committed).

### C (issue-template hand path: --bench-pp 4096 --n 128 --prof), n=1

pp4096 warm-mean 589.45 tok/s (runs 569.9/589.9/589.0); tg128 aggregate 41.13 t/s
(first step 206.1 ms residual); steady 43.86. Prompt profile (verbatim header):
"GPU time by kernel (last profiled forward): total 6564.5 ms" — top rows:
hc_gemm_f32 1661.43 ms 25.3% (f32, 1.81 TOPS, 324 launches), moe_down 1024.18 ms
15.6%, moe_gateup 881.66 ms 13.4% (XMX 13.53 TOPS), gemm_qkv 591.73 ms 9.0%,
attention 318.95 ms 4.9%, gemm_z 294.46 ms 4.5%. Full profile in w1/C-prof.log.
Observation for upstream (no verdict implied): the single largest prompt-phase kernel
here is the f32 HC-mixer GEMM (hc_gemm_f32), not an XMX int8 path.

### G (bandwidth stamp, kit/bin/membw_probe --gib 1 --seconds 3)

"GPU alone ... 219.0" GB/s read; "best CPU alone: 9.8 GB/s (3 threads) against the
GPU's 219.0 GB/s" (raw/run-20261220/w1/g-membw.log). A READ-bandwidth probe, not an
H2D copy test; the engine's own profile lines cite "this GPU's measured 210-215 GB/s".

### H2D / PCIe empirical derivation (load-time based, labeled as a derivation)

Warm load = 25.0-30.7 s of which 19.7-21.8 s is the 10.07 GB SSD expert refill
(0.46-0.51 GB/s — virtualized-storage-bound). The remaining ~5-10 s covers weight
placement into 13.94 GiB of GPU buffers + kernel checks; a pure-PCIe derivation is
NOT separable from this line alone, so the lane records the HOST.md Gen3-x2 figure
with its caveat and the catduckgnaf x8 comparison point (5.6 GB/s, #131) WITHOUT
claiming a measured in-guest link number. Disk-side finding stands regardless:
every process launch re-reads ~10 GB of expert data from virtualized storage.

## 6. W2 results (D text-cell + E GDN arm first pass) + W3 (E-arm re-run)

### D (real-text generation, amendment-2 form): n=1

"generation: 256 tokens in 6273.6 ms (40.81 t/s)" — real-text routing (the kit's
233-byte code prompt) vs 42.57-42.74 aggregate on synthetic prompts (B-warm):
real-text routing costs ~4% here; "PLE rows 484 ms (one token at most 139 ms)"
is the visible difference (vs 75-135 ms total on synthetic). Expert hits still
100% (82240/0).

### E arm, W2 first pass (order off,on,on,off — upstream form verbatim)

RAN, with a lane-side recording fault: the w2.sh loop keyed labels on the env
value only, so runs 1-2's logs were overwritten by runs 3-4 (same label,
truncating redirect). Full incident record + reconstruction:
raw/run-20261220/w2/INCIDENT-E-LABEL-COLLISION.md. Surviving numbers:

| Run | env | wall | generation | MTP |
|---|---|---|---|---|
| 1 (off) | 0 | 299 s (first --mtp use: MTP kernel JIT) | 40.45 t/s (3164.6 ms) — transcript-recovered, JIT-affected | 122 drafts, 72 accepted (59.0 %), 2.29 tok/pass |
| 2 (on) | 1 | 41 s | LOST (overwritten before poll) | - |
| 3 (on) | 1 | 37 s | 47.37 t/s (2702.0 ms); fused line present | 122/72 (59.0 %), 2.29 |
| 4 (off) | 0 | 37 s | 46.40 t/s (2758.3 ms); no fused line | 122/72 (59.0 %), 2.29 |

Warm on-vs-off from the surviving pair: 47.37 vs 46.40 = +2.1% — inside the
run-to-run spread (off runs 46.40 / 47.64 across W2/W3 = 2.7%), i.e. NOT yet a
demonstrated gain on this card. MTP acceptance identical in every run (bitwise-
consistent drafting, as upstream claims).

### E arm, W3 re-run (unique labels; remedy per section 4-F spirit)

Clean 3-cell re-run after the W2 recording fault (window 18:57:02-19:00:46Z; all
cells rc=0; pre/post probes 4.34-5.25 s QUIET; unique labels; raw/run-20261220/w3/):

| Run | fuse | wall | generation | TTFT | MTP | fused line |
|---|---|---|---|---|---|---|
| r1 | 0 | 38 s | 47.64 t/s (2686.9 ms / 128 tok) | 256.5 ms (206.6 t/s) | 122/72 (59.0 %), 2.29 tok/pass | absent |
| r2 | 1 | 39 s | 46.93 t/s (2727.6 ms) | 252.0 ms (210.3 t/s) | 122/72 (59.0 %), 2.29 | PRESENT |
| r3 | 1 | 33 s | 48.81 t/s (2622.5 ms) | 247.3 ms (214.3 t/s) | 122/72 (59.0 %), 2.29 | PRESENT |

Pooled reading (W3 clean set + the W2 surviving warm pair): off = {46.40 (W2 r4),
47.64 (W3 r1)}, mean 47.02; on = {47.37 (W2 r3), 46.93 (W3 r2), 48.81 (W3 r3)},
mean 47.70 -> +1.4 % on-vs-off with overlapping ranges = NOT a demonstrated gain
on this card/model at this n. MTP acceptance identical in all six warm runs
(122 drafts, 72 accepted, 59.0 %, 2.29 tok/pass, 56 passes) = the bitwise-consistent
drafting upstream claims, confirmed on a B50. The fused path is verified ACTIVE by
the engine's own line on the on-runs and absent on the off-run. MTP time (off r1):
drafting 230.4 ms, verification 2381.4 ms (42.5 ms a pass), verify_done 53.9 ms. On-run verification (r2): 2408.4 ms (43.0 ms a pass).
Kernel cache proven persistent across processes (r1 clean right after W2's JIT).

## 7. Comparison table (same card; anchors cited, never re-measured)

llama.cpp anchors: same card (B50), same P1 file, llama-bench shape (-p 512 -n 128
-r 3; provenance: results/engine-ab-20261218/ + results/prefill-bisect-20261218/):

| Engine / build | Shape | pp tok/s | tg tok/s | Provenance |
|---|---|---|---|---|
| llama.cpp SYCL serving anchor (gate-up-merge 3fa2d131d) | pp512/tg128 | 741.44 +/- 8.73 | 45.16 +/- 0.08 | docs/PLAN.md + engine-ab-20261218 + prefill-bisect-20261218 |
| llama.cpp upstream e2dd959de (bisect lane) | pp512/tg128 | 1032.88 +/- 3.20 | 32.53 +/- 0.65 | prefill-bisect-20261218/README.md |
| llama.cpp T1 XMX/GEMM series W1b2 | pp512/tg128 | 1065.02 +/- 4.66 | 46.90 +/- 0.58 | prefill-bisect-20261218/README.md |
| llama.cpp engine-tree W1b2 in-window baseline | pp512 | 730.99 +/- 18.62 | 43.97 +/- 0.48 | prefill-bisect-20261218/README.md |
| **inferzero 2026.12.20.02 (THIS lane, warm, n=3)** | pp512/tg128 | **522.95 median (508.00-523.20), rel-sd 1.68%** | **43.01 agg / 45.45 steady** | raw/run-20261220/w1/ |
| **inferzero (THIS lane, warm, n=3)** | pp4096/tg256 | **590.70 median (589.65-593.45), rel-sd 0.33%** | **42.64 agg / 44.05 steady** | raw/run-20261220/w1/ |

Reading (labels kept strict — prompt lengths never mixed in a delta):
- tg: inferzero steady 44.05-45.87 t/s vs the serving anchor's 45.16 +/- 0.08 —
  PARITY within ~2% (aggregate numbers incl. first-step residual: 42.6-43.8).
- pp512: inferzero 508-523 vs the serving anchor's 741.44 — about -30%; vs the
  T1-series tree's 1065.02 — about -51%. Different engine, different prompt-tool
  semantics (runz runs 3 in-process passes and reports each; mean of runs 1-2 taken,
  matching the community convention) — the delta is a cross-engine observation,
  not a like-for-like kernel claim.
- pp4096: 589.65-593.45 (IQ2_XXS). No llama.cpp pp4096 anchor on this file in the
  committed records (anchors are pp512-shaped) — labeled as such in the issue draft.

External B50 rows (DIFFERENT host — Unraid Docker, PCIe 3.0 x8, Xeon Gold 6140,
251 GB RAM — and DIFFERENT quant IQ4_XS unless noted; cite-only):

| Source | Model/quant | Shape | pp4096 | tg | Release/era |
|---|---|---|---|---|---|
| catduckgnaf #124 (2026-12-04T19:51Z) | Qwen4-35B-A3B UD-IQ4_XS, 1x B50 | pp4096/tg256 | 309.7-310.4 | 28.12-30.18 | 2026.12.05.01 |
| catduckgnaf #124 (2026-12-15T17:45Z) | same, precise mode | pp4096 | 700.0-712.4 (A row) | - | 2026.12.15.01 |
| catduckgnaf #124 (2026-12-15T17:45Z) | same, fast mode + UPMIX/CNORM | pp4096 | 1165.7-1323.9 | - | 2026.12.15.01 |
| brief-cited #131 row | Qwen4 UD-IQ4_XS | pp4096 single-card | ~311 | ~30.2 | release-era |
| brief-cited #124 row | Qwen3.8 27B dense | pp4K | 1089-1093 | 13.7 | main dab6c2ea 12-09 |

Environment deltas to state in any cross-host comparison: KVM guest + Gen3 x2
negotiated (x2-vs-x4 unresolved) + virtualized storage + 3-vCPU N100 host vs
catduckgnaf's bare-metal Unraid x8 + Xeon Gold. Quant delta: our P1 is IQ2_XXS
(their rows IQ4_XS) — fewer bytes/token, NOT directly comparable at pp.

## 8. Anomalies (verbatim where quoted; none unresolved)

1. A-cold first generation step 33850.1 ms + B-cold4k first step 22489.8 ms +
   B-cold4k pp run0 39627.8 ms — first-use kernel JIT (issue #226 class), self-
   reported by the engine, one-time per kernel image (driver cache; B-warm cells
   clean at 59-61 s wall). KEPT in the record, class-stamped, never laundered.
2. A-warm1 pp mean 508.00 vs A-warm2/3 ~523 — 3% spread inside the A cell
   (rel-sd 1.68%, below the 20% contamination bar); no re-run triggered per
   pre-registered rule; recorded as-is.
3. VRAM sysfs absence (section 2) — deviation from the brief's assumed check,
   evidence recorded.
4. W2's E-arm recording fault: section 6 + INCIDENT-E-LABEL-COLLISION.md; resolved
   by the W3 clean re-run (section 6). Nothing unresolved in the lane.

## 9. Serving stop/restore + downtime (as-run)

- Stop: screen -S serve-longctx -X quit + explicit-PID kill (pidfile), verified
  (proc gone, port free, renderD128 holders 0) — W1 18:19:06Z, W2 18:44:38Z.
- Restore: ~/arc-infer-serving/redeploy-longctx-max-r2.sh via the window script's
  EXIT trap (console-mode screen, health poll, pidfile, smoke). W1 restore verified:
  health {"status":"ok"}, new PID 590490, pidfile written, smoke "reply: pong",
  restore_done 2026-12-20T18:42:58Z (raw/run-20261220/w1/restore.log).
- Downtime: W1 = 18:19:06 -> 18:42:58 = 23m52s. W2 = 18:44:38 -> 18:54:58 = 10m20s
  (RESTORE_DONE pid 592185). W3 = 18:57:02 -> 19:00:46 = 3m44s (RESTORE_DONE pid
  593719). Lane total 37m56s vs the ~45 min budget - under, recorded as-run.
- Post-lane: serving then kept DOWN per user directive (explicit-PID kill ~19:04Z);
  the host rebooted user-side ~21:29Z and all lane artifacts survived (raw/ on disk;
  engine JIT cache warm at ~/.inferzero/kernels/). Serving restore when the user
  lifts the directive: ~/arc-infer-serving/redeploy-longctx-max-r2.sh (the script
  the window traps used), then /health + pidfile verify.

## 10. Provenance / reproducibility

- Raw evidence: raw/run-20261220/{env-stamp.txt, tarball-sha256.txt,
  zero-launcher-check.txt, setup-install-output.txt, runz-help-*.txt,
  website-bench-and-membw-help.txt, host-recon.txt, w1/, w2/}.
- Parser: parse_runz.py (committed; tested on the W1 logs — re-derives every number
  in section 5 from the raw logs).
- Re-run shape: unpack the two tarballs, stop serving, acquire a QUIET window
  (2 consecutive sha256-1GB probes <= 6.2 s), run the section-4/5 commands from
  PRE-REGISTRATION.md (amendments included) with engine/bin/runz.
- Upstream references: release
  https://github.com/rizagp/inferzero/releases/tag/2026.12.20.02 ; commit
  https://github.com/rizagp/inferzero/commit/822d6d6d8b2ced017a9b10c8b173bee343eec016 ;
  issue #124 https://github.com/rizagp/inferzero/issues/124 ; results page
  https://rizagp.github.io/inferzero/results.html.

## 11. Deliverables

- docs/INFERZERO-BENCH-20261220-POST.md — hardware-results issue draft (DRAFT markers).
- docs/INFERZERO-124-COMMENT-DRAFT.md — #124 cross-comment draft (DRAFT markers).
- Both for parent/user sign-off; NOT posted by this lane.