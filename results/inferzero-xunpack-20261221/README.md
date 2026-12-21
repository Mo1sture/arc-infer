# inferzero 2026.12.21.04 ARC_MOE_XUNPACK NT-ladder + #253 fold-in — lane record (2026-12-21)

Lane: results/inferzero-xunpack-20261221 (branch results/inferzero-xunpack-20261221).
TYPE: REPORTING lane — maintainer-ask benchmark record + TWO upstream posting
drafts (#124 ladder answer, #253 follow-up). Not a GO/NO-GO verdict lane; the
bars are measurement-quality bars (PRE-REGISTRATION.md + AMENDMENT-1).

STATUS: COMPLETE at window close 2026-12-21T18:19:14Z — every cell rc=0
(ladder 6/6, Scope A 8/8, Scope B 4/4, Scope C 1/1, Scope D 1/1 = 20 runs),
every window probe QUIET (3.34-3.93 s). ONE post-cells incident: the EXIT-trap
restore hit `redeploy rc=126` (Permission denied — the redeploy script's exec
bit was stripped mid-window by something outside the lane); the lane restored
serving manually ~3 min later. Serving end-state UP + verified. Downtime
as-run ~63 min (17:19:14Z -> ~18:22:1xZ). No GitHub posting by the lane; no
self-merge; no censor_public.sh; no github-remote push.

## 1. Software under test (pinned)

- .04: inferzero 2026.12.21.04, tag commit fc1d1a84 (full
  fc1d1a8430fa914adf96a97c2bf7d3c303e139df, GitHub API refs/tags; release
  published 2026-12-21T16:22:18Z). Host dir ~/inferzero-xunpack-20261221/.
  Tarball sha256 (raw/run-20261221/tarball-sha256.txt):
  linux-x64 de1d5bafeedcecf45104e6e6afce1614e698736106f4b8c17229e497400e6f48
  (8,333,059 B), kit f4a3a39d0d69b79ed967ac480b3d94e5e182ded74217a2c6c2474514ebdf1605
  (7,526,284 B; kit unpacks OVER the engine tree — bin/KIT.txt). PREBUILT:
  "inferzero 2026.12.21.04-fc1d1a84 (built 2026-12-21 23:21, commit fc1d1a84,
  g++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0)". zero-launcher --check rc=0
  all ok (raw-setup/zero-launcher-check.txt).
- .03 (Scope B, "as literally specced" per the fold-in directive):
  inferzero-2026.12.21.03-731bbce2-linux-x64.tar.gz (8,283,730 B, sha256
  2b6e2944351eba04d91f6896b0f96c29aa4e108f04cd71ea9dcfe97c0ee2b9d5). PREBUILT:
  "inferzero 2026.12.21.03-731bbce2 (built 2026-12-21 11:20, commit 731bbce2,
  ...)". zero-launcher --check rc=0 (raw-setup/zero-launcher-check-03.txt).
- Model: ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
  (11,876,524,128 B) + -00002-of-00002 (11,520,258,240 B) — our serving pair,
  engine-resolved first-try on .02 and here on both .03 and .04.
- Mode: fast = ARC_FN_PRECISE=0; precise = Qwen4 default (ARC_FN_PRECISE
  verified UNSET per run — env stamps). FORBIDDEN AND NOT RUN: runz
  --kernel-kit (B-series ban, rizagp #124 2026-12-20T05:45Z).
- Scope C tool: ~/llama.cpp_mainline/build-sycl/bin/llama-bench
  (exe sha256 33f71df65fe119e7..., version "1.1.1-dev (build 13020, commit
  cfba3269f)", built IntelLLVM 2026.1.1; GGML_SYCL_F16: yes per its banner) —
  the T1-synced stamped bench (results/release-gate-t1sync-20261221/).
- Scope D flag check: `--faster-precise` IS present in .04's runz --help
  (raw-setup/runz-help-full.txt line 60) — rizagp's "not in a release yet"
  was written 07:51Z, before the .04 release (16:22Z). Exercised best-effort.

## 2. Environment (full stamps: raw/run-20261221/env-stamp-prewindow.txt)

KVM guest (QEMU) of the ASRock N100M-class Proxmox box; B50 VFIO-passthrough.
Ubuntu 26.04.1, kernel 7.0.0-48-generic; 3 vCPU; 15 GiB RAM; / 501G at 96%
used, 20G free at pre-reg (rose to 28-29G mid-window — host-side, see §9.7).
GPU: Intel Arc Pro B50 16 GB (Xe2 Battlemage G21, 8086:e212 @ 01:00.0, xe
driver bound); engine lines: "no 8-lane sub-groups, so the 16-lane kernels",
"memory limit 14.63 GiB (GPU share 15.13 - 0.5 for the driver)". L0 loader
1.34, compute-runtime 26.40.40196.15, oneAPI 2026.1. PCIe: owner-resolved
x2-electrical, Gen3 x2 negotiated (#253 clarification comment 7903771978) —
NO in-guest lspci LnkSta claims anywhere in this lane.

## 3. Load-time / placement behavior (verbatim engine lines)

- .04 fast (ladder runs): "loaded: 40 layers, n_embd 2048, vocab 248320 | GPU
  buffers 12.59 GiB | W8 just-in-time | chunk 2048 | ctx 4128 | load 88319 ms"
  (cold run 1) / ~20.3-20.7 s warm; "model words: moe qsa flashnext mtp";
  "HC mixers of prompt chunks: f32 down + up (ARC_HC_F32=1)" (new .04 line).
- .04 precise (a1/d1): "GPU buffers 14.10 GiB | W8 resident" (a1-p2 warm load
  20591 ms); MTP+precise 14.38 GiB, MTP+fast 13.28 GiB (a2 loads).
- XHOST (the .04 default-on ask): EVERY .04 run prints "inferzero: experts in
  the RAM tier read in place on their first use (ARC_XHOST=2): the tier holds
  every expert the GPU's cache does not; ARC_XHOST=0 turns it off" — BUT the
  tier line reads "the RAM tier lowered from 6.9 to 0.5 GiB: the experts the
  GPU's cache does not hold (0.0 GiB)" and the cache is
  "expert cache 9.38 GiB (100 % of 9.38 GiB experts, 10240 slots)" at 4K ctx:
  the tier holds NOTHING -> the feature is INERT on this card (recorded, not
  inferred: both lines are verbatim from the load).
- .03 at 32K (Scope B): NO XHOST line (the .04 feature); instead the cache
  GIVES UP ROOM to the longer context exactly as rizagp predicted: "expert
  cache 8.92 GiB (95 % of 9.38 GiB experts, 9740 slots)" + "the RAM tier
  lowered from 6.6 to 1.0 GiB: the experts the GPU's cache does not hold
  (0.5 GiB)" + at generation depth: "experts: generation 45483 hits / 70
  misses (99.8 % hit) | prompt 268308 cached, 9 read (7538 prefetched) | SSD
  10.07 GB in 10095 ms (1.00 GB/s) | RAM tier 0.54 GB, 7118 records from it
  (complement: 7617 demoted, 7118 reused, 0 evicted, 0 not kept: tier full, 0
  on prompts)" + "RAM tier room: free 0.05 GB in 44 ranges (the largest 4.59
  MB), holding 41 x 0.92 MB 33 x 1.02 MB 29 x 1.15 MB; ... 0 experts in both
  the cache and the tier".
- Per-launch SSD refill unchanged on .04: "cache filled from the SSD: 10.07 GB
  in 15.9-16.4 s" every process launch (the .02 lane's ~20 s class).
- Expert file: ONE in-place file reused across .02/.03/.04 —
  ~/.inferzero/zero/models/Qwen4-35B-A3B-UD-IQ2_XXS/...-6b320f2f.experts
  (10,519,318,528 B) — no versioned rewrites, no disk growth from either
  engine (ledgers: expert-trees-{pre-ladder,after-ladder1,after-ladder,before-03,after-03}.txt).
- Kernel cache: 155 MB pre-ladder -> 253 (after ladder-1) -> 262 (after
  ladder) -> 422 (after Scope A) -> 533-621 MB (after Scope B) at
  ~/.inferzero/kernels/drv-26.40.40196.15/ (persists across processes; .03 and
  .04 add their own images to the same driver-keyed dir).
- PLE: "PLE table not warmed: ..." line on every run (unchanged behavior).

## 4. The ladder (#124 ask; .04, fast mode, `runz M --bench-pp 4096 --prof`)

Command shape per the ask (no --n; runz default --n 16 -> tg16 lines print).
Fresh process per run; env per PRE-REG §3, verified by env stamps (runs 1/6:
ARC_MOE_XUNPACK count 0; NT runs: exactly the three ARC_ vars). pp convention:
mean of in-process runs 1-2 (run 0 printed per run; .02-lane convention).

| run | env | class | wall | pp run 0 | pp run 1 | pp run 2 | warm mean | tg16 | prof total |
|---|---|---|---|---|---|---|---|---|---|
| 1 | XUNPACK unset | COLD | 466 s | 33101.5 ms / 123.7 | 5712.8 / 717.0 | 4770.9 / 858.5 | 787.75 | 13983.2 ms / 1.14 | 3631.2 |
| 2 | XUNPACK=1 NT=1 | warm | 47 s | 10838.9 / 377.9 | 4217.8 / 971.1 | 4250.5 / 963.6 | 967.35 | 328.0 / 48.78 | 3979.0 |
| 3 | XUNPACK=1 NT=2 | warm | 48 s | 13021.7 / 314.6 | 4225.1 / 969.4 | 4260.5 / 961.4 | 965.40 | 331.6 / 48.25 | 4001.9 |
| 4 | XUNPACK=1 NT=4 | warm | 53 s | 16953.7 / 241.6 | 4443.4 / 921.8 | 4487.5 / 912.8 | 917.30 | 325.9 / 49.09 | 4197.0 |
| 5 | XUNPACK=1 NT=8 | warm | 65 s | 27415.2 / 149.4 | 5089.4 / 804.8 | 5101.0 / 803.0 | 803.90 | 325.4 / 49.17 | 4832.5 |
| 6 | unset again | warm | 38 s | 4020.7 / 1018.7 | 3849.9 / 1063.9 | 3894.5 / 1051.7 | 1057.80 | 330.9 / 48.35 | 3613.9 |

- Run 1 COLD labels (kept, never laundered): load 88319 ms incl 16.3 s SSD
  refill + first-use kernel JIT; tg first step 13576.5 ms with the engine's
  own note "(the first step took 13577 ms, likely the generation kernels built
  on the first run after an update; without it: 36.89 tokens/s. A second run
  has no such step)". Run 1's warm-pass reads (717.0/858.5) remain below the
  warm-process baseline — cold-process context only.
- Each NT cell's run 0 carries that cell's first-use JIT (377.9 / 314.6 /
  241.6 / 149.4 tok/s — per-NT kernel images); warm reads = runs 1-2. Run 6's
  run 0 is CLEAN (1018.7) — the unset path was fully cached, so the NT-vs-run6
  comparison is warm-vs-warm with no residual-JIT asymmetry in run 6 (and the
  .02 B-cold4k precedent shows post-JIT runs 1-2 are clean).
- NT trend read vs run 6 (the fair A-B-A baseline): NT1 967.35 (-8.55 %),
  NT2 965.40 (-8.74 %), NT4 917.30 (-13.28 %), NT8 803.90 (-24.00 %) —
  ARC_MOE_XUNPACK=1 is SLOWER than unset at every NT on this card, monotonic
  in NT. The .04 changelog's Xe-LPG warning ends "the B-series owners measure
  it": this is that measurement, negative here.
- Mechanism (the requested profile lines, verbatim in the draft's details):
  XUNPACK ON does eliminate decode_w8 — 392.22 ms / 10.9 % (run 6) ->
  9.2-9.3 ms / 0.2 % (every NT run) — the "decoding its GGUF blocks in
  registers" effect is real and visible. But moe_gateup + moe_down together
  grow 652.47 ms (run 6) -> 1478.29 / 1509.84 / 1704.80 / 2342.32 ms (NT1/2/4/8)
  at 3.7-6.5 TOPS where the unset path runs 13.2-14.5 TOPS (gateup bytes a
  call halve: 33.469 vs 66.413 MB). Net profiled-forward GPU time: +10.10 /
  +10.74 / +16.13 / +33.72 % vs run 6. On this card the in-register decode
  costs its tiles more than the decode_w8 saving is worth — the "~8 % capped
  gain" behaves as an upper bound the overhead eats, not a floor to approach.
- tg16 parity across the ladder (48.25-49.17 vs baseline 48.35): no generation
  effect at this n, consistent with the prompt-share cap.
- Bit-for-bit claim: NO XUNPACK-specific identity-check line prints on any
  run (grep-verified across all six logs); the engine's OTHER bit-for-bit
  claims do print theirs (moe_rg IQ2_XXS/IQ3_XXS "the same results as DP4a bit
  for bit", "prompt attention on XMX (bit-identical to attn_q8, checked)",
  gemm_xw "results checked bit for bit"). No logits comparison was run.
  STATUS: claim NOT EXERCISED here — recorded as-is in the draft.
- .02-vs-.04 drift note (mode-corrected): .02's 590.70 pp4096 warm median was
  PRECISE mode; .04 precise measures 601-604 warm (a1-p2) = +2.0 % vs the .02
  median (small, within release-to-release drift); .04 FAST baseline 1057.80
  lands +0.74 % against rizagp's "about 1,050" scaling prediction from
  catduckgnaf's 78 % ratio.

## 5. Scope A — 4K precise-vs-fast turns (.04; his exact commands)

A1 shape `./runz M --bench-pp 4096 --n 256` (precise = default, verified unset;
fast = ARC_FN_PRECISE=0), order P,F,P,F:

| run | mode | load | pp run 0/1/2 (tok/s) | warm mean | tg256 | tg steps median |
|---|---|---|---|---|---|---|
| a1-p1 | precise | 52958 ms (first-precise JIT) | 24381.2/168.0, 7021.4/583.4, 6954.3/589.0 | 586.20 | 39487.6 ms / 6.48 (first step 33693.1 ms; "without it: 44.01") | 22.7 |
| a1-f1 | fast | 20331 ms | 4005.4/1022.6, 3836.9/1067.5, 3855.2/1062.5 | 1065.00 | 4888.0 / 52.37 | 19.0 |
| a1-p2 | precise | 20591 ms | 6850.1/598.0, 6785.8/603.6, 6811.1/601.4 | 602.50 | 5877.2 / 43.56 | 22.5 |
| a1-f2 | fast | 20656 ms | 3967.5/1032.4, 3856.2/1062.2, 3866.0/1059.5 | 1060.85 | 4911.4 / 52.12 | 19.1 |

A1 read: precise pooled warm 594.35 vs fast pooled 1062.92 = +78.84 % (+76.42 %
p2-only) — on the 78 % ratio rizagp cited from catduckgnaf's B50. tg: precise
steady 22.5-22.7 ms/step (44.05-44.44 t/s; engine "without it: 44.01") vs fast
19.0-19.1 ms (52.36-52.63; tg256 agg 52.37/52.12) = +18.6 % steady — larger
than his "45-47" prediction band because our .04 fast tg is itself faster than
.02's. Generation-side host lines (recorded): precise "routing reads ~19.9-20.5
s (waiting for the GPU)", weights read 110.7-116 GB/s-class... (verbatim lines
in the logs); fast "routing reads 9.8 s", 133.8-134.5 GB/s (62 %).

A2 shape `./runz M --mtp --text-file tests/draft_prompt_code.txt --n 128`:

| run | mode | wall | generation | MTP | MTP time |
|---|---|---|---|---|---|
| a2-p1 | precise | 178 s (first-MTP JIT) | 128 tok in 9618.7 ms (13.31 t/s) | 122/72 (59.0 %), 2.29 tok/pass (56 passes) | drafting 217.1, verification 9341.1 (166.8/pass) |
| a2-f1 | fast | 178 s | 2087.1 ms (61.33 t/s) | 126/68 (54.0 %), 2.13 (60 passes) | drafting 192.7, verification 1827.1 (30.5/pass) |
| a2-p2 | precise | (warm) | 2571.1 ms (49.78 t/s) | 122/72 (59.0 %), 2.29 (56) | - |
| a2-f2 | fast | 30 s | 2000.7 ms (63.98 t/s) | 126/68 (54.0 %), 2.13 (60) | - |

A2 read: MTP generation fast 61.33/63.98 vs precise warm 49.78 = +23.2/+28.5 %.
ACCEPTANCE DIFFERS BY MODE (observation, recorded not explained): precise
122 drafts/72 accepted (59.0 %, 2.29 tok/pass) — IDENTICAL to .02's MTP
acceptance (cross-version consistency check passed) — vs fast 126/68 (54.0 %,
2.13). a2-p1's 13.31 t/s aggregate is first-MTP-use JIT (verification 166.8
ms/pass vs 30.5 clean) — labeled, kept.

## 6. Scope B — the 32K block ON .03 AS LITERALLY SPECCED

His exact 4-run order, fresh process each, `./runz M --bench-pp 32768 --n 128`
(precise default / fast / precise / fast). Disk guard ran first: free 27G >=
18.5G projection -> no removal (logged). ctx 32912 allocated on every run.

| run | mode | wall | load | pp32768 run 0/1/2 | tg128 | notes |
|---|---|---|---|---|---|---|
| b1 | precise | 678 s | 61299 ms, 14.38 GiB W8 resident | 83971.8/390.2, 61766.4/530.5, 62092.5/527.7 | 30536.9 / 4.19 (first step 27289; "without it: 39.10") | cache yields to 95 % (see §3); steps median 24.9 |
| b2 | fast | (rc=0) | 52369 ms, 13.07 GiB W8 JIT | 58550.6/559.7, 33986.3/964.2, 34036.3/962.7 | 14753.6 / 8.68 (first step 12188; "without it: 49.49") | run 0 = first-fast-use JIT (moderate) |
| b3 | precise | 216 s | (warm) | 62023.7/528.3, 62245.1/526.4, 62299.3/526.0 | 3301.0 / 38.78 (clean) | matches b1 warm |
| b4 | fast | 132 s | (warm) | 34578.8/947.6, 34363.1/953.6, 34365.2/953.5 | 2547.2 / 50.25 (clean) | matches b2 warm |

B read (warm pools): precise pp32768 526.0-530.5 vs fast 947.6-964.2 =
+81 to +83 % fast-vs-precise at 32K depth (vs +78.8 % at 4K — the fast-mode
advantage holds and widens slightly with depth). tg128 clean reads: fast 50.25
vs precise 38.78 = +29.6 % at 32K depth. The cache-give-up is quantified:
95 % / 9740 slots (0.46 GiB yielded), tier holds 0.5 GiB, 70 generation misses
(99.8 % hit) with 7118 tier-record reuses at depth — the "cache may give up a
little room" mechanism, measured. .03 prints NO XHOST line (the .04 feature —
the reason his 32K block was specced on .03; honored literally).

## 7. Scope C — llama.cpp same-depth (his optional ask)

Command (verbatim, as-run): `lamabench-run.sh` wrapper (setvars nounset guard
+ exec "$@") -> `llama-bench -m <UD pair part-1> -ngl 99 -ot
per_layer_token_embd=CPU -fa on -p 32768 -n 128 -r 2`. Mapping note: his
primary `-p 32768 -n 128` ran; the `-d, --n-depth <n>` flag EXISTS in this
build's --help (captured) and was NOT needed (his "-d 32768 for generation
after the prompt" alternative left unrun — recorded). Placement mirrors the
serving anchor (-ot per_layer_token_embd=CPU puts the PLE table on host).
Result (rc=0, 169 s, f16 KV DEFAULT — the 32K f16 KV FIT next to the weights;
no OOM, no q8_0 retry needed, c2 not run):

| test | result |
|---|---|
| pp32768 | 726.71 +/- 7.84 t/s |
| tg128 | 46.30 +/- 0.27 t/s |

Cross-engine context (observation, both-synthetic caveat: runz --bench-pp uses
made-up tokens which "use few of a MoE model's experts" per runz --help — the
community-standard shape and the asked-for shape; llama-bench -p is likewise
synthetic; different prompt tools, not a like-for-like kernel claim):
inferzero .03 fast pp32768 947-964 = +31 to +33 % over llama.cpp's 726.71;
inferzero fast tg128 50.25 = +8.5 % over 46.30; inferzero precise pp32768
526-530 = -27.6 % and tg 38.78 = -16.2 % vs llama.cpp. Build stamp recorded:
"build: cfba3269f (13020)", GGML_SYCL_F16: yes.

## 8. Scope D — --faster-precise (best-effort; flag present in .04)

d1 = A1 precise shape + `--faster-precise` (int8 KV cache in precise mode),
rc=0, 76 s: pp4096 run 0 10704.5 ms/382.6 (first-use JIT of the variant),
runs 1-2 6659.0/615.1, 6681.1/613.1; tg256 9644.4/26.54 with first step
3788.0 ms ("without it: 43.54 tokens/s"). Read vs plain precise (a1-p2 warm
601-604 pp, tg "without-it"-class 44.01-44.44): pp +1.8-2.3 %, tg neutral at
4K — consistent with rizagp's own expectation ("expect a smaller gain there,
mostly at long contexts"); a 32K+faster-precise run was out of scope (D is
best-effort at the A1 shape) and is recorded as not run.

## 9. Anomalies / incidents (verbatim where quoted; all resolved)

1. TRAP-RESTORE PERMISSION-DENIED (the lane's one real incident): the window
   script's EXIT trap ran the redeploy at 18:19:14Z and got
   "window-xunpack-20261221.sh: line 160: ~/arc-infer-serving/
   redeploy-longctx-max-r2.sh: Permission denied" (rc=126). Cause: the script's
   exec bit was stripped mid-window (775 -> 664; mtime unchanged Dec 18 00:09
   = mode-only change; the lane chmod'ed only its own lamabench-run.sh — the
   stripper is outside the lane, cause not identifiable from inside). The trap
   fired as designed and recorded the failure (restore.log + RESTORE_DONE
   rc=126 marker); the lane restored the mode (chmod 775), invoked the redeploy
   clean, and verified: NEW_PID=62926, READY ~25 s, health ok, pidfile==live.
   Downtime impact ~3 min on top of the planned window.
2. First-use JIT cells (kept, labeled, never laundered): ladder-1 cold (above
   §4); each NT cell's run 0 (per-NT images); a1-p1 first-precise (pp run 0
   168.0; tg first step 33693.1 ms, "without it: 44.01"); a2-p1 first-MTP
   (verification 166.8 ms/pass); b1/b2 .03 first-use (run 0 390.2/559.7; tg
   first steps 27289/12188 ms); d1 run 0 (382.6; first step 3788.0 ms). All
   are the issue-#226 class the engine self-reports; the driver cache makes
   each cost one-time per kernel image.
3. Disk free ROSE during the window: ledger 17:19:32Z ladder-1 df-before 20G
   free / 96 % -> df-after 29G / 95 % (460G -> 451G used) with NO lane-side
   removal (the .02-tree guard logged "no removal needed"; expert file
   untouched). Host-side cause outside the lane (shared machine); recorded as
   an observation, not explained. Final state 28G free / 95 %.
4. progress.log prints each CELL DONE line twice (the window script's echo +
   log() double-append) — cosmetic; content identical; the parser takes the
   first occurrence.
5. Transient pidfile read: the trap's RESTORE_VERIFY (18:21:45Z) read
   pidfile/live EMPTY while the lane's 18:21:21Z diagnostic still saw the old
   45114 in the pidfile — unexplained transient between the two reads; the
   manual redeploy then rewrote the pidfile (62926) and the end state is
   verified match. Disclosed, not resolved to a cause.
6. Manual-restore smoke printed "reply: " (empty) — the documented Qwen4
   thinking-model 16-token-budget artifact (host-ops pitfall: finish_reason
   length, content empty by design); the verification of record is health +
   pidfile==live + the bind/ctx log lines, all present.

## 10. Window / probes / downtime (as-run)

- Stop: explicit PID from the pidfile (45114) + screen quit; STOP_VERIFY
  17:19:14Z "proc_left=[none] port8080_listeners=0 renderD128_holders=0";
  stop_ts.txt = 2026-12-21T17:19:14Z.
- Acquisition: probes 3.45 / 3.53 s = 2 consecutive QUIET (bar <= 6.2);
  WINDOW_ACQUIRED 17:19:29Z.
- All 40 window_class stamps: PRE/POST probes 3.34-3.93 s, class=QUIET;
  sibling stamps = dockerd only (the co-tenant present in every quiet window
  on this box, incl. the .02 lane's).
- Budget guards: LADDER est 1500 @ elapsed 19; SCOPE_A est 1200 @ 759;
  SCOPE_B est 2100 @ 1798; SCOPE_C est 700 @ 3352 — all phases ran;
  WINDOW_CELLS_COMPLETE 18:19:14Z at elapsed 3600 s (60 min, under the 9000 s
  split-policy cap; no split needed).
- Per-cell wall (rc=0 all): ladder 466/47/48/53/65/38 s; A 450(a1-p1 incl
  JIT)/42/53/43/178/178/150(a2-p2)/30 s; B 678/(b2)/216/132 s; C 169 s; D 76 s.
- Downtime: 17:19:14Z -> ~18:22:1xZ = ~63 min as-run (60 min cells + ~3 min
  restore incident). End state: UP — health {"status":"ok"}, pidfile 62926 ==
  live 62926, screen session serve-longctx, ctx 286720, bound :8080.

## 11. Provenance / reproducibility

- Raw evidence: raw/run-20261221/{env-stamp-prewindow.txt, tarball-sha256.txt,
  tarball-sha256-03.txt, zero-launcher-check.txt, zero-launcher-check-03.txt,
  runz-help-full.txt, lamabench-help.txt, window-xunpack-20261221.sh (the
  instrument), window-snapshot-1/ (ladder), window-snapshot-2/ (Scope A),
  window-final/ (B/C/D + progress-final.log + window_class.txt + disk-ledger.txt
  + expert-trees-*.txt + restore.log + restore-done.marker + stop_ts.txt +
  lamabench-run.sh)}.
- Parser: parse_xunpack.py (digit-exact; re-derives the §4 table from the raw
  logs; the §5-§8 lines are grepped verbatim from the same logs).
- Re-run shape: unpack both tarballs, stop serving (explicit PID), acquire a
  QUIET window (2 consecutive sha256-1GB probes <= 6.2 s), run the §4-§8
  commands via the committed window script (or per-cell by hand) — env per
  PRE-REG §3 + AMENDMENT-1.
- Upstream references: release
  https://github.com/rizagp/inferzero/releases/tag/2026.12.21.04 ; commit
  https://github.com/rizagp/inferzero/commit/fc1d1a8430fa914adf96a97c2bf7d3c303e139df
  ; #124 ask comment 7918894520 ; #253 ask comment 7905426383 ; our prior
  comments 7901109403 (#124) + 7903771978 (#253 PCIe clarification).

## 12. Deliverables

- docs/INFERZERO-XUNPACK-124-DRAFT.md — the #124 ladder answer (DRAFT markers;
  ASCII-checked; footer last-line checked; verbatim requested lines in
  <details>, programmatically extracted from the raw logs).
- docs/INFERZERO-253-FOLLOWUP-DRAFT.md — the #253 follow-up (same discipline;
  Scope A/B/C/D + the llama.cpp comparison + cross-reference to the #124 lane).
- Both for parent/user sign-off; NOT posted by this lane. PR for parent
  verify+merge (base master); NOT self-merged; censor_public.sh NOT run here.
