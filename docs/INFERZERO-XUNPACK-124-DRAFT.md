# INFERZERO-XUNPACK-124-DRAFT - the #124 NT-ladder answer comment (DRAFT)

STATUS: POSTED 2026-12-21T11:33Z as issue #124 comment 7924048165 - https://github.com/rizagp/inferzero/issues/124#issuecomment-7924048165 (posted); body between the DRAFT markers below is verbatim as posted.


STATUS: DRAFT for parent/user sign-off - NOT posted by the lane. This is our
SECOND comment on #124 (the first: comment 7901109403, the GDN-fuse arm); the
thread norm permits a second one because rizagp asked for this output to be
posted (comment 7918894520, 2026-12-21T16:22:44Z). Posting parent: re-extract
the DRAFT block verbatim (assert the DRAFT-BEGIN/DRAFT-END markers), ASCII-check,
footer last-line check, then POST. Do not edit numbers inside the block.

Context: answers the six-run ARC_MOE_XUNPACK NT-ladder ask, verbatim:
https://github.com/rizagp/inferzero/issues/124#issuecomment-7918894520
Release pinned: https://github.com/rizagp/inferzero/releases/tag/2026.12.21.04
commit fc1d1a84 (full fc1d1a8430fa914adf96a97c2bf7d3c303e139df; tarball sha256
de1d5bafeedcecf45104e6e6afce1614e698736106f4b8c17229e497400e6f48 recorded in
results/inferzero-xunpack-20261221/raw/run-20261221/tarball-sha256.txt).
Measurement record: results/inferzero-xunpack-20261221/ on Gitea (this repo).

DRAFT-BEGIN

Answering the six-run ask in comment 7918894520 (our second comment in this
thread; the first is 7901109403). inferzero 2026.12.21.04 (fc1d1a84), Qwen4
35B-A3B-UD-IQ2_XXS (Unsloth 2-shard), Arc Pro B50 16 GB single card (KVM
guest, Ubuntu 26.04.1, kernel 7.0.0-48-generic, xe driver, compute-runtime
26.40.40196.15), fast mode (ARC_FN_PRECISE=0), fresh process per run,
`runz M --bench-pp 4096 --prof`, one measurement window; every run bracketed
by sha256-1GB probes that read 3.38-3.93 s (the quiet band on this box).

The ladder, in your order. pp4096 = the three in-process passes; "warm" =
mean of runs 1-2 (our usual convention; run 0 is printed per run below):

| run | env | wall | pp run 0 | pp run 1 | pp run 2 | warm mean | tg16 |
|---|---|---|---|---|---|---|---|
| 1 | XUNPACK unset | 466 s (COLD) | 33101.5 ms / 123.7 | 5712.8 / 717.0 | 4770.9 / 858.5 | 787.75 | 1.14 (first step 13576.5 ms JIT) |
| 2 | XUNPACK=1 NT=1 | 47 s | 10838.9 / 377.9 | 4217.8 / 971.1 | 4250.5 / 963.6 | 967.35 | 48.78 |
| 3 | XUNPACK=1 NT=2 | 48 s | 13021.7 / 314.6 | 4225.1 / 969.4 | 4260.5 / 961.4 | 965.40 | 48.25 |
| 4 | XUNPACK=1 NT=4 | 53 s | 16953.7 / 241.6 | 4443.4 / 921.8 | 4487.5 / 912.8 | 917.30 | 49.09 |
| 5 | XUNPACK=1 NT=8 | 65 s | 27415.2 / 149.4 | 5089.4 / 804.8 | 5101.0 / 803.0 | 803.90 | 49.17 |
| 6 | unset again | 38 s | 4020.7 / 1018.7 | 3849.9 / 1063.9 | 3894.5 / 1051.7 | 1057.80 | 48.35 |

(tok/s; wall = whole fresh process. Run 6 is the warm baseline for the NT
read; run 1 is cold context only: first-use kernel JIT plus a 16.3 s SSD
refill inside an 88.3 s load, plus its own first-step note "the first step
took 13577 ms ... without it: 36.89 tokens/s". Each NT cell's run 0 carries
that cell's first-use kernel JIT - 377.9 / 314.6 / 241.6 / 149.4 tok/s - so
the warm reads are runs 1-2; run 6's run 0 is clean (1018.7), i.e. the unset
path was fully cached by then.)

The read, run 6 as the fair baseline (warm vs warm, same window):

- ARC_MOE_XUNPACK=1 is SLOWER than unset at every NT on this card: NT1
  967.35 (-8.55 %), NT2 965.40 (-8.74 %), NT4 917.30 (-13.28 %), NT8
  803.90 (-24.00 %), monotonic in NT. The .04 changelog's own note that the
  laptop's Xe-LPG is slower with it ends with "the B-series owners measure
  it" - this is a B50 measurement, and on this card/model/mode it is
  negative, growing with NT.
- The mechanism is visible in the three profile lines you asked for: the
  tile DOES absorb decode_w8 - decode_w8 goes 392.22 ms / 10.9 % (run 6) to
  9.2-9.3 ms / 0.2 % on every NT run, exactly the "decoding its GGUF blocks
  in registers" effect - but moe_gateup + moe_down together grow from
  652.47 ms (run 6) to 1478.29 / 1509.84 / 1704.80 / 2342.32 ms at
  NT 1/2/4/8, running 3.7-6.5 TOPS where the unset path runs 13.2-14.5 TOPS
  (and half the bytes a call: 33.5 vs 66.4 MB on gateup). Net GPU time of
  the profiled forward: +10.10 % (NT1), +10.74 % (NT2), +16.13 % (NT4),
  +33.72 % (NT8) vs run 6. So on this card the in-register decode costs its
  tiles more than the decode_w8 saving is worth - the "~8 % capped gain"
  behaves here as an upper bound the register-decode overhead eats, not a
  floor to approach.
- tg16 is at parity across the ladder (48.25-49.17 vs baseline 48.35) -
  consistent with the gain being capped at decode_w8's PROMPT share; no
  generation effect visible at this n.
- "Same results bit for bit": no XUNPACK-specific identity-check line prints
  on these runs (the engine's other bit-for-bit claims - moe_rg, prompt
  attention - do print theirs), and we ran no logits comparison, so that
  claim is NOT EXERCISED here; recorded as-is.
- ARC_XHOST=2 default-on: every run's load prints "experts in the RAM tier
  read in place on their first use (ARC_XHOST=2): the tier holds every expert
  the GPU's cache does not", but our expert cache is 100 % GPU-resident
  ("expert cache 9.38 GiB (100 % of 9.38 GiB experts, 10240 slots)"; "the RAM
  tier lowered from 6.9 to 0.5 GiB: the experts the GPU's cache does not hold
  (0.0 GiB)"), so the tier holds nothing and the feature is inert on this
  card - no SSD-vs-tier interaction to observe. (The per-launch SSD refill
  is unchanged: "cache filled from the SSD: 10.07 GB in 15.9-16.4 s".)

Context numbers, cited not re-measured: our #253 report's pp4096 precise warm
590.70 median (the "591") is precise-mode on .02; this ladder's fast-mode
baseline (run 6, 1057.80) lands +0.74 % against your "about 1,050" scaling
prediction from catduckgnaf's 78 % precise-to-fast ratio, and our same-window
precise-vs-fast turns (posted in the #253 follow-up) measure +78.8 % pp
(594.35 precise vs 1062.92 fast, warm runs 1-2) - right on that ratio. PCIe
context unchanged from our #253 clarification (comment 7903771978):
owner-resolved x2-electrical, Gen3 x2 negotiated; no in-guest link claims.

<details><summary>Verbatim requested lines per run: the pp4096 run lines,
the tg16/tg-steps lines, the first-step JIT note where printed, and the
moe_gateup / moe_down / decode_w8 profile lines (profile header included)</summary>

```text
== run 1: ARC_MOE_XUNPACK unset, ARC_FN_PRECISE=0 (COLD - first .04 use on this box) ==
pp4096 run 0: 33101.5 ms  ->  123.7 tokens/s
pp4096 run 1: 5712.8 ms  ->  717.0 tokens/s
pp4096 run 2: 4770.9 ms  ->  858.5 tokens/s
tg16: 13983.2 ms  ->  1.14 tokens/s
tg steps: min 19.2, median 19.4, max 13576.5 ms; first 8: 13576.5 41.1 33.7 24.4 94.6 20.0 19.3 19.3
(the first step took 13577 ms, likely the generation kernels built on the first run after an update; without it: 36.89 tokens/s. A second run has no such step)
GPU time by kernel (last profiled forward): total 3631.2 ms
  moe_gateup             452.08 ms   12.4%  (640 launches)    66.413 MB a call     94.0 GB/s    43 %   13.19 TOPS XMX     8 %
  decode_w8              394.19 ms   10.9%  (1244 launches)  (bytes for 284 of 1244 launches)
  moe_down               207.52 ms    5.7%  (320 launches)    80.307 MB a call    123.8 GB/s    57 %   14.37 TOPS XMX     9 %

== run 2: ARC_MOE_XUNPACK=1 ARC_MOE_XUNPACK_NT=1, ARC_FN_PRECISE=0 ==
pp4096 run 0: 10838.9 ms  ->  377.9 tokens/s
pp4096 run 1: 4217.8 ms  ->  971.1 tokens/s
pp4096 run 2: 4250.5 ms  ->  963.6 tokens/s
tg16: 328.0 ms  ->  48.78 tokens/s
tg steps: min 18.6, median 19.0, max 44.3 ms; first 8: 44.3 18.6 18.8 19.0 18.9 18.8 19.0 19.0
GPU time by kernel (last profiled forward): total 3979.0 ms
  moe_gateup            1022.36 ms   25.7%  (640 launches)    33.469 MB a call     21.0 GB/s    10 %    5.83 TOPS XMX     4 %
  moe_down               455.93 ms   11.5%  (320 launches)    48.786 MB a call     34.2 GB/s    16 %    6.54 TOPS XMX     4 %
  decode_w8                9.29 ms    0.2%  (284 launches)     6.312 MB a call    193.0 GB/s    89 %

== run 3: ARC_MOE_XUNPACK=1 ARC_MOE_XUNPACK_NT=2, ARC_FN_PRECISE=0 ==
pp4096 run 0: 13021.7 ms  ->  314.6 tokens/s
pp4096 run 1: 4225.1 ms  ->  969.4 tokens/s
pp4096 run 2: 4260.5 ms  ->  961.4 tokens/s
tg16: 331.6 ms  ->  48.25 tokens/s
tg steps: min 18.7, median 19.0, max 46.4 ms; first 8: 46.4 18.7 18.8 19.0 19.1 19.0 19.0 19.1
GPU time by kernel (last profiled forward): total 4001.9 ms
  moe_gateup            1021.09 ms   25.5%  (640 launches)    33.469 MB a call     21.0 GB/s    10 %    5.84 TOPS XMX     4 %
  moe_down               488.75 ms   12.2%  (320 launches)    48.786 MB a call     31.9 GB/s    15 %    6.10 TOPS XMX     4 %
  decode_w8                9.24 ms    0.2%  (284 launches)     6.312 MB a call    194.0 GB/s    89 %

== run 4: ARC_MOE_XUNPACK=1 ARC_MOE_XUNPACK_NT=4, ARC_FN_PRECISE=0 ==
pp4096 run 0: 16953.7 ms  ->  241.6 tokens/s
pp4096 run 1: 4443.4 ms  ->  921.8 tokens/s
pp4096 run 2: 4487.5 ms  ->  912.8 tokens/s
tg16: 325.9 ms  ->  49.09 tokens/s
tg steps: min 18.7, median 19.0, max 40.6 ms; first 8: 40.6 18.7 18.9 19.0 19.0 19.0 19.0 19.1
GPU time by kernel (last profiled forward): total 4197.0 ms
  moe_gateup            1161.67 ms   27.7%  (640 launches)    33.469 MB a call     18.4 GB/s     8 %    5.13 TOPS XMX     3 %
  moe_down               543.13 ms   12.9%  (320 launches)    48.786 MB a call     28.7 GB/s    13 %    5.49 TOPS XMX     3 %
  decode_w8                9.26 ms    0.2%  (284 launches)     6.312 MB a call    193.5 GB/s    89 %

== run 5: ARC_MOE_XUNPACK=1 ARC_MOE_XUNPACK_NT=8, ARC_FN_PRECISE=0 ==
pp4096 run 0: 27415.2 ms  ->  149.4 tokens/s
pp4096 run 1: 5089.4 ms  ->  804.8 tokens/s
pp4096 run 2: 5101.0 ms  ->  803.0 tokens/s
tg16: 325.4 ms  ->  49.17 tokens/s
tg steps: min 18.7, median 19.0, max 40.5 ms; first 8: 40.5 18.7 18.8 19.0 18.9 19.0 19.0 19.1
GPU time by kernel (last profiled forward): total 4832.5 ms
  moe_gateup            1618.06 ms   33.5%  (640 launches)    33.469 MB a call     13.2 GB/s     6 %    3.69 TOPS XMX     2 %
  moe_down               724.26 ms   15.0%  (320 launches)    48.786 MB a call     21.6 GB/s    10 %    4.12 TOPS XMX     3 %
  decode_w8                9.22 ms    0.2%  (284 launches)     6.312 MB a call    194.5 GB/s    90 %

== run 6: ARC_MOE_XUNPACK unset again, ARC_FN_PRECISE=0 (warm baseline) ==
pp4096 run 0: 4020.7 ms  ->  1018.7 tokens/s
pp4096 run 1: 3849.9 ms  ->  1063.9 tokens/s
pp4096 run 2: 3894.5 ms  ->  1051.7 tokens/s
tg16: 330.9 ms  ->  48.35 tokens/s
tg steps: min 18.7, median 19.1, max 45.5 ms; first 8: 45.5 18.7 18.9 19.0 18.9 19.0 19.0 19.1
GPU time by kernel (last profiled forward): total 3613.9 ms
  moe_gateup             446.28 ms   12.3%  (640 launches)    66.413 MB a call     95.2 GB/s    44 %   13.36 TOPS XMX     8 %
  decode_w8              392.22 ms   10.9%  (1244 launches)  (bytes for 284 of 1244 launches)
  moe_down               206.19 ms    5.7%  (320 launches)    80.307 MB a call    124.6 GB/s    57 %   14.46 TOPS XMX     9 %
```

</details>

_Written with Hermes_

DRAFT-END
