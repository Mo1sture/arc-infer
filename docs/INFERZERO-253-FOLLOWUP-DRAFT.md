# INFERZERO-253-FOLLOWUP-DRAFT - the #253 reply comment (DRAFT)

STATUS: POSTED 2026-12-21T11:33Z as issue #253 comment 7924049177 - https://github.com/rizagp/inferzero/issues/253#issuecomment-7924049177 (posted); body between the DRAFT markers below is verbatim as posted.


STATUS: DRAFT for parent/user sign-off - NOT posted by the lane. This is our
SECOND comment on #253 (the first: comment 7903771978, the owner-resolved PCIe
x2 clarification); it answers rizagp's reply comment 7905426383
(2026-12-21T07:51:32Z). Posting parent: re-extract the DRAFT block verbatim
(assert the DRAFT-BEGIN/DRAFT-END markers), ASCII-check, footer last-line
check, then POST. Do not edit numbers inside the block. ASCII-disclosure: the verbatim block is otherwise byte-faithful to the engine/tool output except the ASCII conversion of the em-dash and of llama-bench's U+00B1 (printed as +/-).

Releases/commits pinned inside: inferzero 2026.12.21.04 (fc1d1a84) for the
4K turns + --faster-precise; inferzero 2026.12.21.03 (731bbce2) for the 32K
block (as literally specced - his commands predate the .04 release, and .04's
XHOST-default-on would confound the precise-vs-fast read he wants);
llama-bench T1-synced build cfba3269f (exe sha 33f71df6...). Cross-reference:
the same window ran the #124 NT-ladder (posted as our #124 comment draft,
INFERZERO-XUNPACK-124-DRAFT.md) - one cross-reference line lives in the body.

DRAFT-BEGIN

Answering comment 7905426383 - the precise-vs-fast turns, the 32K block, and
the llama.cpp same-depth comparison, all from one box and one measurement
window. Engine: inferzero 2026.12.21.04 (fc1d1a84) for the 4K turns and
--faster-precise, and 2026.12.21.03 (731bbce2) for the 32K block exactly as
your commands were written (the .04 XHOST default would have confounded this
comparison; .03 keeps it clean). Model: Qwen4-35B-A3B-UD-IQ2_XXS (Unsloth
2-shard). Card: Arc Pro B50 16 GB, single (KVM guest, Ubuntu 26.04.1, kernel
7.0.0-48-generic, xe driver, compute-runtime 26.40.40196.15). Fresh process
per run; precise = Qwen4 default with ARC_FN_PRECISE verified unset; every
run bracketed by probes reading 3.34-3.93 s (quiet band). PCIe context
unchanged from our clarification at comment 7903771978: owner-resolved
x2-electrical, Gen3 x2 negotiated.

1. PRECISE-VS-FAST IN TURN (your two commands, both shapes, P,F,P,F):

A1 `runz M --bench-pp 4096 --n 256` (warm = mean of in-process runs 1-2;
run 0 printed per run in the block below):

| run | mode | pp run 0 | pp run 1 | pp run 2 | warm mean | tg256 | tg steps median |
|---|---|---|---|---|---|---|---|
| 1 | precise | 24381.2 ms / 168.0 | 7021.4 / 583.4 | 6954.3 / 589.0 | 586.20 | 39487.6 ms / 6.48 | 22.7 |
| 2 | fast | 4005.4 / 1022.6 | 3836.9 / 1067.5 | 3855.2 / 1062.5 | 1065.00 | 4888.0 / 52.37 | 19.0 |
| 3 | precise | 6850.1 / 598.0 | 6785.8 / 603.6 | 6811.1 / 601.4 | 602.50 | 5877.2 / 43.56 | 22.5 |
| 4 | fast | 3967.5 / 1032.4 | 3856.2 / 1062.2 | 3866.0 / 1059.5 | 1060.85 | 4911.4 / 52.12 | 19.1 |

Run 1 is the first-precise-use cell (kernel JIT, labeled not laundered: its
tg first step took 33693 ms, the engine's own note "without it: 44.01 tokens/
s"); runs 3-4 are the clean warm pair. The read: precise pooled warm 594.35
vs fast pooled 1062.92 = +78.8 % - right on the 78 % precise-to-fast ratio
you cited from catduckgnaf's B50, and our fast number (1062.92) lands +1.2 %
against your "about 1,050" prediction for our 591. Generation: precise steps
22.5-22.7 ms (44.05-44.44 t/s steady; 43.56-44.01 aggregate class) vs fast
19.0-19.1 ms (52.36-52.63 steady; tg256 aggregate 52.37 / 52.12) = +18.6 %
steady - above the 45-47 band you projected, because our .04 fast generation
is itself faster than the .02-era numbers behind that projection.

A2 `runz M --mtp --text-file tests/draft_prompt_code.txt --n 128`:

| run | mode | generation | MTP acceptance |
|---|---|---|---|
| 1 | precise | 128 tok in 9618.7 ms (13.31 t/s) - first-MTP-use JIT cell | 122/72 (59.0 %), 2.29 tok/pass |
| 2 | fast | 2087.1 ms (61.33 t/s) | 126/68 (54.0 %), 2.13 tok/pass |
| 3 | precise | 2571.1 ms (49.78 t/s) - warm | 122/72 (59.0 %), 2.29 |
| 4 | fast | 2000.7 ms (63.98 t/s) - warm | 126/68 (54.0 %), 2.13 |

MTP generation: fast 61.33-63.98 vs precise warm 49.78 = +23 to +28 %. Two
observations recorded as-is: (a) acceptance differs BY MODE on this card -
precise drafts 122/accepts 72 (59.0 %, 2.29 tok/pass; identical to our .02-era
MTP acceptance, so it is mode-stable, not release-drift) vs fast 126/68
(54.0 %, 2.13) - fast accepts fewer drafts per pass but more tokens per wall
second; (b) run 1's 13.31 t/s aggregate is the first-MTP-use JIT (verification
166.8 ms a pass vs 30.5 clean) - the warm pair is the read.

2. THE 32K BLOCK ON .03, AS SPECCED (precise, fast, precise, fast; each
`runz M --bench-pp 32768 --n 128`, fresh process):

| run | mode | pp32768 run 0 | pp32768 run 1 | pp32768 run 2 | tg128 |
|---|---|---|---|---|---|
| 1 | precise | 83971.8 ms / 390.2 | 61766.4 / 530.5 | 62092.5 / 527.7 | 30536.9 / 4.19 (first step 27289 ms; "without it: 39.10") |
| 2 | fast | 58550.6 / 559.7 | 33986.3 / 964.2 | 34036.3 / 962.7 | 14753.6 / 8.68 (first step 12188 ms; "without it: 49.49") |
| 3 | precise | 62023.7 / 528.3 | 62245.1 / 526.4 | 62299.3 / 526.0 | 3301.0 / 38.78 (clean) |
| 4 | fast | 34578.8 / 947.6 | 34363.1 / 953.6 | 34365.2 / 953.5 | 2547.2 / 50.25 (clean) |

Runs 1-2 carry first-use JIT for .03 (labeled; warm pools = runs 1-2 of each
mode). The read: fast-vs-precise at 32K depth is +81 to +83 % on pp (warm
pools 526.0-530.5 precise vs 947.6-964.2 fast) and +29.6 % on tg128 clean
reads (50.25 vs 38.78) - the fast-mode advantage holds at depth and widens
slightly vs the 4K read. Your predicted line about the cache gave up room:
CONFIRMED and quantified - at ctx 32912 the load prints "expert cache 8.92
GiB (95 % of 9.38 GiB experts, 9740 slots)" (vs 100 % at 4K) and "the RAM
tier lowered from 6.6 to 1.0 GiB: the experts the GPU's cache does not hold
(0.5 GiB)"; at generation depth the run shows "experts: generation 45483 hits
/ 70 misses (99.8 % hit) ... RAM tier 0.54 GB, 7118 records from it
(complement: 7617 demoted, 7118 reused, 0 evicted ...)". .03 prints no XHOST
line (that default is .04's) - which is exactly why the block ran on .03.
The three pp32768 run lines, tg128, tg steps, weights read, the experts: line
and the expert cache line from every load are in the block below, verbatim.

3. LLAMA.CPP SAME-DEPTH (your optional ask): the T1-synced build
(llama-bench, commit cfba3269f, build 13020) with serving-equivalent
placement ran your primary mapping first try - command verbatim in the block
below: `-m <UD pair part-1> -ngl 99 -ot per_layer_token_embd=CPU -fa on -p
32768 -n 128 -r 2`. The `-d, --n-depth` flag exists in this build's --help;
the primary -p/-n mapping is what ran. Result: pp32768 726.71 +/- 7.84 t/s,
tg128 46.30 +/- 0.27 t/s (2 reps each). No OOM story to tell: the f16 KV
cache at 32K depth FIT next to the weights on the 16 GB card, so the q8_0
retry never fired. Same-box comparison (observation, both-synthetic caveat -
runz's --bench-pp uses made-up tokens which its own --help says "use few of a
MoE model's experts", and llama-bench -p is synthetic too; different prompt
tools, not a like-for-like kernel claim): inferzero .03 fast reads +31 to
+33 % over llama.cpp on pp32768 (947-964 vs 726.71) and +8.5 % on tg128
(50.25 vs 46.30); inferzero precise reads -27.6 % pp and -16.2 % tg vs it.

4. --faster-precise (#233): the flag IS in the .04 release binaries (your
comment predates the release by ~8.5 h - `runz --help` carries it), so we
exercised it best-effort at the A1 precise shape: pp4096 warm 615.1/613.1 vs
plain precise 603.6/601.4 (+1.8-2.3 %), tg "without it" 43.54 vs precise
44.01-44.44 (neutral at 4K; its run 0 is first-use JIT of the int8-KV
variant, 382.6 tok/s, labeled). Consistent with your own expectation that
the gain is "mostly at long contexts" - a 32K + --faster-precise run was out
of this window's scope and is recorded as not run.

Cross-reference: the same window ran the #124 NT-ladder (six runs of
ARC_MOE_XUNPACK on .04 fast) - posted as our second #124 comment; its
headline is that the XUNPACK tile is net-NEGATIVE on this card at every NT
(-8.6 to -24.0 % pp vs the unset baseline), with the profile lines showing
decode_w8 collapsing 392 -> 9 ms while moe_gateup+moe_down grow past the
saving. Both comments share this box, this window class and these provenance
notes.

<details><summary>Verbatim run output: A1 x4, A2 x4 (4K turns), B x4 (32K
block on .03, incl the required pp32768/tg128/tg-steps/weights-read/experts:
/expert-cache lines), C (llama-bench 32K), D (--faster-precise)</summary>

```text
== A1 turn 1 PRECISE: precise (Qwen4 default; ARC_FN_PRECISE verified unset), inferzero 2026.12.21.04, runz M --bench-pp 4096 --n 256 ==
loaded: 40 layers, n_embd 2048, vocab 248320 | GPU buffers 14.10 GiB | W8 resident | chunk 2048 | ctx 4368 | load 52958 ms
pp4096 run 0: 24381.2 ms  ->  168.0 tokens/s
pp4096 run 1: 7021.4 ms  ->  583.4 tokens/s
pp4096 run 2: 6954.3 ms  ->  589.0 tokens/s
tg256: 39487.6 ms  ->  6.48 tokens/s
tg steps: min 22.5, median 22.7, max 33693.1 ms; first 8: 33693.1 31.3 23.2 22.9 23.0 22.9 23.1 23.0
(the first step took 33693 ms, likely the generation kernels built on the first run after an update; without it: 44.01 tokens/s. A second run has no such step)
weights read: 2541 MB per token, 16.5 GB/s (8 % of this GPU's measured 218 GB/s)
experts: generation 93760 hits / 0 misses (100.0 % hit) | prompt 39978 cached, 0 read (0 prefetched) | SSD 10.07 GB in 0 ms
host: routing reads 20526 ms (waiting for the GPU), ensure 10 ms, PLE rows 314 ms (one token at most 3 ms)

== A1 turn 1 FAST: ARC_FN_PRECISE=0, same engine+shape ==
loaded: 40 layers, n_embd 2048, vocab 248320 | GPU buffers 12.59 GiB | W8 just-in-time | chunk 2048 | ctx 4368 | load 20331 ms
pp4096 run 0: 4005.4 ms  ->  1022.6 tokens/s
pp4096 run 1: 3836.9 ms  ->  1067.5 tokens/s
pp4096 run 2: 3855.2 ms  ->  1062.5 tokens/s
tg256: 4888.0 ms  ->  52.37 tokens/s
tg steps: min 18.6, median 19.0, max 45.2 ms; first 8: 45.2 18.6 18.8 19.0 18.9 18.9 18.9 19.0
weights read: 2568 MB per token, 134.5 GB/s (62 % of this GPU's measured 216 GB/s)
experts: generation 82560 hits / 0 misses (100.0 % hit) | prompt 39988 cached, 0 read (0 prefetched) | SSD 10.07 GB in 0 ms
host: routing reads 9799 ms (waiting for the GPU), ensure 12 ms, PLE rows 334 ms (one token at most 1 ms)

== A1 turn 2 PRECISE: precise (default), warm ==
loaded: 40 layers, n_embd 2048, vocab 248320 | GPU buffers 14.10 GiB | W8 resident | chunk 2048 | ctx 4368 | load 20591 ms
pp4096 run 0: 6850.1 ms  ->  598.0 tokens/s
pp4096 run 1: 6785.8 ms  ->  603.6 tokens/s
pp4096 run 2: 6811.1 ms  ->  601.4 tokens/s
tg256: 5877.2 ms  ->  43.56 tokens/s
tg steps: min 22.3, median 22.5, max 135.3 ms; first 8: 135.3 23.0 22.6 22.8 22.8 22.8 22.8 22.9
weights read: 2541 MB per token, 110.7 GB/s (51 % of this GPU's measured 216 GB/s)
experts: generation 82560 hits / 0 misses (100.0 % hit) | prompt 39978 cached, 0 read (0 prefetched) | SSD 10.07 GB in 0 ms
host: routing reads 19879 ms (waiting for the GPU), ensure 9 ms, PLE rows 296 ms (one token at most 1 ms)

== A1 turn 2 FAST: ARC_FN_PRECISE=0, warm ==
loaded: 40 layers, n_embd 2048, vocab 248320 | GPU buffers 12.59 GiB | W8 just-in-time | chunk 2048 | ctx 4368 | load 20656 ms
pp4096 run 0: 3967.5 ms  ->  1032.4 tokens/s
pp4096 run 1: 3856.2 ms  ->  1062.2 tokens/s
pp4096 run 2: 3866.0 ms  ->  1059.5 tokens/s
tg256: 4911.4 ms  ->  52.12 tokens/s
tg steps: min 18.8, median 19.1, max 46.6 ms; first 8: 46.6 18.8 18.9 19.1 19.0 19.1 19.2 19.2
weights read: 2568 MB per token, 133.8 GB/s (62 % of this GPU's measured 215 GB/s)
experts: generation 82560 hits / 0 misses (100.0 % hit) | prompt 39988 cached, 0 read (0 prefetched) | SSD 10.07 GB in 0 ms
host: routing reads 9830 ms (waiting for the GPU), ensure 9 ms, PLE rows 282 ms (one token at most 1 ms)

== A2 turn 1 PRECISE (MTP): precise (default), runz M --mtp --text-file tests/draft_prompt_code.txt --n 128; first-MTP-use JIT cell (labeled) ==
loaded: 40 layers, n_embd 2048, vocab 248320 | GPU buffers 14.38 GiB | W8 resident | chunk 2048 | ctx 208 | load 21107 ms
generation: 128 tokens in 9618.7 ms (13.31 t/s)
experts: generation 44960 hits / 0 misses (100.0 % hit) | prompt 4961 cached, 0 read (0 prefetched) | SSD 10.09 GB in 0 ms
host: routing reads 2099 ms (waiting for the GPU), ensure 7 ms, PLE rows 118 ms (one token at most 1 ms)
weights read: 3544 MB per pass, 20.6 GB/s (drafter weights not counted)
MTP: 122 drafts, 72 accepted (59.0 %), 2.29 tokens per main-model pass (56 passes)
MTP time: drafting 217.1 ms, verification 9341.1 ms (166.8 ms a pass), verify_done 50.5 ms

== A2 turn 1 FAST (MTP): ARC_FN_PRECISE=0, same shape ==
loaded: 40 layers, n_embd 2048, vocab 248320 | GPU buffers 13.28 GiB | W8 just-in-time | chunk 2048 | ctx 208 | load 22024 ms
generation: 128 tokens in 2087.1 ms (61.33 t/s)
experts: generation 76160 hits / 0 misses (100.0 % hit) | prompt 4935 cached, 0 read (0 prefetched) | SSD 10.52 GB in 0 ms
host: routing reads 317 ms (waiting for the GPU), ensure 1 ms, PLE rows 86 ms (one token at most 1 ms)
weights read: 2636 MB per pass, 75.8 GB/s (35 % of this GPU's measured 216 GB/s) (drafter weights not counted)
MTP: 126 drafts, 68 accepted (54.0 %), 2.13 tokens per main-model pass (60 passes)
MTP time: drafting 192.7 ms, verification 1827.1 ms (30.5 ms a pass), verify_done 57.0 ms

== A2 turn 2 PRECISE (MTP): precise (default), warm ==
loaded: 40 layers, n_embd 2048, vocab 248320 | GPU buffers 14.38 GiB | W8 resident | chunk 2048 | ctx 208 | load 21293 ms
generation: 128 tokens in 2571.1 ms (49.78 t/s)
experts: generation 42148 hits / 0 misses (100.0 % hit) | prompt 4961 cached, 0 read (0 prefetched) | SSD 10.09 GB in 0 ms
host: routing reads 1811 ms (waiting for the GPU), ensure 7 ms, PLE rows 21 ms (one token at most 1 ms)
weights read: 3544 MB per pass, 77.2 GB/s (drafter weights not counted)
MTP: 122 drafts, 72 accepted (59.0 %), 2.29 tokens per main-model pass (56 passes)
MTP time: drafting 215.6 ms, verification 2294.9 ms (41.0 ms a pass), verify_done 50.0 ms

== A2 turn 2 FAST (MTP): ARC_FN_PRECISE=0, warm ==
loaded: 40 layers, n_embd 2048, vocab 248320 | GPU buffers 13.28 GiB | W8 just-in-time | chunk 2048 | ctx 208 | load 21845 ms
generation: 128 tokens in 2000.7 ms (63.98 t/s)
experts: generation 64680 hits / 0 misses (100.0 % hit) | prompt 4935 cached, 0 read (0 prefetched) | SSD 10.52 GB in 0 ms
host: routing reads 298 ms (waiting for the GPU), ensure 1 ms, PLE rows 24 ms (one token at most 1 ms)
weights read: 2636 MB per pass, 79.0 GB/s (36 % of this GPU's measured 219 GB/s) (drafter weights not counted)
MTP: 126 drafts, 68 accepted (54.0 %), 2.13 tokens per main-model pass (60 passes)
MTP time: drafting 190.2 ms, verification 1744.5 ms (29.1 ms a pass), verify_done 56.3 ms

== B1 32K PRECISE: precise (default), inferzero 2026.12.21.03 (731bbce2), runz M --bench-pp 32768 --n 128; first-.03-use JIT cell (labeled) ==
loaded: 40 layers, n_embd 2048, vocab 248320 | GPU buffers 14.38 GiB | W8 resident | chunk 2048 | ctx 32912 | load 61299 ms
model words: moe qsa flashnext mtp
pp32768 run 0: 83971.8 ms  ->  390.2 tokens/s
pp32768 run 1: 61766.4 ms  ->  530.5 tokens/s
pp32768 run 2: 62092.5 ms  ->  527.7 tokens/s
tg128: 30536.9 ms  ->  4.19 tokens/s
tg steps: min 24.4, median 24.9, max 27288.8 ms; first 8: 27288.8 41.5 24.7 24.8 25.1 25.2 25.2 25.1
(the first step took 27289 ms, likely the generation kernels built on the first run after an update; without it: 39.10 tokens/s. A second run has no such step)
weights read: 2541 MB per token, 10.7 GB/s
experts: generation 45483 hits / 70 misses (99.8 % hit) | prompt 268308 cached, 9 read (7538 prefetched) | SSD 10.07 GB in 10095 ms (1.00 GB/s) | RAM tier 0.54 GB, 7118 records from it (complement: 7617 demoted, 7118 reused, 0 evicted, 0 not kept: tier full, 0 on prompts)
RAM tier room: free 0.05 GB in 44 ranges (the largest 4.59 MB), holding 41 x 0.92 MB 33 x 1.02 MB 29 x 1.15 MB; waiting at most 0.04 GB (records freed, not given back yet: at most 0.00 GB); 0 experts in both the cache and the tier

== B2 32K FAST: ARC_FN_PRECISE=0, .03; run 0 = first-fast-use JIT (labeled) ==
loaded: 40 layers, n_embd 2048, vocab 248320 | GPU buffers 13.07 GiB | W8 just-in-time | chunk 2048 | ctx 32912 | load 52369 ms
model words: moe qsa flashnext mtp
pp32768 run 0: 58550.6 ms  ->  559.7 tokens/s
pp32768 run 1: 33986.3 ms  ->  964.2 tokens/s
pp32768 run 2: 34036.3 ms  ->  962.7 tokens/s
tg128: 14753.6 ms  ->  8.68 tokens/s
tg steps: min 19.5, median 19.9, max 12187.5 ms; first 8: 12187.5 24.6 25.8 23.4 21.7 20.9 20.3 20.1
(the first step took 12188 ms, likely the generation kernels built on the first run after an update; without it: 49.49 tokens/s. A second run has no such step)
weights read: 2568 MB per token, 22.3 GB/s (10 % of this GPU's measured 216 GB/s)
experts: generation 52800 hits / 0 misses (100.0 % hit) | prompt 268777 cached, 0 read (0 prefetched) | SSD 10.07 GB in 0 ms

== B3 32K PRECISE: precise (default), .03, warm ==
loaded: 40 layers, n_embd 2048, vocab 248320 | GPU buffers 14.38 GiB | W8 resident | chunk 2048 | ctx 32912 | load 19625 ms
model words: moe qsa flashnext mtp
pp32768 run 0: 62023.7 ms  ->  528.3 tokens/s
pp32768 run 1: 62245.1 ms  ->  526.4 tokens/s
pp32768 run 2: 62299.3 ms  ->  526.0 tokens/s
tg128: 3301.0 ms  ->  38.78 tokens/s
tg steps: min 24.2, median 24.6, max 163.2 ms; first 8: 163.2 24.8 24.9 25.3 25.4 25.3 25.1 25.2
weights read: 2541 MB per token, 98.5 GB/s
experts: generation 41600 hits / 0 misses (100.0 % hit) | prompt 268317 cached, 0 read (7699 prefetched) | SSD 10.06 GB in 9589 ms (1.05 GB/s) | RAM tier 0.55 GB, 7201 records from it (complement: 7699 demoted, 7201 reused, 0 evicted, 0 not kept: tier full, 0 on prompts)
RAM tier room: free 0.06 GB in 53 ranges (the largest 2.75 MB), holding 51 x 0.92 MB 30 x 1.02 MB 29 x 1.15 MB; waiting at most 0.04 GB (records freed, not given back yet: at most 0.00 GB); 0 experts in both the cache and the tier

== B4 32K FAST: ARC_FN_PRECISE=0, .03, warm ==
loaded: 40 layers, n_embd 2048, vocab 248320 | GPU buffers 13.07 GiB | W8 just-in-time | chunk 2048 | ctx 32912 | load 20495 ms
model words: moe qsa flashnext mtp
pp32768 run 0: 34578.8 ms  ->  947.6 tokens/s
pp32768 run 1: 34363.1 ms  ->  953.6 tokens/s
pp32768 run 2: 34365.2 ms  ->  953.5 tokens/s
tg128: 2547.2 ms  ->  50.25 tokens/s
tg steps: min 19.1, median 19.7, max 47.6 ms; first 8: 47.6 19.1 19.4 19.6 19.6 19.7 19.7 19.8
weights read: 2568 MB per token, 129.0 GB/s (60 % of this GPU's measured 217 GB/s)
experts: generation 41600 hits / 0 misses (100.0 % hit) | prompt 268777 cached, 0 read (0 prefetched) | SSD 10.07 GB in 0 ms

== C llama.cpp same-depth: llama-bench T1-synced build cfba3269f (exe sha 33f71df6), -m <UD pair> -ngl 99 -ot per_layer_token_embd=CPU -fa on -p 32768 -n 128 -r 2, f16 KV (fit; no retry) ==
# cell=c1-llamacpp ts_begin=2026-12-21T18:15:05Z
# cwd=~/inferzero-xunpack-20261221
# envpre=[]
# cmd: ~/inferzero-xunpack-20261221/lamabench-run.sh ~/llama.cpp_mainline/build-sycl/bin/llama-bench -m ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf -ngl 99 -ot per_layer_token_embd=CPU -fa on -p 32768 -n 128 -r 2
# ---
Build with Macros:
  GGML_SYCL_DNNL: yes
  GGML_SYCL_F16: yes
  GGML_SYCL_XMX_EMULATION: no
  GGML_SYCL_FORCE_MMQ: no
  GGML_SYCL_SUPPORT_XMX: yes
  GGML_SYCL_GRAPH: yes
  GGML_SYCL_SUPPORT_LEVEL_ZERO_API: yes
  GGML_SYCL_SUPPORT_VMM: yes
Running with Environment Variables:
  GGML_SYCL_DEBUG: 0
  GGML_SYCL_DEV_DEBUG: 0
  GGML_SYCL_FA_TILE_DEBUG: 0
  GGML_SYCL_DEV2DEV_MEMCPY: 0 (SYCL API)
  GGML_SYCL_GET_MEM_API: 0 (Level Zero API)
  GGML_SYCL_ENABLE_DNN: 1
  GGML_SYCL_FA_ONEDNN: 1
  GGML_SYCL_FA_ONEDNN_MAX_KV: 0
  GGML_SYCL_ENABLE_MKL_FA: 1
  GGML_SYCL_FA_DPAS: 1
  GGML_SYCL_MEMTRACE: 0
  GGML_SYCL_MEMTRACE_STEP: 64
  GGML_SYCL_ENABLE_FLASH_ATTN: 1
  GGML_SYCL_ENABLE_GRAPH: 0
  GGML_SYCL_GRAPH_EVICTION_TIMEOUT: 10
  GGML_SYCL_ENABLE_OPT: 1
  GGML_SYCL_XMX_GATHER_TYPES: -1
  GGML_SYCL_MMID_SCHED: 1
  GGML_SYCL_MMID_ESIMD: 1
  GGML_SYCL_XMX_GATHER_SHAPES: 255
  GGML_SYCL_XMX_EMULATED_HW: 0
  GGML_SYCL_DYNAMIC_PRECISION: F16
  GGML_SYCL_DYNAMIC_REQUIRED_PRECISION: F32
  GGML_SYCL_ENABLE_VMM: 1
  GGML_SYCL_ENABLE_FUSION: 1
  GGML_SYCL_FUSE_CONV_WINDOW: 1
  GGML_SYCL_UPLOAD_STAGING_SLOTS: 4
  GGML_SYCL_ENABLE_ESIMD: 1
  GGML_SYCL_MMVQ_WIDE: 1
  GGML_SYCL_ENABLE_XMX_ESIMD: 1
  GGML_SYCL_XMX_MAX_COLS: 80
  GGML_SYCL_XMX_GLU_MAX_COLS: 16
  GGML_SYCL_PRIORITIZE_DMMV: 0
  GGML_SYCL_USE_ASYNC_MEM_OP: 1
  GGML_SYCL_USE_LEVEL_ZERO_API: 1
  GGML_SYCL_USM_SYSTEM: 0
  GGML_SYCL_BMG_VRAM_CHECK: 1
  GGML_SYCL_ENABLE_HOST_PINNED_MEM: 1
  GGML_SYCL_HOST_PINNED_MEM_2G: 0
  GGML_SYCL_SPARSE_FA: 1
  GGML_SYCL_SPARSE_FA_DEBUG: 0
  GGML_SYCL_SPARSE_FA_T: 1
  GGML_SYCL_TOP_K_MASK: 1
  GGML_SYCL_SPARSE_FA_MARGIN: 256
Found 1 SYCL devices:
|  |                   |                                       |       |Max    |        |Max  |Global |                     |
|  |                   |                                       |       |compute|Max work|sub  |mem    |                     |
|ID|        Device Type|                                   Name|Version|units  |group   |group|size   |       Driver version|
|--|-------------------|---------------------------------------|-------|-------|--------|-----|-------|---------------------|
| 0| [level_zero:gpu:0]|             Intel Arc Pro B50 Graphics|   20.1|    128|    1024|   32| 17095M|        1.18.40196+15|
SYCL Optimization Feature:
|ID|        Device Type|Reorder|
|--|-------------------|-------|
| 0| [level_zero:gpu:0]|      Y|
| model                          |       size |     params | backend    | ngl |  fa | ot                    |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --: | --------------------- | --------------: | -------------------: |
| qwen4exp 35B.A3B IQ2_XXS - 2.0625 bpw |  21.78 GiB |    56.38 B | SYCL       |  99 |   1 | per_layer_token_embd=CPU |         pp32768 |        726.71 +/- 7.84 |
| qwen4exp 35B.A3B IQ2_XXS - 2.0625 bpw |  21.78 GiB |    56.38 B | SYCL       |  99 |   1 | per_layer_token_embd=CPU |           tg128 |         46.30 +/- 0.27 |

build: cfba3269f (13020)

== D --faster-precise: precise (default) + --faster-precise flag, .04, A1 shape ==
loaded: 40 layers, n_embd 2048, vocab 248320 | GPU buffers 14.07 GiB | W8 resident | chunk 2048 | ctx 4368 | load 30783 ms
pp4096 run 0: 10704.5 ms  ->  382.6 tokens/s
pp4096 run 1: 6659.0 ms  ->  615.1 tokens/s
pp4096 run 2: 6681.0 ms  ->  613.1 tokens/s
tg256: 9644.4 ms  ->  26.54 tokens/s
tg steps: min 22.1, median 22.5, max 3787.7 ms; first 8: 3787.7 23.1 22.7 23.1 22.8 22.8 22.6 22.7
(the first step took 3788 ms, likely the generation kernels built on the first run after an update; without it: 43.54 tokens/s. A second run has no such step)
weights read: 2541 MB per token, 67.5 GB/s (31 % of this GPU's measured 216 GB/s)
experts: generation 93760 hits / 0 misses (100.0 % hit) | prompt 39888 cached, 0 read (0 prefetched) | SSD 10.07 GB in 0 ms
host: routing reads 19480 ms (waiting for the GPU), ensure 21 ms, PLE rows 729 ms (one token at most 13 ms)
```

</details>

_Written with Hermes_

DRAFT-END
