| run | class | wall(rc) | pp run0 | pp run1 | pp run2 | warm mean(1-2) | tg | tg steps (median) | prof total | moe_gateup | moe_down | decode_w8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ladder-1 | ? | (0, 466) | 33101.5ms/123.7 | 5712.8ms/717.0 | 4770.9ms/858.5 | 787.75 | tg16: 13983.2ms/1.14 | 19.4 | 3631.2 | moe_gateup 452.08 ms 12.4% (640 launches) 66.413 MB a call 94.0 GB/s 43 % 13.19 TOPS XMX 8 % | moe_down 207.52 ms 5.7% (320 launches) 80.307 MB a call 123.8 GB/s 57 % 14.37 TOPS XMX 9 % | decode_w8 394.19 ms 10.9% (1244 launches) (bytes for 284 of 1244 launches) |
| ladder-6 | ? | (0, 38) | 4020.7ms/1018.7 | 3849.9ms/1063.9 | 3894.5ms/1051.7 | 1057.80 | tg16: 330.9ms/48.35 | 19.1 | 3613.9 | moe_gateup 446.28 ms 12.3% (640 launches) 66.413 MB a call 95.2 GB/s 44 % 13.36 TOPS XMX 8 % | moe_down 206.19 ms 5.7% (320 launches) 80.307 MB a call 124.6 GB/s 57 % 14.46 TOPS XMX 9 % | decode_w8 392.22 ms 10.9% (1244 launches) (bytes for 284 of 1244 launches) |
| ladder-nt1 | ? | (0, 47) | 10838.9ms/377.9 | 4217.8ms/971.1 | 4250.5ms/963.6 | 967.35 | tg16: 328.0ms/48.78 | 19.0 | 3979.0 | moe_gateup 1022.36 ms 25.7% (640 launches) 33.469 MB a call 21.0 GB/s 10 % 5.83 TOPS XMX 4 % | moe_down 455.93 ms 11.5% (320 launches) 48.786 MB a call 34.2 GB/s 16 % 6.54 TOPS XMX 4 % | decode_w8 9.29 ms 0.2% (284 launches) 6.312 MB a call 193.0 GB/s 89 % |
| ladder-nt2 | ? | (0, 48) | 13021.7ms/314.6 | 4225.1ms/969.4 | 4260.5ms/961.4 | 965.40 | tg16: 331.6ms/48.25 | 19.0 | 4001.9 | moe_gateup 1021.09 ms 25.5% (640 launches) 33.469 MB a call 21.0 GB/s 10 % 5.84 TOPS XMX 4 % | moe_down 488.75 ms 12.2% (320 launches) 48.786 MB a call 31.9 GB/s 15 % 6.10 TOPS XMX 4 % | decode_w8 9.24 ms 0.2% (284 launches) 6.312 MB a call 194.0 GB/s 89 % |
| ladder-nt4 | ? | (0, 53) | 16953.7ms/241.6 | 4443.4ms/921.8 | 4487.5ms/912.8 | 917.30 | tg16: 325.9ms/49.09 | 19.0 | 4197.0 | moe_gateup 1161.67 ms 27.7% (640 launches) 33.469 MB a call 18.4 GB/s 8 % 5.13 TOPS XMX 3 % | moe_down 543.13 ms 12.9% (320 launches) 48.786 MB a call 28.7 GB/s 13 % 5.49 TOPS XMX 3 % | decode_w8 9.26 ms 0.2% (284 launches) 6.312 MB a call 193.5 GB/s 89 % |
| ladder-nt8 | ? | (0, 65) | 27415.2ms/149.4 | 5089.4ms/804.8 | 5101.0ms/803.0 | 803.90 | tg16: 325.4ms/49.17 | 19.0 | 4832.5 | moe_gateup 1618.06 ms 33.5% (640 launches) 33.469 MB a call 13.2 GB/s 6 % 3.69 TOPS XMX 2 % | moe_down 724.26 ms 15.0% (320 launches) 48.786 MB a call 21.6 GB/s 10 % 4.12 TOPS XMX 3 % | decode_w8 9.22 ms 0.2% (284 launches) 6.312 MB a call 194.5 GB/s 90 % |

{
 "ladder-1": {
  "file": "run-ladder-1.log",
  "pp": [
   [
    4096,
    0,
    33101.5,
    123.7
   ],
   [
    4096,
    1,
    5712.8,
    717.0
   ],
   [
    4096,
    2,
    4770.9,
    858.5
   ]
  ],
  "tg": [
   [
    16,
    13983.2,
    1.14
   ]
  ],
  "tg_steps": "tg steps: min 19.2, median 19.4, max 13576.5 ms; first 8: 13576.5 41.1 33.7 24.4 94.6 20.0 19.3 19.3",
  "first_step_note": "(the first step took 13577 ms, likely the generation kernels built on the first run after an update; without it: 36.89 tokens/s. A second run has no such step)",
  "prof_total": 3631.2,
  "prof_rows": {
   "moe_gateup": "moe_gateup             452.08 ms   12.4%  (640 launches)    66.413 MB a call     94.0 GB/s    43 %   13.19 TOPS XMX     8 %",
   "decode_w8": "decode_w8              394.19 ms   10.9%  (1244 launches)  (bytes for 284 of 1244 launches)",
   "moe_down": "moe_down               207.52 ms    5.7%  (320 launches)    80.307 MB a call    123.8 GB/s    57 %   14.37 TOPS XMX     9 %"
  },
  "load_lines": {
   "xtier": "inferzero: experts read from the SSD are also kept in RAM, up to 6.9 GiB (the experts the GPU's cache does not hold; ARC_XTIER_COMP=0: the ones read first)",
   "mem_limit": "inferzero: memory limit 14.63 GiB (GPU share 15.13 - 0.5 for the driver), model + buffers 3.46 GiB",
   "ram_tier": "inferzero: the RAM tier lowered from 6.9 to 0.5 GiB: the experts the GPU's cache does not hold (0.0 GiB) and room to pack them",
   "xhost": "inferzero: experts in the RAM tier read in place on their first use (ARC_XHOST=2): the tier holds every expert the GPU's cache does not; ARC_XHOST=0 turns it off",
   "cache_filled": "inferzero: cache filled from the SSD: 10.07 GB in 16.3 s",
   "gpu_mem": "GPU memory: allocated by the engine 12.59 GiB; RAM free 13.68 GiB",
   "expert_cache": "inferzero: expert cache 9.38 GiB (100 % of 9.38 GiB experts, 10240 slots), staging 140 MiB in host memory, file ~/.inferzero/zero/models/Qwen4-35B-A3B-UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002-6b320f2f.experts",
   "ple": "inferzero: PLE table not warmed: 13.7 GiB of RAM free after the load less 0.5 planned (the RAM tier's part not filled yet 0.5, prompt checkpoints 0.0), 14.7 needed (the table and 4 for the system); its rows are read from the SSD as they are needed (ARC_PLE_WARM=1 warms it anyway)",
   "loaded": "loaded: 40 layers, n_embd 2048, vocab 248320 | GPU buffers 12.59 GiB | W8 just-in-time | chunk 2048 | ctx 4128 | load 88319 ms",
   "model_words": "model words: moe qsa flashnext mtp"
  },
  "weights_read": "weights read: 2568 MB per token, 2.9 GB/s (1 % of this GPU's measured 217 GB/s)",
  "wall_rc": [
   0,
   466
  ],
  "warm_mean_12": 787.75
 },
 "ladder-6": {
  "file": "run-ladder-6.log",
  "pp": [
   [
    4096,
    0,
    4020.7,
    1018.7
   ],
   [
    4096,
    1,
    3849.9,
    1063.9
   ],
   [
    4096,
    2,
    3894.5,
    1051.7
   ]
  ],
  "tg": [
   [
    16,
    330.9,
    48.35
   ]
  ],
  "tg_steps": "tg steps: min 18.7, median 19.1, max 45.5 ms; first 8: 45.5 18.7 18.9 19.0 18.9 19.0 19.0 19.1",
  "first_step_note": null,
  "prof_total": 3613.9,
  "prof_rows": {
   "moe_gateup": "moe_gateup             446.28 ms   12.3%  (640 launches)    66.413 MB a call     95.2 GB/s    44 %   13.36 TOPS XMX     8 %",
   "decode_w8": "decode_w8              392.22 ms   10.9%  (1244 launches)  (bytes for 284 of 1244 launches)",
   "moe_down": "moe_down               206.19 ms    5.7%  (320 launches)    80.307 MB a call    124.6 GB/s    57 %   14.46 TOPS XMX     9 %"
  },
  "load_lines": {
   "xtier": "inferzero: experts read from the SSD are also kept in RAM, up to 6.8 GiB (the experts the GPU's cache does not hold; ARC_XTIER_COMP=0: the ones read first)",
   "mem_limit": "inferzero: memory limit 14.63 GiB (GPU share 15.13 - 0.5 for the driver), model + buffers 3.46 GiB",
   "ram_tier": "inferzero: the RAM tier lowered from 6.8 to 0.5 GiB: the experts the GPU's cache does not hold (0.0 GiB) and room to pack them",
   "xhost": "inferzero: experts in the RAM tier read in place on their first use (ARC_XHOST=2): the tier holds every expert the GPU's cache does not; ARC_XHOST=0 turns it off",
   "cache_filled": "inferzero: cache filled from the SSD: 10.07 GB in 15.9 s",
   "gpu_mem": "GPU memory: allocated by the engine 12.59 GiB; RAM free 13.76 GiB",
   "expert_cache": "inferzero: expert cache 9.38 GiB (100 % of 9.38 GiB experts, 10240 slots), staging 140 MiB in host memory, file ~/.inferzero/zero/models/Qwen4-35B-A3B-UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002-6b320f2f.experts",
   "ple": "inferzero: PLE table not warmed: 13.8 GiB of RAM free after the load less 0.5 planned (the RAM tier's part not filled yet 0.5, prompt checkpoints 0.0), 14.7 needed (the table and 4 for the system); its rows are read from the SSD as they are needed (ARC_PLE_WARM=1 warms it anyway)",
   "loaded": "loaded: 40 layers, n_embd 2048, vocab 248320 | GPU buffers 12.59 GiB | W8 just-in-time | chunk 2048 | ctx 4128 | load 20794 ms",
   "model_words": "model words: moe qsa flashnext mtp"
  },
  "weights_read": "weights read: 2568 MB per token, 124.2 GB/s (57 % of this GPU's measured 217 GB/s)",
  "wall_rc": [
   0,
   38
  ],
  "warm_mean_12": 1057.8000000000002
 },
 "ladder-nt1": {
  "file": "run-ladder-nt1.log",
  "pp": [
   [
    4096,
    0,
    10838.9,
    377.9
   ],
   [
    4096,
    1,
    4217.8,
    971.1
   ],
   [
    4096,
    2,
    4250.5,
    963.6
   ]
  ],
  "tg": [
   [
    16,
    328.0,
    48.78
   ]
  ],
  "tg_steps": "tg steps: min 18.6, median 19.0, max 44.3 ms; first 8: 44.3 18.6 18.8 19.0 18.9 18.8 19.0 19.0",
  "first_step_note": null,
  "prof_total": 3979.0,
  "prof_rows": {
   "moe_gateup": "moe_gateup            1022.36 ms   25.7%  (640 launches)    33.469 MB a call     21.0 GB/s    10 %    5.83 TOPS XMX     4 %",
   "moe_down": "moe_down               455.93 ms   11.5%  (320 launches)    48.786 MB a call     34.2 GB/s    16 %    6.54 TOPS XMX     4 %",
   "decode_w8": "decode_w8                9.29 ms    0.2%  (284 launches)     6.312 MB a call    193.0 GB/s    89 %"
  },
  "load_lines": {
   "xtier": "inferzero: experts read from the SSD are also kept in RAM, up to 6.9 GiB (the experts the GPU's cache does not hold; ARC_XTIER_COMP=0: the ones read first)",
   "mem_limit": "inferzero: memory limit 14.63 GiB (GPU share 15.13 - 0.5 for the driver), model + buffers 3.46 GiB",
   "ram_tier": "inferzero: the RAM tier lowered from 6.9 to 0.5 GiB: the experts the GPU's cache does not hold (0.0 GiB) and room to pack them",
   "xhost": "inferzero: experts in the RAM tier read in place on their first use (ARC_XHOST=2): the tier holds every expert the GPU's cache does not; ARC_XHOST=0 turns it off",
   "cache_filled": "inferzero: cache filled from the SSD: 10.07 GB in 16.3 s",
   "gpu_mem": "GPU memory: allocated by the engine 12.59 GiB; RAM free 13.74 GiB",
   "expert_cache": "inferzero: expert cache 9.38 GiB (100 % of 9.38 GiB experts, 10240 slots), staging 140 MiB in host memory, file ~/.inferzero/zero/models/Qwen4-35B-A3B-UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002-6b320f2f.experts",
   "ple": "inferzero: PLE table not warmed: 13.7 GiB of RAM free after the load less 0.5 planned (the RAM tier's part not filled yet 0.5, prompt checkpoints 0.0), 14.7 needed (the table and 4 for the system); its rows are read from the SSD as they are needed (ARC_PLE_WARM=1 warms it anyway)",
   "loaded": "loaded: 40 layers, n_embd 2048, vocab 248320 | GPU buffers 12.59 GiB | W8 just-in-time | chunk 2048 | ctx 4128 | load 20829 ms",
   "model_words": "model words: moe qsa flashnext mtp"
  },
  "weights_read": "weights read: 2568 MB per token, 125.3 GB/s (58 % of this GPU's measured 217 GB/s)",
  "wall_rc": [
   0,
   47
  ],
  "warm_mean_12": 967.35
 },
 "ladder-nt2": {
  "file": "run-ladder-nt2.log",
  "pp": [
   [
    4096,
    0,
    13021.7,
    314.6
   ],
   [
    4096,
    1,
    4225.1,
    969.4
   ],
   [
    4096,
    2,
    4260.5,
    961.4
   ]
  ],
  "tg": [
   [
    16,
    331.6,
    48.25
   ]
  ],
  "tg_steps": "tg steps: min 18.7, median 19.0, max 46.4 ms; first 8: 46.4 18.7 18.8 19.0 19.1 19.0 19.0 19.1",
  "first_step_note": null,
  "prof_total": 4001.9,
  "prof_rows": {
   "moe_gateup": "moe_gateup            1021.09 ms   25.5%  (640 launches)    33.469 MB a call     21.0 GB/s    10 %    5.84 TOPS XMX     4 %",
   "moe_down": "moe_down               488.75 ms   12.2%  (320 launches)    48.786 MB a call     31.9 GB/s    15 %    6.10 TOPS XMX     4 %",
   "decode_w8": "decode_w8                9.24 ms    0.2%  (284 launches)     6.312 MB a call    194.0 GB/s    89 %"
  },
  "load_lines": {
   "xtier": "inferzero: experts read from the SSD are also kept in RAM, up to 6.8 GiB (the experts the GPU's cache does not hold; ARC_XTIER_COMP=0: the ones read first)",
   "mem_limit": "inferzero: memory limit 14.63 GiB (GPU share 15.13 - 0.5 for the driver), model + buffers 3.46 GiB",
   "ram_tier": "inferzero: the RAM tier lowered from 6.8 to 0.5 GiB: the experts the GPU's cache does not hold (0.0 GiB) and room to pack them",
   "xhost": "inferzero: experts in the RAM tier read in place on their first use (ARC_XHOST=2): the tier holds every expert the GPU's cache does not; ARC_XHOST=0 turns it off",
   "cache_filled": "inferzero: cache filled from the SSD: 10.07 GB in 16.3 s",
   "gpu_mem": "GPU memory: allocated by the engine 12.59 GiB; RAM free 13.72 GiB",
   "expert_cache": "inferzero: expert cache 9.38 GiB (100 % of 9.38 GiB experts, 10240 slots), staging 140 MiB in host memory, file ~/.inferzero/zero/models/Qwen4-35B-A3B-UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002-6b320f2f.experts",
   "ple": "inferzero: PLE table not warmed: 13.7 GiB of RAM free after the load less 0.5 planned (the RAM tier's part not filled yet 0.5, prompt checkpoints 0.0), 14.7 needed (the table and 4 for the system); its rows are read from the SSD as they are needed (ARC_PLE_WARM=1 warms it anyway)",
   "loaded": "loaded: 40 layers, n_embd 2048, vocab 248320 | GPU buffers 12.59 GiB | W8 just-in-time | chunk 2048 | ctx 4128 | load 20760 ms",
   "model_words": "model words: moe qsa flashnext mtp"
  },
  "weights_read": "weights read: 2568 MB per token, 123.9 GB/s (57 % of this GPU's measured 217 GB/s)",
  "wall_rc": [
   0,
   48
  ],
  "warm_mean_12": 965.4
 },
 "ladder-nt4": {
  "file": "run-ladder-nt4.log",
  "pp": [
   [
    4096,
    0,
    16953.7,
    241.6
   ],
   [
    4096,
    1,
    4443.4,
    921.8
   ],
   [
    4096,
    2,
    4487.5,
    912.8
   ]
  ],
  "tg": [
   [
    16,
    325.9,
    49.09
   ]
  ],
  "tg_steps": "tg steps: min 18.7, median 19.0, max 40.6 ms; first 8: 40.6 18.7 18.9 19.0 19.0 19.0 19.0 19.1",
  "first_step_note": null,
  "prof_total": 4197.0,
  "prof_rows": {
   "moe_gateup": "moe_gateup            1161.67 ms   27.7%  (640 launches)    33.469 MB a call     18.4 GB/s     8 %    5.13 TOPS XMX     3 %",
   "moe_down": "moe_down               543.13 ms   12.9%  (320 launches)    48.786 MB a call     28.7 GB/s    13 %    5.49 TOPS XMX     3 %",
   "decode_w8": "decode_w8                9.26 ms    0.2%  (284 launches)     6.312 MB a call    193.5 GB/s    89 %"
  },
  "load_lines": {
   "xtier": "inferzero: experts read from the SSD are also kept in RAM, up to 6.9 GiB (the experts the GPU's cache does not hold; ARC_XTIER_COMP=0: the ones read first)",
   "mem_limit": "inferzero: memory limit 14.63 GiB (GPU share 15.13 - 0.5 for the driver), model + buffers 3.46 GiB",
   "ram_tier": "inferzero: the RAM tier lowered from 6.9 to 0.5 GiB: the experts the GPU's cache does not hold (0.0 GiB) and room to pack them",
   "xhost": "inferzero: experts in the RAM tier read in place on their first use (ARC_XHOST=2): the tier holds every expert the GPU's cache does not; ARC_XHOST=0 turns it off",
   "cache_filled": "inferzero: cache filled from the SSD: 10.07 GB in 16.4 s",
   "gpu_mem": "GPU memory: allocated by the engine 12.59 GiB; RAM free 13.64 GiB",
   "expert_cache": "inferzero: expert cache 9.38 GiB (100 % of 9.38 GiB experts, 10240 slots), staging 140 MiB in host memory, file ~/.inferzero/zero/models/Qwen4-35B-A3B-UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002-6b320f2f.experts",
   "ple": "inferzero: PLE table not warmed: 13.6 GiB of RAM free after the load less 0.5 planned (the RAM tier's part not filled yet 0.5, prompt checkpoints 0.0), 14.7 needed (the table and 4 for the system); its rows are read from the SSD as they are needed (ARC_PLE_WARM=1 warms it anyway)",
   "loaded": "loaded: 40 layers, n_embd 2048, vocab 248320 | GPU buffers 12.59 GiB | W8 just-in-time | chunk 2048 | ctx 4128 | load 20672 ms",
   "model_words": "model words: moe qsa flashnext mtp"
  },
  "weights_read": "weights read: 2568 MB per token, 126.1 GB/s (58 % of this GPU's measured 218 GB/s)",
  "wall_rc": [
   0,
   53
  ],
  "warm_mean_12": 917.3
 },
 "ladder-nt8": {
  "file": "run-ladder-nt8.log",
  "pp": [
   [
    4096,
    0,
    27415.2,
    149.4
   ],
   [
    4096,
    1,
    5089.4,
    804.8
   ],
   [
    4096,
    2,
    5101.0,
    803.0
   ]
  ],
  "tg": [
   [
    16,
    325.4,
    49.17
   ]
  ],
  "tg_steps": "tg steps: min 18.7, median 19.0, max 40.5 ms; first 8: 40.5 18.7 18.8 19.0 18.9 19.0 19.0 19.1",
  "first_step_note": null,
  "prof_total": 4832.5,
  "prof_rows": {
   "moe_gateup": "moe_gateup            1618.06 ms   33.5%  (640 launches)    33.469 MB a call     13.2 GB/s     6 %    3.69 TOPS XMX     2 %",
   "moe_down": "moe_down               724.26 ms   15.0%  (320 launches)    48.786 MB a call     21.6 GB/s    10 %    4.12 TOPS XMX     3 %",
   "decode_w8": "decode_w8                9.22 ms    0.2%  (284 launches)     6.312 MB a call    194.5 GB/s    90 %"
  },
  "load_lines": {
   "xtier": "inferzero: experts read from the SSD are also kept in RAM, up to 6.9 GiB (the experts the GPU's cache does not hold; ARC_XTIER_COMP=0: the ones read first)",
   "mem_limit": "inferzero: memory limit 14.63 GiB (GPU share 15.13 - 0.5 for the driver), model + buffers 3.46 GiB",
   "ram_tier": "inferzero: the RAM tier lowered from 6.9 to 0.5 GiB: the experts the GPU's cache does not hold (0.0 GiB) and room to pack them",
   "xhost": "inferzero: experts in the RAM tier read in place on their first use (ARC_XHOST=2): the tier holds every expert the GPU's cache does not; ARC_XHOST=0 turns it off",
   "cache_filled": "inferzero: cache filled from the SSD: 10.07 GB in 16.4 s",
   "gpu_mem": "GPU memory: allocated by the engine 12.59 GiB; RAM free 13.74 GiB",
   "expert_cache": "inferzero: expert cache 9.38 GiB (100 % of 9.38 GiB experts, 10240 slots), staging 140 MiB in host memory, file ~/.inferzero/zero/models/Qwen4-35B-A3B-UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002-6b320f2f.experts",
   "ple": "inferzero: PLE table not warmed: 13.7 GiB of RAM free after the load less 0.5 planned (the RAM tier's part not filled yet 0.5, prompt checkpoints 0.0), 14.7 needed (the table and 4 for the system); its rows are read from the SSD as they are needed (ARC_PLE_WARM=1 warms it anyway)",
   "loaded": "loaded: 40 layers, n_embd 2048, vocab 248320 | GPU buffers 12.59 GiB | W8 just-in-time | chunk 2048 | ctx 4128 | load 20781 ms",
   "model_words": "model words: moe qsa flashnext mtp"
  },
  "weights_read": "weights read: 2568 MB per token, 126.3 GB/s (58 % of this GPU's measured 217 GB/s)",
  "wall_rc": [
   0,
   65
  ],
  "warm_mean_12": 803.9
 }
}