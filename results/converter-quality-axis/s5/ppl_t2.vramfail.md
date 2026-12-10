# engine_slice_ppl — FAIL

- schema: 1.0
- host: ubuntuai  date_utc: 2026-12-10T18:31:48Z
- kernel: 7.0.0-48-generic
- llama.cpp: b12992-10-g848682f12
- compute-runtime: 26.40.40196.15-1~26.04~ppa1

arm=t2-iq2xxs-imatrix RUN-FAIL cmd=~/llama.cpp_stockpin/build-sycl/bin/llama-perplexity -m ~/models/converter/t2/split/Qwen4-35B-A3B-CONV-T2-IQ2_XXS-00001-of-00002.gguf -f ~/models/converter/ppl_sample.txt -c 512 -b 512 --chunks 2 --ppl-output-type 0 --no-warmup -ngl 0 -ot per_layer_token_embd=CPU -fa off

| check | status | detail |
|---|---|---|
| run | FAIL | llama-perplexity rc=1 wall=20.6s; tail: pute pp buffers
0.14.578.184 E cmn  common_init_: failed to create context with model '~/models/converter/t2/split/Qwen4-35B-A3B-CONV-T2-IQ2_XXS-00001-of-00002.gguf'
0.14.578.285 E cmn  common_init_: failed to create context with model '~/models/converter/t2/split/Qwen4-35B-A3B-CONV-T2-IQ2_XXS-00001-of-00002.gguf'
0.14.578.612 E llama_perplexity: failed to create context
 |
