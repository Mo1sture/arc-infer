# engine_slice_ppl — FAIL

- schema: 1.0
- host: ubuntuai  date_utc: 2026-12-10T18:32:11Z
- kernel: 7.0.0-48-generic
- llama.cpp: b12992-10-g848682f12
- compute-runtime: 26.40.40196.15-1~26.04~ppa1

arm=ud-reference-control RUN-FAIL cmd=~/llama.cpp_stockpin/build-sycl/bin/llama-perplexity -m ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf -f ~/models/converter/ppl_sample.txt -c 512 -b 512 --chunks 2 --ppl-output-type 0 --no-warmup -ngl 0 -ot per_layer_token_embd=CPU -fa off

| check | status | detail |
|---|---|---|
| run | FAIL | llama-perplexity rc=1 wall=29.9s; tail: o initialize the context: failed to allocate compute pp buffers
0.19.033.321 E cmn  common_init_: failed to create context with model '~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'
0.19.033.498 E cmn  common_init_: failed to create context with model '~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'
0.19.037.891 E llama_perplexity: failed to create context
 |
