# engine_slice_ppl — PASS

- schema: 1.0
- host: ubuntuai  date_utc: 2026-12-08T17:34:02Z
- kernel: 7.0.0-44-generic
- llama.cpp: b12992-1-g0570c9701
- compute-runtime: 26.40.40196.15-1~26.04~ppa1

arm=cpu-reference-ngl0 bin=~/llama.cpp_mainline/build-sycl/bin/llama-perplexity ctx=512 batch=512 chunks=2 ngl=0 fa=off PPL=1.1028±0.02427

| check | status | detail |
|---|---|---|
| run | PASS | rc=0 wall=52.0s `{"wall_s": 52.0}` |
| ppl_parse | PASS | tokens_in_file=None chunks_parsed=2 `{"final_ppl": 1.1028, "final_unc": 0.02427, "chunks": {"1": 1.1029, "2": 1.1028}, "n_tokens": null}` |
| ppl_sanity | PASS | PPL 1.1028 within sanity bounds |
