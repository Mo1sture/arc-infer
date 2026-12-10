# engine_slice_ppl — PASS

- schema: 1.0
- host: ubuntuai  date_utc: 2026-12-10T19:27:24Z
- kernel: 7.0.0-48-generic
- llama.cpp: b12992-10-g848682f12
- compute-runtime: 26.40.40196.15-1~26.04~ppa1

arm=t2-iq2xxs-imatrix bin=~/llama.cpp_stockpin/build-sycl/bin/llama-perplexity ctx=512 batch=512 chunks=2 ngl=0 fa=off PPL=1.2448±0.04997

| check | status | detail |
|---|---|---|
| run | PASS | rc=0 wall=36.8s `{"wall_s": 36.8}` |
| ppl_parse | PASS | tokens_in_file=None chunks_parsed=2 `{"final_ppl": 1.2448, "final_unc": 0.04997, "chunks": {"1": 1.2048, "2": 1.2448}, "n_tokens": null}` |
| ppl_sanity | PASS | PPL 1.2448 within sanity bounds |
