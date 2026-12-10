# engine_slice_ppl — PASS

- schema: 1.0
- host: ubuntuai  date_utc: 2026-12-10T19:28:04Z
- kernel: 7.0.0-48-generic
- llama.cpp: b12992-10-g848682f12
- compute-runtime: 26.40.40196.15-1~26.04~ppa1

arm=ud-reference-control bin=~/llama.cpp_stockpin/build-sycl/bin/llama-perplexity ctx=512 batch=512 chunks=2 ngl=0 fa=off PPL=1.1039±0.02462

| check | status | detail |
|---|---|---|
| run | PASS | rc=0 wall=42.3s `{"wall_s": 42.3}` |
| ppl_parse | PASS | tokens_in_file=None chunks_parsed=2 `{"final_ppl": 1.1039, "final_unc": 0.02462, "chunks": {"1": 1.1028, "2": 1.1039}, "n_tokens": null}` |
| ppl_sanity | PASS | PPL 1.1039 within sanity bounds |
