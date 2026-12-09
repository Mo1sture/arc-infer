# engine_slice_ppl — PASS

- schema: 1.0
- host: ubuntuai  date_utc: 2026-12-09T22:15:44Z
- kernel: 7.0.0-48-generic
- llama.cpp: b12992-7-g3f185857e
- compute-runtime: 26.40.40196.15-1~26.04~ppa1

arm=fep1-post-20261209T221543Z bin=~/llama.cpp_mainline/build-sycl/bin/llama-perplexity ctx=512 batch=512 chunks=2 ngl=99 fa=off PPL=1.1034±0.02451

| check | status | detail |
|---|---|---|
| run | PASS | rc=0 wall=30.3s `{"wall_s": 30.3}` |
| ppl_parse | PASS | tokens_in_file=None chunks_parsed=2 `{"final_ppl": 1.1034, "final_unc": 0.02451, "chunks": {"1": 1.1024, "2": 1.1034}, "n_tokens": null}` |
| ppl_sanity | PASS | PPL 1.1034 within sanity bounds |
