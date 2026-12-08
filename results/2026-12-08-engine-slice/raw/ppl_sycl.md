# engine_slice_ppl — PASS

- schema: 1.0
- host: ubuntuai  date_utc: 2026-12-08T17:30:22Z
- kernel: 7.0.0-44-generic
- llama.cpp: b12992-1-g0570c9701
- compute-runtime: 26.40.40196.15-1~26.04~ppa1

arm=sycl-ud-iq2_xxs bin=~/llama.cpp_mainline/build-sycl/bin/llama-perplexity ctx=512 batch=512 chunks=2 ngl=99 fa=off PPL=1.1030±0.02441

| check | status | detail |
|---|---|---|
| run | PASS | rc=0 wall=31.4s `{"wall_s": 31.4}` |
| ppl_parse | PASS | tokens_in_file=None chunks_parsed=2 `{"final_ppl": 1.103, "final_unc": 0.02441, "chunks": {"1": 1.1023, "2": 1.103}, "n_tokens": null}` |
| ppl_sanity | PASS | PPL 1.1030 within sanity bounds |
