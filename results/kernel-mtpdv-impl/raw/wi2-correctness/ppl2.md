# engine_slice_ppl — PASS

- schema: 1.0
- host: ubuntuai  date_utc: 2026-12-10T00:35:30Z
- kernel: 7.0.0-48-generic
- llama.cpp: b12992-10-g5177a5186
- compute-runtime: 26.40.40196.15-1~26.04~ppa1

arm=mtpdv-wi2-rerun-20261210T003530Z bin=~/llama.cpp_mainline/build-sycl/bin/llama-perplexity ctx=512 batch=512 chunks=2 ngl=99 fa=off PPL=1.1022±0.02405

| check | status | detail |
|---|---|---|
| run | PASS | rc=0 wall=27.2s `{"wall_s": 27.2}` |
| ppl_parse | PASS | tokens_in_file=None chunks_parsed=2 `{"final_ppl": 1.1022, "final_unc": 0.02405, "chunks": {"1": 1.1019, "2": 1.1022}, "n_tokens": null}` |
| ppl_sanity | PASS | PPL 1.1022 within sanity bounds |
