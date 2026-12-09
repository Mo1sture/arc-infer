# engine_slice_compare — PASS

- schema: 1.0
- host: ubuntuai  date_utc: 2026-12-09T22:16:14Z
- kernel: 7.0.0-48-generic
- llama.cpp: b12992-7-g3f185857e
- compute-runtime: 26.40.40196.15-1~26.04~ppa1

PPL vs reference: a=~/arc-infer-fep1/ppl/ppl.json (1.1034) b=~/arc-infer-engine-slice/records/ppl_sycl.json (1.1030) rel=0.0004 tol=0.02 -> PASS

| check | status | detail |
|---|---|---|
| ppl_delta | PASS | PPL a=1.1034 b=1.1030 rel_delta=0.0004 tol=0.02 `{"ppl_a": 1.1034, "ppl_b": 1.103, "rel_delta": 0.00036, "tol": 0.02}` |
| per_chunk_delta | PASS | 2 shared chunks, worst rel delta 0.0004 at chunk 2 (tol 0.02) `{"worst_rel_delta": 0.00036, "worst_chunk": 2}` |
