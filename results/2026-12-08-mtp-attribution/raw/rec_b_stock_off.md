# engine_slice_mtp_sample — PASS

- schema: 1.0
- host: ubuntuai  date_utc: 2026-12-08T19:57:57Z
- kernel: 7.0.0-44-generic
- llama.cpp: b12992-1-g0570c9701
- compute-runtime: 26.40.40196.15-1~26.04~ppa1

mtp sample vs http://127.0.0.1:8099

| check | status | detail |
|---|---|---|
| generation | PASS | predicted 256 tok in 8534 ms = 30.0 t/s `{"predicted_n": 256, "predicted_ms": 8533.6, "tps": 30.0, "wall_s": 8.8}` |
| acceptance | INFO | no --log given; acceptance not sampled |
