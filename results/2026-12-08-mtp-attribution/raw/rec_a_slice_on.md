# engine_slice_mtp_sample — PASS

- schema: 1.0
- host: ubuntuai  date_utc: 2026-12-08T19:56:17Z
- kernel: 7.0.0-44-generic
- llama.cpp: b12992-1-g0570c9701
- compute-runtime: 26.40.40196.15-1~26.04~ppa1

mtp sample vs http://127.0.0.1:8100

| check | status | detail |
|---|---|---|
| generation | PASS | predicted 256 tok in 7082 ms = 36.2 t/s `{"predicted_n": 256, "predicted_ms": 7081.6, "tps": 36.15, "wall_s": 7.4}` |
| acceptance | PASS | acceptance=0.655 (144/220), mean len=2.31 `{"acceptance": 0.65455, "accepted": 144, "generated": 220, "mean_len": 2.31}` |
