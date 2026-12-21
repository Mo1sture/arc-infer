#!/bin/bash
D=$HOME/arc-infer-serving/prefill-tuning-20261221
cd $D
echo "=== MEGA START $(date -u +%FT%TZ) ==="
free -g | head -2; df -h /home | tail -1
echo "=== S0 battery (live baseline server, no restart) ==="
python3 probe.py S0 2>&1 | tee s0-battery.out
echo "=== driver S1-S3 ==="
bash driver.sh 2>&1 | tee driver.out
echo "=== MEGA END $(date -u +%FT%TZ) ==="
curl -s -m 4 http://127.0.0.1:8080/health; echo
