#!/bin/bash
set -x
cd ~/llama.cpp_mainline
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
OUT=~/kernel-lab/optime
rm -f $OUT/PROD2_DONE
./build-sycl/bin/llama-bench -m ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf -r 1 -ngl 99 -fa 1 -p 0 -n 128 > $OUT/UD_prod2.log 2>&1 &
BENCH=$!
while kill -0 $BENCH 2>/dev/null; do
    awk -v t=$(date +%s) "{print t, \"minflt=\"\$10, \"majflt=\"\$12, \"rss_pages=\"\$24}" /proc/$BENCH/stat 2>/dev/null
    sleep 1
done > $OUT/UD_prod2_majflt.txt 2>&1
wait $BENCH
echo "RC=$?"
touch $OUT/PROD2_DONE
