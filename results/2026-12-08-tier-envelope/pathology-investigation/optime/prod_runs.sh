#!/bin/bash
set -x
cd ~/llama.cpp_mainline
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
OUT=~/kernel-lab/optime
rm -f $OUT/PROD_DONE
./build-sycl/bin/llama-bench -m ~/models/Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3.gguf -r 1 -ngl 99 -fa 1 -p 0 -n 128 > $OUT/VAL_prod.log 2>&1
echo "VAL_PROD_RC=$?"
./build-sycl/bin/llama-bench -m ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf -r 1 -ngl 99 -fa 1 -p 0 -n 128 > $OUT/UD_prod.log 2>&1
echo "UD_PROD_RC=$?"
touch $OUT/PROD_DONE
