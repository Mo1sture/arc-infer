#!/usr/bin/env bash
set -uo pipefail
V=/tmp/round2_sycldebug.log
U=/tmp/round3_ud_debug.log
echo "=== line-type census (VAL log, first-2-tokens normalized, top 15) ==="
sed -E 's/[0-9]+/N/g' "$V" | awk '{print $1, $2}' | sort | uniq -c | sort -rn | head -15
echo "=== output.weight op lines: VAL vs UD ==="
grep -m2 -F "src0='output.weight" "$V" || echo "(no VAL output.weight detail lines)"
grep -m2 -F "src0='output.weight" "$U" || echo "(no UD output.weight detail lines)"
echo "=== hc_up op lines: VAL vs UD ==="
grep -m2 -F "src0='blk.0.hc_ffn_up" "$V" || echo "(none)"
grep -m2 -F "src0='blk.0.hc_ffn_up" "$U" || echo "(none)"
echo "=== expert gate lines: VAL vs UD ==="
grep -m2 -F "src0='blk.0.ffn_gate_exps" "$V" || echo "(none)"
grep -m2 -F "src0='blk.0.ffn_gate_exps" "$U" || echo "(none)"
echo "=== kernel/path selection string counts ==="
for pat in fused esimd dmmv mmvq gemm xmx gather fallback generic library kernel; do
  printf "%-10s val=%s ud=%s\n" "$pat" "$(grep -ci "$pat" "$V")" "$(grep -ci "$pat" "$U")"
done
echo "=== uncapped full profiles ==="
sed 's/most_common(60)/most_common(400)/' /tmp/op_profile.py > /tmp/op_profile_full.py
python3 /tmp/op_profile_full.py "$V" 128 > /tmp/val_op_profile_full.txt 2>&1
python3 /tmp/op_profile_full.py "$U" 128 > /tmp/ud_op_profile_full.txt 2>&1
wc -l /tmp/val_op_profile_full.txt /tmp/ud_op_profile_full.txt
echo FORENSICS_DONE
