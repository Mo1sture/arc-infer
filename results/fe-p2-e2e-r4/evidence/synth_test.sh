#!/usr/bin/env bash
# dry-run test: band-check B-handling + 9-col CSV stamp parsing (D15 pre-launch)
D=~/.hermes/cache/scratch/r4-dryrun
mkdir -p "$D/synth"; cd "$D/synth" || exit 1
cat > arm_index.csv <<'EOF'
label,which,rc,ts,probe_pre,probe_post,wall_s,sibling,archgate
w0-ctrl,w0,0,2026-12-11T06:00:00Z,5.50,5.60,45,sibling=no/no,archgate=no/no
ctrl-1,ctrl,0,2026-12-11T06:01:00Z,5.55,5.65,50,sibling=no/no,archgate=no/no
treat-1,treat,0,2026-12-11T06:02:00Z,5.52,5.58,48,sibling=yes(123_bash_-c_cd)/no,archgate=no/no
ctrl-2,ctrl,0,2026-12-11T06:03:00Z,5.61,6.30,52,sibling=no/no,archgate=no/no
ctrl-2-b2,ctrl,0,2026-12-11T06:04:00Z,5.50,5.70,49,sibling=no/no,archgate=no/no
EOF
band_check() {
  awk -F, -v B="$1" 'NR>1 { lab=$1; if (lab ~ /-b2$/) { base=lab; sub(/-b2$/,"",base); final[base]=$6+0 } else if (!(lab in final)) final[lab]=$6+0 } END { for (l in final) if (final[l]+0 > B+0) printf "%s(%s) ", l, final[l] }' arm_index.csv
}
echo "test1: replaced-violator (ctrl-2 6.30 -> b2 5.70) — expect band OK (replacement applied, QUIET):"
bv=$(band_check 6.2); echo "  band_viol=[${bv:-OK}]"
echo "  replaced=[$(awk -F, 'NR>1 && $1 ~ /-b2$/ { sub(/-b2$/,"",$1); print $1 }' arm_index.csv)]  (expect ctrl-2)"
echo "  which_of_ctrl-2=[$(awk -F, -v L=ctrl-2 '$1==L {print $2}' arm_index.csv | head -1)]  (expect ctrl)"
echo "  post_of_ctrl-2=[$(awk -F, -v L=ctrl-2 '$1==L {print $6}' arm_index.csv | head -1)]  (expect 6.3)"
echo "  stamp-col-intact: col8 of treat-1=[$(awk -F, '$1=="treat-1" {print $8}' arm_index.csv)] col9=[$(awk -F, '$1=="treat-1" {print $9}' arm_index.csv)] (expect sibling=yes(123_bash_-c_cd)/no + archgate=no/no)"
sed -i 's/5\.70,49/6.30,49/' arm_index.csv
echo "test2: standing violator (b2 also 6.30) — expect ctrl-2(6.3) flagged:"
bv=$(band_check 6.2); echo "  band_viol=[${bv:-OK}]"
echo "test3: B-assignment proof — a QUIET row (5.60) must NOT flag at B=6.2 (if B were unset/0 it WOULD flag):"
grep -c . arm_index.csv > /dev/null
sed -i 's/6\.30,52/5.60,52/; s/6\.30,49/5.60,49/' arm_index.csv
bv=$(band_check 6.2); echo "  all-QUIET band_viol=[${bv:-OK}] (expect OK)"
