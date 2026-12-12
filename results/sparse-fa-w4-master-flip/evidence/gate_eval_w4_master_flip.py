import csv, sys
# POSITION-BASED parser: the instrument's sibling column is UNQUOTED and may
# contain comma-joined pids (header+1 fields on those rows — the schema quirk
# recorded at #89's parent verification). Front fields (arm..rc_client) are
# stable; the trailing 6 fields are stable regardless of sibling comma count:
#   [-7]=tokens_sha [-6]=fa_total [-5]=fa_ns1 [-4]=fa_ns2 [-3]=finite_uniq
#   [-2]=nkvmax_uniq [-1]=overflow_lines
rows = list(csv.reader(open(sys.argv[1])))
data = [r for r in rows[1:] if r]
by_arm = {r[0]: r for r in data}
fails = []
def gate(name, cond, detail):
    print(('PASS' if cond else 'FAIL') + ' ' + name + ': ' + detail)
    if not cond: fails.append(name)
def field(r, idx):
    return r[idx] if r and idx < len(r) else '?'
p0 = by_arm.get('P0_preflight')
gate('P0', p0 is not None and field(p0,8)=='0' and field(p0,9)=='0',
     f"rc_load={field(p0,8)} rc_client={field(p0,9)} (device health)")
z1 = by_arm.get('Z1_zerocfg32k')
gate('Z1-zero-config-fires',
     z1 is not None and int(field(z1,-6))>0 and int(field(z1,-4))>=100,
     f"fa_total={field(z1,-6)} fa_ns2={field(z1,-4)} (gate fa_total>0 AND fa_ns2>=100; sha={field(z1,-7)})")
z2 = by_arm.get('Z2_off32k')
gate('Z2-explicit-off-silent',
     z2 is not None and int(field(z2,-6))==0,
     f"fa_total={field(z2,-6)} (gate fa_total==0; sha={field(z2,-7)})")
verdict = 'ALL PASS' if not fails else 'FAIL: ' + ','.join(fails)
print('GATES: ' + verdict)
open(sys.argv[2], 'w').write(verdict + '\n')
sys.exit(0 if not fails else 3)
