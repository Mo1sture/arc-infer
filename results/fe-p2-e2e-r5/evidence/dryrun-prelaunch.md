# r5 gate-parser dry-run (pre-launch, 2026-12-11 ~18:35Z) — REQUIRED before launch (host-ops rule: dry-run gate logic against real logs)

Method: the gate+flip block was extracted BYTE-IDENTICAL from the shipped
`scripts/fep2_e2e_r5.sh` (awk between the gate-check `python3 -` invocation
and its `PYEOF` heredoc end) and run against r4's COMMITTED raw arm logs
(`results/fe-p2-e2e-r4/evidence/host-tree/`), with the driver's own tg-extraction
chain (`grep -oE 'tg128[ ]*\|[ ]*[0-9]+\.?[0-9]*' | head -1` + leading-numeric
`grep -oE '[0-9]+\.?[0-9]*$'`) reproducing the driver's ctrl/treat/w0 sets.

## Input (extracted from r4 real logs — regex validated against the "± dev" tail)

- ctrl-*.log -> 40.01 42.86 43.37 (ctrl-1.log line: `| tg128 | 40.01 ± 2.62 |` — the ± tail is EXCLUDED by the leading-numeric second grep; the float()/awk breakage the host-ops rule warns about does not occur)
- treat-*.log -> 43.59 44.00 43.65
- w0-ctrl.log -> tg128 44.12 (the pp512 729.43 line does not match the tg128 grep)

## Output (shipped block, r4 data)

```
mean_control=42.08 controls=[40.01, 42.86, 43.37] drift=8.0% treat_mean=43.75 ratio=+4.0% window_class=QUIET => VERDICT-GRADE (gates: controls>=15 t/s, drift<=10%)
sensitivity ctrl-exclusion: drop-ctrl1:+1.47% drop-ctrl2:+4.93% drop-ctrl3:+5.58%
sensitivity treat-exclusion (diagnostic): drop-treat2:+3.66% drop-treat3:+4.08% drop-treat1:+4.15%
FLIP-GATE: ratio +3.96% >= +3.0% PASS; robust min-ctrl-exclusion +1.47% >= +3.0% FAIL; verdict-grade PASS; w0-anchor PASS => STAYS-OFF (~neutral/negative) (report-only; parent/user decides)
```

## Verification against r4's recorded verdict (D16 + PLAN 07:0xZ entry)

| quantity | dry-run | r4 record | match |
|---|---|---|---|
| mean_control | 42.08 | 42.08 | ✓ |
| drift | 8.0% | 7.98% ≤10% | ✓ (rounding) |
| treat_mean | 43.75 | 43.75 | ✓ |
| ratio | +4.0% (+3.96%) | +3.96% → +4.0% VERDICT-GRADE | ✓ exact |
| drop-ctrl-1 sensitivity | +1.47% | "+1.5% sans ctrl-1" | ✓ |
| w0 anchor | 44.12 ≥34.9 PASS | 44.12 top-healthy-class | ✓ |

**The flip gate correctly REJECTS r4's fragile positive on r4's own data**:
ratio +3.96% passes the ≥+3% threshold, but the one-at-a-time ctrl-exclusion
minimum (+1.47%, drop-ctrl-1 — the exact fragility mode that motivated the
re-run) fails the robustness leg => STAYS-OFF. This is the anti-fragility
intent operating as designed: r4's verdict would not earn a flip under the
r5 gate. r5's 5 control replicates (1/5 leverage per arm vs r4's 1/3) tighten
ctrl_mean and the exclusion test becomes a real discriminator between a
genuinely robust ≥+3% and a single-arm-carried one.

Dry-run PASSED — gate + sensitivity + flip logic validated against real logs
before launch. No parser changes needed after this run.
