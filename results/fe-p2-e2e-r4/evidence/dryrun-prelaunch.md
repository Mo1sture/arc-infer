# D15 addendum — pre-launch dry-run results + micro-deltas (committed with the driver, BEFORE any r4 data)

## Parser/gate dry-run vs r3 REAL data (host-ops rule: dry-run against real log lines BEFORE launch)

Corpus: r3's real arm logs (host ~/arc-infer-fep2/e2e-r3/*.log — all 9 incl. the
two -b2 re-runs) + r3's real arm_index.csv + window_class.txt (QUIET). The
gate block was extracted VERBATIM from scripts/fep2_e2e_r4.sh (lines 335-373)
and run against the r3 tree:

- **band check**: flagged exactly the 7 final arms r3 recorded —
  `treat-2(6.8) ctrl-3(6.85) treat-3(6.94) ctrl-2(7.48) w0-ctrl(6.96)
  ctrl-1(6.92) treat-1(7.12)` — with the -b2 REPLACEMENT applied correctly
  (w0-ctrl/ctrl-1 carry their re-run values 6.96/6.92, not the bases).
- **gate arithmetic**: `mean_control=28.64 controls=[28.56, 26.43, 30.92]
  drift=15.7% treat_mean=30.50 ratio=+6.5% window_class=QUIET =>
  NOT-VERDICT-GRADE (gates: controls>=15 t/s, drift<=10%)` — EXACT match to
  the r3 record (IMPL-LOG D12: "drift 15.7% > 10%", "treat_mean 30.50 vs
  ctrl_mean 28.64 = +6.5%"). tg_of leading-numeric extraction correct on the
  real `tg128 |         36.56` line format.

## Synthetic 9-col CSV tests (the D15 stamp columns)

- test1: replaced violator (ctrl-2 6.30 -> ctrl-2-b2 5.70) => band OK
  (replacement applied); `replaced=[ctrl-2]`; which/post parse intact;
  stamp col with `sibling=yes(123_bash_-c_cd)/no` does NOT break $1/$2/$6.
- test2: standing violator (b2 also 6.30) => `ctrl-2(6.3)` flagged => rc=3 path.
- test3: B-assignment proof — all-QUIET rows (5.50-5.70) do NOT flag at B=6.2
  (an unset/0 B would flag every arm; the merged driver's `-v B=` form is
  matched byte-identically in r4).

## Micro-deltas recorded (both in the script header; gates untouched)

1. archgate evidence separator `;` instead of D13's `,` (CSV-safe: the
   fresh_run_dirs evidence joins multiple run dirs — commas would split the
   stamp across CSV columns; D13 intent preserved, detection logic verbatim).
2. stack.txt: sha lines APPENDED to the config block (fixes the merged
   driver's truncate-wart where `> stack.txt` on the sha line discarded the
   config stamp) + lib shas + tree branch + knob policy + era/floor stamps
   (provenance lands in the evidence tree itself).
