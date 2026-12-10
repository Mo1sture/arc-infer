# campaign-allover dryrun/ — dry-run validation evidence (committed record)

The S2-style convention: the gate logic is proven on REAL committed log lines
BEFORE launch (a gate that misfires on a healthy reading burns a scarce quiet
window — fused_perf_ab.sh:52 / run_baseline discipline). Every file here is
regenerable off-host from the committed repo evidence.

## Files

| file | what it proves | regenerate |
|---|---|---|
| `SELFTEST.txt` | the parser's gate arithmetic reproduces THREE prior campaigns' RECORDED verdicts EXACTLY from their committed raw logs: fep1 e2e (mean_control=40.93 drift=2.9% ratio=+1.8% => VERDICT-GRADE, from `results/kernel-fep1/raw/e2e/`), w2e2e (A1=15.67 B=18.60 A2=16.48 delta=+15.71% drift=5.04% => VERDICT-GRADE, from `results/kernel-sparsefa-impl/raw/w2e2e/` — AND the new quiet-only rule correctly classifies that campaign's window DEGRADED 8.7–9.6 s → it would be DEFERRED under campaign-allover rules: the amendment re-stamp reason, machine-demonstrated), mtpdv e2e (leg1 +4.1% drift 5.3% / leg2 −4.4% drift 1.0% => VERDICT-GRADE + acceptance 0.55602 (134/241) / 0.62832 (142/226), from `results/kernel-mtpdv-impl/raw/wi5-e2e/`). Plus the parser-side gate-loop simulation on both fake probe sequences. | `python3 scripts/campaign_allover_parse.py --selftest --repo-root . --evidence-dir results/campaign-allover/dryrun` |
| `GATE_DRYRUN_LAUNCHER.txt` | the LAUNCHER's REAL window-gate loop (`GATE_DRYRUN=1` mode — no GPU, no arms) against the committed fake probe logs: the quiet sequence (which starts with a 6.8 s MARGINAL probe — the streak counter correctly resets on it) → WINDOW OPEN rc=0 after 2 consecutive quiet probes (the S0 pattern); the degraded sequence (real W2-amendment band values 8.7–11.9 s) → DEFERRED rc=2. An exhausted/invalid probe reading is treated as not-quiet (a failed probe never opens a window). | see the reproduce lines in the file header |
| `fake_probes_quiet.txt` / `fake_probes_degraded.txt` | the fake probe inputs (launcher probes format: one value per line) | — |
| `SYNTH_E2E.txt` | the full `--out` parse path on synthetic campaign dirs: quiet → verdict COMPLETE with all five legs VERDICT-GRADE + the correct decision band; degraded arm probes → verdict DEFERRED (never a degraded stamp); degraded GATE-loop probes preceding an otherwise-quiet campaign do NOT void it (the PRE_WINDOW exclusion — gate/campaign-pre/campaign-open probes precede the window). | the script is embedded in the file's method note (stdlib-only python) |

## Validation status

**4/4 selftest PASS + both launcher gate dry-runs fire correctly + synthetic
E2E both paths** — all off-host, 2026-12-10, at branch prep time (base
master `a963646`). The GPU child re-runs the launcher gate dry-run once at
T+0 (PROTOCOL.md §7 Phase 1, 30 s) as the pre-launch confirmation.
