# results/t2-confirm-20261221/ — T2 CONFIRMATORY re-run lane: adjudicating
# the #126 pp512 REGRESSION flag on the preserved T1+T2 build

**Status**: IN PROGRESS (window pending).

**Mandate**: docs/PLAN.md decision-log entry "2026-12-21 20:57Z —
post-#126 user dispositions" (master 685b9ca). User decision (verbatim):
"Confirmatory re-run first — a lane on the preserved build (~/llama-t2-stack)
+ a fresh QUIET window: if the ~880 class reproduces it is a real stack
property (flag stands); if it collapses to ~1068 it was a regime artifact
(re-adjudicate NEUTRAL)".

**Question**: does the ~880 slow pp512 class from the #126 W-main window
(results/t2-stack-20261221/, PR #126, merged 8efaa3a — BIMODAL: m1 1068.52
vs m2/m3 884.48/873.75, cross-run rel-sd 20.67% = 4x the ±5% band basis,
underpowered-to-resolve) REPRODUCE on the preserved build under an
identical-protocol fresh QUIET window?

**Adjudication contract**: PRE-REGISTRATION.md §3 (committed 76c29ef,
pre-data): REGIME-ARTIFACT (median >= 1012.36) / REAL-STACK-PROPERTY (slow
class reproduces) / PERSISTS (mixed — underpowered status persists), with
the MIXED test taking precedence (disclosed machine-fixed reading).

This README grows as the lane lands: verdict + adjudication + anomalies
verbatim + the serving coordination record. See PRE-REGISTRATION.md for the
full contract and raw/run-20261221/ for the COMPLETE verdict-parser input
structure + the instruments (t2confirm-window.sh, parse-t2confirm.py —
adapted from the #126 committed set, disclosed deviations D1-D6 in
PRE-REGISTRATION.md §2).