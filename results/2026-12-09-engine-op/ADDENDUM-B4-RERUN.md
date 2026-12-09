# B.iv addendum — quiet-window re-run attempt + gate-script fix (2026-12-09)

Companion to README.md (results/2026-12-09-engine-op/). Parent/coordinator record.

## What ran

Verdict-grade re-run attempt of B.iv (tg128 A-B-A of the fused router op,
GGML_ROUTER_FUSED 0/1) via scripts/fused_perf_ab.sh, UD-IQ2_XXS, on the B50
host, 2026-12-09T06:00:34Z-06:06:45Z. Stack stamp: pin b12992-6-gc0589dc8c
(patched tree, series 5/5), compute-runtime 26.40.40196.15-1~26.04~ppa1.

## Window state (stamped)

sha256-1GB probes: pre-campaign 11.09 s; per-arm 10.89-13.53 s -> CONTENDED
window (co-tenant guests still up at run time; quiet band is 5.5-6.2 s per
docs/HOST.md). Guests were taken down later the same night (user action).

## Data (kept; host: ~/arc-infer-campaign/fused_perf_quiet_20261209/)

| arm              | tg128 t/s |
|------------------|-----------|
| fused0-1 (ctrl)  | 7.59      |
| fused1-1 (fused) | 9.79      |
| fused0-2 (ctrl)  | 7.28      |

Same-window ratios: +29.0% / +34.5% vs each control, +31.7% vs mean control;
control-to-control drift -4.1% (effect/drift ~ 7.7x).

## Formal gate status: ABORTED (not verdict-grade)

The pre-registered gate (controls >= 15 t/s, drift <= 10%) fails on the
absolute-control condition (7.28-7.59 t/s). Per the record's own rule the
numbers are NOT verdict-grade and stay labelled that way. The ratio evidence
is nonetheless the THIRD convergent window (quiet prototype 1.52x; quiet
graph-env bench +10-15%; this contended A-B-A +29-34% with low drift) —
treated as corroboration, verdict remains PENDING.

## Verdict-grade run: campaign stage S2 (tonight)

quiet_campaign_20261209.sh stage S2 runs the same A-B-A with REPS=3 in the
expected-quiet window (post guest-down). Results land in
results/2026-12-09-quiet-campaign/ (parent record).

## Script fix (this PR)

scripts/fused_perf_ab.sh: (1) the gate-check regex "tg128[ ]+[0-9.]+" never
matched llama-bench's pipe format ("tg128 |          7.59") -> false MISSING
lines (observed in the 06:00Z run.log); replaced with a tolerant parse plus
machine-readable VERDICT-GRADE / NOT-VERDICT-GRADE output. (2) REPS made
configurable (default 3; was hardcoded -r 1). Fix deployed to the host
campaign copy before launch.

Stamps: repo edits + verification on the RPi (aarch64); data host = B50
guest above. Zero FILL markers. UNMEASURED: the verdict-grade fused ratio
(pending S2).

— parent (coordinator), 2026-12-09
