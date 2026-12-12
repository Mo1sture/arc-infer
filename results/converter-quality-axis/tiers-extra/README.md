# Converter quality-axis EXTRA TIERS — per-tier PPL product-selection ladder

Status: **IN PROGRESS** (record grows in small commits; branch
`quality-axis/extra-tiers`, worktree `~/arc-infer-wt/quality-axis-tiers`;
host jobs under `~/models/converter/tiers-extra/` on gpu-host). CPU-only lane
(sibling lane `optime-discovery` owns the GPU — mesh stamps per the brief).

## Mandate

Steering option 3 (user-approved queue 2026-12-12): the quality-axis extra-tiers
lane, unblocked by #86 CLOSED-STRUCTURAL. #86/#87 established the IQ2-family
converter tier (T2R) at **+12.55% same-window PPL delta vs UD** (1.2424±0.04942 vs
1.1039±0.02467) and closed the imatrix-coverage question as STRUCTURAL at 80.12%
coverage. This lane extends the ladder UPWARD: convert the candidate higher-bit
expert classes from the HF source (SHARD-KEEP policy), gate them (gguf_validate +
dispatch-coverage vetting), and measure per-tier PPL with the same-window UD
control reproduction — the product-selection data (size vs quality vs VRAM fit).

Plan + decision rules: **TIER-PLAN.md** (pre-registered BEFORE any conversion,
per the mission clause (1)).

## The existing ladder (merged records — not touched, cited only)

| tier | expert class | bpw | part-1 | PPL (±unc) | Δ' vs UD | source |
|---|---|---|---|---|---|---|
| UD ref | IQ2_XXS/XS/S per-block mix (unsloth, direct BF16→IQ2, 93-chunk imatrix) | ~2.2 avg | 11.05 GiB | 1.1039±0.02467 | ref | converter-quality-axis/ (merged #86 control) |
| T2R (#86) | IQ2_XXS gate/up + IQ2_XS down + 80.12% imatrix + blk.40 Q2_K×3 override | ~2.1 | 10.26 GiB | 1.2424±0.04942 | **+12.55%** | converter-quality-axis/retry/ (merged) |
| tier-1 | Q2_K (no imatrix) | 2.625 | 12.05 GiB | 1.2379±0.04587 | +12.2% | converter-tier1/ (merged) |

## New tiers (this lane — see TIER-PLAN.md for the full pre-registration)

| tier | expert class | bpw | part-1 est | pair est | imatrix | dispatch (gate#2 rule) |
|---|---|---|---|---|---|---|
| **T3** | IQ3_S uniform | 3.4375 | ~15.0 GiB | ~25.7 GiB | bank reuse (exempt class) | FAST-VERIFIED |
| **T4** | Q3_K uniform | 3.4375 | ~15.0 GiB | ~25.7 GiB | bank reuse (exempt class) | UNMEASURED (gap row) |
| **T5** | Q4_K uniform | 4.5 | ~19.1 GiB | ~29.8 GiB | bank reuse (exempt class) | UNMEASURED (gap row) |
| T6 (optional) | IQ3_XXS uniform | 3.0625 | ~13.5 GiB | ~24.3 GiB | bank + t2fix blk.40 Q2_K×3 | FAST-VERIFIED |

## Results (fill per tier as stages complete)

### PPL table (same-window UD control per tier — #86 control pattern)

| tier | PPL | ±unc | chunk1 | chunk2 | spread | wall_s | UD control | Δ' |
|---|---|---|---|---|---|---|---|---|
| T3 IQ3_S | TBD | | | | | | 1.1039-class required | TBD |
| T4 Q3_K | TBD | | | | | | | TBD |
| T5 Q4_K | TBD | | | | | | | TBD |

### Product recommendation: TBD (D8 bands + Pareto rule in TIER-PLAN.md)

## Timeline (UTC, 2026-12-12)

| stage | start | end | wall | result |
|---|---|---|---|---|
| skeleton + plan pre-registration | 16:4x | | | TIER-PLAN.md committed BEFORE any conversion |
| lane start (levers L1/L2 + ple-quant) | | | | |
| T3 IQ3_S chain | | | | |
| T4 Q3_K chain | | | | |
| T5 Q4_K chain | | | | |
