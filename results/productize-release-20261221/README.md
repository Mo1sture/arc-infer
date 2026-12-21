# results/productize-release-20261221/ — productize/release-cut lane record (Lane B)

STATUS: **COMPLETE 2026-12-21** (lane-close; the record grew in small commits
— this file is the lane's index + outcome summary).

Lane: `results/productize-release-20261221` (branch off origin/master 685b9ca;
docs/PLAN.md dispatch entry "2026-12-21 20:57Z ... LANE B (productize/
release-cut; HOST-FREE — Lane A owns the host this session)").

## Mission (the user-approved scope, decision 2026-12-21 ~20:55Z)

Cut the FIRST REAL RELEASE per the approved scope: release notes generated
from the verdict ledger; PACKAGING §8.2 stale-anchor ledger refresh; §7.4
PENDING-field reconciliation vs the LIVE release-stamp.txt; desk-side
packaging-recipe verification; OPERATOR.md final pass; version-tag PROPOSAL
(parent cuts it post-merge — the lane does NOT push the tag).

HOST-FREE constraint honored: the sibling t2-confirm lane owns the host this
session — NO host build/measure/GPU commands from this lane; every claim
below is verified against COMMITTED evidence in the repo.

## Deliverables (the approved scope)

1. **RELEASE-NOTES doc** — docs/RELEASE-NOTES-v0.1.0.md (generated from the
   verdict ledger; every number digit-matches its cited record).
2. **§8.2 ledger refresh** — docs/PACKAGING.md §8.2 updated to the stamped
   reference; the pre-T1 anchor (741.44±8.73 / 45.16±0.08) KEPT as stated
   lineage (old anchor -> the T1 XMX/GEMM lever -> the new ratified anchor;
   never launder).
3. **§7.4 reconciliation** — docs/PACKAGING.md §7.4 PENDING fields
   reconciled vs results/release-gate-t1sync-20261221/release-stamp.txt
   (the release identifier of record). Decision: SUPERSEDE-with-pointer
   (recorded, not silent — see the §7.4 banner + the PR body).
4. **Packaging-recipe verification** — the §1-§8 desk-side walk; the
   verification table committed at VERIFICATION.md (this directory); defects
   fixed docs-only or recorded + reported.
5. **OPERATOR.md final pass** — port-map reconciliation vs the deployed
   :8080 instance; knob-semantics citation check; the Gate B determinism
   finding carried; the stamped anchor in §4.1; the T2 status row in §5.
6. **Version-tag PROPOSAL** — v0.1.0 (rationale + exact parent-side
   commands recorded in the PR body + PLAN.md OUTCOME + §9-§10 of the
   release notes). 0 tags exist today (verified at dispatch); PACKAGING §7
   ratifies the stamp as the release identifier — the tag is a CONVENIENCE
   POINTER alongside it per the approved-scope wording.
7. **Post-merge parent-step list** — recorded in the PR body + the PLAN.md
   OUTCOME entry: merge -> cut+push the tag at the merge commit -> re-run
   scripts/censor_public.sh (§8.1 item 3) -> verify the public mirror ->
   action-log note.

## File ownership (parallel-lane safety)

This lane owns: docs/RELEASE-NOTES* (new), docs/OPERATOR.md,
docs/PACKAGING.md, results/productize-release-20261221/ (this directory),
+ the PLAN.md OUTCOME entry at EOF. NOT touched: results/t2-* (the sibling
t2-confirm lane owns those + the #126 addendum), host state.

## Anomalies / defects found (summary — details in VERIFICATION.md)

1. PACKAGING §2 lineage table missing the shipping-stack row (cfba3269f) —
   FIXED (additive row).
2. PACKAGING §3 "each series with a README provenance" false for the int2 +
   fp16m held-off series; the int2 patch lacks the format-patch mail header
   — FIXED (wording + §3.3 apply-mechanics exception) + RECORDED (artifact
   follow-up named: regenerate the int2 header from the engine tree when the
   host is next available; non-blocking — both knobs default-OFF, patch
   content committed).
3. PACKAGING §4 recipe vs the shipping build's recorded flags (the stamp's
   LIVE set adds SUPPORT_LEVEL_ZERO_API + OPENMP and sets tests/examples
   OFF) — FIXED (additive reconciliation note; the stamp's build_flags is
   authoritative for the shipped instance).
4. PACKAGING §6 trap list missing two operator-facing classes recorded since
   2026-12-17 (the redeploy exec-bit rc=126 class; the 16-token
   reasoning-budget smoke artifact) — FIXED (two additive rows, cited).
5. PACKAGING §7.4 PENDING fields stale vs the LIVE stamp — FIXED
   (supersede-with-pointer banner + the definitional decision recorded: the
   release identifier of record = release-stamp.txt; the decision is also in
   the PR body + the PLAN.md OUTCOME entry — never silent).
6. PACKAGING §8.2 stale "product anchor" — FIXED (the ledger refresh; the
   old anchor kept as stated lineage, never laundered).
7. OPERATOR.md §0.2 port map unreconciled with the DEPLOYED :8080 instance
   — FIXED (the reconciliation + the 8081 USER-DECISION/VERIFY item; policy
   never silently rewritten).
8. OPERATOR.md §4.1 carried the pre-T1 anchor as "the anchor" — FIXED (the
   stamped anchor of record + the old anchor kept as historical lineage).
9. OPERATOR.md §2 lacked the Gate B finding — FIXED (the bullet carried:
   identity class certified deterministic + the prompt-regime-dependent
   knife-edge caveat).
10. OPERATOR.md §5 lacked the T2 status — FIXED (row 13 status-tolerant +
    row 12 Gate B execution + §5.2 category (f)).
11. Form nuance recorded (no fix needed): the eval_harness self-check count
    appears as both 18/18 (the 2026-12-17 lane's child-reported count) and
    7/7 (the parent repro + the release stamp) — both PASS, the discrepancy
    was noted at the time; the release notes cite the stamp's 7/7.
12. The tok/J figure appears as 0.845 (the brief carry-forward form) and
    ~0.85 (the baseline record's form) — the same measurement; both forms
    attributed to both sources in the release notes §3.4 + §8.2.

No host commands were run (HOST-FREE honored); the sibling t2-confirm lane
owned the host this session. results/t2-* untouched (file ownership).