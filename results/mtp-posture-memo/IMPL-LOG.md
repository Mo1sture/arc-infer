# IMPL-LOG — mtp-posture-memo lane (2026-12-11)

Host-free doc lane (lane 2 of the 2026-12-11 00:3xZ cap-raise dispatch).
Worktree `~/arc-infer-wt/mtp-memo`, branch `docs/mtp-posture-memo`
off master `04ed750`. Ownership: `results/mtp-posture-memo/**` ONLY — no
PLAN.md edit (parent appends the decision entry at merge).

## Steps (chronological)

1. **First read per dispatch**: docs/PLAN.md decision-log cap-raise entry
   ("2026-12-11 (00:3xZ) — SUBAGENT CAP raised 1 -> 2") — confirmed lane
   scoping (confirmatory; host-free; source set = campaign-allover legB1/B2,
   kernel-mtpdv −4.4% prior, SERVING.md §6.1).
2. **Source records read in full** (all merged at 04ed750):
   results/campaign-allover/README.md (+ PROTOCOL.md §3.2 + all three run
   dirs), results/kernel-mtpdv-impl/README.md (+ raw/wi5-e2e/, raw/
   wi2-correctness/), results/2026-12-09-quiet-campaign/README.md (+ all raw
   probe dirs), docs/SERVING.md §6/§6.1, results/mtp-draft-verify-design/
   README.md (§0-§6 targeted), results/2026-12-08-mtp-attribution/README.md,
   results/2026-12-08-engine-slice/README.md (+ docs/ENGINE-SLICE.md caveat
   2), docs/QUANT-CO-DESIGN.md §6-7, docs/PLAN.md decision log (ratification
   + determinism-contract + item-3 closure entries), results/morning-brief-
   2026-12-10.md.
3. **Cross-checks (RPi-local, zero host)** — every verdict-grade number
   recomputed from committed raw artifacts:
   - run-20261210T075500Z/verdict.json: legs re-averaged from arm values —
     legB1 -4.67% (record -4.7%), legB2 -11.50% (record -11.5%), legA1
     +8.67% (record +8.7%), all_on_mean 44.43, decision_class
     BELOW-50-60-CLASS, vd_output_preservation DIFFER/143 both passes — ALL
     agree; additivity chain verified exact.
   - raw/wi5-e2e/verdict.txt: leg1 +4.06% (record +4.1%), leg2 -4.38%
     (record -4.4%), acceptance 0.55602/0.62832, tok/J blocks read verbatim
     (1.605/1.600 vs 1.449/1.429 vs 1.615/1.626) — agree.
   - quiet-campaign raw: det.json statuses read directly (s3_rerun FAIL w/
     3/3 OK runs = DIVERGED; bisect run1 PASS sha 201b79a0 @16:18:31Z;
     bisect run2 FAIL; sliceparity FAIL; the 08:06 det.json = the invocation-
     bug HTTP-400 record, consistent w/ README §6.2); mtp.json acceptance
     0.78788=156/198 @47.35 t/s and 0.775=155/200 @47.14 t/s — agree.
   - Request-body stamps verified identical across both 12-10 campaigns
     (stack.txt both sides) → legB2-vs-prior comparability by construction.
   - 12-09 S3 prompt context verified: eval_harness mtp-sample default
     prompt "Count from one to forty, one number per line." (campaign
     invocations pass no --prompt) → the 0.775-0.788 acceptance population
     is prompt-stamped and NOT comparable to the 33-word-instruction
     population of the 12-10 legs (recorded as an era-mixing warning, E13).
4. **Discrepancies found and reported (README §5)**:
   - D-1 substantive: tok/J ordering inversion item-3 era (fused 1.60 >
     stock-MTP 1.44, "+10.6%") vs all-on era (fused 1.48 < stock-MTP
     1.53-1.59 < nomtp 1.67-1.85) — both stamped quiet MEASURED; estimator
     convention (whole-window mean, decode-bracketing deferred) noted;
     NOT silently picked; re-measure recorded as open (G-a).
   - D-2 provenance: dispatch context cited "2026-12-10-quiet-campaign";
     merged record is 2026-12-09-quiet-campaign (data used 12-10, record
     stamped 12-09); all brief-cited figures verified present.
   - D-3 framing: QUANT-CO-DESIGN §6-7 carry pre-revision MTP economics
     (12-07 collapse-era net-negative claim + 1.5-2.5× expectation) —
     era-stamped, superseded by attribution + item-3 measurements; flagged,
     not edited (ownership).
5. **In-flight sibling handling**: exactly ONE labeled one-line forward
   pointer (README O-2(c): "related hygiene in flight, results pending on
   branch fe-p2/impl-fep2a — not merged, not cited as verdict data"). No
   sibling measurement cited as data anywhere.
6. **Milestones**: commit 1 = README.md (the memo); commit 2 = this IMPL-LOG
   + PR open. Pushed to origin/docs/mtp-posture-memo at each. PR opened via
   Gitea API (curl; token read from ~/.config/gitea/token, header built by
   concatenation per repo convention). NOT merged — parent verifies + merges.

## Issues encountered

- None blocking. Note: the dispatch context's "results/2026-12-10-quiet-
  campaign/" path does not exist; resolved to the 12-09 record (D-2) —
  data content matched the brief's description exactly (S3 PASS + 0.788/
  0.775 @ 47 t/s + DIVERGED→§6.1).
- The 08:06Z quiet20261209r det.json is a FAIL record with HTTP-400 errors
  (the invocation bug) — verified it is NOT a determinism verdict (README
  §6.2/§6.5 carry the real verdicts via s3_rerun + bisect probes); cited
  accordingly.
