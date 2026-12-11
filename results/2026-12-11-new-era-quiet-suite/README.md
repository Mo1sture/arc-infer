# 2026-12-11 new-era QUIET-band baseline suite — TRUE-QUIET acquisition (two-tier re-baseline COMPLETION)

**Status: IN PROGRESS** (skeleton — record grows in small commits; pre-registration in §0).

**Mission**: complete the two-tier re-baseline the original new-era baseline lane
recommended (`results/2026-12-11-new-era-baseline/README.md` §5.4) by upgrading
dip-acquisition to a **TRUE-QUIET acquisition**: the user suspended the neighbor
KVM VMs (~05:2xZ) and committed ~8-10h quiet (to ~13:30-15:30Z); the idle floor is
now BELOW the 6.2s QUIET bar (parent probes 5.37/5.39/5.80 @ 05:33-05:35Z; the
F1-retry-r2 lane's arm probes 5.29-5.58s independently confirmed — verdict-grade
records exist: `results/fe-p2-design/IMPL-LOG.md` D14 + `RESULTS.md` §9, merged
PR #76/f4aa83f). This suite produces the **NEW-ERA QUIET BAND**: what the STOCK
stack does at true quiet — the reference every future verdict-grade measurement
anchors against (W0-class anchors, old-band comparisons, exit-bar math).

**Product shape (report, don't over-claim)**: the stamped QUIET-band table —
new-era operational bands + old-band validation deltas + the incumbent re-measure.
It FEEDS future verdicts (W0 anchor classes, exit-bar math, the F-EP2 reversal
question); it does not decide anything itself. If the old bands are confirmed /
refuted at true quiet, say so with the arithmetic. If acquisition never fires
cleanly: honest DEFER (rc=2) with the hunt evidence as the record.

---

## 0. PRE-REGISTRATION (D-numbered, committed BEFORE any data)

<!-- filled in §0-prereg commit below; rules locked before the hunt launches -->

---

## 1. Arm set (the old quiet-band anchor set — reproduced, not invented)

<!-- the EXACT arm list from the original baseline record + W0 control -->

## 2. Binary provenance (verified before first use)

<!-- stack stamp / sha vs records; no rebuild -->

## 3. Acquisition + hunt log

<!-- probe series, sibling/archgate stamps, acquisition outcome -->

## 4. Stamped arm table (the QUIET-band deliverable)

<!-- rate, probe pre/post, class, sibling/archgate stamps per arm -->

## 5. Old-band validation deltas

<!-- old quiet classes vs true-quiet re-measure, with arithmetic -->

## 6. tok/J table

<!-- 1 Hz sysfs energy{1,2}_input, pkg rail, tok/J = tokens/Δpkg_J -->

## 7. Host end-state + cleanup recipe

<!-- no orphaned procs, df, cleanup recipe -->

## 8. Raw evidence

<!-- evidence/ tree pointers -->