# mtp-posture-memo — MTP serving-posture DATA MEMO (CONFIRMATORY)

**Lane**: lane 2 of the 2026-12-11 00:3xZ dispatch — the cap-raise entry in
`docs/PLAN.md` (decision log, "SUBAGENT CAP raised 1 -> 2") scoped this lane:
"MTP serving-posture data memo (confirmatory — posture user-ratified in the
16:1xZ interview): host-free doc lane (RPi-local only; all source data are
merged records ...)". **Mode**: HOST-FREE — no ssh to gpu-host, no builds,
no GPU touched (F-EP2-impl owns the host). Every number below is cited from a
MERGED master record (master `04ed750`) and cross-checked against the
committed raw evidence where one exists (§7).
**Ownership**: this lane owns ONLY `results/mtp-posture-memo/**`; `docs/PLAN.md`
is NOT edited here — the parent appends the decision-log entry at merge
(EOF-collision guard against the sibling F-EP2 lane).
**Branch/worktree**: `docs/mtp-posture-memo` @ `~/arc-infer-wt/mtp-memo`
(off master `04ed750`).
**Date**: 2026-12-11.

Status legend (house pattern, results/kernel-mtpdv-impl/): **MEASURED** =
tool-backed number with a committed evidence file · **DERIVED** = arithmetic
from MEASURED inputs · **RECORDED** = cited from a merged record ·
**UNMEASURED/DEFERRED** = marked as such, never papered over.

> **STATE: CONFIRMATORY RECORD (2026-12-11).** The MTP serving posture was
> user-ratified in the 2026-12-10 16:1xZ interview (decision #2 of five;
> verbatim in §1). This memo consolidates the MERGED measured record behind
> that posture — it makes NO new product decision. The data confirms BOTH
> halves: (a) **MTP-OFF by default** — verdict-grade serving-leg negatives on
> two independent builds/windows (legB1 -4.7% / legB2 -11.5% on the all-on
> build; leg2 -4.4% item-3 era) AND the determinism product contract
> (docs/SERVING.md §6.1 — MTP-off is the only stable cell; the bisect campaign
> was skipped BY USER DECISION, the contract IS the answer); (b) **MTP-on
> retained as opt-in latency mode** — measured envelope 47.1-47.3 t/s @
> 0.775-0.788 acceptance (12-09 quiet serving-dev samples), fused kernel =
> the production form when opted in. OPEN items are recorded in §4 (the
> negatives' protocol-specificity, the B>1 non-determinism class incl. one
> labeled in-flight pointer, the latency-mode semantics/UX questions, and
> measurement gaps); §5 reports the discrepancies found while citing (the
> tok/J ordering inversion D-1 is substantive). Every verdict-grade number in
> this memo comes from a MERGED, quiet-stamped record; report-only and
> historical-era rows are class-labeled and never mixed into verdicts.

---

## 0. Plain-English summary (user-facing)

The user ratified on 2026-12-10 (16:1xZ interview): **ship MTP OFF by default;
keep MTP ON as an opt-in latency mode.** This memo is the confirmatory data
record the ratification queued ("the queued posture memo becomes confirmatory"
— PLAN.md decision log).

**What the merged data confirms:** MTP speculation is a measured net NEGATIVE
on serving throughput in the recorded protocol, on two independent builds
(-4.4% then -11.5% vs no-MTP, both verdict-grade in quiet windows), and the
fusion kernel that was built to rescue it (-4.7% fusion prize on the all-on
build) does not survive the other landed levers. Separately, MTP-off is the
ONLY cell where greedy determinism stably holds (the 12-09 determinism
campaign + SERVING.md §6.1 contract) — so OFF-by-default is confirmed on both
throughput AND determinism grounds. The opt-in mode has a real measured
envelope (47.1-47.3 t/s at 0.775-0.788 acceptance in the 12-09 quiet window)
and a best production form (the fused draft-verify kernel, +4.1% over
stock-MTP in its era).

**What stays open:** the negatives are protocol-specific (one prompt class,
one length, single-stream); the B>1 verify path carries a known non-
determinism class (merged evidence + one in-flight sibling pointer, not cited
as verdict data); the latency mode's product surface (how it is exposed, what
it must disclose, what it defaults to) is unrecorded; and a few measurement
gaps exist — including a real cross-era tok/J ordering inversion (§5-D1) that
must be re-measured before the mode publishes any energy claim.

**Recommendation (§6): CONFIRM** — record the memo, keep the posture, no
data-driven reason to revisit; revisit triggers are listed, not decided.

---

## 1. The posture AS RATIFIED (verbatim, with provenance)

Source: `docs/PLAN.md` decision log, entry "**2026-12-10 (user interview) —
FIVE decision points RATIFIED** (clarify form, answers verbatim; context =
morning brief 72cae2c + 16:05Z addendum 82e8bba)" — decision point (2):

> "(2) **MTP posture: OFF by default** — throughput serving ships MTP-off
> (only determinism-stable cell, SERVING.md §6.1; composite legB
> −4.7%/−11.5% verdict-grade); MTP-on retained as opt-in latency mode
> (~47 t/s @ 0.78 acceptance); the queued posture memo becomes confirmatory."

Same entry, queue consequences: "MTP-posture memo records ratification."
The dispatch entry ("2026-12-11 (00:3xZ) — SUBAGENT CAP raised 1 -> 2")
re-states the lane as "confirmatory — posture user-ratified in the 16:1xZ
interview" and lists the source set: "campaign-allover legB1/B2,
kernel-mtpdv −4.4% prior, SERVING.md §6.1".

**Provenance chain** (all merged): the morning brief's recommendation #2
(`results/morning-brief-2026-12-10.md` §(d)2: "MTP-off as the
throughput-serving product posture (also the only determinism-stable cell,
SERVING.md §6.1). MTP-on remains the latency/acceptance-protocol option
(47+ t/s @ 0.78 acceptance) pending the posture memo") → the 16:1xZ user
interview ratification (above) → THIS memo = the queued confirmatory record.

**The two halves of the posture:**

| half | content | evidentiary basis (sections below) |
|---|---|---|
| H-1 | MTP-OFF = the default throughput-serving posture | §2.1 verdict-grade serving-leg negatives (two eras); §2.2 determinism contract (MTP-off = only stable cell) |
| H-2 | MTP-ON = opt-in latency mode (not deleted, not default) | §2.3 measured latency envelope (47.1-47.3 t/s @ 0.775-0.788); §2.4 fused kernel = production form when opted in; §2.5 tail-risk context |

---

## 2. Evidence table — every load-bearing number, cited + window-classed

Era discipline (docs/HOST.md + campaign-allover §2.4 era note): absolutes are
era-dependent; only same-window A/B ratios are verdict-grade. Window classes
used below: **QUIET/VERDICT-GRADE** (gate-passed, decision numbers) ·
**MARGINAL/DEGRADED — REPORT-ONLY** (deferred runs, never stamped as verdicts)
· **CONTENDED** (context rows only) · **HISTORICAL** (pre-recovery / collapse
eras; tail-risk data, not verdict data). Rows are never mixed across eras.

### 2.1 The verdict-grade serving-leg numbers (the posture's quantitative spine)

All rows: model UD-IQ2_XXS part-1 (sha `514843cfeff9b3d6`), serving request
body stamped on every arm: `prompt=<fixed 33-word instruction> n_predict=256
temperature=0 seed=1234 cache_prompt=false` (the attribution-body lesson);
server config `--jinja -ngl 99 --ctx-size 4096 -fa on` + f16 KV + `-np 1`
(+ `--spec-type draft-mtp --spec-draft-n-max 2` on MTP arms) —
results/campaign-allover/run-20261210T075500Z/stack.txt;
results/kernel-mtpdv-impl/raw/wi5-e2e/stack.txt (same body stamp — legB2
comparability to the -4.4% prior is BY CONSTRUCTION,
results/campaign-allover/PROTOCOL.md §3.2).

| # | quantity | value | build/era | window class + stamp | record citation | grade |
|---|---|---|---|---|---|---|
| E1 | Composite headline: stock → all-on (legA1) | 40.89 → 44.43 t/s tg128 = **+8.7%** (drift 3.0%) | all-on build `848682f12` (W2/W3/item-3/F-EP1) | QUIET — run-20261210T075500Z, 30/30 probes 5.29-5.70 s | results/campaign-allover/README.md §2.1/§2.3 + run-3 verdict.json `legs.legA1` | VERDICT-GRADE |
| E2 | Decision band | `all_on_mean_tg128 = 44.43` → **BELOW-50-60-CLASS (further kernel work needed)** | same | same | campaign-allover README §2.4 + verdict.json `decision_class` | VERDICT-GRADE (parser reports; user decided — exit-anchor KEEP CHASING per the 16:1xZ interview decision #1) |
| E3 | **legB1 — MTP_DV fusion prize on all-on** | **-4.7%** (ctrl mtpdv0 mean 39.25 → treat mtpdv1 mean 37.41; drift 0.1%; treat outside ctrl bracket; spread 0.7 pp; direction agree) | same | same | campaign-allover README §2.2/§2.3 + verdict.json `legs.legB1_mtpdv` | VERDICT-GRADE |
| E4 | **legB2 — MTP value on all-on (nomtp vs MTP-on+fused)** | **-11.5%** (ctrl nomtp mean 42.28 → treat 37.41; drift 1.8%; spread 1.0 pp) | same | same | campaign-allover README §2.3 + verdict.json `legs.legB2_mtp_value`; PROTOCOL.md §3.2 (protocol-specific — prior cited as comparison anchor) | VERDICT-GRADE |
| E5 | Additivity check (context: no hidden MTP interaction) | (1-0.023)×(1+0.113) = +8.7% = legA1 — **EXACT**; legA2 tree-delta+F-EP1 -2.3% flat; legA3 runtime knobs +11.3% carries the composite | same | same | campaign-allover README §2.3 | VERDICT-GRADE |
| E6 | **item-3 leg 1 — fusion prize, item-3-era build** | **+4.1%** (ctrl stock-MTP 37.10 → treat fused 38.60; drift 5.3%; pass ratios +6.5%/+1.7%; conservative read **+1.7..+4.1%**) | item-3-era build `5177a5186` (tree-pin b12992-10-g5177a5186; pre-router-fused/TOP_K_MASK levers) | QUIET — campaign 2026-12-10T00:19-00:32Z, probes 5.34-5.48 s | results/kernel-mtpdv-impl/README.md §7.1 + raw/wi5-e2e/verdict.txt | VERDICT-GRADE |
| E7 | **item-3 leg 2 — MTP value, item-3-era build** | **-4.4%** (ctrl nomtp 40.37 → treat fused 38.60; drift 1.0%; pass ratios -4.2%/-4.5%) | same | same | kernel-mtpdv-impl README §7.1/§7.2 + raw/wi5-e2e/verdict.txt | VERDICT-GRADE; protocol-specific (the "−4.4% prior" the all-on campaign re-asked) |
| E8 | Report-only corroboration (NEVER mixed into verdicts) | run-1 MARGINAL: legB1 -5.4% / legB2 -12.7%; run-2 DEGRADED: legB1 -4.4% / legB2 -8.2% — all three runs negative on both legs | all-on build | MARGINAL (two probe flickers 6.21/6.13 s) / DEGRADED (6.95/9.59 s blips + drift 10.7-15.9%) — both DEFERRED, committed as valid records | campaign-allover README §4/§5 (cross-run consistency table) | REPORT-ONLY (deferred) |

The record's own verdict-grade reading (campaign-allover README §2.4, quoted):
"with legB1 −4.7% AND legB2 −11.5% verdict-grade on the composite build,
**MTP is a net negative in this protocol on all-on** — the fusion no longer
pays for itself once router-fused + TOP_K_MASK are on (the +4.1% fusion prior
was measured WITHOUT those levers), and the MTP-vs-no-MTP gap widened from the
−4.4% prior to −11.5%."

### 2.2 The determinism contract (the OFF-by-default half's second pillar)

Contract of record (docs/SERVING.md §6.1, quoted): "Bit-exact greedy serving
**with MTP-on is currently UNAVAILABLE** ... **Product contract until then:
determinism-sensitive serving = MTP-OFF (the only stable cell per record
§6.7); MTP-on = best-effort** — healthy-mode acceptance 0.775-0.788 @ 47 t/s
serving decode, and the sampling-pin / warmup-lead / tail-risk policies above
govern MTP-on posture; pinning sampling cannot make MTP-on bit-exact. MTP-off
keeps the greedy-determinism contract recorded in ENGINE-SLICE (caveat 2)."
The per-patch bisect campaign was **DEFERRED/SKIPPED by user decision
2026-12-09** (SERVING.md §6.1; PLAN.md "user decisions: determinism
product-answer = contract" entry) — the contract IS the answer, not a
placeholder; revisit stays cheap (stock worktree + warm ccache on host).

Determinism matrix (results/2026-12-09-quiet-campaign/README.md §6.5, with
the raw det.json statuses verified at commit time):

| config | window | MTP | result | source |
|---|---|---|---|---|
| slice-parity | QUIET 12-08 | on | **PASS** (3×64 identical, sha e64d672f…) | results/2026-12-08-engine-slice/README.md |
| slice config, MTP-off isolation | CONTENDED 12-09 | off | diverged both graph arms | engine-op §A (context row) |
| serving-dev (graphs-on) | CONTENDED 12-09 | on | diverged (token-10 class) | engine-op §A.i; docs/ENGINE-SLICE.md caveat 2 |
| **serving-dev (graphs-on)** | **QUIET 12-09** | **on** | **DIVERGED 3/3 distinct** | quiet-campaign §6.5 + raw/s3_rerun_20261209 det.json (FAIL @ 08:17:05Z) |
| **slice-parity** | **QUIET 12-09** | **on** | **DIVERGED 3/3 distinct** | quiet-campaign §6.6 (bisect step 1 — config bundle RULED OUT) + raw/bisect_sliceparity det.json |
| **stock 0570c9701 + slice-parity** | **QUIET 12-09** | **on** | **PASS run1 3/3 identical (sha 201b79a0… @16:18:31Z) / DIVERGED run2 — INTERMITTENT** | quiet-campaign §6.7 (bisect step 2 + confirm) + raw/bisect_build_axis_20261209_run1 (PASS) / …_20261209 (FAIL) |
| slice | QUIET 12-08 | off | **PASS** — the only stable cell | 12-08 isolation (cited via §6.5 matrix + §6.7 product answer) |

Product answer of record (quiet-campaign §6.7, quoted): "treat MTP-on greedy
determinism as BEST-EFFORT on this stack; determinism-sensitive consumers
(replay, A/B replay gates) go **MTP-off** — the 12-08 MTP-off isolation PASS
remains the only stable PASS cell in the matrix." Root-cause class: fp/race,
**UNLOCATED** (stock PASS-then-DIVERGE ten minutes apart under the identical
protocol/window class; prior-state confounder noted unmeasured, §6.7).

V-D output-preservation (fused MTP-on greedy == MTP-off greedy?) — measured,
both campaigns, either-way recording per the design's honesty contract:

| campaign | result | citation |
|---|---|---|
| item-3 E2E (2026-12-10T00:19Z, QUIET) | **DIFFER** — first divergence char 143, both passes, different lengths (1135 vs 1261 chars); interpretation: batched-verify fp association is NOT bitwise to B=1 decode — "the same sensitivity ANY batched speculative-decoding implementation has"; the design's V-D hypothesis ("speculation is output-preserving at greedy") is **FALSE at the bitwise level** for batched verify on this stack | kernel-mtpdv-impl README §7.1 |
| all-on run-3 (2026-12-10T07:55Z, QUIET) | **DIFFER** both passes, first divergence char 143 | campaign-allover README §2.2 + verdict.json `vd_output_preservation` |

MTP-off contract gate held: S3 PPL spot-check **1.1022 vs recorded ref
1.1030, rel-delta 7.3e-4 ≤ 0.02 PASS** (the fused path does not fire on PPL
shapes; engine output does not move) — kernel-mtpdv-impl README §5.3.
Per-arm bounded-gen determinism held in both 12-10 campaigns (acceptance
bitwise-identical across mirrored arms — campaign-allover §2.2; item-3 §7.1)
— the V-D divergence is CROSS-path (MTP-on vs MTP-off), not run-to-run.

### 2.3 The latency-mode value envelope (the opt-in half's support)

| # | quantity | value | build/era | window class + stamp | record citation | grade |
|---|---|---|---|---|---|---|
| E9 | Serving MTP decode rate + acceptance (sample 1) | **47.3 t/s @ acceptance 0.788** (156/198), mean len 2.58; 256 tok in 5407 ms | serving-dev profile, patched pin b12992-6-gc0589dc8c, kernel 7.0.0-48; harness-default prompt "Count from one to forty, one number per line." (scripts/eval_harness.py mtp-sample default), temp0/seed1234/cache_prompt=false | QUIET 12-09 — probes 5.22-5.37 s; stamp 08:06:30Z | quiet-campaign README §6.2 + raw/quiet20261209r/out/serving/mtp.json | MEASURED (single sample; "top of the healthy band" per the record) |
| E10 | Same, independent re-sample (sample 2) | **47.1 t/s @ acceptance 0.775** (155/200), mean len 2.55 | same profile/prompt | QUIET 12-09 — probe 5.27 s; stamp 08:16-08:17Z | quiet-campaign README §6.5 + raw/s3_rerun_20261209/out/serving/mtp.json | MEASURED (second agreeing sample — the ratified "~47 t/s @ 0.78" is this pair) |
| E11 | Healthy-mode acceptance band (attribution era) | **0.52-0.80** across 9/9 healthy runs; **+18-52%** over controls; rising within-session trend 35.8→45.5 (warmup lead, UNVERIFIED) | stock pin 0570c9701, kernel 7.0.0-44 | QUIET 12-08 — probes 5.45-6.20 s | results/2026-12-08-mtp-attribution/README.md (E1-E3 + combined table) | MEASURED (era-stamped) |
| E12 | Same-window net-positive demonstration (12-08) | MTP-on 39.6/36.9 t/s vs control 30.1/31.1 = **+23-31%**, acceptance 0.655 (144/220) both samples | slice config, stock pin | QUIET 12-08 17:15-17:27Z | results/2026-12-08-engine-slice/README.md | MEASURED (era-stamped) |
| E13 | Acceptance on the verdict-grade 12-10 legs | item-3 build: stock-MTP 0.55602 (134/241), fused 0.62832 (142/226); all-on build: mtpdv1 0.58298 (137/235), mtpdv0 0.56485 (135/239) — identical across mirrored passes per arm | item-3 / all-on builds | QUIET 12-10 (both campaigns) | kernel-mtpdv-impl raw/wi5-e2e/verdict.txt; campaign-allover README §2.2 + verdict.json arms | MEASURED |

**Era-mixing warning (recorded, not a flaw):** acceptance is prompt- AND
build-dependent — the attribution record's methodology lesson (E2: "sampling
params DO change the economics — record them with every MTP measurement";
request body = stamped experimental variable). E9/E10 (0.775-0.788) ran the
harness-default "Count from one to forty" prompt on the 12-09 serving-dev
build; E13's 0.556-0.628 ran the fixed 33-word instruction on the 12-10
builds. The two acceptance populations are NOT comparable and are never mixed
in this memo. probe4's 0.516 (48/93, 48-tok gen) is a third context
(kernel-mtpdv-impl §4.4). The ratified wording "~47 t/s @ 0.78 acceptance"
cites the E9/E10 pair specifically.

### 2.4 Kernel-form evidence (what MTP-on ships with when opted in)

| # | quantity | value | era | window class | record citation | grade |
|---|---|---|---|---|---|---|
| E14 | Fusion prize vs stock-MTP (t/s) | +4.1% (conservative read +1.7..+4.1%), direction-robust 4/4 separation | item-3 era | QUIET 12-10T00:19Z | kernel-mtpdv-impl §7.1/§7.2 + wi5 verdict.txt | VERDICT-GRADE |
| E15 | tok/J (pkg rail), item-3 era | fused **1.605/1.600** vs stock-MTP **1.449/1.429** (**+10.6%**) vs nomtp 1.615/1.626 — "the fused kernel makes MTP energy-NEUTRAL vs no-MTP (1.60 ≈ 1.62), where stock-MTP was energy-EXPENSIVE (1.44)" | item-3 era | QUIET 12-10T00:19Z | kernel-mtpdv-impl §7.1 + wi5 verdict.txt tok/J block | MEASURED — **see §5-D1: the ordering does NOT reproduce on the all-on era** |
| E16 | tok/J (pkg rail), all-on era | mtpdv1 (fused) **1.485/1.481** vs mtpdv0 (stock-MTP) **1.585/1.529** vs nomtp **1.846/1.665** — fused BELOW both | all-on build | QUIET run-20261210T075500Z | campaign-allover README §2.2 + verdict.json `tokJ` | MEASURED — the inverted ordering (D-1) |
| E17 | Realized router overlap (the go/no-go number) | **1.430x** (probe4, B=2, pairs 102784/distinct 71855) and **1.446x** (campaign ovl arm, B=2/3 mix, 1320 counter lines) — the [1×, B×] bracket resolves to ~1.43-1.45x; **4.73×/token is the full-overlap CEILING, not the expectation** (value-model correction confirmed by measurement) | item-3 era | QUIET | kernel-mtpdv-impl §4.4/§7.1/§7.2; design record §3.3 (results/mtp-draft-verify-design/README.md) | MEASURED |
| E18 | Kernel correctness (MTP-on production form) | G6 fused-vs-stock **400/400 PASS** (worst NMSE 3.507e-05/3.434e-05 ≤ 5e-4, both ids layouts); S2 TBO STATUS-IDENTICAL; S3 PPL PASS (E2E §2.2 above); probe4 production flow: **210 SELECT lines, server ALIVE** through a full 96-tok MTP-on gen (B=1 MMVQ + fused B>1 interleave clean); lab gate 1200/1200 | item-3 era | — (correctness gates) | kernel-mtpdv-impl §3/§5.3/§4.4 | MEASURED |
| E19 | Strict G1 op-level gate (NMSE ≤ 1e-8 fused-vs-B=1-MMVQ) | **NOT completed a full clean run** — harness-flow device-lost (position varies with timing; traced to the harness's interleaved B=1 reference flow, NOT production); component evidence stands (fused-vs-CPU 6.2-6.6e-05/token via --diag, matching the F-EP1 8e-5 precedent; G6 equivalence; G2/G3/G4 semantics via the lab gate; probe4 production flow) | item-3 era | — | kernel-mtpdv-impl §5.2 item 5 / §5.3 | RECORDED honestly (gate open — O-4 G-b) |

### 2.5 Tail-risk context (bimodality — what the latency mode inherits)

| # | fact | value | era | class | citation |
|---|---|---|---|---|---|
| E20 | Stock MTP is **bimodal** | 9/9 healthy runs (+18-52% over controls, acceptance 0.52-0.80) vs **2 historical collapses (~0.4×)**: 12-07 probe 12.7 vs 28.8 t/s @ acceptance 0.624 (HISTORICAL — 12-07 baseline era; the host-state pathology era per docs/QUANT-CO-DESIGN.md Provenance) and 12-08 15:44Z 13.6 vs 33.8 (QUIET window — "15:44Z was quiet too — and collapsed", attribution E1 reading) | 12-07/12-08 | tail-risk data, NOT verdict data | results/2026-12-08-mtp-attribution/README.md (verdict + combined evidence table) |
| E21 | Collapse common factor | GPU-state-anomaly context ONLY (post-unbind/bind wedge recovery; post-7.5h-idle); config/window/sampling/fresh-first-gen all ruled out (E1-E3); mechanism **UNVERIFIED** (leading suspect: draft-path weights/buffers evicted or re-streamed after idle/reset) | 12-08 | — | attribution record (verdict) |
| E22 | Claim-retirement wording | "'stock MTP is net-negative' → **'stock MTP is bimodal: healthy when GPU context is warm (9/9 today), collapse mode tied to idle/reset context (2 historical observations, mechanism unverified).'**" | 12-08 | — | attribution §Implications 3 |
| E23 | Serving stopgap policies (BUILT) | sampling pins temp0/seed1234 (ERROR rule for MTP-on profiles); request-body stamping (WARN); throwaway warmup `mtp_lead` 32 tok (mechanism BUILT, **efficacy UNVERIFIED** — E3's rising trend is a lead, not a fix); tail-risk note in request_policy; collapse-repro protocol DESIGNED (monitored-window-only, deliberately not automated) | — | — | docs/SERVING.md §6 policy table |
| E24 | Fused-path collapse-immunity | **DESIGN INTENT + verification plan, NOT fact** (engine-controlled draft path would be collapse-immune — attribution §Implications 2; design record §5 carries the pre-registered V-C plan). The landed fused kernel is dispatch-level; the engine-controlled draft path (WI-3 (a)/(d)) was DEFERRED with rationale | item-3 era | — | results/mtp-draft-verify-design/README.md §5; kernel-mtpdv-impl §6 |

### 2.6 Headroom context (design-era expectations vs the measured outcome)

docs/QUANT-CO-DESIGN.md §6-7 carries the PRE-revision MTP economics framing:
§6 "MTP speculation is net-negative on stock (12.7 vs 28.8 t/s despite 62.4%
acceptance ...)" (the 12-07 collapse-era observation — superseded by the
12-08 attribution bimodality verdict, E20/E22) and §7 "MTP done right: ...
a fused draft-verify turns speculation positive → effective multiplier ...
(order 1.5-2.5×, acceptance-dependent)" (a design-era expectation). The
merged measurement revised both: the fused kernel delivers +4.1% over
stock-MTP and +10.6% tok/J in its era (E14/E15) but **MTP remains net-negative
vs no-MTP on t/s even fused** (E7/E4) — the 1.5-2.5× expectation is NOT
borne out on this box in the recorded protocol. Neither doc is "wrong" for
its stamp date (both are era-stamped documents); the confirmation record
notes them so a reader quoting current MTP economics from §6-7 is quoting
pre-revision framing (see §5-D3). The headroom context itself stands as
modeled, not measured: ~124 t/s roofline-class = 3.7× (QUANT-CO-DESIGN §7,
"NOT a measured build — a modeled ceiling").

---

## 3. What the data CONFIRMS (for OFF-by-default + opt-in-latency-mode)

- **C-1 — OFF-by-default is confirmed on throughput grounds.** MTP-on is a
  measured net NEGATIVE on serving t/s in the recorded protocol, on TWO
  independent builds and windows, both verdict-grade + quiet-stamped: -4.4%
  vs no-MTP (item-3 era, E7) widening to -11.5% on the all-on build (E4);
  the fusion prize itself inverted +4.1% → -4.7% once router-fused +
  TOP_K_MASK landed (E6 vs E3 — the record's own reading: the fusion no
  longer pays for itself, campaign-allover §2.4). Direction is robust across
  ALL THREE composite-campaign runs, including the two deferred report-only
  runs (legB2: -12.7% MARGINAL / -8.2% DEGRADED — E8). No merged record
  shows a positive legB2 cell on any build.
- **C-2 — OFF-by-default is independently confirmed on determinism grounds.**
  MTP-off is the ONLY stable determinism cell (the 12-08 isolation PASS; the
  full matrix §2.2: patched tree diverges 3/3 in BOTH configs quiet, stock
  pin INTERMITTENT — PASS then DIVERGE ten minutes apart). SERVING.md §6.1
  is the product contract of record and the bisect campaign was skipped BY
  USER DECISION — the contract IS the answer (the ratification's own words:
  "only determinism-stable cell"). The two pillars are independent: even a
  future workload where MTP-on won on t/s would still carry the
  best-effort-determinism disclosure.
- **C-3 — The ratification wording is faithful to the record.** Every number
  in the decision-log entry exists, is stamped, and is merged: legB
  "-4.7%/-11.5% verdict-grade" = E3/E4 (recomputed from verdict.json arm
  values at recorded precision — §7); "only determinism-stable cell,
  SERVING.md §6.1" = §2.2; "~47 t/s @ 0.78 acceptance" = the E9/E10 pair
  (47.1-47.3 t/s @ 0.775-0.788). No load-bearing claim in the posture
  statement lacks a merged source.
- **C-4 — The opt-in latency mode has a measured envelope and a production
  form.** 47.1-47.3 t/s @ 0.775-0.788 acceptance (E9/E10, two agreeing
  quiet-window samples), MTP-on decode at bench-class rates (S4 arms 42-43
  t/s, quiet-campaign §6.3 — context row), and the fused draft-verify kernel
  is the right production form WHEN opted in: it dominates stock-MTP on t/s
  direction-robustly in its era (E14, 4/4 separation) with the overlap
  bracket resolved honestly (E17: realized ~1.43-1.45x, ceiling 4.73× is the
  full-overlap end). The mode's economics caveat: the tok/J ordering is
  era-dependent and currently INVERTED between the two eras (E15 vs E16 —
  §5-D1); no energy claim should ship until the re-measure in O-4 G-a lands.
- **C-5 — The posture is coherent with the composite decision band.** The
  all-on build stands at 44.43 t/s = BELOW-50-60-CLASS (E2) and the exit
  path is further kernel work (F-EP2-class) + batch-serving (campaign-
  allover §2.4's own reading); nothing in the merged record suggests MTP-on
  moves the band — the legB data was measured ON the composite build and is
  negative there. The posture does not compete with the forward path; it
  declines a measured net-negative for the default serving configuration.
- **C-6 — (with caveat) The energy story confirms only weakly.** In the
  item-3 era the fused kernel made MTP energy-neutral vs no-MTP (1.60 ≈ 1.62
  tok/J, E15); in the all-on era the MTP-on path is energy-expensive vs
  no-MTP (1.48 vs 1.67-1.85, E16). Neither era supports an energy ADVANTAGE
  for MTP-on; the confirmation is "not energy-positive in either era", with
  the inversion unresolved (§5-D1).

---

## 4. What remains OPEN (recorded, not decided)

- **O-1 — Protocol-specificity of the negatives.** Both verdict-grade
  negatives (-4.4% E7, -11.5% E4) are measured on ONE protocol class:
  bounded gen, fixed 33-word instruction prompt, n_predict=256, temp0/
  seed1234/cache_prompt=false, single stream (`-np 1`), ctx 4096, UD-IQ2_XXS
  part-1, one model (the body stamp — E-table preamble). legB2-vs-prior
  comparability is by construction (byte-identical body, PROTOCOL.md §3.2),
  but the protocol itself is narrow: no other prompt families, lengths, or
  batch/concurrent regimes were measured on the all-on build; and the
  latency-mode envelope (E9/E10) ran a DIFFERENT prompt (harness default) —
  the two halves of the posture rest on different request contexts (recorded
  per the attribution methodology lesson, not a flaw — but the mode's
  economics should be re-stamped under the product's actual workload before
  any SLO is published). The "−4.4% prior" is stamped protocol-specific in
  the records themselves (morning-brief #56 entry; PROTOCOL.md §3.2).
- **O-2 — The B>1 non-determinism class (multi-source).**
  (a) MERGED: V-D DIFFER in both 12-10 campaigns = the fp-association class
  — batched verify is not bitwise to B=1 decode, "the same sensitivity ANY
  batched speculative-decoding implementation has" (E-table §2.2; item-3
  §7.1). MTP-on is not bitwise; the MTP-off contract holds.
  (b) MERGED: the quiet-campaign matrix (§2.2) — patched tree diverges 3/3
  in both configs; stock INTERMITTENT; root cause fp/race class UNLOCATED;
  per-patch bisect SKIPPED by user decision (revisit cheap: stock worktree
  + warm ccache; needs n≥2-3 repeated gated probes per build state — single
  probes cannot separate a probability shift from the lottery §6.7 exposed).
  (c) IN FLIGHT (one-line forward pointer — NOT verdict data): related
  hygiene in flight, results pending on branch fe-p2/impl-fep2a — not
  merged, not cited as verdict data.
  Consequence for the posture: the latency mode must advertise best-effort
  determinism (§6.1) until (a-c) reclassify the class — no contract flip is
  data-ready today.
- **O-3 — Opt-in latency-mode semantics/UX are UNDEFINED.** The posture
  ratified the MODE; the product surface is unrecorded in any merged record:
  (i) exposure surface — env knob (`GGML_SYCL_MTP_DV`), server spec flags
  (`--spec-type draft-mtp --spec-draft-n-max 2`), or a serving profile;
  (ii) default draft params inside the mode (the measured arms used n_max=2;
  the attribution record shows request/body params move the economics — E2
  lesson); (iii) whether MTP_DV fusion defaults ON inside the mode (the
  item-3 record supports it on t/s in its era — E14 — but the all-on tok/J
  inversion §5-D1 must be re-measured before that is a default decision);
  (iv) required disclosures — best-effort determinism (§6.1), the bimodal
  tail-risk note + warmup-lead policy (E20-E23; warmup efficacy UNVERIFIED),
  acceptance-is-protocol-dependent (E13 warning); (v) the mode must NOT be
  silently selectable by determinism-sensitive consumers (replay/A-B gates —
  §6.7 product answer); (vi) batch-serving interaction UNMEASURED (W4/W5
  forward path, campaign-allover §2.4). None of these is a new product
  decision this memo makes — they are the open questions the mode's product
  owner (parent/serve-doc) must settle, listed here so the confirmatory
  record is honest about what the data does NOT cover.
- **O-4 — Measurement gaps found while citing.**
  - **G-a**: tok/J decode-phase bracketing is deferred in EVERY campaign
    (whole-window-mean convention — PROTOCOL.md §3.3; kernel-mtpdv-impl
    record) — the §5-D1 ordering inversion cannot be adjudicated from
    existing committed data; a decode-phase-bracketed re-measure on BOTH
    builds is the open item.
  - **G-b**: the strict G1 op-level gate (NMSE ≤ 1e-8) never completed a
    clean full run (harness-flow device-lost, E19) — component evidence
    stands, the gate itself is open; a phase-split B=1-reference harness
    restructure is the recorded follow-up (item-3 §5.2 item 5).
  - **G-c**: collapse-mode mechanism UNVERIFIED (E21) — the repro protocol
    is designed (monitored-window-only: xe unbind/bind → first MTP gen) and
    has never run (attribution §Repro).
  - **G-d**: determinism divergence POSITIONS are not captured (the harness
    records sha counts only — quiet-campaign §8 UNMEASURED list; the V-D
    char-143 first-divergence IS captured for the output-preservation gate,
    but not for the run-to-run fixture probes).
  - **G-e**: no MTP-on latency-mode measurement under a PRODUCTIZED serving
    profile — the 47+ t/s envelope is serving-dev-profile + harness prompt
    (E9/E10 stamps), not a productized latency-mode benchmark.
  - **G-f**: acceptance spans 0.516-0.796 across eras/prompts/builds (E13 +
    E11 + probe4 0.516) — no workload-stamped acceptance SLO exists for the
    latency mode; any published number must carry its prompt/build stamp.

---

## 5. Discrepancies found while citing (reported — not silently picked)

- **D-1 (substantive) — tok/J ordering inversion between eras.** The
  item-3-era record states the fused kernel "dominates stock-MTP on both t/s
  AND tok/J" with fused 1.605/1.600 vs stock-MTP 1.449/1.429 (+10.6%,
  "energy-NEUTRAL vs no-MTP 1.60 ≈ 1.62") — kernel-mtpdv-impl §7.1/§7.2 +
  raw/wi5-e2e/verdict.txt. The all-on-era record's own arm table shows the
  INVERTED ordering ~7.5 h later on a different build: fused 1.485/1.481 <
  stock-MTP 1.585/1.529 < nomtp 1.846/1.665 — campaign-allover §2.2 +
  verdict.json `tokJ` (E15 vs E16). Both are stamped quiet-window MEASURED
  values; the all-on record claims NO tok/J win for MTP (its legB claims are
  t/s-only — its plain-English summary lists "serving arms 1.48-1.85"
  without an energy claim), so this is not a contradiction between two stated
  claims — but the item-3-era tok/J framing does not reproduce as an ordering
  on the all-on window, and both records sit in the same merged tree.
  Candidate explanations (UNADJUDICATED — no merged data decides between
  them): (i) the whole-window-mean energy estimator's sensitivity (decode-
  phase bracketing deferred — G-a; the item-3 record's own fused-ovl arm
  shows the estimator producing W_pkg=6.50 W / tps=None on a 5 s window);
  (ii) build power-profile differences (router-fused + TOP_K_MASK change the
  no-MTP path's energy more than the MTP path's — nomtp tok/J rose 1.62 →
  1.67-1.85 across eras while the MTP arms fell); (iii) window-energy
  variance. **Recorded action (not decided here): re-measure tok/J with
  decode-phase bracketing on both builds before the latency mode publishes
  any energy claim (O-4 G-a).**
- **D-2 (provenance note) — source-directory name.** The lane dispatch
  context cited "results/2026-12-10-quiet-campaign/" as the S3/determinism
  source; the merged record is **results/2026-12-09-quiet-campaign/** (the
  campaign ran 2026-12-09; its S3 acceptance samples 0.788/0.775 @
  47.1-47.3 t/s and its §6.5-6.7 determinism findings are what produced
  SERVING.md §6.1 and fed the 16:1xZ ratification — the data was USED on
  12-10, the record is stamped 12-09). All brief-cited figures were verified
  present in the 12-09 record (E9/E10/E13 rows); no data discrepancy — a
  directory-name drift in the dispatch context only, recorded for traceability.
- **D-3 (framing, era-stamped) — pre-revision MTP economics in
  docs/QUANT-CO-DESIGN.md §6-7.** §6 still carries "MTP speculation is
  net-negative on stock (12.7 vs 28.8 t/s despite 62.4% acceptance)" — the
  12-07 collapse-era observation that the 12-08 attribution record SUPERSEDED
  (E22 claim-retirement) — and §7's "1.5-2.5×, acceptance-dependent" fused-MTP
  expectation predates the item-3 measurement (E7/E4: net-negative even fused
  on t/s). Both docs are era-stamped and internally honest for their dates;
  no edit is made here (this memo owns only its own directory) — flagged so
  the confirmatory record notes that quoting §6-7 for CURRENT MTP economics
  quotes pre-revision framing (§2.6).

---

## 6. Confirmation recommendation

**CONFIRM.** Recommendation to the parent (record-only; no new product
decision):

1. **Record this memo as the confirmatory record** of the 2026-12-10 16:1xZ
   ratification (the decision-log entry "MTP-posture memo records
   ratification" — parent appends at merge; this memo does not touch PLAN.md).
2. **The measured data confirms the ratified posture within its stamped
   envelopes**: OFF-by-default on throughput grounds (C-1: two-era
   verdict-grade negatives, direction-robust across all three campaign runs)
   AND on determinism grounds (C-2: the §6.1 contract — MTP-off the only
   stable cell; the skipped bisect makes the contract the answer); the opt-in
   latency mode is supported at 47.1-47.3 t/s @ 0.775-0.788 acceptance with
   the fused kernel as the production form (C-4), subject to the O-3
   disclosures (best-effort determinism; bimodal tail risk; acceptance is
   protocol-dependent). No merged record contradicts the posture; no number
   in the ratification wording lacks a source (C-3).
3. **Carry the open items forward, unratified**: O-1 (protocol-specificity —
   re-stamp the mode's economics under the product's actual workload before
   any SLO), O-2 (the B>1 non-determinism class — the in-flight sibling
   result and any future bisect reclassify it), O-3 (the mode's product
   surface — a serve-doc/parent decision when the mode is productized), O-4
   (the measurement gaps, G-a first: the tok/J re-measure gates any energy
   claim).
4. **Revisit triggers (recorded, not decided)**: (i) a legB2-class re-measure
   on the product workload/protocol flips positive or materially changes;
   (ii) the F-EP2 lane's B>1 hygiene work lands with determinism results
   reclassifying the non-determinism class; (iii) batch-serving W4/W5
   measures MTP-on favorably in the batch regime; (iv) the G-a tok/J
   re-measure restores or refutes the energy framing. Absent one of these,
   the data gives no reason to revisit the posture.

---

## 7. Source index + cross-check provenance

All sources MERGED on master at `04ed750` (read in worktree
`~/arc-infer-wt/mtp-memo`):

| source | used for |
|---|---|
| results/campaign-allover/README.md (+ PROTOCOL.md §3.2; run-20261210T075500Z/{verdict.json,stack.txt}; run-20261210T071434Z + run-20261210T073357Z deferred records) | E1-E8, E13, E16, C-1, C-5 |
| results/kernel-mtpdv-impl/README.md (+ raw/wi5-e2e/{verdict.txt,stack.txt}; raw/wi2-correctness/) | E6, E7, E14, E15, E17-E19, §2.2 V-D + PPL gate, C-4 |
| results/2026-12-09-quiet-campaign/README.md (+ raw/{quiet20261209r,s3_rerun_20261209,bisect_sliceparity_20261209,bisect_build_axis_20261209,bisect_build_axis_20261209_run1} det.json/mtp.json) | E9, E10, §2.2 matrix, O-2 |
| docs/SERVING.md §6 + §6.1 | the determinism contract of record; E23; C-2 |
| results/mtp-draft-verify-design/README.md (§2.4, §3.3, §5, §6) + docs/MTP-DRAFT-VERIFY.md | E17 (ceiling framing), E24, O-2 |
| results/2026-12-08-mtp-attribution/README.md | E11, E20-E22, O-4 G-c |
| results/2026-12-08-engine-slice/README.md (+ docs/ENGINE-SLICE.md §4.1 caveat 2) | E12, §2.2 matrix row 1 |
| docs/QUANT-CO-DESIGN.md §6-7 + Provenance | §2.6, D-3 |
| docs/PLAN.md decision log (16:1xZ ratification entry; 2026-12-11 cap-raise/dispatch entry; "determinism product-answer = contract" entry; kernel-mtpdv closure entries) | §1 verbatim, C-3, lane scoping |
| results/morning-brief-2026-12-10.md (§0, §(b), §(d)2, #56 entry) | §1 provenance chain, protocol-specific stamping |

**Cross-check method (this memo, RPi-local, no host):** every verdict-grade
number above was recomputed from the committed raw artifacts where they
exist — verdict.json `legs` arm values re-averaged (legB1: 37.4149/39.2495 =
-4.67% → recorded -4.7%; legB2: 37.4149/42.2777 = -11.50%; legA1:
44.4333/40.89 = +8.67% → +8.7%; additivity chain (E0/S)×(E1/E0) = E1/S exact)
— wi5-e2e/verdict.txt leg lines re-averaged (leg1 +4.06% → +4.1%; leg2
-4.38% → -4.4%; tok/J and acceptance blocks read verbatim) — quiet-campaign
raw det.json statuses read directly (s3_rerun FAIL/3-OK, bisect run1 PASS,
bisect run2 FAIL, sliceparity FAIL; the 12-08 slice-parity PASS sha cited
from the engine-slice record) — mtp.json acceptance lines read verbatim
(0.78788 = 156/198 @ 47.35 t/s; 0.775 = 155/200 @ 47.14 t/s). **Every
recomputation agrees with its record at the recorded precision; no number in
this memo is quoted from memory.** The one cross-era tension found is D-1
(tok/J ordering inversion) — reported, not resolved.

*Written by the MTP-posture-memo lane (host-free doc lane), 2026-12-11.
Format precedent: results/kernel-mtpdv-impl/ + the repo's stamped-record
style (honest bands, no arithmetic without sources).*
