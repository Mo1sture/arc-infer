# arc-infer MORNING BRIEF — 2026-12-16 (05:50 PST / 13:50Z)

> Living snapshot of the autonomous run. **This brief is a reporting checkpoint,
> NOT an exit.** Board at write time: master `4afbfa1` + this brief + the lane C
> dispatch entry, **0 open PRs**, **0 lanes in flight at write time** (lane C is
> dispatched by this turn — see §e), host NOT probed (no measurement lane live —
> host-state rule; the watchdog's last ticks were passive with zero host
> commands). Previous brief on record: 2026-12-12 (no 12-13/14/15 brief fired —
> those days ran under live user steering; this document covers the gap).

## 0. Headline

**The 2026-12-16 roadmap executed to a clean landing.** All three dispatched
lanes merged: A (ngram/spec productization, PR #115 -> `4afbfa1`), B1 (conv2d-dw
bf16 issue DRAFT, PR #114 -> `d3ef83a`), D (product-consolidation memo, PR #113
-> `af2acb3`). The #34322 story closed end-to-end: the fix-verification lane
landed with verdict **FIX-PARTIAL + f16 PARITY** (PR #112 -> `a429e79`),
discovered and isolation-proved the adjacent conv2d-dw bf16 E2E blocker, and the
user-approved reply was **posted** to ggml-org/llama.cpp#34322 at 00:06Z
(comment 7754113746). Lane A's landing unblocks the batch-first phase per the
roadmap sequencing ("Then: C design memo once A lands") — **lane C (batch-first
design memo) is DISPATCHED as of this turn** (§e). **Three decision packages
await the user** (§d); the rest of the board is idle by design, not by stall.

## (a) Decisions + landings since the 2026-12-12 brief (PLAN.md citations)

| when (UTC) | what | record |
|---|---|---|
| 12-13 | RT-indexer engine lane: NEUTRAL -0.5% (verdict-grade; opt-in knob) | PR #103 `bc3fe2d`; results/rt-sparse-attn-engine/ |
| 12-13 | persistent-engine-core stage 3: **NO-GO at B=1** (-6%); proto 1.81x in-graph (stage-3 de-risk GO) -> batch-first (B>1) is the only route where dispatch elimination converts | results/persistent-engine-core/, results/persistent-kernel-proto/ |
| 12-13 | NEW BASELINE: tg128 **45.16 +/- 0.08** / pp512 **741.44 +/- 8.73** (-cpu host passthrough + GGML_NATIVE=ON + GGML_SYCL_F16=ON) — supersedes 40.85/705.29 | results/2026-12-12-host-tuning-baseline/ addendum |
| 12-13..15 | closed-negative + capacity lanes merged: INT2 DPAS (+0.73% E2E, STAYS-OFF), fp16-packed-2bit (kernel -30-42%, STAYS-OFF), fused-ops stage 3 (NEUTRAL lean-ON), build-knobs probe (0/3 convert), kv-q4 (1.5x ceiling; 2.0x refuted) | PRs #108-#111; results/int2-e2e/, results/fp16-packed-2bit/, results/kv-q4/ |
| 12-15 | HOST GOVERNANCE: 5.45 sharing RESUMED with the chunker worker (user directive) — three-way probe attribution + sibling ps-checks (incl. docker/wine/qemu signatures) active | PLAN 12-15 entries |
| 12-15 | #34322 fix investigation: arthw opened PR #34671 + asked us to check; code-level assessment DONE; user "1 yes 2 yes 3 yes" -> verification lane dispatched + reply approved + housekeeping sweep (14 worktrees/branches merged-verified, dirty artifacts archived) | PLAN 12-15 entries; docs/UPSTREAM-BF16-GEMV-GATE.md |
| 12-15 19:3xZ | w86-arm64-probe jobs terminated on 5.45 (user direction) — the guest-side contention source cleared | PLAN 19:3xZ entry |
| 12-15 23:1xZ | VERIFICATION LANE LANDED: **FIX-PARTIAL + f16 PARITY** + the conv2d-dw bf16 E2E-blocker finding (recast isolation proof) — see §c | PR #112 `a429e79`; results/bf16-gemv-pr34671/ |
| 12-16 00:06Z | #34322 REPLY POSTED (user sign-off "post it") — comment 7754113746, read-back exact-match verified | PLAN 00:06Z entry; gate doc STATUS=POSTED |
| 12-16 03:5xZ | ROADMAP STEERING (user "go with rec on all. i switched to 16gb ram"): roadmap of record docs/ROADMAP-20261216.md; A/B1/D dispatched; C deferred until A lands; quality axis CLOSED; B2 deferred; **guest RAM 9.4G->16G pulled** (page-cache-churn blocker relaxed — QUIET windows more attainable) | PLAN 03:5xZ entry |
| 12-16 04:2xZ | LANE D LANDED: product-consolidation memo of record — frozen knob matrix, operator-doc outline, capacity/performance maps, exit-anchor achievement statement, §7.2 eight open decisions | PR #113 `af2acb3`; docs/PRODUCT-CONSOLIDATION-20261216.md |
| 12-16 04:5xZ | B1 LANDED: conv2d-dw issue DRAFT (NOT POSTED, sign-off-gated); draft-time discovery: upstream PR #34391 merged the kernel fix 42 min after the tested PR head -> issue reframed as verification/status + post-fix E2E re-verification ask | PR #114 `d3ef83a`; docs/UPSTREAM-CONV2D-DW-BF16-GAP.md |
| 12-16 07:1xZ | LANE A LANDED: ngram/spec productization COMPLETE — preset matrix + P4 new win class + treo anomaly resolved + np2 stacking answer + L ladder report-only + guardrails + serving-profile design; S/N VERDICT-GRADE QUIET (w0 44.37/42.26), L REPORT-ONLY (w0 39.70<40 fired as written, no launder) | PR #115 `4afbfa1`; results/ngram-product/ |
| 12-16 13:5xZ | **LANE C DISPATCHED (this turn)**: batch-first design memo per roadmap sequencing; morning brief committed; watchdog action-log note appended; public re-sync | PLAN dispatch entry (this turn); §e |

## (b) Perf / verdict ledger — the numbers that moved

### Anchor cell (the redefined product criterion — ACHIEVED)
tg128 **45.16 +/- 0.08** / pp512 **741.44 +/- 8.73**, QUIET verdict-grade,
build 653ee8573, tag f16-avx2-baseline (results/2026-12-12-host-tuning-baseline/
addendum 12-13). The retired 2x/~85 t/s criterion stays recorded as unmet —
the memo §4 honesty statement (what it would need: the ~124 t/s roofline class
+ dispatch amortization at B>1).

### W4 ladder (completed + honestly closed)
+0.9% @8k x1 -> **+11.63/+34.84/+53.88% @32k/64k/96k np2** -> **+149.84%
@140k x1** (11.674->29.167 t/s; all arms QUIET 5.92-6.07, census FIRED 150/150,
results/w4-remaining-cells/ R140_1B). Context-scaling penalty cut ~3.9x
(OFF 32k->96k = -32.7%; ON = -8.4%). Batch capacity +8.6% single->4 streams,
plateau np4 (-0.9%). Honest closes: 140k x2, np8+ at 64k+, all np16 — measured
product limits, not defects.

### ngram/spec productization (lane A; record results/ngram-product/)
- P2 code/verbatim-echo (def preset): **RECOMMEND-ON** +251.57% all-rep /
  +311.1% steady, acc 1.000 — reproduces the merged +253.22%/+310.9% within
  1.7pp on the same tree commit.
- P4 style-following: **NEW WIN CLASS** +30.53% / +41.85% steady, acc 0.649
  (def > treo).
- P1 prose: OFF (cold first-request negative at every size; warm-cache-only).
- P3 JSON: OFF (collapse class reproduces, acc 0.500 exact; detection heuristic
  labeled HEURISTIC, n=2 windows).
- treo ANOMALY EXPLAINED from raw files: the merged record's +19.43% = warm-map
  trajectory-divergence dilution, NOT key-length-limited; treo-on-short-prompt
  is BIMODAL, the def preset is ROBUST across both eras (amended-in-place).
- **np2 stacking (the lane-C input)**: @4k **STACKS +133.7% aggregate** (per-slot
  +135.9% vs np1, acc 0.952 — verify-batch x batch-mode ADDITIVE in the
  decode-bound class); @32k aggregate NEUTRAL -1.18% (prefill-bound wall ~104s/rep;
  the bimodal 2.7 t/s slot-floor is a spec-INDEPENDENT np2 concurrency artifact —
  np1@32k decodes 33-37 t/s; W4 isolate -0.62% + gate chain source-verified).
- L ladder (REPORT-ONLY per the pre-registered w0 floor): 32k/96k/140k ALL SERVE
  with spec ON (frontier re-confirmed; prefill not the wall 665/470/390 t/s);
  32k def -0.3% / treo +4.8%; 96k treo +11.1% (cold -8.2%, warm rep2 +29%);
  **140k treo -9.8% NEGATIVE** (acceptance/overhead flip); acceptance collapses
  on the semi-repetitive proxy (0.25-0.47 vs 4k echo 1.000) — the win tracks
  workload REPETITIVENESS STRUCTURE; real-trace ~100k measurement = named
  follow-up.
- ctx-split semantics MEASURED: this tree splits --ctx-size across -np slots
  (per-slot = ctx/np — multi-slot profiles carry the np factor; a 32768 ctx at
  np2 = 16384/slot = W4-inert geometry).

### Capacity (kv lanes)
q4_0: measured ceiling **393,216 tok single-stream = 1.5x f16**; the 2.0x /
524,288 bracket refuted in 3 slot configs; decode-neutral at 64k AND 140k (the
A100 55%-of-f16@64K penalty does NOT reproduce on Xe2 — FA_DPAS reads quantized
KV directly). q8_0: 286,720 max (reopens 140k x2), decode-neutral -0.53%,
PPL-lossless -0.01%, +50% servable KV -> RECOMMEND-ON default.

### Composite / posture
all-on 44.43 t/s = +8.7% over pinned stock = BELOW-50 decision band (the retired
class needs more than landed levers); MTP-off = the throughput product answer
(serving legs -4.7%/-11.5%); additivity exact. tok/J: baseline decode ~0.85 on
the pkg rail (the old 1.378 figure was the throttled state — rail-stamp rule).

### Closed-negative ledger (do NOT re-tread)
INT2 DPAS (+123-151% kernel -> +0.73% E2E, knob STAYS-OFF) / F-EP2 (+0.09%
verdict-grade neutral) / fp16-packed-2bit (-29.7..-41.8% kernel, ESIMD tax) /
fused-ops stage 3 (NEUTRAL, knobs lean-ON) / build-knobs probe (0/3 convert) /
persistent-core at B=1 (-6% NO-GO) / RT-indexer engine (-0.5%) / graph capture
(neutral x3 paths) / MTP-on for throughput (net-negative) / the 85 t/s chase
(anchor retired).

## (c) The #34322 / conv2d-dw story — status (the resume prompt's specific ask)

- **Verification lane: LANDED** (PR #112, merged `a429e79` via the manual-merge
  + PATCH-close pattern). **Verdict class: FIX-PARTIAL + f16 PARITY.** Op-level
  the #34671 fix is real+safe on B50: UT 240/240 bf16 + 298/298 f16 PASS on the
  PR build (author claim reproduced; base tree identical counts); bf16 nc kernel
  + gate live @19d9bfdf; no PR-attributable f16 regression (PR delta -0.31 t/s
  within noise). E2E issue-case confirmation was BLOCKED by a pre-existing,
  PR-neutral gap: the issue model's bf16 ple_conv1d weight hits the conv2d-dw
  F32/F16-only assert in BOTH phases. Isolation proof: recasting only that
  tensor's type field bf16->f16 (4-byte header edit) makes the SAME build run
  E2E clean (tg128 21.81 +/- 3.82, MARGINAL, rc=0) = the conv gap is the SOLE
  E2E blocker. Record: results/bf16-gemv-pr34671/ (README verdict + raw/, one
  file per arm). Window caveat carried honestly: no QUIET per-arm stamps (best
  MARGINAL; 9.4G-RAM page-cache churn) — the verdict rests on categorical
  evidence per the record's rule-3; the 16G RAM event relaxes this class of
  blocker going forward.
- **arthw reply: POSTED** 2026-12-16T00:06:10Z (comment 7754113746) with user
  sign-off ("post it"), read-back exact-match verified. Carries the measured
  verdict + the conv2d-dw finding. DO-NOT-REPOST fingerprint: "We built PR
  #34671 (head 19d9bfdf)".
- **Follow-on (B1)**: the dedicated conv2d-dw issue is DRAFTED (PR #114,
  docs/UPSTREAM-CONV2D-DW-BF16-GAP.md), NOT POSTED — sign-off-gated (§d
  package 1). Draft-time discovery: upstream PR #34391 merged the kernel-side
  bf16 conv2d-dw fix 2026-12-14T17:09:28Z — 42 min after the #34671 head commit
  and ~9 h after its base — so both tested trees predate it and the issue is
  reframed as a verification/status issue: E2E isolation evidence + the post-fix
  E2E re-verification ask (no post-fix E2E run of this model is on record yet).
  Duplicate scan: no issue carries the crash signature; template 011-bug-results
  determined (019 presented as the alternative).

## (d) Decision asks — what awaits the user (answer in terse codes, e.g. "1a 2 011 ...")

### Package 1 — B1 issue sign-off (docs/UPSTREAM-CONV2D-DW-BF16-GAP.md §1.2/§5)
1. **Filing option**: (a) FILE the drafted issue with the post-#34391 framing
   — **RECOMMENDED** (dedicated upstream record of the E2E isolation evidence +
   the re-verification ask nobody has answered) / (b) do not file (the #34322
   reply already previews it) / (c) narrower comment on #34671 or #34391.
2. **Template category**: **011-bug-results RECOMMENDED** ("Eval bug: " prefix;
   crash-during-model-evaluation is the template's own scope; #34322 precedent)
   / 019-bug-misc (defensible alternative, presented not guessed).
3. **Title**: long status-carrying (§3 first variant) / short (§3 second).
4. **Footer**: short `_Written with Hermes_` (as drafted) / extended variant
   (as used on #34322).
5. **B2-lite option** (user-owned steering, NOT auto-dispatched): run a
   post-#34391 E2E re-verification lane on B50 BEFORE posting B1 — would attach
   measured post-fix E2E evidence to the issue instead of an offer, and
   completes the #34322/#34671 E2E story / or defer (the drafted issue already
   carries the ask + the re-run offer; B2-lite stays available after posting).

### Package 2 — product-consolidation memo §7.2 (8 decisions; each with rec)
1. KV default tier: **c RECOMMENDED** = q8_0 default + q4_0 as the documented
   very-long-context option / a = keep f16 / b = q8_0 only.
2. ngram posture: **a RECOMMENDED** = per-workload-class guidance only
   (profile-level opt-in; serve-code carries the preset) / b = global
   tree-default flip for code workloads.
3. MTP exposure: **a RECOMMENDED** = opt-in profile only (serve-latency) /
   b = additionally expose the spec flag for ad-hoc operator use.
4. Packaging form: **a RECOMMENDED** = repo + scripts + docs + formalized
   release stamp / b = packaged binary release artifact.
5. Public narrative: **a RECOMMENDED** = publish the censored measured ledger
   at release / b = hold until lanes A/C land.
6. BIOS PL1: **a RECOMMENDED** = user sets OC Tweaker Long Duration Power Limit
   15W at next host touch (verify the runtime value first — the 03:50Z guest
   restart may have reverted it) / b = keep runtime-only 15W (reverts each boot).
7. HF source (113.6G, SHARD-KEEP): **a RECOMMENDED** = keep until the quality
   axis reopens / b = archive/delete now for disk headroom (43G free).
8. Quality-axis parked options (imatrix checkpoint-retry, per-tier PPL):
   **a RECOMMENDED** = stay parked per the 12-16 decision / b = reopen now that
   guest RAM is 16G.

### Package 3 — this turn's dispatch (ratify or override)
**Lane C (batch-first serving design memo) DISPATCHED** per the roadmap's own
sequencing ("Then: C design memo once A lands"; A landed 07:1xZ) under the
idle-board dispatch rule + autonomous-continuation mode. Off-host, design-only
(no code ships from it), cap 1/3. Override/defer costs nothing — the memo is an
input to the next ratification, not a commitment. If package-1 item 5 comes
back GO (B2-lite), that is a separate host lane queued behind the dispatch
rules (sibling ps-checks, window discipline).

## (e) Queue state — what waits on whom

- **IN FLIGHT**: lane C — batch-first design memo (worktree
  arc-infer-wt/batch-first-design, branch docs/batch-first-design; deliverable
  docs/BATCH-FIRST-DESIGN-20261216.md: serve-batch profile family on the memo
  §1 frozen knob matrix + the parked persistent MoE op's role at B>1 + stacking
  ledger vs the anchor + honest conversion band + the follow-up measurement
  plan). Off-host: zero contention with any host work.
- **Waits on user**: packages 1-3 above. B2 (engine-side conv2d-dw patch) waits
  on B1 sign-off + design-stage lab validation. B2-lite waits on package-1
  item 5. Quality-axis reopening waits on package-2 item 8. BIOS/disk are
  user-owned host levers.
- **Waits on lane C**: the batch-first MEASUREMENT lane (verdict-grade, after
  the memo + ratification).
- **Named follow-ups (steering material, NOT auto-dispatch)**: real-trace ~100k
  agentic ngram measurement; SCHED_DEBUG=2 W4 census re-run of the N-32k arms;
  JSON-escape-aware lookup lever (#33299 class-break).
- **Off-roadmap** (roadmap §"Off-roadmap", measured closes): single-stream op
  micro-optimization, graphs, the 85 t/s chase, W4 beyond the frontier, MTP-on
  throughput, B=1 architectural rethink.

## (f) Orchestration

- Watchdog e0d367e29d15: healthy — passive change-gated ticks through 10:4xZ
  (suppressed ticks write no entry; the 10:4xZ entry pre-registered exactly the
  board movement this turn creates). Bidirectional obligation discharged: this
  turn appends a dated action-log note (lane C dispatch + brief commit = the
  processing record; DO-NOT-REDISPATCH markers) BEFORE its next changed tick.
- Brief one-shot 835916a4f3e3: FIRED (this run). **One-shots do not recur —
  tomorrow's brief one-shot must be recreated from an interactive session**
  (the cronjob tool is absent from cron sessions; verified this run).
- Heartbeat: off (user directive — completion-message-driven).
- Public mirror: github/public was `82d8483ad6` (current through `4afbfa1`);
  scripts/censor_public.sh re-runs after this turn's master movement (brief +
  dispatch entry). NEVER push master to github.
- Cap: 3, **1 used** (lane C). Sibling chunker workstreams may hold
  other-session children — the cap governs arc-infer lanes; delegate_task
  list (this session) = 0 before this dispatch.
- PLAN.md discipline: the lane C DISPATCH entry is parent-committed to master
  docs-only and pre-carried on the lane's branch (the lane's PR legitimately
  skips PLAN.md scope; it still appends its OUTCOME entry at landing).

## (g) Plain-English breakdown (the default reporting mode)

**What question the recent work answered.** Three threads ran since the last
brief. (1) Upstream: we had told llama.cpp about a 1319x-slow bf16 GEMV (#34322);
its author posted a fix (PR #34671) and asked us to check it. We built it on the
B50 and measured: the fix is REAL and SAFE at the op level, but confirming it
end-to-end on the issue model hit a SECOND bug — a depthwise-conv path that
rejects bf16 weights outright, crashing the model in both prefill and decode
before and after the fix. We isolation-proved that second bug (flipping one
tensor's type field in the GGUF header made the same build run clean), posted
our verdict upstream, and then found a third party had already fixed the conv
bug upstream 42 minutes after the tree we tested. The drafted follow-up issue
asks upstream to confirm E2E on a post-fix tree — a run nobody has done yet —
and that filing awaits your sign-off. (2) The ngram/spec work became a product
surface: measured per-workload-class guidance (code/echo = huge win, +251/+311%;
style-following = a new win class, +30/+42%; prose/JSON = guarded off), the
long-context ladder measured honestly (the win tracks repetitiveness structure;
140k flips negative on the proxy — recorded, not laundered), and the batch
stacking question answered (verify-batch and np2 ADD in the decode-bound class:
+133.7% aggregate @4k; neutral @32k because that cell is prefill-bound). (3) The
release phase got its design of record (the product-consolidation memo): frozen
knob matrix, operator-doc outline, capacity/performance maps, and the exit-anchor
achievement statement — the redefined ~45 t/s anchor is MEASURED as achieved
(45.16 +/- 0.08), with the retired 85 t/s criterion honestly stated as unmet.

**Why it matters.** The batch-first phase is the next product step: it is the
only regime where dispatch elimination has shown it converts (proto 1.81x
in-graph; engine-core at B=1 was NO-GO), and lane A's stacking answer is its
input. Lane C now designs it; measurement follows your ratification. The memo's
§7.2 ratifications gate the implementation lanes (profiles, operator docs,
packaging) — answering them is what turns the design ledger into a shippable
release.

**What's next.** The three decision packages (§d); lane C lands the design; then
the ratification wave (package 2) unlocks the implementation lanes. Nothing else
is user-gated; nothing is stalled.

---
Brief generated by the 05:50 PST one-shot (cron session). Board state at write
time is the source of truth; PLAN.md decision log carries the authoritative
decision record.
