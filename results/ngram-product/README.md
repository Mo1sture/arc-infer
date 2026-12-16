# ngram/spec productization + extension — Lane A record (IN PROGRESS)

**Question**: turn the merged ngram spec-decoding win (results/ngram-spec/: +253.22%
all-rep / +310.9% steady on verbatim-echo code, 100% acceptance, def preset =
--spec-default 24/48/64) into a product surface: (1) workload-class preset matrix,
(2) long-context treo-class measurement within the 16GB B50 / 16G-RAM budget,
(3) verify-batch x W4 sparse-FA np-stacking interaction, (4) warm-map / JSON-collapse
guardrails, (5) serving-profile design additions.

**Lane**: arc-infer Lane A (docs/ROADMAP-20261216.md §A; PLAN.md 2026-12-16 03:5xZ
dispatch). Sole GPU lane (host measurement owner). Branch product/ngram-spec,
worktree ~/arc-infer-wt/ngram-product, off master eaca316.

**Input record**: results/ngram-spec/README.md (the merged lane's record — verdict
quantity, configs, workload classes, warm-map artifact, MTP_DV firing all cited there).

**Status**: COMPLETE (2026-12-16). All three campaigns ran on the resolved
recorded state: S (VERDICT-GRADE QUIET) + N (VERDICT-GRADE QUIET, attempt-3)
+ L (REPORT-ONLY cap — w0 39.70 < 40, rule fired as written). Deliverables
1-5 all landed in this record + serving-profile-design.md; PR open for
parent verification (not self-merged). Decision rules in
PRE-REGISTRATION.md (committed BEFORE any data per the ceremony).

## Stack pin + build-state resolution (2026-12-16)

- **RAM event**: guest 9.4G -> 16G (user-pulled; rebooted ~03:50Z 2026-12-16;
  verified live 03:57Z: MemTotal 15778504 kB, xe bound, zero wedge lines,
  zero stale procs, 43G disk free). Page-cache churn relaxed — QUIET windows
  more attainable.
- **Stack pins re-verified LIVE post-reboot** (never from docs): kernel
  7.0.0-48-generic; libze1 1.34.0-1~26.04~ppa1; libze-intel-gpu1
  26.40.40196.15-1~26.04~ppa1 (= the ngram record's pins — no drift).
- **Power cap state (RECORD ONLY)**: guest /sys/class/powercap EMPTY (intel_
  rapl modules loaded, no device node) — host PL1 not guest-visible; the
  03:50Z event was a GUEST reboot, so the host's 15W runtime value (set
  2026-12-12) is unaffected unless the host rebooted independently; BIOS
  12W/128s base per the 2026-12-12 record. Host-side tuning user-owned —
  not changed.
- **Tree/build resolution** (PRE-REGISTRATION §15 primary path EXECUTED):
  the host tree had drifted 3 commits forward (fused-ops stage-3 + fp16m
  knob-OFF) with MIXED exe/lib provenance (exe mtime 12-14 03:45 vs fp16m
  lib build 07:10 — the recorded lib/exe split-brain class). Resolution:
  checked out the RECORDED state (gate-up-merge @ 3fa2d131d — the ngram
  record's tree pin) and rebuilt build-sycl (Unix Makefiles generator —
  the first ninja attempt failed fast on the missing build.ninja, rc=1,
  corrected to make -j3; 29m20s 04:31:41->05:01:01Z, within the 60-min
  timebox; log ~/lane-ngram-build2.log). Result: libggml-sycl.so.1.2.0
  sha c25ec8eeb3b14fa4 -> **6cfcaf1b416650a5** (rebuilt); llama-server
  sha **7248584ccedd57d7** UNCHANGED across the relink — itself the proof
  the exe was already in the gate-up-merge state (the delta touched engine
  libs + scripts only); mixed provenance RESOLVED to a consistent recorded
  state.
- **GPU preflight (trivial-kernel RUN — the recorded wedge-class trap)**:
  post-build manual preflight 05:0xZ: llama-bench pp32/tg32 on the real
  model rc=0, pp32 213.66 / tg32 43.19 t/s (quiet control class), bench
  self-stamp `build: 3fa2d131d (13016)` — the recorded state runs kernels.
  (Binding + enumeration prove ALIVE, not EXECUTING — the RUN is the proof.)
- Per-campaign stack.txt (the campaign script stamps): tree head/branch,
  binary + LIB shas, model sha, request body, prompt/config inventory,
  gates, RAM event, power-cap state, preflight result.

## Verdict (FILLED AFTER CAMPAIGNS)

### Campaign S — short-ctx workload-class matrix (2026-12-16 05:09-05:17Z) — VERDICT-GRADE

Window: QUIET acquisition (2-consecutive, probes 3.54-3.62s), **all 10 arms
QUIET-stamped (3.49-3.72s), ZERO violators, sibling clear throughout**, w0
anchor **44.37 t/s** (>=40 gate PASS; -1.6% vs the merged record's w0 45.09 —
same healthy class; cross-check vs the 45.16±0.08 baseline era: consistent).
Control gates: ctrl steady-drift 0.37-0.83% (<=10% PASS); rep-1 JIT dips
present in both arms (the known class — reported, not gated, per the
committed drift-gate interpretation). Verdict quantity = all-rep mean;
steady = reps 2-3; cold = rep 1 (the warm-map stamping discipline, §10).

| workload | config | ctrl t/s | treat t/s | ratio all-rep | steady | acceptance | flip gate |
|---|---|---|---|---|---|---|---|
| P2 code/echo | def (24/48/64) | 42.39 | **149.04** | **+251.57%** | **+311.1%** (184.41 vs 44.86) | **1.000** (112/112, 125/125, 125/125) | **RECOMMEND-ON** (min-excl +232.24%) |
| P2 code/echo | treo (48/2/128) | 42.39 | **189.61** | **+347.26%** | **+466.0%** (253.92 vs 44.86) | **1.000** (88/88, 126/126, 126/126) | **RECOMMEND-ON** (min-excl +322.67%) — see the divergence-class caveat below |
| P1 prose | treo (48/2/128) | 41.55 | 47.18 | +13.54% | +17.2% (warm ramp) | 0.490 (103/210) | RECOMMEND-ON (min-excl +5.45%) — WARM-MAP ARTIFACT (cold +4.1%; see §warm-map) |
| P3 JSON | def (24/48/64) | 41.56 | 42.53 | +2.33% | — | 0.500 | **NEUTRAL** (min-excl -4.86% — collapse class, reproduces the merged record's +0.74%) |
| P4 style-following (NEW) | def (24/48/64) | 40.86 | 53.34 | **+30.53%** | +41.9% (62.13 vs 43.80) | 0.649 | **RECOMMEND-ON** (min-excl +21.77%) |
| P4 style-following (NEW) | treo (48/2/128) | 40.86 | 43.02 | +5.28% | — | 0.321 | BELOW-BAR (min-excl -1.78%) |

P4 = the NEW style-following class (formulaic incident-report format +
continuation task; prompt fixed at the tooling commit): **a real win class** —
the map rides the strong syntactic pattern with divergent content (acceptance
0.649 — between P2's 1.000 and the ~0.5 collapse/neutral classes). def beats
treo on it (shorter keys match formulaic patterns better).

Cross-era consistency (this window vs the merged record, same tree commit):
P2/def +251.57% vs +253.22% (1.7pp); def steady +311.1% vs +310.9%; def
drafts 112/125/125 vs their 111/125/125 (1-token margins); P3/def +2.33% vs
+0.74% (both NEUTRAL); P1/treo +13.54% vs +15.03% (both warm-map-driven,
acceptance 0.490 EXACT match). The win class reproduces; the era drift is
within the control bands.

### The P2/treo anomaly — EXPLAINED from both campaigns' raw files (guardrail finding)

This window measured P2/treo at **+347% all-rep / +466% steady, 100%
acceptance** — vs the merged record's +19.43% / acc 0.472 on the SAME tree
commit + SAME byte-identical prompt. The raw files explain it:

- Merged run (results/ngram-spec/raw + host ~/arc-infer-ngram/ab/): treo rep 1
  = **87/87 accepted, echo trajectory** (the 48-token key DID match on the
  short prompt — the merged record's "key-length-limited" reading of finding 2
  is CONTRADICTED by its own rep-1 data); reps 2-3 = **trajectory DIVERGENCE**
  ("The mode..." instead of the echo continuation; 30/126 and 42/124 partial
  acceptance) — the warm-map long-draft (n_max=128) config drafted the learned
  pattern wholesale and verify diverged mid-generation. Their all-rep mean
  (+19.43%) is that dilution, not a key-length wall.
- This run: treo reps 2-3 STAYED on-pattern at **126/126** (the warm map
  drafted the entire 126-token echo pattern in one verify batch — the
  verify-batch lever at its short-prompt maximum: 291.4 t/s steady-rep peak).
- The def preset (n_max=64, n_min=48) was 100%-accepted in BOTH campaigns and
  eras (111-112/125/125 here and there) — **robust**; treo-on-short-prompt is
  **BIMODAL** (on-pattern reps = huge win; diverged reps = 24-34% acceptance),
  rep-dependent via the warm-map state.

Product consequence (guardrail §4): on SHORT prompts, prefer the def preset
(robust 100%); long-draft treo configs carry the warm-map trajectory-divergence
risk class — their stable territory is LONG context (campaign L measures
exactly that). The merged record's RECOMMEND-ON(treo)/key-limit conclusion is
AMENDED-IN-PLACE here: not rewritten (their record stands as measured), but
this record's matrix carries the corrected mechanism + the robustness ranking.

### Warm-map re-stamp (deliverable 4, §10 discipline)

P1/treo under this window: cold rep-1 +4.1% vs ctrl-cold (36.62 vs 35.18 —
first-request ≈ neutral, the merged record's artifact class REPRODUCES);
reps 2-3 ride the rep-1-learned map (43.15, 61.77 — the rep-3 spike is the
map-learning ramp; steady_drift 35.5% on this arm IS the phenomenon, not
window noise — the ctrl arms' 0.37-0.83% drift proves the window stable).
Stamping rule productized: spec profiles on persistent instances disclose
first-request vs steady separately (the serving-profile-design.md
spec/warm-map-disclosure rule).

### JSON-collapse class (deliverable 4)

P3/def reproduces NEUTRAL (+2.33%, min-excl -4.86% — below bar; acceptance
0.500 EXACT match to the merged record). Detection heuristic (HEURISTIC
label, §12): acceptance < 0.6 OR mean draft < 8 tok WITH no speedup — the P3
stats here (acc 0.500, +2.33%) + the merged record's (0.500, +0.74%) are
consistent with it; n=2 windows back the DIRECTION (one era each), the rule
stays labeled heuristic until a third window. The escape-token class-break
(#33299) remains the follow-up lever (JSON-escape-aware lookup).

### Campaign N — verify-batch x W4 np2 stacking (deliverable 3)

**Attempt-1 finding (2026-12-16 05:26-05:31Z, archived raw: N-attempt1-ctxsplit/):
this tree's server SPLITS `--ctx-size` across `-np` slots — per-slot available
context = ctx_size / np.** Evidence: the n32 legs at `--ctx-size 32768 -np 2`
400'd with `"request (31801 tokens) exceeds the available context size
(16384 tokens)"` (server log + gen bodies archived). Two recording lessons
carried into attempt-2 (committed BEFORE the relaunch): (a) geometry fix —
n4 legs run `--ctx-size 8192` (= 4096/slot, matching the n1 reference geometry
exactly), n32 legs run `--ctx-size 65536` (= 32768/slot, the W4-firing class
needs per-slot >= 32k; total KV 2x32k sits inside the W4-ext-servable
frontier); (b) curl exits 0 on HTTP 4xx/5xx bodies — the attempt-1 400s were
recorded rc=0; arms now scan gen bodies for `"error"` (rc=3, body kept as
evidence). Attempt-1's n1/n4 arms (4k class, 76-token prompts — unaffected by
the split at that scale) are preserved in the archive as measured context.
Product consequence (serving-profile-design.md): the ctx tier is PER-SLOT —
a multi-slot profile's `--ctx-size` must carry the np factor; the
`spec/long-ctx-budget` rule's arithmetic citation must include it.

**Attempt-2 (corrected geometry) — tooling failures, archived (raw/N-attempt2/):
n32-ctrl ran clean (rc=0); n32-def hit a PID-RESOLVE RACE (the server started
healthy — its log shows "model loaded" + "listening" — but the one-shot resolve
ran before the process was visible; the orphaned server held port 8098; the
next arm got "couldn't bind HTTP server socket"). The merged lane's own record
documents this exact class (their p1-def-2 settle+retry re-run). Fixes
committed BEFORE attempt-3 (341cc4b): PID resolve WITH RETRY (15x2s),
orphan_sweep before every arm launch (explicit-PID kill + port settle),
port_settle after every stop path, wall-file 0-byte bug (awk record rule never
fires with stdin=/dev/null — BEGIN fix) + parser wall fallback.

**Attempt-3 (final, 2026-12-16 05:58-06:19Z) — VERDICT-GRADE**: QUIET window
(w0 **42.26** >= 40 PASS), **all 7 arms rc=0 QUIET-stamped (3.6-3.9s), zero
violators, sibling clear**. Results:

| leg | np | ctx/slot | ctrl | treat | aggregate ratio | acceptance | verdict |
|---|---|---|---|---|---|---|---|
| n1 (np1 reference) | 1 | 4096 | 37.2 all-rep | def 144.9 (acc 1.000, 362/362) | — | — | the win class re-anchors in-window |
| n4 | 2 | 4096 | slots 25.3-26.8, agg 43.6 | def slots 51.4-129.5, agg 101.8 | **+133.7%** | 0.952 | **STACKS** (rule §11: agg >= +3% AND per-slot >= 0.8x np1-ctrl — per-slot is +135.9% vs np1-ctrl 37.2, no collapse) |
| n32 | 2 | 32768/slot | slots (2.7,20.8)/(24.8,2.7)/(2.7,22.5), agg 2.5 | def slots (2.6,18.2)/(2.7,39.2)/(29.7,2.8), agg 2.4 | **-1.18%** | 0.454 | **NEUTRAL** on the aggregate — with the structural findings below |
| n32-w4off | 2 | 32768/slot | — | def W4=0 agg 2.5 | W4 contribution **-0.62%** (noise) | 0.456 | isolate: no detectable W4 contribution ON THIS METRIC |

Structural findings (the 32k legs are the deliverable-3 substance):

1. **Prefill-bound aggregate wall**: ~103-106s per rep is 2x31.8k-token prompt
   processing — the wall-based aggregate metric is prefill-bound at 32k, so a
   decode-side lever (spec) CANNOT show a win on it regardless of effect.
   Metric-design lesson for the profile layer: long-ctx serving KPIs must
   separate prefill from decode (serving-profile-design.md input).
2. **Bimodal slot-floor asymmetry**: one slot pins at ~2.7 t/s (369ms/token —
   the dense-FA/scheduling floor at 32k np2, spec-INDEPENDENT: ctrl 2.7/2.7/2.7,
   def 2.6/2.7/2.8) while the other slot runs 18-39 t/s. The fast slot gains
   ~+28% from spec (ctrl fast-slot mean 22.7 vs def 29.0) but cannot lift the
   slow slot's floor => the wall (slowest slot) stays put => aggregate NEUTRAL.
   The 4k class has no such floor (both slots 25-27 ctrl / 51-130 def) — the
   stacking win is real where the workload is decode-bound, not prefill/floor-bound.
3. **Acceptance decays with context length on the synthetic workload**: 0.952
   (4k verbatim-echo) -> 0.454 (32k semi-repetitive transcript) — the
   divergence class scales with context; the long-ctx spec win needs the L
   campaign's band to judge (pending).
4. **W4 firing verification level (honest stamp)**: the gate chain is
   SOURCE-VERIFIED at this commit (ggml-sycl.cpp:164 master default ON + :166
   T-knob ON + :503 env-override path — the #90 zero-config state; the
   w4off arm's =0 rides :503). RUNTIME firing in these arms is NOT verified
   (no census lines without SCHED_DEBUG/STATS env — the recorded false-negative
   class; the :643 knob-state info line is log-level-gated). The -0.62%
   w4on/w4off delta is consistent with BOTH readings: (a) W4 below its firing
   trigger in this geometry (the W4-ext census fired at ns2=150 with their
   client geometry), (b) W4 firing but its decode-side benefit absorbed by the
   slot-floor dominance on a prefill-bound aggregate. NAMED FOLLOW-UP
   INSTRUMENT: SCHED_DEBUG=2 census re-run of the n32 arms (window-independent
   — the W4 lane's census pattern). The W4-ext +11-53% verdict-grade band
   stands on its own record; this leg neither extends nor contradicts it.

**Deliverable-3 answer**: the ngram verify-batch win **STACKS with batch mode
in the decode-bound class** (np2@4k: +133.7% aggregate, per-slot +135.9% vs
np1, acceptance 0.952 — the two levers are additive where both apply) and is
**NEUTRAL on the aggregate in the prefill/floor-bound long-ctx class** (with
the fast-slot +28% decode-side signal intact). Serving consequence: pair
spec-ON with batch mode for code/echo workloads at bounded ctx; at long ctx,
the prefill wall + slot floor gate the aggregate win until the prefill-side
levers land (the lane-C batch-first input: A's verify-batch machinery is the
decode-side half).

### Campaign L — long-context treo class (deliverable 2) — 2026-12-16 06:21-07:11Z

**Grade: REPORT-ONLY** — the pre-registered w0 gate fired as written: w0 anchor
**39.70 < 40 floor** (QUIET probes 3.6-3.8s throughout, but the tg128 anchor
rate landed 0.75% under the floor — the rule caps verdict claims, no launder;
S/N carry the verdict-grade weight). Window class QUIET; all 7 arms rc=0
QUIET-stamped, zero violators, sibling clear.

**Workload**: the synthetic semi-repetitive agentic transcript (builder:
scripts/ngram_longctx_prompt.py; /tokenize-verified per arm: 31,801 / 96,766 /
141,546 tokens for the 32k/96k/140k legs). HONESTY LABEL (carried): PROXY —
measures the mechanism (long-key match + verify-batch at long ctx), NOT a real
100k-token agent trace; the real 3-7x class claim (PR #22168's author) stays
attributed to him.

**Servability (the frontier check, PRE-REGISTRATION §9 arithmetic CONFIRMED)**:
32k, 96k AND 140k x1 all LOADED + SERVED + measured with spec ON (the
l140-treo arm ran to completion at ctx 143360 — the W4-ext servable-frontier
record re-confirms at this campaign's geometry; KV f16 25 KiB/token arithmetic
held: no load failures anywhere in the ladder).

| leg | ctrl t/s (all-rep) | treat | ratio all-rep | cold (rep1) ratio | warm rep | acceptance | prefill |
|---|---|---|---|---|---|---|---|
| 32k | 35.0 | def 34.9 | **-0.3% NEUTRAL** | -19.4% | 42.9 (+16.9% vs ctrl-warm) | 0.290 | 47-48s (~665 t/s) |
| 32k | 35.0 | treo 36.7 | **+4.8%** (above bar; cold -6.0%) | -6.0% | 42.1 (+14.7%) | 0.253 | 48s |
| 96k | 31.5 | treo 34.9 | **+11.1%** (above bar; cold -8.2%) | -8.2% | 42.2 (+29.0%) | 0.467 (rep2 0.69) | 205-207s (~470 t/s) |
| 140k | 29.9 | treo 27.0 | **-9.8% NEGATIVE** | -8.5% | 27.5 (-11.0%) | 0.474 | 362-364s (~390 t/s) |

**Mechanism findings (the deliverable-2 substance)**:

1. **Acceptance collapses on the proxy**: 0.253-0.474 pooled (vs the 4k
   verbatim-echo class's 1.000) — the bounded-variation transcript defeats
   n-gram drafts (content varies block-to-block; 24/48-token keys cross
   variation boundaries). The win does NOT auto-transfer to long context — it
   tracks the workload's repetitiveness STRUCTURE, measured directly here.
2. **Wins are warm-map-dependent; cold first-request is NEGATIVE at every
   size** (-6.0% / -8.2% / -8.5% / -19.4%): the cold map drafts at 1-10%
   acceptance = pure verify overhead. The map learns the real continuation
   pattern by rep 2 (96k rep2 acceptance 0.69 → +29% warm) — the warm-map
   artifact class (S-campaign P1) GENERALIZES to long context, in the win
   direction this time.
3. **The acceptance/overhead balance flips NEGATIVE at 140k** (-9.8%): verify
   batches at 140k context cost more (attention reads scale with ctx) than
   ~47%-acceptance drafts save. The 96k rep2 pattern does not reproduce.
4. **Prefill is NOT the wall at these sizes**: 665/470/390 t/s at 32k/96k/140k
   (6 min worst case); decode degrades gracefully (ctrl 35.0 → 31.5 → 29.9 =
   -15% from 32k to 140k). The N-campaign's 2.7 t/s "floor" was an np2
   CONCURRENCY artifact (np1 at 32k decodes 33-37 t/s) — stamped as such.
5. **The real 3-7x class wall (honest documentation)**: not servability
   (140k x1 serves with spec ON) and not prefill — it is (a) workload
   repetitiveness (real agentic traces repeat file contents/command outputs
   far more than this proxy's bounded variation — the proxy UNDER-estimates
   the real class; label stamped), (b) cold-map overhead (first-request
   negative), (c) the 140k overhead flip. A real-trace measurement (the actual
   ~100k agentic session) is the named follow-up instrument; until then the
   agentic-long-context class guidance is DEFER (acceptance-gated ON is the
   named future lever: the collapse-detection heuristic could gate spec per
   request on acceptance history).

**REPORT-ONLY caveat on every number above**: the bands are directionally
robust (the acceptance mechanism is measured directly per-rep via draft_n/
draft_n_accepted + the server-log acceptance lines), but the w0 gate caps
them at report grade — no verdict-grade product claim rides on the L legs.

## Workload-class preset matrix (FILLED AFTER CAMPAIGNS)

The product surface (deliverable 1). Bands = MEASURED (this lane, 2026-12-16,
raw/S/ + raw/N/ unless marked); reference = the merged record (results/ngram-spec/).
Flip gate = the pre-registered §4 rule (ratio >= +3% AND min-excl >= +3% AND
verdict-grade). Guidance = RECOMMEND-ON / OFF / DEFER per class.

| workload class | config | measured band (this lane) | reference band (merged) | guidance |
|---|---|---|---|---|
| **code/verbatim-echo** (P2) | **def** (--spec-default = ngram-mod 24/48/64) | **+251.57% all-rep / +311.1% steady, acc 1.000** (QUIET verdict-grade, w0 44.37) | +253.22% / +310.9% (same tree commit — 1.7pp cross-era delta) | **RECOMMEND-ON — THE product preset** (robust: 100% acceptance in BOTH eras/campaigns) |
| code/verbatim-echo (P2) | treo (48/2/128) | +347.26% / +466.0% steady, acc 1.000 — ON-PATTERN reps only | +19.43% (mixed-mode dilution: their rep-1 87/87 + reps 2-3 trajectory-diverged 30/126, 42/124) | RECOMMEND-ON **with the divergence caveat**: BIMODAL on short prompts (warm-map long-draft trajectory divergence — raw-file explained, README §anomaly); def is the robust default, treo the max-lever option |
| **style-following/formulaic** (P4 — NEW class) | **def** | **+30.53% (acc 0.649), steady +41.9%** (QUIET verdict-grade) | — (new class, first measured here) | **RECOMMEND-ON** — a real win class (map rides strong syntax, content diverges); def > treo (+5.28% below-bar) |
| style-following (P4) | treo (48/2/128) | +5.28% (min-excl -1.78%, acc 0.321) | — | OFF on this class (shorter keys match formulaic patterns better) |
| **prose/diverse** (P1) | treo (warm cache only) | +13.54% all-rep; **cold first-request +4.1%** (warm-map artifact: rep-3 ramp 61.77 t/s) | +15.03% (same artifact class; acc 0.490 EXACT match) | **OFF for first-request serving; ON only with warm-cache disclosure** (the spec/warm-map-disclosure rule) |
| prose/diverse (P1) | def/short/k4v | below bar (merged record: +1.7-3.5%) | same | OFF (neutral class) |
| **JSON tool-calls** (P3) | def | +2.33% (acc 0.500 — collapse class; min-excl -4.86%) | +0.74% (same class) | **OFF** (neutral; the escape-token class-break #33299 = the follow-up lever: JSON-escape-aware lookup) |
| **agentic-long-context** (L proxy class) | treo/def | **32k: def -0.3% NEUTRAL / treo +4.8%; 96k: treo +11.1% (cold -8.2%, warm rep2 +29%, acc 0.467/0.69); 140k: treo -9.8% NEGATIVE** — acceptance collapses on the semi-repetitive proxy (0.25-0.47 vs the 4k echo class's 1.000); cold first-request negative at EVERY size; REPORT-ONLY cap (w0 39.70 < 40, rule fired as written) | 3-7x class = the PR #22168 author's REAL ~100k-token claim (attributed to him; the proxy UNDER-estimates it — label stamped) | **DEFER** pending a real-trace measurement; acceptance-gated ON is the named future lever; 140k x1 SERVES with spec ON (frontier confirmed — servability is not the wall; repetitiveness structure + cold overhead + the 140k overhead flip are) |
| **batch serving np2, bounded ctx** (N@4k) | def | **STACKS +133.7% aggregate** (per-slot +135.9% vs np1, acc 0.952) | — (first measured) | **ON with batch mode** — verify-batch x batch-mode additive in the decode-bound class |
| batch serving np2, 32k ctx (N@32k) | def | aggregate NEUTRAL -1.18% (prefill-bound wall ~104s/rep; bimodal slot-floor 2.7 t/s spec-independent; fast-slot +28% decode-side signal; acc 0.454) | — | KPI caveat: decode-side lever on a prefill/floor-bound aggregate; prefill-side levers = lane C (batch-first) |

**Draft-length tuning guidance (MoE — deliverable 4)**: LONGER drafts win on
the dispatch-bound MoE — measured n_max 64 (+251.6%) > 48-k4v (+177% merged)
> 7 (+62.5% merged) on the verbatim-echo class; bigger verify batch = more
dispatch amortization per forward (the merged record's finding 2, reproduced
in direction). The def preset (n_min=48 n_max=64) is the robust product
choice; n_max=128 long-draft configs (treo) carry the short-prompt
trajectory-divergence risk class (README §anomaly) and belong to long-context
service where their long keys are the design point.

**Honest closes (unmeasured classes)**: none in the matrix above — every row
is measured or explicitly pending-with-reason (the L row). The k4v/short
configs are NOT re-measured here (the merged record covers them: +177%/+62.5%
P2 — REFERENCE rows in the merged matrix; this lane's matrix carries the
product-relevant def/treo pair).

## Provenance

- Record: results/ngram-product/README.md (this file) + PRE-REGISTRATION.md
  (decision rules, committed BEFORE data — a369bb5) + index.csv (aggregate,
  43 rows) + serving-profile-design.md (deliverable 5 design-of-record) +
  raw/S/ (64 files) + raw/N/ (81) + raw/N-attempt1/ (10) + raw/N-attempt2/
  (4) + raw/L/ (48) — one raw file per arm (server logs, gen JSONs with
  draft_n/draft_n_accepted, wall files, prompt files + tokcounts, probes,
  progress, stack, window class, w0). Full raw trees on guest
  ~/arc-infer-ngram-product/{S,N,N-attempt1-ctxsplit,N-attempt2-pidrace,L}/.
- Scripts (committed before the campaigns ran): scripts/ngram_product_ab.sh
  (campaign driver: acquisition/preflight/w0/arms/settle-sweep discipline),
  scripts/ngram_longctx_prompt.py (L workload builder, honesty label),
  scripts/ngram_product_verdict.py (parser: cold/warm split, stacking verdict,
  gates).
- Input record: results/ngram-spec/README.md (the merged lane — verdict
  quantity, configs, workload classes, warm-map artifact, MTP_DV firing);
  its raw trees (host ~/arc-infer-ngram/ab/) supplied the P2/treo anomaly
  resolution (rep-level draft_n/acc_n comparison).
- Priors: results/sparse-fa-w4-ext/ (servable frontier + W4 band), PR #90
  (W4 zero-config master flip — gate chain source-verified at this commit:
  ggml-sycl.cpp:164/:166/:503), results/2026-12-12-host-tuning-baseline/
  (the 45.16 anchor), docs/SERVING.md (§6.1 determinism contract, §9 slot
  state, serving_dev.sh profile patterns), docs/ROADMAP-20261216.md §A
  (the mission), docs/PLAN.md 2026-12-16 03:5xZ (the dispatch + RAM event).
- Labels: this lane's numbers = MEASURED (S/N verdict-grade QUIET; L
  REPORT-ONLY per the w0 gate); merged-record numbers = MEASURED (their
  window); PR #22168's 3-7x agentic class = the author's claim on real traces
  (attributed, not reproduced here — the proxy label is stamped).
