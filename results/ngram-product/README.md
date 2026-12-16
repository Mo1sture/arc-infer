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

**Status**: PRE-REGISTRATION + tooling committed; build-state resolved; S
campaign launching. Decision rules in PRE-REGISTRATION.md (committed BEFORE
any data per the ceremony). Measurement campaigns: S (short-ctx class matrix),
L (long-context), N (np2 stacking).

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

**Attempt-2 (corrected geometry): _pending_**

### Campaign L — long-context treo class (deliverable 2)

_pending_

## Workload-class preset matrix (FILLED AFTER CAMPAIGNS)

_pending_ (S column filled; L/N columns pending)

## Provenance

_pending_
