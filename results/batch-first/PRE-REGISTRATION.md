# PRE-REGISTRATION — batch-first verdict-grade campaign decision rules

Ceremony: these rules are committed BEFORE any measurement data arrives (the
recorded pre-registration discipline; design of record
docs/BATCH-FIRST-DESIGN-20261216.md §3 is the pre-built plan this executes;
gate template = results/ngram-product/PRE-REGISTRATION.md + the bf16-lane
rule-2 template). Any rule change AFTER data exists is a NEW commit citing the
reason, never an edit of this file.

Lane C of docs/ROADMAP-20261216.md §C, dispatched 2026-12-16 18:5xZ (PLAN.md
decision log). Sole GPU lane (cap 3, 1 used; B2-lite + operator-docs DEFERRED,
no siblings armed — do not wait for or assume any). Host gpu-host, KVM
guest, B50. The §3.1 arm matrix + §3.2 gate discipline are the design's; this
file fixes the LANE-SPECIFIC instantiations (arm names, ctx-split arithmetic,
REPS, the persistent-op census instrument, the scope ladder) and carries the
design's gates verbatim with their citations.

## 0. Post-reboot infrastructure discipline (pre-data facts, verified LIVE)

The guest rebooted ~03:50Z 2026-12-16 (user-pulled 16G RAM event). Per the
dispatch's POST-REBOOT DISCIPLINE, nothing is pinned from docs:

- **Stack pins re-verified LIVE before any measurement** (the kernel drifts
  with apt across reboots): kernel, libze1, libze-intel-gpu1, oneAPI, the tree
  head/branch, the build-sycl state, binary + LIB shas, model sha. Recorded in
  the campaign's stack.txt (the ngram-campaign stack.txt convention).
- **Trivial-kernel GPU preflight by RUNNING a trivial kernel** (real model,
  short generation) before any measurement — the recorded wedge-class trap:
  binding + enumeration prove the device ALIVE, not that kernels EXECUTE
  (results/ngram-product/PRE-REGISTRATION.md §0; the TIMEOUT-wedge class is
  exactly the post-reboot + post-idle risk). The preflight is the ladder's last
  rung; it is part of the profile smoke-verify (§12) and re-run before the
  campaign acquires a window.
- **Guest powercap is EMPTY** (intel_rapl loaded, no device node — the host PL1
  is NOT guest-visible). RECORD, do not change (host levers are user-owned).
  The BIOS PL1 12W/128s base may be active post-reboot (the 15W runtime value
  was set host-side; a guest reboot does not revert it, but it is not
  verifiable from inside). A reverted PL1 would depress absolute rates — the w0
  gate catches it (w0 < 40 => REPORT-ONLY cap), it is not laundered.
- **RAM event effect**: 9.4G -> 16G guest RAM RELAXES the page-cache-churn
  blocker (lane A achieved the project's best QUIET stamps 3.4-4.0s post-event),
  so verdict-grade windows are attainable but NOT guaranteed. Verdict-grade
  windows are decided by the per-arm probes, not by the event.

## 1. Probe battery + window classes (canonical, band-comparable)

- Probe command (the canonical battery — band-comparable with
  results/ngram-product/ + results/ngram-spec/):
  `/usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum
  >/dev/null"` (elapsed seconds).
- Bands (design §3.2, = dispatch-stated): **QUIET <=6.2s, MARGINAL <=12s, else
  DEGRADED**.
- Per-arm class stamps = CAMPAIGN TRUTH: every arm carries **3 pre + 2 post**
  probes. QUIET arm = all 5 readings <=6.2s; MARGINAL = all <=12s; else
  DEGRADED. Acquisition stamps (window_class.txt) are NOT campaign truth —
  per-arm stamps are (the recorded mid-campaign-degradation rule).
- Verdict-grade product claims require QUIET per-arm stamps with ZERO band
  excursions + w0 gate PASS + control gates PASS; MARGINAL/DEGRADED arms are
  reported with their honest class and cap the claim at REPORT-ONLY for that
  leg. The cap is stamped PER LEG, not per campaign.

## 2. Window acquisition + deadline rule

- Acquisition: poll the probe at ~30s cadence until **2 CONSECUTIVE** readings
  <=6.2s with sibling clear (the W2-amend pattern; design §3.2). The
  parent/streak-watcher probes are NOT run during this lane's acquisition
  (overlap-free gate).
- Deadline: acquisition start + **180 min** (design §3.2). On deadline:
  PROCEED with the best available window (lowest probe class achieved) and stamp
  its class HONESTLY (never launder, never hide — the bf16-lane rule-2
  template, results/bf16-gemv-pr34671/). If the best available is DEGRADED the
  campaign still runs (ratio-class evidence; ratios robust, absolutes depressed
  — the 2026-12-08 recast precedent) but every product claim caps at
  REPORT-ONLY until a QUIET window exists.
- Exit codes (design §3.2, ngram precedent): **0 = ran; 2 = DEFERRED; 3 = band
  violation (standing, after the pre-registered re-run); 4 = device-suspect**.
  A DEFER is a VALID stamped outcome — DEFERRED runs are committed as valid
  records with their report-only numbers, never dropped.

## 3. Control anchors + gates (per window)

- **W0-class control anchor per window**: `llama-bench -ngl 99 -fa 1 -p 512
  -n 128 -r 3`, **tg-class — the SAME metric class as the campaign anchor**
  (the anchor is tg128 rate; a pp-class anchor silently shifts the gate, the
  recorded rule; design §3.2 citing results/campaign-allover/README.md §2).
  NOTE the design fixes `-r 3` (lane A's PRE-REG used `-r 1`; the design of
  record governs this lane). Floor: **tg128 >= 40 t/s** (the W0_FLOOR; quiet
  control class 42-45; cross-check vs the 45.16+/-0.08 f16-avx2 baseline,
  results/2026-12-12-host-tuning-baseline/README.md addendum). **w0 < 40 =>
  REPORT-ONLY cap** (the L-campaign precedent: w0 39.70 < 40 fired as written).
- **Control gates per leg** (design §3.2): ctrl arm t/s >= 15 (GATE_TPS) AND
  rep-to-rep drift <= 10%. The drift gate is computed on the STEADY set (reps
  2..N mutual spread); the rep-1 JIT/warmup dip is a known class present in
  BOTH arms and is REPORTED, not gated (the ngram script's committed
  interpretation — a raw all-rep gate fails healthy arms).
- **Violator re-run budget** (design §3.2): ONE pre-registered re-run per
  violator arm (suffix -b2, replaces its base in the final set), max 2 re-runs
  per campaign; a standing violation => **rc=3, never laundered**.

## 4. Verdict gate + classes (design §3.2 / §3.7)

- Flip/verdict gate: a treat leg is RECOMMEND-ON-class iff **all-rep ratio
  >= +3% AND min-excl >= +3% AND verdict-grade** (QUIET per-arm stamps, w0
  PASS, control gates PASS). Below bar => NEUTRAL (report the band); negative
  or collapse => OFF/NEGATIVE guidance. min-excl = the one-at-a-time
  ctrl-exclusion leg. Verdict quantity = all-rep mean across mirrored passes;
  the steady set (reps 2-3) is the warm number (rep 1 carries the JIT dip in
  BOTH arms).
- **Verdict classes** (design §3.7): VERDICT-GRADE-POSITIVE / -NEUTRAL /
  -NEGATIVE (QUIET per-arm stamps + w0 PASS + control gates PASS); REPORT-ONLY
  (capped — w0 < 40, or MARGINAL/DEGRADED arms, or a missing firing/census
  stamp); DEFERRED (rc=2/3 — a valid stamped outcome, committed with
  report-only numbers).
- **The stacking verdict vs the §2 anchor ledger** (the mission's deliverable):
  the batch-first regime's measured position is reported against the §2 stacking
  ledger (baseline 45.16 single-stream; W4 batch wins +11.63/+34.84/+53.88%
  @32k/64k/96k np2; ngram np2@4k STACKS +133.7%; 140k x1 +149.84%) WITH the
  design's honest conversion band (§2.4). NO extrapolation beyond the measured
  frontier (the no-extrapolation rule, results/sparse-fa-w4-ext/ conversion-band
  section). Cross-era absolutes are never mixed (§5); the prior cells are the
  REFERENCE band, the verdict is computed from THIS campaign's own ctrl arms.

## 5. Same-window rule

Same-window A/B ratios ONLY. The merged/prior records' numbers are the REFERENCE
band; every verdict in this record is computed from THIS campaign's own ctrl
arms in THIS window. Cross-era absolutes are never mixed; where two eras
disagree, the disagreement is recorded, not averaged (design §3.2).

## 6. Vehicle + request discipline

- Vehicle: llama-server, ONE instance per arm (fresh server = fresh ngram map —
  the warm-map artifact control), bounded generations.
- Request body stamped per arm: temperature=0, seed=1234, cache_prompt=false
  (the measurement-posture discipline — the MTP attribution record's
  experimental-variable lesson). MTP-OFF is the determinism contract for every
  batch profile (docs/SERVING.md §6.1); the spec-on cells are ngram (the
  governing law's demonstrated converting class), NOT MTP.
- Model: Qwen4-35B-A3B-UD-IQ2_XXS part 00001-of-00002
  (~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf), -ngl 99 (body
  VRAM-resident; PLE rows lazy-read host mmap — the full-split topology fact),
  -ot per_layer_token_embd=CPU + --ple (the serving PLE convention).
- Server geometry base (all arms): --jinja -ngl 99 -fa on --cache-type-k/-v per
  the arm's KV tier -np <np> + the arm's spec flags + the arm's ctx.
- Configs (the ngram record's flag set, verbatim): ctrl = no spec flags;
  def = --spec-type ngram-mod (tree defaults 24/48/64 = --spec-default).
- REPS per class (cost rule): **4k-class arms REPS=3, n_predict=128** (the
  tg128 decode class; the S/N precedent); **32k+ long-ctx arms REPS=2,
  n_predict=256** (prefill-dominated; the L precedent); **140k frontier arms
  REPS=1-2** (budget-permitting). The cold/warm map split is stamped per §8.

## 7. Arm matrix (the design §3.1, instantiated) + ctx-split arithmetic

The ctx-split semantics are MEASURED (results/ngram-product/README.md campaign
N attempt-1; serving-profile-design.md §3.2): this tree's server SPLITS
--ctx-size across -np slots, per-slot = ctx/np. A multi-slot profile/arm carries
the np factor: 32k-per-slot at np2 = --ctx-size 65536; 4k-per-slot at np2 =
--ctx-size 8192. The table below fixes --ctx-size = (per-slot ctx) x np for
every cell. KV tiers per the design §1.3/§1.4 grid.

| arm id | geometry (np x per-slot) | --ctx-size | -np | KV | ctrl/treat | spec | prior |
|---|---|---|---|---|---|---|---|
| b1-4k | np1 x 4k | 4096 | 1 | f16 | ctrl + def | def | P (campaign S np1) |
| b2-4k | np2 x 4k | 8192 | 2 | f16 | ctrl + def | def | P (campaign N np2@4k, +133.7%) |
| b2-32k | np2 x 32k | 65536 | 2 | f16 | ctrl + def + def-w4off | def | P (campaign N np2@32k) + census |
| b2-64k | np2 x 64k | 131072 | 2 | f16 | ctrl + def | def | T (W4 +34.84% spec interaction) |
| b2-96k | np2 x 96k | 196608 | 2 | f16 | ctrl + def | def | T (W4 +53.88% spec interaction) |
| b2-140k-q8 | np2 x 140k | 286720 | 2 | q8_0 | ctrl | DEFER | T (q8_0-reopened 140k x2) |
| b4-32k | np4 x 32k | 131072 | 4 | f16 | ctrl + def | per-class | T (+8.6% batch-capacity spec interaction) |
| b4-96k-q4 | np4 x 96k | 393216 | 4 | q4_0 | ctrl | per-class | T (q4_0 ceiling 393,216) |
| b8-32k-q8 | np8 x 32k | 262144 | 8 | q8_0 | ctrl | per-class | T (q8_0-reopened np8) |
| b8-8k | np8 x 8k | 65536 | 8 | f16 | ctrl + def | per-class | T (8k gather-tax at np8) |
| b1-140k | np1 x 140k | 143360 | 1 | f16 | ctrl | DEFER | P (W4 +149.84% cell) |
| b2-pers | np2 x 4k (decode) | 8192 | 2 | f16 | pers-off + pers-on | (GGML_MOE_PERSISTENT) | T (persistent-op B>1, §1.2) |

Matrix rules (design §3.1):
- **A/B discipline**: every treat arm is read against its OWN geometry's ctrl
  arm in the SAME window. Cross-geometry extrapolation is forbidden.
- **Workload prompt per class**: 4k-class arms use the P2 verbatim-echo prompt
  (the +251%/+133.7% win class; scripts/ngram_product_ab.sh verbatim). 32k+
  long-ctx arms use the L synthetic semi-repetitive agentic transcript
  (scripts/ngram_longctx_prompt.py) sized to (per-slot ctx - margin), verified
  against /tokenize before each arm. The np2 arms run 2 concurrent streams,
  both with the class prompt.
- **The persistent-op cell is gated on FIRING verification** (§10): a census
  proving GGML_OP_MOE_PERSISTENT emits under the multi-sequence batch decode
  BEFORE the A/B ratio is trusted. Without the firing stamp the cell is
  REPORT-ONLY (the N-campaign's -0.62% isolate ambiguity class).
- **The W4-isolate cell (b2-32k def-w4off) carries the census instrument**: the
  SCHED_DEBUG-class census (the named follow-up from campaign N structural
  finding 4), long-census (n_predict=64) or stamp the class REPORT-ONLY (the
  short-census artifact class).

**Scope-reduction ladder (pre-registered, design §3.1 — drop from the TOP if
the time-box/window bites; every dropped cell gets an honest close):**
  drop order: (1) np8 cells (b8-32k-q8, b8-8k), (2) b4-96k-q4, (3) b2-140k-q8.
  **NEVER dropped**: the re-anchor cells (b1-4k spec, b2-4k stacking, b2-32k
  W4/census) or the persistent-op cell (b2-pers — the phase's headline new
  measurement). b2-64k / b2-96k / b4-32k / b1-140k are not on the drop ladder
  (they are the frontier-fill cells); if the window budget cannot reach them,
  they close honestly (rc=2 DEFERRED with the reason), never laundered.

## 8. KPI design (prefill/decode SEPARATION — the lane A lesson, design §3.3)

At long ctx the wall-based aggregate is PREFILL-bound (~104s/rep at 2x31.8k)
and slot rates are BIMODAL (a ~2.7 t/s floor slot dominates the wall) — a
decode-side lever reads NEUTRAL on the aggregate regardless of its real effect
(measured: fast-slot +28% from spec while the aggregate stayed -1.18%). Every
reported quantity therefore:
- **Separates prefill from decode**: pp-class rate (prompt processing) and
  tg-class rate (decode) are reported SEPARATELY, never folded into one
  wall-based aggregate that masks the decode signal.
- **Reports per-slot rates**, not just the aggregate: the bimodal slot-floor
  (~2.7 t/s at 32k np2, an np2 concurrency artifact — np1@32k decodes 33-37)
  must not be read as a decode regression; the fast-slot decode signal is the
  decode-side truth the aggregate hides.
- **Stamps the prefill/decode split per arm** (the wall-file + gen-JSON
  convention). The aggregate is a SECONDARY quantity at long ctx (prefill-bound
  there); the PRIMARY verdict quantity at long ctx is the decode-side (tg-class)
  rate + acceptance. At bounded ctx (4k class) the aggregate IS the decode-bound
  verdict (the +133.7% stacking cell).
- **Cold/warm map stamping** (design §2.3 item 4, lane A §10): every spec arm
  reports rep-1 (COLD map) vs reps-2..N (WARM map) SEPARATELY. Cold first-request
  is negative at every size — never quote a spec win as a first-request win.

## 9. Determinism identity checks (design §3.4)

- tokens_sha identity across knob states is the gate where the geometry is
  deterministic (the <=96k class): tokens_sha across spec on/off, W4 on/off, KV
  tier, and persistent-op on/off at each geometry (the W3 identity the W4 records
  hold in every measured cell).
- **The knife-edge caveat (stamped, not laundered)**: the 140k greedy stream is
  knife-edge across runs (all 4 arm shas distinct at R140_1B; "the RATE is the
  stable quantity"). The 140k-class arms carry the noisy-gate caveat — the RATE
  comparison is the gate, the sha is recorded not gated. The lane stamps which
  class each cell is in.
- Determinism probes are lottery tickets on this stack — never close a causal
  verdict on a single run; intermittent-class claims need n>=2-3 repeated
  sessions per build state (docs/SERVING.md §6.1). The MTP-OFF contract is the
  determinism-sensitive serving cell; the batch profiles keep it.

## 10. Persistent-op B>1 firing census (the §1.2 item-2 verification)

Source-verified emission gate (host tree gate-up-merge @ 3fa2d131d,
src/llama-graph.cpp:2464-2490): the op emits only when
`cparams.moe_persistent && ... && (w_scale==0||1) && n_tokens==1 && n_expert==256
&& n_expert_used==8 && IQ2_XXS gate/up + IQ2_XS down && device-resident`. The
decisive condition for the B>1 question is **`n_tokens == 1`** — the op fires on
SINGLE-token decode. Under an np2 multi-sequence batch decode, whether the
server batches the slots into one forward (n_tokens>1 => op INERT) or
serializes per-slot (n_tokens==1 => op FIRES per decode) is an EMPIRICAL
question, NOT an assumption (design §1.2 item 2; the N-campaign's -0.62%
isolate ambiguity class is what an unverified firing stamp repeats).

- **Firing instrument**: the census runs the np2 batch decode with
  GGML_MOE_PERSISTENT=1 and observes op emission via the tree's op-emission
  logging / a scheduler-debug census (the SCHED_DEBUG class the design names);
  the census output is committed as the firing stamp. If the op does not emit
  under the batch geometry, that IS the finding — the cell is stamped
  REPORT-ONLY with the n_tokens>1 (or serialization) explanation, and the A/B
  ratio is recorded as ratio-class evidence only.
- **Build-state stamp** (the lib/exe split-brain lesson): the persistent-op
  code lives in libggml-sycl.so (moe-persistent symbols; verified linked — the
  .so relinked after moe-persistent.cpp.o), the env-knob string
  GGML_MOE_PERSISTENT lives in llama-context.cpp (the exe side). The census
  records BOTH the lib sha and the knob-read site, never an exe-only grep.
- The op ships DEFAULT-OFF (inherited frozen state, docs/PRODUCT-CONSOLIDATION
  §1); this cell measures, it does not adopt. Its B>1 conversion band is
  DESIGN-STAGE until this cell reports (roadmap §C: "band honestly unknown
  until then").

## 11. Sibling ps-check + attribution (the shared-host discipline, design §3.5)

The host is SHARED with the chunker workstream since 2026-12-15. The ps-check
before EVERY arm launch + probe burst covers BOTH the arc-infer patterns AND the
chunker workstream's runtime signatures: bracket patterns
[l]lama-server [l]lama-bench [l]lama-cli [n]inja [c]make --build [q]uantize
[i]matrix [r]un_convert [k]nob_ab [f]ep2 [s]parse_fa [q]emu-aarch64 [w]ine64
docker (exec|run|start) + chunker-native build signatures ([c]hunker). The w86
jobs were terminated 2026-12-15 but new chunker jobs may appear.
- SELF-exclusion (this campaign's own procs); dockerd running idle = the boot
  system service, NOT sibling activity (attribution: active chunker work =
  container BUILD processes / wine / qemu, not the daemon).
- sibling_active=yes/no stamped per arm; elevated probes get THREE-WAY
  attribution (chunker-native-toolchain / host-neighbor / clean-lane); guest
  swap columns checked too (the CPU-heavy-job-depresses-probes trap). Overlap is
  recorded, not auto-voiding (the bar decides).

## 12. Profile smoke-verify (deliverable 1's host gate)

Before the campaign, each serve-batch profile is smoke-verified on the host:
serve (serving_dev.sh serve / the profile's constructed argv) -> bounded
non-streaming + streaming check -> confirm the CTX-SPLIT semantics hold
(per-slot available ctx == ctx_size / n_parallel, read from the server's
slot-context reporting or a bounded over-ctx request that 400s with the
per-slot value) -> stop (explicit PID, never pkill). A profile that fails the
smoke or whose ctx-split does not hold is fixed before the campaign cites it.
The trivial-kernel preflight (§0) runs before the first smoke serve.

## 13. Stack-pin + build-state resolution rule

- The measurement vehicle is the host tree ~/llama.cpp_mainline (branch
  gate-up-merge @ 3fa2d131d, build-sycl SYCL=ON F16=ON NATIVE=ON Release) — the
  state the ngram/W4 records stamped and the state that carries the persistent
  op + W4 default-ON. The stack stamp records: tree head+branch, binary shas,
  LIB shas (the split-brain lesson), model sha, request body, prompt/config
  inventory, gates, RAM event, power-cap state, preflight result (the ngram
  stack.txt convention).
- If the tree/build has moved since this commit, the A/B ratio is
  same-binary-internal either way; the stamp decides what the record claims
  (the ngram PRE-REG §15 resolution rule). No rebuild is forced for this lane
  unless the persistent-op or W4 knob is found absent (both verified present at
  pre-registration time).

## 14. Record + commit discipline

- results/batch-first/: README.md (verdicts + conversion band + stacking ledger)
  + PRE-REGISTRATION.md (this file) + index.csv (per-arm rows) + raw/<campaign>/
  (one raw file per arm: server log, gen JSONs with draft_n/draft_n_accepted,
  wall files, prompt files + tokcounts, probes, progress, stack, window class,
  w0) + verdict JSONs from the parser — the results/ngram-product/ record
  structure, which this lane mirrors (design §3.7).
- The record grows in MANY SMALL commits; every commit is pushed (branch +
  record = source of truth; a session boundary kills the session, not git).
- Every number carries its workload-class stamp + window-class stamp.
- Honest closes: every unmeasured/dropped class/arm gets an explicit reason
  (time-box, budget wall, server-geometry rejection, missing census) — the
  roadmap's honest-close rule; never laundered (rule-8 style).