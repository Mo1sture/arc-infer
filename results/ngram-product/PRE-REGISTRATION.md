# PRE-REGISTRATION — ngram-product campaign decision rules (committed BEFORE data)

Ceremony: these rules are committed before any measurement data arrives (the
recorded pre-registration discipline; template: results/bf16-gemv-pr34671/README.md
decision-rules block + results/ngram-spec/ protocol). Any rule change after data
exists must be a NEW commit citing the reason, never an edit of this file.

## 0. Infrastructure event stamps (pre-data facts, verified live)

- **RAM event**: guest RAM 9.4G -> 16G, user-pulled 2026-12-16; guest rebooted
  ~03:50Z. Verified live 03:57Z: MemTotal 15778504 kB, swap 36863 MB (0 used),
  xe bound (0000:01:00.0), dmesg wedge count 0, zero stale procs, 43G disk free.
  Effect: the page-cache-churn blocker that depressed the 2026-12-15 probe
  readings (9.4G guest) is RELAXED — QUIET windows more attainable.
- **Stack pins re-verified LIVE post-reboot** (never pinned from docs):
  kernel 7.0.0-48-generic; libze1 1.34.0-1~26.04~ppa1; libze-intel-gpu1
  26.40.40196.15-1~26.04~ppa1 (= the ngram record's stack.txt pins — no drift).
- **Power cap state (RECORD ONLY — host-side tuning is user-owned, do not change)**:
  /sys/class/powercap exists but is EMPTY in the guest (intel_rapl modules loaded,
  no device node) — the host PL1 state is NOT readable from the guest. The
  2026-12-12 record: BIOS PL1 12W/128s base, 15W runtime value set via
  powercap-set on the KVM HOST; the 03:50Z event was a GUEST reboot (host did
  not reboot), so the host runtime value is unaffected unless the host rebooted
  independently (not verifiable from inside). Recorded, not changed.
- **GPU preflight discipline**: after the build resolves, RUN a trivial kernel
  (real model, short generation) before any measurement — the recorded
  wedge-class trap: binding + enumeration prove the device ALIVE, not that
  kernels EXECUTE. Post-reboot + post-idle is exactly the TIMEOUT-wedge risk
  class (2026-12-11 record); the preflight is the ladder's last rung.

## 1. Probe battery + window classes (canonical, band-comparable)

- Probe command (the ngram campaign's canonical battery — band-comparable with
  results/ngram-spec/): `/usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom
  | sha256sum >/dev/null"` (elapsed seconds).
- Bands (dispatch-stated, = results/bf16-gemv-pr34671/README.md pattern):
  **QUIET <=6.2s, MARGINAL <=12s, else DEGRADED**. (The ngram script's older
  4-band awk used 8.7/13.0 — superseded here by the dispatch bands; noted for
  cross-record comparability.)
- Per-arm class stamps = CAMPAIGN TRUTH: every arm carries 3 pre + 2 post
  probes. QUIET arm = all 5 readings <=6.2s; MARGINAL = all <=12s; else DEGRADED.
  Acquisition stamps (window_class.txt) are NOT campaign truth — per-arm stamps
  are (the recorded mid-campaign-degradation rule).
- Verdict-grade product claims require QUIET per-arm stamps with ZERO band
  excursions; MARGINAL/DEGRADED arms are reported with their honest class and
  cap the claim at REPORT-ONLY for that leg.

## 2. Window acquisition + deadline rule

- Acquisition: poll the probe at ~30s cadence until **2 CONSECUTIVE** readings
  <=6.2s with sibling clear (the W2-amend pattern; the ngram campaign's
  12-consecutive is the stricter precedent — 2-consecutive is the minimum
  viable bar, and the per-arm stamps decide truth anyway).
- Deadline: acquisition start + **180 min** (the ngram campaign's WAIT_MINUTES).
  On deadline: PROCEED with the best available window (lowest probe class
  achieved) and stamp its class HONESTLY (results/bf16-gemv-pr34671/ rule 2 is
  the template — never launder, never hide). If the best available is DEGRADED,
  the campaign still runs (ratio-class evidence; the 2026-12-08 recast precedent:
  ratios robust, absolutes depressed) but every product claim caps at
  REPORT-ONLY until a QUIET window exists.
- Exit codes (ngram precedent): 0 = ran; 2 = DEFERRED; 3 = band violation
  (standing, after the pre-registered re-run); 4 = device-suspect.

## 3. Control anchors + gates (per window)

- **W0-class control anchor per window**: llama-bench -p 512 -n 128 -r 1, no
  spec, SAME metric class as the campaign (tg rate — the pp-class anchor
  silently shifts the gate, recorded rule). Floor: tg128 >= 40 t/s (the ngram
  campaign's W0_FLOOR; quiet control class 42-45; cross-check vs the 45.16±0.08
  f16-avx2 baseline and the ngram record's w0 45.09). w0 < 40 => REPORT-ONLY cap.
- **Control gates per leg**: ctrl arm t/s >= 15 (GATE_TPS, ngram precedent) AND
  rep-to-rep drift <= 10% (the rep-1 JIT/warmup dip spread class; ngram precedent).
- Violator re-run: ONE pre-registered re-run per violator arm (suffix -b2,
  replaces its base in the final set — the ngram parser's convention), max 2
  re-runs per campaign; a standing violation => rc=3, never laundered.

## 4. Flip gate (per workload-class x config — the merged record's, pre-registered)

RECOMMEND-ON iff **all-rep ratio >= +3% AND min-excl >= +3% AND verdict-grade**
(QUIET per-arm stamps, w0 gate PASS, control gates PASS). Below bar => NEUTRAL
(report the band); negative or collapse => OFF guidance. min-excl = the
one-at-a-time ctrl-exclusion leg (the merged record's parser convention).
Verdict quantity = all-rep mean across mirrored passes; the steady set
(reps 2-3) is reported separately as the warm number (rep 1 carries the JIT
dip in BOTH arms — the merged record's convention).

## 5. Same-window rule

Same-window A/B ratios ONLY. The merged record's numbers (results/ngram-spec/)
are the REFERENCE band; every verdict in this record is computed from THIS
campaign's own ctrl arms in THIS window. Cross-era absolutes are never mixed
(the era-stamp rule); where the two eras disagree, the disagreement is
recorded, not averaged.

## 6. Vehicle + request discipline (the merged record's, carried)

- Vehicle: llama-server, ONE instance per arm (fresh server = fresh ngram map —
  the warm-map artifact control), REPS=3 bounded generations for short-ctx
  campaigns (S/N), REPS=2 for prefill-dominated long-ctx arms (L — cost rule
  below), n_predict=128 (the tg128 decode class) for S/N arms, n_predict=256
  for L arms (bounded; prefill dominates wall time at long ctx).
- Request body stamped per arm: temperature=0, seed=1234, cache_prompt=false
  (the measurement-posture discipline — the MTP attribution record's
  experimental-variable lesson; serving posture differs and is stamped as such
  in the profile design).
- Server launch geometry (S/N arms): --jinja -ngl 99 --ctx-size 4096 -fa on
  --cache-type-k f16 --cache-type-v f16 -np <1|2> + the arm's spec flags.
  L arms: --ctx-size <leg> (32k/96k/140k ladder) + the L workload prompt.
- Model: Qwen4-35B-A3B-UD-IQ2_XXS part 00001-of-00002 (the project's standard
  bench vehicle), -ngl 99 (body VRAM-resident; PLE rows lazy-read host mmap —
  the full-split topology fact).
- Configs (the merged record's flag set, verbatim):
  ctrl = no spec flags; def = --spec-type ngram-mod (tree defaults 24/48/64 =
  --spec-default); treo = ngram-mod 48/2/128 (PR #22168 config); k4v =
  ngram-map-k4v (12/48/1); short = ngram-mod 16/4/7 (the MTP_DV fused class —
  not re-measured here except where noted; the merged record covers it).

## 7. Workload classes (stamped per leg; prompts FIXED at this commit)

- **P1 prose** (the merged record's, verbatim): "Explain in detail how
  speculative decoding works in LLM inference servers, including draft models,
  verification, and acceptance. Be thorough and use examples." — diverse prose,
  the neutral class.
- **P2 code/verbatim-echo** (verbatim): the Fibonacci reproduction prompt from
  scripts/ngram_spec_ab.sh (the +253% class; model copies the prompt's source
  lines — #33299's class).
- **P3 JSON tool-calls** (verbatim): the JSON-only assistant prompt from
  scripts/ngram_spec_ab.sh (the collapse class).
- **P4 style-following** (NEW class, defined here): formulaic-style excerpt +
  "write entry 004" continuation task — the model must follow a strong
  syntactic pattern with divergent content (between P2's verbatim echo and P1's
  diversity). Exact prompt text committed in scripts/ngram_product_ab.sh at
  campaign-script commit time (BEFORE any P4 data exists).
- **L agentic-long-context** (NEW, the treo-class territory): synthetic
  semi-repetitive agentic transcript builder (scripts/ngram_longctx_prompt.py):
  repeating tool-call/tool-result/observation block structure with bounded
  variation, sized to (ctx - margin) tokens, verified against the server
  /tokenize endpoint before each arm; the generation task = continue the
  transcript pattern (the ngram map's long-key matching territory). HONESTY
  LABEL (stamped on every number): "synthetic semi-repetitive agentic-style
  proxy — measures the mechanism (long-key match + verify-batch at long ctx),
  NOT a real 100k-token agent trace" (the real-class claim of PR #22168's
  author stays attributed to him; this lane measures what the budget allows).

## 8. Arm matrix (fixed; scope-reduction ladder if the time-box bites)

Campaign S (short-ctx class matrix, ctx 4096, REPS=3, n_predict=128):
  p2-ctrl, p2-def, p2-treo (re-verify the win class in this era/window)
  p1-ctrl, p1-treo (neutral class + warm-map artifact re-stamp)
  p3-ctrl, p3-def (JSON collapse class + detection stats)
  p4-ctrl, p4-def, p4-treo (style-following — the new class)
  = 10 server arms. k4v/short NOT re-measured (the merged record covers them;
  noted as REFERENCE in the matrix).

Campaign L (long-context treo class — deliverable 2):
  KV/VRAM arithmetic committed BEFORE measurement (section 9).
  ctx 32k:  l32-ctrl, l32-def, l32-treo   (REPS=2: cold + warm map stamp)
  ctx 96k:  l96-ctrl, l96-treo            (REPS=2)
  ctx 140k: l140-ctrl, l140-treo          (REPS=1 cold; frontier check —
            budget-permitting; W4-ext measured 140k x1 servable)
  = 7 arms. If the 140k load fails (VRAM/KV wall), record the wall + the last
  servable size honestly (no extrapolation beyond measurement).

Campaign N (np2 stacking — deliverable 3):
  First: does the server accept -np 2 + --spec-type ngram-mod at all? (If it
  errors/refuses, THAT is the finding — record + profile-design consequence.)
  ctx 4096:  n4-ctrl, n4-def (2 concurrent streams, both P2 prompt)
  ctx 32k:   n32-ctrl, n32-def (the W4-FIRING class — the real interaction
             test; W4 default-ON zero-config since PR #90)
             n32-def-w4off (GGML_SYCL_SPARSE_FA=0 caller override — isolates
             W4's contribution under spec; the override-wins semantics)
  = 5 arms. Quantities: per-slot t/s (each response's own timings) + aggregate
  (sum) + acceptance.

Scope-reduction ladder (pre-registered, in order — if the window/time-box
bites, drop from the TOP; every dropped class gets an honest close):
  1. l140-* (frontier check), 2. n32-def-w4off, 3. p4-treo, 4. l96-* ,
  5. p1-treo (warm-map re-stamp falls back to the merged record's artifact).
  NEVER dropped: p2-ctrl/p2-def (the win-class re-anchor), l32-ctrl/l32-treo
  (the treo-class core), n4-ctrl/n4-def (the stacking core).

## 9. Long-context KV/VRAM arithmetic (committed BEFORE measurement)

Sources: docs/SERVING.md §5.1 (KV+indexer ~= C x 25 KiB; 0.26 GiB @8k,
3.5 GiB @140k), docs/QWEN4-SEMANTICS.md §7, results/sparse-fa-w4-ext/ (the
servable-frontier record: total-KV >196,608 <=262,144 tokens; servable
32k x2/x4, 64k x2, 96k x2, 140k x1, 8k x8/x4; honest closes: 140k x2 + np8/16
cells NOT servable on 16 GB), model body 11.05-11.06 GiB VRAM-resident (part 1),
PLE table 10.7 GiB host-resident mmap (part 2), B50 gmem 16.7-17.1 GiB (LZ view).

Arithmetic (f16 KV, the campaign's cache types):
- 32k tokens  ~= 0.78 GiB KV+indexer  -> body+KV ~= 11.9 GiB: fits with margin.
- 96k tokens  ~= 2.34 GiB             -> ~= 13.5 GiB: fits (W4-ext measured
  96k x2 servable => x1 trivially fits).
- 140k tokens ~= 3.42 GiB             -> ~= 14.6 GiB: W4-ext measured 140k x1
  SERVED — the frontier check is whether THIS campaign's server geometry
  (spec flags + --jinja) loads at 140k.
- Guest RAM 16G: PLE 10.7 GiB mmap + part-1 page cache (11.4 GiB file) exceed
  RAM together — but PLE reads are sparse/lazy and the W4-ext frontier was
  measured on the 9.4G guest, so RAM is not the KV wall (VRAM is). The 16G
  upgrade relieves the probe/page-cache churn, not the device budget.
- W4 sparse-FA (default-ON, #90) fires at the 32k+ class (the W4-ext census:
  ns2=150 fires @32k np2; 2k inert) — the L/N-32k arms run WITH W4 on
  (zero-config product state); the w4off arm isolates it.
Wall rule: measure what the budget allows; if the treo class's real territory
(~100k-token agentic context per PR #22168's author) exceeds what loads here,
document the wall with the arithmetic + the measured frontier — never
extrapolate the 3-7x claim beyond measured sizes.

## 10. Warm-map stamping discipline (deliverable 4 — the guardrail)

- Every arm reports rep-1 (COLD map: fresh server, map built from the prompt)
  vs reps-2..N (WARM map: the map learned in rep 1 persists in the server
  instance — the merged record's artifact class) SEPARATELY in the record.
- Product guidance keys on FIRST-REQUEST (cold) numbers unless a profile
  explicitly declares a warm serving cache; a serving profile that enables
  spec on a persistent instance MUST stamp both (the profile-design rule).
- The P1-treo warm-map artifact (merged record: +15.03% all-rep driven by
  reps 2-3; first-request ~= neutral) is RE-STAMPED under this window's
  discipline (p1-treo arm) and the stamping rule is productized from it.

## 11. np2 stacking verdict rule (deliverable 3)

For each ctx class, spec-vs-ctrl under np2 (aggregate + per-slot):
- **STACKS** iff np2-def aggregate >= 1.03 x np2-ctrl aggregate AND per-slot
  decode >= 0.8 x the np1-ctrl per-slot rate (no collapse class).
- **NEUTRAL** iff the aggregate ratio is within +/-3%.
- **NEGATIVE** iff < 0.97 x.
- The W4 contribution under spec = n32-def vs n32-def-w4off (the isolate arm);
  recorded as an additive/contribution note, not a verdict of its own.
- Server-geometry findings (e.g., spec+np2 rejected, slot serialization) are
  findings, recorded with the log line — they reshape the profile design.

## 12. JSON-collapse detection (deliverable 4)

- P3 arms collect the server-log draft stats (acceptance, drafted/generated
  counts) per rep. The merged record's reference: JSON acceptance 0.500,
  +0.74% neutral, the escape-token class-break (#33299).
- Detection rule (DATA-DERIVED, labeled HEURISTIC unless n>=2 windows back
  it): a candidate collapse-class detector = acceptance < 0.6 OR mean draft
  length < 8 tokens WITH no speedup — fitted to the P3 stats collected here +
  the merged record's; the rule is recorded as guidance (operator-facing),
  never as a verdict-grade claim on one window.

## 13. Sibling ps-check + attribution (the shared-host discipline)

- Bracket-pattern ps-check before EVERY arm launch + probe burst:
  [l]lama-server [l]lama-bench [l]lama-cli [n]inja [c]make --build [g]ate_up
  [q]uantize [i]matrix [r]un_convert [k]nob_ab [f]ep2 [s]parse_fa [q]emu-aarch64
  [d]ocker [w]ine + chunker-native build signatures (the 5.45 chunker sharing
  is LIVE again per the 2026-12-15 directive; the w86 probe jobs were
  terminated 2026-12-15 but new chunker jobs may appear).
- SELF-exclusion (the ngram script's pattern); dockerd running idle = the boot
  system service, NOT sibling activity (attribution: active chunker work =
  container BUILD processes / wine / qemu, not the daemon).
- sibling_active=yes/no stamped per arm; elevated probes get three-way
  attribution (chunker-native-toolchain / host-neighbor / clean-lane); guest
  swap columns checked too (the CPU-heavy-job-depresses-probes trap).

## 14. Timeouts + wedge guard

- Server health wait: 420s (ngram precedent). Generation timeout: 300s (S/N),
  1200s (L arms — long-ctx prefill dominates). Arm timeout: 600s (S/N),
  1800s (L).
- Wedge guard: 2 consecutive health FAILs => abort rc=4 (device-suspect);
  D-state + frozen log + never-healthy => abort fail-fast (the recorded
  wedge-guard rule), never burn each arm's full envelope on a dead device.
- Build-phase probes are housekeeping, NOT window-quality evidence (the
  bf16-lane rule); measurement windows are acquired after the build finishes.

## 15. Stack-pin resolution rule (the tree/build state)

- The input record's stack section: tree ~/llama.cpp_mainline @ 3fa2d131d
  (branch gate-up-merge), build-sycl (SYCL=ON F16=ON NATIVE=ON Release).
- The tree has since moved 3 commits forward (fused-ops stage-3 engine changes
  + fp16m knob-OFF commit) and the build-sycl binary/lib provenance is MIXED
  (exe mtime 2026-12-14 03:45 vs the fp16m lib build 07:10 — the recorded
  lib/exe split-brain class). Resolution (pre-registered): check out the
  RECORDED state (3fa2d131d) and rebuild build-sycl incrementally (ccache);
  time-box 60 min. FALLBACK (if the rebuild over-runs or fails): measure on
  the then-current state with an HONEST provenance stamp (commit shas, lib
  shas, knob states verified at source: GGML_SYCL_FP16M default OFF, the
  fused-ops delta's scope) + the w0-anchor gate as the behavioral-equivalence
  check. The A/B ratio is same-binary-internal either way; the stamp decides
  what the record claims.
- The stack stamp (stack.txt convention) records: tree head+branch, binary
  shas, LIB shas (the lib/exe split-brain lesson), model sha, request body,
  prompt/config inventory, gates, RAM event, power-cap state, preflight result.

## 16. Record + commit discipline

- results/ngram-product/: README.md (this record) + PRE-REGISTRATION.md (this
  file) + index.csv (per-arm rows) + raw/ (one raw file per arm: server log,
  gen JSONs, probe excerpts) + the campaign scripts in scripts/ (committed
  before the campaigns run).
- The record grows in MANY SMALL commits; every commit is pushed (branch +
  record = source of truth; a session boundary kills the session, not git).
- Every number carries its workload-class stamp + window-class stamp.
- Honest closes: every unmeasured class/arm gets an explicit reason (time-box,
  budget wall, server-geometry rejection) — the roadmap's honest-close rule.
