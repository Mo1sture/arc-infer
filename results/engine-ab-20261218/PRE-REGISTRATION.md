# PRE-REGISTRATION — engine-tree vs master-era same-window A/B (decision rules committed BEFORE data)

Ceremony: these rules are committed BEFORE any measurement data arrives (the
batch-first / RELEASE-GATES §0 pre-registration discipline). Any rule change
AFTER data exists is a NEW commit citing the reason, never an edit of this file.

Lane: results/engine-ab-20261218 — 2026-12-18, host gpu-host (B50),
user-authorized serving downtime, total window budget <= 45 min.

## 0. Mission

Decide whether a $0 serving-stack migration (engine tree -> master-era build)
is INDICATED on the UD serving model at the anchor geometry, by a same-window
A/B in ONE GPU-exclusive window:

- arm A (engine): ~/llama.cpp_mainline — branch gate-up-merge
  @ 3fa2d131d171704e8fd6f807923d9cd3c678ec89 (custom engine branch: RT
  indexer, INT2 DPAS, gate+up merge commits; upstream base PREDATES #34164),
  bench binary = the Dec-16 snapshot bytes (restored by the #34941 control
  lane; mtime + sha256 recorded in stack.txt at run time).
- arm B (master-era): worktree ~/llama-e2dd959de — HEAD
  e2dd959dea2a65f86019e6e99ad0c593d58eded1 (tags/b13258-151-ge2dd959de,
  "sycl: bring scalar transpose to SYCL (#34236)"), bench binary built
  2026-12-18 (output stamp 'build: e2dd959de (13409)' per the #34941 gold
  run; mtime + sha256 recorded at run time).

Both binaries already exist — NO rebuild (task constraint). Provenance is
recorded, not assumed: stack.txt carries git HEAD/branch/describe, binary
mtime + sha256 (bench AND libggml-sycl), the CMakeCache GGML_* diff with the
attribution caveat (code vs flags), and each run's own 'build:' stamp.

## 1. The bench recipe (resolved from the repo records BEFORE data)

The anchor recipe is UNAMBIGUOUS in the records — both anchor cells used the
identical command:

- w0 control anchor (results/batch-first/, the 42.94 cell): the instrument
  scripts/batch_first_campaign.sh w0_anchor() runs `llama-bench -m $MODEL
  -r 3 -ngl 99 -fa 1 -p 512 -n 128` with MODEL =
  ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf (script lines 19,
  406-408).
- the 45.16 f16-avx2 anchor (results/2026-12-12-host-tuning-baseline/
  addendum): the host baseline_index.csv row reads
  `...fa_on,-ngl 99 -fa 1 -p 512 -n 128,b12992-18-g653ee8573,...` (REPS=3
  via run_baseline.sh; the arm log header carries the same flag set).

=> BOTH arms get the byte-identical command line (only the binary path
differs):

    llama-bench -m ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
        -ngl 99 -fa 1 -p 512 -n 128 -r 3

Flags NOT used, and why (disclosure):

- NO `-ot per_layer_token_embd=CPU`: neither bench record used it (the w0
  instrument has no BENCH_EXTRA in the anchor line; the 45.16 index row is
  the bare flag set). `-ot` is the SERVING-stack PLE placement flag (the
  serving argv carries it); on the bench path the full-split PLE tensor is
  TENSOR_READ_LAZY -> CPU_Mapped in ANY topology (the recorded full-split
  fact), so -ot is placement-neutral for this geometry. The conservative
  canonical fallback (+ -ot) is NOT triggered — the recipe is unambiguous.
- NO -c / -ctk / -ctv overrides: the anchor recipe never set them (llama-bench
  defaults; the serving geometry's q8_0 KV is a server-side concern, not part
  of the bench anchor).
- NO env knobs on either arm (zero-config posture = the serving posture; the
  engine tree's W4 default-ON fires at >=8k KV classes only — inert at this
  geometry's 512-token context; identical treatment for both arms).

Env parity: ONE setvars'd parent shell (the nounset-guard pattern,
control-prefix-r1.sh), no per-arm LD_LIBRARY_PATH into either build dir —
each binary's absolute RUNPATH resolves its OWN libggml-sycl (verified by
readelf at pre-data time: engine RUNPATH -> llama.cpp_mainline/build-sycl/bin,
e2dd -> llama-e2dd959de/build-sycl/bin; ldd re-verified in stack.txt at run
time). Library isolation is structural, not env-dependent.

## 2. Pre-registered decision rule (BEFORE data)

Verdict quantity per arm: the MEAN tg128 across the -r 3 reps (per-rep values
+ the steady set reps 2-3 also reported; the rep-1 JIT/warmup dip is a known
symmetric class present in BOTH arms — reported, not gated). Delta:

    delta% = (mean_tg128_e2dd - mean_tg128_engine) / mean_tg128_engine * 100

- delta >= +5%      => RECOMMEND migration follow-up. What migration would
                      require (the list the verdict carries): serving-config
                      revalidation (launch argv + the frozen profile set
                      re-pointed at the e2dd build, geometry re-verified);
                      deep-ctx cells re-measured on the new build (the
                      q8_0 286,720 frontier class); smoke (serve/smoke class);
                      provenance / release-stamp re-pin (PACKAGING tree pin +
                      anchor build id); the Gate A/B/C re-run per
                      docs/RELEASE-GATES.md.
- -5% < delta < +5% => NO MIGRATION — null result, honest close.
- delta <= -5%      => e2dd WORSE — record + close (engine tree stays).
- pp512: the SAME rule applied as a SECONDARY quantity (reported alongside;
  a pp-only signal never flips the primary verdict alone).

Window honesty: per-arm classes recorded AS-RUN (3 pre + 2 post probes;
QUIET <= 6.2s / MARGINAL <= 12s / else DEGRADED). If a window is bad the
verdict is STILL categorical — the same-window A/B delta is attributable
(both arms measured in one window); the ABSOLUTES get flagged (cross-era
comparison against the 45.16 / 42.94 reference band is reported, never mixed;
where eras disagree, the disagreement is recorded, not averaged).

Arm failure: rc != 0 => ONE pre-registered re-run per arm (suffix -b2,
replaces its base in the final set, base row kept in the index); both rc != 0
=> rc=2 DEFERRED with the reason (a valid stamped outcome, never laundered).
Device-suspect (preflight fail / wedge signature) => rc=4 + restart + report.

The lane MEASURES and RECOMMENDS — it does NOT switch the serving build
(no serving-config changes beyond the authorized stop/restart).

## 3. Window discipline (the Gate C instantiation, RELEASE-GATES §3)

- Probe battery (canonical, band-comparable):
  `/usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null"`.
- Bands: QUIET <= 6.2s, MARGINAL <= 12s, else DEGRADED.
- Acquisition: poll ~25-30s cadence until 2 CONSECUTIVE <= 6.2s readings with
  sibling clear; deadline = stop + 12 min (the 45-min total window budget
  bounds acquisition); on deadline PROCEED with the best available window and
  stamp its class HONESTLY (never launder, never hide).
- Per-arm stamps = CAMPAIGN TRUTH: 3 pre + 2 post probes per arm + sibling
  ps-stamps at both arm boundaries (bracket patterns covering BOTH the
  arc-infer signatures and the chunker workstream's: docker/wine/qemu/ninja/
  cc1plus/llama-server/llama-bench/llama-cli/quantize/imatrix/chunk*; self-
  exclusion — stamps are taken at arm boundaries when this lane's bench is
  not running).
- Trivial-kernel preflight (real model, `-p 0 -n 8 -r 1`, 300s cap) after the
  stop and before the arms — the wedge-class trap (binding/enumeration prove
  ALIVE, not EXECUTING; the device ran both builds ~1h prior in the #34941
  lane, but the post-idle wedge class is recorded and the guard is cheap).

## 4. Deep-context secondary cell — SKIP decision (pre-data, honest close)

The task's optional secondary (deep-ctx A/B, e.g. llama-bench -c ~140000 with
q8_0 KV) requires a recipe findable in results/batch-first/ records. SEARCH
RESULT (pre-data): the batch-first deep cells (b1-140k, b2-140kq8) are
llama-SERVER prompt-based arms, NOT llama-bench -c/-ctk recipes; no
llama-bench deep-context form exists in that record (the kv-q4 record's
`-p <ctx> -n 128 -r 1` depth-probe form is a different record/geometry).
=> the recipe is AMBIGUOUS/absent => SKIP per the mission rule, recorded
here as the honest close (the 45-min window budget independently bounds
scope; the anchor-geometry A/B is the deliverable).

## 5. Artifacts

- Host: ~/upstream-reverify/engine-ab/ (stack.txt, progress.log,
  probes.log, window_class.txt, sibling_stamps.log, arm_index.csv,
  preflight.log, arm-*.log, summary.txt).
- Repo: results/engine-ab-20261218/{README.md (the record), PRE-REGISTRATION.md
  (this file), raw/ (key logs copied from the host tree)} + the docs/PLAN.md
  OUTCOME entry appended at EOF.

## 6. Serving-restore contract

Stop/restart per the proven template (~/upstream-reverify/control-prefix-r1.sh:
pidfile SIGTERM wait loop, screen -X quit + wipe, restart via
launch-longctx-max.sh, health-wait loop). DONE criterion: /health returns 200
with body {"status":"ok"} + PID file updated + a small smoke completion. If
the server cannot be restored: STOP-AND-REPORT (not a footnote).