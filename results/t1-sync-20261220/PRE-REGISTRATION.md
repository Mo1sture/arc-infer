# PRE-REGISTRATION — T1 sync lane: the user-ratified upstream-sync execution (results/t1-sync-20261220)

Ceremony: these rules are committed BEFORE any measurement data arrives (the
batch-first / engine-ab / prefill-bisect / RELEASE-GATES §0 pre-registration
discipline). Any rule change AFTER data exists is a NEW commit citing the
reason, never an edit of this file.

Lane: results/t1-sync-20261220 — dispatched 2026-12-20 ~22:0xZ (user decision
of record: "GO - dispatch the lane from this session now" for §d-1 T1-sync;
"gate lane sequenced after the sync lane (GPU windows approved as part of it);
T2 deferred"; "leave serving down - I don't need serving for a while").
Host gpu-host (B50). Spec of record: the SYNC PLAN section of
results/prefill-bisect-20261218/README.md §5 (the bisect lane's deliverable):
cherry-pick the T1 XMX/GEMM series (e07f2c6cb + 6e782a1e6 + 399702005 +
ef7927ca1) onto the engine tree, re-baseline the serving anchor, SWITCH the
serving build (rollback-preserving). This lane EXECUTES the switch — it is not
a measure-only lane. The release-gate verification lane is a SEPARATE later
lane (do NOT run the full gate ceremony here; §7 records the RELEASE-GATES
scope decision for a build switch). T2 is deferred per the decision of record.

## 0. Lane-start state (verified pre-data, host git/ssh)

- Engine tree: ~/llama.cpp_mainline on gate-up-merge @ 3fa2d131d (the serving
  tree; build-sycl/bin = the Dec-16 snapshot, bench sha256 0a58d1fe7e90... —
  the recorded serving set). Untracked scratch present (fp16m_e2e_ab.sh,
  out.txt) — pre-existing, not lane-owned, untouched.
- All 4 target SHAs present in the host repo object store (git cat-file -t =
  commit for each; fetched by the bisect lane) — no fetch needed.
- Kept worktrees that MUST SURVIVE the lane (do not remove/modify):
  ~/llama-e2dd959de (#34941 gold artifact), ~/llama.cpp_stockpin (0570c9701 =
  bisect base B), ~/arc-infer-fep2 + r5-src (other efforts). The bisect
  lane's scratch worktrees (~/llama-eng-ab/*) are already gone.
- Host REBOOTED ~21:29Z 2026-12-20 (user-side, during the pause). Stability
  verified pre-lane: load 0.03-0.42 settling; dmesg hung_task/blocked-for = 0
  matches; one boot-time xe line recorded verbatim as anomaly context:
  `[ 6.854166] xe 0000:01:00.0: [drm] *ERROR* PCODE Mailbox failed: -6
  Illegal Command` (boot-time; kernel EXECUTION confirmed by the per-window
  trivial-kernel preflight, not assumed). Device ladder: xe driver bound
  (01:00.0), sycl-ls enumerates B50 under [level_zero:gpu] (compute-runtime
  26.40.40196.15), renderD128 present. Kernel 7.0.0-48-generic, L0 1.34.
- SERVING STATE: llama-server NOT running (user killed ~19:04Z 2026-12-20;
  host rebooted since). Pidfile ~/arc-infer-serving/server-longctx-max.pid
  holds stale 593719 (self-healing: the redeploy script's kill -0 check skips
  a dead pid). renderD128 verified free; re-verified at every window open.
  End-state directive: serving STAYS DOWN (user: "I don't need serving for a
  while") — §6.
- Disk: 25G free / 95% used at lane start. Build guard: >= 8G free before
  configure (build-unit.sh pattern raised from its 6G); kept worktrees are
  NEVER deleted to make room; lane scratch cleanup is this lane's prerogative.
- ccache: 1.0G/5G used, warm from the Dec-16/Dec-18 builds.

## 1. The pick plan (order + conflict-resolution rule)

- Branch: `t1-sync` created FROM gate-up-merge (3fa2d131d) in
  ~/llama.cpp_mainline; checked out in a NEW worktree ~/llama-t1-sync (the
  serving tree stays on gate-up-merge — the 2026-12-18 misfire lesson: lane
  work is never done in the serving tree's checkout).
- Cherry-pick -x in the record's dependency-closed order:
  `e07f2c6cb` (XMX compat layer 1/4, #32728) -> `6e782a1e6` (XMX 2/4 complete
  type support, #32730) -> `399702005` (per-dpas-width device image, #34190)
  -> `ef7927ca1` (grouped_gemm_core, #32733).
- KNOWN conflict (the record's, exactly one): `6e782a1e6` on
  tests/test-backend-ops.cpp ONLY — both HEAD hunks empty (engine file at base
  state; the upstream intermediate test restructuring between B and 6e782a1e6
  is absent). Pre-registered resolution: reproduce the bisect record's
  handling VERBATIM — strip markers, keep theirs verbatim (the bisect
  pick-log.txt resolution text); measurement-neutral because this lane builds
  with GGML_BUILD_TESTS=OFF / LLAMA_BUILD_TESTS=OFF (the resolved file is not
  compiled; flagged: enabling tests later on this adapted tree may need the
  intermediate upstream test commits). Every resolution recorded verbatim
  (hunks, resolution, upstream->pick SHA mapping) in the host pick-log +
  raw/ tree.
- UNEXPECTED conflict rule: if any pick conflicts beyond the record, resolve
  by adapting the ENGINE side around the upstream commit's semantics (never
  silently drop upstream hunks) within the bisect adaptation budget
  (<= 45 min manual hunk resolution per conflict file-set); record verbatim.
  Beyond budget OR semantically ambiguous => BLOCKED class: conflict detail +
  adaptation estimate REQUIRED as the deliverable; a blocked switch IS a
  finding — the record still lands, honestly (never fabricate numbers).
- Resulting stack SHA + per-pick SHA mapping recorded (the bisect stack was
  a8dad79f9 on a detached worktree; this lane's branch t1-sync produces its
  own mapping — the commit CONTENT must match the record's picks).

## 2. Build discipline (the build-unit.sh proven pattern, serving-set scope)

- Configure: setvars nounset-guard MANDATORY (`set +u; source
  /opt/intel/oneapi/setvars.sh; set -u` — the three-prior-lanes trap; a
  bare-shell reconfigure silently drops oneDNN include paths). Flags = the
  bisect build-unit.sh set verbatim (the proven pattern) + the serving
  CMakeCache cross-check: CMAKE_BUILD_TYPE=Release, icx/icpx
  /opt/intel/oneapi/compiler/2026.1/bin, GGML_SYCL=ON GGML_SYCL_F16=ON
  GGML_SYCL_DNN=ON GGML_SYCL_GRAPH=ON GGML_SYCL_HOST_MEM_FALLBACK=ON
  GGML_SYCL_SUPPORT_XMX=ON GGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON
  GGML_SYCL_TARGET=INTEL GGML_CPU=ON GGML_NATIVE=ON GGML_OPENMP=ON
  GGML_BUILD_TESTS=OFF GGML_BUILD_EXAMPLES=OFF LLAMA_BUILD_TESTS=OFF
  LLAMA_BUILD_EXAMPLES=OFF.
- F16=ON verification gate in CMakeCache before trusting any number (the
  silent-FP32 trap — F16=OFF cost ~39% on pp512, the 2026-12-12 addendum).
- Build: FULL build (all default targets — the serving set needs llama-server
  + libs + tools, NOT just llama-bench as in the bisect lane), nice -n 10
  -j3, serialized against measurement windows (never active during an
  acquisition/bench window — the sha256 probe is CPU-bound). rc marker +
  build log + sha256s (llama-server, llama-bench, libggml-sycl.so*) + the
  icpx Release banner + F16 check recorded.
- Build stamps verified before measurement: worktree HEAD = the pick stack,
  the 4 picks present in history (git log), binary shas recorded.
- Delta vs the serving set (pre-registered, documented): the new build has
  tests/examples OFF, so the new bin set will NOT contain test-*/example
  binaries (the Dec-16 serving set has them, LLAMA_BUILD_TESTS=ON era).
  Serving surface unaffected (llama-server + libs + tools); the rollback
  snapshot preserves the old full set.

## 3. Snapshot + rollback rule (BEFORE anything is switched)

- Snapshot the CURRENT serving binary set — the ENTIRE build-sycl/bin tree
  (exe AND every lib*.so*, 135 files / ~216M — the host-ops shared-lib
  lesson: exe-only saving misses the actual swap) — to
  ~/arc-infer-serving/rollback-t1sync-20261220/ + a sha256 manifest of every
  file, BEFORE any switch step.
- The snapshot is KEPT until the switch is verified (post-switch verification
  = §6). Rollback = restore by COPY from the snapshot (never rebuild):
  `rm -rf build-sycl/bin && cp -a rollback-t1sync-20261220 build-sycl/bin`
  + sha256 manifest re-verify against the snapshot manifest. Exact rollback
  path documented in the README.
- The redeploy/launch scripts reference build-sycl/bin/llama-server by path —
  the switch is a bin-content swap, so NO invocation delta is expected
  (verified post-switch: bash -n + path existence + the 32-argv command's
  binary path unchanged). If a delta arises, document the exact new invocation.

## 4. The measurement (bench recipe, window definition, verdict bars)

### 4.1 Bench recipe (byte-identical shape to the bisect anchor)

    llama-bench -m ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
        -ngl 99 -fa 1 -p 512 -n 128 -r 3

NO -ot, NO -c/-ctk/-ctv overrides, NO env knobs (zero-config = the serving
posture), ONE setvars'd parent shell (nounset-guard pattern), per-binary
RUNPATH library isolation (ldd-verified per invocation, recorded in the stack
stamp). The instrument prints ONE aggregated line per test for -r 3 (mean
+/- rep-to-rep sd, UTF-8 ±); the printed MEAN is the verdict quantity (the
bisect lane's convention). Decode-dedicated supplementary arm:
`-p 0 -n 128 -r 3` (pure decode class, REPORT-ONLY — a different geometry
class from the anchor's tg128, never mixed into the anchor-comparison).

### 4.2 Run matrix + the n>=3 / median-min-max-rel-sd requirement

Per cell, n>=3 samples (the dispatch's report requirement: median/min/max/
rel-sd per cell):
- Cell PP (pp512) + Cell TG (tg128, anchor-comparable): THREE independent
  invocations of the §4.1 shape (runs 1-3; each = mean+/-sd over 3 reps = 9
  reps total). Verdict quantity per cell = MEDIAN of the three printed means;
  MIN/MAX + rel-sd (sd of the three means / their mean) reported alongside
  each run's within-run rep-sd.
- Cell TG-PURE (-p 0 shape): three invocations (runs 4-6), REPORT-ONLY class.
- arm_index.csv rows per invocation (position-based-parse caveat respected);
  every invocation carries 3 pre + 2 post probes + sibling ps-stamps at every
  boundary (the per-arm stamps are CAMPAIGN TRUTH; acquisition stamps are
  not).

### 4.3 Window definition

- Window = one run of the lane's window driver (W-smoke, W-bench — §5/§4).
- Probe battery (canonical): `/usr/bin/time -f "%e" bash -c "head -c 1G
  /dev/urandom | sha256sum >/dev/null"`; bands QUIET <= 6.2s / MARGINAL
  <= 12s / else DEGRADED (non-numeric reading = DEGRADED, never laundered).
- Acquisition: poll ~25s cadence until 2 CONSECUTIVE QUIET with sibling
  clear; deadline = window start + 12 min (the bisect lane's pattern; the
  RELEASE-GATES §3.3 180-min ceiling is the outer bound). On deadline:
  PROCEED best-available with an HONEST class stamp.
- Trivial-kernel preflight (real model, `-p 0 -n 8 -r 1`, cap 300s) at every
  window start, before the arms — the wedge-class guard (binding/enumeration
  prove ALIVE, not EXECUTING; extra load-bearing here post-reboot).
- Sibling ps-check bracket patterns per RELEASE-GATES §4.4 (docker/wine/qemu/
  ninja/cmake/make/llama-*/quantize/imatrix/chunk* + self-exclusion);
  sibling_active stamped per invocation; elevated probes get three-way
  attribution.
- Verdict-grade legs require QUIET per-arm stamps + ZERO band excursions +
  the w0-class floor PASS + control gates PASS (§4.5). MARGINAL/DEGRADED
  legs cap that leg's claim at REPORT-ONLY (the cap is stamped PER LEG).

### 4.4 Contamination rule (keep readings, never launder, pre-registered remedy)

- Known class (the bisect record's): first-use JIT compile of the new kernel
  image at the first MoE prefill after a build/switch — rep-1 of a fresh
  binary carries the compile; the driver caches it process-to-process (the
  -b2 re-run came back clean at rel-sd 0.44%). Magnitude-dependent (T1's
  large ESIMD grouped-GEMM image is the expensive class).
- PRE-REGISTERED ABSORBER: the W-smoke window (§5) runs the new build's
  server + a smoke completion BEFORE the bench window — the first MoE prefill
  (JIT compile) is absorbed there; the bench window measures the cached
  state. "A serving restart absorbs this once" (the bisect record's watch
  item, honored by design).
- Remedy if contamination nonetheless shows: a run with within-run rel-sd
  > 10% (the steady-set drift gate, RELEASE-GATES §3.4) OR run-1 mean > 25%
  below the median of runs 2-3 => classified JIT-CONTAMINATED: readings KEPT
  in the record (never laundered), ONE -b2 replacement set (3 more runs,
  same shape) executes and REPLACES the base set in the final verdict
  (max 2 re-run sets per window — the bisect budget); a standing violation
  => rc=3, honest stamp.

### 4.5 Verdict bars + classes (the dispatch's bars, exact)

Reference numbers (committed anchors — CITED, never re-measured):
- Serving anchor: pp512 741.44 +/- 8.73 / tg128 45.16 +/- 0.08
  (results/2026-12-12-host-tuning-baseline/README.md addendum, Dec-13).
- Bisect in-window references: engine baseline 700.13+/-18.36 (W1) /
  730.99+/-18.62 (W1b2) / 734.68+/-10.24 (W2); T1 arm 1065.02+/-4.66 pp512 /
  46.90+/-0.58 tg128 (W1b2, +45.70% / +6.66% vs its in-window engine);
  T2 arm 870.09+/-4.08 / 45.61+/-0.46 (W2); e2dd 1012.68+/-47.67 (W1).
- Engine-ab: engine arm 727.10+/-22.40 / 42.74+/-0.44 in-window.
- Expected class for this lane (the bisect record's sync-plan projection):
  pp512 ~1065 class / tg128 ~46.9 class on this model+geometry; the historical
  serving bands (34.87-36.98 old / 42-45 new tg; <= 741.44 pp) are PRE-series.

Bars (verdict quantity = the §4.2 medians, QUIET-grade legs):

| bar | formula | value |
|---|---|---|
| LEVER (pp512) | median_pp512 >= 1.10 x 741.44 | >= 815.584 (+10% vs the serving anchor, per the dispatch) |
| tg128 regression guard | median_tg128 >= 0.95 x 45.16 | >= 42.902 (the bisect -5% convention) |
| w0-class floor | tg128 >= 40 | RELEASE-GATES §3.1 (GATE_TPS 15 is the looser house floor; 40 is the campaign-class floor) |
| drift gate | within-run rel-sd <= 10% (steady class) | RELEASE-GATES §3.4; rep-1 JIT dip = known class, reported not gated |

Classes:
- **LEVER-CONFIRMED**: pp512 bar PASS AND tg128 guard PASS AND w0 floor PASS
  AND all verdict legs QUIET-grade AND drift gates pass. Cross-check
  (reported, not gated): the numbers vs the bisect T1 arm band (1065.02 /
  46.90) — "reproduces the bisect measurement within window drift" is the
  expected shape.
- **MIXED** (bisect convention): pp512 >= 815.584 BUT tg128 median < 42.902 —
  prefill gain at decode cost; recorded + reported with an adaptation note.
- **SUB-LEVER**: 778.512 <= pp512 < 815.584 (+5..+10%) — recorded, below bar.
- **NOT-CONFIRMED**: pp512 < 778.512 (< +5% vs anchor — null within noise).
- **REPORT-ONLY cap**: any leg whose per-arm stamps are MARGINAL/DEGRADED.
- **BLOCKED**: pick conflict beyond §1 budget OR build failure — conflict/
  build detail + estimate REQUIRED; the record still lands.
- Exit codes (house convention): 0 ran / 2 DEFERRED / 3 standing band
  violation / 4 device-suspect.

### 4.6 Same-window discipline note (the cross-window caveat, stated honestly)

The dispatch sets the verdict bars against the COMMITTED serving anchor
(741.44 / 45.16, Dec-13 era) — that is the user-ratified bar and it is what
this pre-reg gates on. The bisect pre-reg's stricter same-window rule (a
suspect arm benched against an in-window baseline arm) is NOT instantiable
here by design: serving is DOWN per user directive and the old set is
snapshotted-but-not-re-benched (the dispatch: "cite, never re-measure" the
anchors). The honest consequence, recorded pre-data: cross-window absolutes
carry the window-drift class the bisect lane measured (+4.3% engine-baseline
drift W1->W1b2, ~±5% measurement resolution) — a LEVER-CONFIRMED at +10%
bar with an expected ~+43% margin is robust to that drift class; a borderline
result (< +20%) would be stamped with this caveat. The in-window engine
references (730.99 / 43.97) are cited as the reference band, never mixed in.

## 5. Revalidation + smoke (per the method, pre-registered)

- Config revalidation: scripts/serving_config.py validate on the host
  working-copy profile (~/arc-infer-serving/serve-longctx-max.yaml — copied
  into raw/ first) + the repo frozen profile serve-longctx.yaml + self-check
  + the test suite (scripts/test_serving_config.py). Geometry checks on the
  launch script's argv: ctx 286720, np1, q8_0 KV (cache-type-k/v), PLE
  -ot per_layer_token_embd=CPU, slot-save-path, port 8080, the 32-argv
  command's binary path.
- W-smoke window (model-load smoke on the NEW build, pre-switch): QUIET
  acquisition -> trivial-kernel preflight -> start the new build's
  llama-server (from the worktree build dir) with the 32-argv geometry ->
  /health 200 + body {"status":"ok"} + geometry lines (n_ctx_slot, listening)
  + a bounded smoke completion (temperature 0, cache_prompt=false) -> STOP
  (explicit PID) -> renderD128 free confirmation. This smoke ALSO absorbs the
  first-use JIT (§4.4). If the smoke fails: STOP-AND-REPORT (the switch does
  NOT proceed on a build that cannot serve; a failed switch is a finding).
- Post-switch verification smoke (§6): the same start/health/stop cycle run
  on the SWITCHED set (build-sycl/bin/llama-server) — the switched target is
  read back through its real consumer before the lane claims success.

## 6. The switch + the serving-stays-DOWN end state

- Switch procedure (only after a LEVER/MIXED-class verdict OR an honest
  BLOCKED report — the switch decision is recorded either way): (1) verify
  the rollback snapshot + manifest intact; (2) replace build-sycl/bin
  contents with the new build's bin (the swap is a build/config swap, NOT a
  service restart — serving is DOWN per the user directive and STAYS down);
  (3) verify: new-set sha256 manifest == the build output's manifest (byte
  identity carries the §5 smoke result onto the switched set), the §5 config
  revalidation re-run post-swap, the rollback snapshot intact, the redeploy
  script path check (no invocation delta expected); (4) post-switch
  verification smoke (§5 pattern) on the switched set; (5) document the exact
  rollback path + the bin-set delta (tests/examples absent).
- End state (user directive): serving DOWN at lane exit — llama-server NOT
  running; renderD128 verified clear; pidfile state documented as-run (stale
  593719 retained with a documented-stale note OR updated — either is valid
  if documented; the redeploy script self-heals a stale pidfile). Windows/
  downtime reported AS-RUN (serving was down before and after the lane; the
  smoke intervals are logged as UP-intervals, not downtime — the bisect
  lane's downtime accounting does not apply; the honest quantity is the
  window totals + the smoke up-intervals).

## 7. RELEASE-GATES scope decision for a build switch (read + followed)

docs/RELEASE-GATES.md §0 scopes the gate ceremony to the PRODUCT-SURFACE
release stamp: "the pre-release verification state for the product-surface
release (the 4 frozen profiles + the operator-doc set + the packaging
recipe)"; the release stamp is only stamped after Gates A-C pass. THIS lane
is a serving-BUILD switch, not a product-surface release: no profile,
operator-doc, or packaging-recipe change rides it (the frozen profile set is
untouched by the bin swap). Decision (pre-data):
- Gate A (zero-config UNSET-arm census) + Gate B (determinism sessions):
  OUT OF SCOPE at switch time (no product-surface surface change; the full
  ceremony belongs to the release-gate lane the user sequenced AFTER this
  one). Recorded as a scope decision, not a laundered skip.
- Gate C (§3 window discipline) IS in scope and IS instantiated here: the
  probe battery + bands, per-arm 3-pre+2-post stamps, acquisition rule +
  deadline, w0-class floor (tg128 >= 40), control gates (drift <= 10%),
  violator re-run budget, the §4.3 stamp inventory pattern in raw/, the §4.4
  sibling ps-check + honest-close rule. The §4.3 stamp files are committed
  per the precedent (stack.txt, arm_index.csv, probes.log,
  sibling_stamps.log, window_class.txt, preflight logs, pick/build logs,
  snapshot manifests).
- The release-gate lane (later, user-sequenced) inherits this lane's record
  + the switched build state as its input.

## 8. Artifacts + commit/PR discipline

- Host: ~/upstream-reverify/t1-sync/ (pick-log.txt verbatim, build log + rc +
  stamps, window trees w-smoke/w-bench with the §7 stamp inventory,
  stack.txt, the rollback snapshot + manifest at
  ~/arc-infer-serving/rollback-t1sync-20261220/).
- Repo: results/t1-sync-20261220/{PRE-REGISTRATION.md (this file — FIRST
  commit), README.md (verdict + numbers + pick/resolution log + switch/
  rollback documentation + windows/downtime as-run + anomalies verbatim),
  raw/run-20261220/ (host tree copies)} + the docs/PLAN.md OUTCOME entry
  appended AT EOF (the OUTCOME-last-at-EOF discipline).
- Commit sequence on branch results/t1-sync-20261220: pre-reg FIRST, then
  work commits, lane-close LAST. Push to origin (Gitea
  http://gitea-host:3000, admin/arc-infer; Authorization header built as
  'to'+'ken '+token split literals in python — never f-string-interpolated);
  PR via the Gitea API (base master). DO NOT self-merge. DO NOT run
  scripts/censor_public.sh. DO NOT push to the github remote.
- Timebox ~8h from dispatch. Prefer several small ssh calls over one giant
  script; commit pre-reg + snapshots EARLY so progress survives failures.