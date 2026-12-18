# results/engine-ab-20261218/ — engine-tree vs master-era same-window A/B: serving-build migration verdict

**Record**: same-window A/B of the UD serving model at the anchor geometry on
host gpu-host (Intel Arc Pro B50): (a) the custom engine tree
(gate-up-merge @ 3fa2d131d) vs (b) the master-era build e2dd959de that
already exists on the host — byte-identical bench commands in ONE
GPU-exclusive window — to decide whether a $0 serving-stack migration
(engine tree -> master-era build) is indicated.

STATUS: campaign run-20261218 COMPLETE (rc=0 both arms, rc lane=0). Window
QUIET end-to-end (15/15 probes 3.53-3.76s, zero excursions). Serving
restored + verified (PID 247265, /health {"status":"ok"}, smoke completion
served). Decision-rule outcome: **NO MIGRATION** (primary decode -22.02%
for the master-era build) with a salient SECONDARY finding (prefill +42.05%
for the master-era build — recorded as a follow-up candidate, never flips
the primary alone per the pre-registration). The lane measured and
recommended; it did NOT switch the serving build.

## 1. Verdict tables

### 1.1 The A/B (same window, identical commands, QUIET per-arm stamps)

| arm | build stamp | tg128 (mean +/- rep-sd) | pp512 (mean +/- rep-sd) | rc | wall | window class (3 pre + 2 post) |
|---|---|---|---|---|---|---|
| A-engine (3fa2d131d) | `build: 3fa2d131d (13016)` | **42.74 +/- 0.44** | **727.10 +/- 22.40** | 0 | 28s | QUIET (3.61/3.53/3.59 pre, 3.60/3.56 post) |
| B-e2dd (e2dd959de) | `build: e2dd959de (13409)` | **33.33 +/- 0.67** | **1032.88 +/- 3.20** | 0 | 31s | QUIET (3.62/3.60/3.62 pre, 3.76/3.54 post) |

Instrument note: this llama-bench version prints ONE aggregated line per
test for `-r 3` (mean +/- rep-to-rep sd) — the printed mean IS the verdict
quantity; the printed sd is the rep spread (no per-rep lines are emitted by
the instrument). Rep-spread check vs the 10% drift gate: engine tg128 1.0%,
engine pp512 3.1%, e2dd tg128 2.0%, e2dd pp512 0.3% — ALL PASS (the engine
pp512 sd 22.40 is the widest reading in the lane; reported as-is).

### 1.2 Decision-rule outcome (pre-registered, PRE-REGISTRATION.md §2, committed pre-data)

delta% = (e2dd - engine) / engine * 100; bands: >= +5% RECOMMEND-migration /
(-5%, +5%) NO-MIGRATION-null / <= -5% e2dd-worse-record-and-close.

| metric | engine | e2dd | delta | band | outcome |
|---|---|---|---|---|---|
| **tg128 (PRIMARY)** | 42.74 | 33.33 | **-22.02%** | <= -5% | **e2dd WORSE -> record + close; NO MIGRATION; engine tree stays** |
| pp512 (SECONDARY) | 727.10 | 1032.88 | **+42.05%** | >= +5% | RECOMMEND-class signal on pp alone — per pre-reg "a pp-only signal never flips the primary verdict alone" -> recorded as a follow-up candidate (below), NOT a serving switch |

### 1.3 Reference-band cross-checks (recorded, never mixed — the same-window rule)

- Engine arm tg128 42.74 +/- 0.44 is IN the quiet control class 42-45:
  -0.20 vs the w0 42.94 anchor (batch-first), -2.42 vs the 45.16 f16-avx2
  anchor — the engine arm reproduces its historical anchor band in this
  window (window-health evidence, same-era comparison).
- Engine arm pp512 727.10 vs the 741.44 anchor: -1.9% (same band).
- e2dd tg128 33.33 sits BELOW every historical UD band (old quiet 34.87-
  36.98; new quiet 42-45) — the decode regression is real, not a window
  artifact (and both arms shared the SAME QUIET window, so it is not a
  regime artifact either).
- e2dd pp512 1032.88 is a NEW measurement above the ALL-TIME UD band ceiling
  (741.44) by +39.3% — first time any build has measured above ~800 on this
  model (the #34941 gold run's 801.39 was the VAL model, a different
  artifact — cross-reference only).

## 2. Attribution: code, not flags

- **CMakeCache GGML_* diff (engine vs e2dd, stack.txt)**: 4 lines, ALL inert
  cache-entry drift from the newer upstream CMake — e2dd-only entries
  `GGML_HEXAGON_STUB:BOOL=OFF`, `GGML_SYCL_XMX_EMULATION:BOOL=OFF`,
  `GGML_VULKAN_SHADERC_SHARED:BOOL=OFF` (new options, default-off/inert;
  XMX_EMULATION=OFF means the new knob's default = no behavior change) +
  engine-only `GGML_VULKAN_SPIRV_INCLUDE_DIR:PATH=` (VULKAN=OFF in both).
  EVERY effective flag identical: GGML_SYCL=ON, GGML_SYCL_F16=ON,
  GGML_SYCL_DNN=ON, GGML_SYCL_GRAPH=ON, GGML_SYCL_HOST_MEM_FALLBACK=ON,
  GGML_SYCL_SUPPORT_XMX=ON, GGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON,
  GGML_SYCL_TARGET=INTEL, GGML_NATIVE=ON, GGML_CPU=ON, Release, icx/icpx
  2026.1 (both trees). **Attribution caveat discharged: the measured delta
  is attributable to CODE (tree lineage), not build flags.**
- **Library isolation verified structurally**: each binary's absolute RUNPATH
  resolves its OWN libggml-sycl (readelf pre-data + ldd at run time in
  stack.txt: engine -> llama.cpp_mainline/build-sycl/bin, e2dd ->
  llama-e2dd959de/build-sycl/bin); no LD_LIBRARY_PATH crossed the builds.
- **What the delta IS**: the engine tree carries the custom decode-path work
  (production fused-router +7.4% verdict-grade class, INT2 DPAS, the
  gate-up-merge lineage) absent from the upstream base (which PREDATES
  #34164); the master-era build carries ~250+ commits of upstream SYCL work
  (b12992-era base -> b13258-151) including prefill-path improvements the
  engine tree never received. The -22% decode / +42% prefill split is the
  expected shape of that trade, measured.
- **Knob-set drift visible in the runs' own env dumps** (recorded as-is):
  engine prints `GGML_SYCL_SPARSE_FA: 1` + `SPARSE_FA_T: 1` + `TOP_K_MASK: 1`
  (the #90 zero-config default-ON posture, as shipped); e2dd prints
  `GGML_SYCL_SPARSE_FA: 0` (knob present, default OFF) + `LIGHTNING_INDEXER:
  0` and lacks the T/TOP_K_MASK knobs. Both arms ran ZERO-CONFIG (no env
  knobs set); W4 sparse-FA is inert at this geometry's 512-token context
  (MIN_KV=8192 class) on either tree — the anchor A/B is not W4-confounded.
  Build-number drift in the stamps (13016 vs 13409) = tree-base age, expected.

## 3. Provenance (stack.txt, LIVE-collected at run time — never pinned from docs)

| field | arm A (engine) | arm B (master-era) |
|---|---|---|
| tree | ~/llama.cpp_mainline | ~/llama-e2dd959de (worktree) |
| HEAD | 3fa2d131d171704e8fd6f807923d9cd3c678ec89 | e2dd959dea2a65f86019e6e99ad0c593d58eded1 |
| branch/describe | gate-up-merge (heads/gate-up-merge) | tags/b13258-151-ge2dd959de ("sycl: bring scalar transpose to SYCL (#34236)") |
| bench mtime | Dec 16 05:00 (Dec-16 snapshot restored by the #34941 control lane; cp -a preserves the snapshot mtime — task expectation read 05:01, 1-min delta reported as-is) | Dec 18 06:07 (matches "built 2026-12-18") |
| bench sha256 | 0a58d1fe7e905727... | 3b4d19fe9c99a72c... |
| libggml-sycl sha256 | 6cfcaf1b416650a5... (.so.1.2.0) | 1fdfa6312a3dc14f... (.so.1.3.0) |
| build stamp (run output) | `build: 3fa2d131d (13016)` | `build: e2dd959de (13409)` — IDENTICAL to arthw's stamp (#34941 gold run), provenance-confirmed |
| flags | CMakeCache: Release + icx/icpx 2026.1; effective GGML_* set identical to arm B (section 2) | same |

Shared: model Qwen4-35B-A3B-UD-IQ2_XXS part 00001-of-00002 (sha prefix
514843cfeff9b3d6, 11,876,524,128 B, Dec 6); kernel 7.0.0-48-generic; device
Intel Arc Pro B50 (17095M gmem, driver 1.18.40196+15, 1 SYCL device — the
run-output device table is identical in both arms); host load 0.30 at stop.

## 4. Exact commands (byte-identical; only the binary path differs)

```
# arm A (engine):
~/llama.cpp_mainline/build-sycl/bin/llama-bench \
  -m ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
  -ngl 99 -fa 1 -p 512 -n 128 -r 3
# arm B (master-era):
~/llama-e2dd959de/build-sycl/bin/llama-bench \
  -m ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
  -ngl 99 -fa 1 -p 512 -n 128 -r 3
```

Recipe resolution (PRE-REGISTRATION.md §1, committed pre-data): the w0
anchor instrument (scripts/batch_first_campaign.sh:406-408, the 42.94 cell)
and the 45.16 baseline (host baseline_index.csv row `-ngl 99 -fa 1 -p 512
-n 128`) use the identical bare flag set — NO `-ot` (the bench records never
used it; `-ot per_layer_token_embd=CPU` is the SERVING-stack placement flag;
on the bench path the full-split PLE tensor is TENSOR_READ_LAZY ->
CPU_Mapped regardless), no -c/-ctk/-ctv, no env knobs. The conservative
canonical fallback (+ -ot) was NOT triggered — the recipe is unambiguous.

## 5. Window discipline (Gate C instantiation — as-run, never laundered)

- Probe battery (canonical): `/usr/bin/time -f "%e" bash -c "head -c 1G
  /dev/urandom | sha256sum >/dev/null"`; bands QUIET <=6.2s / MARGINAL
  <=12s / DEGRADED.
- Acquisition: 2 consecutive QUIET at 07:19:05Z (3.62/3.63; 32s after the
  12-min deadline opened — deadline never approached). window_class.txt
  carries the acquisition log (NOT campaign truth — the per-arm stamps are).
- Per-arm stamps: 3 pre + 2 post per arm, ALL QUIET (arm A 3.53-3.61, arm B
  3.54-3.76); post-window battery 3.60/3.62/3.63 QUIET. Zero band excursions
  in the entire lane -> VERDICT-GRADE eligible (no REPORT-ONLY cap).
- Sibling ps-stamps at every boundary (pre-stop, acq x2, pre-preflight,
  per-arm pre/post, post-battery): ONLY qemu-ga (guest agent) + idle dockerd
  (boot service) on every stamp — no chunker/wine/qemu-aarch64/ninja/cc1plus/
  llama-* activity (bracket patterns incl. the chunker workstream's runtime
  signatures; self-exclusion: stamps taken when this lane's bench is not
  running). sibling_active=no on every arm.
- Trivial-kernel preflight (real model, -p 0 -n 8 -r 1): rc=0 before the
  arms (the wedge-class guard; the device had run both builds ~1h prior in
  the #34941 lane).
- Timeline (UTC): stop 07:18:26 -> device free 07:18:33 -> acquisition
  07:19:05 -> preflight rc=0 07:19:21 -> arm A 07:19:21-07:20:08 -> arm B
  07:20:18-07:21:08 -> post battery -> restart healthy 07:21:42. Serving
  downtime ~3m16s of the 45-min budget; total lane wall ~3.5 min.

## 6. Anomalies + honest closes (reported as-is, never laundered)

1. **The split verdict itself** (primary decode -22% / secondary prefill
   +42% in the SAME QUIET window, same command, rc=0/rc=0): a real tree
   delta, not an artifact — both arms shared the window and reproduced their
   respective historical bands (engine arm IN the 42-45 control class; e2dd
   pp512 far above, e2dd tg128 far below, every band). The pre-registered
   rule is categorical on the primary: NO MIGRATION.
2. **Engine pp512 rep-sd 22.40 (3.1% spread)** — the widest reading in the
   lane (e2dd pp512 sd 3.20 / 0.3%); within the 10% drift gate either way;
   the rep-1 warmup-dip class is plausible but NOT separable (the instrument
   prints aggregates only) — reported, not explained away.
3. **Engine bench mtime Dec 16 05:00 vs the task expectation 05:01** — a
   1-minute delta; the binary IS the Dec-16 snapshot (restored by the #34941
   control lane via cp -a, which preserves the snapshot mtime; sha256
   recorded above). Recorded, not laundered.
4. **Engine tree carries 2 untracked sibling-lane files** (fp16m_e2e_ab.sh,
   out.txt — stack.txt records them): another workstream's leftovers; the
   bench binary is sha-pinned, so they do not affect the measurement.
5. **Knob-set drift in the env dumps** (section 2): engine SPARSE_FA
   default-ON + T/TOP_K_MASK knobs; e2dd SPARSE_FA default-OFF + LIGHTNING_
   INDEXER knob — code-lineage deltas, inert at the 512-ctx geometry either
   way; both arms ran zero-config (the serving posture).
6. **Deep-context secondary SKIPPED** (PRE-REGISTRATION.md §4, decided
   pre-data): no llama-bench deep-ctx recipe (-c ~140000 + q8_0 KV) exists
   in results/batch-first/ records — their 140k cells are llama-server
   prompt-based arms; the kv-q4 record's `-p <ctx>` depth form is a
   different record/geometry. Recipe ambiguous/absent -> skip per the
   mission rule; honest close, not a budget casualty.
7. **Cross-era reference caution**: the e2dd pp512 +39.3%-over-ceiling claim
   is a cross-era comparison (reference band only — the VERDICT is the
   same-window delta, per the same-window rule). Tonight's VAL-model runs
   (master-era tg128 32.53 on the non-fitting VAL artifact) are a different
   model/regime — cross-reference only, never mixed.

## 7. Migration recommendation (the lane's deliverable)

**NO MIGRATION for the serving stack** — the engine tree stays the serving
build: single-stream serving is decode-bound, and the master-era build's
tg128 is -22.02% (33.33 vs 42.74) in the same QUIET window where the engine
arm reproduced its anchor band. The flags are identical (section 2), so this
is a clean code-lineage verdict.

**Recorded follow-up candidate (NOT a serving switch)**: the master-era
build's +42.05% pp512 (1032.88, above the all-time band) is a real upstream
prefill gain across the base gap. If a future product posture ever weights
TTFT/prefill (e.g. long-prompt agentic serving), a commit-bisect lane over
the b12992-era -> b13258-151 SYCL prefill changes would quantify the lever
and feed the engine tree's upstream-sync plan. Until then it is recorded,
not actioned (the lane measures and recommends; it does not switch).

Had the rule fired RECOMMEND (it did not), the pre-registered migration list
stands as the follow-up scope: serving-config revalidation (launch argv +
frozen profile set re-pointed, geometry re-verified), deep-ctx cells
re-measured on the new build (q8_0 286,720 frontier class), smoke, the
provenance/release-stamp re-pin (PACKAGING tree pin + anchor build id), and
the Gate A/B/C re-run per docs/RELEASE-GATES.md.

## 8. Serving restoration (verified)

- Stop: PID 240955 SIGTERM, stopped ~3s; renderD128 free confirmed; screen
  serve-longctx quit+wiped (the proven control-prefix-r1.sh template; the
  lane script carried the EXIT-trap restart guard throughout).
- Restart: 07:21:42Z, HEALTHY after ~20s — NEW PID 247265 (pidfile updated),
  /health 200 body {"status":"ok"} (verified twice: in-lane + independently
  post-lane), smoke completion served ("The capital of France is" -> 4 sane
  tokens, finish_reason=length), screen session re-established
  (247249.serve-longctx), server log shows the smoke request processed.
- The serving binary is UNCHANGED (engine tree, fingerprint b13016-3fa2d131d
  in the smoke response) — the lane made no serving-config changes.
- Total serving downtime: ~3m16s (07:18:26 -> 07:21:42 UTC).

## 9. Artifacts

- Host: ~/upstream-reverify/engine-ab/ (driver + run-20261218/
  + driver.log) — the full stamp tree: stack.txt, progress.log, probes.log,
  window_class.txt, sibling_stamps.log, arm_index.csv, preflight.log,
  arm-A-engine.log, arm-B-e2dd.log, summary.txt.
- Repo: raw/run-20261218/ (the same tree, copied) + PRE-REGISTRATION.md
  (the committed pre-data decision contract) + this README.
- Reproduction: host `bash ~/upstream-reverify/engine-ab/run_engine_ab.sh`
  (detached pattern) under the same rules; the OUT dir is date-tagged so a
  re-run never clobbers this window's evidence.