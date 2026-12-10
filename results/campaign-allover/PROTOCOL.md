# campaign-allover — ALL-ON composite verdict-grade campaign: PROTOCOL

> **READINESS NOTE (plain English — read this first).** The campaign package is
> BUILT and DRY-RUN-VALIDATED, off-host, on branch `feature/campaign-allover-prep`
> (PR pending; nothing merged). What exists: a detached-launch driver
> (`scripts/campaign_allover_launch.sh`), a gate/verdict parser
> (`scripts/campaign_allover_parse.py`), the MTP serving legs
> (`scripts/campaign_allover_serving_legs.sh`), and dry-run evidence under
> `results/campaign-allover/dryrun/` proving the parser reproduces three
> prior campaigns' RECORDED verdicts exactly (fep1 +1.8%, w2e2e +15.7%,
> mtpdv leg1 +4.1% / leg2 −4.4%) and that the launcher's window gate opens on
> a quiet probe sequence and DEFERs on a degraded one. **What the GPU child
> does first: §7 (T+0 execution checklist)** — preflight the two trees +
> builds + model (~10 min, no window needed), copy the three scripts to the
> host, dry-run the gate once against the committed fake probe logs (30 s),
> then launch detached and poll the markers. The campaign needs ONE quiet
> window; if none appears within the box budget it records **DEFERRED** (a
> valid stamped outcome — never a degraded stamp) and can be re-gated in the
> next window with a fresh `OUT=`. Nothing here depends on the W2-amendment
> child's outcome: the W2 knob is simply ON (explicitly, per arm) in the
> all-on build. The decision number this campaign produces is the Phase 2
> exit-anchor re-decision material: **where the engine ACTUALLY stands vs the
> stock pinned baseline with every landed lever on, in ONE build** (≥2×
> incumbent ≈ 85 t/s class question).

**Date**: 2026-12-10 · **Prep-only child** (off-host; no GPU, no host writes) ·
**Base**: master `a963646` (the sparsefa item-4 merge) ·
**Question**: the composite exit-anchor number — stock pin vs all-levers-on,
one quiet window, verdict-grade or DEFERRED.

---

## 1. The levers (all in the engine tree; states from the records)

| lever | kind | knob | default | prior verdict (record) |
|---|---|---|---|---|
| router-fused op | compile-time (engine-op 5-patch series, `c0589dc8c` lineage) | `GGML_ROUTER_FUSED` (=0 forces eager; patch 0004 sets `cparams.fused_router = true` before the env override — **the campaign sets it explicitly per arm, never relies on the default**) | — | **+7.4%** tg128 VERDICT-GRADE quiet (results/2026-12-09-engine-op/ + quiet-campaign §4) |
| F-EP1 MMVQ IQ2_XXS dot restructure | **compile-time only — NO runtime knob** (`3f185857e`) | — | — | **+1.8%** t/s + tok/J 2.05→2.10 VERDICT-GRADE (results/kernel-fep1/) |
| TOP_K_MASK SYCL kernel (W2) | compile-time kernel + runtime knob (`848682f12`) | `GGML_SYCL_TOP_K_MASK` | 1 (`ggml_sycl_get_env(..., 1)`; =0 → pre-W2 fallback chain) | **+15.7%** tg128 VERDICT-GRADE **but degraded-window band 8.7–9.6 s** — amendment re-stamp pending (results/kernel-sparsefa-impl/ §4) |
| MTP fused draft-verify (item 3) | compile-time kernel + runtime knob (`324f4e7c2`) | `GGML_SYCL_MTP_DV` | 1 (=0 → stock grouped path) | leg1 **+4.1%** / leg2 **−4.4%** VERDICT-GRADE quiet (results/kernel-mtpdv-impl/) |

**Not levers here (deliberate, recorded):** `GGML_SYCL_SPARSE_FA` stays at tree
default (OFF; W1 measured NEUTRAL single-stream, results/kernel-sparsefa-impl/
§3.4) · graph capture stays OFF (KEEP-OFF solidified, quiet-campaign §6.8) ·
W3 determinism compaction rides in the tree (correctness-class, perf-inert at
bench ctx — the sparse path is inert below the 5120 gate).

**All-on build** = engine tree `~/llama.cpp_mainline` @ `feature/kernel-sparsefa`
tip `848682f12` (W2 on W3 `1ca329986` on item-3 `324f4e7c2` on F-EP1
`3f185857e` on the engine-op lineage) with the runtime knobs set explicitly
(`GGML_ROUTER_FUSED=1 GGML_SYCL_TOP_K_MASK=1`; MTP_DV per serving arm) +
F-EP1 compiled in. **Stock reference** = `~/llama.cpp_stockpin` @ `0570c9701`
(finished build-sycl — the bisect-step-2 rebuild, the 12-08 quiet-baseline
tree).

## 2. Reference-arm decision + rationale (the confound decision)

**PICKED: the stock pinned build** (`~/llama.cpp_stockpin` @ `0570c9701`,
finished build-sycl). Rationale:

1. **It IS the pre-lever baseline.** `0570c9701` = `b12992` + docs-only commit =
   the BASE of the engine-op 5-patch series (engine-patches-sparsefa/README.md;
   quiet-campaign §6.7), and the engine tree descends from it — so the two-build
   delta is the lever series itself, not an arbitrary older tree. The two
   candidate references the brief offers ("stock pinned build" OR "pre-lever
   engine-tree control") therefore converge on ONE object; the stockpin
   worktree already carries the finished build (zero build cost inside the
   scarce GPU box — the alternative, a fresh pre-lever engine-tree build, costs
   ~49 min inside the window-wait, and the fep1 control snapshot is
   post-engine-op, i.e. not pre-lever at all).
2. **The anchor band is calibrated on this exact tree.** The ≥34.9 t/s
   healthy-class floor comes from the 12-08 quiet-window baseline
   (34.87–36.98, stamped `b12992-1-g0570c9701` — results/2026-12-08-quiet-window-baseline/)
   → the window-health anchor gate (§5) is directly comparable to the control
   arm it gates. (The 42.41 machine-best was the patched tree, same era — the
   anchor is a WINDOW check, not an expectation on the stock arm's value.)
3. **Same-tree env-knob A/B is still used wherever possible** (the brief's
   preference): the E0 side (engine tree, runtime knobs OFF) gives a
   **zero-binary-delta** A/B for the two runtime levers (legA3), and the
   serving legs toggle MTP_DV on the same all-on binary (legB1, the mtpdv
   pattern). F-EP1 has no knob → the two-build comparison is UNAVOIDABLE for
   it; the arm matrix brackets it (legA2) instead of hiding it (§3 confounds).

## 3. Arm matrix + the confound list (two-build comparison — explicit)

### 3.1 Bench leg A (the headline; fa_on convention `-ngl 99 -fa 1 -p 512 -n 128 -r REPS`)

One invocation yields BOTH the `pp512` and `tg128` rows (the 42.41 machine-best
/ ≥34.9 band / W0-control convention — the decision metric is **tg128**, the
exit-anchor class is a decode rate; pp512 is recorded secondary and is the
expected-NEUTRAL prefill diagnostic: all four levers are decode-path, so a
large pp512 move flags a confound). Sequence in ONE quiet window (S/E1 order =
C,T,C,T,C,T = the fep1 MIRRORS=2 "2 mirrored passes" pattern; the E0
decomposition bracket is interleaved at mid-campaign so the same-binary lever
split shares the window — the mtpdv shared-arm precedent, where the fused arms
fed both legs):

```
S-1(anchor), E1-1, S-2, E0-1, E1-2, E0-2, S-3, E1-3
```

| side | build | env | measures |
|---|---|---|---|
| `S-*` | stock pin 0570c9701 | none (stock env; S-1 doubles as the window anchor) | the baseline |
| `E0-*` | engine tree | `GGML_ROUTER_FUSED=0 GGML_SYCL_TOP_K_MASK=0` (F-EP1 still compiled in — no knob) | tree-delta + F-EP1 bracket |
| `E1-*` | engine tree | `GGML_ROUTER_FUSED=1 GGML_SYCL_TOP_K_MASK=1` | **all-on** (MTP_DV inert on bench — no spec args, WI-0 census) |

Legs (parser-computed, each with its own control-bracket drift gate):
- **legA1 `S` vs `E1` — THE COMPOSITE HEADLINE** (the exit-anchor decision
  number; 3 controls + 3 treats).
- **legA2 `S` vs `E0`** — tree-delta + F-EP1 (two-build, confounded — see below).
- **legA3 `E0` vs `E1`** — the runtime-lever split (router-fused + TOP_K_MASK),
  **SAME BINARY, zero confound**. Additivity check: if legA1 far exceeds the
  composition of legA2+legA3 (and the per-lever priors), a tree-delta confound
  is suspected — the parser reports all three ratios side by side for exactly
  this reading.

### 3.2 Serving leg B (all-on build; bounded-gen protocol stamped)

`scripts/campaign_allover_serving_legs.sh` — the mtp_dv_impl_e2e.sh pattern:
server per arm, explicit-PID stop, REPS=3 bounded generations, request body
**stamped on every arm** (`prompt=<fixed 33-word instruction> n_predict=256
temperature=0 seed=1234 cache_prompt=false` — the attribution lesson: these
are experimental variables; the body is byte-identical to the mtpdv e2e so
legB2 is directly comparable to its −4.4% prior BY CONSTRUCTION):

```
pass 1: mtpdv1-1, mtpdv0-1, nomtp-1
pass 2: mtpdv0-2, mtpdv1-2, nomtp-2   (mirror)
```

- `mtpdv1-*` = MTP-on + `GGML_SYCL_MTP_DV=1` (the all-on posture) ·
  `mtpdv0-*` = MTP-on + `GGML_SYCL_MTP_DV=0` (same-binary G6 control) ·
  `nomtp-*` = no spec flags (MTP_DV inert, stamped uniform).
- **legB1** `mtpdv0` vs `mtpdv1` — the fusion prize on the composite build
  (prior +4.1%); **legB2** `nomtp` vs `mtpdv1` — **the LEG2 value question**
  (prior −4.4% VERDICT-GRADE, protocol-specific — results/kernel-mtpdv-impl/;
  re-asked here on the all-on build, prior cited as the comparison anchor).
- Acceptance captured per arm from the server log (`draft acceptance = X
  (A/G)`, LAST line — the mtpdv regex); V-D output-preservation (mtpdv1 vs
  nomtp content per pass) recorded either way (hypothesis check, not a gate).

### 3.3 tok/J on every decode arm (leg C — folded in)

1 Hz `energy2_input` pkg-rail sampler per arm (the fep1/mtpdv/quiet-campaign
convention); tok/J = t/s ÷ mean pkg W over the arm window (whole-window-mean
estimate, decode-phase bracketing deferred, raw CSVs archived — as in every
prior campaign). Card rail (`energy1_input`) recorded alongside. Computed by
the parser for EVERY arm (bench + serving).

### 3.4 The confound list (explicit — the two-build comparison)

| # | confound | bound / mitigation |
|---|---|---|
| 1 | **Tree-delta beyond the 4 levers** (W3 compaction, op registration / gated-emission restructure with the op OFF, serial-guard + hparams fixes — all ride in the engine tree) | legA2 brackets it (S vs E0); the additivity check (§3.1) flags a composite that far exceeds legA2+legA3 composition; W3 is perf-inert at bench ctx (sparse path inert < 5120 n_kv) |
| 2 | **Build-artifact delta** (two worktrees/build dirs; stockpin recipe = bisect-step-2 reproduction of the mainline recipe: Release + icx/icpx + GGML_SYCL/F16/DNN, GRAPH/HOST_MEM_FALLBACK/LZ/XMX = tree defaults) | T+0 checklist step 1 DIFFS both CMakeCache.txt GGML_* options (recorded in `OUT/cmake_diff.txt`; a mismatch = recorded confound, not silently proceeded); launcher stamps BOTH sides' binary+lib sha256 (`bin_sha256.txt`); incremental-build state = no known perf effect (recorded, unmeasured) |
| 3 | **F-EP1 not separable within a build** (compile-time, no knob) | its contribution rides in legA2; the prior isolated verdict (+1.8% verdict-grade) is the cross-check; legA1 is the decision number regardless |
| 4 | **MTP_DV inert on the bench leg** (llama-bench carries no spec args — WI-0 census) | by design: leg A measures router+F-EP1+TOP_K_MASK; MTP_DV is measured on leg B only (recorded, so nobody reads leg A as "all four") |
| 5 | **Router-fused default ambiguity** (patch 0004 defaults `fused_router=true`; quiet-campaign §6.7 recorded "env-gated OFF by default … unset") | resolved by construction: the knob is set EXPLICITLY per arm (=1/=0), stamped in `arm_index.csv` env column + `stack.txt`; effective-config verification is the T+0 census step (optional) — never rely on the tree default |
| 6 | **Stock-arm TOP_K_MASK state** (whether 0570c9701 carries the op/emission is not settled from the records) | either way the stock arm measures the pinned baseline AS-IS (op present without the SYCL kernel → probe-disable → fallback chain = pre-W2 behavior; absent → no emission). Optional T+0 census (one `SCHED_DEBUG=2 -v -p 0 -n 4` dump per binary, node counts recorded in `OUT/census.txt`) — diagnostic, never a gate |
| 7 | **Window/era mixing** | same-window A-B-A interleaving + mirrored passes + per-arm probes + drift gates; kernel/CR/model shas stamped once at T+0 for BOTH arms |
| 8 | **Convention delta vs the per-lever priors** (priors used `-p 0 -n 128` empty-prompt tg128; this campaign uses the fa_on `-p 512 -n 128` arm — the 42.41/≥34.9/W0-anchor convention, and the only one yielding pp512 in the same arm) | the tg test decodes from an empty prompt in this llama-bench build either way (sparsefa §3.1 finding) → tg128 values are convention-comparable; the composite is NOT predicted to equal the product of the priors (different windows/eras — the W2 prior is a degraded-band number pending amendment); it is the decision number in its own right |
| 9 | **Mid-campaign window degradation** | per-arm pre/post probes; the parser classifies each leg's window from its own arm probes worst-class-wins with the campaign record; contaminated legs → DEFERRED (data kept), re-gate in the next window with a fresh `OUT=` |

## 4. Gates (pre-registered; dry-run-validated — §8)

| gate | rule | class |
|---|---|---|
| G1 floor | every control arm tg128 ≥ `ABORT_TPS` (15) | fep1/w2e2e/mtpdv class |
| G2 drift | control bracket drift `(max−min)/mean×100` ≤ `DRIFT_MAX` (10%) | fep1/w2e2e/mtpdv class |
| G3 window | the leg's arm probes + the campaign window record are **QUIET** (probe ≤ 6.2 s) | NEW — this campaign is quiet-only |
| G4 anchor | the first stock arm (S-1) tg128 ≥ `ANCHOR_TPS` (34.9) in the same window | NEW — the W0 pattern |
| DEFERRED rule | if NO leg reaches verdict-grade-in-quiet → campaign verdict **DEFERRED** — never a degraded stamp | NEW — the decision-grade window rule |

Separation diagnostics (reported, not gates — the mtpdv cross-pass pattern):
cross-pass direction agreement (>5 pp spread flag), treat-mean vs control
bracket. Extraction: leading-numeric regex (`tg128[^0-9]*([0-9.]+)`) — the
"± dev" tail never reaches `float()` (the fused_perf_ab.sh:52 lesson: a gate
that misfires on a healthy reading burns a scarce quiet window).

## 5. Window protocol (decision-grade — quiet windows ONLY)

- **Probe**: sha256-1GB (`head -c 1G /dev/urandom | sha256sum`, `/usr/bin/time
  %e`). Bands (parser + launcher share the constants): **QUIET ≤ 6.2 s** (the
  W0-stamped quiet band is 5.3–6.2 s; the floor is the observed band edge —
  a faster probe is a QUIETER window, accepted and recorded; 6.2–8.0 =
  MARGINAL; > 8.0 = DEGRADED — the W2-amendment degraded band was 8.7–9.6 s,
  the 12-08 contended era 9–16 s). MARGINAL and DEGRADED void verdicts.
- **Gate loop**: window OPENS after `CONSEC_QUIET` (2) consecutive QUIET
  probes (the quiet-campaign S0 pattern); budget `WINDOW_BUDGET` (default 30
  probes @ `WINDOW_PROBE_INTERVAL` 60 s ≈ 30–45 min of gating — set it to
  fill the box); invalid/empty readings are treated as NOT-quiet (a failed
  probe never opens a window). Budget exhausted → **rc=2 DEFERRED** +
  `DEFERRED.txt` (a valid stamped record — re-gate in the next window).
- **Anchor gate**: S-1 runs FIRST after the window opens; its tg128 must be
  ≥ 34.9 t/s (the healthy class — the W0 pattern: "control tg128 = 42.09 …
  healthy band ≥ 34.9 quiet"). Fail → **rc=3 ANCHOR-FAIL**, stop, no verdicts
  (the window is inference-depressed despite quiet sha256 probes — the two
  gates are independent by design; data kept for inspection).
- **Per-arm probes** pre/post every arm → `probes.csv` (epoch,label,value);
  the parser classifies leg windows worst-class-wins; gate-loop/campaign-pre
  probes precede the window and are excluded from the campaign-window class
  (validated in the dryrun evidence).
- **NO degraded-window verdicts, full stop** — this is the exit-anchor
  decision number; a degraded stamp is worse than no stamp (the S2
  amplification lesson: contention inflated the router effect +29–34% vs the
  honest +7.4%; the graph claim +10–15% was window-inflated and refuted).

## 6. Decision rules AFTER the campaign (the parser reports the band; the USER decides)

From `verdict.json` (`all_on_mean_tg128` + `decision_class` + the leg ratios):

- **≥ ~85 t/s class (≥2× the 42.41 incumbent)** → exit-anchor re-decision
  material: the composite build stands at the 2×-incumbent class → the user
  re-decides the Phase 2 exit anchor.
- **~50–60 class** → the bar needs **F-EP2-class different-arithmetic work +
  batch-serving sparse FA** (decision material for the user: the single-stream
  sparse-FA envelope is already measured NEUTRAL — results/kernel-sparsefa-impl/
  §3.4 — the batch/multi-user regime is the UNMEASURED W4/W5-class prize).
- **60–85** → above the 50–60 bar, below the exit anchor → recorded; user decision.
- **< 50** → below class → further kernel work needed; record + defer.
- Leg B reading (serving posture): legB2 vs the −4.4% prior answers whether
  MTP is worth it on the composite build (the open product question); legB1
  re-anchors the MTP_DV fusion prize (+4.1% prior) on the all-on build.
- **DEFERRED** (rc=2/3) → no decision material this window; re-gate next
  window (fresh `OUT=`); the record says DEFERRED, honestly.

## 7. T+0 execution checklist (the GPU child — exact order)

**Phase 0 — preflight (NO window needed; ~10–15 min; do this as soon as you
have the box, before any window-wait):**

1. **Engine tree**: `git -C ~/llama.cpp_mainline status --short` (record;
   expect clean or ?? out.txt) · branch `feature/kernel-sparsefa` ·
   `git merge-base --is-ancestor 848682f12 HEAD` (W2) and the same for
   `1ca329986` (W3), `324f4e7c2` (item-3), `3f185857e` (F-EP1) — all must
   pass. If the amendment child committed on top, that is FINE (the knobs
   must still exist — step 3 checks).
2. **Stock tree**: `~/llama.cpp_stockpin` HEAD = `0570c9701` +
   `build-sycl/bin/{llama-bench,llama-server,libggml-sycl.so.1.2.0}` exist.
   If the build is MISSING → rebuild NOW (49-min recipe, bisect-step-2:
   Release + icx/icpx + GGML_SYCL/F16/DNN, tree defaults for
   GRAPH/HOST_MEM_FALLBACK/LZ/XMX) — never inside a quiet window.
3. **Engine build currency + knob presence in the BUILD TREE** (the skill
   lesson: grep objects/sources, NOT just the bench binary — a 0-hit grep on
   the binary alone is a false negative):
   `grep -c "top-k-mask" ~/llama.cpp_mainline/build-sycl/ggml/src/ggml-sycl/CMakeFiles/ggml-sycl.dir/build.make` (> 0) ·
   `grep -rq GGML_SYCL_TOP_K_MASK ~/llama.cpp_mainline/build-sycl` ·
   `grep -rq GGML_SYCL_MTP_DV ~/llama.cpp_mainline/build-sycl` ·
   `grep -rq GGML_ROUTER_FUSED ~/llama.cpp_mainline`.
   If binaries are STALE vs the tree HEAD → incremental rebuild
   (engine-patches-sparsefa/README.md recipe: setvars under `set +u/-u`,
   `TMPDIR=~/build-tmp` — /tmp is a 4.6G tmpfs the offload-bundler overflows;
   the cmake RECONFIGURE step is REQUIRED after top-k-mask.{hpp,cpp} landed —
   file(GLOB)).
4. **Model**: `~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`
   (sha256 prefix `514843cfeff9b3d6` — the stamped UD-IQ2_XXS part-1).
5. **GPU + power**: `sycl-ls` shows `:gpu` · `energy2_input` readable under
   `/sys/class/drm/card*/device/hwmon/*/`.
6. **Build-config confound diff** (confound #2 — record, do not silently
   proceed on mismatch):
   `diff <(grep -E '^(GGML|CMAKE_BUILD_TYPE)' ~/llama.cpp_stockpin/build-sycl/CMakeCache.txt | sort) <(grep -E '^(GGML|CMAKE_BUILD_TYPE)' ~/llama.cpp_mainline/build-sycl/CMakeCache.txt | sort) | tee ~/arc-infer-allover/cmake_diff.txt`
   (create the OUT dir first).
7. **Copy the three scripts** to the host (`~/arc-infer-allover/`):
   `campaign_allover_launch.sh`, `campaign_allover_parse.py`,
   `campaign_allover_serving_legs.sh` (+ the two committed fake probe logs
   for the gate dry-run).
8. **Optional census** (confounds #5/#6 — only if the box has slack BEFORE
   the window): one `GGML_SCHED_DEBUG=2 … -v -p 0 -n 4` dump per binary;
   count `ROUTER_FUSED` / `TOP_K_MASK` nodes + the resolve lines; record in
   `OUT/census.txt`. Diagnostic, never a gate.

**Phase 1 — gate dry-run (30 s, no window):**
`OUT=/tmp/gate-check GATE_DRYRUN=1 PROBE_FILE=<repo>/results/campaign-allover/dryrun/fake_probes_quiet.txt WINDOW_PROBE_INTERVAL=0 bash campaign_allover_launch.sh` → expect `decision=OPEN rc=0`; repeat with `fake_probes_degraded.txt WINDOW_BUDGET=12` → expect `DEFERRED rc=2`. (The committed evidence: `results/campaign-allover/dryrun/GATE_DRYRUN_LAUNCHER.txt`.)

**Phase 2 — launch (the window-wait + campaign):**
```sh
mkdir -p ~/arc-infer-allover && cd ~/arc-infer-allover
# fresh-run guard: the launcher REFUSES a non-empty OUT (arm_index.csv/done/rc);
# for a re-run use a fresh dir: OUT=~/arc-infer-allover/run-$(date -u +%Y%m%dT%H%M%SZ)
setsid nohup bash campaign_allover_launch.sh > launch.log 2>&1 </dev/null &
# (or: bash campaign_allover_launch.sh --detach — it re-execs itself detached)
# budget the gate loop to your box: WINDOW_BUDGET=60 WINDOW_PROBE_INTERVAL=60
```

**Phase 3 — poll (watcher pattern: background ssh-poll the DONE file, notify):**
- progress: `tail -f ~/arc-infer-allover/campaign.log` (window-gate probes,
  arm transitions, anchor verdict) · `wc -l arm_index.csv` (arm growth) ·
  `tail probes.csv` (window state per arm).
- **markers**: `$OUT/done` is touched in ALL terminal cases; `$OUT/rc`
  carries the semantics: **0** = COMPLETE (≥1 leg verdict-grade — read
  `verdict.json`), **1** = preflight fail, **2** = DEFERRED (no quiet window
  / no verdict-grade legs), **3** = ANCHOR-FAIL (stock arm < 34.9 — the
  window was inference-depressed; inspect `bench-S-1.log` + probes), **4** =
  arm failure/timeout abort (partial data; the parser still finalizes).
- expected GPU time once the window opens: ~25–40 min (8 bench arms ~35–90 s
  + 6 serving arms ~90 s + probes + server loads).

**Phase 4 — when to defer (and how):**
- rc=2 → the box expired without a verdict-grade window. This IS the record
  (`DEFERRED.txt` + `verdict.json` verdict=DEFERRED). Do NOT re-stamp the
  degraded data as a verdict. Re-gate in the next window with a FRESH `OUT=`
  (the fresh-run guard protects the deferred evidence).
- rc=3 → anchor failed: check whether the stock arm was genuinely depressed
  (probes quiet but tg128 < 34.9 = inference-depressed window) vs a build
  problem (bin_sha256.txt + the arm log); re-gate next window.
- rc=4 → an arm failed/timed out (possible wedge class): health-check the
  device (trivial-kernel preflight, NOT enumeration — the kernel-lab lesson)
  before re-gating; the completed arms' data is kept + labelled by the parser.
- Mid-campaign degradation (a leg's probes go > 6.2 s): the parser marks the
  affected legs DEFERRED automatically; verdict.json reason carries it.

**Phase 5 — record:** copy the OUT tree to the repo
(`results/campaign-allover/raw-<date>/` pattern, per the campaign records'
evidence-index convention); the stamped record cites `verdict.json` +
`stack.txt` + `bin_sha256.txt` + `arm_index.csv` + `probes.csv` + the raw arm
logs. Decision material goes to the user per §6 — the parser reports the band,
it never decides.

## 8. Dry-run validation (committed — `results/campaign-allover/dryrun/`)

The S2-style convention: gate logic proven on real committed log lines BEFORE
launch. `SELFTEST.txt` (regenerate: `python3 scripts/campaign_allover_parse.py
--selftest --repo-root . --evidence-dir results/campaign-allover/dryrun`):

| check | committed evidence | reproduced |
|---|---|---|
| replay fep1 e2e | `results/kernel-fep1/raw/e2e/` (ctrl/treat arm logs + e2e-ab.log) | mean_control=40.93 drift=2.9% ratio=+1.8% => VERDICT-GRADE — **exact** |
| replay w2e2e | `results/kernel-sparsefa-impl/raw/w2e2e/` (bench logs + ab_verdict.txt + probes.log) | A1=15.67 B=18.60 A2=16.48 delta=+15.71% drift=5.04% => VERDICT-GRADE — **exact**; AND the new quiet-only rule correctly classifies that window DEGRADED (8.7–9.6 s) → DEFERRED (the amendment re-stamp reason, machine-demonstrated) |
| replay mtpdv e2e | `results/kernel-mtpdv-impl/raw/wi5-e2e/` (gen JSONs + server logs + e2e-driver.log) | leg1 +4.1% drift 5.3% / leg2 −4.4% drift 1.0% => VERDICT-GRADE + acceptance 0.55602 (134/241) / 0.62832 (142/226) — **exact**; window QUIET under the new rule (it was a quiet-era campaign) |
| launcher gate dry-run | `GATE_DRYRUN_LAUNCHER.txt` + `fake_probes_quiet.txt` / `fake_probes_degraded.txt` | the REAL gate loop: quiet sequence (with a 6.8 s MARGINAL first probe — the streak correctly resets) → WINDOW OPEN rc=0; degraded sequence (real W2-amendment band values) → DEFERRED rc=2 |

Also validated off-host (synthetic, not committed as evidence — the committed
evidence is the real-log replays above): a full synthetic campaign through
`--out` produces verdict COMPLETE with all five legs VERDICT-GRADE in a quiet
window + the correct decision band, and verdict DEFERRED (never a degraded
stamp) with degraded arm probes; degraded gate-loop probes preceding an
otherwise-quiet campaign do NOT void it (the PRE_WINDOW exclusion).

## 9. File ownership + reproduction

- Owned by this prep child (new files): `scripts/campaign_allover_launch.sh`,
  `scripts/campaign_allover_parse.py`, `scripts/campaign_allover_serving_legs.sh`,
  `results/campaign-allover/PROTOCOL.md`, `results/campaign-allover/dryrun/*`.
  Zero edits to existing repo files.
- Reproduction (host, after the T+0 checklist): §7 Phases 1–3. Standalone
  serving-leg re-run: `ARMS=mtpdv1-1 OUT=~/arc-infer-allover bash
  campaign_allover_serving_legs.sh` (appends to arm_index.csv — the mtpdv
  re-run pattern). Parse-only: `python3 scripts/campaign_allover_parse.py
  --out ~/arc-infer-allover` → verdict.json + verdict.txt.
