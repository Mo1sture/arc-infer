# quiet campaign 2026-12-09 — S2 verdict-grade fused-router result, host recovery, S3/S4 failure→fix→resume

Parent/coordinator record. Original campaign `quiet20261209` (host:
`~/arc-infer-campaign/quiet20261209/`) ran 06:42–07:03Z; resume campaign
`quiet20261209r` (`~/arc-infer-campaign/quiet20261209r/`) launched 08:00:38Z,
**COMPLETE 08:11:33Z (pass=2 skip=1, elapsed 10min, final probe 5.23s)**;
S3 determinism re-run `s3_rerun_20261209` 08:16:29–08:17:33Z.
Raw evidence: `raw/quiet20261209/` (original) + `raw/quiet20261209r/` (resume)
+ `raw/s3_rerun_20261209/` (re-run). Campaign scripts of record:
`scripts/campaign_quiet20261209.sh` + `scripts/campaign_resume_20261209.sh`.

## 0. Executive summary

1. **S2 fused-router verdict: VERDICT-GRADE +7.4% tg128** (controls 39.65/38.20,
   fused 41.81, drift 3.7%, gates controls≥15 ✓ / drift≤10% ✓) in a quiet window
   — closes the `results/2026-12-09-engine-op/ADDENDUM-B4-RERUN.md` thread
   ("verdict PENDING", S2 was the pre-registered verdict-grade run).
2. **Host fully recovered** after the 07:49Z reboot (kernel 7.0.0-44 → -48):
   SYCL tg128 **42.41 ± 0.16 = new machine-best decode** (previous best
   incumbent: Vulkan 40.15; 12-08 quiet SYCL band 34.87–36.98). tg512 42.31.
   pp2048 692.65 — BELOW the 12-08 window's 795.6 (mixed era; kernel delta is
   an unverified candidate factor). Vulkan flat (40.26). Era-stamped, not mixed.
3. **Original-run S3/S4/S5 lost to one root cause**: `serving_dev.sh:236`
   unbound-variable kill (warmup pipeline assigned `$out` in a pipeline-left
   subshell; `set -u` aborted the script AFTER the server reached READY).
   Fixed in PR #39 (merge f572edf). Collateral: S4's failure path skipped
   `stop` → orphaned servers held VRAM → S5's VAL load OOM'd ("unable to
   allocate SYCL0 buffer") — an OOM from orphans, NOT a VAL artifact problem.
4. **Resume run (complete)**: S0 gate ✓; **S4 PASS** (graph A/B serving-side,
   quiet window: graph-on +1.29% vs single control, arm drift 0.44% → NEUTRAL,
   not a regression; ENGINE-SLICE "KEEP DEFAULT OFF" serving recommendation
   stands); **S5 PASS VERDICT-GRADE** (VAL graph A-B-A: −0.3% neutral, drift
   0.8%, controls 36.23 t/s = 18× the thrash gate — the 12-09 A.ii abort's
   0.76–0.90 t/s "VAL thrash" was window/host-state, not intrinsic; §6.4);
   **S3** serve ✓ / smoke ✓ / mtp-sample ✓ (**acceptance 0.788** + re-run
   0.775, 47.1–47.3 t/s — two agreeing quiet-window samples) / slot
   round-trip ✗ (**slot-API contract mismatch — 400 "Invalid action"**,
   non-fatal by stage design; handoff step 7 unverified → engine-work item);
   determinism: campaign invocation bug fixed (PR #40) → **fixture-protocol
   re-run ran: DIVERGED — 3/3 distinct token-shas in a QUIET window** (§6.5).
   MTP-on greedy determinism does not hold under the serving-dev config even
   quiet, while the 12-08 slice-parity MTP-on record PASSed quiet → the delta
   is config/build, not the window; bisect next-step recorded.
5. **Determinism bisect step 1 (same session, 14:58Z)**: slice-parity config
   (the 12-08 PASS anchor; effective-config VERIFIED: READY :8100, graph-env
   count 0, warmup skipped, quiet window) **DIVERGED 3/3** on tonight's build
   → **config bundle RULED OUT**; delta sits on the build/window axis
   (patched series vs 12-08 stock pin; kernel -44→-48; CR+LZ versions
   identical both eras → excluded). Next = stock-pin rebuild probe (build
   axis) — engine-work batch. First probe attempt was burned by a
   serving_dev.sh profile-positional trap → fixed PR #42 (834234b) (§6.6).

## 1. Stack stamps

| item | original run (06:42–07:03Z) | resume run (08:00:38Z→) |
|---|---|---|
| host | ubuntuai@gpu-host (B50 KVM guest, shared N100) | same |
| kernel | 7.0.0-44-generic | **7.0.0-48-generic** (reboot pulled the update) |
| llama.cpp pin | b12992-6-gc0589dc8c (patched tree, series 5/5) | same |
| compute-runtime | 26.40.40196.15-1~26.04~ppa1 | same |
| level-zero | 1.34.0-1~26.04~ppa1 | same |
| model | UD-IQ2_XXS part-1 (+VAL split for S5) | same |
| build | build-sycl Release, GGML_SYCL=ON GRAPH=ON | same |

## 2. Window state

- **Original run: QUIET 06:42–07:03Z.** 11 stage probes 5.26–5.63 s
  (`raw/quiet20261209/log/probes.log`); S0 opened after 2 consecutive quiet
  probes (06:45:17Z). Co-tenant guests had been taken down the previous night
  (user action) — first genuinely quiet window since the 12-08 captures.
- **Host loss**: last original-run log line 07:03:28Z (S5 retry gate); host
  came back **07:49Z with uptime ~1 min** (user-reported: "5.45 host is
  back"). Loss cause not established from inside the guest (no crash markers
  reachable post-reboot); the S5 retry phase (VAL split rewrite, 26 GB I/O +
  bench arms) was the last activity before the loss — unproven either way.
- **Resume window: QUIET 08:00→** (probes 5.22–5.37 s through S4; recovery
  probe 5.41 s real≈user at 07:50Z = no throttling signature).

## 3. S1a/S1b baselines (quiet window, UD-IQ2_XXS part-1)

Method: per-arm tables list that arm's own pkg-rail avg W (ΔE/Δt over the
energy window, sysfs `energy2_input` µJ @1 Hz) — same convention as
`results/2026-12-08-quiet-window-baseline/`; tok/J = test t/s ÷ pkg avg W
(whole-window; decode-phase bracketing deferred, raw CSVs archived).

### SYCL (tag quiet20261209-sycl)

| arm | pkg avg W | card avg W | tests (t/s ± dev) | tok/J (pkg) |
|---|---|---|---|---|
| fa_on | 21.01 | 31.92 | pp512 695.97±4.58, tg128 **42.41±0.16** | 2.019 |
| fa_off | 22.71 | 34.12 | pp512 687.64±6.16, tg128 40.39±0.23 | 1.779 |
| ctx2k | 34.38 | 50.44 | pp2048 692.65±0.91, tg512 42.05±0.38 | 1.223 |
| energy_tg_only | 33.64 | 49.33 | tg512 42.31±0.28 | 1.258 |
| energy_pp_only | 16.07 | 24.75 | pp512 692.41±6.96 | — |

### Vulkan (tag quiet20261209-vulkan)

| arm | pkg avg W | card avg W | tests (t/s ± dev) | tok/J (pkg) |
|---|---|---|---|---|
| fa_on | 22.75 | 33.86 | pp512 610.37±1.81, tg128 40.26±0.04 | 1.770 |
| fa_off | 26.09 | 38.22 | pp512 606.07±4.55, tg128 40.34±0.02 | 1.546 |
| ctx2k | 36.29 | 52.66 | pp2048 683.54±0.26, tg512 40.12±0.10 | 1.106 |
| energy_tg_only | 34.85 | 50.71 | tg512 40.03±0.36 | 1.149 |
| energy_pp_only | 18.27 | 27.52 | pp512 599.26±12.94 | — |

### Comparison vs the 12-08 quiet window (era context, NOT mixed)

| metric | 12-08 quiet | 12-09 this window | delta |
|---|---|---|---|
| SYCL tg128 (fa_on) | 34.87–36.98 | **42.41** | +15–21% |
| SYCL tg512 | 33.34 | 42.31 | +27% |
| SYCL pp2048 | 795.6 | 692.65 | **−13%** |
| Vulkan tg128 | 40.15 | 40.26 | flat |
| fa_on pkg avg W | 21.12 | 21.01 | stable → decode gain is real efficiency, not a power artifact |

Decode rose 15–27% at stable power while pp2048 fell 13% — the split pattern
points at the dispatch/launch path (kernel 7.0.0-48 delta is an unverified
candidate; no clock control under xe, cf. skill pitfalls). **Anchor note**:
the "best incumbent" for the Phase 2 ≥2× exit anchor was 40.15 t/s (Vulkan);
this window's machine-best is 42.41 (SYCL) → 2×-class anchor now ~85 t/s.
Re-anchoring is a user decision; recorded, not applied.

## 4. S2 fused-router verdict — VERDICT-GRADE (closes the B.iv thread)

A-B-A, `fused_perf_ab.sh` REPS=3, quiet window, tg128 (UD part-1, `-ngl 99 -fa 1`):

| arm | GGML_ROUTER_FUSED | tg128 t/s | probes pre/post (s) |
|---|---|---|---|
| fused0-1 (ctrl) | 0 | 39.65 ± 1.71 | 6.36 / 6.06 |
| fused1-1 | 1 | **41.81 ± 1.26** | 5.54 / 5.54 |
| fused0-2 (ctrl) | 0 | 38.20 ± 2.26 | 5.55 / 5.52 |

Gate math (pre-registered): mean_control 38.92, drift 3.7% (≤10% ✓),
controls ≥ 15 ✓ → **VERDICT-GRADE, fused ratio +7.4%**.

Cross-window convergence (three independent windows now):

| window | ratio | grade |
|---|---|---|
| quiet prototype (12-08) | 1.52× | prototype |
| contended A-B-A (12-09 06:00Z, B.iv addendum) | +29–34% | NOT verdict-grade (controls 7.3–7.6) |
| **quiet A-B-A (this run)** | **+7.4%** | **VERDICT-GRADE** |

Reading: the contended window AMPLIFIED the effect (host dispatch loop was the
bottleneck; removing 8 dispatches/token helps most when the host is starving).
The honest product number on this box in a healthy window is **+7.4% tg128** —
consistent with the op removing a fixed per-token overhead that matters more
under contention. The fused op stays shippable behind its env gate; the
default-flip decision (bench vs serving path) is separate (§6.2).

## 5. Original-run S3/S4/S5 failure chain — root cause + fixes

**Root cause (one bug, three damage chains):**

1. `serving_dev.sh` warmup wrapper: `out="$(curl …)" | python3 …` — the
   assignment runs in the pipeline-LEFT subshell, so the parent's `$out` is
   unset; `echo "$out"` under `set -u` aborted the script AFTER the server
   reached READY. Every serve (S3 ×2 attempts, S4 ×6 arms) died at line 236.
   Same structure starved the python filter of the response body → the
   "response unparseable" warmup message was unconditional — the server-side
   generation actually SUCCEEDED (server.log task 75: 32 tok, acceptance
   0.72, 45.9 t/s decode).
2. S4's failure path (`continue`) skipped `stop` → each dead arm ORPHANED a
   running server holding UD-model VRAM.
3. S5's VAL part-1 load then failed "unable to allocate SYCL0 buffer" — an
   OOM against orphan-held VRAM, not a VAL artifact defect (the same split
   reproduced cleanly in the resume run, §6.3).

**Fixes:** PR #39 (merge f572edf) — whole pipeline inside `$()`, assignment
lands in parent scope; verified bash -n + both response paths + 58/58 suite.
Resume script hardening — S4 failure path now stops the server before
`continue` (orphan prevention). PR #40 (merge a7e1d42) — harness
determinism fail-fast on empty prompt (§6.3). Campaign invocations now pass
`--prompt-file scripts/tests/fixtures/ppl_sample.txt` explicitly (this PR).

## 6. Resume run (quiet20261209r) results

### 6.1 S0 gate — PASS
WINDOW OPEN 08:03:51Z after 2 consecutive quiet probes (5.27/5.3x s);
stage gates 5.22–5.37 s through S4.

### 6.2 S3 serving correctness — serve/smoke/mtp PASS; determinism invocation bug; slot-API finding
- **serve ✓** (the §5 fix verified end-to-end: READY → warmup → script
  survives → harness block runs).
- **smoke ✓**: non-stream 148 chars/0.9 s + stream 32 deltas/1.0 s
  (usage: 32 completion / 5 prompt tokens).
- **mtp-sample ✓**: 256 tok in 5407 ms = **47.3 t/s**; **acceptance 0.788
  (156/198), mean len 2.58** — top of the healthy band from the MTP
  attribution record (0.52–0.80, 9/9 healthy runs 12-08). Serving-path MTP
  decode now matches bench-class rates post-recovery (12-08: 33.8).
- **slot round-trip ✗ (non-fatal by design)**: save/erase/restore to
  `/slots/0` all returned **400 "Invalid action"** — the campaign's
  `{"action": …}` contract does not match the pinned server's slot-state API.
  Handoff step 7 (SSD slot checkpoint) therefore UNVERIFIED. Engine-work
  item: re-derive the slot-state contract from the pinned tree
  (tools/server) and fix the campaign call + SERVING.md handoff protocol.
- **determinism ✗ (invocation bug, not a server verdict)**: campaign called
  the harness without `--prompt`/`--prompt-file` → `{"prompt": null}` →
  HTTP 400 ×3, both attempts. Fixed (PR #40 guard + invocation passes the
  sha-pinned fixture). The fixture-protocol re-run EXECUTED 08:16Z —
  verdict in §6.5 (diverged; fills the quiet-window MTP-on cell that
  docs/ENGINE-SLICE.md caveat 2 left untested).

### 6.3 S4 graph A/B serving-side — PASS (quiet window)
256-tok greedy gens (temp0/seed1234, cache_prompt=false, MTP on):

| arm | GGML_SYCL_ENABLE_GRAPH | tps (256 tok) | predicted_ms |
|---|---|---|---|
| A-on | profile-default (1) | 42.68 | 5998.5 |
| B-off | 0 (control) | 42.23 | 6061.4 |
| A2-on | profile-default (1) | 42.87 | 5972.1 |

Analysis: graph-on mean 42.775 vs control 42.23 → **+1.29%**; on-arm spread
0.44% (A-on vs A2-on). Single control sample; the effect is ~3× the observed
arm-to-arm noise — direction positive, magnitude small. **Verdict: NEUTRAL —
graph capture is not a serving-path regression and not a serving-path win**;
the +10–15% graph effect lives on the BENCH path (12-08 kernel-fusion
record). ENGINE-SLICE default-flip recommendation (**KEEP DEFAULT OFF** for
serving) stands on this evidence. Cross-arm token stability UNMEASURED — the
mtp-sample record captures timing only (no token list); the determinism
question is carried by the §6.5 re-run instead. All three arms ran 42–43 t/s:
serving decode with MTP is at bench-class rates in this window.

### 6.4 S5 VAL A.ii rerun — PASS, VERDICT-GRADE (quiet window)

Verdict line (stage log, stamped): `on=36.13/36.09 off(ctrl)=36.38
mean_ctrl=36.23 drift=0.8% graph_ratio=-0.3% => VERDICT-GRADE`
(thrash gate: controls ≥ 2.0 t/s ✓ by 18×, drift ≤ 25% ✓; arms REPS=3,
`-ot per_layer_token_embd=CPU`, graph on/off/on2).

1. **Quiet-window VAL reference now exists**: VAL recast + PLE=CPU decodes
   at **36 t/s** in this window vs **0.76–0.90 t/s** in the 12-09 engine-op
   A.ii abort (contended + concurrent download). The "VAL ~24.9 GiB thrash"
   class was window/host-state, not intrinsic — A.ii's DEFERRED cell is
   filled, and the recast fix's end-to-end story is consistent (6.82 t/s
   degraded-window 12-08 → 36 t/s recovered-window).
2. **Graph capture NEUTRAL on the VAL bench path** (−0.3%, drift 0.8%) —
   consistent with tonight's serving-side neutral (S4 +1.3%). **Tension
   flag**: the 12-08 UD-bench graph claim (+10–15%) was measured pre-recovery
   — treat it as window-inflation suspect until re-measured on the recovered
   host (analysis item; the KEEP-OFF serving recommendation does not depend
   on it, and tonight's data independently supports not flipping).

### 6.5 S3 determinism re-run — EXECUTED: DIVERGED (quiet-window MTP-on cell filled)

`s3_rerun_20261209` (08:16:29Z; window quiet, probe 5.27s; fixture sha
bb6b5357… = pinned ppl_sample.txt; serving-dev config: **graphs-on**
(GGML_SYCL_ENABLE_GRAPH=1 exported), MTP-on, temp0/seed1234,
cache_prompt=false, 3×64 greedy):

- serve ✓ / smoke ✓ / mtp-sample ✓ (**acceptance 0.775 = 155/200, 47.1
  t/s** — second independent sample agreeing with S3's 0.788 / 47.3 t/s).
- **determinism FAIL — runs 3/3 OK but DIVERGED: 3 distinct token-shas +
  3 distinct content-shas.** Systematic: every run differs (not a rare
  tie-break). Divergence position not recorded (harness captures sha
  counts only — enhancement candidate).

Determinism matrix (all cells to date):

| config | window | MTP | result | source |
|---|---|---|---|---|
| slice-parity | quiet 12-08 | on | **PASS** (3×64 identical) | engine-slice record |
| slice config, MTP-off isolation | contended 12-09 | off | diverged both graph arms | engine-op §A |
| serving-dev (graphs-on) | contended 12-09 | on | diverged (token-10 class) | engine-op §A.i |
| **serving-dev (graphs-on)** | **quiet 12-09** | **on** | **diverged 3/3 distinct** | **this record §6.5** |
| **slice-parity** | **quiet 12-09** | **on** | **diverged 3/3 distinct** | **bisect step 1, §6.6** |
| slice | quiet 12-08 | off | PASS | 12-08 isolation |

Reading: window is ruled out as the sole factor (12-08 slice-parity MTP-on
PASSed quiet; tonight serving-dev MTP-on diverges quiet). The delta is
CONFIG/BUILD — candidates: `--jinja`, `--spec-draft-n-max 2`, graphs-on,
the patched tree (pin gc0589dc8c, series 5/5) vs the 12-08 stock pin,
kernel 7.0.0-48. ~~Bisect next-step~~ **EXECUTED same session — step 1
result in §6.6: config bundle RULED OUT, build/window axis next.**

Product consequence: **bit-exact greedy serving with MTP-on is not
available under the serving-dev config today**; MTP-off serving keeps
determinism (12-08 isolation PASS). The MTP serving-posture contract
(temp0/seed1234 pins + warmup lead + tail-risk note) must carry this
explicitly until the bisect lands — determinism-sensitive consumers (replay,
A/B replay gates) need MTP-off or a fixed build.

### 6.6 Determinism bisect step 1 — EXECUTED: config RULED OUT (build/window axis next)

Probe `bisect_sliceparity_20261209` (host: `~/arc-infer-campaign/`;
14:58:01Z; window QUIET — probes 5.28s pre/post; pin b12992-6-gc0589dc8c;
kernel 7.0.0-48; fixture sha bb6b5357… = pinned ppl_sample.txt).
Effective-config verification (the point of the probe): **READY on :8100**
(slice-parity port), **graph-env count 0** (GGML_SYCL_ENABLE_GRAPH NOT
exported — slice-parity has no graph_env), **warmup skipped** (mtp_lead
disabled), serve.log stamped `config=[profile=slice-parity …]`.

**Verdict: runs 3/3 OK — DIVERGED, 3 distinct token-shas + 3 distinct
content-shas** (identical signature to serving-dev §6.5, same window class).

Attempt-1 (14:54Z) was burned by a harness trap, not a result: the
`[profile]` positional advertised in serving_dev.sh's usage line was
consumed only by validate/test — `serve slice-parity` silently served the
serving-dev default (:8120, graph env exported) while determinism targeted
:8100 → connection refused. Evidence kept:
`raw/bisect_sliceparity_20261209/out_attempt1_porttrap/`. Trap fixed in
**PR #42 (merge 834234b)** — dispatch now honors the positional for every
profile-reading subcommand (suite 58/58); the probe carries a port-mismatch
fail-fast gate so a silent re-default can never burn a probe again.

Reading: the SAME config that PASSed 3/3-identical on 12-08 (stock pin,
kernel -44) diverges 3/3 tonight → **the config bundle is not the
discriminator**. Both configs (serving-dev, slice-parity) diverge
systematically tonight; 12-08 slice-parity passed systematically. The
systematic-both-ways signature (3/3 vs 3/3, not mixed repeats) argues a
deterministic code/data delta over an async race. Remaining axes: patched
tree series 5/5 vs the 12-08 stock pin; kernel 7.0.0-44→-48; machine state.
compute-runtime (26.40.40196.15-1) + level-zero (1.34.0) versions are
IDENTICAL across both eras (stack stamps) → excluded as deltas.

Revised ordered next-steps (engine-work batch — user decision 2026-12-09:
bundle for the next session's phase batch):
1. **BUILD axis**: stock-pin (b12992, no series) rebuild on tonight's
   kernel + this exact probe. PASS → the series is causal (bisect the 5
   patches; the CPU serial-guard c0589dc8c + n_expert_used hparams fix are
   the non-obvious suspects — the env-gated-off fused-router op is excluded
   by construction). DIVERGE → kernel/machine axis (kernel bisect or accept
   as environment with the MTP-off determinism contract).
2. Only if the build axis clears: per-flag serving-dev ablation (graphs-off
   first) to complete the config-side map — deprioritized by step 1's
   bundle-level ruling.

## 7. Reproduction (host-side)

```
# original campaign (completed; evidence in raw/quiet20261209/)
ssh ubuntuai@gpu-host
cd ~/arc-infer-campaign/quiet20261209 && cat log/stages.log   # stage transitions

# resume campaign (S0 gate + S3/S4/S5; fresh OUT dir by design)
cd ~/arc-infer-campaign && bash campaign_resume_20261209.sh    # or detached:
#   setsid nohup bash campaign_resume_20261209.sh > quiet20261209r/campaign.log 2>&1 </dev/null &
# markers: quiet20261209r/{done,rc,log/stages.log}   (stages.log = heartbeat feed)
# S2 verdict-grade re-run standalone:
#   REPS=3 OUT=<fresh-dir> bash scripts/fused_perf_ab.sh
```

Repo-side: `scripts/campaign_quiet20261209.sh` (original, invocation fixed),
`scripts/campaign_resume_20261209.sh` (resume, + S4 stop-on-fail hardening).

## 8. Evidence index

```
raw/quiet20261209/
  campaign.log  log/{stages.log,probes.log,stage_*.log}
  out/baseline_sycl/     baseline_index.csv + 5 arm logs + 5 energy CSVs
  out/baseline_vulkan/   same
  out/fused_verdict/     fused0_1.log fused1_1.log fused0_2.log  (S2 raw arms)
  out/serving/           original-run S3 failure evidence (serve.log w/ line-236 kill)
  out/graph_ab/          original-run S4 failure evidence (3 serve logs, same kill)
  out/val/               split/recast logs + bench failure logs (OOM signature)
raw/quiet20261209r/      resume run full tree (campaign.log, log/, out/{serving,
                         graph_ab,val-logs,baseline dirs n/a} — VAL split ggufs
                         excluded by size; their provenance = val/{split,recast}.log)
raw/s3_rerun_20261209/   determinism re-run tree (stages.log + out/serving/*
                         incl. det.json DIVERGED verdict + serve.log config stamp)
raw/bisect_sliceparity_20261209/
                         bisect step-1 tree: out/ (det.json DIVERGED verdict,
                         serve.log profile stamp, env/graph gates) +
                         out_attempt1_porttrap/ (the :8120-vs-:8100 trap evidence)
```

Zero FILL markers. UNMEASURED (explicit): build-axis determinism bisect
(stock-pin rebuild probe — §6.6 next-step 1, engine-work batch); per-flag
config ablation (deprioritized by §6.6); determinism divergence POSITIONS
(harness records sha counts only); slot-state API contract re-derivation
(§6.2 finding); decode-phase tok/J bracketing (whole-window convention
used, raw archived); graph-claim re-measurement on the recovered host
(12-08 UD-bench +10–15% — window-inflation suspect, §6.4); S4 cross-arm
token stability (mtp-sample captures timing only).

— parent (coordinator), 2026-12-09