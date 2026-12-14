# Ngram / prompt-lookup speculative decoding — B50 A/B (branch `ngram/spec`, 2026-12-13/14)

**Question**: does the sibling Qwen3.6-35B-A3B conversion (+32-37% agentic coding,
PR #22168; +56% code-rewrite at 79% acceptance, #33299) hold on B50 — a
dispatch-bound machine (~1,900 dispatches/tok) where the k+1-token verify batch
amortizes dispatches over multiple tokens? The research digest's top rec
(docs/FRESH-LEVERS-20261213.md, "+10-40% decode — RESEARCH-DIGEST estimate").

**Verdict**: **YES — amplified ~7-10×.** On the verbatim-echo code workload the
`def` config (the tree's `--spec-default` preset, ngram-mod 24/48/64) measures
**+253.22% all-rep (144.38 vs 40.88 t/s)** / **+310.9% steady (180.06 vs 43.82
t/s)** at **100.0% acceptance, mean draft length 56.5-63.5 tokens**. Prose ≈
neutral (+1.7-3.5%, below the flip bar; the `treo` config +15.03% on a warm-map
effect). JSON tool-call class: neutral (+0.74% — the collapse class, as the
digest predicted). The 3090 sibling's NEGATIVE ngram-mod result (expert
saturation) inverts on B50: the dispatch-bound wall is exactly what verify-batch
amortization attacks.

**Verdict grade**: QUIET window, 12-consecutive-QUIET acquisition (sha256-1GB
probe ≤6.2s; acquired 00:01Z, probes 3.4-4.0s throughout) + per-arm probe
pre/post, **all 22 arms QUIET, zero violators**, control gates PASS (ctrl ≥15
t/s; drift ≤10%: p1 6.7% / p2 4.8%), w0 anchor **45.09 t/s** (≥40 floor;
-0.16% vs the 45.16 f16-avx2 baseline — window healthy, cross-checked against
the sibling lane's w0 44.86 in the same era).

## Vehicle + protocol

- **llama-server, one instance per arm, REPS=3 bounded generations** (llama-bench
  carries no `--spec-type` in this tree — the WI-0 census recorded deviation;
  the server IS the verify-batch producer). Request body stamped:
  n_predict=128 (the tg128 decode class), temperature=0, seed=1234,
  cache_prompt=false (the MTP attribution record's experimental-variable lesson).
  Verdict quantity = all-rep mean across mirrored passes (the MTP-campaign
  pattern; rep 1 carries the JIT/warmup dip in BOTH arms); the steady set
  (reps 2-3) is reported separately as the warm number.
- **Workload classes** (ngram acceptance is workload-dependent — stamped per leg):
  - **P1 prose**: the MTP campaign's 33-word instruction prompt (diverse prose —
    the "neutral" class; MTP-record-comparable leg).
  - **P2 code/structured**: verbatim-echo code reproduction prompt (the model
    copies the prompt's source lines — #33299's +56% class; the sibling's
    winning workload; the direct conversion test).
  - **P3 JSON**: tool-call-style JSON-only output (the "collapse" class).
- **Configs** (draft-length tuning — caveat 1 "MoEs require long drafts"):
  - `ctrl` = no spec flags (the decode baseline)
  - `def` = `--spec-type ngram-mod` (tree defaults n_match=24 n_min=48 n_max=64
    — the long-draft preset; verify batch B up to 65 → grouped-GEMM path)
  - `short` = ngram-mod 16/4/7 (B ∈ 5..8 → the **MTP_DV fused draft-verify
    kernel fires** — caveat 2; the smoke arm proves firing)
  - `treo` = ngram-mod 48/2/128 (the PR #22168 author's +32-37% config mapped to
    the new flag names: size-n 48 → n-match 48, draft-min 2 → n-min 2, draft-max
    128 → n-max 128)
  - `k4v` = `--spec-type ngram-map-k4v` (tree defaults size_n=12 size_m=48
    min_hits=1)
- Arm matrix: mirrored passes (pass 1: P1 ctrl/def/short/treo/k4v, P2 same, P3
  ctrl/def; pass 2: P2 + P1 reversed) = 22 server arms; w0 anchor (llama-bench
  -p 512 -n 128, no spec) stamps the window rate. One arm (p1-def-2) hit a
  PID-resolve race (orphaned server held the port) — re-run via
  scripts/ngram_resume.sh with a settle+retry; probes QUIET, rc=0.

## Stack pin

- Tree: `~/llama.cpp_mainline` @ **3fa2d131d** (branch gate-up-merge — the
  dispatch-ceiling lane's committed expert gate+up merge; GGML_FUSE_GATE_UP
  unset = build default ON; **SAME binary both arms → knob A/B clean**). The
  sibling lane co-scheduled (its llama-bench arms + script are sibling patterns;
  probes arbitrate; sibling clear at acquisition + every arm).
- Binary: build-sycl (GGML_SYCL=ON GGML_SYCL_F16=ON GGML_NATIVE=ON, host
  passthrough); compute-runtime 26.40.40196.15-1~26.04~ppa1, Level Zero
  1.34.0-1~26.04~ppa1 (stack.txt).
- Model: Qwen4-35B-A3B-UD-IQ2_XXS part 00001-of-00002 (the project's standard
  bench vehicle), `-ngl 99 -fa on`, KV f16, ctx 4096, -np 1, --jinja.
- Server: `--jinja -ngl 99 --ctx-size 4096 -fa on --cache-type-k f16
  --cache-type-v f16 -np 1` + the arm's spec flags.

## Results — VERDICT: ngram spec ON for code/structured; neutral prose; neutral JSON

All-rep means (verdict quantity; the parser's leg block):

| workload | config | ctrl t/s | treat t/s | ratio (all-rep) | steady (reps 2-3) | acceptance (pooled) | flip gate |
|---|---|---|---|---|---|---|---|
| P1 prose | def (24/48/64) | 40.54 | 41.58 | +2.57% | — | 0.523 (4 rounds) | below bar (min-excl -2.21%) |
| P1 prose | short (16/4/7) | 40.54 | 41.95 | +3.47% | — | 0.766 | below bar (min-excl -1.35%) |
| P1 prose | treo (48/2/128) | 40.54 | 46.64 | **+15.03%** | +17.9% | 0.490 | **RECOMMEND-ON** (min-excl +9.67%) |
| P1 prose | k4v (12/48/1) | 40.54 | 41.25 | +1.74% | — | 0 drafts | below bar |
| P2 code | def (24/48/64) | 40.88 | **144.38** | **+253.22%** | **+310.9%** (180.06 vs 43.82) | **1.000** (111/111, 125/125, 125/125; mean len 56.5-63.5) | **RECOMMEND-ON** (min-excl +242.42%) |
| P2 code | k4v (12/48/1) | 40.88 | 113.40 | +177.42% | +203.1% | 1.000 | **RECOMMEND-ON** |
| P2 code | short (16/4/7) | 40.88 | 66.42 | +62.50% | +72.8% | 0.978 | **RECOMMEND-ON** |
| P2 code | treo (48/2/128) | 40.88 | 48.82 | +19.43% | — | 0.472 | **RECOMMEND-ON** |
| P3 json | def (24/48/64) | 41.40 | 41.71 | +0.74% | — | 0.500 (2 rounds) | neutral (collapse class) |

Per-rep detail (P2/def): [71.06, 175.37, 180.38] / [74.97, 180.75, 183.76] —
rep 1 = JIT/compile dip (the ctrl arm shows the same class: [34.43, 43.07,
42.28]); reps 2-3 = 175-184 t/s steady. P1/ctrl reps: [35.57, 45.03, 45.24] /
[30.64, 44.18, 42.60] (drift 6.7% — the rep-1 dip spread; gate ≤10% PASS).

## Findings

1. **The sibling conversion holds and amplifies ~7-10×**: +32-37% (3090, agentic
   coding, MEASURED PR #22168) / +56% (Metal M5 Ultra, 79% acceptance, plain
   code rewrite, MEASURED #33299) → **+253% all-rep / +311% steady on B50**
   (MEASURED, this campaign). The 3090 matrix's NEGATIVE ngram-mod result
   (MEASURED elsewhere: A3B expert saturation — each drafted token pulls a fresh
   expert slice, verify pays the union) **inverts on the dispatch-bound B50**:
   the ~1,900-dispatch/token wall is exactly what the k+1 (here up to 65) token
   verify batch amortizes, and the IQ2 experts are small enough that the
   union-of-experts cost stays cheap. The digest's "+10-40%" estimate (RESEARCH)
   is superseded by the measured +253%.
2. **Draft length scales with the win** (caveat 1 resolved — "MoEs require long
   drafts" holds a fortiori): def (n_max=64) +253% > k4v (size_m=48) +177% >
   short (n_max=7) +62.5% on P2. Bigger verify batch = more dispatch amortization
   per forward. The `treo` config (n_match=48 key) is KEY-LENGTH-limited on a
   short prompt (+19.4% only — the ~35-token echo chunk rarely yields a 48-token
   contiguous match; treo's 3-7× class needs 100k-token agentic context, per
   PR #22168's author).
3. **Workload class stamp** (the digest's prediction confirmed): repetitive/
   structured (verbatim echo) = the win (+253%); diverse prose = neutral
   (+1.7-3.5% below the +3% bar for def/short/k4v); JSON tool calls = neutral
   (+0.74% — acceptance 0.500 but no speedup; the escape-token class-break
   #33299 documents).
4. **Caveat 2 resolved — the B>1 MMVQ fast-path gap CONVERTS**: the MTP_DV fused
   draft-verify kernel FIRES on the ngram verify batch (smoke arm,
   MTP_DV_DEBUG=1 + STATS_VERBOSE=1: `[mtp-dv] node K=2048 N=1024 B=2 n_as=256`
   — the sibling's merged gate+up tensor is compatible — and `K=512 N=2048`
   IQ2_XS down). Realized expert overlap at B=2 = 1.000× (pairs=16 distinct=16
   — no overlap at small B; the fused kernel still removes the per-node host
   syncs). Long-draft configs (B>8) ride the device-scheduled grouped GEMM —
   both expert paths exercised, neither bails.
5. **The P2 win is first-request real** (prompt-primed map): the P2 prompt is
   ≥ n_match, so `begin()` builds the map from the prompt — rep 1 already
   drafts at 100% acceptance (71-75 t/s even through the JIT dip). The P1 `treo`
   +15% is a **warm-map artifact**: the ngram map persists across requests in a
   server instance; temp-0 identical trajectories make reps 2-3 hit the map
   learned in rep 1 (rep 3 = 61-63 t/s vs rep 2 ≈ ctrl) — first-request serving
   rate ≈ neutral. Stamp: per-request map warmth is an experimental variable.
6. **Model output confirms the mechanism**: the P2 generation echoes the prompt's
   pattern verbatim ("def fib(n): … ```\nNow write the fib function again,
   exactly the same way, from memory:\n```python\ndef fib(n):…") — the map's
   continuation (the prompt's own sequence) matches the greedy trajectory exactly
   → 1.000 acceptance at 56-63-token drafts.
7. **w0 anchor 45.09 ≈ baseline 45.16** (-0.16%): the gate-up-merge build state
   (sibling lane, default ON) is neutral on the w0 anchor — the sibling's own
   verdict is pending, and this record's ratio is clean regardless (same binary
   both arms).
8. **Rep-1 JIT/warmup dip is present in both arms** (ctrl too) — the all-rep mean
   is the conservative verdict quantity; the steady set (reps 2-3) is the warm
   number, reported alongside (P2/def +311%).

## Recommendation (flip gate, pre-registered: ratio ≥ +3% AND min-excl ≥ +3% AND verdict-grade)

- **Code/structured workloads: RECOMMEND-ON** — `--spec-type ngram-mod` with the
  tree default preset (24/48/64; the `--spec-default` config) at 100% acceptance:
  +253% all-rep / +311% steady. k4v (12/48/1) is the no-flag-alternative (+177%).
- **Prose: neutral-to-slightly-positive** — def/short/k4v below the bar; `treo`
  (48/2/128) +15.03% all-rep (+17.9% steady) but warm-map-dependent (first
  request ≈ neutral) — a serving-cache posture, not a first-request win.
- **JSON tool calls: neutral** (+0.74%) — leave off or on, no effect; the
  escape-token class-break (#33299) is the follow-up lever (JSON-escape-aware
  lookup).
- Serving posture: per-workload-class config (coding assistant → def preset ON;
  prose/JSON → OFF or treo with a warmed map). The parent/user decides the
  default-flip; this record's gate output is RECOMMEND-ON for P2 (all four spec
  configs) + P1 (treo only).

## Provenance

- Record: results/ngram-spec/README.md (this file) + raw evidence `raw/`
  (verdict.json, arm_index.csv, stack.txt, probes.log, progress.log,
  window_class.txt, e2e.done, w0-ctrl.log, smoke-server.log, server logs + gen
  JSONs for the key arms); full raw tree on guest `~/arc-infer-ngram/ab/`
  (66 gen JSONs, 23 server logs).
- Driver: scripts/ngram_spec_ab.sh (12-consecutive-QUIET, sibling mesh, mirrored
  passes, one re-run per violator); resume: scripts/ngram_resume.sh; parser:
  scripts/ngram_spec_verdict.py (legs/drift/acceptance/[mtp-dv] overlap).
- Priors: docs/FRESH-LEVERS-20261213.md (rank 1, "+10-40%" RESEARCH estimate),
  PR #22168 (treo config + the low-acceptance-streak reset — in-tree),
  #33299 (code-rewrite +56% @79%; JSON collapse 10.9%), the 3090 A3B matrix
  (ngram-mod negative — expert saturation), results/mtp-fused-dv/README.md (the
  MTP economics + the B>1 MMVQ gap), results/mtp-draft-verify-design/README.md
  (the fused-kernel design + the B≤8 eligibility bound),
  results/2026-12-12-host-tuning-baseline/README.md (the 45.16 anchor).
- Labels: sibling +32-37% / +56% / 3090-negative = MEASURED elsewhere; B50
  numbers = MEASURED (this campaign, QUIET verdict-grade); "+10-40%" =
  RESEARCH-DIGEST estimate (superseded).
