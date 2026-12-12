# TIER-PLAN — pre-registered 2026-12-12 (~16:5xZ), BEFORE any conversion

Mission clause (1): "PROPOSE THE TIER PLAN FIRST ... PRE-REGISTER the plan +
decision rules in a commit BEFORE any conversion." This file is that commit's
content; it is frozen at pre-registration (amendments only as stamped addenda,
append-only — the #86 lane pattern).

## 1. Candidate classes + rationale (size vs quality role)

Source classes: the tier-envelope survey (results/2026-12-08-tier-envelope/ —
the bytes-vs-speed-vs-quality curve points: UD IQ2_XXS 21.78 GiB split vs
VAL-APEX IQ3_S-experts 26.7 GB single-file, "the second point on the curve")
+ docs/MODEL.md (the UD part-1 type histogram; the VAL variant = IQ3_S experts,
~3.45 bpw measured) + docs/CONVERTER.md §3 (S2 selection: the experts iq2/iq3
family FAST-VERIFIED; the rate-matrix-driven selection) + the pinned type table
(scripts/data/ggml_type_sizes.json, C-probe derived @ 0570c9701).

### The ladder (existing points — merged records, cited not touched)

- **UD ref** (1.1039±0.02467, part-1 11.05 GiB): the incumbent product artifact —
  direct BF16→IQ2 (unsloth), 93-chunk calibration, per-block IQ2 mix.
- **T2R #86** (1.2424±0.04942 = +12.55%, part-1 10.26 GiB): the IQ2-family
  converter tier, 80.12% imatrix — CLOSED-STRUCTURAL (coverage refuted as
  limiter at 6.7× scope; delta trajectory 12.2→12.76→12.55 = −0.21pp = noise).
- **tier-1** (1.2379±0.04587 = +12.2%, part-1 12.05 GiB): Q2_K fallback, no
  imatrix. KEY EVIDENCE for the plan: Q2_K (2.625 bpw — MORE expert bits than
  T2R's IQ2_XXS 2.0625/IQ2_XS 2.5) measured ≈ T2R within noise → **the 2.x bpw
  band is FLAT**; the quality moves at 3.4+ bpw.

### New tiers (this lane)

| tier | class | bpw | part-1 est | pair est | rationale (size vs quality role) |
|---|---|---|---|---|---|
| **T3** | IQ3_S uniform | 3.4375 | ~15.0 GiB | ~25.7 GiB | The primary candidate: the largest expert class with a **FAST-VERIFIED** dispatch row (vet RULES `experts_iq_mul_mat_id_FAST_VERIFIED` covers IQ3_S; VAL measurement 19.0 ms/tok byte-proportional healthy) + the **VAL-APEX precedent** (the B50-benchmarked sibling artifact — the tier-envelope survey's upper point) + imatrix-EXEMPT (no blk.40 bail — the #86 t2fix override NOT needed). Product role: the VRAM-ceiling candidate (part-1 ~15 GiB vs ~15.6 GiB free VRAM on the B50 — decode-marginal; pp buffer 0.87 GiB overflows → short-ctx serving class, stamped honestly). |
| **T4** | Q3_K uniform | 3.4375 | ~15.0 GiB | ~25.7 GiB | The **format-family contrast at identical bpw** (IQ codebook vs K-quant superblocks): the IQ3_S-vs-Q3_K PPL comparison answers "which family at this size?" — the product-familiar class (K-quants = the majority GGUF users). Dispatch: UNMEASURED expert row (the rate matrix covers the IQ family only — knowledge-gap row, honest; the optime sibling lane may fill it later, same class as tier-1's Q2_K row). |
| **T5** | Q4_K uniform | 4.5 | ~19.1 GiB | ~29.8 GiB | The **quality ceiling** (4.5 bpw = 2.2× the UD expert bits): the "does any tier beat UD?" data point (hypothesis: Q4_K PPL may land ≤ UD 1.1039 — the measurement decides) + the VRAM-exceeding product note (part-1 ~19.1 GiB > 16 GB card → host-partial serving class). Dispatch: UNMEASURED expert row (gap). |
| T6 (optional) | IQ3_XXS uniform | 3.0625 | ~13.5 GiB | ~24.3 GiB | The imatrix-REQUIRED class step (the #86 t2fix pattern carries: blk.40 experts → Q2_K override, 3/123 deviation stamped). Decision rule: run only if T3–T5 complete by 22:30Z (≥3h margin to the ~01:30Z soft bound); else honest close ("deferred — time bound; recipe recorded"). |

### Declined candidates (pre-registered with evidence)

- **IQ2_XS uniform** (2.3125 bpw, part-1 ~10.7 GiB): DECLINED — the 2.x bpw band
  is flat (the tier-1 Q2_K 2.625 bpw ≈ T2R IQ2 2.06–2.5 within noise: +12.2% vs
  +12.55%; the #86 CLOSED-STRUCTURAL finding) → a uniform IQ2_XS tier is a
  marginal step over T2R (same size class, ~noise-level PPL delta) AND it is an
  imatrix-REQUIRED class (the blk.40 t2fix override complexity for no ladder
  value). The ladder's next meaningful step is 3.44 bpw (T3).
- **UD-mix replica tier** (the per-block IQ2 mix from the UD header): recorded as
  a follow-up (isolates the uniform-mix residual from the chain residual per the
  #86 attribution) — not this lane (the D5 "block assignments without context =
  cargo-cult" precedent; the #86 verdict already bounded the mix residual).
- **Q5_K/Q6_K classes** (5.5/6.5625 bpw, part-1 ~23/26 GiB): diminishing — the
  PPL floor class (~1.08–1.10) is approached by UD's 93-chunk calibration; the
  4.5 bpw T5 bounds the useful range. Recorded, not converted.

### Tier design (all tiers)

- **Single axis = the routed-expert class** (uniform per role — the D5 precedent:
  uniform tier type, not UD's per-block mix). Non-expert roles = the parity base
  (types_parity.txt UD-dominant: shared Q8_0, attn Q6_K, qkv_gate Q4_K, output
  Q5_K, hc Q4_K/Q8_0, token_embd/PLE IQ4_NL) — the experts are 33.02B of the
  ~35B params (3×41×256×2048×512 elements), so the expert class dominates both
  size and quality; the PPL delta is expert-attributable (the #86 PLE
  decomposition precedent: part-2 byte-identical → delta body-attributable).
- **Type files** (generated from the parity base, sha-stamped, repo copies under
  `typefiles/`): the 3 expert lines swapped to the tier class
  (gate/up/down uniform); non-expert lines verified identical to the parity base
  (20b53d99…, 31 lines). IQ3_XXS: + the 3 blk.40 Q2_K overrides
  (specific-before-generic — the t2fix pattern, 34 lines).
  - types_iq3s.txt sha f713b0d144021587… / types_q3k.txt sha c4d306ba6eec456d… /
    types_q4k.txt sha 87428e8b97e679fd… / types_iq3xxs.txt sha e977ce65792a0bc7…
- **imatrix bank REUSE (no regeneration)**: `imatrix_t2r_final.gguf` (the 80.12%
  bank, 389,437,312 B, sha a32f5728…, KV self-declares chunk_count — re-verified
  at lane start). The bank is tier-independent (per-tensor importance stats on
  the Q8_0 model, tensor-name-keyed → valid for any target type). IQ3_S/Q3_K/Q4_K
  are all imatrix-EXEMPT (tensor_requires_imatrix @ llama-quant.cpp:3136-3153 —
  source-verified: only IQ3_XXS/IQ2_XXS/IQ2_XS/IQ2_S/IQ1_M/IQ1_S require; Q2_K
  only under Q2_K_S) → the blk.40 structural exclusion (#86 validity-floor
  finding: the NextN layer never routed) = warning-only for these tiers → **no
  t2fix override needed** (the blk.40 experts quantize to the tier class without
  imatrix guidance — recorded as a deviation note, the #86 Q6_K/IQ4_NL
  "warning-only, proceeded" class). The bank is passed anyway (uniform protocol —
  imatrix improves the quantize choice where supported: the IQ3_S codebook +
  the K-quant scale selection). No imatrix generation this lane = the spin
  -pathology class (#86's 12-skip run) is avoided entirely.

## 2. Conversion route (D1) — two-file tier-1 pattern, per tier

**Chosen: the tier-1 two-file route** (body `--no-ple --outtype q8_0` 38.2 GiB
transient → quantize body → delete body-q8 → emit pair from body-quant +
ple-quant). NOT the T2/T2R full-single-file route (56 GiB intermediate).

Disk math (the decision driver): full route Q4_K peak = 55.86 (full-q8) + 29.8
(full-quant) = 85.7 GiB > the ~71 GiB available after levers; two-file peak =
38.2 + 19.07 = 57.3 GiB ✓. Both routes proven (tier-1: two-file + emit; #86:
full + val_split); the two-file route is the disk-safe choice at 59–83 GiB free.

**ple-quant created ONCE, reused across tiers**: the PLE part is tier-invariant
(the `--ple-only --outtype q8_0` → IQ4_NL quantize is deterministic — the #86
PLE decomposition finding: part-2 byte-identical across tier-1/T2/T2R). Sequence:
convert ple-q8 (21.8 GiB) → quantize IQ4_NL (10.73 GiB) → delete ple-q8 →
ple-quant resident; each tier's emit reuses it; part-2 sha re-verified per tier
(expected identical: e953faa4… class — the T2R part-2 sha verification pending
at lane start; if it differs → per-tier part-2, the lever ladder absorbs +10.73
GiB/tier).

Per-tier sequence (markers under host `tiers-extra/<tier>/`):
1. convert body-q8 (38.2 GiB; ~12–18 min; guard ≥46G at stage start; verify size
   ∈ [38.0e9, 38.4e9] + 911 tensors — the tier-1 determinism class)
2. quantize body (tier type file + imatrix bank + `--allow-requantize` +
   `--override-kv general.name=str:Qwen4-35B-A3B` + base ftype = tier class +
   `-t 3`; guard: free ≥ output-est + 8G; wall pit-check: > 2× the T2R class
   (4080s scaled) → per-thread health sampling (#86 spin discriminator) + dfwatch)
3. delete body-q8 (the tier-1 Q2 step)
4. emit pair (emit_split_gguf.py --body body-quant --ple ple-quant --prefix
   Qwen4-35B-A3B-CONV-T{3,4,5}-{class} --verify — the tier-1 Q5 pattern)
5. delete body-quant (the pair holds the bytes; kept-if-disk rule D4)
6. gates: gate#1 gguf_validate (--type-sizes staged — the C8 lesson; 19/0/0
   VALID expected) + gate#2 vet_dispatch_coverage (GAP 0 expected; the expert
   class rows honest: IQ3_S FAST-VERIFIED / Q3_K+Q4_K UNMEASURED gap rows)
7. S5: L load test (the split-contract proof — "tensor not found" = defect) +
   P arms (tier + UD control, same window) + compare (D7 protocol)
8. pair lifecycle: delete after S5 (sha + recipe recorded — the tier-1 precedent:
   the tier-1 pair deleted with shas saved); the end-arbitration keeps the
   recommended tier's pair (re-emit via recipe ~1h if deleted mid-lane)

## 3. Decision rules (D2–D10)

- **D2 — imatrix bank**: reuse `imatrix_t2r_final.gguf` (80.12%, sha a32f5728…,
  re-verified at lane start); no regeneration (CPU-saturating ~10h — the #86
  lesson); tier-independent stats (tensor-name-keyed). blk.40 structural
  exclusion → warning-only for the exempt classes (no override); IQ3_XXS (T6) →
  the t2fix override (3/123 deviation stamped, the #86 pattern).
- **D3 — type files**: the parity base + the 3 expert-line swaps (generated,
  sha-stamped, repo copies under `typefiles/`, host copies md5-verified both
  sides — the staged-copies lesson). The S2 coverage guard per tier (Q0:
  convert_s2_select.py --coverage-from-gguf body-q8 → 0 uncovered — the parity
  role set unchanged) + the quantize dry-run (880ms class — the retry D13
  pattern) before the real run.
- **D4 — disk plan + lever ladder** (live df 59G at lane start; sibling build
  in progress — stamp sibling_active):
  - **L1 (execute at lane start — the retry's own projected cleanup)**: delete
    `t2r/quant/full-quant.gguf` (22,534,164,768 B — the retry disk ledger's
    "post-S5 delete full-quant → ~84G" step, never executed; the T2R split pair
    is the artifact; sha recorded pre-delete) → ~81.5G.
  - **L2 (execute at lane start)**: delete the t2r imatrix snapshots
    `.at_64..at_67` (~1.45 GiB — superseded by the final bank
    `imatrix_t2r_final.gguf`, kept) → ~83G.
  - **L3 (at pinch)**: delete the t2/split T2 pair (22.5 GiB — superseded by
    T2R: same type family, 80.12% vs 11.45% coverage; recipe: imatrix_t2.gguf
    (10-chunk bank, kept) + types_parity_t2fix.txt + full-q8 re-convert ≈ 1.5h;
    shas recorded in the merged ledger) — the post-hoc ratification flag (the
    Q1-lever governance).
  - **L4 (at pinch)**: delete the earliest-completed tier's pair (sha + recipe
    recorded; regenerable ≈ 1h — the tier-1 precedent).
  - **End-arbitration**: the recommended tier's pair kept (D8); the non-
    recommended pairs deleted after S5 (sha + recipe recorded).
  - Guards: body-quantize abort < (output-est + 8G); emit abort < (pair-est +
    6G); convert body guard ≥46G; dfwatch 60s in every write phase (the t2
    pattern — the trajectory is the record's resource note).
- **D5 — per-tier disk trajectory (pre-registered; measured values stamped)**:
  start ~83G (post-L1/L2) − ple-quant 10.73 resident → ~72G baseline; per tier
  (worst case Q4_K): body convert → ~34G free; body quantize → ~15G free (the
  pinch — the guard checks at stage start: 34 ≥ 19.07+8 ✓); delete body-q8 →
  ~53G; emit pair → ~23G; S5; delete body-quant + pair → ~72G (the cycle
  closes). IQ3_S/Q3_K (14.98 GiB part-1): the same shape with ~4G more margin.
- **D6 — gates**: gate#1 gguf_validate (the 19-check profile; VALID 19/0/0
  expected; --type-sizes tools/data/ggml_type_sizes.json staged — the C8
  lesson) + gate#2 vet_dispatch_coverage (--rates optime/agg_UD.csv agg_VAL.csv;
  GAP 0 / GAP-RISK 0 expected; the expert-class verdicts honest: T3 FAST-
  VERIFIED (the rule covers IQ3_S), T4/T5 UNMEASURED gap rows — PASS-
  CONDITIONAL class, same as tier-1/T2R) + the L-stage load test (the real
  loader = the split-contract proof). Tools staged fresh under
  `tiers-extra/tools/` with their data/ siblings (the staged-copies lesson).
- **D7 — S5 PPL protocol (t2r-identical)**: fixture ppl_sample.txt sha bb6b5357…
  (runtime-verified), 2×512 chunks, `-c 512 -b 512 -fa off`,
  `-ot per_layer_token_embd=CPU`, `-ngl 0` CPU arms; eval_harness ppl + compare
  (tol 0.02 = the same-artifact parity gate; the cross-artifact delta interpreted
  in-record per the tier-1 §8 / #86 precedent — a FAIL compare verdict IS the
  quality finding). **UD control arm per tier, same window** (#86 control
  pattern): the control must reproduce **1.1028–1.1039** (the merged reproduction
  band; 1.1039±0.02467 the point reference) — outside → window note + bounded
  arm re-run (3) before any verdict. VRAM window gate (--list-devices free
  ≥2000 MiB — the SYCL-init class) + bounded per-arm retry (3) carried from the
  merged driver. Zero GPU legs (the sibling owns the GPU; the sha256 window
  probe stamped for the record — informational, CPU arms window-robust).
- **D8 — verdict bands + recommendation rule**: Δ' := (PPL_tier − PPL_UD)/PPL_UD.
  Bands: Δ' ≤ +5% = **near-UD**; +5–10% = **moderate**; > +10% = **far** (the
  structural residual persists — the #86 class). Recommendation = the Pareto
  pick: the smallest part-1 with (Δ' ≤ +5%) AND (VRAM fit at the declared
  context: body + pp buffer 0.87 GiB + 2k KV ~0.8 GiB ≤ ~15.6 GiB free); the
  tie-break = dispatch coverage (FAST-VERIFIED > UNMEASURED). If none qualifies:
  the honest record ("no tier beats X" + the best tier + the serving notes). T5
  (Q4_K) answers "does any tier beat UD?" regardless of the VRAM fit (the
  quality-ceiling data point; the host-partial serving note stamped).
- **D9 — checkpoint discipline**: per-tier markers
  (`tiers-extra/<tier>/{conv,quant,split,gates,s5}.{done|fail}`); fresh OUT per
  attempt (archive never clobbered); hard-stop markers; walls reconstructible
  from log timestamps; the record row per tier (small commits — the work-style
  mandate). Pit-checks: the quantize wall > 2× the T2R class → per-thread CPU
  sampling (#86 discriminator: main pinned + workers frozen = spin class →
  kill + from-scratch re-run, the quantize is not resumable) + dfwatch; the
  outer bound: a tier wall > 4h → stop-and-record (the honest close). The
  spin-skip rules of #86 are pre-registered-but-inert (no imatrix generation
  this lane).
- **D10 — mesh**: ps-check (bracket patterns `[l]lama|[i]matrix|[q]uant|[c]onvert|[s]ha256|[o]ptime|[n]inja|[c]c1plus`)
  before every heavy phase + `sibling_active=yes/no` stamped per phase (the
  sibling = optime-discovery, GPU owner, build in progress at lane start — its
  probes read elevated during my CPU-heavy phases = the expected class, recorded
  not voided; my CPU load pushes its sha256 probes elevated per the brief).
  Zero GPU contact (the PPL arms -ngl 0; the SYCL init needs ~869 MiB free VRAM
  — the D7 VRAM gate handles the sibling's occupancy).

## 4. Record + PR (D11)

- Record dir `results/converter-quality-axis/tiers-extra/` (ADD-only — the
  merged #86/#87 records untouched); small commits; push as I work.
- PR opened via the Gitea API (NOT self-merged); the PLAN.md decision entry
  carried at TRUE EOF (last-at-EOF verified — the sibling lane's entry 952363a
  is on its own branch; my entry appends at my branch's EOF; the keep-both
  rebase at merge is the parent's).
- Honest closes: any tier infeasible on disk/RAM/time → the record row
  ("tier X infeasible — <cause>; recipe/lever recorded").
