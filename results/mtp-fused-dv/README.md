# MTP fused draft-verify — composite verdict (stage 2 of the architectural rethink)

Lane: **stage 2** of `docs/ARCHITECTURAL-RETHINK-20261212.md` — the batch-first
driver (the draft-verify step IS the batch). Question: does the fused DV kernel
(`GGML_SYCL_MTP_DV`, WI-2, in-tree since 324f4e7c2) turn MTP speculation
**positive end-to-end** — i.e. clear the no-MTP baseline on the fully-landed
composite build (router-fused + TOP_K_MASK + shexp-fused + indexer-qk + W4
sparse-FA + F-EP2-A + fusion stage 1)?

Priors: composite MTP economics were OPEN at **-4.4% / -11.5%** vs no-MTP stock
(all-on campaign, `results/campaign-allover/README.md`, tree 848682f12).

## Verdict

**The fused DV does NOT clear the no-MTP baseline on the stamped protocol.**
QUIET-window A-B (2026-12-13, w4-rem + persistent-kernel siblings frozen,
probes 5.45-5.65 s, pre-head-skip binary = tree 99b823190 build 22:36):

| leg | arms | result | grade |
|---|---|---|---|
| leg 2 — MTP value (fused vs no-MTP) | fused 34.64 vs nomtp 42.76 | **-19.0%** | VERDICT-GRADE (drift 0.2% / 1.6%) |
| leg 1 — fusion prize (fused vs stock-MTP) | fused 34.64 vs stock 23.84 | **+45.3%** | VERDICT-GRADE |

The fused kernel is decisively the best MTP expert path (+45% vs the stock
grouped path, which collapsed 39.25 → 23.84 since the all-on era), but MTP
speculation remains net-negative vs no-MTP: the draft-side fixed cost (4
forwards/round on a dispatch-bound machine) exceeds the amortization win.

## Campaign record — diag (2026-12-13T00:38-00:51Z, QUIET, verdict-grade)

Protocol: `scripts/mtp_dv_impl_e2e.sh` unchanged — server-based bounded
generations, stamped body (fixed 33-word instruction, n_predict=256,
temperature=0, seed=1234, cache_prompt=false), REPS=3 per arm, interleaved
passes, sha256-1GB probes pre/post per arm, energy2 pkg sampler.
Tree: `~/llama.cpp_mainline` @ 99b823190 (fusion/stage1), build 2026-12-12
22:36 (pre-head-skip). Guest: VM 105 (Arc Pro B50 16 GB).

| arm | knob deltas | reps (t/s) | mean | acceptance |
|---|---|---|---|---|
| nomtp-1/2 | no spec flags | 42.10/43.58/43.67, 41.33/43.35/42.57 | **42.76** | — |
| fused-1/2 | MTP_DV=1 (default) | 33.65/35.28/34.90, 34.00/34.62/35.38 | **34.64** | 0.59227 (138/233) |
| stock-1/2 | MTP_DV=0 | 24.48/24.05/25.19, 23.62/23.31/22.40 | **23.84** | 0.61404 (140/228) |
| fused-nw4 | + GGML_SYCL_SPARSE_FA=0 | 33.75/35.36/34.87, 31.84/33.87/35.01 | 34.12 | 0.59227 |
| fused-n3 | --spec-draft-n-max 3 | 31.68/31.45/32.28, 28.86/30.80/30.39 | 30.91 | 0.41471 (141/340) |
| fused-n4 | --spec-draft-n-max 4 | 27.99/28.44/28.06 | 28.16 | 0.31195 (141/452) |

(Rep 1 of each arm carries the warmup/JIT dip; pass means are the verdict
quantities. fused pass-1/pass-2: 34.61 / 34.67 — drift 0.2%.)

### Findings

1. **W4 sparse-FA is neutral on the MTP path** (nw4 34.12 ≈ fused 34.64) — the
   W4 flip (f6661b76a) does NOT explain the fused-arm regression vs the all-on
   era (37.41 → 34.64). Remaining UNVERIFIED candidates: the F-EP2-A MTP-DV
   sync (b2f3b8b0d — fused-kernel dot → dp4a form) and/or fusion stage 1
   (99b823190 — shexp router + indexer q/k; the nof1 knob screen below was
   confounded by sibling-lane contention, see next section).
2. **The stock grouped path collapsed** (39.25 all-on era → 23.84 now, -39%) —
   the fused kernel is now decisively the better MTP expert path (+45.3%).
3. **n_max > 2 loses**: acceptance decays with draft position (0.592 → 0.415 →
   0.312 for n_max 2 → 3 → 4), so the bigger verify batch never pays for the
   extra sequential draft forwards. Mean accepted length only 2.18 → 2.24 →
   ~2.3 while draft-side forwards grow 3 → 4 → 5 per round.
4. **Realized expert amortization at B=3 is 1.44x** (WI-4 overlap probe,
   K=2048 N=512: pairs=31680 distinct=21989) — the lab's 4.3-4.7× band is at
   B=4-8, which acceptance decay blocks (finding 3). The batch-first hope is
   acceptance-bound at this protocol.
5. **Draft-side fixed cost dominates**: the MTP round (2 draft steps + 1
   catch-up + 1 verify = 4 forwards / 2.18 tokens) pays ~4× the per-forward
   dispatch cost of the no-MTP path on this dispatch-bound machine; the byte
   savings (-35% modelled) do not convert. This is the structural reason MTP
   stays negative — the persistent-kernel lane (stage 3) is the structural fix.

## Head-skip patch (this lane's engine change)

`engine-patches-mtpdv/0002-head-skip-catchup.patch` — `src/models/qwen4exp.cpp`
(2 sites — main graph + graph_mtp): skip the LM head (`build_lora_mm(
model.output)`, 333.4 MiB Q5_K read) when the ubatch carries no output token.
The MTP catch-up decode (speculative `process()`) marks every token
output=false and never samples — its head read was pure waste (the design
record's "biggest lever"). Graph-cache safe: `n_outputs` is part of the graph
equality key (llama-graph.h), so head / no-head graphs never mix. Derived
expectation: +5-6% on the MTP arms (catch-up 383.46 → 45.74 MiB).

Committed in the guest tree as **af1f81155** (swept in by the concurrent
persistent-kernel sibling's "gated emission of GGML_OP_MOE_PERSISTENT" commit —
the qwen4exp.cpp diff of that commit is exactly the 2 head-skip hunks).

### Head-skip measurement (hs + hsab, 2026-12-13T02:13-02:43Z, MARGINAL/CONTENDED)

The persistent-kernel sibling lane ran consecutive llama-cli parity tests
throughout, holding VRAM + CPU — the window never went QUIET (probes 6.0-9.3 s,
CONTENDED >8.7 at times) and two arms OOM-crashed (rc=7). Honest stamp:
**NOT verdict-grade** (window), kept for direction.

| arm (head-skip binary, tree af1f81155) | reps 2-3 (t/s) | note |
|---|---|---|
| hs-nomtp-1 | 38.38 / 38.66 | rep 1 = 12.4 (JIT compile, new binary) |
| hs-fused-1 | 27.74 / 26.27 | declining reps — rising contention |
| hsab-fused-1 / -2 | 31.22/31.96, 28.59/28.39 | interleaved A/B |
| hsab-nomtp-1 / -2 | 37.95/38.09, 36.08 (22.24 outlier) | interleaved A/B |

leg2 on the head-skip binary (interleaved, CONTENDED window): **~-17%** vs the
pre-head-skip QUIET -19.0% — directionally a modest improvement (~+2pp),
consistent with (but not cleanly resolving) the derived +5-6% expectation;
the QUIET head-skip re-measurement is pending the sibling lane. Note the
tree-state confound: af1f81155 also carries the sibling's MOE_PERSISTENT
(gated emission, decode B=1 contract) — the nomtp B=1 decode may emit the
persistent core, so the hs/hsab nomtp baseline is not a clean 99b823190 control.

## Campaign 1 (2026-12-12T23:58 - 2026-12-13T00:06Z, MARGINAL — kept for reference)

First campaign (window opened QUIET 5.47/5.50 s, drifted MARGINAL mid-run as
the w4-rem sibling started): stock 31.47/23.89, fused 35.19/33.12, nomtp 42.87,
nomtp-2 PID-resolve FAIL, fused-ovl port-bind FAIL. leg1 +23.4% NOT-VERDICT
(drift 27.4%), leg2 -20.3% VERDICT-GRADE (drift 0.0%). Superseded by the QUIET
diag campaign; kept as the window-noise reference.

## Provenance

- Tree: `~/llama.cpp_mainline` — diag binary @ 99b823190 (build 22:36,
  pre-head-skip); head-skip binary @ af1f81155 (build 02:03). Knobs at defaults
  (MTP_DV=1, SPARSE_FA=1, TOP_K_MASK=1, SHEXP_FUSED=1, INDEXER_QK=1).
- Sibling lanes (concurrent, honest-stamped): w4-rem (OUT-remaining-2 frontier
  cells), persistent-kernel prototype (GGML_OP_MOE_PERSISTENT — stage 3).
- Priors: `results/campaign-allover/README.md` (-4.7% / -11.5%),
  `results/2026-12-08-mtp-attribution/README.md` (healthy +18-52%, old era),
  `docs/MTP-DRAFT-VERIFY.md` (design of record), `engine-patches-mtpdv/` (WI-2).
- Data: guest `~/arc-infer-mtp-fused-dv/{e2e,diag,hs,hsab}/` (arm_index.csv,
  gen-*.json, server-*.log, *.energy.csv).