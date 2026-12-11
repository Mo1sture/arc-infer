# sparse-fa-w4-impl — W4-class T>1-capable (multi-stream) sparse-FA selection+gather: implementation record

**Lane**: W4 implementation (GPU lane) — the route designed in
`results/sparse-fa-w4-design/` (PR #81, merged a45c14d). Dispatched 2026-12-11
~07:57Z by the external watchdog under the pre-registered recommended-path
backstop (decision + rationale recorded in docs/PLAN.md decision log, this
branch's EOF entry).
**Branch**: `sparse-fa/w4-impl` (base a45c14d). **Sole host-GPU owner** at
dispatch; host gpu-host (B50 16 GB, KVM guest, xe driver).
**imatrix QUEUED BEHIND this lane** (CPU-saturating; would consume the quiet
window this lane's WI-2(c) phase must probe-poll).

## Status

SKELETON — record grows in small commits (work-style mandate). This index is
the resume anchor. Gate verdicts land here IN ORDER (WI-0 first); each stage's
verdict is committed before the next stage starts.

## The design of record (cited, never re-derived)

`results/sparse-fa-w4-design/README.md` §1-§8. Strategy A (the primary route):
reuse the W2 `TOP_K_MASK` selection AS-IS (already per-token/per-stream-capable,
bit-exact 74/74 incl T=4; no new selection op) + extend `fattn-sparse.cpp`'s
gather PER-STREAM (per-stream index lists + per-stream gathered K/V/mask +
re-dispatch the UNCHANGED VEC single-query kernel on the gathered shape — no
new op, no graph change, no new FA kernel). The applicability gate is DOUBLE:
the T-gate (fattn-sparse.cpp:214, `Q->ne[1] != 1`) AND the stream-gate
(:218-220, `K->ne[3]/V->ne[3]/mask->ne[2]/mask->ne[3] != 1`); in the
kv_unified=false concurrent decode (T=n_slots, 1 token/stream) `Q->ne[1] =
T/n_stream = 1` PASSES the T-gate — the stream-gate is the co-blocker. The T>1
firing mechanism = relax the STREAM gate for the decode shape (T-gate stays:
prefill/MTP-verify stay dense) + per-stream MIN_RATIO.

## Pre-registered gate matrix (binding — frozen BEFORE this lane's data arrives)

| gate | instrument | GO rule | NO-GO rule |
|---|---|---|---|
| WI-0 census kill-switch | SCHED_DEBUG=2 graph census + optime-class op-budget split (T=ns, 8k+32k) | (i) selection fires at T>1 AND (ii) KV-read share >= bar AND (iii) graph shapes match design §2.1 | (i) fails → re-derive; (ii) fails → **close bounded-small, no kernel work**; (iii) fails → re-derive gather design |
| WI-1 lab microbench | kernel-lab: gathered-shape VEC re-dispatch rate + compaction/gather launch cost | ceiling data lands (NEVER a product number — the F-EP2 inversion is binding) | n/a (ceiling only) |
| WI-2 graph-context validation (MANDATORY) | firing census + in-graph optime + E2E batch A/B verdict-grade (probe-gated, all-arms-QUIET, W0-class anchor, sibling ps-check mesh) | path FIRES (structural, ~100% of concurrent steps) + verdict-grade positive at >=1 feasible cell | **verdict-grade negative across all feasible cells → CLOSE the workstream honestly (the F-EP2 D14 precedent)** |
| WI-3 determinism | tokens_sha on-vs-on repetition identity (n>=2-3); on-vs-off match-rate gate (W1 §3.5 near-tie caveat); ns=1 backward-compat bit-identical | on-vs-on identity holds; ns=1 path bit-identical | identity breaks → determinism close |
| WI-4 adoption hold | — | default flips ONLY on verdict-grade WI-2(c) positive | negative/defer → default stays OFF (merge-before-adoption) |

### WI-0(b) bar — operationalization (pre-registered, frozen pre-data)

The design proposes: "the KV-read time share must be >= 2x the gather-overhead
class estimate — basis: the C0 −6.2% overhead anchor". Operationalized here as:

- **Primary bar (noise-floor form, binding)**: `0.8 × KV_read_share(32k×4) >=
  5%` ⟺ **KV_read_share(32k×4) >= 6.25%** — i.e. the ceiling prize (80%
  traffic-saving fraction × KV share, elasticity <= 1 per the F-EP2 precedent)
  must reach the frozen 5% verdict-grade neutral band. Below it the prize is
  bounded below the noise floor → **close bounded-small, no kernel work**.
- **Design 2x form (cross-check, reported)**: gather-overhead class estimate
  G := 6.2% E2E (the C0 −6.2% measured exposed overhead at 8k single-stream —
  the only measured overhead anchor that exists; gross gather overhead is
  >= 6.2% since it nets against a positive traffic credit). The strict form
  asks KV_read_share >= 2G = 12.4%. Reported alongside; the binding test is
  the noise-floor form above (the design's own wording marks the 2x form a
  "proposal"; its binding clause is "below that the ceiling prize is bounded
  below the noise floor").
- Verdict classes: **GO** (share >= 6.25%), **GO-MARGINAL** (share in
  [4%, 6.25%): the prize is below the band at elasticity 1.0, but the census
  class split itself is new evidence — proceed to WI-1/WI-2 with an explicit
  marginal stamp ONLY if the measured class split also shows the FA-KV share
  growing with ns×C as the design predicts (the KV-bound hypothesis); otherwise
  NO-GO), **NO-GO** (share < 4% → close bounded-small).
- Instrument caveats stamped with every number: optime-class census =
  serialized-drain scale (absolutes inflated ~1.2-2× common-mode; RATIOS
  robust — the results/2026-12-08-tier-envelope/pathology-investigation/optime/
  method precedent); class attribution by op role from the per-node log.

### WI-2(c) campaign rules (pre-registered, frozen pre-data)

- Probe-gated acquisition (the sparse_fa_w2_amend.sh pattern): sha256-1GB
  probe ~2-min cadence until 2 consecutive <= 6.2s (QUIET), time-boxed deadline
  → best STABLE window (<= 12s, class stamped honestly) or DEFERRED exit rc=3.
- Cells: the serving lane's C1-C4 geometry re-run (np2/np4 × 8k/32k per slot),
  W4 knob ON vs OFF, same-window A-B-A, n_predict per the serving-lane cell
  table. W0-class control arm (-p 512 -n 128 -r 3) as the window-quality anchor
  (tg-class anchor for the tg-class campaign metric; quiet control class 42-44,
  healthy >= 34.9).
- **Stricter verdict rule (user-set)**: EVERY arm must run QUIET — zero MARGINAL
  tolerance; a violator re-runs ONCE with a pre-registered replacement sample on
  record; a standing violation → rc=3 DEFER, never laundered.
- Batch abort floors AGGREGATE-based (the D7 misfire lesson), not per-slot.
- Sibling ps-check bracket mesh before every arm launch + probe burst
  ([s]parse_fa|[l]lama-server|[k]nob_ab|[f]ep2_e2e|[f]ep2_knob|[s]ha256|[w]4);
  stamp sibling_active=yes/no per arm. Overlap recorded, not auto-voiding.
- Verdict-grade iff all arms QUIET-class (per-arm class-POST stamps = campaign
  truth; acquisition stamps != campaign truth) + drift <= 10% + control anchor
  healthy-class. A verdict-grade NEGATIVE closes the workstream (recorded
  honestly = success).
- Pre-registered neutral band: 5% (the serving-lane frozen band); variance
  budget: drift <= 10% between A arms.

### Conversion band + stacking ledger (the design's honest statement — carried)

- E2E aggregate: 0% (8k-class — ~120 MiB/19% traffic saving eaten by the
  3×-n_sel gather tax) to low-single-digit % (32k-class — ~2.0 GiB/80% saving,
  IF the batch decode is KV-bound AND in-graph conversion holds). F-EP2
  inversion risk stated (lab +42-49% → in-graph −6.3% precedent).
- The structural win — firing fraction 3-6% → ~100% of concurrent steps —
  lands REGARDLESS of the t/s outcome (the census-verifiable deliverable).
- Stacking: W4 does NOT move the short-ctx exit anchor (>=2× ≈ 85 t/s class —
  gated off below 5120 cells; orthogonal lever); stacks on the batch-capacity
  +8.6% finding in the serving regime. Cannot cross the exit anchor alone.
- 'Undemonstrated' is itself a finding recorded honestly (below noise floor ≠
  no effect ≠ proven effect). Never default-ON an undemonstrated speedup.

## Record structure

| file | content | status |
|---|---|---|
| `README.md` | this index + gate verdicts + conversion band + stacking ledger | SKELETON |
| `IMPL-LOG.md` | lane journal (stage-by-stage, small entries) | D0 landed |
| `raw/` | raw evidence per stage (host evidence tree → repo copy; OUT-dir discipline) | empty |

Lane scripts: `scripts/w4_*.sh` / `scripts/w4_*.py` (this lane's ownership).

## Plain-English breakdown (default for every verdict — appended per stage)

*Stage entries land below as each verdict commits (symptom/question, what was
ruled out, what the numbers say, why it matters, what's next).*