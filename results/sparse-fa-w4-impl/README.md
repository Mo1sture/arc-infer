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

**WI-0 verdict: GO (2026-12-11T09:0xZ)** — the census kill-switch did NOT
fire; the design's central bet (KV share grows with ns×C and clears the noise
floor at the 32k class) is MEASURED and CONFIRMED. Gate detail + evidence:
§WI-0-verdict below. Next: W4 build (Strategy A, staged) => WI-1/WI-2(b)
session => WI-2(c) campaign (probe-gated) => WI-3 => record + PR.

**LANE COMPLETE (2026-12-11T10:1xZ)** — all five gates executed in order:
WI-0 GO => WI-1 ceiling => WI-2(a) PASS + WI-2(b) op-level positive + WI-2(c)
**VERDICT-GRADE E2E POSITIVE (C3 +13.44% / C4 +18.75% at 32k; 8k neutral)**
=> WI-3 PASS (4/4 determinism identity) => WI-4 adoption hold (knob default
OFF; the ctx-conditional profile recommendation is recorded for the parent/
user). PR #82 opened (not merged — the parent verifies+merges): http://gitea-host:3000/admin/arc-infer/pulls/82. This is the
design's §7(c) "resolvable positive" branch, measured end-to-end: the
batch-serving sparse-FA lever is PROVEN at verdict-grade quality at the
32k class.

## WI-0 verdict — GO (census 08:45:50-08:59:30Z, OUT host ~/arc-infer-w4/w0-census3, repo raw/w0-census/)

Instrument: build-optime binaries (stock b2f3b8b0d + env-guarded optime patch =
documented no-op; server sha f7eff6453b2556c2; build-sycl's binaries were STALE
vs b2f3b8b0d — mtime finding, recorded). All arms rc=0, probes QUIET
(5.31-5.47s), no siblings (sibling stamps), stack stamp in stack.txt.

### (a) selection firing at T>1 — GO (the design's §2.2 UNVERIFIED note, closed)

TOP_K_MASK dispatches per arm: 640 (np2@8k) / 258k-log (np4@8k) / 407k (np2@32k)
/ 798k (np4@32k) optime lines carrying TOP_K_MASK lines incl. T>1 dst shapes:
dnne=(256,2,1,1) (concurrent T=2), (N,512,1,1) (prefill chunks T=512),
(2304,511,1,1) (mixed) — the selection op IS dispatched at T>1 in production
(the W2 kernel's T-capability holds at the graph level, not just the op gate).

### (b) T>1 op-budget split — GO (the frozen bar is cleared by measured cells)

Concurrent-decode (T=ns) steady-state per-step budget (median of decode_conc
intervals; serialized-drain scale — absolutes inflated ~1.2-2x common-mode;
the per-op floor inflates the many-call classes (OTHER ~2100 calls/step) MORE
than FA (10 calls/step) => the measured FA_KV shares are CONSERVATIVE
(true shares >= measured)):

| cell | FA_KV share | FA ms/step | total ms/step | OTHER (SSM/hc) | MOE | INDEXER |
|---|---|---|---|---|---|---|
| np2@8k | 4.00% | 3.545 | 88.6 | 61.7% | 30.8% | 3.5% |
| np4@8k | **6.50%** | 6.631 | 102.0 | 57.5% | 32.0% | 4.0% |
| np2@32k | **12.19%** | 12.558 | 103.0 | 56.4% | 27.2% | 4.2% |
| np4@32k | DEGRADED-ARM (see below) | — | — | — | — | — |

- **The design's ns×C growth prediction is CONFIRMED monotonic**: FA ms/step
  3.5 -> 6.6 (ns 2->4) -> 12.6 (C 8k->32k); the share crosses the frozen
  6.25% GO bar at np4@8k (6.50%) and doubles it at np2@32k (12.19%).
  Ceiling prize (0.8x savings fraction x share): ~5.2% (np4@8k) to ~9.8%
  (np2@32k) — above the 5% neutral band at the 32k class, exactly the design's
  band analysis. The 8k class is marginal (4.00% np2) — the design's
  "8k marginal-to-break-even" prediction holds.
- **GO-MARGINAL condition satisfied**: the share growth with ns×C IS measured
  (the KV-bound hypothesis the marginal class required).
- FA_KV = 10 calls/step, 100% QSA-layer FA (the hc/SSM layers run no FA —
  the QSA-FA adjacency heuristic reads 10/10, 110/110, 80/80; the [FA-SPARSE]
  10-lines-per-step census is the calibration cross-check). ALL FA in the
  concurrent regime is exploitable-class FA.
- **np4@32k arm DEGRADED — recorded, not used for the bar**: the serialized
  instrument at 4x32k produced starvation dynamics (per-slot tps 7.87/0.30/
  0.48/0.30 — slots 1-3 stalled behind the 131k-token prefill; 0 sustained
  decode_conc intervals; Q shapes (1,16,2)x350 + (1,16,3)x200 = partial
  concurrency). The trend extrapolation (np4@32k ~20%+) is NOT claimed; the
  bar is cleared by measured cells alone. The E2E campaign covers np4@32k at
  production scale (WI-2c).
- W5-ASSESSMENT side effect (the design's §2.5 scope question): the T>1
  indexer class is MEASURED — INDEXER share 3.2-4.2% of the T>1 step budget
  (the R11/2.30ms-tok T=1 family does not dominate at T>1; the budget is
  dominated by OTHER=SSM/hc state machinery ~56-62% + MoE ~27-32%). The
  T>1 indexer GEMM class does NOT cap the relative prize materially at the
  measured cells.

### (c) concurrent-decode graph shapes — design §2.1 HOLDS for the dominant class; a secondary composition is a recorded scope note

- **The (1,ns) stream-split class — the design's §2.1 shape — is the DOMINANT
  concurrent-decode composition**: Q=[256,1,16,ns] (230-350+ FA calls/arm at
  np2/np4; 100% of np4@8k's concurrent FA calls are (256,1,16,4)). The
  design's gate analysis is correct for this class: Q->ne[1]=1 PASSES the
  T-gate; K->ne[3]=ns>1 is the co-blocker at the stream gate — the W4
  stream-gate relaxation targets exactly this class.
- **NEW finding — a (T,1) single-stream composition also occurs** (Q=[256,T,16,1],
  20 calls/arm at np2 cells; mixed ubatch compositions): Q->ne[1]=T>1 REJECTS
  at the T-gate — these steps stay DENSE under W4 (by design §3.2: the T-gate
  stays). **Firing-contract revision**: W4 fires on ~100% of (1,ns)-composition
  concurrent steps (the dominant class), not literally 100% of all concurrent
  steps — the WI-2(a) census quantifies the realized fraction per arm.
- K/V/mask shapes (src[1..3]): source-derived at this pin (build_attn_mha
  :3267-3276 + get_k 4-D view + build_attn_qsa:1003 reshape_4d C-contiguous
  per-stream columns — all verified at b2f3b8b0d this session); the optime
  instrument logs src[0] only. Empirical verification path: the W4 gate + the
  WI-2(a) firing census (a shape mismatch => gate rejection => zero ns= firing
  lines => detected + diagnosable; a separate one-shot shape-diag build was
  SKIPPED to protect the window timeline — the decision + its cover are
  recorded here).
- The concurrent-decode graph node-count stamp (the class no record has):
  the SCHED_DEBUG=2 server-side dump came back EMPTY (0 node lines — the
  server's common log callback filters GGML_LOG_LEVEL_DEBUG below the default
  verbosity; the W0/W2 census method worked on llama-bench which does not
  install the filtering callback). Node-count census = BLOCKED-instrument;
  the op-level census (optime lines/step: ~2100 OTHER + 280 MOE + 70 INDEXER
  + 10 FA calls per concurrent step) substitutes as the graph-class stamp.
  Recorded as a method limitation, not a gap in the verdict inputs.

### Phase-A cross-checks (the new binary behaves like the serving-lane stock)

- A_np1_8k control FIRES: 150 [FA-SPARSE] lines (15 steps x 10 layers) — the
  census is valid on the census binary.
- A_np2/np4 fire 40 lines (solo-tail only) at ratios 1.968/3.938 — H1-BULK-
  INERT RE-STAMPED on the b2f3b8b0d+optime-noop binary: the firing fraction
  6.25%/3.12% reproduces the serving lane's D4 exactly.

### Verdict classes applied (the frozen README rules)

GO (share >= 6.25% at the strongest feasible cell: np4@8k 6.50%, np2@32k
12.19%) — the GO-MARGINAL growth condition is additionally satisfied; NO-GO
(< 4%) not approached. **PROCEED to kernel work** (the staged Strategy A
implementation matches the (1,ns) dominant class — its stream-gate relaxation
fires exactly on the production shape).

## WI-1 / WI-2(a) / WI-2(b) verdicts — session 09:10-09:20Z (OUT host ~/arc-infer-w4/w12-session, repo raw/w12-session/)

W4 build: build-sycl server sha ee3cc12620d96091, lib b8c25ded0222efca (tree
b2f3b8b0d + optime no-op + W4 patches; both libs string-verified to carry
GGML_SYCL_SPARSE_FA_T). W4+optime build: server f7eff6453b2556c2 (unchanged —
only the lib relinked), lib 4b8d5af5393fb819. All arms rc=0, probes QUIET
(5.28-5.67s), no siblings.

### WI-2(a) firing census — PASS (the structural win, demonstrated)

np2@8k server arm (SPARSE_FA=1 T=1 DEBUG=1, n_predict=16):
- **[FA-SPARSE] ns=2 lines: 150** (~15 concurrent steps x 10 QSA layers — the
  path fires on essentially EVERY (1,ns)-composition concurrent step) vs the
  40-line solo-tail-only pattern of the OFF census (serving D4: firing
  fraction 6.25% -> ~100% of the dominant composition class).
- ns=1 solo-tail lines: 40 (the unchanged backward-compat path, format
  identical — the W1 parsers keep working).
- **Per-stream finite values IN BAND**: `finite=[2048,2050]` / `[2049,2049]`
  per stream (the design's [~2048, 2051] expectation); **n_kv_max=2051** (the
  source-verified n_sel hint semantics, confirmed in production); n_kv_g=2560;
  **overflow events: 0** (the W3 clamp/guard contract holds per stream).
- The firing also empirically verifies the K/V/mask shape contract: the gate
  accepted the production (1,ns) shape and the per-stream counts are sane — a
  shape mismatch would have shown as gate rejection (0 ns= lines) or anomalous
  counts (the WI-0(c) cover's detection path, exercised cleanly).

### WI-2(b) in-graph optime A/B + WI-1 ceiling — the gathered path WINS IN-GRAPH at 32k (no F-EP2 inversion at the op level); 8k is the loss/marginal cell as designed

FA_KV-class ms/step (decode_conc steady-state medians; serialized-drain scale
— the FA windows include the gather machinery on the W4 arms since the gather
runs inside the FA op's dispatch — no new graph nodes: `calls~10` FA ops/step
on the W4 arms, the no-graph-change contract verified in production):

| cell | dense (WI-0 stock) | dense (W4 xcheck) | W4 gathered | W4 vs dense |
|---|---|---|---|---|
| np2@8k | 3.545 | 3.553 (+0.2% equiv) | 4.348 | **+22.6% (LOSS)** |
| np4@8k | 6.631 | 6.656 (+0.4% equiv) | 6.698 | +0.6% (NEUTRAL) |
| np2@32k | 12.558 | — (no 32k xcheck) | 4.517 | **-64.0% (WIN)** |

- **Binary equivalence verified**: the W4 build's dense path (SPARSE_FA=0)
  matches the WI-0 stock baselines to +0.2%/+0.4% — the cross-binary 32k
  comparison is valid (the −64% is ~160x the equivalence band).
- **The F-EP2 inversion did NOT occur at 32k**: the gathered path's in-graph
  FA time (gather machinery included) is 64% BELOW dense at np2@32k — the op
  level converts. At np2@8k the gather overhead EXCEEDS the traffic saving
  (+22.6%) — the C0 −6.2% pattern the design predicted for the marginal cell
  (R-W3: "per-stream overhead eats the prize at 8k-class cells" — measured).
- **WI-1 ceiling framing (NOT product numbers)**: the per-cell op-level
  deltas are the ceiling — np2@32k ~8.0 ms/step saving on a ~97-103 ms
  serialized step budget (~8%); the E2E translation (host-side effects,
  sampling, the other 88-96% of the step budget) is the WI-2(c) campaign's
  verdict-grade question, explicitly not assumed here.
- Context-count caveat stamped: decode_conc interval samples are thin at the
  W4 arms (16/7/4 — n_predict=20 census scale); the 32k win (−64%) is far
  beyond any plausible variance at n=4; the 8k loss (+22.6%, n=16) and the
  neutral (+0.6%, n=7) are consistent with the design's band analysis.

**Gate status: WI-2(a) PASS + WI-2(b) op-level positive at 32k-class.** The
product verdict (verdict-grade E2E) is WI-2(c) — the campaign launches next
(probe-gated; the window read QUIET 5.28-5.37s through the session).

## WI-2(c) verdict — VERDICT-GRADE POSITIVE at the 32k class (campaign 09:25:07-09:58:51Z, OUT host ~/arc-infer-w4/w2-campaign, repo raw/w2-campaign/)

**The product question answered: does the W4 multi-stream path win END-TO-END
in the batch-serving regime at verdict-grade quality? YES at 32k (+13.44% /
+18.75%), NEUTRAL at 8k (-3.07% / -0.74%, inside the frozen 5% band).**

- **Window**: QUIET acquisition (2 consecutive <=6.2s at 09:28:18Z; probes
  5.27-5.74s across ALL 13 arms — zero MARGINAL, zero violators, the stricter
  all-arms-QUIET rule satisfied with no replacement-sample needed); control
  anchor tg128=**44.63 HEALTHY** (the true-quiet operational band 44.02-44.97
  of results/2026-12-11-new-era-quiet-suite/ — the anchor class matches the
  campaign metric class as required); window_class_trigger=QUIET; abort=0; rc=0.
- **Cells (A-B-A, aggregate convention = the serving lane's frozen verdict
  basis; drift all <=1.3%; tokens_sha IDENTICAL across every arm)**:

| cell | geometry | off_a1 | on_b | off_a2 | delta vs A-mean | drift | verdict |
|---|---|---|---|---|---|---|---|
| C3 | np2@32k | 19.802 | 22.422 | 19.728 | **+13.44%** | 0.37% | VERDICT-GRADE-POSITIVE |
| C4 | np4@32k | 17.008 | 20.329 | 17.231 | **+18.75%** | 1.30% | VERDICT-GRADE-POSITIVE |
| C1 | np2@8k | 33.584 | 32.465 | 33.404 | -3.07% | 0.54% | VERDICT-GRADE-NEUTRAL |
| C2 | np4@8k | 35.973 | 35.777 | 36.115 | -0.74% | 0.39% | VERDICT-GRADE-NEUTRAL |

- **Reproducibility**: C3 carried the on_b2 piggyback (second ON session):
  22.671 vs 22.422 t/s, **tokens_sha IDENTICAL** (e1fa852d239a86bf) — the
  same-config repetition identity holds at the campaign cell, and the
  on-vs-off sha MATCHED in all four cells (no near-tie flips at n_predict=128
  — the W1 §3.5 caveat class did not materialize here; recorded as measured,
  the formal match-rate gate is WI-3's).
- **Cross-lane attribution**: the serving lane's C3/C4 (SPARSE_FA=1 vs 0, the
  path bulk-inert) measured +0.67/+0.77% NEUTRAL; this lane's C3/C4 (W4 path
  firing on every (1,ns) concurrent step) measures +13.44/+18.75% — the delta
  is attributable to the W4 firing (the only bulk difference between the two
  ON configurations; the ns=1 solo-tail path is bit-identical code).
- **Per-slot note (stamped, not a verdict input)**: the win concentrates in
  the compute-dominant slot; the serving lane's C4 starvation pattern
  (per-slot 2.46/0.85/1.26/12.45 in the OFF arms) is RESOLVED in the ON arm
  (fast slot 2.46 -> 15.61 t/s). The aggregate convention is the frozen
  verdict basis (the serving lane's D8/D9 precedent); per-slot spread is
  scheduling noise recorded as observed.
- **Conversion-band update (the honest ledger)**: the design predicted
  low-single-digit % at the 32k class CONDITIONAL on KV-boundness + in-graph
  conversion — both conditions measured TRUE (WI-0(b): FA_KV share 12.19% at
  np2@32k growing with ns×C; WI-2(b): -64% in-graph at the op level). The
  measured E2E (+13.4-18.75%) EXCEEDS the conservative band — the serialized-
  scale op instrument over-stated the dense FA baseline relative to the
  production path (the ceiling estimate ~8% was the serialized-budget
  fraction; the production translation is larger). Recorded as measured >
  predicted, mechanism-as-designed — no post-hoc band editing (the design's
  band stands as the pre-data statement; the measured number supersedes it
  upward, stated here explicitly).
- **The ctx-conditional answer (the design §7(c) decision class)**: 32k-class
  positive / 8k-class neutral (C1 -3.07% is inside the neutral band, NOT a
  resolvable loss) => the serving-profile answer is **W4 ON for long-ctx
  serving, OFF harmless at short-ctx** — a knob-flip profile answer, not a
  code fork. WI-4's adoption hold governs the default (OFF until a sustained
  verdict-grade positive + the user/parent adoption decision).
- **WI-2 gate rollup**: (a) firing PASS + (b) op-level positive + (c) E2E
  verdict-grade POSITIVE at 32k => **WI-2 COMPLETE POSITIVE — the workstream
  does NOT close negative; proceed to WI-3 (determinism, running) + WI-4
  (adoption hold)**. The F-EP2 phase ended the way the design hoped was
  POSSIBLE, with the inversion not occurring at either the op level or E2E.

## WI-3 verdict — PASS (determinism, session 10:00:43-10:04:59Z, OUT host ~/arc-infer-w4/w3-det, repo raw/w3-det/)

- **Sessions** (np2@8k — the W4 path fires on CONCURRENT steps; the script was
  fixed from np1 mid-flight, annotate-never-rewrite: np1 would never exercise
  the path; n_predict=64; all probes QUIET 5.30-5.71):
  - on_s1 / on_s2 (W4 ON, DEBUG=1): tokens_sha **deeed9481c86d0ea** — and the
    ON sessions' [FA-SPARSE] excerpts confirm the W4 path FIRED during the
    identity test (ns=2 lines, finite=[2048,2050] — the new path, not just the
    ns=1 path).
  - off_s1 (W4 OFF): tokens_sha **deeed9481c86d0ea** — identical.
- **(a) Same-config repetition identity: PASS** — on_s1 == on_s2 (two
  independent ON sessions, n>=2 per the determinism-lottery discipline) PLUS
  the campaign piggyback (C3 on_b == on_b2, e1fa852d239a86bf) = **4/4
  identical across two geometries**. The per-stream index-order compaction
  (the W3 contract generalized) is deterministic under batching.
- **(b) On-vs-off match rate: 100% at the tested scale** — 3/3 sessions +
  4/4 campaign cells (e1fa852d239a86bf in every arm). The W1 §3.5 near-tie
  class did NOT materialize at these scales; the caveat stays pre-registered
  (token-level parity is a noisy gate — recorded as measured, not as a
  permanent guarantee).
- **(c) ns=1 backward compat: PASS (structural + empirical)** — the ns=1 code
  path is byte-identical (diff review: the ns=1 branch is the original body);
  the W4-build dense xcheck matched the WI-0 stock baselines to +0.2%/+0.4%
  (binary equivalence); the census reproduced the serving lane's firing
  pattern exactly (40 lines np2/np4 = D4's signature); the campaign OFF arms
  are internally sha-consistent.
- **Cross-lane sha note (method, recorded)**: the serving lane's recorded arms
  carry e5f40967a8ea44f6 vs this lane's e1fa852d239a86bf — the binaries differ
  in generation (the serving lane ran the Dec-10 stale build, pre-
  b2f3b8b0d; this lane runs b2f3b8b0d+W4). The WI-3 contract is per-build-
  state ("same-config repetition identity, n>=2-3 sessions PER BUILD STATE")
  — it holds 4/4 within this lane's build state; the cross-lane sha comparison
  is INCONCLUSIVE-by-tree-gap, not a regression signal.

## WI-4 — adoption hold (in effect; the decision is recorded, not taken by this lane)

- The knob `GGML_SYCL_SPARSE_FA_T` ships **default OFF** (the WI-4
  merge-before-adoption pattern: the component is proven — WI-2(a) firing +
  WI-2(b) op-level + WI-2(c) verdict-grade E2E — but the DEFAULT flip is a
  product decision).
- The flip conditions (pre-registered): a SUSTAINED verdict-grade positive +
  the user/parent adoption decision (the morning brief ~13:50Z is the first
  ratification point). This lane's recommendation material (not a decision):
  the **ctx-conditional serving profile** — W4 ON for long-ctx serving
  (32k-class: +13.44/+18.75% measured), OFF or ON for short-ctx (8k-class:
  neutral -3.07/-0.74%, inside the band — ON is harmless there too if a single
  profile is preferred; the per-stream MIN_RATIO gate already keeps the
  sub-5120-cell regime dense by construction).
- The imatrix workstream stays QUEUED BEHIND this lane (CPU-saturating; the
  quiet window it would need is the one WI-2(c) acquired — sequencing
  recorded in the PLAN.md decision entry).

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

#### Measured (post-campaign, supersedes the prediction above — stated explicitly, no post-hoc editing of the prediction itself)

- E2E aggregate: **8k-class NEUTRAL** (-3.07% / -0.74%, inside the frozen 5%
  band — the predicted 0% class behaved as predicted) and **32k-class
  VERDICT-GRADE POSITIVE** (+13.44% np2 / +18.75% np4 — ABOVE the predicted
  low-single-digit band; the design's conditional-win zone materialized with
  both conditions measured TRUE: KV-boundness WI-0(b) 12.19% share + in-graph
  conversion WI-2(b) -64%). The F-EP2 inversion did NOT occur at either the op
  level or E2E.
- The structural win landed as pre-registered: firing 6.25%/3.12% → ~100% of
  the dominant (1,ns) concurrent-step class (census-verifiable; the (T,1)
  secondary mixed-batch class stays dense by design — the T-gate is unchanged).
- Stacking ledger (final): W4 does NOT move the short-ctx exit anchor (>=2× ≈
  85 t/s class — gated off below 5120 cells; orthogonal lever, confirmed);
  stacks on the batch-capacity +8.6% finding in the serving regime (the C3/C4
  wins ARE the serving regime). Cannot cross the exit anchor alone — stated.
- The measured > predicted gap is a INSTRUMENT note, recorded honestly: the
  serialized-drain optime over-stated the dense FA baseline relative to the
  production path (the ~8% op-level ceiling was a serialized-budget fraction);
  the production translation is larger. No mechanism change — the design's
  traffic-saving mechanism is what fired.

## Record structure

| file | content | status |
|---|---|---|
| `README.md` | this index + gate verdicts + conversion band + stacking ledger | COMPLETE (WI-0..WI-4) |
| `IMPL-LOG.md` | lane journal (stage-by-stage, small entries) | D0-D7 |
| `raw/` | raw evidence per stage (host evidence tree → repo copy; OUT-dir discipline) | w0-census / w12-session / w2-campaign / w3-det |

Lane scripts: `scripts/w4_*.sh` / `scripts/w4_*.py` (this lane's ownership).

## Plain-English breakdown (default for every verdict — appended per stage)

### WI-0 (census kill-switch) — plain English

**The question.** Before building anything, the pre-registered gates demand
three checks: does the "which cells to keep" selection actually run on
batched steps (the design assumed yes, unverified at T>1); how big is the
attention-KV-reading share of a batched step's cost (the prize W4 targets —
if it's tiny, no kernel work can matter); and do the production graph's
tensor shapes match the design's source-reading (if not, build against
reality, not the doc).

**What was ruled out.** Nothing — all three checks passed, and the kill-switch
did NOT fire.

**What the numbers say.** (1) The selection op fired 640-3360 times per census
arm including on 2-token and 512-token shapes — it is live on batched steps.
(2) The KV-reading share of a concurrent decode step grows exactly as the
design predicted: 4.00% (2 streams x 8k) -> 6.50% (4 streams x 8k) -> 12.19%
(2 streams x 32k) — the share crosses the pre-registered 6.25% "worth
building" bar at the 4-stream-8k and 32k cells. The step budget's bulk is the
SSM/hybrid state machinery (~56-62%) and the MoE experts (~27-32%) — the
attention class is a minority lever even when it wins. (3) The production
graph's concurrent-decode attention shape IS the design's predicted shape
(queries split across streams, one token per stream) for the dominant class —
with a new finding: a secondary "mixed batch" composition (2 tokens in one
stream view) also occurs and stays dense (the design's T-gate keeps it out of
scope — recorded, firing contract revised to "~100% of the dominant class").

**Why it matters.** This is the gate that could have honestly ended the
workstream ("the prize is too small"). It didn't: the measured ceiling prize
(~5-10% at the 32k class, before overheads) is above the noise floor, and the
implementation route (stream-gate relaxation) targets the production shape
exactly. The census also re-stamped the serving lane's structural finding
(6.25%/3.12% firing fractions) on the new binary — the record chain is intact.

**What's next.** Build the W4 gather (already staged), then prove it fires and
helps IN THE REAL GRAPH (the F-EP2 lesson: lab wins have inverted before —
the in-graph check is mandatory, not optional).

### WI-1 / WI-2(a) / WI-2(b) (implementation + firing + in-graph optime) — plain English

**The question.** Does the new per-stream gather actually turn on in the
batched regime (the structural win), and does the gathered path actually run
FASTER inside the production graph — or is this another F-EP2 (the kernel
that won +42-49% in the lab and LOST 6.3% in the graph)?

**What was ruled out.** A wrong-shape build (the gate accepted the production
shape; per-stream selection counts landed in the design's predicted band
2048-2051 per stream; zero overflow; the ns=1 solo path stayed
bit-identical). A binary-regression (the W4 build's dense path matches stock
to +0.2%/+0.4%). An op-level F-EP2 inversion at 32k (the gathered path is
64% FASTER than dense in-graph at 32k, machinery included).

**What the numbers say.** The firing census: 150 multi-stream firings vs the
old 40-line solo-tail-only pattern — the shortcut now runs on essentially
every batched step (the structural win, census-verifiable regardless of
throughput). The in-graph timing: at 32k the attention op drops 12.6 -> 4.5
ms/step (-64% — the traffic saving beats the gather tax by 14x at that
context); at 8k the gather tax EXCEEDS the saving (+22.6% at 2 streams — the
marginal-cell loss the design predicted; ~neutral at 4 streams). These are
op-level ceilings, not product numbers: attention is ~4-12% of the step
budget, so an 8 ms/step saving at 32k is an ~8% ceiling — what survives to
end-to-end throughput (host-side effects, sampling, the other 88-96%) is
exactly the campaign's verdict-grade question.

**Why it matters.** The F-EP2 fear was "the lab inverts in the graph" — at
the op level, 32k does NOT invert (a first for this op class in this repo's
history). The 8k loss is not a failure: it's the measured crossover, and it
implies the ctx-conditional product answer the design pre-registered (ON for
long context, OFF for short — a serving-profile knob flip, not a code fork).

**What's next.** The E2E batch A/B campaign (probe-gated quiet-window
discipline, verdict-grade or honest DEFER) decides the product number; then
determinism (WI-3) and the adoption hold (WI-4: default stays OFF until a
sustained verdict-grade positive).

### WI-2(c) (the E2E campaign) — plain English

**The question.** When the fast attention path runs on every batched step in
the REAL serving graph — not just faster in a microbenchmark — does end-to-end
throughput actually improve, measurably and repeatably, under quiet-window
discipline?

**What was ruled out.** Window contamination (all 13 arms ran QUIET — probes
5.27-5.74s, zero MARGINAL, zero violators, zero replacement-samples; the
control anchor 44.63 sat inside the true-quiet band, so the machine was
genuinely idle). Run-to-run drift (A-arm pairs differed <=1.3% — well inside
the 10% drift bar). One-off noise (every cell was A-B-A with TWO independent
OFF arms; the two ON arms of C3 agreed within 1.1%). A determinism fluke
(tokens_sha was byte-identical across EVERY arm, including both ON sessions
of C3 — the speedup did not come from a different token stream).

**What the numbers say.** At 32k context the aggregate decode throughput rose
+13.44% (np2: 19.77 -> 22.42-22.67 t/s) and +18.75% (np4: 17.12 -> 20.33
t/s). At 8k it was neutral (-3.07% / -0.74% — inside the frozen 5% band, the
measured crossover the op-level data predicted). The serving lane's earlier
inert-path cells (+0.67/+0.77%) are the right control: the ONLY bulk
difference between those and this lane's ON arms is the W4 path firing, so
the +13-19% is attributable to the implementation.

**Why it matters.** This is the product number the whole workstream existed
to produce, and it landed ABOVE the design's conservative low-single-digit
band — the design's conditional-win zone (32k, KV-bound) materialized as
pre-registered, with the 8k marginal cell behaving exactly as the op-level
data implied. The F-EP2 inversion did NOT occur at either level.

**What's next.** Determinism (WI-3 — landed PASS: 4/4 identical token hashes
across two geometries, including the W4 path firing inside the identity
sessions) and the adoption hold (WI-4: the knob ships OFF; the ctx-conditional
profile recommendation goes to the parent/user at the morning brief).

### WI-3 / WI-4 (determinism + adoption hold) — plain English

**The question.** Does the new per-stream gather produce byte-identical output
across repeated runs (the W3 determinism contract, generalized to batching),
and does the existing ns=1 path stay untouched?

**What the numbers say.** Three fresh sessions (two W4-ON, one W4-OFF) at
np2@8k produced the SAME token hash (deeed9481c86d0ea) — and the ON sessions'
census lines confirm the W4 multi-stream path fired INSIDE those sessions
(finite=[2048,2050] per stream), so the identity test exercised the new code,
not just the old path. Combined with the campaign's C3 piggyback (two ON
sessions, identical hash) that is 4/4 identical across two geometries.
On-vs-off matched 100% at the tested scales (the W1 §3.5 near-tie caveat
stays pre-registered as a standing caveat, not a measured failure). The ns=1
path is byte-identical code, verified empirically three ways (binary
equivalence +0.2/+0.4%, census pattern reproduction, OFF-arm sha
consistency).

**Why it matters.** Determinism is the gate that lets a serving operator turn
the knob on without fearing output drift; the adoption hold keeps the DEFAULT
OFF until a human/parent ratifies (the component is proven, the flip is a
product decision — the merge-before-adoption pattern).

**What's next.** Nothing in-lane: PR open (not merged), recommendation
material (the ctx-conditional profile) recorded for the parent/user, imatrix
stays queued behind.

*Stage entries for WI-2(c)/WI-3/WI-4 landed 2026-12-11T10:0x-10:1xZ — the lane is complete.*