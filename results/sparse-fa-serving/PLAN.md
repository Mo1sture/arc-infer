# PLAN — sparse-fa-serving measurement plan + PRE-REGISTRATION (D1, 2026-12-11)

**Status: PRE-REGISTERED — committed BEFORE any campaign data.** All decision
rules below are frozen at this commit; later amendments land as new D-entries
in IMPL-LOG.md, never silent edits. Instrument:
`scripts/sparse_fa_batch_serving.sh` (+ `scripts/sparse_fa_batch_client.py`
driver), host OUT=`~/arc-infer-sparse-serving/`, evidence copied to
`results/sparse-fa-serving/raw/<phase>/`.

Design of record cited throughout: `docs/SPARSE-FA.md` (W1-W5, R1-R12),
`results/kernel-sparsefa-impl/README.md` (W1-W3 landed), `docs/SERVING.md`
(serving surface, slot contract, §5.1 KV sizing), `scripts/sparse_fa_impl_w1_final.sh`
(server-ladder harness pattern), `scripts/sparse_fa_w2_amend.sh` (probe-gated
acquisition pattern + classify bands).

---

## 0. Tree / binary pin (R12 discipline)

- Engine tree: host `~/llama.cpp_mainline` @ **`b2f3b8b0d`** (branch
  `fep2-codebook-dot` = mainline `848682f12` W2 TOP_K_MASK + F-EP2 default-OFF
  1-line diff). Verified live 2026-12-11T05:14Z. Older designs pinned
  `c0589dc8c` — SUPERSEDED by this pin.
- F-EP2 relevance: none (default OFF). **Every arm sets `GGML_SYCL_FEP2=0`
  explicitly** so the pre-flip build provenance is moot by env dominance
  (F1-retry D13 precedent: "env dominates default, no rebuild").
- Binary shas (llama-server, llama-bench, libggml-sycl.so.1.2.0) + model sha +
  kernel + compute-runtime stamped in every phase's `stack.txt`. W2 kernel
  presence verified in the pit-check census spot (expect TOP_K_MASK=10/dump on
  SYCL0 with default knobs — the W2 e2e census fact, re-stamped on this build).
- Trivial SYCL kernel preflight (host-ops rule) inside the pit-check phase
  before any long run.

## 1. Regime definition + the structural hypothesis (the lane's core question)

**Regime (deliverable a):** llama-server `-np N` slots, N concurrent clients
firing simultaneous `/completion` requests (greedy temp=0 seed=1234
`cache_prompt=false`), each prompt calibrated to the per-slot ctx, measuring
per-slot `timings.predicted_per_second` + AGGREGATE t/s (sum of per-slot
rates; total tokens / union wall) + wall + tok/J (energy2 1 Hz sampler).
This is the serving-mode batch/concurrent regime of docs/SERVING.md §2
(`-np` = server slots, arg.cpp:2531-2540; cont-batching default-on,
common.h:597) — the regime W1 explicitly left UNMEASURED
(results/kernel-sparsefa-impl/README.md §3.4: "the batch-serving win ...
stays UNMEASURED — that is W4/W5 territory").

**Structural fact (code, verified in-tree this session):** the upstream
sparse-gather path is gated to single-token decode —
`ggml/src/ggml-sycl/fattn-sparse.cpp:214`: `if (Q->ne[1] != 1) return false`
(= docs/SPARSE-FA.md §2.2 "Q->ne[1] == 1 (single-token decode only)").
Concurrent-batch decode ubatches carry T = n_slots tokens
(server-context.cpp:1620: "update_slots() ... submit a maximum of n_batch or
n_parallel tokens"). **Hypotheses to discriminate empirically (census, §3):**

- **H1 (structurally inert):** concurrent decode → T>1 → sparse path does NOT
  engage → the batch regime — the only regime where the design predicted a win
  (concurrent KV-read contention) — is exactly the regime the current op
  contract cannot enter. A-B-A delta ≈ 0 by construction.
- **H2 (fires per-slot):** the server decodes slots as separate T=1 graphs
  (serialized or per-slot ubatches) → sparse engages per decode, but true
  KV-read contention may not exist (serialized = interleaved single-stream,
  the W1 NEUTRAL regime).

The census (§3) discriminates H1/H2 with `[FA-SPARSE]` DEBUG lines during
concurrent decode + per-request wall-overlap stamps. **This discrimination is
the load-bearing, window-INDEPENDENT measurement of the lane** (mechanism,
not perf); the perf A-B-A (§4) interprets against it.

**Per-slot ctx stamping (R9 discipline):** sparse is INERT below n_kv 5120.
Every arm stamps the server-log line `initializing, n_slots = %d, n_ctx_slot
= %d` (server-context.cpp:1519) + the measured `prompt_n` per request. `-c`
semantics (total-split vs per-slot) calibrated empirically in the pit-check:
set `-c` so the STAMPED `n_ctx_slot` == target; record the mapping per
geometry. No arm is interpretable without its n_ctx_slot stamp.

## 2. Arm grid + VRAM budget (f16 KV; the honest capacity fact)

KV+indexer ≈ 25 KiB/token/slot (docs/SERVING.md §5.1: ~0.26 GiB @8k,
~3.5 GiB @140k) + SSM states 30 × 2 MiB × n_seq + body 10.78 GiB VRAM
(QWEN4-SEMANTICS §7) on a 16 GB card:

| cell | N | per-slot ctx | KV+SSM est. | total est. | status |
|---|---|---|---|---|---|
| C0 | 1 | 8k | ~0.3 GiB | ~11.1 GiB | W1-continuity anchor (W1 8k row: +0.9% verdict-grade) |
| C1 | 2 | 8k | ~0.6 GiB | ~11.5 GiB | concurrency onset |
| C2 | 4 | 8k | ~1.0 GiB | ~12.1 GiB | **primary contention cell** (cheapest ctx, max slots) |
| C3 | 2 | 32k | ~1.7 GiB | ~12.6 GiB | mid-ctx contention |
| C4 | 4 | 32k | ~3.4 GiB | ~14.4 GiB | STRETCH — pit-check gate; DROP on OOM, record |
| — | ≥2 | 140k | ≥6.9 GiB | ≥17.7 GiB | **VRAM-INFEASIBLE f16** — recorded as a serving-capacity finding; 140k single-stream already measured NEUTRAL (W1 +2.2%, drift 7.6%). Quantized-KV (R8, untested) = out of scope, noted. |

Cell floor rule: per-slot t/s < **5** at ANY cell = device-pathology abort
(below every plausible class: W1's lowest verdict-grade row 8.97 t/s);
contention is judged by PROBES, not t/s (era-B discipline). n_predict: census
= 32, Phase P = 128 (W1 convention). Prompt: W1 build_prompt pattern (BASE ×
reps @ 5.78 B/tok estimate, /tokenize calibration ±5%, ≤1 rebuild), SAME
calibrated prompt for all N clients per cell (cache_prompt=false forces
independent compute; comparability), target = n_ctx_slot − n_predict.

## 3. Phase S — structural census (NO window gate; mechanism evidence)

One arm per geometry {N=2, N=4} at 8k/slot, SPARSE_FA=1 +
`GGML_SYCL_SPARSE_FA_DEBUG=1`, N concurrent clients, n_predict=32. Records:
(a) `[FA-SPARSE]` line count + finite range + OVERFLOW count during the
concurrent decode phase (W1 Stage-A parsing pattern); (b) per-request
start/end wall stamps → overlap ratio = Σ per-request decode walls / union
wall (overlap < 0.5 ⇒ the "concurrent" regime is serialized — stamped,
interpreted under H2); (c) server `n_ctx_slot` + `n_slots` lines; (d) probes
pre/post (stamped, not gated — mechanism evidence is window-independent);
(e) archgate stamp. **Census verdict: H1-INERT / H2-FIRES / MIXED** (e.g.
lines fire during a single-slot phase but not the concurrent phase). Debug
flag serialization (D2H memcpy+wait, SPARSE-FA.md §2.2) makes this arm
non-measured — timing from it is DIRECTIONAL only, recorded as such.

## 4. Phase P — perf campaign (window-gated; probe-gated acquisition)

**Acquisition (W2-amend pattern, frozen):** poll sha256-1GB probe every 120 s;
QUIET = 2 consecutive ≤ 6.2 s ⇒ launch Phase P there (verdict-grade
candidate). **Hunt horizon 120 min** (pre-registered rationale: dips are
stochastic + time-clustered — baseline lane 3 dips/46 min ≈ 1/15 min
recurrence when present; F1-retry 81 probes/90 min/0 dips is a real outcome;
120 min ≈ 1.3× the F1 horizon and covers ~8 dip-clusters at the baseline
rate; beyond that, window-shopping risk exceeds acquisition value — no
re-hunts beyond this campaign, F1-retry precedent).
**Deadline semantics:** at horizon, latest probe ≤ 8.7 s (MARGINAL ceiling)
⇒ run REPORT-ONLY (class stamped); else ≤ 12.0 s ⇒ run REPORT-ONLY degraded-
stamped (+15 min stable-hunt, W2-amend pattern); else **DEFER rc=3** (no
campaign; the re-run-when-a-window-appears IS the follow-up; plan + census +
W5 assessment still land — deliverable (d) holds without a window).

**Cell order (information-value priority; a cell = verdict unit, self-contained
A-B-A):** C0 → C2 → C3 → C4(stretch) → C1 (only if window remains). Per cell:
A-B-A = SPARSE_FA 0/1/0, same binary, env toggle, per-arm: pre/post probes +
class stamp + archgate stamp + energy sampler + /proc/PID/environ capture +
n_ctx_slot stamp + per-slot completion JSONs. B arm of each cell ALSO carries
a DEBUG=1 firing-proof variant? NO — measured B arm runs DEBUG=0 (the census
§3 owns firing proof; W1 precedent separates verification from measurement).

**Per-cell verdict (frozen):** A1/B/A2 aggregate t/s; delta = (B − A-mean)/
A-mean; drift = |A1 − A2|/A-mean. **VERDICT-GRADE iff** all 3 arms' probes
QUIET (≤ 6.2 s; strict zero-MARGINAL-tolerance rule — user-set verdict rule,
skill) AND drift ≤ 10% AND per-slot rates ≥ 5 t/s. Else DIRECTIONAL /
report-only with honest class stamps. Degraded contamination voids the
verdict (r2 lesson). Token-sha cross-arm recorded INFORMATIONAL (T>1
accumulation order may differ from T=1 — not a gate; W3 contract is
same-config determinism, landed 6/6).

**Abort / re-run (frozen):** device-pathology floor 5 t/s per slot (§2);
window excursion: any Phase-P arm post-probe > 8.7 ⇒ that cell report-only;
2 consecutive arm-boundary probes > 8.7 ⇒ abort remaining cells (window gone,
keep evidence). Re-run: **max 1 per violator arm**, replacement sample on
record (F1-retry D13 delta); standing violation ⇒ cell report-only / phase
DEFER — never laundered.

**Outer bounds (frozen):** pit-check ≤ 30 min from launch; census ≤ 30 min;
hunt ≤ 120 min; each Phase-P cell ≤ 30 min (3 arms + server loads); phase
hard-stop markers + partial-record commits at every outer bound (the hard-stop
ceremony leaves explicit markers so the timeline reconstructs without
archaeology — quiet-campaign discipline).

## 5. Save points / evidence layout / pit-check

- Host: `~/arc-infer-sparse-serving/{pitcheck,census,p-c0,p-c1,p-c2,p-c3,p-c4}/`
  (OUT= override per phase; never clobber — re-runs get fresh subdirs).
- Per arm: `probes.log` lines, `<label>.energy.csv`, `completion_<slot>.json`
  × N, `server_<label>.log`, `<label>.env.txt` (/proc capture), index CSV row
  (appended immediately = save point), `progress.log` throughout, phase
  `.done` / `deferred.txt` markers.
- Repo: `results/sparse-fa-serving/raw/<phase>/` ← scp; every number in the
  record cites its raw file.
- **Pit-check (before any gated data):** (1) trivial SYCL kernel preflight;
  (2) `-c`/`-np` geometry calibration launches stamping `n_ctx_slot` + KV
  allocation success (C4 OOM ⇒ drop C4, record); (3) W2-kernel census spot
  (SCHED_DEBUG=2 tiny arm: TOP_K_MASK=10/dump on SYCL0 — tree sanity on this
  build); (4) PARSER DRY-RUN: gate/verdict logic dry-run against real log
  lines captured here (leading-numeric regex; the ±dev tail breaks float();
  W1/W2 precedent — a misfiring gate burns scarce windows); (5) archgate
  baseline stamp (current run-dir mtimes).
- archgate co-tenant watch (every arm, stamped not auto-voiding): `ls -dt
  ~/.archgate/run.*/ | head -3` mtimes inside the arm window + bracket-pattern
  `pgrep -af "[a]rch_gate|[r]emote_runner"`. Known context: run.3865448
  @ 04:56Z Dec 11 (post-suspension external controller; owner identified in
  F1-retry = chunker arch_gate harness family).

## 6. W4 re-open gate — PRE-REGISTERED criteria (deliverable b)

Gate question (SPARSE-FA.md:299): "re-open only if long-ctx serving shows the
mask path matters after W1-W3". Evidence inputs: **E1** census (§3,
window-independent); **E2** Phase-P deltas per cell (if a window arrives);
**E3** mask-byte arithmetic vs measured time budget (design §2.2: residual
O(n_kv) mask write+scan ≈ 2.7 MiB/token @140k; W1 §3.4: KV read ≈ 3-5 ms of
~87 ms/token single-stream); **E4** W2 tg128 +4.66% verdict-grade (mask-chain
cost IS material in the overhead-dominated short-ctx regime — landed record).

| census E1 | perf E2 | gate verdict |
|---|---|---|
| H1-INERT at T>1 | (any / absent) | **RE-OPEN (revised scope)**: the batch prize is unreachable with the current op contract regardless of mask residual — W4-class T>1-capable index-direct selection + gather is the only route into the regime where the win was predicted. Census = the evidence; perf half stamped unmeasured if no window. |
| H2-FIRES, serialized (overlap < 0.5) | delta ~0 | **DOESN'T-MATTER (stays deferred)**: the "concurrent contention" framing was wrong for this server; regime = interleaved single-stream = W1 NEUTRAL envelope. |
| H2-FIRES, truly concurrent | resolvable win > noise floor | **RE-OPEN**: extend the win (measure residual mask cost by difference; W4 design sketch stands). |
| H2-FIRES, truly concurrent | delta ~0 (verdict-grade) | **DOESN'T-MATTER (stays deferred)**: batch regime not KV-bound either (cite E3 arithmetic + measured ceilings). |
| any | NO WINDOW | **UNMEASURABLE-IN-REGIME (perf half)**: census-based half still lands; gate stays deferred-with-finding; honest DEFER rc=3 semantics. |

**No W4 kernel work without measurement evidence** (dispatch mandate) — this
table is the only thing that can flip the gate, and it is decided by this
lane's committed evidence, nothing else.

## 7. W5 coordination assessment — method (deliverable c; citations only)

No upstream actions (filing = parent/user territory). Record cites:
- R11 + design §W5 (SPARSE-FA.md:303-317, :442): index_q_proj/index_k_proj
  bf16 GEMVs 109/99 µs/call serialized, 2.30 ms/tok, 1.15% of device
  (optime UD census agg_UD.csv); dispatch-gap family = ple_conv1d 1319× +
  router GEMV 25×; F16-only mul_mat_vec gate (ggml-sycl.cpp ~5256-5271 @ pin).
- Upstream state (verified live this session, read-only): **llama.cpp#34322
  OPEN, 0 comments, updated 2026-12-10T18:04:14Z** (filed 2026-12-10,
  restructured same-day to compliance; docs/UPSTREAM-BF16-GEMV-GATE.md).
- Tree state re-verified this session: engine tree carries NO bf16-gate fix
  (kernel-sparsefa-impl §6 fact; F16-only gate stands at the mul_mat_vec
  chain) — re-grepped at the pinned tree in the W5 memo commit.
- **Batch-regime coordination note (new, this lane):** at T>1 the indexer
  GEMVs become small GEMMs ([2048,128]×[128,T], [2048,512]×[512,T]); the
  dispatch-gap family was measured/cited for the GEMV (T=1) path — bf16
  handling of the T>1 GEMM path is UNMEASURED and may or may not inherit the
  gap. Recorded as an open scope question for the W5 fix; no action.
- Interaction with this lane's verdict: W5's 2.30 ms/tok persists post-
  sparse-FA (R11) in EVERY regime; its share of the batch-regime per-token
  budget is cited from whatever E1/E2 show (or marked unmeasured).

## 8. Reproduction / script inventory

- `scripts/sparse_fa_batch_serving.sh <phase>` — phases: pitcheck | census |
  hunt-and-campaign (probe-gated) | verdict. Env overrides: OUT, CTX_GRID,
  NSLOT_GRID, WAIT_MINUTES, POLL_S, QUIET_PROBE, STABLE_PROBE, MODEL, PORT.
- `scripts/sparse_fa_batch_client.py` — N concurrent /completion clients
  (curl subprocesses, per-request wall stamps, per-slot JSON capture).
- Host launch pattern (host-ops): `timeout 25 ssh ... 'setsid nohup ./x.sh
  >log 2>&1 </dev/null &'` + verify in a SEPARATE ssh call; setvars wrapped
  in set +u/-u; explicit-PID stops only; df before disk-heavy steps.
- Verdict table emitted to `<phase>/verdict.txt` + copied to the record;
  PLAN.md decision entry appended at branch EOF (verified LAST) at landing.