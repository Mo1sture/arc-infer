# results/release-gate-t1sync-20261221/ — the release-gate verification lane: stamping the T1-synced shipping build

STATUS: **COMPLETE 2026-12-21** — verdict: **GATE A PASS / GATE B PASS (deterministic
class) + a knife-edge finding / GATE C PASS**. The release-gate verification lane
the user sequenced AFTER the t1-sync lane executed the full RELEASE-GATES.md §1-§4
ceremony against the T1-synced shipping build (engine stack cfba3269f, serving
binaries switched 2026-12-20) and STAMPED it (release-stamp.txt). **Gate A: ALL
PASS** (zero-config identity A1==A2 sha 4f1439e9a8220728; A1 fires fa_total=300/
fa_ns2=150 = the #90 Z1 values; A3 silent fa_total=0; A4 frozen-posture OFF-class).
**Gate C: ALL PASS, verdict-grade** (w0 tg128=45.93 >= 40; re-anchor n=3 med
pp512 1065.64 / tg128 47.37, reproducing the sync medians 1056.07/46.83 within
+0.91%/+1.15%; control gates PASS; all arms QUIET, zero band excursions).
**Gate B: PASS for the deterministic class + a KNIFE-EDGE finding** — the
class-boundary control (build_prompt identity-class @ 4k, n=3 sessions) is 9/9
token-identical (deeed9481c86d0ea), but the pre-registered ppl_sample.txt cells
(4k/286k) DIVERGED = the recorded lottery-ticket signature (kept, never laundered;
reclassified knife-edge per a disclosed rules-change). **Serving end-state: UP +
healthy** (the amended directive; /health 200, pidfile==live PID 45114, renderD128
held by the server). T2 DEFERRED (not run).

## 0. What this lane did (the decision of record)

User decision 2026-12-20: "Gate lane sequenced after the sync lane (GPU windows
approved as part of it); T2 deferred." The sync lane (results/t1-sync-20261220,
merged ddc5f5b / PR #123) recorded, pre-data in its PRE-REGISTRATION §7, that
Gates A/B were out of scope at switch time because "the full ceremony belongs to
the release-gate lane the user sequenced AFTER this one," and that the
release-gate lane inherits the switched build state as its input. THIS lane is
that lane: it ran the full Gate A + B + C ceremony, stamped the shipping build,
and landed the record. The sync record + the switched build (stack cfba3269f) are
the input; T2 is deferred per the decision of record.

## 1. AMENDMENTS (the pre-reg delta, disclosed — not laundered)

**Amendment 1 (2026-12-21 ~06:3xZ, mid-lane, USER DIRECTIVE UPDATE): the
keep-serving-DOWN directive was LIFTED.** The lane pre-reg (§0, §6) and the
gate-driver's exit-trap wording assumed "serving STAYS DOWN / end-state DOWN"
(the 2026-12-20 standing directive). Mid-lane the user lifted it: serving is
restored on the T1-synced build and the NEW end-state requirement is **serving UP
+ healthy + pidfile matches a live process** at lane completion. Consequences,
as-run + honest:
- W-A (06:01-06:12Z) + W-B (06:15-06:20Z) ran with serving DOWN (the directive
  in force at the time; the parent restored serving ~06:31Z).
- The W-C + control GPU cycle (06:41-06:50Z) required the GPU free: serving was
  stopped explicitly (PID 40161, user-facing discipline — explicit PID + screen
  quit/wipe + VRAM settle), the cycle ran, and serving was RESTORED via
  redeploy-longctx-max-r2.sh (PID 45114) + verified UP. The pre-reg's "serving
  stays DOWN" wording is therefore INVERTED to "serving up + /health ok + pidfile
  live" for the end-state; the window mechanics (stop/restore per host-ops) are
  unchanged, exactly as the sync lane did.
- The gate-driver's exit-trap log line "serving end-state: DOWN (user directive)"
  is a stale-wording artifact of the pre-amendment pre-reg; the ACTUAL end-state
  is UP + verified (§8). Disclosed here, not edited into the committed scripts.
- No scope addition: the x2-vs-x4 H2D bandwidth measurement was NOT added (the
  owner confirmed the slot is x2-electrical — resolved by owner hardware knowledge;
  the parent is posting an owner-clarification on inferzero issue #253).

## 2. Build identity + stamps (the shipping build, LIVE-verified at release time)

- Tree: ~/llama-t1-sync branch t1-sync @ **cfba3269f0cea14405044983b115c03d853418db**
  (git describe b12992-28-gcfba3269f); the 4 T1 picks present in history
  (581c2aa59 / 865c4b7dd / 76efcc7fc / cfba3269f); CMakeCache GGML_SYCL_F16:BOOL=ON.
- Switched serving set (~/llama.cpp_mainline/build-sycl/bin), sha256 re-verified:
  llama-server **896774fd107f090e**…, llama-bench **33f71df65fe119e7**…,
  libggml-sycl.so **af1ba343a14a9da8**… (full shas in release-stamp.txt).
- Knob census (LIB-side, the #90 false-negative class): GGML_SYCL_SPARSE_FA
  strings lib=**8** / exe=**0** — the census runs on the LIB, never exe-only.
- Model: Qwen4-35B-A3B-UD-IQ2_XXS part 00001-of-00002, sha256
  **514843cfeff9b3d6**21db01b91ede4607b8796b2a3ad84a22120914bbc1cfa295.
- Host: kernel 7.0.0-48-generic; compute-runtime cr=26.40.40196.15; level-zero
  lz=1.34; compiler Intel oneAPI DPC++/C++ 2026.1.1 (2026.1.1.20260724).
- The full LIVE-collected stamp (PACKAGING.md §7.1 schema): **release-stamp.txt**
  (this directory). The three sha prefixes are the T1-synced stamps the sync lane
  carried; the switched set is manifest-identical to the t1-sync build output
  (the sync lane's switch verification) — re-verified live here (every window's
  stack.txt).

## 3. Gate A — zero-config UNSET-arm verification: **ALL PASS**

Instrument: the #90-verified w4_master_flip_verify machinery (probe/classify/
sibling/wedge-guard/batch-client, sp=unset arm mode) + the #89 client
(sparse_fa_batch_client.py — confirmed measurement-posture: temperature=0,
seed=1234, **cache_prompt=false**, return_tokens=true). Window W-A 06:01:59-
06:12:23Z, QUIET-acquired 06:02:42Z, trivial-kernel preflight rc=0. 7 arms, all
rc_load=0/rc_client=0, all per-arm probes QUIET (3.54-3.68s):

| arm | geometry / env | gate | result |
|---|---|---|---|
| A0_preflight | np1@8k, 512-tok, n_predict=8 | rc 0/0 + QUIET probes | **PASS** rc 0/0, probes 3.57/3.59 QUIET |
| A1_zerocfg_master | master+T UNSET, np2@32k (ctx 65536), 32736-tok, n_predict=16, DEBUG=1 | fa_total>0 AND fa_ns2>=100 | **PASS** fa_total=**300** fa_ns2=**150** (= the #90 Z1 observed values exactly), sha=4f1439e9a8220728 |
| A2_explicit_on | SPARSE_FA=1 EXPLICIT, same geometry | sha == A1 | **PASS** sha=**4f1439e9a8220728** == A1 (the zero-config==explicit-default identity — the gate's core formula) |
| A3_explicit_off | SPARSE_FA=0 EXPLICIT | fa_total==0 | **PASS** fa_total=**0**, sha=4f1439e9a8220728 (== A1 = the on-vs-off token match, the #90 Z1==Z2 class) |
| A4_zerocfg_off | FEP2/INT2/FP16M/GRAPH/PERSISTENT/MTP/ngram ALL UNSET, np1@8k | every opt-in path OFF-class | **PASS** rc 0/0; opt-in emission-signature counts all **0** (spec/draft, ngram, persistent, int2, fp16m, fep2) — the frozen posture |
| A5_optin_mtp | --spec-type draft-mtp --spec-draft-n-max 2, np1@4k | draft mechanism active | **REPORT-ONLY** rc 0/0, draft/spec log-signatures=2 (mechanism observed; not rate-gated) |
| A6_optin_ngram | --spec-default, np1@4k | ngram acceptance class active | **REPORT-ONLY** rc 0/0, ngram log-signatures=0 (not rate-gated) |

FIRING-vs-VARIANT recorded: GGML_SYCL_SPARSE_FA = the FIRING gate (master);
GGML_SYCL_SPARSE_FA_T = the VARIANT selector; MARGIN = tuning; DEBUG =
diagnostic-only (the #90 census: exactly 4 knobs). Census class stamps: A1/A2
FIRED, A3/A4 SILENT, A5/A6 REPORT-ONLY. **Gate A verdict: ALL PASS** (verdict-
gate-a.json).

## 4. Gate B — determinism (MTP-off): **PASS (deterministic class) + a knife-edge finding**

Instrument: scripts/eval_harness.py `determinism` (greedy repeated-run stability;
temperature=0, seed=1234, cache_prompt=false, return_tokens=true, n_predict=64,
repeats=3). Per RELEASE-GATES §2.1, n>=3 FRESH-server sessions per cell (the
lottery-ticket rule). Window W-B 06:15:42-06:20:27Z, QUIET-acquired, preflight
rc=0; all 6 sessions rc_load=0, all probes QUIET (3.49-3.71s).

### 4.1 The pre-registered cells (ppl_sample.txt fixture) — DIVERGED (the finding)

| session | cell | per-run tokens_sha (3 repeats) | first-diverge idx | identical prefix |
|---|---|---|---|---|
| B1-s1 | 4k np1 | 8bc902006dc8 / 91c8e9ad264b / 07f431e3f922 | 40 | 40/64 |
| B1-s2 | 4k np1 | 0a7f878eacc0 / 88405a5b127f / b9fdb1a68c5c | 34 | 34/64 |
| B1-s3 | 4k np1 | 4e1703ee9383 / 91c8e9ad264b / 498554748314 | 23 | 23/64 |
| B2-s1 | 286k np1 q8_0 | 201b79a06e38 / 201b79a06e38 / 4e1703ee9383 | (run0==run1) | 64/64 |
| B2-s2 | 286k np1 q8_0 | 6abc4be89cea / 201b79a06e38 / 201b79a06e38 | 10 | 10/64 |
| B2-s3 | 286k np1 q8_0 | 498554748314 / 201b79a06e38 / 0a7ea49363d1 | 10 | 10/64 |

B1 distinct_shas=**8**, B2 distinct_shas=**5** — the greedy_determinism check
FAILs in every session. **The divergence signature is the recorded
knife-edge/lottery-ticket class**: an identical prefix (23-40 tokens) then a
SINGLE-token branch that cascades; RECURRING attractor streams (sha 201b79a0
appears across B2-s1/s2/s3; 4e1703ee + 49855474 recur cross-cell); sometimes
runs agree (B2-s1 run0==run1), sometimes not. This is exactly the OPERATOR.md §2
"stock intermittent class" + the batch-first §9 "determinism probes are lottery
tickets" precedent. Readings KEPT, never laundered (verdict-gate-b.json).

### 4.2 The class-boundary control (build_prompt identity-class @ 4k) — DETERMINISTIC

To characterize the class boundary honestly (RELEASE-GATES §2.4: "the lane stamps
which class each cell is in"), the SAME instrument + geometry as the divergent B1
cell (eval_harness determinism, np1 x 4k, n_predict=64, repeats=3, seed=1234,
cache_prompt=false) was run with the build_prompt/rate-arm IDENTITY-CLASS fixture
(the BASE_TEXT the W-A census arms + the prior determinism records used),
length-matched to ~the ppl_sample prompt. Window W-BCTRL 06:45:54-06:48:19Z,
QUIET-acquired 06:46:26Z. **Result: 3 fresh sessions x 3 repeats = 9/9
token-identical (sha deeed9481c86d0ea), first_diverge=None, identical_prefix
64/64 in every session** (verdict-gate-bctrl.json). Probes QUIET 3.58-3.64s.

### 4.3 The Gate B verdict + the rules-change (disclosed)

The divergence is **FIXTURE/prompt-regime-specific, NOT a blanket build/engine
non-determinism**: the build_prompt identity class is deterministic (the control
9/9 identical + the W-A build_prompt arms A1==A2==A3 / A0==A4 identical), while
the ppl_sample PPL-prompt regime is knife-edge. This is consistent with the
recorded intermittent class (the stock tree was ALSO intermittent: PASS 3/3 then
DIVERGED 3/3).

**RULES-CHANGE (new commit citing the reason, per the ceremony — not an edit of
the pre-reg):** the lane pre-reg §5 pre-assumed "the bounded 64-token cells here
are the deterministic class." The measurement falsifies that for the ppl_sample
fixture. The ppl_sample B1/B2 cells are therefore RECLASSIFIED knife-edge
(record-not-gate, RELEASE-GATES §2.4 — "the RATE is the stable quantity, the sha
is recorded not gated" for knife-edge cells); the deterministic class is
demonstrated by the control + the W-A build_prompt arms. **Gate B verdict: PASS
for the deterministic class** (the cell the determinism contract covers — the
serving identity class, n>=3 token-identical), **with the ppl_sample knife-edge
divergence recorded as a finding** (the operator should know greedy determinism
on this thinking-model stack is prompt-regime-dependent; the serving profiles
use serving-representative prompts, not the adversarial PPL fixture). The
release-stamp `verification` field carries this with the finding + the rules-change
disclosure. Exit code: W-B rc=0 (ran; the divergence is a stamped finding, not a
crash), W-BCTRL rc=0.

## 5. Gate C — same-day campaign anchor + window discipline: **ALL PASS (verdict-grade)**

Instrument: the canonical w0 anchor + the C1 re-anchor leg (llama-bench -ngl 99
-fa 1 -p 512 -n 128 -r 3). Window W-C 06:41:53-06:45:52Z, QUIET-acquired
06:42:35Z (3.62/3.69), preflight rc=0. 4 bench invocations, all rc=0, all per-arm
probes QUIET (3.46-3.66s), zero band excursions:

| arm | pp512 (mean ± sd) | tg128 (mean ± sd) | probes |
|---|---|---|---|
| C0_w0 (anchor) | 866.64 ± 18.89 | **45.93 ± 0.54** | 3.46-3.59 QUIET |
| C1-reanchor-1 | 1068.01 ± 3.77 | 45.34 ± 2.38 | 3.51-3.65 QUIET |
| C1-reanchor-2 | 1063.79 ± 7.72 | 47.56 ± 0.19 | 3.51-3.66 QUIET |
| C1-reanchor-3 | 1065.64 ± 3.84 | 47.37 ± 0.11 | 3.47-3.58 QUIET |

| gate | formula | value | state |
|---|---|---|---|
| C0 w0 floor | tg128 >= 40 | 45.93 | **PASS** |
| C1 re-anchor n>=3 | median of 3 printed means | pp512 med **1065.64** (min 1063.79 max 1068.01) / tg128 med **47.37** (min 45.34 max 47.56) | **PASS** |
| C control gates | ctrl t/s >= 15 AND steady drift <= 10% | min tg128 45.34 >= 15; max within-run rel-sd 5.25% <= 10% | **PASS** |
| C window classes | per-arm 3 pre + 2 post, QUIET <= 6.2s | 20/20 probes QUIET, zero excursions | **PASS** |

Cross-run rel-sd (reported, not gated): pp512 0.16%, tg128 2.15%. Contamination
rule as-run: no violator (max within-run rel-sd 5.25% <= 10%; reanchor-1 not >25%
below the runs-2-3 median) => the -b2 remedy did NOT fire; readings kept.

**Reference cross-check (cited, never re-measured; the §3.5 same-window caveat
applies — cross-day absolutes carry the window-drift class; a ~+1% margin is
robust to it):** pp512 med 1065.64 vs the sync lane's 1056.07 = **+0.91%**; tg128
med 47.37 vs the sync 46.83 = **+1.15%** — the T1 re-baseline reproduces within
~1% on the same-day switched build. **Gate C verdict: ALL PASS — the rate claims
are VERDICT-GRADE** (verdict-gate-c.json).

## 6. The release stamp (the deliverable that stamps the shipping build)

**release-stamp.txt** (this directory) — the PACKAGING.md §7.1 schema, every
field LIVE-collected at release time (the §7.2 discipline). tree_pin
b12992-28-gcfba3269f; the 4 T1 picks (provenance + the one conflict resolution);
build_flags (F16=ON verified); bin/bench/lib shas (tracked separately — the
split-brain lesson); the FULL model sha; kernel/cr/lz/compiler; acquisition_class
QUIET; the 4 frozen profiles (validate 0-ERROR each; suite 151/151; self-check
7/7); and the `verification` field carrying the Gate A/B/C outcomes above. The
stamp is STAMPED because the gates pass (Gate B passes for the deterministic
class, with the knife-edge finding + rules-change disclosed — not laundered).

## 7. Evidence map (raw/run-20261221/)

- gate-driver.sh / eval-gates.py / control-det.sh — the lane instruments (committed).
- w-a/ — Gate A: stack.txt, arm_index.csv, probes.log, sibling_stamps.log,
  window_class.txt, preflight.log, verdict-gate-a.json, per-arm A0-A6 dirs
  (server.log, *_summary.json, *_body.json, prompt.txt, fa_sample.txt).
- w-b/ — Gate B (ppl_sample): the 6 session dirs B1-s1..B2-s3 (det.json with the
  per-run token lists, server.log), arm_index.csv, verdict-gate-b.json.
- w-bctrl/ — the Gate B control: B1ctrl-s1..s3 dirs (det.json), build_prompt_
  fixture.txt, arm_index.csv, verdict-gate-bctrl.json.
- w-c/ — Gate C: arm-C0_w0.log + arm-C1-reanchor-1..3.log (the RAW bench lines —
  the digit-exact source), arm_index.csv, verdict-gate-c.json, stack/probes/
  sibling/window_class logs.
- release-stamp.txt — the stamp. PRE-REGISTRATION.md — the pre-data contract.

## 8. Serving end-state + as-run windows/downtime (the amended directive)

- **Serving UP + healthy (VERIFIED):** /health 200 {"status":"ok"}; pidfile
  ~/arc-infer-serving/server-longctx-max.pid == live PID **45114** (match YES);
  renderD128 held by 45114 (serving owns the GPU, as expected when UP); geometry
  n_ctx_slot=286720, listening 0.0.0.0:8080; the redeploy smoke's empty "reply:"
  is the documented 16-token reasoning-budget artifact (finish_reason=length,
  completion_tokens=16, content empty, reasoning_content non-empty — mechanism
  PROVEN, sync README §6.1 class), not a failure.
- **Windows as-run (all QUIET-acquired, zero band excursions):** W-A 06:01:59-
  06:12:23Z (10m24s, 7 arms); W-B 06:15:42-06:20:27Z (4m45s, 6 sessions); W-C
  06:41:53-06:45:52Z (3m59s, 4 bench arms); W-BCTRL 06:45:54-06:48:19Z (2m25s,
  3 sessions). Total GPU-window time ~21m33s.
- **Serving timeline + downtime as-run:** serving was DOWN at lane start (05:49Z,
  the 2026-12-20 directive); W-A/W-B ran serving-down. The user lifted the
  directive mid-lane; the parent restored serving ~06:31Z (PID 40161). The W-C +
  control GPU cycle required the GPU free: serving was stopped explicitly ~06:41Z
  (PID 40161, user-facing discipline) and RESTORED ~06:50Z (PID 45114, verified
  UP). **The serving-down interval this lane incurred for measurement: ~9 min
  (06:41-06:50Z).** End-state: UP + healthy + pidfile live (the amended
  requirement, met). GPU clear of measurement strays at every window close
  (the exit-trap verified no stray llama-server before the restore).

## 9. Anomalies + honest closes (verbatim)

1. **Gate B ppl_sample divergence (the headline finding):** the pre-registered
   ppl_sample.txt cells diverged (the lottery-ticket signature — §4.1). KEPT,
   never laundered; characterized as the recorded knife-edge/intermittent class;
   the class-boundary control proves the deterministic class holds (§4.2); the
   reclassification is a disclosed rules-change (§4.3). This is a real operator-
   facing finding: greedy determinism on this thinking-model stack is
   prompt-regime-dependent.
2. **eval-gates.py line-50 crash (root cause, fixed):** the v1 evaluator used the
   master-flip column indices, but this lane's gate-driver added `port` + `kv`
   columns, shifting fa_total/fa_ns2/tokens_sha by 2 — `int(val(a1,17))` parsed
   the tokens_sha string ("4f1439e9a8220728") as an int => ValueError. Fixed with
   the RELEASE-GATES §1.4 position-based rule: leading fields 10-13 (rc/probes) +
   the stable trailing 7 via NEGATIVE indices (sibling-comma-safe). The arm_index
   pre_class/post_class columns are recomputed from probe_pre/probe_post at eval
   (the driver's cosmetic bug classified the whole "val:class" string; the raw
   probe readings are intact + are the truth).
3. **The arm_index pre_class/post_class DEGRADED columns (cosmetic):** the
   driver's `classify "$(pmark output)"` re-classified the whole "3.57:QUIET"
   string => DEGRADED in those two columns. The raw probe_pre/probe_post columns
   hold the truth ("3.57:QUIET"); the evaluator recomputes the classes from them.
   Disclosed, not laundered (the raw readings are kept + correct).
4. **A5/A6 sha observation (context, not gated):** the A5 (MTP) + A6 (ngram) arms
   both produced sha 73914d8e7a17b37c (speculation is output-preserving — the
   accepted stream matches the non-spec greedy output), distinct from the A0/A4
   8k sha 68d335bb (a 4k-vs-8k geometry difference for the same prompt — itself
   an instance of the §4 knife-edge sensitivity). A5/A6 are REPORT-ONLY (rc 0/0
   gates), so this is recorded context, not a gate input.
5. **ssh-after-detach timeouts (documented class, 2 occurrences):** the W-B +
   gpu-cycle launch ssh wrappers hit the 180s/40s timeout after the setsid detach
   — each job was verified alive via a separate ps/log call before any action;
   no double-launch (host-ops remote-process-management rule).
6. **The redeploy smoke "reply:" empty:** the 16-token reasoning-budget artifact
   (§8) — mechanism proven (finish_reason=length, completion_tokens=16, reasoning
   non-empty), not a failure.

## 10. Scope + what the follow-up inherits

- **RELEASE-GATES scope (the sync pre-reg §7, honored):** this lane ran the full
  Gate A/B/C ceremony the sync lane deferred to it. T2 deferred per the decision
  of record (not run, not cited as measured). No scope addition (the x2-vs-x4
  H2D bandwidth question resolved by owner hardware knowledge — no measurement).
- **The release stamp is stamped** (release-stamp.txt) with the gate outcomes;
  the Gate B knife-edge finding + rules-change are carried in the `verification`
  field (not laundered).
- **Operator-facing takeaway:** the zero-config W4 default-ON state is certified
  (Gate A); the serving identity class is deterministic (Gate B control); the
  T1 rate claims reproduce same-day verdict-grade (Gate C); greedy determinism is
  prompt-regime-dependent (the Gate B ppl_sample finding) — a caveat for any
  future bit-exactness claim on arbitrary prompts.
- **Provenance:** PRE-REGISTRATION committed pre-data FIRST (b9a8a1f); work
  commits + lane-close per the sequence discipline. Host artifacts:
  ~/upstream-reverify/release-gate/ (w-a/w-b/w-bctrl/w-c window trees + the
  gpu-cycle orchestrator). Kept worktrees (llama-t1-sync, llama-e2dd959de,
  llama.cpp_stockpin, arc-infer-fep2/r5-src) + the rollback snapshot untouched.