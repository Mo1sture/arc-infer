# F-EP2 E2E r5 — verdict-grade 5+5 re-run: **NEUTRAL +0.09% tg128, VERDICT-GRADE, FLIP-GATE STAYS-OFF (§7 close CONFIRMED)**

**Workstream**: F-EP2 = the production-integration step of the arc-infer kernel
workstream (Battlemage XMX engine, Intel Arc Pro B50 in a KVM guest). r5 is the
final verdict-grade E2E re-run of the F-EP2 effect and the pre-registered
"robust ≥+3% multi-rep re-run" re-open instrument for the §7 adoption decision
(results/fe-p2-design/RESULTS.md §7 / PR #80).
**Branch**: `fe-p2/e2e-r5`. **Host tree**: `~/llama.cpp_mainline` branch
`fep2-codebook-dot` @ `b2f3b8b0d`. **Date**: 2026-12-12 (campaign 02:57–03:07Z)
· **Host**: ubuntuai@gpu-host (B50 KVM guest).

Status legend (kernel-expert-path convention): MEASURED = tool-backed number
with a committed evidence file · DERIVED = arithmetic from MEASURED inputs ·
UNMEASURED/DEFERRED = marked as such, never papered over.

> **STATE: COMPLETE (2026-12-12 03:07Z) — attempt-2 rc=0, VERDICT-GRADE, all 11
> arms QUIET on a genuine quiet window. Verdict: ratio +0.09% (treat 43.380 vs
> ctrl 43.342), drift 4.50%, robust to every one-at-a-time ctrl-exclusion
> (min −0.49%) => FLIP-GATE STAYS-OFF. F-EP2 remains OFF (~neutral). This
> resolves r4's fragile +4.0% (single-low-control-carried; sans ctrl-1 → +1.5%)
> to a robust NEUTRAL — the §7 close is CONFIRMED by a robust verdict-grade
> instrument. Attempt-1 honestly DEFERred rc=3 (archived, cited in §2). The
> pre-registered flip gate decides: STAYS-OFF is the recorded outcome; the §7
> default-OFF adoption STANDS. No knob flip. Arithmetic double-verified: the
> driver's own gate print (evidence/wrapper-logs/e2e-r5-wrapper-launch.log)
> matches the independent recompute in §4 exactly.**

---

## 0. Plain-English summary (user-facing)

**What was asked:** the F-EP2 kernel measured +4.0% end-to-end in run r4, but
that number hinged on one low control arm — drop it and the gain shrinks to
+1.5%. Is the F-EP2 speedup real, or was r4's +4.0% a statistical artifact? And
does it clear the pre-registered bar to flip the engine default ON?

**What was done:** a fresh verdict-grade A/B campaign (r5) with 5 control +
5 treat replicates (vs r4's 3+3), run on a genuine quiet window under the
tightened all-arms-QUIET discipline. The kernel under test is a clean rebuild
from the pinned tree (b2f3b8b0d), removing r4's dirty-tree rebuild confound.
The flip gate was pre-registered before any data: recommend FLIP-ON only if the
result is verdict-grade AND ≥+3.0% AND robust (still ≥+3.0% when any single
control arm is dropped one at a time).

**What the numbers say:** the two arms are statistically indistinguishable.
Control mean 43.342 t/s, treat mean 43.380 t/s — a +0.09% difference, which is
noise (the control arms themselves scatter 42.34–44.29, a 4.5% spread). Drop
any single control arm and the "gain" moves between −0.49% and +0.64% — nowhere
near +3%. Energy per token is also neutral (ctrl 2.037 vs treat 1.999 tok/J,
inside per-arm scatter). So F-EP2's true end-to-end effect is ~zero, and r4's
+4.0% is correctly explained as the fragility the r5 design was built to test.

**Why it matters:** this closes the F-EP2 workstream honestly. The kernel is
faster in the isolated lab (+42–49% on the expert shapes), but that gain does
not convert to product speed — the in-graph decode path is not the bottleneck
F-EP2's expert-dot addresses. The §7 decision (keep F-EP2 OFF by default,
opt-in knob only) is now backed by a robust verdict-grade measurement instead of
resting on a fragile positive plus a negative F1. No knob flip; the engine
default stands.

**What's next:** nothing for F-EP2 (closed ~neutral). The knob stays available
as an opt-in (`GGML_SYCL_FEP2`) for anyone who wants to test it; a re-open would
need a new robust ≥+3% verdict-grade positive OR a same-binary E2E-protocol
knob A/B — r5 (a robust multi-rep cross-binary re-run) meets neither.

---

## 1. Charter + history (cite, never re-derive)

- **Mission** (PLAN.md USER INTERVIEW 2026-12-11 14:5xZ decision (2)): resolve
  the r4 ctrl-1 sensitivity with MORE control replicates and apply the
  pre-registered flip gate — RECOMMEND-FLIP-ON iff VERDICT-GRADE AND ratio ≥
  +3.0% AND robust (min one-at-a-time ctrl-exclusion ≥ +3.0%); else F-EP2 STAYS
  ~neutral/OFF (§7 close confirmed — a valid outcome). Report-only: the lane
  reports the number; parent/user decides the flip.
- **Pre-registration**: results/fe-p2-e2e-r5/IMPL-LOG.md D17 (committed BEFORE
  any r5 probe/arm data — arm set 5+5=11, flip gate, sensitivity table,
  clean-rebuild provenance path, sibling mesh, wrapper/wait design, rc semantics).
- **Prior E2E history**: r1 void (drift gate), r2 −5.9% (downgraded REPORT-ONLY),
  r3 NOT-VERDICT-GRADE (rc=3), F1 knob A/B UNRESOLVED (rc=3), F1-retry-r2
  verdict-grade NEGATIVE (PR #76), r4 +4.0% verdict-grade but FRAGILE
  (single-low-control-carried; sans ctrl-1 → +1.5%; PR #78). §7 adoption
  decision (PR #80): HOLD STANDS / F-EP2 CLOSED as ~NEUTRAL; re-open = robust
  ≥+3% multi-rep re-run OR same-binary E2E-protocol knob A/B. **r5 IS that
  re-open instrument.**

## 2. Campaign + acquisition

- **Attempt-1 (01:16–01:51Z) — honestly DEFERred rc=3**: fired into a genuine
  QUIET window (probes 5.27–5.65s; w0 44.53 + first arms 41.41–44.53 all QUIET),
  but the imatrix quantize restart at 01:24:51Z overlapped treat-4/ctrl-5/
  treat-5 (post-stamps DEGRADED/MARGINAL, sibling=yes/yes honest); the
  pre-registered violator re-run loop fired (treat-4-b2 + ctrl-5-b2, BOTH re-ran
  DEGRADED against the still-busy quantize) → budget exhausted → rc=3 under the
  never-launder rule. Flip gate could not fire. Evidence PRESERVED not clobbered:
  host `~/arc-infer-fep2/e2e-r5-attempt1-defer-rc3/` (cited as campaign history;
  the rc=3 stamps live on the host per the never-launder rule — not re-committed).
  Source: parent action-log 2026-12-12 02:55Z entry + IMPL-LOG D17 addendum 4.
- **Attempt-2 (relaunch 02:54:58Z → complete 03:07:02Z, rc=0)**: relaunched by
  the parent per the D17 addendum-4 recipe once the imatrix lane was COMPLETE
  (the attempt-1 poisoner gone; no neighbor-resuspend lever needed — the window
  was genuine). Driver fired 02:57:00Z; preflight OK (trivial kernel on the treat
  config, device healthy); QUIET-only hunt acquired a clean window at 02:58:35Z
  (2 consecutive probes ≤6.2s: 5.28/5.33s, dips=2/2, sibling clear at BOTH points
  + final re-check); 11 arms ran 02:58:41Z→03:07:02Z; `e2e.done=0`;
  `window_class.txt=QUIET`.
- **Acquisition + all 11 arms QUIET**: every probe (pre AND post) 5.26–5.77s
  ≤6.2s; ZERO sibling/archgate overlap on any arm (sibling=no/no, archgate=no/no
  for all 11); no -b2 re-runs needed. W0 anchor 44.13 t/s = healthy quiet class
  (≥34.9 floor; inside the new-era quiet operational class 42–44). This is the
  cleanest measurement class — no band excursions to launder.
- **Co-scheduling**: attempt-2 ran with ZERO sibling load (imatrix complete) —
  the window was genuine and uncontended. Host end-state: driver + wrapper exited
  cleanly (0 orphan procs verified 03:1xZ).

## 3. Per-arm table (committed raw evidence/host-tree/; tg re-extracted from arm logs)

| label | which | tg128 | probe pre/post | class-post | sibling | archgate | rc | wall_s |
|-------|-------|-------|----------------|------------|---------|----------|----|--------|
| w0-ctrl | w0 | **44.13** | 5.36/5.46 | QUIET | no/no | no/no | 0 | 37 |
| ctrl-1 | ctrl | 43.74 | 5.34/5.42 | QUIET | no/no | no/no | 0 | 33 |
| treat-1 | treat | 43.17 | 5.58/5.49 | QUIET | no/no | no/no | 0 | 34 |
| ctrl-2 | ctrl | 43.50 | 5.58/5.29 | QUIET | no/no | no/no | 0 | 36 |
| treat-2 | treat | 43.95 | 5.43/5.26 | QUIET | no/no | no/no | 0 | 35 |
| ctrl-3 | ctrl | 42.84 | 5.43/5.77 | QUIET | no/no | no/no | 0 | 34 |
| treat-3 | treat | 43.27 | 5.58/5.45 | QUIET | no/no | no/no | 0 | 37 |
| ctrl-4 | ctrl | 44.29 | 5.50/5.50 | QUIET | no/no | no/no | 0 | 34 |
| treat-4 | treat | 43.26 | 5.60/5.53 | QUIET | no/no | no/no | 0 | 34 |
| ctrl-5 | ctrl | 42.34 | 5.57/5.42 | QUIET | no/no | no/no | 0 | 36 |
| treat-5 | treat | 43.25 | 5.47/5.30 | QUIET | no/no | no/no | 0 | 34 |

EVERY probe (pre AND post) ≤6.2s — the tightened all-arms-QUIET discipline held
for the whole campaign (no -b2 rows existed). **W0 anchor 44.13 = healthy QUIET
class** (floor ≥34.9; new-era operational 42–44) — window genuine, no REPORT-ONLY cap.

## 4. Gate arithmetic (independently recomputed from committed raw arm logs —
awk; cross-checked against the driver's own gate print in
evidence/wrapper-logs/e2e-r5-wrapper-launch.log, which matches EXACTLY)

- Controls [43.74, 43.50, 42.84, 44.29, 42.34] → mean_control=**43.342**,
  drift=(44.29−42.34)/43.342 = **4.50%**, min=42.34.
- Treats [43.17, 43.95, 43.27, 43.26, 43.25] → treat_mean=**43.380**.
- **ratio = 43.380/43.342 − 1 = +0.088% → +0.09%**.
- Gate (pre-registered): min control ≥15 t/s (42.34 ✓) AND drift ≤10% (4.50 ✓)
  AND every arm QUIET (✓) => **VERDICT-GRADE**.
- Band check (R3/D12): OK — every final arm QUIET (no -b2 replacements existed).
- **Sensitivity (D17 #2, one-at-a-time ctrl-exclusion)**: drop-ctrl1 +0.32%,
  drop-ctrl2 +0.18%, drop-ctrl3 −0.20%, drop-ctrl4 +0.64%, drop-ctrl5 −0.49% →
  **min = −0.49%**. The result is NOT single-arm-carried in either direction —
  it is neutral under every exclusion. (r4 fragility gone: r4's drop-ctrl-1 had
  moved +4.0%→+1.5%; r5's exclusions all sit within ±0.64% of zero.)
- **FLIP-GATE (pre-registered, report-only)**: ratio ≥+3.0% **FAIL** (+0.09%);
  robust min-ctrl-exclusion ≥+3.0% **FAIL** (−0.49%); verdict-grade **PASS**;
  w0-anchor ≥34.9 **PASS** (44.13, no REPORT-ONLY cap) => **STAYS-OFF
  (~neutral/negative)**.
- **tok/J (energy2 pkg rail, whole-window-mean convention; DERIVED from
  committed *.energy.csv; matches the driver's print)**: ctrl mean **2.037**
  (per-arm 1.953–2.119), treat mean **1.999** (per-arm 1.933–2.036) —
  energy-NEUTRAL within per-arm scatter (the treat mean sits inside the ctrl
  per-arm range); both inside the known tok/J campaign class 1.89–2.10.
  Consistent with a neutral t/s verdict (same work, same power).

## 5. Provenance (stamped in evidence/host-tree/stack.txt at 02:56:59Z launch +
bin_sha256.txt; full detail IMPL-LOG D17)

- Tree `~/llama.cpp_mainline` @ **b2f3b8b0d** branch **fep2-codebook-dot**
  (stack stamp tree-pin=b12992-11-gb2f3b8b0d); compute-runtime
  1.34.0-1~26.04~ppa1.
- **treat lib = CLEAN REBUILD from b2f3b8b0d** in an isolated r5-src worktree
  (D17 delta #4 — r4's 78dd0353 was a 09:04Z dirty-tree W4-era rebuild, not a
  clean product contrast; the task sanctioned this rebuild). Treat
  libggml-sycl.so.1 = **6122ad92…**; bench 52d955d2….
- **ctrl = ~/arc-infer-fep2/control** (flat pre-patch snapshot):
  libggml-sycl.so.1 **3d22ddd2…**, bench **52d955d2…** (byte-identical to
  treat's bench — the patch is lib-side; instrument continuity with r2/r3/r4).
- Knob policy: treat/w0 `GGML_SYCL_FEP2=1` (explicit, dominates the compiled
  default 0); ctrl = pre-patch lib (no knob reader, env inert). A/B resolution
  via LD_LIBRARY_PATH prepend (ctrl) vs RUNPATH (treat/w0).
- Model Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002; reps=3; n_ctrl=5, n_treat=5;
  power=1 (energy2 pkg rail); oneAPI setvars wrapped set +u/-u; trivial-kernel
  preflight passed (wedged-device history).
- Era: NEW ERA (2026-12-11 ~01:25:14Z VM restart + affinity restructure); floor
  amended 05:4xZ (neighbor-VM tax suspended; floor BELOW the 6.2s bar);
  same-window RATIOS are the claim (absolutes not cross-era-comparable).

## 6. Verdict + implications (REPORT — the pre-registered gate decided; §7 stands)

**THE PRODUCT NUMBER: F-EP2 E2E = +0.09% tg128 (NEUTRAL), VERDICT-GRADE, on a
genuine QUIET window** (acquisition + all 11 arms QUIET over ~8.5 min, W0
healthy class 44.13, drift 4.5%, zero sibling/archgate overlap, no re-runs,
robust to every ctrl exclusion).

- **r4 sensitivity RESOLVED**: r4's +4.0% was single-low-control-arm-carried
  (ctrl-1=40.01 pulled the control mean down; sans ctrl-1 → +1.5%). r5's tight
  5-control set (42.34–44.29, drift 4.5%) measures the effect at +0.09% — the
  +4.0% was fragility, not signal. The honest E2E effect of F-EP2 is ~zero.
- **Sign-history closure**: r2 −5.9% / r3 +6.5% / F1-r2 −6.3% / r4 +4.0% /
  r5 +0.09% — the sign scatter across windows is now closed by the one robust
  verdict-grade measurement: neutral. F-EP2's lab +42–49% does NOT convert
  in-graph (the in-graph decode path is not the bottleneck the F-EP2 expert-dot
  addresses; cf. the F-EP2 conversion-band analysis, results/fe-p2-design/).
- **Adoption (§7)**: the flip gate says STAYS-OFF; the §7 default-OFF adoption
  (knob opt-in) STANDS, now confirmed by a robust verdict-grade instrument rather
  than resting on a fragile positive + a negative F1. **No knob flip.** A re-open
  would need a new robust ≥+3% verdict-grade positive OR a same-binary E2E-
  protocol knob A/B — r5 (a robust multi-rep cross-binary re-run) meets neither
  bar. The workstream is CLOSED ~neutral.
- **Energy**: tok/J neutral (ctrl 2.037 vs treat 1.999, within scatter) — no
  energy case for or against; consistent with the neutral t/s.

## 7. Evidence + cleanup recipe

- **Committed**: results/fe-p2-e2e-r5/evidence/host-tree/ (30 files: progress/
  probes/arm_index/stack/window_class/bin_sha256/e2e.done/smoke.log + 11 arm
  logs + 11 energy CSVs + w0-ctrl log/energy) + evidence/wrapper-logs/
  (e2e-r5-wrapper-launch.log = driver stdout carrying the gate/tok-J print;
  e2e-r5-wrapper.log = wait-phase monitor) + evidence/dryrun-prelaunch.md
  (pre-launch gate-parser dry-run). Attempt-1 evidence: host
  `~/arc-infer-fep2/e2e-r5-attempt1-defer-rc3/` (archived, cited as campaign
  history — NOT re-committed; the rc=3 stamps live on the host per the
  never-launder rule).
- **Host end-state**: driver + wrapper exited cleanly (0 orphan procs verified
  03:1xZ); `e2e.done=0`; df 62G free. **Cleanup recipe** (post-merge, per IMPL-LOG
  D17 addendum 6): delete host `~/arc-infer-fep2/e2e-r5/` + the r5 wrapper logs
  after sha-recording (the committed copy IS the record); remove the r5-src
  worktree (`git -C ~/llama.cpp_mainline worktree remove ~/arc-infer-fep2/r5-src`);
  KEEP r5-build/ until the record's provenance shas are re-verified post-merge
  (then deletable — libs reproducible from b2f3b8b0d + the recorded flags).
  Explicit-PID discipline for any host cleanup (never pattern-kills on the host).
