# F-EP2 E2E r5 — verdict-grade re-run with 5 control replicates (STATUS: COMPLETE 2026-12-12 03:07Z — VERDICT-GRADE NEUTRAL +0.09% tg128, FLIP-GATE STAYS-OFF, §7 close confirmed; see RESULTS.md)

Mission (PLAN.md USER INTERVIEW 2026-12-11 14:5xZ decision (2)): resolve the
r4 ctrl-1 sensitivity (the +4.0% verdict-grade positive was single-low-control-
arm-carried; sans ctrl-1 -> +1.5%) with MORE control replicates, and decide the
adoption flip: **RECOMMEND-FLIP-ON iff VERDICT-GRADE AND ratio >= +3.0% AND
robust (min one-at-a-time ctrl-exclusion >= +3.0%)**; else F-EP2 STAYS
~neutral/OFF (§7 close confirmed — a valid outcome). Report-only: the lane
reports the number; parent/user decides the flip.

## Lane state

- **D17 pre-registration**: `IMPL-LOG.md` (committed BEFORE any r5 probe/arm
  data — arm set 5+5=11 arms, flip gate, sensitivity table, clean-rebuild
  provenance path, sibling mesh extension, wrapper/wait design, rc semantics).
- Provenance: ctrl bench 52d955d2 + ctrl lib 3d22ddd2 (verified live); treat
  lib = CLEAN REBUILD from b2f3b8b0d in an isolated worktree (r4's 78dd0353
  superseded by the 09:04Z dirty-tree W4-era rebuild — not a clean product
  contrast; task-sanctioned rebuild). Verify gates in D17 delta #4.
- Window: probe-gated QUIET-only acquisition (2 consecutive sha256-1GB <=6.2s
  + sibling clear at both points + final re-check); currently CONTENDED by the
  imatrix CPU lane (ETA ~4-6h at 18:2xZ) — self-scheduling wrapper
  (scripts/r5_launch_when_clear.sh, 12h bound) waits it out; honest DEFER
  rc=2 if no clean window (watchdog re-dispatches). DO NOT fire dirty (r2/r3).
- Records: this dir (IMPL-LOG.md = lane log; RESULTS.md + verdict + evidence/
  host-tree copy land here at campaign end).

## Verdict

**LANDED (2026-12-12 03:07Z) — attempt-2 rc=0: VERDICT-GRADE NEUTRAL. ratio
+0.09% (treat 43.380 vs ctrl 43.342), drift 4.50%, all 11 arms QUIET, W0 44.13
healthy, robust to every ctrl-exclusion (min −0.49%) => FLIP-GATE STAYS-OFF;
F-EP2 remains OFF, §7 close CONFIRMED. Full record + arithmetic: RESULTS.md;
raw evidence: evidence/host-tree/ + evidence/wrapper-logs/. Attempt-1 rc=3
DEFER archived on host (e2e-r5-attempt1-defer-rc3/, cited in RESULTS.md §2).
The PENDING blocks below are the pre-land timeline.**

**PENDING — WAITING (2026-12-11 20:2xZ)**: UPDATE — the host was power-cycled
~20:11Z (recovery (A) executed above the lane); GPU RECOVERED and verified
(rebind + sycl-ls enumerate B50; artifacts intact; probe 5.29s QUIET at
20:13Z); the GPU-gated wrapper is ARMED (pid 3024, launched 20:13:33Z, 12h
bound) and waits on the resumed imatrix lane (orchestrator 5060 + segment
5533, resumed 20:17:17Z from at_42; ETA ~00:30-01:00Z) — it fires the driver
~3 min after the orchestrator exits; preflight re-verifies the device, then
QUIET-only hunt + 11 arms + verdict (~01:00-02:00Z expected). No arm has
fired — no r5 campaign data exists yet. History of the block + recovery:
IMPL-LOG D17 addenda 4-5. Original block record follows.

**PENDING — DEVICE-BLOCKED** (2026-12-11 20:1xZ): the GPU wedged at 18:47Z
(dmesg `Xe declared device wedged` during the w4-adopt lane's P0 load_model —
their record owns the forensics; driver/GuC GT0-stall class, not
user-kernel-caused; guest-side recovery levers EXHAUSTED — D-state
unbind/bind deadlock, verified by kernel stacks, IMPL-LOG D17 addendum 4).
Recovery = host-side QEMU power cycle (user/parent action; w4-adopt
recommendation (A)). The campaign is READY (pre-registered, artifacts
verified, parsers dry-run-verified) and self-scheduling: the GPU-gated
wrapper (launched detached, 12h bound) fires the driver when sibling-clear
x3 AND renderD128 present; the driver's preflight trivial-kernel re-verifies
the device before any arm (honest rc=4 if still wedged at fire time). No
arm fired as of this stamp — no r5 campaign data exists yet; the verdict
(robust >=+3% flip-ON vs stays-OFF per the D17 flip gate) lands here +
evidence/ when the window and device allow. Relaunch recipe after a VM
restart: IMPL-LOG D17 addendum 4.
