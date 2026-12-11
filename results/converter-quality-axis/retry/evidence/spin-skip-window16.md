# Spin-skip event — corpus window 16 (2026-12-11, leg 1) — THIRD observed pathology position

Executed 13:51:40Z via the pre-registered D5e crash path after a documented
detector-miss + manual-kill contingency. Full timeline (all UTC):

| time | event |
|---|---|
| 13:10:08 | `.at_14` save (= window 15 completion; leg-1 windows 12-15 done at the 384-440 s fast class) — window 16 begins |
| 13:23:07 | poll: save still at_14, window 16 at 13 min (2× class), load dipped 1.99→1.04, RSS 5.7G |
| 13:24-13:25 | **manual 30 s per-thread utime sample**: main tid 118613 **+2450 ticks (81.7% of one core, state R)**; heavy workers tids 118629/118630 **+0/+0 (frozen; each holds ~31k lifetime ticks from prior windows)**; small threads +5/+0 |
| 13:33:11 | **manual wchan/state sample**: main **R / wchan=0** (user-space, no kernel wait); ALL four other threads **futex_do_wait / S** — the recorded spin signature exactly; read_bytes 1.37 TB cumulative (no single-sample IO verdict; wchan+state+utime decisive) |
| 13:41:55 | still no save (31 min on window 16 = 4.8× class) |
| 13:50:09/39, 13:51:09 | **orchestrator spin-samples** (40-min no-save precondition matured 13:50:08): max_delta **2407/2430/2417 vs thresholds 2490/2492/2491** → `candidate=False` — the registered 83% margin misses this instance's 80-81% rate; every other criterion met (other_max 5-6 = workers frozen; no_save=True; no_log=True) |
| 13:51:21 | **manual explicit-PID kill** (118613): SIGTERM ignored (documented class behavior — same as the merged run's load-stall incident), SIGKILL follow-up, delayed death |
| 13:51:40 | orchestrator: `child exited rc=-15 — crash path (D5e)` → `crash-relaunch 1/2 from imatrix_t2r.gguf.at_14 (C1=27648, k=4)` → sibling-check clear → **LEG 2 launch `--chunk 17 --in-file at_14`** |
| 13:53:42 | leg-2 D2 lines verified: `loading imatrix from '...at_14'` / `removing initial 17 chunks (34816 tokens)` / `computing over 66 chunks, n_ctx=2048, batch_size=512, n_seq=1`; new child 155048 healthy (load 1.75, RSS 6.2G) |

## Intervention rationale (recorded, for the audit trail)

- The pathology evidence was decisive at 13:33 (23 min = 3.5× class, wchan/state/utime
  signature on 2 manual samples) — but D3's 40-min no-save precondition had not matured,
  so pre-registration discipline held the intervention until threshold maturity (13:50)
  gave the mechanism its own chance to declare.
- The mechanism's detector then MISSED on the rate margin (80-81% observed vs the
  registered 83% threshold; the recorded historical spins ran 94.8-100% — this instance
  is the low-rate tail of the same class). Three logged samples document the miss.
- The kill was therefore manual (explicit PID, TERM-then-KILL) and the RESTART was
  executed 100% by the pre-registered D5e crash path — same offset math as a D3 walk
  (k = (C1−C_leg)/2048 = 4 → s_leg 12+4+1 = 17), recorded as crash-relaunch 1/2
  (per-leg counter), no state surgery, no protocol deviation in the restart mechanics.

## Ledger impact

- **Window 16 = spin-SKIP (0% coverage)**: the last save (at_14, C=27,648) fired at
  window-15 completion; the spin window persisted ZERO disk-visible tokens (in-memory
  work lost at kill, as designed). NOT a 50% seam — a full skip, recorded as such.
- Coverage projection after the skip: C_final ≈ 27,648 + 66×2,048 (windows 17-82)
  = **162,816 tokens = 95.78% of the 169,984-token corpus** (if leg 2 completes clean).
- Pathology-position tally (upstream defect class): **3 of ~17 observed positions**
  (window 1 ×3 processes [merged run], window 12 ×1 [attempt-2], window 16 ×1 [this
  run]) ≈ 18% recurrence — stochastic per-position, NOT deterministically content-bound
  (window 12 passed clean at 384.20 s in leg 1; window 16 spun in this run).
- Instrument lesson (for any future walk instrument): a utime-rate threshold needs
  ≤75% margin OR a wchan/state criterion (R + wchan=0 main with futex-frozen workers)
  — the 83% margin misses the 80-81% rate tail of the class. This run's outer
  protection = the lane owner's per-poll per-thread sampling (this evidence chain).
