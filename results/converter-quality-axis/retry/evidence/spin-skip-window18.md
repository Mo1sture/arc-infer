# Spin-skip event — corpus window 18 (2026-12-11, leg 2 → leg 3) — SECOND skip of this run

Executed 14:28:14Z via the D5e crash path after the amended-D3 2-poll confirmation.
Timeline (all UTC):

| time | event |
|---|---|
| 13:57:42 | `.at_15` save (= window 17 completion, 360 s — fast class) — window 18 begins |
| 13:58:32 | poll: healthy (workers 215/227 ticks per 15 s ≈ 14% each; main 30% folio_wait = weight streaming; load 2.67) |
| 14:08:17 | **poll — confirmation sample 1**: main 80.5% of one core (d=1208/15 s, R, wchan=0); heavy workers 155064/155065 **0/0 frozen**; load 1.14; save age 10.7 min |
| 14:18:00 | **poll — confirmation sample 2**: identical signature (main 79.7%, workers 0/0); window 18 at 20.3 min (3.1× class) |
| 14:27:51 | **poll — eligibility**: signature 3rd consecutive sample (main 78%, workers 0/0); window 18 at 30.1 min ≥ 4× class (26 min) — amended-D3 kill criteria met |
| 14:28:12 | **manual explicit-PID kill** (155048): TERM → dead immediately (rc=-15; contrast w16 which ignored TERM) |
| 14:28:14 | orchestrator: `crash-relaunch 1/2 from at_15 (C1=29696, k=1)` → sibling-check clear → **LEG 3 launch `--chunk 19 --in-file at_15`** (17+1+1 — window 18 skipped) |
| 14:30:15 | leg-3 verified: `removing initial 19 chunks (38912 tokens)` / `computing over 64 chunks`; child 168883 healthy (load 2.09, RSS 6.2G) |

## Ledger impact

- **Window 18 = spin-SKIP (0%)**: last save at_15 fired at window-17 completion;
  zero disk-visible tokens from window 18 (in-memory work lost at kill, as designed).
- Coverage projection: C_final ≈ 29,696 + 64×2,048 (windows 19-82) = **160,768
  tokens = 94.58% of corpus** if no further skips.
- This-run skip tally: **2 skips (w16, w18) in 7 position tests ≈ 29%** — above
  the historical ~12% estimate; the outer-bound risk is real if the rate holds.
  Historical positions (merged run): w1 ×3 processes (deterministic class),
  w12 ×1. This run: w12 passed clean (384.20 s), w16 spun, w17 passed (360 s),
  w18 spun. Stochastic per-position, no deterministic pattern beyond w1.

## Design findings recorded (mechanism behavior, for the audit trail)

- **D5e cap is inert as implemented**: `launch_leg` resets `st["relaunches"]=0`
  on every relaunch, so the "max 2 per leg" cap can never fire (each crash
  restart resets the counter). Functionally appropriate for this lane — spin
  skips are unlimited (bounded by the 14 h outer bound, the disk guard, and
  lane-owner per-poll monitoring) which maximizes coverage under stochastic
  spins; a genuine fast-crash loop would be visible to monitoring within two
  polls (no save progress + relaunch spam in the orchestrator log). Documented
  rather than hot-fixed (mid-leg orchestrator restart risk > benefit).
- **Amendment v2 (kill-latency compression, committed 14:3xZ)**: the 2-poll
  confirmation costs ~30 min per spin (detection latency + 4×-class eligibility).
  Decisive in-poll evidence replaces it: **kill within a poll when an in-poll
  30 s×2 double-sample shows main ≥75% of one core (R/wchan=0) AND every worker
  thread ≤10 ticks/30 s AND no save/log progress ≥8 min AND ≥5 min since leg
  launch** — strictly stronger evidence than 2 polls × 15 s (the w16/w18
  signatures were never marginal once frozen-worker state was observed). The
  2-poll path and the orchestrator's 40-min backstop remain for marginal cases.
  Expected spin cost ~10-15 min; at the observed 29% rate this keeps the ETA
  inside the 14 h outer bound with margin (~16 skips ≈ 3-4 h overhead).
