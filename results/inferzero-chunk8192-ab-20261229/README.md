# chunk-8192 @ ctx-262144 A/B — VERDICT: REJECT (config of record stands) + SCREEN MIGRATION

Campaign: 2026-12-29T20:47:35Z -> 21:03:29Z (batteries) + migration 2026-12-30T00:49:40Z (host clock).
Directive: user, verbatim "a/b it" (2026-12-29), following the named-unmeasured-lever proposal
(chunk 8192 @ 262K: S2 showed +23.7% prefill / -9.0% gen at 131K; never run at 262144).
Decision rule: PRE-COMMITTED 2026-12-29T20:46:21Z, before any data (raw/DECISION-RULE-8192-20261229.txt;
watchdog window block 20:47Z). Harness: ab8192-driver.sh (driver.sh lineage, proven S1-S3) +
probe_s5.py UNCHANGED (S5-identical shapes/text: 4K x2 / 36K / 106K+gen64 / 155K+gen64, 800KB real
CHANGELOG text, unique zq prefix per probe = session-cache bust). Fresh process per arm.

## VERDICT: REJECT — chunk 8192 @ 262144 is NOT adopted; config of record (chunk 2048) stands.
PRIMARY passed big (106K prefill +22.0% > 3% bar) but G1 (gen guard) failed by 7x the noise floor:
gen @106K = 25.11 vs 39.72 t/s = **-36.8%** (floor: not >5% below; 5% = S0/S3 measured noise spread).
The pre-committed discord check fired exactly as written: "if B reproduces S2's gen collapse at 262K,
REJECT regardless of any prefill win". G4 supplied the mechanism: GPU expert-cache misses
1.3 -> 3.1 GiB (x2.4), RAM tier 1.8 -> 3.6 GiB — bigger-chunk activation buffers squeeze the expert
cache, decode pays RAM-tier expert reads per token. S2's hypothesis, confirmed at 262K, amplified
(S2 gen -9% at 131K -> -37% at 262K).

## Arms (cold, cache-busted; engine-reported t/s from server.log lines in raw batteries)
| shape (tokens) | A: chunk 2048 (pid 940106) | B: chunk 8192 (pid 947010) | B vs A |
|---|---|---|---|
| 4K it0 (4725/4741) | 657.2 t/s, 7.2s | 688.0 t/s, 6.9s (gen8 13.56 = JIT cold cell, labeled) | +4.7% |
| 4K it1 (4728/4729) | 725.6 t/s, 6.5s | 762.5 t/s, 6.2s | +5.1% |
| 36K (36430/36432) | 744.0 t/s, TTFT 48.99s | 906.8 t/s, TTFT 40.19s | **+21.9%** |
| 106K (106535/106545) | 660.2 t/s, TTFT 161.42s, gen64 39.72 | 805.5 t/s, TTFT 132.32s, gen64 25.11 | **+22.0%** prefill / TTFT -18.0% / **gen -36.8%** |
| 155K (155394/155396) | 616.1 t/s, TTFT 252.31s, gen64 40.00 | 774.0 t/s, TTFT 200.87s, gen64 31.11 | **+25.6%** prefill / TTFT -20.4% / gen -22.2% |
| expert plan | RAM tier 1.8 GiB, GPU misses 1.3 GiB | RAM tier 3.6 GiB, GPU misses **3.1 GiB** | G4 disclosure (+1.8 GiB > 0.5 trigger) |
| load | 18.1s, "ctx 262144 | chunk 2048" | 15.1s, "ctx 262144 | chunk 8192" + launch line "options: ... Prompt chunk (--chunk 8192)" — B genuinely ran 8192, no in-process fallback |

## Guards application (rule text governs)
- PRIMARY 106K prefill: +22.0% > 3% adoption bar — PASS (consistent with S2's +23.7% at 131K: the
  chunk-8192 prefill win reproduces at 262K).
- G1 gen @106K: -36.8% vs the ">5% below" reject line — **FAIL** (also -22.2% at the 155K gen sample).
- G2 4K means: B 725.3 vs A 691.4 = +4.9% (not below) — PASS.
- G3 155K: +25.6% (not below) — PASS.
- G4 expert-cache: misses +1.8 GiB > 0.5 GiB — DISCLOSED as mechanism evidence (confirmed hypothesis).
- ADOPT requires primary win AND G1 AND G2 AND G3 -> G1 fails -> **REJECT**; tie-break/simpler-config
  points the same way (2048 = the engine's own auto choice).

## Reproducibility check (arm A vs S5 historical, 7-day gap, fresh processes)
106K: 660.2 vs 656.0 (+0.64%), TTFT 161.4 vs 162.4s | 155K: 616.1 vs 614.5 (+0.26%), TTFT 252.2 vs 252.9s
| 36K: 744.0 vs 732.7 (+1.54%) | 4K ranges overlap (657.2-725.6 vs 624.4-695.6). Harness and engine
state are stable across the gap — same class as the S3 fresh-vs-dirty control (0.03%).

## Quiet-window discipline (raw/driver-timeline-excerpt.log, verbatim from tracked capture)
pre-A 0.96s QUIET | post-A 0.74s QUIET | pre-B 2.65s QUIET | post-B 2.01s QUIET — all 4 within the
<=6.2s QUIET class; no NOISY disclosure needed. pre-B 2.65s reflects B's fresh-process JIT warmth
(first request on that process); both arms' first cells carry mild JIT penalty (A it0 657.2 -> it1
725.6; B it0 688.0 -> it1 762.5) — G2 compares means, treatment identical.

## END-UP + screen migration (user request, verbatim: "can we serve in a screen session so i can log in and view the console?")
Verdict REJECT -> config of record maintained; the required END-UP was FOLDED INTO the screen
migration: serve-screen.sh --ctx 262144 at 2026-12-30T00:49:40Z (host clock) —
- screen session **serve-inferzero** (socket 978294), serverz pid **978399** (pidfile updated),
  loaded 18.8s "ctx 262144 | chunk 2048 | GPU 14.38 GiB | weights W8 just-in-time" (expert plan
  matches arm A: misses 1.3 GiB / tier 1.8 — config of record verified from launch lines).
- Verified: props n_ctx 262144/chunk 2048/w8-just-in-time; health ok; smoke 200; survived ssh exits
  (screen is daemonized); console tee'd to ~/arc-infer-serving/screen-console-inferzero.log;
  session cache RESTORED a 14,469-token conversation (452 MB) at start — continuity intact.
- Attach: ssh in -> `screen -r serve-inferzero` (multi-attach `screen -x`; list `screen -ls`;
  detach Ctrl-A D). Stop semantics unchanged: TERM the pidfile pid; the session closes when the
  server exits (session alive <=> server alive).
- Quirk + fix (disclosed): the session showed "(Attached)" (phantom client) at creation-check time;
  cleared with `screen -d serve-inferzero` -> Detached. serve-screen.sh patched post-run to
  auto-clear the phantom attach before its state check (host copy + results/raw as-run copy; the
  raw copy is the historical as-run version).

## Raw inventory (raw/)
- DECISION-RULE-8192-20261229.txt — pre-commit rule (20:46:21Z, before data)
- ab8192-driver.sh — the 2-arm driver (stop -> start -> capture -> quiet -> battery -> stamp; ends on B)
- A-battery.out / B-battery.out — full probe outputs (MARK stamps + per-request engine LOG lines)
- launch-A.log / launch-B.log — full launch logs (effective-chunk + expert-plan evidence)
- serve-screen.sh — the screen launcher (as-run version)
- driver-timeline-excerpt.log — verbatim QUIETPROBE lines + phase stamps from tracked session
  (proc_70a9f7124e56; full capture retrievable via process_manage for 7 days)
Host working lane: ~/chunk8192-ab-20261229/ (same files + nothing else).

## Notes / follow-ups
- The chunk-8192 prefill win is REAL and reproducible (+22-26% at 36K/106K/155K, TTFT -18-20%) — if
  the gen collapse were ever fixed (e.g. engine-side expert-cache sizing at big chunks, or a
  chunk-size auto-tune that trades gen for prefill by workload), this is the lever to revisit. For
  interactive serving today, gen speed is per-token user-visible latency: REJECT is the right call.
- MTP at serving depth remains the other unmeasured lever (named earlier; not run — out of scope here).
- No upstream posting implied by this campaign (internal config A/B; #124 draft untouched).
