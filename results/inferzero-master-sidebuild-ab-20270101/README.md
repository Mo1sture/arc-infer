# Master side-build A/B — VERDICT: REJECT (stay on the .31.02 release)

Directive: user, verbatim "worth building from source for bleeding edge improvements?" -> "run and a/b
the side build" (2027-01-01). Rule PRE-COMMITTED before any data (raw/DECISION-RULE-master-sidebuild-20270101.txt):
adopt iff cold-106K prefill win >5% vs the .31.02 reference AND no shape regresses >5% AND gen64 not >5%
below; tie-break = release build (QA + sha256 discipline).

## Test arm
- Source: git clone --depth 1 --branch main of rizagp/inferzero, SHA under test **2ea296257641e8a578bf13d677cf6540535a0648**
  ("Qwen4's mixers in 16-bit floats: the default's box checks in before-after, the launch budget...", 2027-01-01 21:07:24 +0700).
- Build: ./build.sh runz serverz — rc=0 in **5m19s** (g++ 15.2, 3 cores, load 0.36; kernels compile at run time — no GPU toolchain).
  Binaries: src/bin/{runz 4.8MB, serverz 9.8MB}. Warnings in build.log: normal-class.
- Launch: clone's zero-launcher.sh, same serving args as the reference (--mode fast / ARC_FN_PRECISE=0, --ctx 262144, auto chunk).
  First start: "kernels warmed up for this model in 4.7 s (once after an update)" (driver cache; only changed kernels recompiled).
  Shared caveat present in BOTH engines' consoles: "Qwen4-35B-A3B is experimental: it runs on today's Flash Next path
  (speed untuned; a faster version comes with the shared GEMM layer)" — verified in the .31.02 console too
  (results/inferzero-update-20261231/raw/launch-console-3102.log, 05:37:56Z) -> not a master-specific delta; A/B fair.
  New master feature lines observed: ARC_MOE_ONE one-scale-per-column expert prompt path; expert copies on a copy engine.
  Session cache: master restored a 179,408-token conversation (2290 MB) at start — cache-compatible with .31.02's saves
  (6 conversations / 7.8G in the shared dir). Web UI served (listening line, webui default ON).

## Results (side master-2ea2962 vs .31.02 reference — same host/day, probe.py, cold cache-busted, real 800KB text)
| shape (tokens) | side (t/s, TTFT, gen) | reference (t/s, TTFT, gen) | delta |
|---|---|---|---|
| smoke/first req (27) | TTFT 30.79s, prefill 4.3s @6.3 t/s, gen8 44.86 | TTFT 0.51s | first-request cell — LABELED, excluded per methodology |
| 4K it0 (4737) | 1290.5, 3.67s, gen8 49.68 | 1291.0, 3.67s, 39.77 | prefill -0.04% (parity) / gen +24.9% |
| 4K it1 (4725) | 1558.8, 3.03s, gen8 56.99 | 1549.7, 3.06s, 51.59 | prefill +0.59% / gen +10.5% |
| 36K (36432) | 1580.4, 23.07s, gen8 48.37 | 1610.2, 22.64s, 39.35 | prefill -1.85% (within 5%) / gen +22.9% |
| 106K (106543) | **1189.3, 107.23s, gen64 49.01** | 1274.1, 83.67s, 46.60 | **primary -6.66% / TTFT +28.2% / gen +5.2%** |

## Verdict arithmetic (rule, no discretion)
- ADOPT requires: primary 106K win >5% — actual **-6.66% (a loss)** -> FAIL immediately.
- No-shape-regresses->5% guard: 36K -1.85% OK, 4K parity OK, 106K -6.66% FAIL.
- gen64 not >5% below: +5.2% PASSES (gen is genuinely better — below the prefill-primary adoption bar).
- **REJECT — the .31.02 release stays the serving standard.** Tie-break/rollback discipline points the same way.

## Disclosures (kept, never laundered)
1. CO-TENANCY: a real user request (arc6: 184,722-tok prompt, 184,708 cached, gen 805 tok @ 49.89 t/s, finish
   "stop") ran DURING the probe window; its ~15s of generation overlapped arc7's first ~15s of an 89.6s prefill.
   The -6.66% primary may be partly co-tenancy — verdict unchanged regardless (no shape showed a >5% prefill win;
   gen gains do not satisfy a prefill-primary rule). The user request also proved master serves real traffic fine
   mid-window (TTFT 3.20s on the cached 185K turn).
2. First-request cell (smoke): TTFT 30.79s on master vs 0.51s on the reference — labeled first-request/JIT-class,
   excluded from verdict per the cold-cell methodology.
3. Harness bug: the window ssh was accidentally wrapped in `timeout 25` — the window script died ~25s in (after
   the planned stop + screen launch, before its own probe step); the screen-detached side instance survived intact;
   the probe was then run separately with a proper timeout. No data impact; disclosed for the record.
4. Clock note: host/RPi clocks read hours behind GitHub commit timestamps (2ea2962 authored 21:07 +0700 = 14:07Z;
   host clock showed ~09:1xZ at rule time) — SHAs/dates are the record's anchors, not wall stamps.

## END-UP (verified)
Side instance stopped (pid 82258 TERM, :8080 freed, serve-side-ab session closed with it); .31.02 relaunched via
the UNTOUCHED serve-screen.sh: pid **84963** (pidfile == live), health ok, props n_ctx 262144 / chunk 4096 /
w8-just-in-time, smoke 200, screen session serve-inferzero Detached, note version line correct. Rollback trees
(.04 AND .31.02) on disk; the side tree + lane (~/inferzero-master-ab-20270101/) kept for reference, not serving.

## Revisit triggers (in the skill's do-not-re-derive section)
- The shared-GEMM-layer work lands ("a faster version comes with the shared GEMM layer" — the warning both engines carry).
- The user prefers gen speed over prefill (master's profile: gen +5-25%, prefill parity-to-worse — a preference call, not a rules call).
- A future release bundles the mixer-16bit work with release QA (the next .3x release would be re-tested as a release, not a side-build).

## Raw inventory (raw/)
- DECISION-RULE-master-sidebuild-20270101.txt (pre-commit rule) · build.log (build output + timing)
- masterab-probe.out (full battery) · side-console.log (master launch sequence) · side-window.sh (window harness, as-run)
- side-server.pid (side instance pid 82258, historical)

--- ADDENDUM: RERUN (co-tenancy-free reproduction arm) — 2027-01-01 17:40-17:44Z ---
Directive: user "run the side by side again". Same SHA (2ea2962), same harness, addendum appended to the
host rule file PRE-DATA (criteria unchanged; verdict interpretation pre-committed: 106K reproduces >5%
below -> REJECT confirmed; parity within 5% -> REJECT stands but the REGRESSION CLAIM is withdrawn and the
co-tenancy explanation stands). User held app traffic: window confirmed CLEAN (zero cached>0 lines; all
POSTs local).
Rerun numbers (MASTERAB2, clean): smoke 513 ms first-request (run-1's 30.79 s did NOT repeat — the driver
kernel warm-up persists across instances, "once after an update") | it0 (JIT-warm class) 1387.8 | it1
1609.0 (2.95 s) | 36K 1647.5 (22.13 s) | 106K 1299.7 (TTFT 82.02 s) gen64 48.91 | gens 49.62/58.04/
50.58/48.91 (+5..+28% vs reference, reproduced) | expert plan identical (RAM tier 1.9 GiB, misses 1.4).
Verdict: REJECT CONFIRMED, regression claim WITHDRAWN. Clean 106K = +2.0% vs reference (parity band; run-1's
-6.66% was the co-tenancy artifact its disclosure predicted). No warm cell wins >5% (it1 +3.8%, 36K +2.3%,
106K +2.0%); the single >5% cell (it0 +7.5%) is the JIT-warm labeled class and flipped to -0.04% between
runs — noise, not a win. NEW DISCLOSURE: side-build-to-side-build variance 3-9% (it0 1290.5->1387.8, it1
1558.8->1609.0, 36K 1580.4->1647.5, 106K 1189.3->1299.7) exceeds the ≤1.5% reproducibility class — single-
run deltas <5% are noise on this stack; both runs' gen superiority (+5..+28%) is the robust signal.
END UP (verified): side (pid 85826) stopped; .31.02 restored pid 87973 (pidfile==live, health ok, props
n_ctx 262144/chunk 4096, screen 87791 serve-inferzero, note written). Raws added: masterab2-probe.out,
side-rerun.sh, side-console2.log. Skill updated (2-run truth + variance caveat). ADDENDUM-EOF
