# PRE-REGISTRATION — inferzero 2026.12.21.04 ARC_MOE_XUNPACK NT-ladder (host gpu-host)

Lane: results/inferzero-xunpack-20261221. Branch: results/inferzero-xunpack-20261221.
Committed BEFORE any benchmark data on 2026-12-21 (~17:11Z). UTC timestamps in this
file are lane-clock, not bench-clock.

## 0. Lane declaration

REPORTING lane for a maintainer ask: rizagp's comment
https://github.com/rizagp/inferzero/issues/124#issuecomment-7918894520
(2026-12-21T16:22:44Z, posted under release 2026.12.21.04) requests a 6-run
ARC_MOE_XUNPACK NT-ladder on Qwen4 35B-A3B fast mode. The deliverable is a
benchmark record + a #124 posting DRAFT for parent/user sign-off. Not a GO/NO-GO
verdict lane; the bars below are MEASUREMENT-QUALITY bars (quiet windows, exact
env per run, honest cold/warm separation), not product thresholds. No GitHub
posting in this lane; no self-merge; no push to the github remote; no
censor_public.sh (post-merge parent action).

## 1. The ask (verbatim, comment 7918894520)

"Qwen4 35B-A3B in fast mode, six runs in this order, each
`runz MODEL --bench-pp 4096 --prof` with `ARC_FN_PRECISE=0`:
1. `ARC_MOE_XUNPACK` unset
2. `ARC_MOE_XUNPACK=1 ARC_MOE_XUNPACK_NT=1`
3. `... NT=2`
4. `... NT=4`
5. `... NT=8`
6. unset again
The pp lines and the `moe_gateup`, `moe_down` and `decode_w8` profile lines of
each are enough."

Release-note context (same comment): "ARC_MOE_XUNPACK=1, the MoE expert tile on
XMX decoding its GGUF blocks in registers (same results bit for bit). Its gain
is capped at `decode_w8`'s share of the prompt (about 8 % on a B50)." And .04
makes ARC_XHOST=2 default-on "where the RAM tier holds every expert the GPU's
cache does not (the load prints a line saying so)".

## 2. Software under test (pinned)

- Engine: inferzero release 2026.12.21.04, tag commit fc1d1a84 (full SHA resolved
  via GitHub API and recorded in raw/run-20261221/).
- Assets (NEW host dir ~/inferzero-xunpack-20261221/, sha256 recorded before use):
  - inferzero-2026.12.21.04-fc1d1a84-linux-x64.tar.gz (engine; runz --prof lives here)
  - inferzero-2026.12.21.04-fc1d1a84-kit-linux-x64.tar.gz (test tools/sources)
- Model: OUR serving pair ~/models/
  Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf (+ -00002-of-00002 sibling) — the
  engine resolved this pair first-try on .02 (results/inferzero-bench-20261220).
- Mode: fast (ARC_FN_PRECISE=0) on EVERY run, per the ask.
- FORBIDDEN AND NOT RUN: runz --kernel-kit (B-series ban, rizagp #124
  2026-12-20T05:45Z).
- zero-launcher.sh --check output recorded verbatim; if .04 declares a runtime
  requirement this box lacks -> record verbatim + report BLOCKED, do not force.

## 3. The 6-run env matrix (exact; each run = a FRESH runz process)

Command shape (runz defaults otherwise; no --n flag; --prof always):
    ARC_FN_PRECISE=0 [ladder vars] ./runz <model> --bench-pp 4096 --prof

| run | ARC_FN_PRECISE | ARC_MOE_XUNPACK | ARC_MOE_XUNPACK_NT | class |
|---|---|---|---|---|
| 1 | 0 | UNSET (verified: no ARC_MOE_XUNPACK* in process env) | - | COLD (first .04 use on this box) |
| 2 | 0 | 1 | 1 | warm |
| 3 | 0 | 1 | 2 | warm |
| 4 | 0 | 1 | 4 | warm |
| 5 | 0 | 1 | 8 | warm |
| 6 | 0 | UNSET (verified: same check as run 1) | - | warm |

Runs 1+6 unset-verification: `env | grep -c ARC_MOE_XUNPACK` == 0 captured per
run into the raw log header; runs 2-5 env dump must show exactly the three
ARC_ vars above and nothing else ARC_MOE_*.

## 4. Cold/warm labeling rules

- Run 1 is COLD for .04 on this box: first-use kernel JIT (~30s-class first
  steps, issue #226 engine-self-reported class), .04 expert-file write, ~20s SSD
  expert refill. KEEP, never launder; label cold; report its first-step lines
  verbatim if the engine prints them.
- Runs 2-6 warm: driver kernel cache persists at
  ~/.inferzero/kernels/drv-26.40.40196.15/ (proven persistent across processes
  on .02).
- Run 6 ("unset again") is the WARM IN-LADDER BASELINE: the fair NT comparison
  is runs 2-5 vs run 6 (warm vs warm, same box, same window class). Run 1 is
  cold context, never mixed into the NT trend read.
- If any warm run shows first-step JIT inflation (kernel image new to the cache,
  e.g. an XUNPACK-specific kernel JIT-ing on run 2), record it verbatim, stamp
  the class, and keep the run (do not launder; note the inflation in the read).

## 5. Capture list (per run, into raw/run-20261221/)

- Full runz stdout+stderr log (run-1.log ... run-6.log) + wall time (date-stamped
  start/end + `time` output).
- All pp4096 run lines (tokens/s + ms per in-process pass).
- Profile block lines for moe_gateup / moe_down / decode_w8 (ms, %, TOPS) —
  plus the profile header line and any identity/check lines the engine prints.
- tg lines IF printed (no --n flag => runz defaults; record what prints).
- Load-time lines verbatim: expert cache line(s), XHOST/RAM-tier line(s), PLE
  line(s), "model words" line, GPU buffer accounting, load ms.
- Env dump per run (env | sort, ARC_-filtered copy + full copy) + pre-run
  `env | grep -c ARC_MOE_XUNPACK` check for runs 1/6.
- df -h /home before + after each run (disk-guard ledger).
- Window stamps: sha256-1GB probe readings + window_class per window boundary.

## 6. QUIET-window definition (host-ops discipline)

- A window is QUIET iff: (a) two CONSECUTIVE sha256-1GB probes on the guest read
  <= 6.2 s, (b) sibling ps stamps show no sibling lane GPU/build processes
  (bracketed patterns), (c) window_class stamps recorded as-run (pre/post).
- Serving stopped for the window: explicit PID from
  ~/arc-infer-serving/server-longctx-max.pid — NEVER pkill patterns. The
  redeploy script's own guard aborts if the literal 'llama-server' appears
  anywhere in the invoking command line -> invoke it clean, verify in a SEPARATE
  ssh call.
- Window script is EXIT-trap-guarded: EVERY exit path restores serving
  (redeploy-longctx-max-r2.sh + health verify + pidfile check) and writes a
  RESTORE_DONE marker; downtime recorded as-run (stop timestamp -> health-OK
  timestamp).
- Post-window: serving UP is the end state (user directive); verify /health +
  pidfile == live PID.

## 7. A-B-A control logic

The ladder is itself A-B-A: runs 1+6 bracket the NT arms (2-5). Control read:
- Run 6 (warm, unset) vs the .02 committed warm baseline (pp4096 warm mean
  590.70 median, 589.65-593.45, raw of results/inferzero-bench-20261220) — a
  .04-vs-.02 drift check (release delta + possible XHOST default interaction).
- If run 6 lands far outside the .02 band (> ~5%), flag it and re-read the NT
  arms RELATIVE to run 6 (in-ladder baseline) rather than absolute; record both.
- NT trend read = runs 2-5 pp means vs run 6 pp mean, warm-vs-warm, same window.
- Cross-check vs the release-note expectation: gain capped at decode_w8's share
  of the prompt (~8% on a B50 per upstream). Observed-vs-expected recorded as
  an observation, no verdict.

## 8. Disk-guard rule (host at 96% used, ~20G free at pre-reg time)

- .04 writes its own expert file under ~/.inferzero/zero/models/<version-dir>/
  (~10GB-class expected) + may add kernel cache (~131MB-class on .02).
- Ledger: df -h /home recorded before download, after unpack, and after EVERY
  run (raw/run-20261221/disk-ledger.txt).
- Guard: if projected free after the .04 expert-file write < 8G, remove the OLD
  .02 expert tree ~/.inferzero/zero/models/Qwen4-35B-A3B-UD-IQ2_XXS* (~9.8G) —
  it is REGENERABLE (the .02 numbers live in committed logs; the .02 INSTALL at
  ~/inferzero-bench-20261220/ stays untouched as provenance). Removal is
  documented with before/after df in the record. The .02 kernel cache
  (drv-26.40.40196.15) is NOT touched (shared driver cache; .04 may add to it).
- Pre-computation at pre-reg time: 20G free - ~10G expected .04 expert write =
  ~10G projected >= 8G floor -> removal NOT pre-authorized; decide on the live
  numbers at write time (the guard fires only if the write is larger than
  expected or the disk dropped).

## 9. Abort / anomaly rules

- A run that errors or hangs: capture verbatim (engine log tail, dmesg tail,
  GPU state via fuser on renderD128), record as anomaly, then decide per the
  rule below. A PARTIAL ladder with verbatim evidence IS a reportable outcome.
- Continuation rule: an anomaly in run 1 (cold setup phase) does NOT abort the
  lane — record, repair if safe, continue. An anomaly in runs 2-6: if the SAME
  run shape succeeds on retry within the window, the retry REPLACES (original
  kept verbatim as anomaly, never laundered); if a whole env cell is unreproducible,
  the ladder reports that cell as ANOMALY and continues with remaining cells.
- Hard aborts: GPU wedge class (D-state + frozen log + never-healthy several
  minutes) -> abort fail-fast, restore serving via the trap, report PARTIAL.
- zero-launcher.sh --check failure naming a missing runtime requirement ->
  BLOCKED per section 2 (no forcing).
- Timebox ~4h: if the ladder cannot complete inside it, land the partial record
  (pre-reg + whatever ran, verbatim) rather than rushing.

## 10. Reporting bars (measurement-quality; nothing gates a product decision)

- B1: all six runs executed in the exact env matrix order, each a fresh runz
  process, env verified per section 3 (runs 1/6 unset-checks captured).
- B2: every run's log carries the requested capture set (section 5); missing
  items recorded as "not printed by engine" with verbatim evidence.
- B3: cold/warm labels honest per section 4; run 1 never blended into the NT
  trend read; run 6 used as the warm baseline.
- B4: window class QUIET for the measurement window (or the deviation recorded
  verbatim — a MARGINAL window is reportable if stamped, not hidden).
- B5: serving end-state UP + /health ok + pidfile == live PID, downtime as-run.
- B6: disk ledger complete; any deletion documented with before/after df.
- B7: the #124 draft is ASCII-only, DRAFT-BEGIN/DRAFT-END markers, last line
  exactly '_Written with Hermes_', release pinned (tag URL + fc1d1a84), cites
  prior comment 7901109403 + issue #253 numbers (pp4096 precise warm 590.70
  median) as context, six-run table + requested lines in a <details> block,
  honest cold/warm labels, XHOST status line for our card, PCIe context =
  owner-resolved x2-electrical (cite #253 clarification comment 7903771978; NO
  in-guest lspci LnkSta claims).

## 11. Deliverables

- results/inferzero-xunpack-20261221/{PRE-REGISTRATION.md, README.md, raw/run-20261221/}
- docs/INFERZERO-XUNPACK-124-DRAFT.md (draft for #124; DRAFT markers; parent posts)
- PLAN.md OUTCOME appended AT EOF (lane-close commit, last).
- Commit sequence: pre-reg FIRST, work commits, lane-close LAST. Branch pushed
  to origin (Gitea); PR via Gitea API (base master). No self-merge.

## 12. AMENDMENTS (disclosed, appended as new commits — never silent edits)

### AMENDMENT-1 (2026-12-21, user directive "fold 1 into this window"; delivered
after pre-reg commit 3d2e0db at 17:11Z; directive self-stamps ~19:0xZ parent clock)

Scope extension: rizagp's issue #253 reply asks (comment
https://github.com/rizagp/inferzero/issues/253#issuecomment-7905426383,
2026-12-21T07:51:32Z — fetched verbatim, recorded in raw/run-20261221/). The
original 6-run ladder keeps its EXACT spec and PRIORITY (section 3). Additions
in priority order A > B > C > D; all run inside THIS lane's single window
(extended), serving down across it, downtime recorded honestly as-run.

- SCOPE A — 4K precise-vs-fast turns (his words: "A precise run before each
  fast run, in turn, would let the two be compared directly on your box").
  Two shapes, each as PRECISE->FAST turns, minimum 2 full turns (4 runs/shape,
  8 total; more only if window budget allows):
  - A1: precise `./runz M --bench-pp 4096 --n 256` (default mode: ARC_FN_PRECISE
    verified UNSET) then fast `ARC_FN_PRECISE=0 ./runz M --bench-pp 4096 --n 256`;
    order P,F,P,F.
  - A2: precise `./runz M --mtp --text-file tests/draft_prompt_code.txt --n 128`
    then fast with ARC_FN_PRECISE=0; order P,F,P,F. (cwd = engine dir; the kit
    file tests/draft_prompt_code.txt, 233 B, verified present in .04.)
  - Capture the same line set as the ladder (pp runs, tg, tg steps, weights
    read, experts:, cache lines) + wall + JIT class.
  - Known JIT class risk: first --mtp use on .04 may JIT MTP kernels (on .02 the
    first --mtp use was 299 s wall). Label, keep, never launder (section 4 rule).
- SCOPE B — the 32K block ON 2026.12.21.03 AS LITERALLY SPECCED (his commands
  were written at 07:51Z when .03 was latest; .04's XHOST-default-on would
  confound the precise-vs-fast comparison he wants). Engine:
  inferzero-2026.12.21.03-731bbce2-linux-x64.tar.gz (8,283,730 B, sha256
  2b6e2944351eba04d91f6896b0f96c29aa4e108f04cd71ea9dcfe97c0ee2b9d5, recorded in
  raw; unpacked + zero-launcher --check rc=0 before the window). His exact
  4-run order, fresh process each: `./runz M --bench-pp 32768 --n 128` /
  `ARC_FN_PRECISE=0 ./runz M --bench-pp 32768 --n 128` / precise again / fast
  again. HIS REQUIRED LINES (verbatim from his comment): "the three pp32768 run
  lines, tg128, tg steps, weights read, the experts: line and the expert cache
  line from the load (the cache may give up a little room to the longer
  context)".
  - DISK HIERARCHY (his block may need its own ~10GB expert-file write): .03 as
    specced -> if disk-impossible, .04 with a DISCLOSED deviation note (XHOST
    confound stated) -> if still impossible, defer the 32K block with verbatim
    evidence. Never fabricate.
  - Disk-guard EXTENSION: the section-8 .02-expert-tree removal (regenerable,
  documented with before/after df) is also authorized for the .03 write under
  the same condition (projected free after the write < 8G). The window script
  computes this live: before the first .03 run, if free < ~18.5G (10.5G write
  estimate + 8G floor) AND the old .02 tree (Qwen4-35B-A3B-UD-IQ2_XXS with the
  6b320f2f .experts file) still exists, remove it, log before/after df.
  - Observation duty: record whether .04 (ladder run 1) overwrote the .02
  expert file (same content-hash name) or wrote a new versioned file, and the
  same for .03 — the expert-tree ledger (find *.experts with sizes) is stamped
  before the ladder, after the ladder, and before the .03 runs.
- SCOPE C — optional llama.cpp same-depth (his words: "If llama.cpp can run the
  same depth on your box (llama-bench -p 32768 -n 128, or -d 32768 for
  generation after the prompt), that comparison would help too"). Tool: the
  STAMPED T1-synced bench ~/llama.cpp_mainline/build-sycl/bin/
  llama-bench (sha 33f71df6, runtime stamp cfba3269f — results/release-gate-
  t1sync-20261221/ record). Steps: (1) capture its --help verbatim; (2) record
  which flags map to his ask (-p 32768 -n 128 primary; if no -d flag exists,
  run the closest mapping and record the mapping verbatim); (3) serving-
  equivalent placement (-ngl 99 -ot per_layer_token_embd=CPU -fa on, mirroring
  the serving anchor) with -r bounded (2) for time; (4) if the f16-KV attempt
  OOMs at 32K depth on the 16G card, retry with -ctk q8_0 -ctv q8_0 (the
  serving config) and record verbatim what was needed — an OOM/adjustment story
  is itself reportable data. 1-3 runs, as-run (his optional ask, not a verdict
  cell).
- SCOPE D — `--faster-precise` (from #233; his comment says "merged into main
  today from #233, not in a release yet" — written 07:51Z, BEFORE the .04
  release at 16:22Z). PRE-REG-TIME OBSERVATION: the flag IS present in .04's
  `runz --help` (line: "--faster-precise Qwen4 precise mode keeps the int8 KV
  cache (opt-in; ignored in the fast mode, ARC_FN_PRECISE=0, with --attn-f32 or
  on other models)") — recorded in raw-setup/runz-help-full.txt. So: best-
  effort exercise is PERMITTED (no source build needed). Shape: the A1 precise
  shape + --faster-precise (compare vs plain precise + fast from Scope A).
  Best-effort, never mandatory: if window budget is short after A-C, skip and
  record "not exercised — window budget" in the draft (the flag-presence fact
  is recorded either way).
- SPLIT POLICY: one extended window preferred (serving down across it). If the
  running total would exceed ~2.5h (9000 s), split with a disclosed boundary
  (serve up between windows) — lane-call, recorded. Hard guards in the window
  script: a phase-boundary deadline check drops the tail phases (C, then D; B
  has its own check) and restores serving via the EXIT trap; per-run timeouts
  (cold/first-MTP/.03-first-use cells 1200-1500 s; warm cells 600 s) follow
  section 9's anomaly rules (a timeout = anomaly, verbatim capture, continue
  decision per section 9).
- DELIVERABLES update: TWO posting drafts — docs/INFERZERO-XUNPACK-124-DRAFT.md
  (the #124 ladder comment, answers comment 7918894520) AND
  docs/INFERZERO-253-FOLLOWUP-DRAFT.md (the #253 follow-up, answers comment
  7905426383). Each: own DRAFT-BEGIN/DRAFT-END block, ASCII-only, last line
  exactly '_Written with Hermes_', release/commit links pinned, requested
  line-sets in <details>, honest cold/warm labels, cross-referencing the other
  thread's results, header noting it is that thread's second comment. Child
  does NOT post / NOT merge / NOT censor.
- Everything in sections 1-11 stands unchanged (kernel-kit ban, clean-call
  redeploy + separate-ssh verify, serving UP end-state, record + PR,
  digit-exact discipline).
