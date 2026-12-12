# sparse-fa-w4-adopt — VERIFY2: wedge-guarded re-run of the flipped GGML_SYCL_SPARSE_FA_T default

**Lane**: W4 adoption verification — RE-RUN (attempt 2). **Branch**:
`sparse-fa/w4-adopt-verify2` (base 4666dcb = master). Host gpu-host (B50
16 GB, KVM guest, xe driver).

**What this lane is**: behavior confirmation of the FLIPPED
`GGML_SYCL_SPARSE_FA_T` default (PR #84 flipped it OFF→ON ctx-conditionally;
committed `scripts/w4_adopt_verify.sh` + `scripts/sparse_fa_batch_client.py`).
Component proof = PR #82 (WI-2(c) verdict-grade +13.44%/+18.75% @32k batch,
C1/C2 8k neutral). This is a MECHANISM/window-independent confirmation — NOT a
rate re-measurement. Pre-registered plan + gate semantics:
`results/sparse-fa-w4-adopt/README.md` (ON MASTER) — this addendum MUST match
its gate/verdict semantics; it cites that plan and does not re-invent gates.

**Attempt-1 wedge (context)**: the FIRST verify attempt wedged the GPU at P0
(incident 2026-12-11 ~18:47Z; evidence preserved host-side at
`~/arc-infer-w4-adopt/verify-wedge-incident-1/`; device recovered via host
power cycle 20:11Z). The script was hardened with a WEDGE GUARD: D-state
server + frozen log + never-healthy ⇒ rc=2 ⇒ campaign abort rc=4 with a
`WEDGE-ABORT-<label>` marker. This re-run is the confirmation that the flipped
default behaves as #82 predicted.

## Pre-registered gate (verbatim from README.md — frozen before data)

> ADOPT-VERIFIED iff P0 rc=0 AND A1 ns2>=100 AND A2 fa_total==0 AND A3 ns2>=100
> AND sha(A4)==sha(A5) AND sha(A7)==sha(A8) AND A7 fires. A6 match/mismatch
> both RECORDED (noisy-gate caveat, #82 WI-3 precedent). Any hard-gate failure
> → record honestly, no laundering.

## Arms (pre-registered; T env "default" = GGML_SYCL_SPARSE_FA_T UNSET)

| arm | np | -c | prompt | n_pred | SPARSE_FA | T env | purpose / gate |
|---|---|---|---|---|---|---|---|
| P0 | 1 | 8192 | 512 | 8 | 1 | default | device preflight: rc=0 + completion |
| A1 | 2 | 65536 | 32736 | 16 | 1 | default | 32k firing census: ns2>=100 (0 = flip not effective = FAIL) |
| A2 | 2 | 4096 | 2016 | 16 | 1 | default | 2k INERT: fa_total==0 (any line = investigate) |
| A3 | 2 | 16384 | 8160 | 16 | 1 | default | 8k mechanism: fires (ns2>=100) |
| A4 | 2 | 16384 | 8160 | 64 | 1 | default | determinism identity s1 (tokens_sha) |
| A5 | 2 | 16384 | 8160 | 64 | 1 | default | determinism identity s2: sha(A5)==sha(A4) REQUIRED |
| A6 | 2 | 16384 | 8160 | 64 | 1 | 0 (explicit) | on-vs-off match rate (RECORDED, never auto-fail) |
| A7 | 1 | 8192 | 8160 | 16 | 1 | default | ns=1 compat: ns1>0 + rc=0 + tokens non-empty |
| A8 | 1 | 8192 | 8160 | 16 | 1 | 0 (explicit) | ns=1 T-independence: sha(A8)==sha(A7) REQUIRED |

## Launch (record stub — grows)

- **Launched 2026-12-12T03:50:12Z** (detached, setsid nohup, ssh timeout-25-wrapped;
  launch ssh rc=124 = expected session-timeout, job detached verified in a
  separate ssh call: script PID 241653, setsid chain to ppid 1). Host-dispatch
  command recorded in the watchdog action log 21:50Z tick.
- Stack stamp (host `$OUT/stack.txt`): tree b2f3b8b0d (dirty=3 = the kept W4/
  optime working patches), server_sha ee3cc12620d96091 (= the #82 W4 build),
  bench_sha 52d955d26c0418cd, port 8205.
- Pre-flight re-verified by this lane 2026-12-12T03:49Z: host script
  `w4_adopt_verify.sh` md5 `3eefaf313017eec85d0967f2a7bbc1f4` (byte-identical
  to master), client md5 `3738aaeb4f1e0fccd496ea67641eb00c`, OUT default
  `$HOME/arc-infer-w4-adopt/verify` ABSENT (fresh), load 0.19, zero lane
  processes, device 0000:01:00.0 bound, df free.
- Progress anchors: `~/arc-infer-w4-adopt/adopt_verify2.log` +
  `$OUT/progress.log` (flushed per-arm lines) + `$OUT/adopt_index.csv` +
  `$OUT/<label>/` per-arm evidence. rc markers: `adopt_verify.done` /
  `WEDGE-ABORT-<label>` in OUT.

## Results — COMPLETE (campaign 03:50:12–04:00:56Z, 10 min 44 s, rc=0, `adopt_verify.done`)

### Per-arm table (all 9 arms rc_load=0 rc_client=0; probes = sha256-1GB, s)

| arm | started (UTC) | config | census fa_total/ns1/ns2 | probes pre/post | tokens_sha (slot0) | gate vs pre-registered | verdict |
|---|---|---|---|---|---|---|---|
| P0 | 03:50:12 | np1 -c8192 p512 n8 T=default | 0/0/0 (512-tok prompt below floor — n/a) | 5.29/5.31 QUIET | 68d335bb90f8120d | rc=0 + completion | **PASS** |
| A1 32k census | 03:51:51 | np2 -c65536 p32736 n16 T=default | **300/0/150** | 5.24/5.36 QUIET | 4f1439e9a8220728 | ns2>=100 | **PASS** (ns2=150 = the ~150 WI-2(a) pattern: ~15 concurrent steps x 10 QSA layers) |
| A2 2k census | 03:54:06 | np2 -c4096 p2016 n16 T=default | **0/0/0** | 5.34/5.38 QUIET | 4f1439e9a8220728 | fa_total==0 | **PASS** (2k INERT — engagement floor rejects, confirmed) |
| A3 8k census | 03:54:53 | np2 -c16384 p8160 n16 T=default | **190/0/150** | 5.53/5.30 QUIET | 4f1439e9a8220728 | ns2>=100 | **PASS** (8k fires at mechanism level; E2E neutrality cited from #82 C1 -3.07%/C2 -0.74%, not re-measured) |
| A4 det-on1 | 03:55:56 | np2 -c16384 p8160 n64 T=default | 670/0/630 | 5.25/5.28 QUIET | deeed9481c86d0ea | — (s1) | **PASS** (completed; sha captured) |
| A5 det-on2 | 03:56:59 | np2 -c16384 p8160 n64 T=default | 670/0/630 | 5.29/5.36 QUIET | deeed9481c86d0ea | sha==A4 | **PASS** (IDENTITY — determinism preserved, WI-3 pattern n>=2 per build state) |
| A6 det-off | 03:58:05 | np2 -c16384 p8160 n64 **T=0** | 40/0/**0** | 5.37/5.33 QUIET | deeed9481c86d0ea | recorded (noisy-gate caveat) | **MATCH** — sha(A6)==sha(A4)==sha(A5): on-vs-off 100% token match at this geometry (reproduces #82 WI-3's 100%); ns2=0 vs 630 proves the T override silences the W4 path |
| A7 ns1-on | 03:59:10 | np1 -c8192 p8160 n16 T=default | **150**/0*/0 | 5.55/5.38 QUIET | 4f1439e9a8220728 | ns=1-format lines > 0 + rc=0 + tokens non-empty | **PASS** (solo-tail path fires — 150 lines in the ns=1/T=1 format, 15 steps x 10 layers; predicted_n=16; see format-artifact note) |
| A8 ns1-off | 04:00:03 | np1 -c8192 p8160 n16 **T=0** | **150**/0*/0 | 5.33/5.34 QUIET | 4f1439e9a8220728 | sha==A7 | **PASS** (IDENTITY + identical census behavior: the ns=1 path NEVER reads the T knob — structural backward-compat made empirical) |

### Gate evaluation (pre-registered rule, README.md §Verification plan — cited, not re-invented)

> ADOPT-VERIFIED iff P0 rc=0 AND A1 ns2>=100 AND A2 fa_total==0 AND A3 ns2>=100
> AND sha(A4)==sha(A5) AND sha(A7)==sha(A8) AND A7 fires.

| gate | expected | measured | result |
|---|---|---|---|
| P0 rc=0 | rc_load=0 + rc_client=0 | 0/0 + completion sha | **PASS** |
| A1 ns2>=100 | fires at 32k T>1 | ns2=150 | **PASS** |
| A2 fa_total==0 | inert at 2k | 0 | **PASS** |
| A3 ns2>=100 | 8k mechanism fires | ns2=150 | **PASS** |
| sha(A4)==sha(A5) | identity | deeed9481c86d0ea == deeed9481c86d0ea | **PASS** |
| sha(A7)==sha(A8) | T-independence | 4f1439e9a8220728 == 4f1439e9a8220728 | **PASS** |
| A7 fires | solo-tail path alive | 150 ns=1-format census lines | **PASS** (see artifact note) |

**7/7 hard gates PASS → ADOPT-VERIFIED.** A6 match recorded (both outcomes
pre-registered as record-only; this run measured MATCH).

### Census-format classification (source-verified — load-bearing for A7)

Host tree `ggml/src/ggml-sycl/fattn-sparse.cpp` has exactly TWO [FA-SPARSE]
fprintf sites:
- **:556** — the W4 MULTI-STREAM census line: `... n_kv_g=%lld ns=%lld
  finite=[%s]` (carries `ns=` + per-stream finite lists). Source comment at
  :553-555: "the ns=1 [FA-SPARSE] format above is UNCHANGED; the multi-stream
  line carries ns= + the per-stream finite lists (the firing-census
  instrument)".
- **:663** — the ORIGINAL ns=1/T=1 single-query line: `... finite=%d`
  (scalar, NO ns= field) — this IS "the ns=1 [FA-SPARSE] format".

So every census line in A7/A8 (150/arm, all scalar-format) is a firing of the
ns=1/T=1 solo-tail path — the path #82's census called the solo-tail T=1
step path. A7's gate intent ("ns=1 [FA-SPARSE] lines > 0 — solo-tail path
unchanged") is satisfied: 150 > 0, all in the ns=1 format, decode-phase
(150 = 15 steps x 10 QSA layers = the exact 16-token generation step pattern
seen in A1/A3's ns2 census; lines sit after the last prefill progress print
in file order), rc=0, predicted_n=16 non-empty.

**Instrument artifact (recorded, first observed here):** the script's
`fa_ns1` CSV column counts the substring 'ns=1' — which only ever matches the
W4 multi-stream format (e.g. hypothetical 'ns=1' in an ns= line), NEVER the
ns=1/T=1 scalar format (which carries no ns= field). Hence fa_ns1=0 on every
arm INCLUDING the arms where the ns=1 path demonstrably fired (A7/A8). The
#82-era np1 control counted fa_total lines (310), not an ns= substring — the
column undercounts by construction. Honest reading: use fa_total + format
classification for ns=1-path questions; the ns= substring count is valid only
for the ns>1 (W4) census. The gate was evaluated on the pre-registered
INTENT (ns=1-format lines > 0), with this artifact documented rather than
laundered into a silent pass.

**Phase-attribution honesty note (scalar lines in np=2 arms):** A3/A4/A5/A6
each show exactly 40 scalar-format lines (generation-length-independent —
constant across n_predict 16 vs 64), and A1 (32k prompt) shows 150. Two
readings are consistent with the logs: (a) prefill-chunk firings scaling with
prompt length (40 @ 8k prompt, 150 @ 32k — proportional), or (b) slot-release
solo-tail firings (#82's "fires only in solo-tail T=1 steps after slot
release"). Log line order cannot fully separate them (census = stderr
unbuffered, I-lines = stdout block-buffered; cross-stream order is not
chronologically reliable). Neither reading affects any gate (the ns2 census
and the sha gates are format/phase-independent); A7's np=1 arm is decode-
phase by the count-pattern fit above. Recorded as instrument observation, not
verdict material.

### Observations (recorded, not gate-bearing)

- **The wedge did NOT recur**: P0 rc=0/0 with probes 5.29/5.31s; the WEDGE
  GUARD never fired; all 9 arms completed in 10m44s. Attempt-1's failure mode
  (first GPU workload after long idle + heavy CPU contention) is absent —
  this run started on an idle board (load 0.19, zero lane processes).
- **The flipped default is live — functional A/B, stronger than the env-line
  capture**: A1/A3/A4/A5 with T env UNSET fire the ns>1 W4 path (ns2=150/150/
  630/630); A6/A8 with T=0 EXPLICIT silence the ns>1 path (ns2=0/0) while the
  ns=1 path fires identically (A8==A7). Default-unset→fires + explicit-0→
  silent = the flipped default (1) is in the binary and the override still
  works, in BOTH directions.
- **Env-line capture MISSED (honest record)**: the README anticipated server
  init env lines (`GGML_SYCL_SPARSE_FA_T: 1`) as direct evidence; the script's
  envlines column is EMPTY on all 9 arms — this build does not emit knob env
  lines at verbosity 3 (server ran without -lv 4; loose grep over P0/A6
  server.log finds no such lines). The functional A/B above replaces it; a
  future instrument run wanting the literal echo should pass -lv 4 or read
  /proc/<pid>/environ.
- **A1 and A2 share tokens_sha (4f1439e9a8220728) — prompt-builder artifact,
  not a bug**: both prompts truncate at the same repetition phase of
  BASE_TEXT (verified: last 2 KB byte-identical, sha 950563a60ff8a240 both,
  ending "...instead of streaming the whole cache."), so the arms share prompt
  tails and greedy temp-0 decoding yields identical 16-token continuations
  despite the 32k-vs-2k context difference. A3/A7/A8 also share this sha
  (same 8k-prompt tail phase, 16-token generation) — consistent. Within-arm
  slot0==slot1 sha holds on EVERY multi-slot arm (batch-slot determinism).
- **Sibling stamps = the lane's own process tree, no external siblings**:
  every arm's sibling column shows the script's setsid wrapper PID (241652)
  plus one varying PID = the arm's own python client (matches the [s]parse_fa
  pattern via the client's path). The script's sibling_check excludes $$ and
  recorded server PIDs but not the wrapper parent or client children — the
  stamps are the script's own output, interpreted here honestly: zero
  EXTERNAL lane processes on any arm (independently confirmed by the
  dispatcher's 03:48Z pre-flight + this lane's 03:49Z ps sweep).
- **adopt_index.csv has two unquoted-comma fields** (sibling lists,
  finite_uniq arrays) — naive `cut -d,` parsing misaligns columns; parse with
  care (python csv + known structure) or read progress.log instead. Script
  artifact, recorded for future readers.
- Probes 5.24-5.55s across ALL 18 readings = QUIET class throughout (the
  mechanism checks are window-independent regardless — stamped honestly).
- Client-side concurrency data corroborates the census: A4 client stdout
  shows concurrency_ratio 1.971 / agg_tps 26.6 (both slots decoding
  concurrently = the ns=2 aggregated shape the W4 path serves).

## Confirmation verdict

**ADOPT-VERIFIED — 7/7 hard gates PASS. The flipped GGML_SYCL_SPARSE_FA_T
default behaves exactly as #82 predicted:**

- **Census fires at T>1/32k** (A1 ns2=150 >= 100; A3 8k mechanism ns2=150) —
  the W4 multi-stream selection+gather path is live under the flipped default
  with the T env UNSET, reproducing the #82 WI-2(a) firing pattern.
- **Inert at 2k** (A2 fa_total=0) — the engagement floor keeps the path
  inactive below ~5120 KV cells/stream: zero behavior change short-ctx, as
  designed (ctx-conditional by construction).
- **Determinism preserved** (sha(A4)==sha(A5)=deeed9481c86d0ea; within-arm
  slot0==slot1 on every multi-slot arm) — the sparse selection+gather path is
  token-identical to repetition, WI-3 pattern n>=2.
- **On-vs-off consistent** (A6: sha(A6)==sha(A4/A5) — 100% token match at
  8k/n64/np2, reproducing #82 WI-3's 100% finding; the T=0 override silences
  the ns>1 path: ns2=0 vs 630). Recorded per the noisy-gate caveat — this
  run measured MATCH.
- **ns=1 backward-compat + T-knob independence** (A7: solo-tail path fires —
  150 ns=1-format lines, rc=0, tokens non-empty; A8: sha(A8)==sha(A7) AND
  identical census behavior under explicit T=0 — the ns=1 gate never reads
  the T knob, made empirical).
- **No wedge recurrence** — the hardened script's WEDGE GUARD never fired;
  the campaign completed in 10m44s on an idle board (attempt-1's trigger
  context — first GPU workload after long idle under heavy CPU contention —
  was absent).

**Adoption note**: the #84 ctx-conditional flip (default OFF→ON) is
behavior-confirmed for shipping. The +13.44%/+18.75% @32k batch wins remain
#82's verdict-grade measurement (this lane is mechanism confirmation, not a
rate re-measurement, per the pre-registered scope). The master
`GGML_SYCL_SPARSE_FA` enable stays the serving-layer opt-in exactly as #84
scoped it (out of scope, recorded in README.md §The flip).

**Instrument follow-ups (non-blocking, for a future script revision)**:
(1) the fa_ns1 column's 'ns=1' substring count cannot see the ns=1/T=1 scalar
format — count by format classification instead; (2) env-line capture needs
-lv 4 (or /proc/environ) — the verbosity-3 build emits no knob lines;
(3) quote the sibling/finite_uniq CSV fields; (4) exclude the wrapper parent
+ client children from sibling_check's self-exclusion.

## Evidence hop — COMPLETE

Full OUT tree copied host→repo (ADD-only; the pre-existing `raw/` contents —
`wedge-dmesg.txt` from the attempt-1 incident — untouched):

- `raw/verify2/` = 90 files / 2.3 MB: `stack.txt` (host/tree/binary stamp),
  `progress.log` (flushed per-arm lines), `adopt_index.csv` (per-arm index),
  `adopt_verify.done` (completion marker), `adopt_verify2.log` (launcher
  stdout mirror), and 9 arm dirs each with `server.log`, `prompt.txt`,
  `<label>_summary.json` + per-slot JSONs, `client_stdout.json`,
  `client_stderr.txt`, `last.pid`, and `fa_sample.txt` (census samples).
- Integrity: 90/90 files, progress.log tail = "W4-adopt verification
  COMPLETE" 04:00:56Z, adopt_index.csv = 10 lines (header + 9 arms),
  `raw/wedge-dmesg.txt` intact.