# PRE-REGISTRATION — release-gate verification lane: the T1-synced shipping build (results/release-gate-t1sync-20261221)

Ceremony: these rules are committed BEFORE any measurement data arrives (the
batch-first / t1-sync / RELEASE-GATES §0 pre-registration discipline). Any rule
change AFTER data exists is a NEW commit citing the reason, never an edit of
this file.

Lane: results/release-gate-t1sync-20261221 — the release-gate verification lane
the user sequenced AFTER the t1-sync lane (decision of record 2026-12-20:
"Gate lane sequenced after the sync lane (GPU windows approved as part of it);
T2 deferred"). The sync lane completed + merged (ddc5f5b, PR #123). This lane
stamps the SHIPPING BUILD (engine stack cfba3269f, serving binaries switched
2026-12-20). Date convention: lane-start UTC date (2026-12-21), stated per the
dispatch. Host gpu-host (B50). T2 is DEFERRED — NOT run here.

## 0. Scope (the sync record's pre-reg §7 decision, inherited + honored)

The sync lane's PRE-REGISTRATION §7 recorded, pre-data, that this lane is a
serving-BUILD switch: Gate A (zero-config UNSET-arm census) + Gate B
(determinism sessions) were OUT OF SCOPE at switch time because "the full
ceremony belongs to the release-gate lane the user sequenced AFTER this one";
Gate C's §3 window discipline WAS instantiated there for the re-baseline. THIS
lane is that release-gate lane. Scope decision (pre-data, inherited):

- **Gate A + Gate B + Gate C ALL run here** (the full RELEASE-GATES.md §1-§4
  ceremony), against the switched build. The sync record + the switched build
  state (stack cfba3269f, stamps in the sync README §2) are this lane's INPUT.
- **T2 deferred** per the decision of record — not run, not cited as measured.
- **Serving STAYS DOWN** (standing user directive 2026-12-20, re-affirmed after
  the sync merge: "leave down - I don't need serving for a while"). Any gate
  that requires the server runs it inside a QUIET window per the 32-argv
  command (results/t1-sync-20261220/README.md §4 / the redeploy script
  ~/arc-infer-serving/redeploy-longctx-max-r2.sh — no invocation delta), then
  STOPS it. End state = server down, renderD128 clear, pidfile
  documented-stale (593719) or refreshed-then-left-down.
- **The release stamp** (docs/PACKAGING.md §7.1 schema) is produced for the
  SHIPPING BUILD with its `verification` field carrying the gate outcomes; a
  deferred gate is stamped DEFERRED with its reason, never laundered. The stamp
  is committed as results/release-gate-t1sync-20261221/release-stamp.txt +
  cited in the README. (PACKAGING.md §7.4's doc-time product-surface stamp is
  a separate artifact; this lane does not edit it.)

## 1. Lane-start state (verified pre-data, host ssh — 2026-12-21 ~05:49Z)

- Serving DOWN: `pgrep -x llama-server` clean (rc=1); renderD128 free (fuser
  rc=1); pidfile ~/arc-infer-serving/server-longctx-max.pid holds stale 593719
  (self-healing via the redeploy script's kill -0 check).
- Switched serving set (~/llama.cpp_mainline/build-sycl/bin): llama-server
  sha256 896774fd107f090e0aed7a2cca2a42c86757e92d9d9a5ccaca1672d6a6418774,
  llama-bench 33f71df65fe119e78d15636287cda97e09eeec1ceb65f41a29ffb54719938150,
  libggml-sycl.so af1ba343a14a9da8cbfc479cd544e5de8f37eb4b8d20e8fd11aaff06dae999aa
  — the T1-SYNCED build (sync README §2 stamps). Knob census: lib=8 /
  exe=0 GGML_SYCL_SPARSE_FA strings (the #90 LIB-side census class — an exe-only
  grep is the recorded false-negative).
- Engine worktree ~/llama-t1-sync branch t1-sync @ cfba3269f0cea14405044983b115c03d853418db;
  the 4 picks present in history (581c2aa59 / 865c4b7dd / 76efcc7fc / cfba3269f);
  CMakeCache GGML_SYCL_F16:BOOL=ON. PRESERVE — do not remove.
- Main engine checkout ~/llama.cpp_mainline branch gate-up-merge @ 3fa2d131d
  (the serving tree's checkout; untracked scratch fp16m_e2e_ab.sh + out.txt
  pre-existing, not lane-owned, untouched). Gates run against the SWITCHED
  build per RELEASE-GATES.md.
- Kept worktrees (PRESERVE): ~/llama-e2dd959de, ~/llama.cpp_stockpin,
  ~/arc-infer-fep2 + r5-src. Rollback snapshot
  ~/arc-infer-serving/rollback-t1sync-20261220/ (137 entries, 216M) PRESERVE.
- Host: kernel 7.0.0-48-generic, load 0.12 settling, disk 20G free (96% used),
  rebooted 2026-12-20 ~21:29Z + stable (sync lane verified kernel execution 3x
  preflight + full bench + smokes). Model
  ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf sha256
  514843cfeff9b3d621db01b91ede4607b8796b2a3ad84a22120914bbc1cfa295.

## 2. The measurement instruments (of record, not re-invented)

- **Gate A census instrument**: the #90-verified w4_master_flip_verify.sh
  machinery (probe/classify/sibling-check/wedge-guard/batch-client, sp=unset arm
  mode) — scripts/w4_master_flip_verify.sh + the #89 client
  ~/arc-infer-w4-adopt/sparse_fa_batch_client.py. Census runs on the LIB
  (libggml-sycl.so), never exe-only. arm_index position-based parse (the
  unquoted-sibling-column schema quirk — front fields arm..rc_client + trailing
  6 fields sha/fa_total/fa_ns1/fa_ns2/finite/nkvmax/overflow).
- **Gate B instrument**: scripts/eval_harness.py `determinism` subcommand
  (greedy repeated-run stability; temperature=0, seed=1234, cache_prompt=false
  per request, return_tokens:true — the request-body discipline of OPERATOR.md
  §1.2 / batch-first PRE-REG §6).
- **Gate C instrument**: the canonical w0 anchor + probe battery + per-arm
  stamps (RELEASE-GATES §3; the t1-sync w-driver.sh bench pattern).
- Probe battery (canonical): `/usr/bin/time -f "%e" bash -c "head -c 1G
  /dev/urandom | sha256sum >/dev/null"` (elapsed seconds).

## 3. Window definition + classes

- **Window** = one run of the lane's window driver (W-A / W-B / W-C — §6).
- **Bands**: QUIET <= 6.2s, MARGINAL <= 12s, else DEGRADED (non-numeric/empty
  reading = DEGRADED, never laundered).
- **Acquisition**: poll the probe at ~25-30s cadence until 2 CONSECUTIVE
  readings <= 6.2s with sibling clear. Deadline = window start + 12 min (the
  t1-sync pattern; the RELEASE-GATES §3.3 180-min ceiling is the outer bound).
  On deadline: PROCEED best-available with an HONEST class stamp.
- **Per-arm class stamps = CAMPAIGN TRUTH**: every arm carries 3 pre + 2 post
  probes; QUIET arm = all 5 <= 6.2s. Acquisition stamps (window_class.txt) are
  NOT campaign truth.
- **Trivial-kernel preflight** (real model, `-p 0 -n 8 -r 1`, cap 300s) at every
  window start, before the arms — the wedge-class guard (post-reboot host).
- **Sibling ps-check** bracket patterns per RELEASE-GATES §4.4 + the t1-sync
  w-driver.sh set ([l]lama-server [l]lama-bench [l]lama-cli [n]inja [c]make
  [q]uantize [i]matrix [k]nob_ab [f]ep2 [s]parse_fa [q]emu [w]ine [d]ocker +
  chunker-native + self-exclusion); sibling_active stamped per arm; elevated
  probes get three-way attribution. dockerd idle = boot service, NOT sibling.
- **n>=3 per verdict cell** with median/min/max/rel-sd reported.

## 4. Contamination rule (keep readings, never launder, pre-registered remedy)

Known class (the bisect + t1-sync records): first-use JIT compile of the new
kernel image at the first MoE prefill after a build/switch — rep-1 of a fresh
binary carries the compile; the driver caches it process-to-process. Absorber:
the W-A window's first server start + smoke completion absorbs the first MoE
prefill before the W-C rate window. Remedy if contamination shows on a rate
leg: a run with within-run rel-sd > 10% (the steady-set drift gate,
RELEASE-GATES §3.4) OR run-1 mean > 25% below the median of runs 2-3 =>
JIT-CONTAMINATED: readings KEPT (never laundered), ONE -b2 replacement set (3
more runs, same shape) executes and REPLACES the base set in the final verdict
(max 2 re-run sets per window); a standing violation => rc=3, honest stamp.

## 5. Gate criteria (the pass/fail table, per RELEASE-GATES.md §1.4/§2.3/§3/§4.2)

### Gate A — zero-config UNSET-arm verification (mechanism; window-independent)
| gate | formula |
|---|---|
| A0 preflight | rc_load=0 AND rc_client=0; probes QUIET-class |
| A1 zerocfg master | SPARSE_FA+T UNSET, np2@32k (ctx 65536), prompt 32736 tok, n_predict=16, DEBUG=1: census fa_total>0 AND fa_ns2>=100; sha recorded |
| A2 explicit on | SPARSE_FA=1 EXPLICIT, same geometry: rc 0/0 + census firing state equal + tokens_sha IDENTICAL to A1 (the zero-config == explicit-default identity) |
| A3 explicit off | SPARSE_FA=0 EXPLICIT: fa_total==0; sha recorded |
| A4 zerocfg off-class | FEP2/INT2/FP16M/GRAPH/PERSISTENT/MTP/ngram ALL UNSET, np1@8k short gen: every opt-in path SILENT/OFF-class (LIB-side census; no spec acceptance, no persistent-op emission, no INT2/FP16M kernel strings active) |
| A5 optin mtp | MTP explicit (--spec-type draft-mtp --spec-draft-n-max 2), np1@4k bounded: draft mechanism active (acceptance band 0.775-0.788 reference); REPORTED, not gated on rate |
| A6 optin ngram | ngram def-preset (--spec-default), np1@4k verbatim-echo code prompt: ngram acceptance class active; REPORTED, not gated on rate |
- FIRING-vs-VARIANT recorded per knob row (master=FIRING gate; T=VARIANT
  selector; MARGIN=tuning; DEBUG=diagnostic-only). Census class stamped
  FIRED/SILENT/REPORT-ONLY per census.

### Gate B — determinism (mechanism; per build state, per geometry class)
- **PASS** = all n sessions token-identical (full token stream equal across
  sessions) in the MTP-off cell, per build state, per geometry class, n>=3.
- **FAIL** = any cross-session divergence in the MTP-off cell at a bounded
  (non-knife-edge) geometry.
- MTP-on cell (if probed): best-effort, recorded with acceptance readings,
  never gated on token identity alone.
- Knife-edge caveat: the 140k-class greedy stream is knife-edge (RATE is the
  gate, sha recorded not gated); the bounded 64-token cells here are the
  deterministic class.
- Every session stamped with the tree/build state (stack.txt convention; the
  LIB sha stamped SEPARATELY — the lib/exe split-brain lesson).
- Cells (pre-registered): **B-cell-1** = 4k-class np1 bounded (ctx 4096, MTP-off,
  n_predict=64, repeats=3, seed=1234, cache_prompt=false), n=3 sessions.
  **B-cell-2** = the serving longctx geometry (286720 np1 q8_0, MTP-off, same
  battery), n=3 sessions (stretch — honest-close rc=2 with reason if the
  time-box bites; never-drop = B-cell-1).

### Gate C — same-day campaign anchor + window discipline (rate)
| gate | formula |
|---|---|
| C0 w0 floor | `llama-bench -ngl 99 -fa 1 -p 512 -n 128 -r 3` tg128 >= 40; w0 < 40 => REPORT-ONLY cap |
| C control gates | ctrl arm t/s >= 15 (GATE_TPS) AND steady-set (reps 2..N) drift <= 10% |
| C window classes | per-arm 3 pre + 2 post probes; QUIET <= 6.2s; zero band excursions for verdict-grade |
| C verdict | VERDICT-GRADE = QUIET per-arm stamps + w0 PASS + control gates PASS; MARGINAL/DEGRADED cap that leg REPORT-ONLY |
- **C1 re-anchor leg (never-drop)**: the anchor-shape arm (`-p 512 -n 128 -r 3`,
  pp512+tg128 cells) re-measured SAME-DAY on the switched build, n>=3
  invocations, verdict quantity = MEDIAN of the printed means, min/max/rel-sd
  reported. Cross-check (reported, not gated) vs the sync lane's committed
  medians (pp512 1056.07 / tg128 46.83) as the REFERENCE band — cross-day, the
  disagreement is recorded not averaged (the same-window rule §3.5).
- **C-smoke legs**: (a) the shipping serving geometry 32-argv smoke on the
  switched build (natural in every server-starting window) — never-drop;
  (b) the 4 frozen profiles' serving_config.py validate status (0 ERROR each,
  config-level) — never-drop; (c) stretch: bounded smoke of serve-product +
  serve-code argv on the switched build — drop from the top if the time-box
  bites, honest-close rc=2 with reason.
- Exit codes (house convention): 0 ran / 2 DEFERRED / 3 standing band violation
  / 4 device-suspect. A DEFER is a VALID stamped outcome.

## 6. The windows (as-run; each with its own acquisition + stamp inventory)

- **W-A** (Gate A): QUIET acquire -> preflight -> arms A0-A6 (7 server starts,
  32-argv / arm geometries) -> close (server down, renderD128 clear).
- **W-B** (Gate B): QUIET acquire -> B-cell-1 n=3 sessions + B-cell-2 n=3
  sessions (fresh server per session — the warm-map artifact control) -> close.
- **W-C** (Gate C): QUIET acquire -> w0 anchor -> C1 re-anchor leg (n>=3) ->
  close. The C-smoke legs ride W-A/W-B server starts + the config validate.
- Stamp inventory per window (RELEASE-GATES §4.3): stack.txt, arm_index.csv,
  per-arm server logs + gen JSONs, probes.log, sibling_stamps.log,
  window_class.txt, w0_value.txt + w0_gate.txt, census-*.txt, preflight logs.

## 7. The release stamp (the deliverable that stamps the shipping build)

PACKAGING.md §7.1 schema, LIVE-collected at release time (never pinned from
docs): date_utc / tree_pin (cfba3269f + the t1-sync branch) / patch_series (the
4 T1 picks with README provenance) / build_flags (the §4 recipe, F16=ON
verified) / bin_sha + bench_sha + lib_sha (16-hex prefix form) / model_sha256
(FULL) / kernel / cr / lz / compiler / acquisition_class (the window class of
any perf claim the release carries) / profiles (the 4 frozen + validate status)
/ verification (the Gate A/B/C outcomes — stamped only after they pass; a
deferred gate stamped DEFERRED with its reason). Committed as
release-stamp.txt + cited in the README.

## 8. Artifacts + commit/PR discipline

- Host: ~/upstream-reverify/release-gate/ (window trees w-a/w-b/w-c with the §6
  stamp inventory, the gate driver + logs, the stack stamp).
- Repo: results/release-gate-t1sync-20261221/ = PRE-REGISTRATION.md (this file
  — FIRST commit), README.md (gate verdicts + stamps + evidence map),
  release-stamp.txt, raw/run-20261221/ (host tree copies) + the docs/PLAN.md
  OUTCOME entry appended AT EOF (the OUTCOME-last-at-EOF discipline).
- Commit sequence on branch results/release-gate-t1sync-20261221: pre-reg
  FIRST, then work commits (stamps; W-A; W-B; W-C; stamp+verdict), lane-close
  LAST. Push to origin (Gitea http://gitea-host:3000, admin/arc-infer;
  Authorization header built as 'to'+'ken '+token split literals in python —
  never f-string-interpolated); PR via the Gitea API (base master). DO NOT
  self-merge. DO NOT run scripts/censor_public.sh. DO NOT push to the github
  remote. DO NOT touch the sync lane's record/branch (merged; branch deleted).
- Timebox ~6h from dispatch. Prefer several small ssh calls over one giant
  script; commit pre-reg + early stamps so progress survives failures. A gate
  that FAILS is still a landed record — report honestly, never paper over.