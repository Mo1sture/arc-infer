# W4 master-enable flip — GGML_SYCL_SPARSE_FA default OFF→ON (zero-config default-on)

Record: `results/sparse-fa-w4-master-flip/` (this directory)
Branch/PR: `sparse-fa/w4-master-flip` → PR #FILL
Date: 2026-12-12 07:59-08:09Z (parent session, post-milestone-boundary steering turn)

## 1. Decision + ratification (user, clarify form)

- **Steering decision**: next phase after the 2026-12-12 milestone boundary =
  **OPTION 1 — W4 EXTENSION lane** (64k-140k batch + np8+/higher-concurrency
  stacking). Milestone-state options 2-5 not selected this turn (host-side
  tuning remains the user's standing KVM-host lever; quality-axis extra tiers,
  optime discovery rows, architectural rethink remain optional/open).
- **Ratify**: **YES — flip the `GGML_SYCL_SPARSE_FA` master enable to
  default-on** (2 sites, 1-line-class change; zero-config default-on).
  Pending since #84/#89 ("the W4 master-enable 1-line flip" — residual opt-in
  dependency surfaced at the #84 adoption decision).
- Basis: #82 verdict-grade speedup (+13.44%/+18.75% @32k batch cells);
  #89 ADOPT-VERIFIED 7/7 hard gates (on-vs-off 100% token match, determinism
  identity A4==A5==A6, T-independence, ns=1 compat, 18/18 probes QUIET);
  #84 T-knob flip precedent. The exit anchor (user interview #83) includes the
  W4 batch wins — with the master unflipped the win only shipped where serving
  explicitly enabled it; zero-config default-on makes the anchor ship.

## 2. Eligibility-gate chain trace (pre-landing, per adoption governance)

Rule applied: "Default-flip adoptions must trace the COMPLETE eligibility-gate
chain in source before landing — record which knob gates FIRING vs which
selects the VARIANT, and surface any residual opt-in dependency."

Live tree: `~/llama.cpp_mainline`, HEAD `b2f3b8b0d` (branch
`fep2-codebook-dot`); the W4 implementation + the #84 T-flip are an
uncommitted working-tree stack on that base (the established convention —
provenance stamps cite tree+stack, cf. #89 stack.txt).

Chain (all citations re-verified on the live tree 2026-12-12):

- Caller: `ggml/src/ggml-sycl/fattn.cpp:324` → `ggml_sycl_flash_attn_ext_sparse()`
  (`fattn-sparse.cpp:469`).
- Gate: `fattn-sparse.cpp:472` — `if (!sparse_fa_enabled() || !sparse_fa_applicable(dst, n_kv_g, ns)) return false;`
- `sparse_fa_enabled()` (`fattn-sparse.cpp:17-19`) returns
  `g_ggml_sycl_enable_sparse_fa` **ONLY** — the master knob, nothing else.
- Knob sites (`ggml/src/ggml-sycl/ggml-sycl.cpp`): master static-init `:163`
  + env-fallback `:502` (both flipped 0→1 by this PR); T-knob `:165`/`:504`
  already =1 (#84); `MARGIN` `:166`/`:505` = 256 (tuning parameter);
  `DEBUG` `:164`/`:503` = 0 (DIAGNOSTIC-ONLY — its two uses, `:529`/`:651`,
  are log-emission guards, never eligibility gates).
- Full census of `ggml_sycl_get_env("GGML_SYCL_SPARSE*")` = exactly the 4 knobs
  above → **NO third default-off knob gates the path**. The shape/physics
  gates (`sparse_fa_applicable`: T-gate `:214`, stream-gate `:218-220`,
  MIN_RATIO/MARGIN) are not knobs and are unchanged by this flip.

FIRING gate = master (`GGML_SYCL_SPARSE_FA`); VARIANT selector = T-knob
(`GGML_SYCL_SPARSE_FA_T`, default ON since #84). After this flip both defaults
are ON → zero-config serving fires the sparse path at eligible shapes.

## 3. The flip (delta: `evidence/master_flip.delta.diff`)

Two lines in `ggml/src/ggml-sycl/ggml-sycl.cpp`:

1. `:163` static-init: `int g_ggml_sycl_enable_sparse_fa = 0;` → `= 1;` (+ adoption comment)
2. `:502` env-fallback: `ggml_sycl_get_env("GGML_SYCL_SPARSE_FA", 0)` → `..., 1)`

Pre-flip snapshots of BOTH source files preserved at host
`~/arc-infer-w4-master-flip/pre-master-flip/` (rollback recipe: restore the
snapshot + rebuild). Flip applied 07:59:42Z (FLIP_RC=0); delta diff cut against
the snapshot (DIFF_RC=1 = differences present, expected).

## 4. Build (incremental, recipe = w4_adopt_build.sh lineage)

- Command: `TMPDIR=$HOME/build-tmp cmake --build build-sycl -j3 --target llama-server llama-bench`
- 07:59:42Z → 08:01:14Z (92s, ccache warm); BUILD_RC=0 (`evidence/build.log`)
- Pre-build shas (`evidence/pre_build_shas.txt`): server
  `ee3cc12620d96091a6041603b1b385daa3285bb2892f677827f5d896160da497`, bench
  `52d955d26c0418cd72d385ff16eafb62f33cf7d8b3086ec0554bae140ffb6dfa`, lib
  `dcaecbeed63b036126d729d6cfaa1093be0ec58fff21c3c7740311b8c4a3091b` (= the
  #84 relink — cross-checked against the watchdog action-log 2026-12-11 20:10Z entry)
- Post-build (`evidence/post_build_shas.txt`): server + bench shas UNCHANGED
  (shared-lib pattern — "when a source flip lands in libggml-sycl.so, the exe
  sha is UNCHANGED by design"; track the lib sha separately), lib
  `f38354fdd13ecff1f9e14172cc1daf2ebd356c8bfb5a56c39abd0136e45ecb4e` (the flip)
- Knob-string census (`evidence/knob_census.txt`): **exe=0, lib=8** — the
  recorded false-negative class materialized exactly as documented (an exe-only
  grep would have read 0); the LIB census is authoritative (8 = the 4 knob
  names + 4 log-format strings).

## 5. Zero-config behavior verification (`scripts/w4_master_flip_verify.sh`)

Mechanism checks only (window-independent) — NOT a rate re-measurement.
Instrument = the #89-verified `w4_adopt_verify.sh` machinery (probe/classify/
sibling-check/wedge-guard/batch-client), extended with an `sp=unset` arm mode
(#89's `start_server` always passed the master explicitly, so zero-config was
never the tested state). GGML_SYCL_FEP2=0 pinned (F-EP2 default-off parity).
Port 8206; model part-1 sha `514843cfeff9b3d6`; run 08:02:17-08:07:36Z.

| arm | config | gate | result |
|-----|--------|------|--------|
| P0_preflight | master unset, T unset, DEBUG=1, np1@8k, 512-token prompt, n_predict=8 | rc_load=0 rc_client=0 (device health) | **PASS** rc 0/0, probes 5.58/5.37 QUIET/QUIET |
| Z1_zerocfg32k | **master UNSET, T unset**, DEBUG=1, np2@32k (ctx 65536, prompt 32736 tok, n_predict=16) | fa_total>0 AND fa_ns2>=100 | **PASS** fa_total=300, **fa_ns2=150** (= #89 A1 observed value exactly), fa_ns1=0, rc 0/0, probes 6.06/5.34 QUIET/QUIET, sha=4f1439e9a8220728, census finite=[2048-2051] n_kv_max=2051 overflow=0 |
| Z2_off32k | master=0 EXPLICIT, T default, DEBUG=1, np2@32k | fa_total==0 | **PASS** fa_total=0, rc 0/0, probes 5.27/5.46 QUIET/QUIET, sha=4f1439e9a8220728 (IDENTICAL to Z1 = on-vs-off token match, mirrors #89 A6) |

`evidence/verify/gates.txt`: **ALL PASS**. Evidence tree: `evidence/verify/`
(stack.txt, progress.log, adopt_index.csv, per-arm server.log + census samples +
client summaries; prompt.txt files are the generated inputs — regenerable via
build_prompt parameters, kept for completeness).

### 5.1 Gate-evaluation incident + fix (honest record)

The run's embedded gate parser crashed (IndexError: missing argv — the
heredoc invocation forgot the CSV path). The ARMS + CSV were complete and
unaffected; the gates were re-evaluated from the same CSV at 08:09:13Z via the
standalone `evidence/gate_eval_w4_master_flip.py` (position-based parser) →
ALL PASS; the `master_flip_verify.FAIL` marker (crash artifact, not a gate
fail) was removed and the `.done` marker set. The script shipped in `scripts/`
carries BOTH fixes: (a) argv passed to the embedded evaluator, (b) position-based
CSV parsing — the #89-recorded schema quirk RECURRED (the instrument's sibling
column is unquoted and comma-joined, giving header+1 fields; a DictReader parse
shifts every field after sibling — `fa_total` read the sha column). The
position-based parse uses the stable front fields (arm..rc_client) and the
stable trailing 6 fields (sha/fa_total/fa_ns1/fa_ns2/finite/nkvmax/overflow).

### 5.2 Stamp attributions (honest record)

- `sibling` column values (e.g. 250195/252606/253029/253888) = the lane's OWN
  driver-tree pids (launch wrapper + transient server/probe children — the
  [w]4_ pattern matches the script name itself); NO external siblings existed
  (host idle, load 0.12 at dispatch; every probe QUIET 5.27-6.06 corroborates).
- `tokens_sha` values: Z1==Z2 (on-vs-off consistency, the #89-A6 pattern) and
  equal to the #89 A7/A8 recorded value; sha semantics were not re-derived in
  this lane — the census counts + rc columns are the discriminating evidence
  for the gates above.

## 6. Provenance / stack stamp

- Tree: `~/llama.cpp_mainline` HEAD `b2f3b8b0d`, branch `fep2-codebook-dot`,
  dirty stack = W4 implementation + #84 T-flip + THIS master-flip
  (evidence/tree_head.txt; the flip folds into the `M ggml-sycl.cpp` state).
- Binaries: server `ee3cc12620d96091` / bench `52d955d26c0418` (unchanged by
  design) / lib `f38354fdd13ecff1` (flipped) — full shas in §4.
- Model: `Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` sha `514843cfeff9b3d6`.
- Timeline (evidence/driver.log): 07:59:42Z flip+diff → 08:01:14Z build rc=0 →
  08:02:17-08:07:36Z arms → 08:09:13Z gate re-eval ALL PASS.
- Host working dir: `~/arc-infer-w4-master-flip/` (scripts, pre-master-flip/
  snapshots, build/verify logs, gate evaluator) — retained as the lane's
  evidence tree; the repo `evidence/` is the curated copy.

## 7. Notes + supersession

- Supersedes #84's "master stays a serving-layer opt-in" decision scope: the
  residual opt-in dependency surfaced at #84 is now resolved by user ratify —
  zero-config default-on IS the shipping state.
- Extension-lane interaction: the W4-extension lane's treat arms = zero-config
  (both defaults ON); control arms set `GGML_SYCL_SPARSE_FA=0` explicitly.
- This flip changes NO rates and adds no rate claims: the speed numbers remain
  #82's verdict-grade measurement; this record is the configuration-scope
  adoption (zero-config reachability) + its mechanism proof. The flipped build
  (`build-sycl` @ lib f38354fdd13ecff1) is the measurement base for the
  extension lane.
