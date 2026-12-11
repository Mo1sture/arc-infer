# sparse-fa-w4-adopt — W4 sparse FA adoption: flip GGML_SYCL_SPARSE_FA_T default OFF→ON (ctx-conditional ON)

**Lane**: W4 adoption (flip + rebuild + behavior verification). **Branch**:
`sparse-fa/w4-adopt` (base e39c8be = master). Host gpu-host (B50 16 GB,
KVM guest, xe driver).

**Decision of record**: docs/PLAN.md decision log, 2026-12-11 (14:5xZ) USER
INTERVIEW item (1) — "W4 ADOPTION: ctx-conditional ON — flip the
GGML_SYCL_SPARSE_FA_T default to ON; the kernel's own 5120-cell engagement
floor keeps it inert below (a pure win at 32k+ batch, no downside short-ctx —
the #82 verdict-grade result)". Component proof: results/sparse-fa-w4-impl/
(PR #82, merged 804d660 — WI-2(c) verdict-grade E2E POSITIVE: C3 +13.44% /
C4 +18.75% @32k np2/np4, C1/C2 8k NEUTRAL, all 13 arms QUIET, determinism
4/4, NO F-EP2 inversion).

**Scope discipline (from the dispatch brief)**: this lane is a CORRECTNESS
confirmation of the flipped default, NOT a rate re-measurement — the +13-18%
win is already measured (#82 WI-2(c) verdict-grade). The checks below are
mechanism checks (window-independent); no verdict-grade quiet window is
required or claimed. The imatrix CPU lane co-runs on the host throughout
(PID-stamped per arm; sibling_active stamped everywhere).

## The flip (source change)

Knob of record (added by the W4-impl lane, results/sparse-fa-w4-impl/patch/
w4_ggml_sycl_knob.diff): `GGML_SYCL_SPARSE_FA_T` gates the W4 multi-stream
(ns>1) sparse-FA path in `fattn-sparse.cpp` (`sparse_fa_applicable` ns>1
branch calls `sparse_fa_t()`; the ns=1 branch NEVER reads the knob — the
backward-compat contract). Default shipped OFF (WI-4 adoption hold).

- File: host tree `~/llama.cpp_mainline/ggml/src/ggml-sycl/ggml-sycl.cpp`
  (branch fep2-codebook-dot @ b2f3b8b0d + working-tree W4/optime patches —
  the W4 lane's application pattern, kept).
- Change: `g_ggml_sycl_sparse_fa_t` default 0→1 in BOTH default-encoding
  sites (static initializer line ~165 + `ggml_sycl_get_env` fallback line
  ~504 — one logical change, two lines), comment updated; cosmetic extern
  comment in fattn-sparse.cpp:15. Diff: `flip.diff` (this dir).
- NOT flipped (out of scope, recorded): the master `GGML_SYCL_SPARSE_FA`
  enable (default 0) stays the serving-layer opt-in exactly as before — the
  user decision scoped the flip to the T knob; the T flip makes the W4
  path ctx-conditionally available under the existing sparse-FA enable.
- Why ctx-conditional by construction: the engagement floor
  (`fattn-sparse.cpp:454-461`: `n_kv_g * SPARSE_FA_MIN_RATIO > K->ne[1] →
  reject`, MIN_RATIO=2, n_kv_g = PAD(n_sel+margin)) rejects below ~5120
  per-stream KV cells (W1: "2k is correctly inert"; W1 ladder: fires at
  8k/32k/140k). 32k+ batch → fires (+13-18% measured); short ctx → dense
  fallback, zero behavior change.

## Build

Incremental rebuild of `build-sycl` (tree carries optime-noop + W4 patches;
the flip touches ggml-sycl.cpp only): `cmake --build build-sycl -j3 --target
llama-server llama-bench`, detached + timeout-wrapped, TMPDIR=~/build-tmp,
setvars wrapped in set +u/-u. Pre-flip binary state: server ee3cc12620d96091
(= the #82 W4 build, mtime 2026-12-11 09:04Z). Post-flip sha: TBD (grows).

**Flip applied 2026-12-11T18:3xZ** (host tree, verified post-edit):
ggml-sycl.cpp:165 `int g_ggml_sycl_sparse_fa_t = 1;` (was `= 0;`) +
:504 `ggml_sycl_get_env("GGML_SYCL_SPARSE_FA_T", 1)` (was `0`) — both
default-encoding sites flipped (one logical change); fattn-sparse.cpp:15
extern comment updated (cosmetic). Exact 3-line diff: `flip.diff`. Pre-flip
copies kept host-side (~/arc-infer-w4-adopt/pre-flip/) for diff provenance.

**Build launched 2026-12-11T18:38:17Z** detached (setsid nohup, ssh
timeout-25-wrapped; build PID 395915 -> cmake 396434, icpx-via-ccache
396506): tree b2f3b8b0d + working patches, pre_server_sha=ee3cc12620d96091,
df 50G free pre-build. Co-tenancy: imatrix CPU lane live (llama-imatrix
PID 385632 -ngl 0, -t 3) + the F-EP2 r5 lane's build (cmake
arc-infer-fep2/r5-build -j2, PID 398912) — build shares CPU, GPU untouched
until the verification bursts; build time patient-stamped.

**Build COMPLETE 2026-12-11T18:42:21Z — BUILD_RC=0** (incremental: 4 min, not
the 28-35 min full-build band — one TU recompile + relinks; host was triply
shared imatrix+fep2-r5+this build, load peaked 3.66/3 cores, still patient-
fast):
- ggml-sycl.cpp.o RECOMPILED 18:40:25Z (build.log "Building CXX object ...
  ggml-sycl.cpp.o" — the flip's TU).
- **libggml-sycl.so RELINKED: sha dcaecbeed63b0361** (pre-flip W4 lib was
  b8c25ded0222efca per the #82 record §WI-1/2) — the flip is IN THE LIB.
- llama-server exe sha UNCHANGED ee3cc12620d96091 / llama-bench 52d955d26c0418cd
  — EXPECTED: the change lives in the shared lib; the exe is a thin wrapper
  (the #82 lane tracked "server sha + lib sha" separately for this reason).
- knob string census: `strings libggml-sycl.so | grep -c GGML_SYCL_SPARSE_FA_T`
  = 2 (the string lives in the LIB — a 0-hit grep on the exe alone would be the
  skill's recorded false-negative class; checked the right file).
- Functional confirmation of the live default = the P0 arm's server init env
  line (`GGML_SYCL_SPARSE_FA_T: 1` with the env UNSET) — captured per arm.

## Verification plan (PRE-REGISTERED — frozen before data)

Instrument: build-sycl llama-server (flipped default) + the #82 lane's
client/harness patterns (scripts/w4_w3_det.sh session pattern;
scripts/sparse_fa_batch_client.py; census = [FA-SPARSE] DEBUG lines,
results/sparse-fa-w4-impl/README.md WI-2(a) method). Model
~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf, -ngl 99 -fa on,
temp 0, port 8205. Arms (T env "default" = GGML_SYCL_SPARSE_FA_T UNSET —
the flipped default under test; every arm stamps sibling ps-check + sha256
probes pre/post, honestly classified — contended-class readings expected
and fine for mechanism checks):

| arm | np | -c | prompt | n_pred | SPARSE_FA | T env | DEBUG | purpose / gate |
|---|---|---|---|---|---|---|---|---|
| P0 | 1 | 8192 | 512 | 8 | 1 | default | 1 | device preflight (wedged-device discipline): rc=0 + completion |
| A1 | 2 | 65536 | 32736 | 16 | 1 | default | 1 | **32k firing census**: ns=2 [FA-SPARSE] lines >= 100 (~150 = WI-2(a) pattern: ~15 concurrent steps x 10 QSA layers); 0 = flip not effective = FAIL |
| A2 | 2 | 4096 | 2016 | 16 | 1 | default | 1 | **2k INERT**: 0 [FA-SPARSE] lines (floor rejects: n_kv_g*2 > 2048); any line = mechanism deviation = investigate |
| A3 | 2 | 16384 | 8160 | 16 | 1 | default | 1 | **8k mechanism**: fires (ns=2 >= 100) — E2E NEUTRALITY at 8k is #82-measured (C1 -3.07% / C2 -0.74%, inside drift) = "no regression vs knob-OFF" is cited, NOT re-measured; NOTE: W1/WI-2(a) establish 8k FIRES at mechanism level (the brief's "inert 2k/8k" is exact for 2k; 8k is fire-but-neutral — recorded honestly) |
| A4 | 2 | 16384 | 8160 | 64 | 1 | default | 1 | determinism identity s1 (tokens_sha) |
| A5 | 2 | 16384 | 8160 | 64 | 1 | default | 1 | determinism identity s2: sha(A5) == sha(A4) REQUIRED (WI-3 pattern: same-config repetition identity, n>=2 per build state) |
| A6 | 2 | 16384 | 8160 | 64 | 1 | 0 (explicit) | 1 | on-vs-off match rate (WI-3 measured 100% at this geometry; the W1 §3.5 near-tie caveat applies — reported as measured, never auto-fail) |
| A7 | 1 | 8192 | 8160 | 16 | 1 | default | 1 | **ns=1 compat**: ns=1 [FA-SPARSE] lines > 0 (solo-tail path unchanged) + rc=0 + tokens non-empty |
| A8 | 1 | 8192 | 8160 | 16 | 1 | 0 (explicit) | 1 | **ns=1 T-knob independence**: sha(A8) == sha(A7) REQUIRED (the ns=1 gate never reads the T knob — structural backward-compat made empirical) |

Every arm also captures the server init env lines (GGML_SYCL_SPARSE_FA*:
the `GGML_SYCL_SPARSE_FA_T: 1` line on default arms is the direct evidence
the flipped default is live in the binary; `: 0` on explicit arms proves the
override still works).

Gate summary (pre-registered): ADOPT-VERIFIED iff P0 rc=0 AND A1 ns2>=100
AND A2 fa_total==0 AND A3 ns2>=100 AND sha(A4)==sha(A5) AND sha(A7)==sha(A8)
AND A7 fires. A6 match/mismatch both RECORDED (noisy-gate caveat, #82 WI-3
precedent). Any hard-gate failure → record honestly, no laundering.

## Results (grows)

TBD — flip diff, build evidence, arm evidence, verdicts, adoption note,
host end-state.
