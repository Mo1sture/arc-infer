# results/t2-stack-20261221/ — T2 stack-test lane: does the T2 QSA/top-k series add ANYTHING on top of T1? (SKELETON — grows with the lane)

**Question**: the bisect record (results/prefill-bisect-20261218/§4) measured
T2 alone as LEVER-class (+18.43% pp512) but SUBSUMED by T1 (+45.70%), with the
full-tree evidence putting T2's marginal on top of T1 at ≈0 within ~±5%
resolution — and deferred the decisive T1+T2 combined-stack test to a future
lane. THIS lane runs that test: the T2 picks cherry-picked onto the T1-synced
shipping stack (cfba3269f), bench-only build, measured in a QUIET window with
serving stop->measure->restore, verdict vs the stamped reference.

STATUS: **IN FLIGHT** — picks landed (all three, bisect-exact diffstats;
raw/run-20261221/pick-log.txt), build running (bench-only, F16=ON verified,
icpx banner correct), PRE-REGISTRATION committed pre-data (2174150).

## 1. The picks (landed 2026-12-21, worktree ~/llama-t2-stack on host)

Base: cfba3269f0cea14405044983b115c03d853418db (T1-synced stack; worktree-add
rc=0 + HEAD verified BEFORE the first pick). cherry-pick -x in order:

| # | upstream | pick SHA (this lane) | bisect pick SHA | diffstat (mine == bisect) |
|---|---|---|---|---|
| 1 | fd214da4e (top-k mask #33697) | e5e518b5f | f1426e045 | 3 files +176/-256 == |
| 2 | d521ac526 (QSA K/V row lists #33007) | b8f1255f0 | ef43a4c67 | 11 files +1300/-14 == |
| 3 | 7dcd1aff8 (ggml_internal_top_k_rows #34569) | ba6a8fac8 | 70b23e7f3 | 4 files +345/-1 == |

Stack HEAD: ba6a8fac886347fd7821b7656e9158a18c66396d. Zero conflict markers
tree-wide. Resolutions reproduced the bisect pick-log's SEMANTIC handling
verbatim (details + the one method deviation — pick-2's conflicted files
installed from the bisect-verified blobs after proving input-identity — in
raw/run-20261221/pick-log.txt). Key equivalences PROVEN: top-k-mask.cpp/hpp
sha256-identical to the bisect's final tree; ggml-sycl.cpp top-k/CUSTOM region
zero-divergence vs the bisect's final tree; ops.cpp internal-ops table
TABLE-IDENTICAL; the 8 auto-merged pick-2 files 7/8 byte-identical to the
bisect versions (test-backend-ops.cpp carries exactly the T1 delta, 53 lines,
tests-OFF measurement-neutral).

## 2. Build

Bench-only (llama-bench target), bisect build-unit.sh pattern, flags of record
(Release, GGML_SYCL/F16/DNN/GRAPH/HOST_MEM_FALLBACK/XMX/L0/TARGET=INTEL,
CPU/NATIVE/OPENMP ON, tests/examples OFF). F16=ON verified in CMakeCache
(the silent-FP32 trap gate). Compiler banner: "Using oneAPI Release SYCL
compiler (icpx)" (correct env). Stamps + rc + df ledger: raw/run-20261221/
(fill at completion).

## 3. The measurement (to be filled)

Per PRE-REGISTRATION.md §4: preflight-trivial + warmup-absorber + w0 anchor +
m1/m2/m3 (-p 512 -n 128 -r 3) + g1/g2/g3 (-p 0 -n 128 -r 3, REPORT-ONLY),
n=3 per cell, verdict quantity = median of printed means. Window discipline
per §5. Verdict bands per §3.1: NEUTRAL/SUBSUMED [1012.36, 1118.92] pp512 +
tg128 >= 45.00; POSITIVE-RESIDUAL > 1118.92 + gates green; REGRESSION below
band or tg128 guard fail. Primary reference: gate-C medians 1065.64/47.37;
secondary: sync medians 1056.07/46.83 (reported alongside).

## 4. Serving coordination (to be filled)

Stop (explicit PID) -> measure -> restore via redeploy-longctx-max-r2.sh
(exec-bit checked; invoked via bash). END STATE required: UP + healthy +
pidfile==live + :8080 + geometry. Downtime as-run: TBD.

## 5. Verdict (to be filled)

## 6. Anomalies (to be filled)

## 7. Artifacts

- Host: ~/llama-t2-stack (worktree, detached at the pick stack), build at
  ~/llama-t2-stack/build-sycl, lane artifacts at ~/upstream-reverify/t2-stack/
  (pick-log.txt, build.sh/build.log/build-stamps.txt/build.rc/build.done,
  t2-window.sh + window output trees, parse-t2stack.py).
- Repo: this directory — PRE-REGISTRATION.md (first commit, pre-data),
  README.md (this record), raw/run-20261221/ (pick-log, build logs + stamps,
  window trees, parser).