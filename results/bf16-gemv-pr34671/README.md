# bf16 GEMV PR #34671 verification — issue #34322 fix confirmation on B50

Status: **IN PROGRESS** (record grows in small commits; this stub is the skeleton)
Lane: `verify/bf16-gemv-pr34671` · dispatch: docs/PLAN.md decision log 2026-12-15
"USER DECISIONS on the #34322 fix investigation" (verification lane dispatched,
reply to arthw approved post-verdict, sign-off gated).

## Mission

Verify whether upstream ggml-org/llama.cpp PR #34671 (head
`19d9bfdf177cab1739980ed95861aeca998ca485`, fork arthw/llama.cpp branch
`support_bf16_gemv`, base `467be7e230`, 1 file ggml/src/ggml-sycl/ggml-sycl.cpp
+100/-18) fixes the bf16 GEMV dispatch gap filed as issue #34322, on the Arc
Pro B50 host. Technical brief: docs/UPSTREAM-BF16-GEMV-GATE.md §"Fix posted
upstream — PR #34671". Baseline methodology: docs/BASELINE.md +
scripts/run_baseline.sh conventions.

Issue-case ground truth (2026-12-08 investigation, stamped):
- `blk.1.ple_conv1d.weight` bf16 [4,1,8192] non-contiguous GEMV = 637 ms/call
  median (83.9% of VAL decode device time); f16 twin = 0.483 ms (1319x).
- E2E tg128 on Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3: 0.97 t/s pathological ->
  6.82 t/s after BF16->F16 type-field recast (7.0x, same-day, degraded host).

## Arms (plan — stamps fill in as arms run)

| arm | what | model/build | expected if fix real |
|---|---|---|---|
| A | UT correctness: test-backend-ops -b SYCL0 -o MUL_MAT -p "type_a=bf16.*" / "f16.*" | PR build (+ pinned ref) | pass (author claim); pinned-run shows whether UT covers the pathological shape class |
| B | E2E pathology case: llama-bench tg128+pp512 -r 3, -ngl 99 -fa 1 | VAL-APEX; pinned vs PR-head | pinned ~1-2 t/s class -> PR-head ~6-7 t/s class |
| B2 | supplementary isolation: same as B on PR-base 467be7e230 | VAL-APEX; PR-base vs PR-head | isolates the PR's effect from tree drift / engine-patch deltas |
| C | f16 regression surface: UD control tg128+pp512 -r 3 | UD-IQ2_XXS part-1; pinned vs PR-head (+B2 base) | parity within noise; also W0-class window anchor |
| D | optime per-op timing on PR build (GGML_SYCL_OPTIME=1, 30-min time-box) | VAL-APEX tg128 -p 0 | ple_conv1d 637 ms -> sub-ms class |
| E | recast reference: scripts/recast_ple_conv1d.py on VAL copy -> tg128 | PR build | ~= Arm B PR-head numbers (recast workaround redundant) |

Window discipline: sha256-1GB probe battery before/after every arm (canonical
command, band-comparable: quiet <=6.2s), sibling ps-check bracket patterns
before every arm launch + probe burst, sibling_active=yes/no stamped per arm,
three-way probe attribution (chunker-native-toolchain / host-neighbor / clean)
when elevated. Host shared with chunker worker since 2026-12-15; GPU exclusive
to this lane for the measurement phase.

## Stack pin

(to be stamped: PR head sha, pinned-tree sha, exact build flags, driver/runtime
versions, window probes)

## Verdict

(pending — FIX-CONFIRMED / FIX-PARTIAL / FIX-REFUTED for the issue case with
numbers+bands; SEPARATE f16 regression verdict PARITY / REGRESSION; UT table;
per-arm window-quality stamps; honest closes)

## Raw logs

One file per arm under `raw/` (never one giant log).