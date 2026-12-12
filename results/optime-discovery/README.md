# OPTIME DISCOVERY ROWS — filling the 50 UNMEASURED role classes

**Lane**: optime/discovery-rows (steering option 4, user-approved queue 2026-12-12)
**Worktree**: ~/arc-infer-wt/optime-discovery (branch off master b479b8e)
**Host**: gpu-host (Arc Pro B50 16GB, xe driver, KVM guest) — GPU owner lane
**Sibling**: quality-axis-tiers (CPU-only) — ps-check before every batch, sibling_active stamped per row
**Status**: SKELETON — record grows in small commits (in progress)

## Mission

Gate#2 of the converter vetting (results/converter-vetting/ud-iq2_xxs_vetting_20261208.md,
2026-12-08) is PASS-CONDITIONAL: 0 GAP, but **50 UNMEASURED role classes** (595 tensors)
= the knowledge-gap list. This lane measures each with GGML_SYCL_OPTIME per-op device
timing on the UD-IQ2_XXS artifact, re-runs scripts/vet_dispatch_coverage.py, and records
UNMEASURED -> MEASURED transitions. Discovery data, NOT product verdicts — no t/s
product claims from these rows.

## Method (carried from the pathology investigation)

- Instrument: `GGML_SYCL_OPTIME=1` drain-based per-op timing patch (RAII guard in
  `ggml_backend_sycl_graph_compute_impl`; queue-drain ctor/dtor + host wall — the v1
  empty-event bracket measured ~0 on oneAPI 2026.1 dpct default_queue). Method found
  the 1319x bf16-GEMV dispatch gap; see
  results/2026-12-08-tier-envelope/pathology-investigation/optime/FINDINGS.md.
- **s1 extension (this lane)**: the 2026-12-08 patch logged src0 only; the norm/bias
  weight classes (vector_1d role class) are consumed as **src1** of their ops, so they
  were never attributable. This lane extends the guard to log `s1=<name> t1=<type>` and
  the aggregator attributes weight-role rows from src1 (ops whose src1 is a weight:
  RMS_NORM-family + bias adds). MUL_MAT src1 = activation (not a weight) — filtered by
  name pattern (.weight/.bias suffix + ssm_a).
- Bench: tg128 `-p 0 -n 128 -r 1 -ngl 99` (+ `-fa 1` as the 2026-12-08 campaign;
  sparse-FA master is now ON but inert at kv=128 < 5120). MTP-head classes (blk.40.* +
  nextn.*) measured in a separate `--spec-type draft-mtp` server run (idle in the
  plain-census graph).
- Bias notes carried: serialized-drain floor ~20-80 us/op common-mode; ratios robust,
  absolutes inflate ~1.2-2x; same-window comparisons are the valid claim.

## Stack

- Base tree: ~/llama.cpp_mainline @ b2f3b8b0d + W4 working-stack mods; build-sycl
  libggml-sycl.so.1.2.0 = **f38354fdd13ecff1** (W4-flipped base, optime guard present,
  built 2026-12-12T08:01Z). Pass-1 rows: this build as-is (s0-only guard).
- s1 build: tree copy + guard extension, build-s1/ (TBD: sha + build stamp).
- Model: ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf (full split set loads;
  PLE part-2 lazy/host-resident).
- Aggregator: op_aggregate.py + s1 extension (this lane's copy in raw/).

## Window discipline (band honesty)

- Probe before every run: sha256-1GB (`head -c 1G /dev/urandom | sha256sum`), QUIET
  = 2 consecutive <=6.2s; MARGINAL <=8.7, DEGRADED <=13.0, CONTENDED >13.0 — stamped
  per run/row, honest stamps preferred over forced rows.
- Sibling ps-check (bracket patterns) before every batch; sibling_active=yes/no per row.
- Fresh OUT dir per attempt on host (~/arc-infer-optime-discovery/), never clobber.

## Rows (50 UNMEASURED classes — fills as measured)

TBD — one row per role class: ms/op (tok med + per-call med) + shape + type + op +
dispatch-gap class flag + window stamp + sibling_active.

## Gap classes found (format x shape-class watch)

TBD — the durable lesson: rank suspects by per-op timing, not bytes alone.

## Vetting transition

TBD — vet_dispatch_coverage.py re-run with new rows: UNMEASURED -> promoted counts.

## Upstream candidates (PROPOSE-ONLY; filing follows user confirmation, precedent #34322)

TBD.

## Raw evidence

- Host: ~/arc-infer-optime-discovery/ (run logs, probes, stamps)
- Repo: raw/ (aggregated CSVs, probe logs, window stamps)