# Converter design — HF → GGUF-compatible engine artifacts (Phase 2)

Status: **design doc, artifact-first — conversion stages now proven on real
artifacts** (the gating tooling EXISTS and is proven on the real target
artifact; the quality-axis tier ladder is measured and CLOSED 2026-12-12 —
see §7; HF source CONFIRMED 2026-12-08 (official Qwen/Qwen4-35B-A3B) — see
§2). Honesty contract: §4 lists what exists vs what is designed; no
stage below is claimed as working until it has a real-artifact run recorded
in `results/`.

Feeds: PLAN.md Phase 2 item "Weight artifact + converter"; decision log
2026-12-08 (engine base = Option A-lean; weight format = GGUF-compatible,
UD-style split topology); QUANT-CO-DESIGN.md memo recs #4/#5 (converter
requirements + dispatch-coverage gating rule); docs/MODEL.md §Tensor
inventory by role (target architecture ground truth).

## 1. What the converter must produce (the contract)

A GGUF-compatible artifact set that:

1. **Loads on the pinned llama.cpp loader without surgery** — the loader
   contract, verified against pin b12992-1-g0570c9701 source
   (llama-model-loader.cpp) and encoded as checks C1–C12 in
   `scripts/gguf_validate.py`:
   - UD-style split topology: PLE-isolated part-2 (exactly one
     `per_layer_token_embd.weight` in a PLE-only part — the loader's
     `is_ple_only` path, llama-model-loader.cpp:645-648) + part-1 body
     device-resident (11.06 GiB-class fits the B50; PLE 10.7 GiB stays
     host-lazy by design — TENSOR_READ_LAZY → CPU_Mapped in ANY topology,
     measured 2026-12-08, so isolation is a layout requirement, not a perf fix)
   - exact `split.*` KV types: `split.no` UINT16(2), `split.count` UINT16(2),
     `split.tensors.count` INT32(5) = TOTAL tensors across parts (loader
     type-checks all three via get_key and throws otherwise)
   - sibling expansion engages only when the passed file's KV carries
     `split.count > 1`; the passed file must be split #0; every backbone
     part's `split.no` must equal its filename position
   - GGUF v3 physical layout: offsets data-section-relative (T0.off == 0),
     tensor-info in file order == offset order (monotonic), data section at
     align32(end of tensor-info), tensor data 32-aligned and contained
2. **Passes dispatch-coverage vetting** — memo rec #5: every role class
   (type × shape-class × op-family) carries a verdict from the production
   kernel-rate matrix; `GAP`/`GAP-RISK` blocks adoption, `UNMEASURED` is
   first-class (needs a rate-matrix row before the format is adopted for a
   NEW artifact; the tool never invents rates). Rule: *format support ≠
   format speed* — the VAL lesson (one bf16 [4,1,8192] GEMV = 1319× pathology,
   83.9% of device time, while the same format was healthy at [2048,2048]).
3. **Serves the engine's serving stack** — qwen4exp.* hparams KV complete
   (ground truth: UD part-1's 70-key KV dump), MTP head tensors present
   (nextn.*; stock MTP is net-negative until the fused draft-verify kernel
   lands — Phase 2 kernel workstream), tokenizer/merges transferred.

## 2. Scope decision: artifact-first (2026-12-08)

**HF source CONFIRMED 2026-12-08 (user: "go with default proposal")**: official
`Qwen/Qwen4-35B-A3B` (apache-2.0; the unsloth mirror carries the same weights;
UD GGUF metadata: quantized_by=Unsloth of this family). 113.6 GB / 33
safetensors shards, downloaded to `~/models/hf/Qwen4-35B-A3B/` and **VERIFIED COMPLETE
2026-12-09T02:48Z** (33/33 safetensors, exact total 113,646,722,552 B;
index cross-ref 0 missing; huggingface_hub snapshot_download — resume-capable,
completion+verify markers, watcher). Disk: guest root expanded +256 GB this session (two +128 G rounds;
`/` now 501 G, 271 G free at expansion) — **shards are KEPT after conversion**
(multi-tier re-quant from one source → quality-axis enablement, §5 item 2).
Original pending rationale, superseded: not on host + 32 G free meant no-fit.
Therefore:

- **Build and prove the GATE now** against artifacts that exist: the
  UD-style UD-IQ2_XXS split set (validator: VALID 19/0/0; vetter:
  PASS-CONDITIONAL, 0 GAP — `results/converter-vetting/ud-iq2_xxs_vetting_20261208.md`), the
  VAL-APEX single file + recast variant (surgery tooling proven end-to-end:
  recast CONFIRMED 7.0× decode, Round 6), and synthetic fixtures for every
  loader-contract violation the gate must catch (41-case test suite).
- **Design the conversion stages now** (§3), implement them when source
  weights + disk are available. The gate is invertible in the right way:
  it validates any emitted artifact regardless of which stage produced it,
  so building the converter later cannot retroactively weaken the gate.
- Existing GGUF-surgery tooling already covers a real subset of converter
  function on artifacts that exist: `scripts/val_split_ple.py` (single-file
  → UD-style split with exact split KV), `scripts/recast_ple_conv1d.py`
  (4-byte type flip BF16→F16, offsets/alignment untouched),
  `scripts/gguf_model_info.py` (header-only dumps). The converter's split
  emitter generalizes val_split_ple.py's proven byte layout.

## 3. Pipeline stages (designed)

```
HF safetensors ──► [S1 ingest+map] ──► [S2 quantize/select] ──► [S3 emit]──► [S4 GATE]──► [S5 verify]
   (pending)        name/hparams/        per-role format         split topology   gguf_validate    load+bench+
                    tokenizer            from rate matrix        + split.* KV     + vet_dispatch   ppl spot-check
                                         (allowlist-driven)      (PLE part-2)     _coverage        (host, stamped)
```

- **S1 ingest + name mapping** (**BUILT 2026-12-09** — `scripts/convert_s1_validate.py`
  + generated `data/converter/s1_mapping.json` from the pinned tree's own
  gguf-py tables; VALID on real data: 912/912 UD tensors + 911/911 real
  intermediate matched, 1466/1466 HF tensors accounted, zero silent drops;
  evidence + transform-rule citations: `results/converter-tier1/README.md` §2):
  HF safetensors → GGUF tensor names/shapes per the qwen4exp architecture
  (docs/MODEL.md §Tensor inventory by role is the mapping ground truth: experts
  `blk.N.ffn_{gate,up,down}_exps` [2048/512,·,256], PLE table
  `per_layer_token_embd.weight`, MTP head `blk.N.nextn.*`, hyper-connections
  `hc_*`, indexer `indexer.*`). hparams → `qwen4exp.*` KV (diff against the
  UD part-1 KV dump to catch missing keys); tokenizer/merges/specials →
  tokenizer KV block. No new risk classes here — it is table work, but it
  is the stage with the most silent-failure modes, hence S4/S5 gate it.
- **S2 quantize/select** (**BUILT 2026-12-09** — `scripts/convert_s2_select.py`:
  selection is a data query against the vetting RULES table; GAP/GAP-RISK
  selection blocks; coverage guard vs the real artifact; parity/fallback
  imatrix modes; 31 roles selected, 0 uncovered, evidence:
  `results/converter-tier1/README.md` §3): per-role format selection
  CONSTRAINED BY THE RATE MATRIX, not by habit. The vetter's rule table is the
  allowlist source: experts iq2/iq3 family (FAST-VERIFIED, byte-proportional),
  qkv_gate q4_K (FAST 83 GB/s), vocab output q5_K/q6_K (FAST 148-150 GB/s),
  ple_conv1d-class tiny-K GEMV roles **never bf16** (GAP; f16 twin FAST —
  recast_ple_conv1d.py is the proven in-place fix for existing artifacts),
  ssm_beta_alpha bf16 spike-tail class avoided or recast. Selection is a
  data query against `scripts/vet_dispatch_coverage.py` RULES (+ per-tier
  perplexity once the quality-axis harness exists — rec #7, open).
- **S3 emit** (**BUILT 2026-12-09** — `scripts/emit_split_gguf.py`: pair mode
  (converter --no-ple/--ple-only two-file form) + single mode; exact split.*
  KV; --verify runs gate #1; 46/46 fixture tests incl. S4 dry-run on emitted
  sets — `scripts/test_converter_stages.py`, record §4-5): UD-style split
  topology — body part-1 + PLE-only part-2, exact `split.*` KV, 32-aligned
  monotonic offsets, align32 data-section base. Generalizes the byte layout
  proven by val_split_ple.py (which produced a part-2 byte-identical in size
  to UD's).
  Emission order: tensor-info → padding → data; offsets computed from block
  sizes via the pin-stamped type table (`scripts/data/ggml_type_sizes.json`,
  re-derived per engine version — type IDs drift).
- **S4 GATE** (EXISTS — this PR): both tools run on the EMITTED artifact
  (byte-level truth, not the source): `gguf_validate.py` must exit 0
  (loader contract), then `vet_dispatch_coverage.py` must not report
  GAP/GAP-RISK; UNMEASURED rows are recorded in the emitted report and
  block adoption-as-new-format until a rate-matrix row exists (rec #5).
  Gate outputs are committed under `results/converter-vetting/` per artifact
  (the UD report is the template + proof).
- **S5 verify** (protocol PINNED 2026-12-09; tooling exists): the load test is
  the bench itself ("tensor X not found" at load = missing/mistyped split KV —
  surgery ref checklist); stamped tg/pp benches on host; per-tier perplexity
  spot-check vs reference — `scripts/eval_harness.py ppl` mode (proven on the
  engine slice: UD 1.1028 CPU / 1.1030 SYCL on the sha256-pinned fixture,
  results/2026-12-08-engine-slice/). The tier-1 run + numbers:
  `results/converter-tier1/README.md` §8.

## 4. Exists vs designed (honesty ledger)

| component | state | evidence |
|---|---|---|
| loader-contract validator (gate #1) | **EXISTS** | `scripts/gguf_validate.py` @ ccffb42; real UD set VALID 19/0/0 on host; 12 fixture violation cases |
| pin-stamped type-size table | **EXISTS** | `scripts/data/ggml_type_sizes.json` — C-probe derived from host libggml-base @ 0570c9701, provenance recorded |
| dispatch-coverage vetter (gate #2) | **EXISTS** | `scripts/vet_dispatch_coverage.py` @ ab9a202; 10 encoded verdict rules (data); real UD run PASS-CONDITIONAL 0 GAP; 11 vetting-test cases |
| fixture test suite | **EXISTS** | `scripts/test_converter_vetting.py` @ 09f75cc — 41/41 real-execution cases |
| first real vetting report | **EXISTS** | `results/converter-vetting/ud-iq2_xxs_vetting_20261208.md` (host-stamped, both gates) |
| split surgery / recast / header dumps | **EXISTS** | `scripts/val_split_ple.py`, `scripts/recast_ple_conv1d.py`, `scripts/gguf_model_info.py` (Phase 1, proven end-to-end incl. 7.0× recast confirmation) |
| S1 HF ingest + name/hparams/tokenizer mapping | **BUILT** | `scripts/convert_s1_validate.py` + `data/converter/s1_mapping.json` (pinned-tree generated, sha256-stamped) 2026-12-09; VALID on real data both directions: 912/912 UD tensors + 911/911 real intermediate, 1466/1466 HF accounted, 0 silent drops (`results/converter-tier1/README.md` §2) |
| S2 rate-matrix-driven quant selection | **BUILT** (selection layer) | `scripts/convert_s2_select.py` 2026-12-09; RULES-table data query, GAP-blocking, coverage guard 31/31 roles on the real intermediate; parity/fallback imatrix modes; quality axis (per-tier PPL) still open (rec #7) |
| S3 split emitter (generalized) | **BUILT** | `scripts/emit_split_gguf.py` 2026-12-09; pair+single modes, exact split KV, fixture-proven (16 S3/S4-dry-run cases in `test_converter_stages.py`, 46/46 suite); real tier-1 run: record §6-7 |
| S5 perplexity spot-check | **BUILT** | harness + protocol proven (eval_harness.py ppl; UD refs 1.1028/1.1030); tier-1 host run COMPLETE 2026-12-09: load PASS on real loader, tg128 40.50 vs UD 40.53 t/s same-window parity, PPL 1.2379±0.04587 vs UD 1.1032±0.02430 (delta +12.2% = measured no-imatrix/requant cost, recorded) — `results/converter-tier1/README.md` §8 |
| MTP head treatment in converter | designed | nextn.* currently UNMEASURED in vetting; stock MTP net-negative; fused draft-verify = Phase 2 kernel item |

## 5. Open items

1. **HF source weights** — **ON HOST, VERIFIED** (2026-12-09T02:48Z):
   official `Qwen/Qwen4-35B-A3B` at `~/models/hf/Qwen4-35B-A3B/` — 33/33
   safetensors, exact total 113,646,722,552 B (index cross-ref: 33 distinct
   shards, 0 missing, metadata total_size match ±198 KB). Download history:
   unauthenticated start (3.1 MB/s, throttled) → HF_TOKEN restart 2026-12-08
   (~10 MB/s effective; remaining 83 GB in 2.3 h; full log
   ~/models/hf-download.log). Shard-KEEP policy active (multi-tier re-quant
   from one source). **S1 notes from the verified file set:** the tokenizer
   is a CUSTOM tiktoken variant (tiktoken.model + encoding_qwen4.py +
   README-tokenizer.md; NO tokenizer.json) — the GGUF tokenizer-KV mapping
   must use the custom path; the checkpoint also carries vision/processor
   components (preprocessor_config.json, qwen4_detector.py,
   processing_qwen4.py) that the text-only converter excludes — observation
   feeding decision #3 (vision) later. 11 GB of .cache/huggingface download
   metadata sits alongside the shards (deletable when conversion needs the
   space). Converter stays artifact-first (§2) until S1–S5 land. Disk-cleanup
   candidates remain user-owned but are no longer blocking.
2. **Quality axis** — per-tier perplexity unmeasured (rec #7); S2 selection
   and S5 verification both want it. Disk-unblocked 2026-12-08: with the HF
   source kept (113.6 GB), multi-tier re-quant from one source is feasible
   (UD-class IQ2_XXS parity tier + higher tiers, ~23-27 GB each) → per-tier
   PPL via `eval_harness.py ppl` mode. Remaining: conversion env (host
   py3.14, no torch yet — CPU-torch install or RPi-side conversion; 9.1 GiB
   RAM fine for streaming conversion, tight for imatrix generation) + the
   tier-conversion runs themselves.
3. **Rate-matrix rebuild per engine version** — llama.cpp updates shift
   kernel behavior; the vetting knowledge must be re-derived per pin (memo
   §6: "ongoing tooling work on EITHER path"). Re-derive procedure: type
   table via the C probe pattern; rules via a fresh optime campaign
   (method + bias notes in optime/FINDINGS.md).
4. **Upstream bf16-GEMV gate fix** — docs/UPSTREAM-BF16-GEMV-GATE.md (draft,
   approved, blocked on a fresh github PAT). If it lands, the ple_conv1d bf16
   GAP rule retires and the stopgap recast requirement loosens.
5. **Host-recovery re-measure** — absolutes on the optime matrix are
   depressed 2-4× (806 MHz vCPU cap + PLE mmap refaults, Round 5/6); ratios
   stand. Re-run the campaign after the KVM host is fixed and refresh the
   rule evidence strings.
6. **Vision scope** (decision #3) and **multi-card** (decision #4) — out of
   Phase 2 scope as recorded; converter stays text-only until decided.
7. **Validator coverage of loader-extras topology** — the un-numbered
   PLE-only "override extra" path (single-file model + separate PLE shard)
   is loader-legal (llama-model-loader.cpp:707-731) but not yet a validated
   topology in the gate's fixture set (INFO-level handling exists; add a
   fixture case when a real artifact uses it).

## 6. Follow-up executed — quality-axis T2: the imatrix route (D3/D6), 2026-12-10

The tier-1 record's D3/D6 follow-up (close or honestly quantify the +12.2% PPL delta
between the converter-produced IQ2-family tier and the official UD artifact) was executed
on branch converter/quality-axis-imatrix: full single Q8_0 re-conversion (the --no-ple body
form is not inference-loader-loadable — the D3 probe failure class), D6-corpus imatrix on
CPU only (-ngl 0, zero GPU contention; **corpus fact correction: the staged bundle
tokenizes to 83×2048 windows ≈170k tokens — D6's ~57/~118k figure was a byte-count
estimate**), parity requant with --imatrix, val_split_ple split, S4 gates, S5 PPL vs
same-window UD control under the tier-1-pinned protocol.

**Result (honest, scoped)**: the delta did NOT close at the coverage actually achieved —
T2 1.2448±0.04997 vs same-window UD 1.1039±0.02462 = **+12.76%** (prior +12.2%; T2 mean
0.56% worse than tier-1) — but the imatrix **halved the cross-chunk spread (0.087→0.040)**:
a uniformity improvement without mean improvement. Coverage at measurement: 10 imatrix
chunks (20,480 tokens ≈ 12.3% of corpus) after a pre-registered stop rule (spin-class
pathology at a second corpus position; per-thread CPU-delta sampling as the discriminator).
**Load-bearing lesson for future imatrix runs**: llama-quantize's very-low-bit guard makes
imatrix coverage a VALIDITY floor, not just a quality knob — 10 chunks proved below the
routing-coverage floor for the rarest expert set (blk.40 never routed → guard bail →
Q2_K-exempt override deviation recorded). Gates improved on tier-1: gate#2 FAST-VERIFIED
the 120 IQ2-family expert tensors against the UD optime rate rows (tier-1: UNMEASURED).
PLE decomposition: the split's part-2 was byte-identical to tier-1's (deterministic
IQ4_NL requant path) → the delta is entirely body-attributable. Tooling lessons: staged
tool copies need their data/ siblings staged (two gate verdicts were artifacts of missing
tables until fixed); a sha256 window probe must hash a REAL 1GB file (/dev/zero = infinite);
harness stamp pin-labels must be verified against the actual binary tree (one run stamped a
foreign checkout's describe). Full stamped record, incident log, disk ledger, raw evidence,
and follow-up paths (watched-continuation-walk to 37-55%+, corpus expansion, UD-exact
type-file, direct-conversion D3 alternative): **results/converter-quality-axis/README.md**.


## 7. Status addendum (2026-12-12 — quality axis CLOSED; tier ladder measured)

The §6 follow-up (T2 imatrix route) was superseded by the quality-axis close:

- **#86/#87 (merged)**: the IQ2-family converter tier (T2R) established at
  **+12.55% same-window PPL delta vs UD** (1.2424±0.04942 vs 1.1039±0.02467);
  the imatrix-coverage question closed as STRUCTURAL at 80.12% coverage
  (results/converter-quality-axis/retry/).
- **#95 (merged, results/converter-quality-axis/tiers-extra/)**: the extra-tier
  ladder (IQ3_S / Q3_K / Q4_K) measured with same-window UD controls. The
  ladder is **NOT monotonic in bpw** — Q3_K (+1.10%, near parity, parity-gate
  PASS) beats both IQ3_S (+3.25%) and Q4_K (+1.98% — dominated: worse AND
  bigger). No tier beats UD. **Product picks: Q3_K = quality pick; IQ2_XXS
  (T2R) = VRAM-fit pick.**
- The converter toolchain is no longer design-only: real artifacts exist on
  the host (UD reference, T2R, tier-1 Q2_K, T3 IQ3_S, T4 Q3_K, T5 Q4_K) with
  gates + PPL recorded per tier. The §4 honesty ledger's "designed" stages
  have real-artifact runs behind them (results/converter-* records).
