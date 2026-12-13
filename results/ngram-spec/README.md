# Ngram / prompt-lookup speculative decoding — B50 A/B (branch `ngram/spec`, 2026-12-13)

**Question**: does the sibling Qwen3.6-35B-A3B conversion (+32-37% agentic coding,
PR #22168; +56% code-rewrite at 79% acceptance, #33299) hold on B50 — a
dispatch-bound machine (~1,900 dispatches/tok, ~12.8 µs serial-submit) where the
k+1-token verify batch amortizes dispatches over multiple tokens? The research
digest's top rec (docs/FRESH-LEVERS-20261213.md).

**Verdict grade**: QUIET window, 12-consecutive-QUIET acquisition (sha256-1GB
probe ≤6.2s) + per-arm probe pre/post, all-arms-QUIET band, control gates
(≥15 t/s, drift ≤10%), one pre-registered re-run per violator (max 2).

## Vehicle + protocol

- **llama-server, one instance per arm, REPS=3 bounded generations** (llama-bench
  carries no `--spec-type` in this tree — the WI-0 census recorded deviation;
  the server IS the verify-batch producer). Request body stamped:
  n_predict=128 (the tg128 decode class), temperature=0, seed=1234,
  cache_prompt=false (the MTP attribution record's experimental-variable lesson).
- **Workload classes** (ngram acceptance is workload-dependent — stamped per leg):
  - **P1 prose**: the MTP campaign's 33-word instruction prompt (diverse prose —
    the "neutral" class; MTP-record-comparable leg).
  - **P2 code/structured**: verbatim-echo code reproduction prompt (the model
    copies the prompt's source lines — #33299's +56% class; the sibling's
    winning workload; the direct conversion test).
  - **P3 JSON**: tool-call-style JSON-only output (the "collapse" class).
- **Configs** (draft-length tuning — caveat 1 "MoEs require long drafts"):
  - `ctrl` = no spec flags (the decode baseline)
  - `def` = `--spec-type ngram-mod` (tree defaults n_match=24 n_min=48 n_max=64 —
    the long-draft preset; verify batch B up to 65 → grouped-GEMM path)
  - `short` = ngram-mod 16/4/7 (B ∈ 5..8 → the **MTP_DV fused draft-verify
    kernel fires** — caveat 2; smoke arm proves firing with MTP_DV_DEBUG=1)
  - `treo` = ngram-mod 48/2/128 (the PR #22168 author's +32-37% config mapped to
    the new flag names: size-n 48 → n-match 48, draft-min 2 → n-min 2, draft-max
    128 → n-max 128)
  - `k4v` = `--spec-type ngram-map-k4v` (tree defaults size_n=12 size_m=48
    min_hits=1)
- Arm matrix: mirrored passes (pass 1: P1 ctrl/def/short/treo/k4v, P2 same, P3
  ctrl/def; pass 2: P2 + P1 reversed) = 22 server arms; w0 anchor (llama-bench
  -p 512 -n 128, no spec) stamps the window rate (floor 40 t/s).

## Stack pin

- Tree: `~/llama.cpp_mainline` @ TREEHEAD (branch gate-up-merge — the
  dispatch-ceiling lane's committed gate+up expert merge; GGML_FUSE_GATE_UP
  unset = build default ON; SAME binary both arms → knob A/B clean)
- Binary: build-sycl (GGML_SYCL=ON GGML_SYCL_F16=ON GGML_NATIVE=ON, host
  passthrough); compute-runtime/LZ/kernel stamps in `stack.txt`.
- Model: Qwen4-35B-A3B-UD-IQ2_XXS part 00001-of-00002 (the project's standard
  bench vehicle), `-ngl 99 -fa on`, KV f16, ctx 4096, -np 1, --jinja.
- Sibling lane (co-scheduled, honest-stamped): dispatch-ceiling gate+up merge A/B
  (its llama-bench arms + script are sibling patterns; probes arbitrate).

## Results

(PENDING — campaign running)

## Findings

(PENDING)

## Provenance

- Record: results/ngram-spec/README.md (this file) + raw logs guest
  `~/arc-infer-ngram/ab/` (arm_index.csv, gen-*.json, server-*.log, probes.log,
  stack.txt, progress.log, smoke-server.log).
- Driver: scripts/ngram_spec_ab.sh; parser: scripts/ngram_spec_verdict.py.
- Priors: docs/FRESH-LEVERS-20261213.md (rank 1), PR #22168 (treo config +
  low-acceptance-streak reset — in-tree), #33299 (code-rewrite +56% @79%),
  results/mtp-fused-dv/README.md (the MTP economics + the B>1 MMVQ gap),
  results/mtp-draft-verify-design/README.md (the fused-kernel design + the
  B≤8 eligibility bound).
