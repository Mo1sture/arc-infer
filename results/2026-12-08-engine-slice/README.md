# Engine-slice verification record — 2026-12-08 (SYCL, Qwen4-35B-A3B UD-IQ2_XXS, B50)

Phase 2 item #2 host verification (deliverable E). Spec of record:
[docs/ENGINE-SLICE.md](../../docs/ENGINE-SLICE.md). Harness:
[scripts/eval_harness.py](../../scripts/eval_harness.py). Launch:
[scripts/engine_slice.sh](../../scripts/engine_slice.sh).

**Verdict: slice VERIFIED.** Streaming smoke PASS, greedy determinism PASS
(token-identical 3×64 under the full serving config incl. MTP), PPL
SYCL-vs-reference delta 0.0002 rel (tol 0.02) PASS, MTP acceptance sampled
honestly. One notable finding: **MTP drafting measured NET-POSITIVE in this
window** (+23-31% over the control, acceptance 0.655) — contradicting the
2026-12-07 stock finding (net-negative); recorded, attribution left
unverified (see Findings).

## Stack stamp (identical on every record below)

- host: ubuntuai (KVM guest), date window: 2026-12-08T17:05-17:36Z (UTC)
- backend: sycl, llama.cpp pin: b12992-1-g0570c9701 (0570c9701764)
- compute-runtime: 26.40.40196.15-1~26.04~ppa1 (libze-intel-gpu1),
  Level Zero: 1.34.0-1~26.04~ppa1, kernel: 7.0.0-44-generic
- model: ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf (body, -ngl 99)
  + -00002-of-00002.gguf (PLE n-gram table, host-resident via
  `-ot per_layer_token_embd=CPU`)
- fixture: scripts/tests/fixtures/ppl_sample.txt, sha256
  bb6b535765436542b802ae501e29e06cbfc4272fd8fabe8d7b6734daa55c88c5

### Window state (per user steer — record which window numbers came from)

Quiet window. Parent campaign completed 2026-12-08T16:09:52Z healthy-class
(tg512 33-34 t/s, pp2048 795.6); this run executed 17:05-17:36Z inside the
same quiet regime. Control-arm tg numbers here (30.1-31.1 t/s @256tok, server
path) are consistent with healthy-class serving throughput; all A/B pairs were
run back-to-back in this window (on 17:15 / off 17:20 / on-rep 17:24 /
off-rep 17:27). Absolute numbers are still only valid as same-window ratios
(the 07:54Z post-reboot campaign showed 6.5 t/s tg128 in a degraded window).

## Slice configuration of record (verified in host `ps`)

```
llama-server -m <part1.gguf> -ngl 99 --ctx-size 8192 -fa on \
  --cache-type-k f16 --cache-type-v f16 -np 1 -b 2048 -ub 512 \
  -ot per_layer_token_embd=CPU --jinja --host 127.0.0.1 --port 8100 \
  [--spec-type draft-mtp --spec-draft-n-max 2]   # SLICE_MTP=on (default)
```

Single stream = `-np 1` (server log: `n_slots = 1`,
records/server_mtp_on_20261208.log). Chunked prefill = `-b 2048 -ub 512`
(pinned-tree semantics, cited in ENGINE-SLICE.md §2). MTP-off control drops
exactly the two `--spec-*` flags.

## Results (every number = real execution; raw records in raw/)

| Check | Result | Numbers | Stamp (UTC) |
|---|---|---|---|
| Smoke (non-stream + stream, OpenAI-compat) | **PASS** | 32 tok non-stream (1.7 s), 32 streaming deltas (1.0 s) | 17:09:32Z |
| Greedy determinism (temp 0, seed 1234, 3×64 tok, MTP-on config) | **PASS** | token-identical ×3, sha256 `e64d672fe9723c0c…` | 17:15:19Z |
| MTP-on sample (256 tok) | **PASS** | **39.6 t/s** (6471 ms); acceptance **0.655** (144/220), mean len 2.31 | 17:15:33Z |
| MTP-off control (256 tok) | **PASS** | **30.1 t/s** (8513 ms) | 17:20:37Z |
| MTP-on rep (same window, fresh server) | **PASS** | **36.9 t/s** (6934 ms); acceptance **0.655** (144/220) — identical counters | 17:24:54Z |
| MTP-off control rep | **PASS** | **31.1 t/s** (8243 ms) | 17:27:25Z |
| PPL SYCL arm (`-ngl 99`, llama-perplexity, 2×512-token chunks, -fa off) | **PASS** | **PPL 1.1030 ± 0.02441** (chunks 1.1023/1.1030), wall 31.4 s | 17:30:22Z |
| PPL reference arm (**same pinned binary**, `-ngl 0` = CPU backend) | **PASS** | **PPL 1.1028 ± 0.02427** (chunks 1.1029/1.1028), wall 52.0 s | 17:34:02Z |
| PPL comparison (harness `compare`, tol 2% rel) | **PASS** | rel_delta **0.0002**; worst per-chunk 0.0005 (chunk 1) | 17:36:25Z |
| PPL reference via dedicated `build/` (CPU-only tree) | **FAIL** (finding) | rc=1, "unknown pre-tokenizer type: 'qwen4'" — stale pre-pin build (configured 2026-12-03) | 17:32:16Z |

Raw files: `raw/smoke_20261208T170932Z.{json,md}`,
`raw/determinism_20261208T171519Z.{json,md}`,
`raw/mtp_on_20261208T171533Z.{json,md}`, `raw/mtp_off_20261208T172036Z.{json,md}`,
`raw/mtp_on_rep_20261208T172454Z.json`, `raw/mtp_off_rep_20261208T172724Z.json`,
`raw/ppl_sycl{,_raw.log,_run.log}`, `raw/ppl_cpu{,_raw.log,_run.log}`,
`raw/ppl_cpu_stalebuild_FAIL{.json,_raw.log}`,
`raw/ppl_compare_20261208T173625Z.{json,md}`,
`raw/serve_mtp_{on,on2,off,off2}.log`, `raw/server_mtp_{on,off}_20261208.log`.

## Findings

1. **MTP drafting is net-positive under the slice config in this window** —
   contradicts the pre-baked expectation. 12-07 stock measurement: 12.7 t/s
   MTP-on vs 28.8 t/s control (net-negative, draft forwards re-streaming
   mmap'd weights — Phase 1 motivation, results/2026-12-07-baseline.md).
   Today, same-window back-to-back: 39.6/36.9 t/s MTP-on vs 30.1/31.1 t/s
   control = **+23-31%**, acceptance 0.655 (144/220) on both MTP-on samples
   and both MTP-on server instances (deterministic drafting under greedy
   temp-0). Hypothesis (UNVERIFIED — needs a config A/B, not run here): the
   slice config (`-ot per_layer_token_embd=CPU`, `-ub 512`, ctx 8192,
   device-resident body) changes the draft-path economics vs the 12-07
   measurement conditions. n=2 per arm, single prompt/seed — do not
   extrapolate; the fused draft-verify kernel stays backlog regardless.
2. **Stale `build/` directory on host**: configured 2026-12-03 (pre-pin),
   cannot load the qwen4 tokenizer ("unknown pre-tokenizer type: 'qwen4'",
   records/ppl_cpu_stalebuild_FAIL.json). The dedicated CPU-only reference
   build is therefore unusable as-is; the reference arm became `-ngl 0` on
   the SAME pinned build-sycl binary (build-sycl is GGML_CPU=ON) — a
   strictly cleaner backend-only delta (same pin, same tokenizer). Spec
   updated accordingly (ENGINE-SLICE.md §5.2/§8).
3. **build-sycl binaries need the oneAPI env**: direct invocation without
   setvars fails rc=127 (libsvml.so). The harness now sources setvars
   itself (`oneapi_env()` in eval_harness.py) — first SYCL PPL launch failed
   on this before the fix.
4. **Harness fix during the run (recorded, not hidden)**: the first
   determinism run FAILed with "1 distinct token-shas" — root cause was the
   harness not sending `"return_tokens": true`, so the response `tokens`
   array was empty (server populates it only when that request field is set;
   server-schema.cpp:36-37 → server-context.cpp:2139-2141). Fixed + explicit
   FAIL branch added; re-run PASS (record above). The superseded FAIL record
   (17:11:54Z) was removed after diagnosis; the finding lives here.
5. **PPL absolute values (~1.10) are low by construction** — the fixture is
   Pride & Prejudice ch.1 (public domain, heavily represented in pretraining
   corpora). The correctness signal is the cross-backend delta (0.0002 rel),
   not the absolute PPL; no HF-transformers reference PPL exists for this
   exact text/tokenization, so none is claimed.

## What was NOT verified (and why)

- MTP-on advantage attribution to config vs window (needs config A/B; out of
  slice scope, n=2 per arm).
- Acceptance generalization: single prompt ("Count from one to forty…"),
  seed 1234, 256 tokens.
- PPL over a larger sample: 2×512-token chunks only (degraded-host time
  budget; a bigger campaign is a benchmark task, not a correctness one).
- Greedy determinism across seeds/temperatures (by definition temp-0 greedy
  only).
- The `--bench-probe` path (default OFF per spec; no campaign needed here —
  the parent's quiet-window campaign already covers bench numbers).

## Reproduction (host, from ~/arc-infer-engine-slice)

```
# serve (MTP-on slice config) — wait for "Server listening"
./scripts/engine_slice.sh serve            # or: SLICE_MTP=off ./scripts/engine_slice.sh serve
./scripts/eval_harness.py smoke --url http://127.0.0.1:8100 --out records/smoke.json --md records/smoke.md
./scripts/eval_harness.py determinism --url http://127.0.0.1:8100 --repeats 3 --n-predict 64 --out records/det.json --md records/det.md
./scripts/eval_harness.py mtp-sample --url http://127.0.0.1:8100 --log records/server.log --n-predict 256 --out records/mtp.json --md records/mtp.md
./scripts/eval_harness.py ppl --bin ~/llama.cpp_mainline/build-sycl/bin/llama-perplexity --model ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf --label sycl --ngl 99 -ot per_layer_token_embd=CPU --fa off --chunks 2 --ctx 512 --batch 512 --out records/ppl_sycl.json --md records/ppl_sycl.md
./scripts/eval_harness.py ppl --bin ~/llama.cpp_mainline/build-sycl/bin/llama-perplexity --model ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf --label ref --ngl 0 -ot per_layer_token_embd=CPU --fa off --chunks 2 --ctx 512 --batch 512 --out records/ppl_ref.json --md records/ppl_ref.md
./scripts/eval_harness.py compare --a records/ppl_sycl.json --b records/ppl_ref.json --out records/ppl_compare.json --md records/ppl_compare.md
./scripts/engine_slice.sh stop   # explicit-PID stop of the slice server
```
