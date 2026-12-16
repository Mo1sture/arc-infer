# SERVING — serving-layer design of record (Phase 2 item #3)

Spec of record for the arc-infer serving layer: **Qwen4-35B-A3B UD-IQ2_XXS**
served on the Arc Pro B50 (gpu-host) over the **Option A-lean base**
(pinned llama.cpp `b12992-1-g0570c9701`, `~/llama.cpp_mainline`), with the
engine's delta expressed as **config + policy + validation**, not as a
rebuilt HTTP server. Every non-obvious claim about the pinned tree below is
cited to `file:line` at that pin (source reads on the host, 2026-12-08);
every engine-side component is marked **BUILT** (this increment, tested),
**EXISTS** (pinned tree, cited), or **DESIGNED** (not yet built) per the
CONVERTER.md §4 honesty-ledger house pattern.

Companions: `scripts/serving_config.py` (config manager), `scripts/data/
serving_profiles/*.yaml` (declarative profiles), `scripts/serving_dev.sh`
(dev entry + handoff protocol), `scripts/test_serving_config.py` (off-host
suite). Verified-slice baseline: `docs/ENGINE-SLICE.md` + `results/
2026-12-08-engine-slice/README.md`. MTP policy source: `results/
2026-12-08-mtp-attribution/README.md`. Graph-env source: `docs/
KERNEL-FUSION.md` §2 option 3 + §6 path A (sibling kernel workstream, PR #32).

## 1. Scope

IN:  the serving architecture over the Option A-lean base (what the pinned
     llama-server provides vs what the engine adds), the serving-config
     manager + profiles (the tested increment of this PR), prefix/exact-cache
     reuse policy, context-tier policy (device KV / host RAM / SSD state),
     the MTP sampling + warmup policy contract, graph-env consumption from
     the kernel workstream's wiring, single-stream-first productization,
     health/observability wiring, the ninfer/arcint parity checklist
     (minus vision), and the host-validation handoff protocol.

OUT: the HTTP surface itself (stock llama-server — §2/§8 argue why nothing
     is rebuilt), multi-slot concurrency (single-stream-first; the
     `server/multi-slot` WARN rule is the gate; `--kv-unified` arg.cpp:1716-1720
     is the designed-later mechanism), structured-output/tool-call parity
     (Phase 2 item #4 — the surface exists, §10), vision (decision #3 open,
     excluded by the task brief), the fused draft-verify kernel (kernel
     backlog regardless of serving policy — attribution record §Implications 2),
     long-ctx (140k-180k) serving (slice-bounded ctx 8192; the kernel-side
     answer is sparse FA — QWEN4-SEMANTICS §9/§11.1, not a serving-layer item).

**Development-only increment status.** This PR lands the design of record +
the config/policy layer with an off-host-tested suite (58/58 on RPi,
`results/2026-12-08-serving-layer/`). Everything GPU-facing is **host
validation pending** — the bounded handoff protocol is §9 / `serving_dev.sh
handoff`. No host number is claimed here.

## 2. What the pinned llama-server already provides (the base)

The serving surface is NOT built by the engine — it is selected, pinned, and
policy-wrapped. Surface map at pin b12992-1-g0570c9701 (route registration:
`tools/server/server.cpp:186-234`; stream routes `:239-246`, registered at
`:607,716`; multi-model router proxies `:555-594`):

| surface | route / mechanism | citation |
|---|---|---|
| OpenAI chat/completions | `/v1/chat/completions`, `/chat/completions`, `/v1/completions`, legacy `/completion` | server.cpp:193-197 |
| OpenAI Responses API | `/v1/responses`, `/responses` | server.cpp:199-200 |
| Anthropic Messages API | `/v1/messages` | server.cpp:207 |
| Realtime (WS) / audio / TTS | `/v1/realtime`, `/v1/audio/*`, `/tts` | server.cpp:201-206 |
| Embeddings / rerank / infill | `/v1/embeddings`, `/v1/rerank`, `/infill` | server.cpp:208-215 |
| Tokenize / detemplate / count | `/tokenize`, `/detokenize`, `/apply-template`, `*/input_tokens` | server.cpp:217-226 |
| LoRA hotswap | `/lora-adapters` GET/POST | server.cpp:228-229 |
| Slot state | `/slots` GET, `/slots/:id` POST (save/restore/erase) | server.cpp:230-231 |
| Ops / introspection | `/health` (+`/v1/health`, public), `/metrics` (Prometheus), `/props`, `/models`, `/v1/models`, GCP-compat | server.cpp:186-192, 234; `--metrics` arg.cpp:3661-3667; metrics list tools/server/README.md:1246-1271 |
| MCP | `--mcp-servers-config/-json`, server-mcp | arg.cpp:3478-3486 |
| Decision API (TypeSafe) | `/v1/systemone` | server.cpp:216; server-decision.h:12-14 |
| SSE streaming | `text/event-stream`, `data:` chunks, `data: [DONE]` | server-context.cpp:5462, 5504; `stream` field server-schema.cpp:25 |
| **Resumable streams** (survive HTTP disconnect; offset replay) | `/v1/stream?conv_id=&from=N`, `/v1/streams/lookup`, DELETE | server-stream.h:14-19, server-stream.cpp:423-449, server.cpp:244-246 |
| Multi-model router + memory-based unloading | `--models-max`, `--models-memory-margin` | arg.cpp:3732-3745; server-models-sched.h:11-13; README.md:2225 |
| Chunked prefill (default behavior) | `-b`/`-ub` chunk loop over `decode()`; Qwen4 chunk equivalence via conv-state prepend | server-context.cpp:3626-3635; arg.cpp:1660-1671; common.h:480-481; qwen4exp.cpp:1483-1499 (ENGINE-SLICE §3.1) |
| Slot semantics | `-np` = server slots (default 1, common.h:484); slot state machine; slot JSON incl. `speculative` counters | arg.cpp:2531-2540; server-context.cpp:1518-1520, 147+, 846-850 |
| Cont. batching | on by default (no-op at `-np 1`) | common.h:597 |
| Prompt cache (exact prefix) | `cache_prompt` default **true**; common-prefix reuse `get_common_prefix`; stateless tasks excluded | server-task.h:80, 349-351; server-schema.cpp:33; arg.cpp:3643-3649; server-context.cpp:4100-4104 |
| KV-shift cache reuse | `--cache-reuse N` (default 0), gated on `llama_memory_can_shift` | arg.cpp:3651-3659; common.h:659; server-context.cpp:4119-4127; llama.h:848 — **gated OFF for qwen4exp, §5.3** |
| Slot state persistence (SSD tier) | `--slot-save-path` + save/restore/erase; `llama_state_seq_save_file` covers attn+recurrent+indexer state, context checkpoints, draft state | arg.cpp:3683-3692; server-context.cpp:5851-5880, 6667-6740, 3204-3260, 2819-2855, 2920-2954; llama-context.cpp:4071, 5090-5094; llama-memory-hybrid.cpp:193-196; llama-memory-hybrid-idx.cpp:254-255; llama-memory-recurrent.cpp:846-924; README.md:1272-1322 |
| KV cache types | f32/f16/bf16/f8_e4m3/q8_0/q4_0/q4_1/iq4_nl/q5_0/q5_1; `-ctk/-ctv`; draft `-ctkd`; f16 default | arg.cpp:281-292, 303-309, 2433-2455, 4173-4182; common.h:617-618 |
| Host-RAM KV tier | `-nkvo/--no-kv-offload` | arg.cpp:2411-2414 |
| Unified KV (multi-slot sharing) | `--kv-unified`, `--kv-unified-per-slot` | arg.cpp:1716-1720, 1641-1645; common.h:602, 663 |
| Weight placement | `-ot pattern=BUFT` (+parser), `--ple` extra shards | arg.cpp:2740-2744, 229-261, 3051-3060 |
| MoE expert cache (host→device) | `--moe-cache-mib` (default 0 = off), `--moe-cache-cpu-share`, `--n-cpu-moe`; `sched_copy_experts` + device hot-expert cache | arg.cpp:2764-2783, 2754-2762; llama-context.cpp:3192-3260, 596-597; llama-moe-cache.h:39-46 (QWEN4-SEMANTICS §7) |
| MTP speculation | `--spec-type draft-mtp` (head auto-loads), `--spec-draft-n-max` (default 3), acceptance log line, slot JSON counters | speculative.cpp:73-85; arg.cpp:854, 4223-4231; common.h:346-347; common.cpp:1727; server-context.cpp:831-837, 846-850 |
| Sampling (per-request + server defaults) | temperature/seed/top_k/top_p/min_p/... fields; `--temp`/`--seed` set defaults; defaults: temp 0.80, top_k 40, top_p 0.95, min_p 0.05, seed = random (LLAMA_DEFAULT_SEED) | server-schema.cpp:91-118, 179; arg.cpp:2007-2014, 1986-1991; common.h:232-243; llama.h:37 |
| Structured output / tools | `json_schema`/`grammar` request fields → GBNF; `--grammar`/`--json-schema`; tool-call grammar auto-generated | server-schema.cpp:271-307; arg.cpp:2260-2285; common.h:196-198 |
| Chat template + reasoning | `--jinja`; `--reasoning-format`; `preserve_reasoning` default-on | arg.cpp:3754, 3762-3769, 989-991, 3818-3819 |
| Load-time warmup | empty-run warmup default-on; sampler RNG reset to seeded state after | common.h:608; common.cpp:1514-1553; arg.cpp:1958-1963; server-context.cpp:1286 |
| API auth | `--api-key` / `--api-key-file` (env `LLAMA_API_KEY`) | arg.cpp:3561-3582 |

Two facts from the base shape everything below:

1. **The stock surface is a superset of the ninfer serving surface** (minus
   vision): OpenAI + Anthropic + Responses + realtime + MCP + **resumable
   streams** (a disconnect-tolerant SSE replay the reference engines do not
   publish; server-stream.h:14-19). §8 argues the engine therefore adds
   policy, not plumbing.
2. **Per-token host work is the scarce resource on this box**: 3 vCPUs,
   oversold, window-transient (docs/HOST.md), and the server path already
   costs ~20% vs equal-config llama-bench (results/2026-12-07-baseline.md
   :61,77). Every engine-side addition below is therefore launch-time or
   config-time — nothing in the per-token path.

## 3. Architecture: config-as-data

```
            ┌────────────────────────────────────────────────────────────┐
            │ scripts/data/serving_profiles/*.yaml   (the launch surface │
            │  as data: model+placement, server geometry, MTP, sampling  │
            │  policy, warmup, context tiers, env policy — all cited)    │
            └───────────────┬────────────────────────────────────────────┘
                            │ load + strict schema + policy rules
                            ▼
            ┌────────────────────────────────────────────────────────────┐
            │ scripts/serving_config.py   validate │ build │ self-check  │
            │  • ERROR/WARN rules, each carrying its pin citation        │
            │  • flag lint vs scripts/data/pinned_server_args.json       │
            │    (534 flags @ b12992 — no invented flags)                │
            │  • deterministic build → {argv, env, request_policy,       │
            │    warmup, notes, warnings}                                 │
            └───────────────┬────────────────────────────────────────────┘
                            │ argv (NUL-safe) + env policy + plans
                            ▼
            ┌────────────────────────────────────────────────────────────┐
            │ scripts/serving_dev.sh  validate│--print-cmd│serve│smoke│  │
            │  stop│handoff│test — preflight, explicit-PID launch,       │
            │  /health gate, warmup-lead fire, env-policy apply          │
            │  (caller-set knobs win → A/B arms), SSD-dir create         │
            └───────────────┬────────────────────────────────────────────┘
                            ▼
                 llama-server (stock, pinned)  ←── eval_harness.py
                 (serve/smoke/determinism/mtp-sample records, §2 surface)
```

Layering rules (enforced by the schema, tested):

- **The profile is the only launch surface.** Shell scripts construct from
  the config manager (`serving_dev.sh` calls `serving_config.py build`);
  they do not re-state flags. The verified engine-slice launcher
  (`engine_slice.sh`, engine-slice workstream) stays untouched; the
  `slice-parity` profile + test are the regression anchor tying the two
  together (§4.3).
- **Strict schema**: unknown keys at any level are ERRORs (typo guard);
  missing sections/keys ERROR; value domains are the pin's own sets
  (KV types arg.cpp:281-292, speculative types speculative.cpp:73-85,
  `-fa` arg.cpp:1746-1758).
- **Policy rules carry citations.** Every ERROR/WARN message names the
  file:line or record that justifies it — the rule table is documentation.
- **Determinism**: same profile → byte-identical build (test-asserted), so
  launch plans are reviewable diffs and the parity check is meaningful.
- **Honest status fields**: env knobs carry `status: pending|validated|
  rejected`; a `pending` knob enabled at `1` WARNs (§7). Nothing validated
  is claimed without a record behind it.

## 4. The serving-config manager (BUILT — this increment)

### 4.1 What it is

`serving_config.py` (stdlib + pyyaml; both present on RPi and host — host
pyyaml 6.0.3 verified 2026-12-08): `validate` (strict schema + policy rules,
ERROR-blocking / WARN-noting, `--json` machine output), `build` (launch
plan: argv / env / request_policy / warmup / notes / warnings, `--json` or
NUL-stream for shell), `self-check` (15 internal checks, no GPU/files).
Profiles live in `scripts/data/serving_profiles/`:

- **`slice-parity.yaml`** — reproduces the VERIFIED engine-slice config of
  record (ENGINE-SLICE §4) exactly: regression anchor, not a recommendation.
  Its per-request sampling pinning (harness sends temp0/seed1234/
  cache_prompt=false) and no-warmup-lead posture are kept, so the built argv
  is byte-identical to `engine_slice.sh --print-cmd` (test-asserted, §4.3);
  the `spec/warmup-lead` WARN is the policy layer correctly noting the
  deviation from serving posture.
- **`serving-dev.yaml`** — the productized single-stream serving profile:
  slice base + server-side sampling pins + warmup lead + graph-env policy
  slot (pending) + SSD state tier + `/metrics`. Port 8120 (avoids slice
  8100, user service 8081, probes 8099).

### 4.2 Policy rules worth naming (full table = the module's rule ids)

| rule | severity | basis |
|---|---|---|
| `spec/sampling-pin` | ERROR | MTP-on requires temp/seed pins in the policy — stock MTP is bimodal; measured healthy runs are greedy (attribution record §Implications 1) |
| `spec/warmup-lead` | WARN | MTP-on without the throwaway warmup lead — E3's rising within-session trend is a mitigation LEAD, unverified (§6) |
| `tiers/cache-reuse-gate` | ERROR on qwen4exp / WARN elsewhere | `--cache-reuse` KV-shift is gated off for this model — §5.3 citation chain |
| `tiers/ssd-needs-path` | ERROR | slot save/restore error without `--slot-save-path` (server-context.cpp:5854-5856; arg.cpp:3687-3692 requires an existing dir) |
| `tiers/host-kv` | WARN | `-nkvo` moves KV to host RAM — per-token KV reads cross PCIe (arg.cpp:2411-2414; QWEN4-SEMANTICS §9) |
| `server/multi-slot` | WARN | `-np > 1` WITHOUT an explicit `ctx_per_slot` — the server splits `--ctx-size` across slots (per-slot = ctx/np, MEASURED: results/ngram-product/ campaign N attempt-1); the per-slot geometry must be reviewable at build time (batch-first design §1.3). A consistent `ctx_per_slot` silences it — multi-slot is the delivered batch family, not a future item |
| `server/ctx-split` | ERROR | `ctx_size != ctx_per_slot x n_parallel` — the measured ctx-split semantics (per-slot = ctx/np) made explicit: the batch family's highest-value schema addition (design §1.3; serving-profile-design.md §3.2) |
| `spec/long-ctx-budget` | ERROR | `ctx_size` beyond the measured servable total-KV frontier for the KV tier (f16 262,144 / q8_0 286,720 / q4_0 393,216; results/sparse-fa-w4-ext/FRONTIER-MAP.md + results/kv-quant/ + results/kv-q4/ via design §1.3). ctx_size is the TOTAL (np factor included). Beyond the frontier = the honest wall — no extrapolation |
| `spec/ngram-params` | ERROR | ngram param sanity: ints >= 1, `n_min <= n_max`, params only on ngram-mod (the `--spec-ngram-mod-*` family, arg.cpp:4367-4387) — serving-profile-design.md §2.3 |
| `spec/preset-conflict` | ERROR | `spec_preset` + explicit ngram params in one profile — single-source the preset (the builder emits the tree's self-contained `--spec-default`, arg.cpp:4847-4856; restating 24/48/64 in two places is the drift class) |
| `spec/preset-value` | ERROR | `spec_preset` other than `default` — the only tree preset is `--spec-default` |
| `spec/warm-map-disclosure` | WARN | ngram-spec profile on a persistent instance: disclose the first-request (cold map) vs steady-state (warm map) split — the map is per-instance state; cold first-request is NEGATIVE at every measured size (results/ngram-product/README.md campaign L finding 2; design §2.3 item 4) |
| `spec/json-collapse-note` | WARN | JSON-tool-call-heavy endpoint + ngram spec: the collapse class (+2.33% neutral, acceptance 0.500; escape-token class-break #33299 = the follow-up lever); detection heuristic acceptance < 0.6 OR mean draft < 8 tok with no speedup (HEURISTIC label) |
| `spec/first-request-stamp` | WARN | measurement/harness runs on ngram-spec profiles must stamp map state per request (cold rep-1 vs warm rep-2+ — the request body + map warmth are experimental variables) |
| `spec/moe-draft-length` | INFO | MoE draft-length guidance (dispatch-bound): LONGER drafts win — measured n_max 64 (+251.6%) > 48-k4v (+177%) > 7 (+62.5%); the def preset (24/48/64) is the product preset (results/ngram-product/README.md campaign S) |
| `sampling/cache-prompt` | WARN | cache_prompt_default=true + MTP-on: fine for serving; measurement/determinism runs must send `cache_prompt=false` per request (ENGINE-SLICE §5.1) |
| `sampling/stamp-fields` | WARN | stamp_fields must cover temperature/seed/cache_prompt/n_predict — the request body is an experimental variable (attribution §Implications 4) |
| `env/pending-enable` | WARN | enabling a `status=pending` knob (§7) |
| `model/ple-convention` | WARN | Qwen4 profile without `per_layer_token_embd=*` override — serving convention (ENGINE-SLICE §3.4) |
| `lint/invented-flag` | ERROR | every constructed flag must exist in the 534-flag pinned table (provenance-stamped; re-extract per engine pin — same rule as the type-size table, CONVERTER.md §Open items #3) |
| schema/batch/kv-type/spec-type/fa/port rules | ERROR | pin's own value domains + geometry sanity (`-ub ≤ -b`, ≥32 BLAS floor common.h:480-481, KV types arg.cpp:281-292, spec types speculative.cpp:73-85, `-fa` arg.cpp:1746-1758) |

### 4.3 The parity anchor (why this is trustworthy)

`t_slice_parity` (test suite) builds `slice-parity` and runs
`engine_slice.sh --print-cmd` (off-host, `NO_SETVARS=1`) and asserts the
argv are **identical** (modulo `$MODEL`/`$BIN` path expansion). The config
manager therefore cannot drift from the verified slice command silently —
the same command that produced the host-verified determinism/PPL/MTP records
(results/2026-12-08-engine-slice/) is reproducible from the declarative
layer. Suite status: **105/105 PASS, RPi-native (aarch64), no GPU** — the
batch-first family (serve-batch-echo/long/140k/deep/wide + the ctx-split,
ngram-preset, guardrail, and long-ctx-budget rules) extended the suite from
its 58/58 stamp (results/2026-12-08-serving-layer/); self-check 18/18.

## 5. Context tiers + cache reuse (exists vs designed)

### 5.1 Tier map

| tier | mechanism | state | citation / policy |
|---|---|---|---|
| device KV | KV on device at `-ngl 99`; f16 default; quantized KV types available; Hadamard K/V rotation switches on with quantized caches | **EXISTS** | common.h:617-618; arg.cpp:281-292, 2433-2455; llama-kv-cache.cpp:311-340 (QWEN4-SEMANTICS §6). Sizing: KV+indexer ≈ C × 25 KiB (~0.26 GiB @8k, ~3.5 GiB @140k) + SSM states 30 × 2 MiB × n_seq + conv/PLE histories (QWEN4-SEMANTICS §7) |
| host-RAM weights (PLE) | PLE table host-resident, lazy row-reads | **EXISTS + IN USE** | `-ot per_layer_token_embd=CPU` (arg.cpp:2740-2744) + TENSOR_READ_LAZY >4 GiB auto-lazy (llama-model-loader.cpp:1185-1210; QWEN4-SEMANTICS §7/§10); both profiles set it |
| host-RAM KV | `-nkvo/--no-kv-offload` keeps KV in host RAM | **EXISTS — policy: off at bounded ctx** | arg.cpp:2411-2414. Per-token dense-FA KV reads are n_kv × 20 KiB (2.7 GiB/token @140k, QWEN4-SEMANTICS §9) — crossing PCIe per token is only sound for contexts that exceed the device at low concurrency. `tiers/host-kv` WARN is the policy gate |
| SSD state (conversation checkpoints) | slot save/restore/erase to `--slot-save-path`; covers attn+recurrent+indexer state, context checkpoints, draft state | **EXISTS (mechanism) — BUILT (policy wiring)** | arg.cpp:3683-3692; server-context.cpp:5851-5880, 6667-6740, 3204-3260; llama_state_seq_save_file llama-context.cpp:5090-5094; hybrid state_write llama-memory-hybrid.cpp:193-196 + hybrid-idx :254-255 + recurrent :846-924; checkpoints server-context.cpp:2819-2855; draft :2920-2954. serving-dev wires `slot_save_path`; `serving_dev.sh serve` creates the dir (server requires it to exist, arg.cpp:3687-3692). **Automatic tier migration (evict/restore hot conversations) = DESIGNED, not built** |
| MoE expert cache (host→device) | `--moe-cache-mib` / `--moe-cache-cpu-share` / `--n-cpu-moe`; per-split expert upload + device hot-expert cache + CPU-compute share for misses | **EXISTS — policy: off (default 0)** | arg.cpp:2764-2783; llama-context.cpp:3192-3260; llama-moe-cache.h:39-46 (QWEN4-SEMANTICS §7). UD body fits the device (10.78 GiB VRAM of 16.7, QWEN4-SEMANTICS §7) → not needed for the target model; the Phase-3 MoE-beyond-VRAM path |
| long-ctx KV | 140k-180k user range (MODEL.md) | **DESIGNED (kernel-side first)** | dense-FA KV read wall 2.7 GiB/token @140k (QWEN4-SEMANTICS §9) — sparse-gather FA (fattn-sparse prototype, §11.1) is the answer; serving-side ctx tiering is a later item, slice stays ctx-bounded |

### 5.2 What "context tiers" means here (honest scoping)

The PLAN item says "context tiers (device KV + host RAM/SSD state)". The
pinned tree already provides **all three mechanisms** (§5.1): device KV by
placement, host-RAM KV via `-nkvo`, SSD state via slot save/restore. What
did NOT exist is (a) the **policy** saying when each tier is sound on this
model/host (now encoded as validated rules + profile fields), and (b)
**automatic migration** between tiers (DESIGNED: an eviction/restore policy
over the slot-state file API — needs host-measured restore latencies and a
conversation-lifecycle owner; not this increment).

### 5.3 The qwen4exp cache-reuse gate (FINDING — engine-work item)

Prefix reuse splits into two mechanisms with different availability on this
model:

- **Exact common-prefix reuse (`cache_prompt`, default-on): WORKS.** The
  server reuses previously computed tokens common to a new prompt via
  `get_common_prefix` (server-context.cpp:4100-4104); stateless tasks
  (embedding/rerank) are excluded by design (server-task.h:349-351).
- **KV-shift chunk reuse (`--cache-reuse N`): GATED OFF for qwen4exp.**
  The server computes `can_cache_reuse = llama_memory_can_shift(mem) &&
  !has_mtmd` and warns+ignores when false (server-context.cpp:4119-4127).
  The chain at this pin: qwen4exp always builds `llama_memory_hybrid_idx`
  (qwen4exp.cpp:466-470) → hybrid `get_can_shift` delegates to the attention
  side (llama-memory-hybrid.cpp:136-139) → `llama_kv_cache::get_can_shift`
  returns false when `n_pos_per_embd() > 1` (llama-kv-cache.cpp:1244-1252)
  → qwen4exp rope is IMROPE (llama-model.cpp:3983-3989) → `n_pos_per_embd()`
  = GGML_MROPE_SECTIONS = 4 (llama-hparams.cpp:300-303; ggml.h:83). The
  recurrent side would allow shifting (llama-memory-recurrent.cpp:781-784)
  but the gate reads the hybrid's attn delegate.

Consequence (encoded as the `tiers/cache-reuse-gate` ERROR rule): profiles
for this model must keep `kv_shift_chunks: 0` — a nonzero value would be
silently ignored at runtime with a server-side warning. **Engine-work
items, both upstream-shaped, neither blocking serving:** (1) a can_shift
implementation for IMROPE hybrid models (the K-shift path would need
per-section position handling — llama-kv-cache.cpp:2255 serves the
indexer-KV K-shift via `get_rope_params_indexer`, QWEN4-SEMANTICS §6);
(2) an upstream issue documenting the gate for Qwen4-class models. Until
one lands, exact-prefix reuse + SSD checkpoints carry the reuse story.
Runtime confirmation of the gate (server log warning line) is a handoff
protocol step (§9 step 6 note).

### 5.4 Single-stream-first productization

`-np 1` is the productized posture (slot semantics: ENGINE-SLICE §3.2;
cont-batching default-on is a no-op at one slot, common.h:597). Multi-slot
is designed-later: `--kv-unified` + `--kv-unified-per-slot` exist
(arg.cpp:1716-1720, 1641-1645; common.h:602, 663) and the `server/multi-slot`
WARN rule flags any profile that leaves the posture without saying so.
Rationale: the measured host truth is a 3-vCPU shared box where the
per-token host loop is the contention bottleneck (HOST.md) — concurrency
policy needs its own measurement campaign (batch-vs-concurrency policy is
Phase 3, PLAN.md), not a serving-layer assumption.

### 5.5 Health / observability (BUILT — wiring)

- `/health` gate in `serve` (bounded 600 s, pid-death detection —
  engine_slice.sh pattern); `/metrics` enabled in serving-dev
  (arg.cpp:3661-3667; server.cpp:188); `/props`, `/slots` for runtime
  introspection (server.cpp:189-190, 230).
- MTP acceptance: server log line parsed by `eval_harness.py
  parse_acceptance` (server-context.cpp:831-837 format); slot JSON
  speculative counters (server-context.cpp:846-850).
- Stamped records: every harness command emits verdict-schema-v1.0 JSON
  (+md) — ENGINE-SLICE §6 contract, reused unchanged.
- Warmup lead outcome logged to `$OUT_DIR/warmup.log` (serving_dev.sh).
- Env-knob status tracking (§7) makes "who validated this knob" a data
  field instead of tribal knowledge.

## 6. MTP sampling + warmup policy (the attribution-record contract)

Source of record: `results/2026-12-08-mtp-attribution/README.md` — stock
MTP is **bimodal**: 9/9 healthy runs 2026-12-08 (+18-52% over controls,
acceptance 0.52-0.80) vs two historical collapses (~0.4×) sharing only
GPU-state-anomaly context (post-unbind/bind recovery; post-7.5h-idle);
mechanism UNVERIFIED. Config, window, sampling/trajectory, and
fresh-server-first-gen were all ruled out (E1-E3). The serving stopgap the
record prescribes, and where each piece lands:

| policy piece | landing | state |
|---|---|---|
| pinned sampling temp0/seed1234 | server-side defaults `--temp 0 --seed 1234` (arg.cpp:2007-2014, 1986-1991) via `sampling_pins: true`; per-request override stays possible | **BUILT** (serving-dev profile; `spec/sampling-pin` ERROR rule makes the pin mandatory for MTP-on profiles) |
| request body = stamped experimental variable | `request_policy` block in every build plan: pins + `stamp_fields` (temperature/seed/cache_prompt/n_predict) + policy note; `sampling/stamp-fields` WARN rule | **BUILT** (attribution §Implications 4: E2 showed sampling params change the economics — record them with every MTP measurement) |
| throwaway warmup lead | `warmup.mtp_lead` (32 tok, throwaway, fired by `serving_dev.sh serve` after /health, before real traffic; logged to warmup.log) | **BUILT** (mechanism); mitigation efficacy **UNVERIFIED** — E3's rising within-session trend (35.8→45.5 t/s) is a lead, not a fix; `spec/warmup-lead` WARN keeps the deviation visible |
| tail-risk note | carried in `request_policy.tail_risk` + profile notes: collapse mode is real but unexplained; avoid first-MTP-after-long-idle / post-device-reset contexts; fused draft-verify stays backlog regardless (engine-controlled draft path would be collapse-immune — attribution §Implications 2) | **BUILT** (policy text, cited) |
| measurement-run posture | determinism/harness runs send `cache_prompt=false` + explicit temp0/seed per request (eval_harness `run_greedy`); `sampling/cache-prompt` WARN documents the split between serving posture (reuse-on) and measurement posture (reuse-off) | **EXISTS** (harness) + **BUILT** (rule) |
| collapse repro protocol | optional, monitored window only: xe unbind/bind → first MTP gen (attribution §Repro); NOT part of the serving handoff (GPU-state mutation, wedge-recovery risk — skill pitfalls) | **DESIGNED** (documented, deliberately not automated) |

The load-time warmup run (common.cpp:1514-1553, default-on, sampler RNG
reset to the seeded state afterwards) is a **different** warmup — it primes
compute buffers at model load and does not exercise the draft path; the
`mtp_lead` exists because of that gap. Both are recorded in the plan
(`warmup.server_warmup` vs `warmup.mtp_lead`) so nobody conflates them.

### 6.1 Determinism caveat (product contract, 2026-12-09)

Bit-exact greedy serving **with MTP-on is currently UNAVAILABLE**. The
fixture-protocol determinism probes (quiet campaign 2026-12-09, record
§6.5-6.7) diverged 3/3 on the patched tree in BOTH configs (slice-parity +
serving-dev; quiet window), while the stock 12-08 pin (0570c9701) proved
INTERMITTENT: PASS 3/3 identical, then DIVERGED 3/3 ten minutes later under
the same protocol/window class → fp/race class; the build axis is
directional-not-decisive (per-patch bisect campaign DEFERRED by user
decision 2026-12-09 — the host stock worktree + warm ccache keep a later
campaign cheap; revisit at a phase boundary if the fused draft-verify
kernel does not land first). **Product contract until then:
determinism-sensitive serving = MTP-OFF (the only stable cell per record
§6.7); MTP-on = best-effort** — healthy-mode acceptance 0.775-0.788 @
47 t/s serving decode, and the sampling-pin / warmup-lead / tail-risk
policies above govern MTP-on posture; pinning sampling cannot make MTP-on
bit-exact. MTP-off keeps the greedy-determinism contract recorded in
ENGINE-SLICE (caveat 2).

## 7. Graph-env consumption (the sibling wiring)

The kernel workstream (PR #32, `docs/KERNEL-FUSION.md`) measured SYCL graph
capture env-only: `GGML_SYCL_ENABLE_GRAPH=1` = **+10-15% tg128** on the UD
bench path (A-B-A, n=2/arm, quiet window; ggml-sycl.cpp:442 env gate,
compiled GGML_SYCL_GRAPH=ON), with integration path A = "env-var now … in
serve/bench configs; validate VAL + engine-slice; **re-validate on serving
before flipping any default**" (§6). Limits carried: the CPU-split MoE chain
fragments capture per split (§1.3) and shape churn forces re-finalization
(§2 option 3).

> **UPDATE 2026-12-09 (results/2026-12-09-quiet-campaign/ §6.8):** the
> +10-15% bench claim is **REFUTED** — verdict-grade re-measure: serving
> graph A/B +1.29% NEUTRAL, VAL bench −0.3% NEUTRAL, UD bench graph_ratio
> −1.1% (the earlier +10-15% was window-inflation in the dispatch-starved
> era). Graph capture stays default-OFF on every measured surface; the
> persistent-kernel prototype (PR #94, GO) is the dispatch-elimination path
> forward (docs/ARCHITECTURAL-RETHINK-20261212.md §3).

Serving consumption (BUILT):

- **Env allowlist with pin citations** (`ENV_KNOBS` in serving_config.py):
  only knobs the engine workstream has measured/documented may appear in a
  profile — `GGML_SYCL_ENABLE_GRAPH`, `GGML_SYCL_BMG_VRAM_CHECK`
  (ggml-sycl/common.cpp:152-186), `GGML_SYCL_SPARSE_FA` (QWEN4-SEMANTICS
  §9/§11.1). Unknown knob → ERROR (`env/unknown-knob`); value/status domain
  enforced (`env/value`, `env/status`).
- **Status field** `pending|validated|rejected` per knob: serving-dev sets
  `GGML_SYCL_ENABLE_GRAPH: {value: "1", status: pending}` → the
  `env/pending-enable` WARN fires on every validate/build until the
  serving-side A/B (§9 step 5) passes and the status flips. The flip is a
  one-line profile edit + commit — validation state is versioned data.
- **Apply-with-override semantics** (`serving_dev.sh export_env_policy`):
  the plan's values are exported at launch, but a knob **already set in the
  caller's environment wins** (reported, never silent) — that is how the A/B
  control arm runs: `GGML_SYCL_ENABLE_GRAPH=0 ./scripts/serving_dev.sh
  serve`. Tested both directions (suite: `export_env_policy` cases).

## 8. The OpenAI-compat proxy: argued AGAINST (decision of record)

Candidate B in the task brief was "a thin OpenAI-compat proxy/wrapper … only
if it adds real engine value beyond stock llama-server (probably NOT —
argue it either way)". The argument, both ways:

**For (the case a proxy makes):** request-body policy injection (force
temp0/seed1234 regardless of client), cross-model fan-out, non-OpenAI client
surfaces, cache-tier routing at request time.

**Against (the verdict):**

1. **Nothing to wrap.** The stock surface already is the target surface —
   and broader (§2): OpenAI chat/completions/responses/embeddings/rerank,
   Anthropic messages, realtime WS, MCP, LoRA hotswap, **resumable streams**
   (server-stream.h:14-19 — disconnect-tolerant SSE with offset replay,
   which no reference engine publishes), plus the multi-model router with
   memory-based unloading already in-tree (server-models-sched.h:11-13;
   arg.cpp:3732-3745). A proxy re-states what exists and inherits its
   maintenance surface.
2. **It sits in the per-token host path on the scarcest resource.** A
   userspace proxy adds a hop + its own per-token scheduling/serialization
   on a 3-vCPU oversold box (HOST.md) where the server path already costs
   ~20% vs bench (results/2026-12-07-baseline.md:61,77) and where the
   ~1,900-dispatch/token host loop is what contended windows bite
   (HOST.md; KERNEL-FUSION §1.3). Every engine-side win on this box comes
   from REMOVING host work (fusion, graph capture), not adding a layer.
3. **The real policy value is launch-time, not request-time.** Sampling
   pins, warmup lead, tail-risk carrying, tier placement, env-knob status —
   all belong in the config layer where they are versioned, validated, and
   testable off-host (§4/§6/§7). Request-time enforcement of sampling pins
   is available stock (server defaults, arg.cpp:2007-2014/1986-1991) and
   the stamping discipline is a harness/record contract, not a proxy job.
4. **The one genuine request-time need has an in-tree answer.** Cross-model
   routing = the existing router (`--models-max`); client-surface gaps
   (Anthropic etc.) = already routed (server.cpp:207).

**Verdict: NO proxy in Phase 2.** Revisit only if (a) the engine grows a
native scheduler/sampler the stock HTTP surface cannot express (Phase 3+
candidate, Option-C-shaped), or (b) a required client surface is missing
from §2. Until then the "serving layer" is: stock server + declarative
config/policy + validation + handoff protocol — the smallest surface that
carries the engine's actual contributions.

## 9. Host-validation handoff protocol (bounded commands)

For the parent / a follow-up child once the GPU frees (sibling engine-op
owns it during this session). Executable form: `./scripts/serving_dev.sh
handoff`; doc form below. Window discipline applies throughout (sha_probe
before/after — quiet ~5-6 s vs contended 9-16 s, HOST.md; same-window A/B
only; stamp every run per results/2026-12-08-postreboot-baseline).

```bash
# 0. health probe (before) — mtp_ab_probe.sh:28-33 pattern
dd if=/dev/zero of=/dev/shm/t1g bs=1M count=1024 2>/dev/null
{ /usr/bin/time -f "%e %U %S" sha256sum /dev/shm/t1g; } 2>&1 >/dev/null
rm -f /dev/shm/t1g

# 1. dry-run parity (off-host OK; on host it stamps the config of record)
./scripts/serving_dev.sh validate
./scripts/serving_dev.sh --print-cmd        # review constructed command + env policy

# 2. serve + smoke (bounded; ~2-4 min incl. model load; fires the warmup lead)
./scripts/serving_dev.sh serve               # profile serving-dev, port 8120
./scripts/eval_harness.py smoke --url http://127.0.0.1:8120 --n-predict 32 \
    --out /tmp/serving_smoke.json --md /tmp/serving_smoke.md

# 3. determinism (serving stability requirement — ENGINE-SLICE §5.1 pattern)
./scripts/eval_harness.py determinism --url http://127.0.0.1:8120 \
    --repeats 3 --n_predict 64 --out /tmp/serving_det.json --md /tmp/serving_det.md

# 4. streaming check — smoke's stream:true leg covers it (SSE deltas + [DONE]
#    printed by eval_harness cmd_smoke); optionally confirm resumable-stream
#    behavior manually: GET /v1/stream?conv_id=<id>&from=0 (server-stream.cpp:423-449)

# 5. graph-env A/B (serving-side validation of GGML_SYCL_ENABLE_GRAPH —
#    flips the profile env status pending→validated; same-window A-B-A):
#    a) serve WITH plan env (graph=1): one 256-token greedy generation
#       (temp0/seed1234/cache_prompt=false), record t/s from response timings
#       + draft acceptance from the server log (eval_harness mtp-sample --log)
#    b) GGML_SYCL_ENABLE_GRAPH=0 ./scripts/serving_dev.sh serve   (caller wins, §7)
#       same generation
#    c) repeat (a). PASS bar: graph arm >= control arm (the bench claim is
#       +10-15%; the serving-path CONFIRMATION is the gate, not the number).
#       Watch for topology re-finalization churn under shape churn
#       (KERNEL-FUSION §2 option 3 limits).

# 6. MTP sampling-policy check (the §6 contract, end-to-end):
./scripts/eval_harness.py mtp-sample --url http://127.0.0.1:8120 \
    --log ~/arc-infer-serving/server.log --n_predict 256 \
    --out /tmp/serving_mtp.json --md /tmp/serving_mtp.md
#    stamp temperature=0/seed=1234/cache_prompt=false/n_predict=256 with the
#    record (request body = experimental variable). While here: confirm the
#    §5.3 gate empirically — a control serve with --cache-reuse 256 should log
#    "cache reuse is not supported - ignoring" (server-context.cpp:4124-4126).

# 7. SSD state tier round-trip (slot save/restore — §5.1):
#    CONTRACT (pinned tree, derived 2026-12-09): action = QUERY param —
#    post_slots reads get_param("action") = query+path params ONLY
#    (server-context.cpp:5868; a body "action" answers 400 "Invalid
#    action", :5881); filename = JSON body field for save/restore
#    (:6667-6740, validated, joined onto --slot-save-path); erase takes
#    NO body (:6740). Server must run with --slot-save-path (:5853).
curl -s http://127.0.0.1:8120/slots | head -c 400
curl -s -X POST 'http://127.0.0.1:8120/slots/0?action=save' -H 'Content-Type: application/json' \
    -d '{"filename":"handoff_state.bin"}'
curl -s -X POST 'http://127.0.0.1:8120/slots/0?action=erase'
curl -s -X POST 'http://127.0.0.1:8120/slots/0?action=restore' -H 'Content-Type: application/json' \
    -d '{"filename":"handoff_state.bin"}'   # save -> erase -> restore; confirm the prompt state round-trips

# 8. health probe (after — re-run step 0) + stop; record under
#    results/<date>-serving-validation/ with the stamp convention.
./scripts/serving_dev.sh stop
```

Bounded by construction: single server instance per step, explicit-PID stop
(never pkill), generations ≤ 256 tok, one A-B-A env arm, no campaigns.
What a PASS here does NOT cover: multi-slot concurrency, long-ctx tiers,
automatic tier migration, structured-output parity (item #4), vision.

## 10. ninfer/arcint parity checklist (minus vision)

Feature → where it lands → status. Sources: RESEARCH.md §5.2 (ninfer-amd
parity list), §5.3 (arcint serving layer), §6 (ninfer upstream). Vision is
excluded by decision #3 (open); multimodal support exists in the tree
(`-mmproj`, server README) but is unscoped for this engine.

| feature | reference | where it lands | status |
|---|---|---|---|
| OpenAI Chat/Completions API | ninfer §6 | server.cpp:193-197 | **EXISTS — verified** (slice smoke, results/2026-12-08-engine-slice) |
| OpenAI Responses API | ninfer-amd §5.2 | server.cpp:199-200 | EXISTS — untested on this model |
| Anthropic Messages API | ninfer-amd §5.2 | server.cpp:207 | EXISTS — untested |
| Streaming (SSE) | all | server-context.cpp:5462,5504 | **EXISTS — verified** (slice smoke stream leg) |
| Resumable streams (disconnect-tolerant) | — (beyond reference set) | server-stream.h:14-19; server.cpp:244-246 | EXISTS — untested (handoff §9 step 4 optional) |
| Tools / function calling | ninfer §6, arcint §5.3 | tool-call parsing: chat-auto-parser-generator.cpp:66-107/301-370 + chat-peg-parser.cpp:651-726 (grammar+parser); server-chat.cpp:690-717 + server-task.cpp:163-220/416 (OAI response + SSE deltas); grammar type common.h:193-199; request fields server-common.cpp:1628-1635; ~~server-tools.cpp~~ = MCP/shell tool-EXECUTION suite (server.cpp:313-323), NOT the function-call path (citation corrected, item #4 F6) | **EXISTS — PARITY VERIFIED** (item #4, 2026-12-09: T6/T13/T15 live PASS; required=soft-enforced F2; results/structured-output-parity/) |
| Structured output (JSON/JSON-Schema/grammar) | ninfer-amd §5.2 (JSON/JSON-Schema/EBNF/regex/literal) | server-schema.cpp:271-308 (json_schema→GBNF, grammar field); arg.cpp:2259-2299 (--grammar/--json-schema); json-schema.cpp:86-315 + json-schema-to-grammar.cpp:407-435/1047-1100 (keyword coverage, pattern subset, error/warn paths); GBNF: llama-grammar.cpp:741-763/1550-1611; sampling.cpp:276-288 | **EXISTS — PER-FORMAT PARITY VERIFIED** (item #4): JSON/JSON-Schema/enum-literal PARITY (live); EBNF/regex = **mapped-only** (GBNF `::=` dialect is stricter than EBNF; regex only via anchored schema `pattern`, unsupported patterns silently relax F4) — results/structured-output-parity/ |
| MTP speculation, model's own head | ninfer §6 (MTP 1-5), arcint §5.3 | `--spec-type draft-mtp` speculative.cpp:76; common.cpp:1727 | **EXISTS — verified** (acceptance 0.655, ENGINE-SLICE record) + **BUILT** policy (this increment, §6) |
| DFlash2 adaptive speculation (1-15) | ninfer §6, ninfer-amd §5.2 | type exists (`draft-dflash2` speculative.cpp:79) but NO companion weights for this model | **N/A** — no artifact; revisit only with a DFlash2-class companion |
| Prefix caching, Device/RAM/SSD tiers | ninfer §6 ("shared-prefix caching with Device/Host State+KV retention tiers"), ninfer-amd §5.2 | exact prefix: server-context.cpp:4100-4104 (default-on); KV-shift: gated §5.3; SSD: slot save/restore server-context.cpp:5851-5880; RAM: `-nkvo` arg.cpp:2411-2414 | **PARTIAL**: mechanisms EXISTS; policy **BUILT** (tiers + rules); KV-shift on qwen4exp = **engine-work item** (§5.3); automatic tier migration = **DESIGNED** (§5.2) |
| Conversation checkpoints / resume instead of re-reading | arcint §5.3 | slot save/restore + checkpoints (server-context.cpp:2819-2855, 5851-5880) | **EXISTS** (mechanism) — **BUILT** (policy wiring: slot_save_path in profile, dir created at serve) |
| Prometheus metrics | ninfer-amd §5.2 | `--metrics` arg.cpp:3661-3667; /metrics server.cpp:188; README.md:1246-1271 | **EXISTS — BUILT** (enabled in serving-dev profile) |
| Perplexity scoring | ninfer §6 | engine-side: eval_harness.py `ppl` (verified 1.1030 vs 1.1028 ref, ENGINE-SLICE record) | **EXISTS** (harness, not server route) |
| Chat templates + reasoning preservation | arcint §5.3 | `--jinja` arg.cpp:3754; reasoning-format :3762-3769; preserve_reasoning default-on :989-991 | EXISTS — `--jinja` in both profiles; reasoning parity untested |
| Sampler chain / sampling controls | arcint §5.3 | server-schema.cpp:91-118,179; common.h:232-243 | EXISTS |
| Named lanes | arcint §5.3 | no direct analog; server slots are the analog | **N/A / DESIGNED** (single-stream-first; multi-slot = later item, §5.4) |
| Startup-fixed capacity 1-8 active requests | ninfer §6 | `-np` slots (arg.cpp:2531-2540) | EXISTS — policy: `-np 1` first (§5.4) |
| CUDA-Graph decode (graph-captured step) | ninfer §6 | SYCL graph capture, env-gated ggml-sycl.cpp:442; +10-15% tg128 bench claim REFUTED 2026-12-09 (quiet re-measure: −1.1% UD / +1.29% serving — §7 UPDATE) | **EXISTS (env) — BUILT (consumption, §7)**; default-OFF stands (all measured surfaces neutral); persistent-kernel path forward (PR #94 GO) |
| Artifact format (.ninfer v3: weights+config+tokenizer+template) | ninfer §6 | GGUF-compatible decided (PLAN decision log 2026-12-08); converter = Phase 2 item #1 (CONVERTER.md, artifact-first) | separate workstream — converter gates BUILT, HF→GGUF stages DESIGNED |
| LQ4 / NVFP4 / TurboQuant weight+KV formats | ninfer-amd §5.2 | N/A on BMG: no native BDPAS — software decomposition spills (RESEARCH §2.1, triton-xpu #5634 closed "not worth the effort") | **N/A by architecture** — GGUF IQ-family + quantized-KV types (arg.cpp:281-292) are the B50-native menu |
| Vision (image-text-to-text) | ninfer §6, ninfer-amd §5.2 | — | **OUT** (decision #3 open; excluded by task brief) |

Net read: the parity gap that is REAL and engine-side is narrow — KV-shift
reuse on qwen4exp (§5.3), automatic tier migration (§5.2), and the kernel
backlog (fusion / graph capture / fused draft-verify / sparse FA). Structured-
output/tool parity was VERIFIED 2026-12-09 (item #4): the residual is config/
policy/validation rules only (results/structured-output-parity/ README §7 G1-G6;
zero kernel work). Everything else on the reference feature lists is either stock
in the pinned tree (cited above) or architecturally N/A on BMG.

## 11. Honesty ledger (exists / built / designed)

| component | state | evidence |
|---|---|---|
| OpenAI/Anthropic/Responses/realtime/MCP surface | EXISTS (stock, pinned) | §2 citations; slice smoke verified the OpenAI leg |
| Resumable streams | EXISTS (stock) | server-stream.h:14-19 — untested on this model |
| Exact-prefix cache reuse | EXISTS (stock, default-on) | server-context.cpp:4100-4104 |
| KV-shift cache reuse on qwen4exp | **GATED OFF — engine-work item** | §5.3 citation chain; `tiers/cache-reuse-gate` ERROR rule |
| SSD state tier (slot save/restore/erase) | EXISTS (mechanism) + **BUILT** (policy wiring) | §5.1 citations; serving-dev profile + serve dir-create; round-trip = handoff §9 step 7 (pending) |
| Host-RAM KV tier | EXISTS (mechanism), policy-off | `-nkvo` arg.cpp:2411-2414; `tiers/host-kv` WARN |
| Automatic tier migration | **DESIGNED** | needs host-measured restore latencies + conversation lifecycle owner (§5.2) |
| MoE expert cache | EXISTS (mechanism, default-off), policy-off | arg.cpp:2764-2783; UD body fits device (QWEN4-SEMANTICS §7) |
| Serving-config manager + profiles + rules | **BUILT** | scripts/serving_config.py; 15/15 self-check |
| Dev entry (validate/print-cmd/serve/smoke/stop/handoff/test) | **BUILT** | scripts/serving_dev.sh; off-host modes tested |
| MTP sampling/warmup/tail-risk policy | **BUILT** (policy+enforcement); lead efficacy UNVERIFIED | §6; attribution record |
| Graph-env consumption + status tracking | **BUILT**; serving-side validation PENDING | §7; handoff §9 step 5 flips status |
| Slice-parity regression anchor | **BUILT** | test-asserted argv equality vs engine_slice.sh --print-cmd |
| Off-host test suite | **BUILT — 58/58 PASS** (RPi aarch64) | scripts/test_serving_config.py; results/2026-12-08-serving-layer/ |
| Host validation (serve/smoke/determinism/stream/graph A-B/MTP/sample/tier round-trip) | **PENDING — handoff protocol** | §9; no host number claimed in this PR |
| OpenAI-compat proxy | **REJECTED** (argued both ways) | §8 |
| Structured-output / tool-call parity | **VERIFIED** (item #4, 2026-12-09) | results/structured-output-parity/README.md; §10 |
| Multi-slot concurrency, long-ctx tiers, vision | later / out | §1, §5.4, §10 |

## 12. Contradictions with pre-baked facts (explicit)

1. **"Serving layer: OpenAI-compatible API … prefix/exact-cache reuse,
   context tiers" (PLAN.md Phase 2 item #3) reads as build-items.** At this
   pin they are mostly **select-and-policy** items: the API surface, exact
   prefix reuse, KV-shift reuse (flag), SSD state persistence, host-RAM KV,
   and expert caching all EXIST in the pinned tree (§2/§5 citations). The
   genuine engine delta is the policy/validation layer (built here) + the
   qwen4exp cache-reuse gate (§5.3) + automatic tier migration (designed).
2. **MTP "net-negative" (pre-baked in older records, still in
   ENGINE-SLICE.md §3.3's "expected result" line, since amended there):**
   superseded by the attribution record — bimodal, 9/9 healthy on 2026-12-08,
   shippable with pinned sampling + warmup lead + tail-risk note (§6). This
   doc carries the corrected claim; ENGINE-SLICE.md's UPDATE note agrees.
3. **Graph capture assumed blocked/limited in early planning:** measured
   +10-15% env-only anyway (KERNEL-FUSION §7 contradiction #5); serving
   consumption is therefore policy-gated-pending-validation (§7), not
   assumed-off.
4. **"ninfer/arcint feature parity" implies a large gap:** the parity
   checklist (§10) shows the pinned server's surface is a **superset** of
   the reference set in several respects (resumable streams, MCP, realtime,
   Responses API, multi-model router); the real gaps are narrow and named.
5. **Minor:** the task brief lists "/completion" as the legacy surface to
   provide — it exists but the slice's own determinism contract uses it for
   token-level access (`return_tokens`, server-schema.cpp:36-37 →
   server-context.cpp:2139-2141); the serving posture keeps `/v1/*` for
   clients and the legacy route for the harness. No conflict, but the
   distinction is load-bearing and now documented in the profiles.

## 13. Known limits / not finished

- **No host validation yet** (dev-only increment by task design): serve,
  smoke, determinism, streaming, graph A/B, MTP sample, and the SSD
  round-trip are all handoff-protocol steps (§9). Nothing GPU-facing is
  claimed here.
- **Warmup-lead efficacy unverified** (E3 trend is a lead — §6); the
  collapse-mode mechanism remains unverified (attribution record); the
  repro protocol is deliberately not automated (§6).
- **KV-shift reuse on qwen4exp** needs the §5.3 engine/upstream work; until
  then reuse = exact-prefix + SSD checkpoints.
- **Automatic tier migration DESIGNED only** (§5.2); restore latency
  unmeasured; SSD tier wiring is config-level (path + dir), not a policy
  engine.
- **Env-knob status `pending`** for the graph knob until handoff §9 step 5
  passes (§7); bench-path n=2/arm is thin (KERNEL-FUSION §4.3 bias notes).
- **ctx 8192 ≠ user serving range** (140k-180k): long-ctx is kernel-side
  first (sparse FA, QWEN4-SEMANTICS §9/§11.1); serving-side ctx tiering is
  a later item (§5.1).
- **Multi-slot unmeasured**: concurrency policy needs its own campaign
  (Phase 3, PLAN.md); the WARN rule gates the posture, not a verdict.
- **Item #4 (structured-output/tool parity) CLOSED 2026-12-09**: surface exists
  (§10) AND parity is now verified — source matrix + 34 live probe cells on the
  UD model (MTP-off) in results/structured-output-parity/README.md. Per-format:
  JSON/JSON-Schema/enum-literal/tools/streaming = PARITY; EBNF/regex = mapped-only
  (GBNF dialect stricter; pattern-keyword-only regex with silent relaxation);
  engine delta = config/policy/validation rules G1-G6 (zero kernel work — the
  whole path is CPU-side sampler masking).
- **Config manager covers the single-model serve path**: the multi-model
  router (`--models-max` family) is intentionally not profiled yet.

## 14. Reproduction (off-host, RPi-native)

```bash
python3 scripts/serving_config.py self-check          # 15/15 internal checks
python3 scripts/test_serving_config.py -v             # 58/58 suite (no GPU)
./scripts/serving_dev.sh validate                     # both profiles clean
./scripts/serving_dev.sh --print-cmd                  # serving-dev launch plan + env policy
./scripts/serving_dev.sh handoff                      # host-validation protocol (§9)
# slice-parity anchor (needs the engine-slice launcher present — it is):
bash scripts/engine_slice.sh --print-cmd              # compare vs build(slice-parity)
```

Host side: deploy `scripts/` + run §9 (or `serving_dev.sh handoff`) in a
GPU-exclusive window with the sha_probe discipline.


## 14. Status addendum (2026-12-12)

- **Structured-output / tool-call parity CLOSED** (item #4, 2026-12-09 —
  results/structured-output-parity/): JSON/JSON-Schema/enum-literal PARITY
  (live); EBNF/regex mapped-only (GBNF dialect stricter). §10/§12 carry the
  per-format verdicts.
- **The serving-regime answer is now measured**: the W4 sparse-FA batch work
  (PR #90/#91, results/sparse-fa-w4-ext/) gives the servable frontier —
  32k×2/×4, 64k×2, 96k×2, 140k×1, 8k×8/×4; aggregate +11.63% / +34.84% /
  +53.88% at 32k/64k/96k (np2, verdict grade, zero-config default). The
  §1 "long-ctx serving = later item" stance stands, but the kernel-side
  answer (sparse FA) is now shipped + measured, not designed.
- **Graph-env**: the +10-15% bench claim is REFUTED (§7 UPDATE, 2026-12-09
  quiet re-measure) — default-OFF stands; the persistent-kernel prototype
  (PR #94, GO) is the dispatch-elimination path forward.
- **Host validation**: the serving-config handoff steps remain pending; the
  W4 campaigns ran the stock llama-server path with the engine knobs
  (zero-config sparse-FA default) — the serving layer's policy wrapper is
  unchanged by that work.
