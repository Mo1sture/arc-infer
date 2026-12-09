# serving-layer dev-increment record — 2026-12-08 (OFF-HOST, RPi)

Stamp: host=raspberrypi kernel=6.18.60+rpt-rpi-2712 python=Python 3.13.5 yaml=6.0.2
date: 2026-12-08T23:27:49Z  branch: feature/serving-layer (base master 22addd4)
Window: RPi dev box — NO host GPU work this session (sibling engine-op owns gpu-host).

## 1. self-check (15 internal checks, no GPU)
```
  PASS  valid_profile  — 0 errors
  PASS  unknown_key  — top-level + section unknown keys caught
  PASS  missing_section  — missing section caught
  PASS  batch_order  — ubatch>batch caught
  PASS  fa_value  — bad -fa caught
  PASS  kv_type  — bad KV type caught
  PASS  spec_type  — bad speculative type caught
  PASS  mtp_pin_required  — MTP-without-pin caught
  PASS  cache_reuse_gate  — gate enforced for qwen4exp, warned otherwise
  PASS  ssd_needs_path  — ssd-without-path caught
  PASS  env_rules  — env allowlist/value/status enforced
  PASS  invented_flag_lint  — lint fires vs empty table; real table passes clean
  PASS  build_determinism  — two builds identical
  PASS  build_content  — argv/env/policy content correct
  PASS  mtp_off  — MTP-off drops spec flags + tail-risk note

SELF-CHECK: PASS (15/15)
```

## 2. validate both profiles
```
  WARN  spec/warmup-lead: MTP enabled but the throwaway warmup-lead generation is disabled — the within-session rising trend (E3) is an unverified mitigation lead; keep it enabled for serving (results/2026-12-08-mtp-attribution/README.md §Implications 1)
  WARN  sampling/cache-prompt: cache_prompt_default=true with MTP on: prefix reuse is fine for serving, but determinism/measurement runs must send cache_prompt=false per request (scripts/eval_harness.py run_greedy; docs/ENGINE-SLICE.md §5.1)
  WARN  env/pending-enable: env.GGML_SYCL_ENABLE_GRAPH=1 with status=pending — enabling an unvalidated knob for serving; ggml/src/ggml-sycl/ggml-sycl.cpp:442 (env-gated, compile-time GGML_SYCL_GRAPH=ON; +10-15% tg128 measured on bench path, docs/KERNEL-FUSION.md §2 option 3)
```

## 3. build plans (serving-dev, off-host stamp)
```
# serving launch plan (profile=serving-dev; docs/SERVING.md §4):
# serving launch plan: profile=serving-dev
# argv (binary prepended by the launcher: $BIN/llama-server):
  -m ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf -ngl 99 --ctx-size 8192 -fa on
  --cache-type-k f16 --cache-type-v f16 -np 1 -b 2048
  -ub 512 -ot per_layer_token_embd=CPU --spec-type draft-mtp --spec-draft-n-max 2
  --temp 0 --seed 1234 --slot-save-path ~/arc-infer-serving/slots --metrics --jinja
  --host 127.0.0.1 --port 8120
# env:
  GGML_SYCL_ENABLE_GRAPH=1  (status=pending)
# request policy:
  temperature=0 seed=1234 cache_prompt_default=True n_predict_max=4096
  stamp_fields=['temperature', 'seed', 'cache_prompt', 'n_predict']
  warmup: server=True mtp_lead=True(n_predict=32)
  tail_risk: stock MTP is bimodal: healthy when the GPU context is warm (9/9 runs 2026-12-08, +18-52% over controls), collapse mode ~0.4x tied to GPU-state context (post-unbind/bind, post-long-idle); mechanism UNVERIFIED — avoid first-MTP-after-long-idle, fire the warmup lead, keep the fused draft-verify kernel on the backlog (results/2026-12-08-mtp-attribution/README.md).
# warnings:
  WARN sampling/cache-prompt: cache_prompt_default=true with MTP on: prefix reuse is fine for serving, but determinism/measurement runs must send cache_prompt=false per request (scripts/eval_harness.py run_greedy; docs/ENGINE-SLICE.md §5.1)
  WARN env/pending-enable: env.GGML_SYCL_ENABLE_GRAPH=1 with status=pending — enabling an unvalidated knob for serving; ggml/src/ggml-sycl/ggml-sycl.cpp:442 (env-gated, compile-time GGML_SYCL_GRAPH=ON; +10-15% tg128 measured on bench path, docs/KERNEL-FUSION.md §2 option 3)

export GGML_SYCL_ENABLE_GRAPH=1  # status=pending

stack: backend=sycl llama.cpp=unknown compute-runtime=unknown level-zero=unknown kernel=6.18.60+rpt-rpi-2712 host=raspberrypi date=2026-12-08T23:27:49Z config=[profile=serving-dev serving-dev-launch]
```

## 4. full test suite
```
  PASS  setvars sourcing is nounset-guarded
  PASS  serve waits for /health with bounded timeout
  PASS  export_env_policy: unset knob exported from plan
  PASS  export_env_policy: caller override wins (A/B control arm)

58 passed, 0 failed
```

## 5. What this record does NOT cover
- No host numbers: serve/smoke/determinism/stream/graph-A-B/MTP-sample/tier
  round-trip are handoff-protocol steps (docs/SERVING.md §9, serving_dev.sh handoff).
- Warmup-lead efficacy unverified (E3 rising-trend lead, attribution record).
- KV-shift gate finding (§5.3 of SERVING.md) is source-verified at the pin,
  runtime confirmation (server warning line) is a handoff step.
