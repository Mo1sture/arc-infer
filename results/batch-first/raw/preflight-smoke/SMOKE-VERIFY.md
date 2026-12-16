# SMOKE-VERIFY — serve-batch profile family host gate (deliverable 1)

Design §5.1 / PRE-REGISTRATION §12: each serve-batch profile is smoke-verified
on the host (serve -> bounded generation -> ctx-split semantics hold -> stop)
BEFORE the campaign cites it. The trivial-kernel preflight (the wedge-class
trap: binding + enumeration prove the device ALIVE, not that kernels EXECUTE)
runs first — the bounded generation in each smoke IS the trivial-kernel proof
(real model, short generation).

## Result: 5/5 PASS (2026-12-16T20:0xZ, host gpu-host)

Evidence: raw/preflight-smoke/smoke-all.log (+ the per-profile server logs).
Stack stamp: raw/preflight-smoke/stack.txt (LIVE post-reboot pins).

| profile | port | ctx / np / per-slot | KV | health | gen (trivial kernel) | ctx-split (server-reported) |
|---|---|---|---|---|---|---|
| serve-batch-echo | 8123 | 8192 / 2 / 4096 | f16 | 200 | GEN_OK 16 tok 15.45 t/s | n_slots=2 n_ctx_slot=4096 == 8192/2 OK |
| serve-batch-long | 8124 | 65536 / 2 / 32768 | f16 | 200 | GEN_OK 16 tok 16.05 t/s | n_slots=2 n_ctx_slot=32768 == 65536/2 OK |
| serve-batch-140k | 8125 | 143360 / 1 / 143360 | f16 | 200 | GEN_OK 16 tok 15.95 t/s | n_slots=1 n_ctx_slot=143360 == 143360/1 OK |
| serve-batch-deep | 8126 | 286720 / 2 / 143360 | q8_0 | 200 | GEN_OK 16 tok 15.75 t/s | n_slots=2 n_ctx_slot=143360 == 286720/2 OK |
| serve-batch-wide | 8127 | 32768 / 4 / 8192 | f16 | 200 | GEN_OK 16 tok 16.48 t/s | n_slots=4 n_ctx_slot=8192 == 32768/4 OK |

## The ctx-split semantics hold (the load-bearing verification)

The server's OWN startup log line is the evidence:
`load_model: initializing, n_slots = N, n_ctx_slot = M, kv_unified = 'false'`.
For every profile M == ctx_size / n_parallel exactly (the MEASURED ctx-split
semantics: per-slot = ctx/np — results/ngram-product/ campaign N attempt-1;
design §1.3). The profiles declare ctx_per_slot explicitly and the
server/ctx-split validation rule enforces the product at build time; the smoke
confirms the server actually serves that per-slot geometry. This is the
highest-value schema addition the batch family carries (design §1.3), now
host-verified end-to-end across np1/np2/np4 x f16/q8_0.

## Trivial-kernel preflight (the wedge-class trap, closed)

Every smoke ran a real bounded generation (n_predict=16, temp0/seed1234) against
the real UD-IQ2_XXS model and got non-empty content + predicted_n>0 (GEN_OK) —
kernels EXECUTE on the device (not merely enumerate). Preflight probe 3.68s
(QUIET), dmesg wedge count 0, device xe-bound. Post-reboot + post-idle was
exactly the TIMEOUT-wedge risk class; the preflight ladder's last rung passed.

## Notes

- The generation content is a 16-token sample ("A. ping B. pong ..." — the model
  does not emit a clean "pong" on a 16-token greedy sample); the smoke checks
  are serving-works (content non-empty + tokens generated) + ctx-split, not
  answer quality.
- No orphan servers after the run (explicit-PID stop per profile; pgrep -x
  llama-server = 0 after).
- Profile implementation + schema + guardrail rules + test suite: committed
  separately (scripts/serving_config.py, scripts/data/serving_profiles/
  serve-batch-*.yaml, scripts/test_serving_config.py 105/105, docs/SERVING.md
  §4.2 rule table). This record is the HOST-GATE half of deliverable 1.