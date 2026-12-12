# sparse-fa-w4-adopt — VERIFY2: wedge-guarded re-run of the flipped GGML_SYCL_SPARSE_FA_T default

**Lane**: W4 adoption verification — RE-RUN (attempt 2). **Branch**:
`sparse-fa/w4-adopt-verify2` (base 4666dcb = master). Host gpu-host (B50
16 GB, KVM guest, xe driver).

**What this lane is**: behavior confirmation of the FLIPPED
`GGML_SYCL_SPARSE_FA_T` default (PR #84 flipped it OFF→ON ctx-conditionally;
committed `scripts/w4_adopt_verify.sh` + `scripts/sparse_fa_batch_client.py`).
Component proof = PR #82 (WI-2(c) verdict-grade +13.44%/+18.75% @32k batch,
C1/C2 8k neutral). This is a MECHANISM/window-independent confirmation — NOT a
rate re-measurement. Pre-registered plan + gate semantics:
`results/sparse-fa-w4-adopt/README.md` (ON MASTER) — this addendum MUST match
its gate/verdict semantics; it cites that plan and does not re-invent gates.

**Attempt-1 wedge (context)**: the FIRST verify attempt wedged the GPU at P0
(incident 2026-12-11 ~18:47Z; evidence preserved host-side at
`~/arc-infer-w4-adopt/verify-wedge-incident-1/`; device recovered via host
power cycle 20:11Z). The script was hardened with a WEDGE GUARD: D-state
server + frozen log + never-healthy ⇒ rc=2 ⇒ campaign abort rc=4 with a
`WEDGE-ABORT-<label>` marker. This re-run is the confirmation that the flipped
default behaves as #82 predicted.

## Pre-registered gate (verbatim from README.md — frozen before data)

> ADOPT-VERIFIED iff P0 rc=0 AND A1 ns2>=100 AND A2 fa_total==0 AND A3 ns2>=100
> AND sha(A4)==sha(A5) AND sha(A7)==sha(A8) AND A7 fires. A6 match/mismatch
> both RECORDED (noisy-gate caveat, #82 WI-3 precedent). Any hard-gate failure
> → record honestly, no laundering.

## Arms (pre-registered; T env "default" = GGML_SYCL_SPARSE_FA_T UNSET)

| arm | np | -c | prompt | n_pred | SPARSE_FA | T env | purpose / gate |
|---|---|---|---|---|---|---|---|
| P0 | 1 | 8192 | 512 | 8 | 1 | default | device preflight: rc=0 + completion |
| A1 | 2 | 65536 | 32736 | 16 | 1 | default | 32k firing census: ns2>=100 (0 = flip not effective = FAIL) |
| A2 | 2 | 4096 | 2016 | 16 | 1 | default | 2k INERT: fa_total==0 (any line = investigate) |
| A3 | 2 | 16384 | 8160 | 16 | 1 | default | 8k mechanism: fires (ns2>=100) |
| A4 | 2 | 16384 | 8160 | 64 | 1 | default | determinism identity s1 (tokens_sha) |
| A5 | 2 | 16384 | 8160 | 64 | 1 | default | determinism identity s2: sha(A5)==sha(A4) REQUIRED |
| A6 | 2 | 16384 | 8160 | 64 | 1 | 0 (explicit) | on-vs-off match rate (RECORDED, never auto-fail) |
| A7 | 1 | 8192 | 8160 | 16 | 1 | default | ns=1 compat: ns1>0 + rc=0 + tokens non-empty |
| A8 | 1 | 8192 | 8160 | 16 | 1 | 0 (explicit) | ns=1 T-independence: sha(A8)==sha(A7) REQUIRED |

## Launch (record stub — grows)

- **Launched 2026-12-12T03:50:12Z** (detached, setsid nohup, ssh timeout-25-wrapped;
  launch ssh rc=124 = expected session-timeout, job detached verified in a
  separate ssh call: script PID 241653, setsid chain to ppid 1). Host-dispatch
  command recorded in the watchdog action log 21:50Z tick.
- Stack stamp (host `$OUT/stack.txt`): tree b2f3b8b0d (dirty=3 = the kept W4/
  optime working patches), server_sha ee3cc12620d96091 (= the #82 W4 build),
  bench_sha 52d955d26c0418cd, port 8205.
- Pre-flight re-verified by this lane 2026-12-12T03:49Z: host script
  `w4_adopt_verify.sh` md5 `3eefaf313017eec85d0967f2a7bbc1f4` (byte-identical
  to master), client md5 `3738aaeb4f1e0fccd496ea67641eb00c`, OUT default
  `$HOME/arc-infer-w4-adopt/verify` ABSENT (fresh), load 0.19, zero lane
  processes, device 0000:01:00.0 bound, df free.
- Progress anchors: `~/arc-infer-w4-adopt/adopt_verify2.log` +
  `$OUT/progress.log` (flushed per-arm lines) + `$OUT/adopt_index.csv` +
  `$OUT/<label>/` per-arm evidence. rc markers: `adopt_verify.done` /
  `WEDGE-ABORT-<label>` in OUT.

## Results (grows)

TBD — per-arm PASS/FAIL vs pre-registered expectations, census firing numbers,
determinism identity, on-vs-off, ns=1 compat + T-knob independence, overall
confirmation verdict.

## Evidence hop (grows)

TBD — OUT tree copied into `results/sparse-fa-w4-adopt/raw/verify2/` (ADD,
never overwrite the existing `raw/` contents).