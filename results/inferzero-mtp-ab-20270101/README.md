# MTP serving-depth A/B — REJECT (2027-01-01) — record

Question: does `--mtp` (the model's own drafter head) speed up serving on B50+fast at ctx 262144?
The "named unmeasured serving lever" — now measured and CLOSED.

- Rule: pre-committed before data — `raw/MTP-AB-DECISION-RULE-20270101.txt` (GEN-primary; adopt iff >5%
  gen win + all guards: prefill/TTFT ≤5% regression, plan holds, expert misses not materially worse
  than the 1.4 GiB baseline; 5-10% band = marginal/user-decides; tie-break = no MTP).
- Arms: same window, fresh process per arm. REF = live canonical engine (master 2ea2962, no MTP).
  TREAT = identical + `--mtp` with the Q4_K drafter head (mtp-Qwen4-35B-A3B-Q4_K.gguf, 1,578,429,920 B,
  auto-found next to the model; `--mtp-model` fallback not needed). Battery = probe.py (4K x2 / 36K /
  106K+gen64), cold cache-busted, warm-cell verdicts, it0 = JIT-warm labeled class.

## Numbers (this window; raw/mtpab-ref-probe.out + mtpab-treat-probe.out)

| cell | REF (no MTP) | TREAT (MTP) | delta |
|---|---|---|---|
| it0 prefill (JIT-warm, EXCLUDED) | 862.6 | 835.3 | (labeled class) |
| it1 prefill | 1522.7 | 887.9 | **-41.7%** |
| 36K prefill | 1584.4 | 1169.4 | **-26.2%** |
| 106K prefill | 1263.9 | 996.1 | **-21.2%** |
| 106K TTFT | 84.32 s | 107.00 s | +26.9% |
| **106K gen64 (PRIMARY)** | 48.63 | 43.13 | **-11.3%** |
| 36K gen8 | 47.34 | 29.54 | -37.6% |
| it1 gen8 | 56.29 | 56.38 | +0.2% (noisy class) |

Guards: expert misses **1.4 -> 2.6 GiB (+86%)** FAIL ("materially worse" = guard breach, per rule);
prefill regression FAIL; TTFT FAIL; primary gen NEGATIVE (not merely <5%). **VERDICT: REJECT —
decisive, all three failure classes fire; not marginal; no confirm run needed.**

## Mechanism (raw/mtp-console.log startup lines — the rule's predicted squeeze, measured)

- No-MTP start: "the RAM tier lowered from 5.9 to 1.9 GiB: the experts the GPU's cache does not hold (1.4 GiB)".
- MTP start: "the RAM tier lowered from 4.2 to 3.1 GiB: the experts the GPU's cache does not hold (**2.6 GiB**)"
  + "expert file 9.8 GiB, GPU cache + RAM tier 10.3 GiB, free RAM 10.0 GiB" (vs 9.4/9.9/13.6 no-MTP).
  The 1.47 GiB drafter head's VRAM footprint pushes experts out of the GPU cache -> every affected read pays
  RAM-tier/PCIe cost. VRAM capacity is zero-sum — the chunk-8192 lesson (results/inferzero-chunk8192-ab-20261229/)
  repeating in a new lever.
- MTP itself worked as advertised: drafts accepted 5/6 (it1), 4/4 (36K), 28/45 (106K), 40/63 (short slot)
  = 62-100% acceptance; "drafts from 65536 of the 248320 tokens (ARC_MTP_VOCAB; 23906 listed, 92 MB of the head)".
  Lossless held: determinism spot-check (batball x2, temp0) IDENTICAL ("$0.05" both).
- The engine's own adaptive logic reached the same verdict independently: "slot 0: drafting off (26.5 ms a token
  drafted, 22.9 plain); tried again in 256 steps (set ARC_MTP_AUTO=0 to always draft)" — for short-prompt slots
  drafting was net-slower and AUTO turned it off mid-window.

## Disclosures (never laundered)

- Co-tenancy in the REF arm: a real user-app request (69,260 tok, cached 0) was cancelled by its client after
  1 generated token (50.1 s in) overlapping the battery start (raw ref-probe arc11 line). The in-window detector
  (P7, greps "cached [1-9]") MISSED it (cached-0 event) — detector gap disclosed; REF warm cells match today's
  no-MTP reference class (1522.7/1584.4/1263.9 vs 1549-1647 / 1189-1299 historical), so the REF arm stands.
  Harness improvement noted: co-tenancy detection must also watch prompt-token shapes + cancellations.
- TREAT window: clean (P7 empty).
- it0 cells are JIT-warm labeled class (first request on fresh engines; TREAT's included drafter JIT) — excluded
  from verdict per methodology.
- Single-run verdict on a stack with a measured 3-9% run-variance class — but the reject margins (-11 to -42%)
  are 3-10x the variance, and the mechanism lines + the engine's own auto-off independently corroborate.

## END UP (verified)

- TREAT (pid 106635) stopped; canonical no-MTP restarted: **pid 109171** (pidfile==live, health ok, props
  n_ctx 262144 / chunk 4096, screen serve-inferzero, note written).
- tmpfs session cache after END UP: "3 saved conversations (3.5 GiB; all models 3.5 of 4.0 GiB)" — the two
  intermediate instances' stop-time saves both landed in tmpfs (save path MTP-compatible: "saved chats ... with
  --mtp keep the drafter's whole state" confirmed working; no errors). Cap headroom: 0.5 GiB — engine prunes
  per its limit logic on next save (recorded behavior, not a problem).
- Drafter file KEPT on disk (1.58 GiB) for follow-ups: retest candidates = smaller ctx (drafter fits without
  squeezing experts) or 24GB+ cards (B60/B70) or other head quants — NOT at the 262K serving directive.
  DO-NOT-retest: --mtp on B50+fast@262144 with the 1.47 GiB Q4_K head.

## Cross-engine consistency

llama.cpp-era composite MTP was also net-negative (−11.5% t/s, results/campaign-allover legB2). Two engines,
two eras, same direction on this hardware class. The serving-depth question is closed: REJECT here.
