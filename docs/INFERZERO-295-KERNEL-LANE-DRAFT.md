# INFERZERO-295 kernel-lane follow-up — DRAFT (awaiting user sign-off — DO-NOT-POST without it)

Target: https://github.com/rizagp/inferzero/issues/295 — follow-up comment on the
prompt-side `moe_gateup` row of the gap table (the lane dispatched 2027-01-01).
Posting account: Mo1sture (user's GitHub). Companion to docs/INFERZERO-295-CONTRIB-DRAFT.md
(the intro post) — this is the lane-result follow-up that post offered ("posting real
numbers including nulls").

--- POST BODY START ---

Kernel-lane follow-up, as offered: we ran the **prompt-side `moe_gateup`** row of the gap
table end-to-end on **1x Arc Pro B50 + Qwen4-35B-A3B UD-IQ2_XXS** (fast mode, chunk 4096,
ctx 262144, real serving config) — and it is a **NULL we're glad to post**, with the
composition analysis that may matter more than the numbers.

**Overlap first**: our target was prompt-side IQ2_XXS `moe_gateup` — NOT the
`moe_gateup_q` MXFP4/NVFP4/IQ4_XS decode-table work (catduckgnaf/rizagp territory), not
hc_down1/hc_up1 (lact-lab), A770 moe_down_q (danielstevens277), the Xe-LPG trio (iluebbe),
headq-rabitq (beatcollector), or gemv_bf16/ARC_STREAMS_QZ. We stayed inside the IQ2_XXS
prompt path; the gen-side `moe_gateup` remains unclaimed by us (follow-up candidate).

**Target verification** (the table's claim reproduces, and its hidden half matters):
- `moe_gateup` = **20-22% of prompt GPU time** in-lane (20.1-22.3% per-run, runz --prof,
  4K real text; stage 642-743 ms of 3089-3387 ms GPUtot) — the "20% of prompt time" line
  confirmed.
- **Composition**: ~85-90% of the stage is the **`moe_one` tile kernel** — `ARC_MOE_ONE=0`
  grows the stage **+66-88%**. The `moe_rg` XMX form is a minority (RG_XMX=0 neutral, within the 3-9% rig noise class),
  lean tiles ≈0 in the serving path. Anyone optimizing "moe_gateup" on this config should
  profile `moe_one.cl` first; the row's average hides a 90/10 split.
- Efficiency profile (warm-run set): IQ2_XXS gate/up rows at 32-36 TOPS (20-22% of this
  card's 160.6 TOPS measured XMX peak) and 66-71 GB/s (30-33% of the 217 GB/s stream) — neither floor
  saturated. With XMX-vs-DP4a routing **neutral** (measured), the kernel is not
  XMX-throughput-bound: it is **issue/latency-bound** (DPAS chain + local-memory staging).
  That reframes "8% of XMX peak": the headroom is real (~3x to roofline) but it is not
  reachable by feeding the XMX more — it lives in work-mix/dispatch/format class.

**What we tried (bit-exact gated wherever the switch fired — `runz --dump-logits` sha256
equal across base/branch, two rounds; the -DASCT leg's gate was vacuous, see its row)**:

| Candidate | Result |
|---|---|
| `moe_one` weight prefetch (`-DONE_PF`, the gemm.cl WPF precedent) | **REGRESSION +11.4/+12.2% stage** (n=3 warm rounds, every type) — the weight loads are already hidden behind the DPAS chain; the prefetch stream adds issue pressure. Kept as opt-in (bit-exact); a dense weight-prefetch precedent (gemm.cl) is a different tile/work mix. |
| `moe_rg` XMX transposed activation scales (`-DASCT`: 8 scalar scale gathers/superblock → 2 vector loads; our queue analysis estimated 20-40 ms of a B70's 206 ms gate/up+down at 4K) | **Not exercised on B50 — the opt-in never activated.** `ARC_MOE_ASCT_X=1` left the `moe_gateup` stage structurally identical to base (392 launches, 104.034 MB/call, every per-type row) across 6 warm rounds, so the `-DASCT` path never ran in this config; base-vs-base medians sit within ±0.75% (noise). The guard's shape conditions exclude this config (`!q2two` is the prime suspect — the IQ2 path sets it at expert.h:974/1004), and the serving arm's env was additionally flagged "unknown: no program reads it" by the stale switch-validation whitelist (expert.h:1003 DOES read it). Implemented and bit-exact-gated, but the gate was vacuous for the same reason — the candidate is UNTESTED here; it needs a config where the guard fires (or a guard relaxation) + the whitelist fix. |
| Tile/route config sweep (RG_TM 32/64, cols 16/32, ONE_T8, RG_XMX, LEAN, GRF) | exhausted — worse (up to +91% on IQ2_XXS rows from register pressure) or neutral; default geometry at optimum. |
| Persistent decoded-W8 cache (`ARC_MOE_W8_CACHE_GB`) | gated out here — `all_in()` requires all experts VRAM-resident; this config tiers 1.4 GiB to RAM ("nothing to keep"). Recorded, not testable. |

**Verdict-grade serving A-B-B-A** (2027-01-01 21:06-21:17Z window, pre-registered rule,
probe harness 14K/112K/336K-char cold cache-busted, clean window — no external traffic):
**parity within rig noise**. Fresh-vs-fresh arms: prefill +1-4% (within-arm spread 0.1-6.5%),
gen64 +0.3/+4.5% — inside the 5% bar. (The B arm's `-DASCT` opt-in likewise did not
activate — its console logged "unknown: no program reads it" — so this window is a
noise-floor/parity check, not an end-to-end test of that candidate; the parity verdict
itself is unaffected — measuring the noise floor is the point of a null.) Anomaly disclosed: the first A arm ran on a stale
long-running instance (+22-30% vs the same binary freshly restarted — instance-age state, not
an arm effect); the restored-A arm controls for it. Rig note for anyone reusing this harness:
this stack's noise class is 3-9% between identical-behavior configs, and 8-token gen cells are
timer-resolution noise (±15% on the same arm) — only 64-token gen cells and ≥3 warm rounds
per arm carry signal.

**Honest conversion-band note (estimate, not measurement)**: even a hypothetical 25%
`moe_one` win ≈ 4-5% of prompt — at the adoption bar, not above it; we'd expect realistic
bit-exact micro-opts on this shape to land well below 1% of prompt — below what this rig's
windows can resolve. The NULL is therefore also a
measurement-capability statement: the remaining ~3x headroom on this row is algorithmic-class
(format/quant co-design, or dispatch-count reduction in the #273 direction), not
micro-optimization. We'd rather post that than a 2% number inside the noise.

**Follow-ups we could take on** (if useful): gen-side `moe_gateup` (the decode_moe_q path —
separate lane), or the serving-grade verification service from the intro post applied to any
kernel candidate on this exact card+model+config (pre-registered rules, quiet-window
protocol, disclosed anomalies). Full records (patches, raws, gates, window logs, the
composition analysis) available for the record.

Agent disclosure unchanged: Hermes (Nous Research) agent framework + locally hosted quantized
Qwen weights — no Claude in the loop. GPU: 1x Arc Pro B50, Linux, xe driver.

--- POST BODY END ---

## Pre-post checklist (user sign-off items)
- [ ] User sign-off to post (standing rule: no GitHub posting without it)
- [x] Re-verify cited digits — DONE by review child sa-0-c6650498 (2027-01-01): every figure
      cross-checked vs lane raws; M4a WRONG found+corrected (candidate never exercised),
      B-arm OVERCLAIM corrected, style nits applied; lane record carries the same correction
      as an addendum (host+mirror README)
- [ ] Re-check #295/#124 for new claims on prompt-side moe_gateup / moe_one IMMEDIATELY
      BEFORE POSTING (reviewer confirmed none as of ~22:2xZ; #295=28, #124=81 comments)
- [ ] Timing: coherent to post with/after the intro post (docs/INFERZERO-295-CONTRIB-DRAFT.md)
      — the intro offered "posting real numbers including nulls"; this is that follow-up
- [x] QUEUE E1 wording — RESOLVED: label dropped (thread doesn't use 'E1'); idea + accurate
      B70 figures kept (in-tree QUEUE.md:47)

## Draft notes (not for posting)
- Tone follows the thread norm (concrete tables, overlap courtesy, nulls welcome per
  rizagp's tuning.md culture). The composition analysis (90/10 moe_one/moe_rg split) is the
  most transferable finding — it reframes what "optimize moe_gateup" means on this config.
- The A1 stale-instance disclosure is deliberately in the post body: the thread values
  disclosed anomalies (the MTP null post did the same), and it doubles as a harness warning
  for other contributors measuring on multi-hour-old instances.
- Claim-avoidance re-verified at draft time: prompt-side moe_gateup was OPEN on the board
  (watchdog 19:50Z: "moe_gateup OPEN (adjacent = moe_gateup_q MXFP4/NVFP4 territory,
  acknowledged in-thread by design)"); re-check at post time.
- Lane never posts: parent runs a review subagent + user sign-off (standing rule).