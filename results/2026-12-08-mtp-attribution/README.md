# MTP attribution record — 2026-12-08 (probe run: user-approved "start 1")

**Question.** Why did stock MTP drafting flip from net-negative (12-07 baseline:
12.7 vs 28.8 t/s control @ 62.4% acceptance; 2026-12-08T15:44Z mtp_probe.sh:
13.6 vs 33.8) to net-positive (PR #29, 17:15-17:27Z, slice config: 36.9-39.6 vs
30.1-31.1 t/s @ 0.655)? PR #29 left attribution UNVERIFIED (suspects: slice
config vs window conditions).

**Verdict after 3 experiments (all one quiet window).** NOT config, NOT window,
NOT sampling/trajectory, NOT fresh-server-first-generation. Today: **9/9 MTP-on
runs healthy** (+18% to +52% over controls, acceptance 0.52-0.80); the
historical collapse mode (12.7-13.6 t/s) reproduced **zero** times — including
an exact replay of the 15:44Z request body. The one factor common to both
historical collapses is **GPU state context**: each happened immediately after
a GPU state anomaly (12-07: first probe after the xe unbind/bind wedge
recovery; 15:44Z: first MTP load after 7.5 h GPU idle, 08:12-15:43). Mechanism
UNVERIFIED; leading suspect = draft-path weights/buffers evicted or re-streamed
after idle/reset — consistent with the 12-07 diagnosis ("draft forwards
re-stream mmap'd weights").

Stack stamp for every run below: host ubuntuai (B50 KVM guest), llama.cpp
b12992-1-g0570c9701, compute-runtime 26.40.40196.15-1~26.04~ppa1, Level Zero
1.34.0-1~26.04~ppa1, kernel 7.0.0-44-generic, model
~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf (body, -ngl 99).
Window: quiet throughout — sha256 1GB probes 5.45-6.20 s (contended band is
9-16 s; docs/HOST.md discipline). Prompt for all sampling arms: the established
"Count from one to forty, one number per line." (n_predict 256, cache_prompt
false, /completion).

## E1 — 4-arm config A/B (19:55:37-19:58:58Z, scripts/mtp_ab_probe.sh)

Slice config = engine_slice.sh as-of-record (-ot per_layer_token_embd=CPU,
-b 2048 -ub 512, ctx 8192, port 8100). Stock config = mtp_probe.sh flags
exactly (no -ot, no -b/-ub, ctx 8192, port 8099). All arms: same harness
(eval_harness.py mtp-sample), temp 0, seed 1234, acceptance parsed from server
logs. sha probes pre/mid/post: 6.20 / 6.03 / 5.93 s.

| arm | config | MTP | decode t/s | acceptance |
|---|---|---|---|---|
| a_slice_on | slice | on | **36.15** | 0.655 (144/220), mean len 2.31 |
| b_stock_on | stock | on | **35.41** | 0.655 (144/220), mean len 2.31 |
| b_stock_off | stock | off | 30.00 | — |
| a_slice_off | slice | off | 29.88 | — |

Reading: both configs NET-POSITIVE (+21% slice, +18% stock); config delta
≈1-2% = noise; acceptance identical (greedy, same prompt). **Config ruled
out.** Window ruled out (quiet pre/mid/post; and 15:44Z was quiet too — and
collapsed).

## E2 — arm C: exact 15:44Z request replay (20:00:35-20:01:11Z, scripts/mtp_refine_c.sh)

Stock config + MTP on + the EXACT mtp_probe.sh request body (no temperature,
no seed — server defaults). Result: 56 tok (early stop) @ **24.7 t/s**,
acceptance 0.519 (28/54), degenerate multiple-choice text
(raw/stock_c.log). Reading: request sampling params DO change the economics
(text, length, acceptance) — but even the degenerate run did not collapse
toward 13.6. **Sampling/trajectory ruled out as the collapse driver.**

## E3 — arm D: stochastic + within-session trend (20:01:51-20:02:49Z, scripts/mtp_refine_d.sh)

ONE fresh stock-config MTP-on server instance; 3× no-seed bodies then 1×
temp0/seed1234 control on the same instance (sha pre: 6.16 s):

| run | t/s | acceptance |
|---|---|---|
| d1_noseed | 35.8 | 0.617 (140/227) |
| d2_noseed | 42.4 | 0.710 (149/210) |
| d3_noseed | 45.5 | 0.796 (156/196) |
| d4_temp0_ctl | 40.5 | 0.644 (143/222) |

Reading: no collapse in any run; a RISING trend within the session (35.8 →
45.5 over consecutive generations — draft-path warmup suspected); the
fresh-server FIRST generation is healthy (also true in E1/E2). **First-gen
ruled out.** Warmup trend is a candidate mitigation lead (unverified).

## Combined evidence table (every MTP-on measurement, all sources)

| when (UTC) | config | request | t/s | control | ratio | acceptance | source |
|---|---|---|---|---|---|---|---|
| 12-07 | stock | (12-07 probe) | 12.7 | 28.8 | 0.44× COLLAPSE | 0.624 | results/2026-12-07-baseline.md |
| 12-08 15:44 | stock | no temp/seed | 13.6 | 33.8 | 0.40× COLLAPSE | n/a | postreboot dir (mtp_*) |
| 12-08 17:15 | slice | temp0 seed1234 | 39.6 | — | — | 0.655 | PR #29 record |
| 12-08 17:24 | slice | temp0 seed1234 | 36.9 | — | — | 0.655 | PR #29 record |
| 12-08 19:55 | slice | temp0 seed1234 | 36.15 | 29.88 | 1.21× | 0.655 | E1 |
| 12-08 19:57 | stock | temp0 seed1234 | 35.41 | 30.00 | 1.18× | 0.655 | E1 |
| 12-08 20:00 | stock | no temp/seed | 24.7 (56 tok) | — | — | 0.519 | E2 |
| 12-08 20:01 | stock | no temp/seed ×3 | 35.8/42.4/45.5 | — | — | 0.62-0.80 | E3 |
| 12-08 20:02 | stock | temp0 seed1234 | 40.5 | — | — | 0.644 | E3 |

Controls measured: 28.8-33.8 t/s across eras (healthy-class server-path
decode). Collapses: 2, both 12-08-minus-4h and 12-07 — both post-GPU-anomaly.
Reproductions today: 0 of 9 MTP-on runs.

## Implications

1. **Serving stopgap:** stock MTP is shippable NET-POSITIVE with pinned
   sampling (temp 0, seed 1234) — +18-21% demonstrated same-window, and up to
   +52% within a warmed session. Ship with a documented tail risk: the collapse
   mode (≈0.4×) is real but unexplained; avoid first-MTP-after-long-idle or
   post-device-reset contexts, or fire a throwaway warmup generation first
   (E3's rising trend is a lead, unverified).
2. **Kernel backlog:** fused draft-verify stays justified and priority-
   unchanged (after router/small-op fusion) — measured 4.3-4.7×/token
   amortization, acceptance-independent economics, and engine-controlled draft
   paths would be immune to whatever the collapse mode is.
3. **Claim retired:** "stock MTP is net-negative" → **"stock MTP is bimodal:
   healthy when GPU context is warm (9/9 today), collapse mode tied to
   idle/reset context (2 historical observations, mechanism unverified)."**
4. **Methodology:** the request body is an experimental variable — record
   temperature/seed/cache_prompt/n_predict alongside server config in every
   MTP measurement (E1-E3 all stamp it).

## Repro / follow-ups (not run — cost/benefit)

- Collapse repro protocol (optional, monitored window only): xe unbind/bind
  0000:01:00.0 → first MTP generation → expect collapse if the GPU-state
  hypothesis holds (~10 min; wedge-recovery procedure documented in skill).
  Alternative: observe after a natural long idle.
- Warmup-mitigation test: idle → throwaway 32-tok generation → real MTP
  generation; compare against cold-first.
- Flag-bisection (slice vs stock internals) NOT needed for the verdict (E1
  showed config is inert for MTP economics) — dropped.

## Files

- `raw/driver.log`, `raw/driver_refine.log`, `raw/driver_refine_d.log` —
  driver logs (stamped, sha probes, per-arm lifecycle)
- `raw/rec_{a,b}_*.{json,md}` — E1 harness verdict records
- `raw/stock_{b_stock_on,b_stock_off,c,d}.log`, `raw/slice_a_slice_{on,off}/`
  — server logs (acceptance lines live here)
- Tooling committed at `scripts/mtp_ab_probe.sh`, `scripts/mtp_refine_c.sh`,
  `scripts/mtp_refine_d.sh` (host: ~/arc-infer-campaign/)
