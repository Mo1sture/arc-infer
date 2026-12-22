# inferzero prefill-tuning campaign — 2026-12-21

**Directive (user, verbatim):** "tune the server for better performance. prefill sucks."
**Engine:** inferzero 2026.12.21.04 (fc1d1a84), FAST mode (`ARC_FN_PRECISE=0`), Qwen4-35B-A3B UD-IQ2_XXS, serving on 0.0.0.0:8080.
**Verdict:** winner **S1** (`--ctx 131072`) ADOPTED and serving (verified 23:10:48Z, pid 188558). **S2** (`--chunk 8192`) wins prefill bigger (+23.7%) but trips the pre-committed gen guard — flagged as a USER-DECISION alternative, not adopted. **S3** served as the freshness confound control and passed (baseline valid). **S4** (`--fit speed`) not run — the data pointed at chunk/ctx, not residency.

## 1. Diagnosis (before any data)

From the engine's own start log + docs:

- **chunk = 2048** at the serving plan. The engine's `docs/xe2-tuning.md` lists "prompt chunks below 4,096" as a measured-worse class; `scripts/best-setups.tsv` records `moe_big_chunk`: "larger prompt chunks where they cost nothing: a B390's 35B 16K prompt **+21-47 %** ... the logits the same at each chunk" (kludged #74, cjm801 #75).
- **Weights W8 just-in-time** (`w8_resident_bytes: 0`) — decoded per prompt chunk (`decode_w8` is measured time inside the MoE GEMMs). The residency dial is `--budget` / `--fit speed`, but it trades context.
- Both penalties were forced by the `--ctx auto` plan resolving to **237,568** (the engine's max-ctx choice: 14.44 GiB of 15.13, leaving no room for big chunks or resident weights).
- Already-taken levers (not re-litigated): fast mode on (~1.7x prompt), QSA sparse attention on (correct at depth), XUNPACK unset (measured net-negative), session cache 8 GiB on (working: the user's 22:14Z request got 94,071 of 97,265 tokens cached → 11.0 s TTFT).
- Observed pain quantified at baseline: the user's own 97K-token request ran 290.4 t/s on new tokens (cache-mixed); cold serving-path 106K measured 685.4 t/s, TTFT 155.5 s (S0 battery below).

## 2. Method + pre-committed decision rule

Serving-path A/B (the real path the user feels, not an engine-side bench). `raw/probe.py`: unique random 160-hex prefix per probe (**session-cache bust** — the cache is disk-persistent and survived restarts), **real text** (CHANGELOG.md slice — runz's own help: made-up tokens "use few of a MoE model's experts", which would flatter every config), fixed shape order 4K×2 → 36K×1 → 106K×1 (+64-tok gen for the tg guard). `raw/driver.sh`: per config = stop (pidfile PID) → start → ready-wait → capture start lines → battery.

**Decision rule pre-committed on the host at 22:52Z, before S0 data** (`raw/DECISION-RULE.txt`):
- Primary: cold 106K-token prefill t/s, then 36K.
- Guards: 4K cold within 3% of S0 baseline (no regression); final ctx ≥ 131,072 (covers the observed 97K-class prompts); gen t/s (106K probe) not >3% below baseline.
- Tie-break: within ~3% prefer the simpler config. Anomalies kept + disclosed, never laundered.

Matrix: **S0** baseline (ctx auto→237,568, chunk 2048, JIT; ran on the live 2h13m-uptime server with prior user traffic) | **S1** `--ctx 131072` | **S2** `--ctx 131072 --chunk 8192` | **S3** `--ctx auto` + `ARC_MOE_BIG_CHUNK=1`.

## 3. Results (cold prefill t/s, serving path; engine log lines in raw/*-battery.out)

| Shape | S0 baseline (237K/2048) | S1 (131K/2048) | S2 (131K/**8192**) | S3 control (237K/2048, fresh) |
|---|---|---|---|---|
| 4K it0 / it1 | 668.4 / 782.1 | 953.0 / 882.4 | 904.7 / 968.8 | 724.9 / 770.7 |
| 36K | 780.0 | 881.3 (**+13.0%**) | 984.0 (**+26.2%**) | 766.9 |
| **106K** | 685.4 (TTFT 155.5 s) | 759.6 (**+10.8%**, TTFT 140.3 s) | **847.7 (+23.7%, TTFT 125.7 s)** | 685.6 |
| gen @106K (64 tok) | 38.76 | **45.89 (+18.4%)** | 35.26 (**-9.0% — guard fail**) | 40.68 |

Start-line facts per config: S1/S2 loaded `ctx 131072` (S1 `chunk 2048` auto, S2 `chunk 8192` forced), GPU 14.17 / 14.38 GiB, W8 just-in-time throughout.

## 4. The S3 control (why the baseline is valid)

`ARC_MOE_BIG_CHUNK=1` + `--ctx auto` did NOT produce big chunks: the engine evaluated a **57,344-token** big-chunk plan (`--ctx auto: 57344 tokens ... 12.51 GiB without the context`), **rejected it, and fell back** to the effective baseline plan (`loaded ... ctx 237568 | chunk 2048`). S3 therefore = S0's config on a **fresh** server — the exact control for the S0-dirty-vs-S1/S2-fresh confound. Result: 106K **685.6 vs 685.4 t/s (0.03%)**, 36K 766.9 vs 780.0 (-1.7%), gen 40.68 vs 38.76 (+5.0%). **Freshness confound dead; the baseline stands; and big chunks at the 237K plan are infeasible on this card, full stop.** The +5% gen spread between identical configs also fixes the measurement noise floor at ~5% for 64-tok gen samples — relevant to reading S2's -9%.

## 5. Winner + adoption (S1)

S1 is the **only config passing every pre-committed guard**: +10.8% at 106K (TTFT 155.5→140.3 s), +13.0% at 36K, no 4K regression (953/882 vs 668/782 — above baseline), ctx exactly at the 131,072 floor, and gen **improved** 18.4% (less KV memory → more expert-cache headroom, consistent with the tier behavior). Adopted per the rule without discretion.

**Adopted config (serving since 23:10:48Z):**
`zero-launcher.sh --model <UD-IQ2_XXS part-1> --host 0.0.0.0 --port 8080 --no-opt fn_precise --no-webui --no-browser --yes --ctx 131072`
Effective: ctx 131072, chunk 2048, W8 just-in-time, QSA on, session-cache 8 GiB, think-budget 8192.
Verified: `loaded in 20.8 s | 40 layers | ctx 131072 | chunk 2048 | GPU 14.17 GiB | weights W8 just-in-time`; /props n_ctx=131072; smoke content flowed; pidfile updated (pid 188558); host note updated; exactly one serverz process confirmed (the initial "2" was the verification shell self-matching its own pgrep pattern — bracket-rule reminder).

## 6. Flagged alternative — USER DECISION (S2, not adopted)

S2 (`--ctx 131072 --chunk 8192`) wins the primary metric outright: 106K **847.7 t/s (+23.7% vs baseline, TTFT 125.7 s)**, 36K 984.0 (+26.2%) — but fails the gen guard: gen@106K **35.26 t/s (-9.0% vs baseline; -23% vs S1)**. Single 64-tok sample; the identical-config noise floor is ~5% (S0/S3), so -9% is ~2x noise and the -23%-vs-S1 spread looks real. Mechanism hypothesis (unverified): the 8192-chunk activation buffers raise GPU footprint (14.38 vs 14.17 GiB) at the expert cache's expense → more misses during generation. The user's observed traffic pattern is **gen-heavy at depth** (22:14Z request: 97K prompt → 3,519 generated tokens ≈ 77 s of gen vs 11 s cached prefill), so S1 likely wins total response time for that workload; S2 wins if prefill-at-any-gen-cost is the preference. If S2 is ever chosen: re-measure gen with several 64-128-tok samples first (the guard number is one sample).

## 7. Follow-ups (named, not run)

- **S2b middle cell** `--ctx 131072 --chunk 4096` — possible middle ground between S1 and S2; one cycle ≈ 10 min.
- **Deeper gen A/B** to resolve the S2 guard question (multiple gen samples at depth).
- **Serving-depth MTP A/B** (named since the 21:51Z serving-switch entry; a tg lever, orthogonal to prefill).
- **S4 `--fit speed`** skipped on evidence: the wins came from chunk/ctx, not residency, and the engine's own fit rule rejects residency at this card's useful ctx (auto chose JIT; the resident form leaves <75% of max ctx).
- **Cold-vs-cached reality:** session cache remains the dominant TTFT lever for repeated-prefix traffic (94K/97K cached → 11.0 s TTFT vs 125-155 s cold). Tuning improved the cold path; production prefix reuse matters more than any knob.

## 8. Provenance + raw index

Campaign ran 22:52-23:08Z as a host-tracked background process (Hermes session proc_d95fa0d225da), parent-driven (no subagent; cap 0/3). Watchdog action-log blocks: start 22:52Z (planned-restart do-not-intervene) + completion block. Confounds tested: server freshness (S3 control — dead), session cache (unique prefixes — busted), user-traffic contamination (battery log lines carry only probe arc-ids — clean).

`raw/`: DECISION-RULE.txt (pre-committed rule) · probe.py (harness) · driver.sh, mega.sh, restart-win.sh (campaign + restart scripts) · s0-battery.out, S1-battery.out, S2-battery.out, S3-battery.out (raw probe output incl. engine log lines) · launch-S1.log, launch-S2.log, launch-S3.log, launch-WINNER.log (exact serverz cmdlines + start lines per config) · driver.out (campaign timeline) · probe-results.tsv (completion markers).

Host working copy: `~/arc-infer-serving/prefill-tuning-20261221/` (incl. probe-text.txt — expanded 400KB -> 800KB for the S5 deep shape — the CHANGELOG slice used by the harness).

## 9. Addendum 2026-12-22 00:05Z — CTX-256K directive: "maintain long prefix. ideally 256k" -> serving on `--ctx 262144` (S5 cell)

- Directive (user, verbatim) supersedes the S1 adoption: context headroom over the +10.8% cold-prefill win — the user's explicit trade. Restart 23:47:57Z with `--ctx 262144` (fallback chain `--ctx auto` prepared, NOT needed — first-try success): load line 23:48:17Z `loaded in 18.7 s | 40 layers | ctx 262144 | chunk 2048 | GPU 14.38 GiB | weights W8 just-in-time`; /props n_ctx=262144; pid 191964; post-battery health ok (uptime 17:37 @ 00:06Z). Session cache disk-persistent -> the user's live conversation survived the restart (the 23:10Z pattern re-proven).
- Plan-size facts (start lines): GPU expert cache misses **0.0 GiB @131K** (tier 0.5) / **1.0 @237K** (tier 1.5) / **1.3 @262K** (tier 1.8); total coverage >= the 9.4 GiB expert file at all three. Monotonic mechanism: larger ctx plan -> smaller GPU expert cache -> slower cold path.
- S5 battery (raw/S5-battery.out, raw/probe_s5.py, 23:57-00:05Z, host-tracked proc_e88aa7227010 exit 0): 4K 624.4/695.6 (gen 22.72/39.64 — small-sample artifacts, excluded from comparisons per §4's noise finding), 36K 732.7, 106K 656.0 (TTFT 162.4 s, gen 37.05), **capacity region: 155,405-token cold = 614.5 t/s (TTFT 253.0 s, gen 38.98)**.
- Trade table updated (106K cold / gen@106K): S1 131K = 759.6 / 45.89 -> S0-S3 237K = 685.4-685.6 / 38.76-40.68 -> **S5 262K = 656.0 / 37.05**. Deltas: 131K->237K = -9.7%; 237K->262K = -4.3%; 131K->262K total = -13.6%. 36K: 881.3 -> 780.0/766.9 -> 732.7. 4K: same class within the ±15% iteration noise. Gen vs S1 -19.3%, vs the 237K class -4.4%/-8.9% (noise floor ~5% per §4) — direction consistent with the expert-cache squeeze.
- Capacity-region finding: 155K-token cold degrades gracefully (-6.3% vs the same-config 106K rate) — the RAM-tier path does not collapse at depth. Cap behavior is a managed event: the engine sends llama-server-compatible `exceed_context_size_error`; Pi-style clients compact + retry (USAGE.md lines 634/846). The user's conversation (observed 105,949 tok at 23:20Z) now has 2.5x headroom.
- Cached-prefix turns (the user's dominant pattern) are plan-size-independent — the 256K cost lands on COLD prompts only (new conversations, post-compaction re-reads, cache-busted probes). Their 23:20Z cached turns ran 0.2-10.5 s prefills on the 131K plan and will behave identically on 262K.
- Revert option (recorded, not executed): S1 = `--ctx 131072`, one restart (~1 min), numbers in §3/§5; middle cells (163,840 / 196,608) unmeasured — would land between the §3 row and this table if ever needed.
- raw/ additions: S5-battery.out, launch-CTX256K.log, restart256.sh, probe_s5.py.
