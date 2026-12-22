# inferzero 2026.12.22.03 MoE-opt-in test battery — 2026-12-22

**Ask:** rizagp, inferzero #124 comment 7932620881 (2026-12-22T01:09:40Z) — release 2026.12.22.03 (dfb39b94) adds `ARC_MOE_PLAN=qin` / `ARC_MOE_GU_SWQ` / `ARC_QSA_SLM` (bit-for-bit opt-ins, validated on a laptop iGPU only); discrete-card owners (B50 explicitly named) asked to run Qwen4 35B-A3B fast mode with the kit prompt file, the 4-switch order twice, tg lines enough; B-series add-on: `ARC_QSA_SLM` unset vs `=1` after a 32K+ prompt with `--prof-gen`.
**Verdict: NEUTRAL on B50.** `GU_SWQ` +0.3-0.4% gen (nominally positive, both passes consistent, ~1/4 of the laptop's +1.7%); `PLAN=qin` -0.8-0.9% (nominally negative, both passes); both -0.3-0.5%; `QSA_SLM` neutral at 36K (qsa_select 46.20 vs 46.06 ms, gen 40.47 vs 40.48 t/s). Fused kernel BUILT (no fallback line). **Nothing flips: serving stays on the .04 tree / `--ctx 262144`.** Reply DRAFTED (docs/INFERZERO-124-MOE-OPTINS-DRAFT.md), posting gated on user sign-off.

## 1. Protocol (as requested + window discipline)

- Release: 2026.12.22.03 (dfb39b94). Tarballs downloaded to host `~/inferzero-moe-test-20261222/`, sha256 recorded (raw/tarball-sha256.txt): kit `cf65f80de4f130e1b6bb13067ce490ca57e4b9ad380427c7bf0f1a4eaad1380c` (7,552,468 B), eng `64942f4e01a5e272a0966fa3d5a12a5eb7aeff81ad63505c2bec4e8b616d4abe` (8,361,034 B).
- Box: Arc Pro B50 16 GB single (KVM guest, Ubuntu 26.04.1, kernel 7.0.0-48-generic, xe driver, compute-runtime 26.40.40196.15). Model: Qwen4-35B-A3B-UD-IQ2_XXS (Unsloth 2-shard), fast mode `ARC_FN_PRECISE=0`. Expert cache shared with the .04 tree (file 6b320f2f, 100% GPU-resident after per-process 10.07 GB SSD staging fill ~16 s).
- Main battery: `runz MODEL --tokens-file kit/bench/prompts/qwen-prose-3584.ids.txt --n 128` (3,584-token kit prompt), requested order as-is / `ARC_MOE_PLAN=qin=1` / `ARC_MOE_GU_SWQ=1` / both, then the same four again — fresh process per run, explicit `-u` unsets on the as-is cells, 1500 s per-run timeout (none hit).
- QSA add-on: ~36K-token real-text prompt (115 KB CHANGELOG slice via `--text-file`; his ask specified no file, only "32K or longer"), `--n 128 --prof-gen`; unset x2 then `ARC_QSA_SLM=1` x2 (first `=1` run carries the new kernel's JIT — labeled, never laundered).
- Window quality: every run bracketed by the thread's quiet probe (`head -c 1G /dev/urandom | sha256sum`, class QUIET <= 6.2 s) — all readings 3.36-3.62 s; sibling ps-check per bracket (an idle dockerd co-tenant, pid 1458, present and disclosed throughout); all 12 runs rc=0. Window 01:33:05-01:46:54Z (~14 min).
- Serving coordination: stopped for the window (planned, action-log announced 01:32Z), restarted at the end on the .04 tree / `--ctx 262144` via restart256.sh — verified UP (pid 206306, /health ok, n_ctx 262144) before analysis. Host disk 22G free / 96% during the window (the JUDGMENT cleanup list stays parked/user-gated).

## 2. Main battery results (raw/run-m*.log; engine lines verbatim in raw/)

| run | env | TTFT (3,584 tok) | gen 128 tok | note |
|---|---|---|---|---|
| m1a | as-is | 24,968.5 ms / 143.5 t/s | 14,400.3 ms / **8.89 t/s** | COLD: first run after the update — kernel compilation exactly as the release notes warn; excluded from reads |
| m1b | `PLAN=qin=1` | 3,708.6 / 966.4 | 2,580.0 / **49.61** | `ARC_MOE_PLAN=qin=1` start line printed |
| m1c | `GU_SWQ=1` | 3,657.9 / 979.8 | 2,549.0 / **50.22** | no "did not build" fallback line |
| m1d | both | 3,665.4 / 977.8 | 2,565.0 / **49.90** | |
| m2a | as-is | 3,648.2 / 982.4 | 2,556.9 / **50.06** | the single warm as-is baseline (limitation stated) |
| m2b | `PLAN=qin=1` | 3,656.1 / 980.3 | 2,577.2 / **49.67** | |
| m2c | `GU_SWQ=1` | 3,671.9 / 976.1 | 2,545.9 / **50.28** | |
| m2d | both | 3,654.9 / 980.6 | 2,569.0 / **49.82** | |

Reads (gen t/s, warm): as-is 50.06 (single sample) vs qin 49.61/49.67 = **-0.8/-0.9%**; swq 50.22/50.28 = **+0.3/+0.4%**; both 49.90/49.82 = **-0.3/-0.5%**. Same-config pass-to-pass reproducibility 0.12-0.16% — the small consistent pattern (qin nominally negative, swq nominally positive) sits above measurement noise, but magnitudes are an order below the laptop's +1.7% for swq. On B50: neither switch is a practical win; qin's nominal negativity is consistent with it being default-on only on Xe-LPG so far.
Prefill observation (not asked, recorded): 966-982 t/s warm at 3,584 tokens on .22.03 (kit prompt = real-text token ids; not directly comparable to .04-era synthetic-token 4K numbers).

## 3. QSA_SLM add-on results (raw/run-q*.log)

| run | env | TTFT (36,386 tok) | gen 128 tok | qsa_select |
|---|---|---|---|---|
| q0 | unset | 39,183.1 ms / 928.6 t/s | 3,249.1 ms / 39.40 | 46.20 ms / 2.0% / 1280 launches |
| q1 | unset | 39,200.2 / 928.2 | 3,162.8 / 40.47 | 46.20 ms / 2.0% / 1280 |
| q2 | `QSA_SLM=1` | 80,299.7 / 453.1 | 11,387.0 / **11.24** | 46.41 ms / 2.0% / 1280 — COLD: first-use kernel JIT, labeled |
| q3 | `QSA_SLM=1` | 39,220.6 / 927.7 | 3,162.4 / 40.48 | 46.06 ms / 2.0% / 1280 |

Read: **neutral at 36K on B50** — warm qsa_select 46.20 (unset) vs 46.06 (=1) ms (0.3%), gen 40.47 vs 40.48 t/s (0.02%), prefill 928.2 vs 927.7 t/s. Consistent with the release's own laptop note ("no faster" there; gains hypothesized only for cards with more local-memory bandwidth). 1280 launches = 10 per generated token.
Cache-confound check: every run's TTFT is consistent with genuine prefill processing at the quoted t/s (the engine's prompt-cache counters print "0 read"); the identical-text runs did NOT cross-cache in runz.
Bit-for-bit claims: NOT EXERCISED — no logits comparison run (same as-is caveat recorded in the #124 NT-ladder post); tg lines were the requested deliverable.

## 4. Serving implications + follow-ups

- No switch earns a serving change on this card: SWQ's +0.3-0.4% is below any practical bar, qin is nominally negative, QSA_SLM neutral at 36K. **Serving stays .04 / `--ctx 262144`** (restarted + verified post-window, pid 206306).
- Upgrading serving to .22.03 purely for these switches = no measured benefit here; a general .04 -> .22.03 serving upgrade would be its own A/B (not requested, not run).
- Reply draft: docs/INFERZERO-124-MOE-OPTINS-DRAFT.md (DRAFT markers; verbatim details assembled from raw/run-*.log) — POSTING GATED on user sign-off per the established rule.
- raw/: window.log, window-classes.txt (probe/sibling stamps), tarball-sha256.txt, moe-window.sh (harness), 12 run-*.log (full engine outputs).
