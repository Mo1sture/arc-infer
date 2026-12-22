# INFERZERO-124-MOE-OPTINS-DRAFT - the 2026.12.22.03 opt-in answer (DRAFT)

STATUS: DRAFT for parent/user sign-off - NOT posted. Answers rizagp's comment
7932620881 (2026-12-22T01:09:40Z) in issue #124
(https://github.com/rizagp/inferzero/issues/124). Measurement record:
results/inferzero-moe-optins-20261222/ on Gitea (this repo). Posting parent:
re-extract the DRAFT block verbatim (assert the marker LINES occur exactly
once each), ASCII-check, footer last-line check, then POST. Do not edit
numbers inside the block; the verbatim details were assembled mechanically
from raw/run-*.log at draft time - if a re-extract ever disagrees, the raw
logs win.

Context: release 2026.12.22.03 (dfb39b94), tarball sha256s recorded in
raw/tarball-sha256.txt. The requested protocol ran verbatim (kit prompt file,
order, two passes) plus the B-series QSA_SLM add-on on a ~36K real-text prompt
with --prof-gen. Window quality: all runs bracketed by the sha256-1GB quiet
probe (3.36-3.62 s readings, QUIET <= 6.2 s class), all rc=0, idle dockerd
co-tenant disclosed in window-classes.txt. Serving was stopped for the window
and restarted afterwards on the .04 tree / --ctx 262144 (verified UP, pid
206306) - the tests changed no serving decision (neutral on B50).

DRAFT-BEGIN

Answering comment 7932620881 - the 2026.12.22.03 opt-ins, timed on an Arc Pro
B50 16 GB single (KVM guest, Ubuntu 26.04.1, kernel 7.0.0-48-generic, xe
driver, compute-runtime 26.40.40196.15). Model Qwen4-35B-A3B-UD-IQ2_XXS
(Unsloth 2-shard), fast mode (ARC_FN_PRECISE=0), your kit prompt file
bench/prompts/qwen-prose-3584.ids.txt (3,584 tokens), --n 128, fresh process
per run, the order you gave, then the same four again. Release 2026.12.22.03
(dfb39b94); tarball sha256: kit cf65f80de4f130e1b6bb13067ce490ca57e4b9ad380427c7bf0f1a4eaad1380c, eng 64942f4e01a5e272a0966fa3d5a12a5eb7aeff81ad63505c2bec4e8b616d4abe. Every run
bracketed by the sha256-1GB quiet probe - readings 3.36-3.62 s, the quiet band
on this box - and all twelve runs rc=0; one idle dockerd co-tenant is present
on the box and is disclosed in the window's class file.

1. THE EIGHT tg LINES (your order, twice):

| run | env | TTFT (3,584-tok prompt) | gen 128 tok |
|---|---|---|---|
| 1 | as is | 24968.5 ms / 143.5 t/s | 14400.3 ms / 8.89 t/s |
| 2 | ARC_MOE_PLAN=qin=1 | 3708.6 ms / 966.4 t/s | 2580.0 ms / 49.61 t/s |
| 3 | ARC_MOE_GU_SWQ=1 | 3657.9 ms / 979.8 t/s | 2549.0 ms / 50.22 t/s |
| 4 | both | 3665.4 ms / 977.8 t/s | 2565.0 ms / 49.90 t/s |
| 5 | as is | 3648.2 ms / 982.4 t/s | 2556.9 ms / 50.06 t/s |
| 6 | ARC_MOE_PLAN=qin=1 | 3656.1 ms / 980.3 t/s | 2577.2 ms / 49.67 t/s |
| 7 | ARC_MOE_GU_SWQ=1 | 3671.9 ms / 976.1 t/s | 2545.9 ms / 50.28 t/s |
| 8 | both | 3654.9 ms / 980.6 t/s | 2569.0 ms / 49.82 t/s |

Run 1 is the first-run-after-the-update cell - the kernel compilation your
release notes describe (8.89 t/s gen, 143.5 t/s prompt) - labeled, not part
of the reads. The read, runs 2-8 against run 5 as the as-is baseline:

- ARC_MOE_GU_SWQ=1: 50.22 / 50.28 vs 50.06 = +0.3 / +0.4 % - the sign of
  your laptop's +1.7 % at about a quarter of its size. The fused kernel DID
  build here: no "did not build" fallback line in any run (the string is in
  the binary and was checked for it).
- ARC_MOE_PLAN=qin=1: 49.61 / 49.67 vs 50.06 = -0.8 / -0.9 % - nominally
  NEGATIVE on this card, consistently in both passes. Its start line prints
  (ARC_MOE_PLAN=qin=1; verbatim in the details block).
- both: 49.90 / 49.82 = -0.3 / -0.5 %.
- Reproducibility: same-config pass-to-pass spread is 0.12-0.16 %, so the
  small consistent pattern above sits above our measurement noise - with the
  limitation stated: the as-is warm baseline is a single sample (run 1 was
  the cold cell). Bottom line on B50: neither switch is a practical
  generation win, and qin is nominally slightly negative here.

2. ARC_QSA_SLM, THE B-SERIES ADD-ON: unset against =1 after a long prompt,
with --prof-gen. Prompt: 36,386 tokens of real text (a CHANGELOG slice via
--text-file - your ask named the length, not a file), --n 128:

| run | env | TTFT | gen 128 tok | qsa_select |
|---|---|---|---|---|
| 1 | unset | 39183.1 ms / 928.6 t/s | 3249.1 ms / 39.40 t/s | 46.20 ms / 2.0 % / 1280 launches |
| 2 | unset | 39200.2 ms / 928.2 t/s | 3162.8 ms / 40.47 t/s | 46.20 ms / 2.0 % / 1280 |
| 3 | ARC_QSA_SLM=1 | 80299.7 ms / 453.1 t/s | 11387.0 ms / 11.24 t/s | 46.41 ms / 2.0 % / 1280 |
| 4 | ARC_QSA_SLM=1 | 39220.6 ms / 927.7 t/s | 3162.4 ms / 40.48 t/s | 46.06 ms / 2.0 % / 1280 |

Run 3 is the first-use cell for the =1 kernels (11.24 t/s, labeled). The
warm read, runs 2 vs 4: qsa_select 46.20 vs 46.06 ms (0.3 %), gen 40.47 vs
40.48 t/s (0.02 %), prompt 928.2 vs 927.7 t/s - NEUTRAL at 36K on this card,
matching your laptop note that it is no faster there; the selection runs 10
launches per generated token (1280 / 128) either way. The bit-for-bit claim
is NOT EXERCISED here (no logits comparison run - the same caveat we recorded
for the XUNPACK ladder); the tg lines are the deliverable you asked for.

One observation, not asked: warm prompt processing on .22.03 fast reads
966-982 t/s at 3,584 tokens (the kit file is real-text token ids; not
directly comparable to the synthetic-token 4K numbers from earlier threads).

<details><summary>Verbatim engine lines per run: the switches-set start
lines, the ARC_MOE_PLAN line where set, the prompt/TTFT and generation
lines, the qsa_select lines and the first-step JIT notes where printed
(assembled mechanically from the run logs at draft time)</summary>

```text
== 1 as-is (COLD: first run after the update, kernel JIT)  (run log: run-m1a-asis.log) ==
prompt: 3584 tokens | time to first token 24968.5 ms (143.5 t/s)
generation: 128 tokens in 14400.3 ms (8.89 t/s)
== 2 ARC_MOE_PLAN=qin=1  (run log: run-m1b-qin.log) ==
inferzero: ARC_MOE_PLAN=qin=1
prompt: 3584 tokens | time to first token 3708.6 ms (966.4 t/s)
generation: 128 tokens in 2580.0 ms (49.61 t/s)
== 3 ARC_MOE_GU_SWQ=1  (run log: run-m1c-swq.log) ==
prompt: 3584 tokens | time to first token 3657.9 ms (979.8 t/s)
generation: 128 tokens in 2549.0 ms (50.22 t/s)
== 4 both  (run log: run-m1d-both.log) ==
inferzero: ARC_MOE_PLAN=qin=1
prompt: 3584 tokens | time to first token 3665.4 ms (977.8 t/s)
generation: 128 tokens in 2565.0 ms (49.90 t/s)
== 5 as-is  (run log: run-m2a-asis.log) ==
prompt: 3584 tokens | time to first token 3648.2 ms (982.4 t/s)
generation: 128 tokens in 2556.9 ms (50.06 t/s)
== 6 ARC_MOE_PLAN=qin=1  (run log: run-m2b-qin.log) ==
inferzero: ARC_MOE_PLAN=qin=1
prompt: 3584 tokens | time to first token 3656.1 ms (980.3 t/s)
generation: 128 tokens in 2577.2 ms (49.67 t/s)
== 7 ARC_MOE_GU_SWQ=1  (run log: run-m2c-swq.log) ==
prompt: 3584 tokens | time to first token 3671.9 ms (976.1 t/s)
generation: 128 tokens in 2545.9 ms (50.28 t/s)
== 8 both  (run log: run-m2d-both.log) ==
inferzero: ARC_MOE_PLAN=qin=1
prompt: 3584 tokens | time to first token 3654.9 ms (980.6 t/s)
generation: 128 tokens in 2569.0 ms (49.82 t/s)
== Q1 unset  (run log: run-q0-qsa-unset-1.log) ==
prompt: 36386 tokens | time to first token 39183.1 ms (928.6 t/s)
generation: 128 tokens in 3249.1 ms (39.40 t/s)
  qsa_select              46.20 ms    2.0%  (1280 launches)  -
== Q2 unset  (run log: run-q1-qsa-unset-2.log) ==
prompt: 36386 tokens | time to first token 39200.2 ms (928.2 t/s)
generation: 128 tokens in 3162.8 ms (40.47 t/s)
  qsa_select              46.20 ms    2.0%  (1280 launches)  -
== Q3 ARC_QSA_SLM=1 (COLD: first use of the =1 kernels, JIT)  (run log: run-q2-qsa-slm1-1.log) ==
prompt: 36386 tokens | time to first token 80299.7 ms (453.1 t/s)
generation: 128 tokens in 11387.0 ms (11.24 t/s)
  qsa_select              46.41 ms    2.0%  (1280 launches)  -
== Q4 ARC_QSA_SLM=1  (run log: run-q3-qsa-slm1-2.log) ==
prompt: 36386 tokens | time to first token 39220.6 ms (927.7 t/s)
generation: 128 tokens in 3162.4 ms (40.48 t/s)
  qsa_select              46.06 ms    2.0%  (1280 launches)  -
```

</details>

Measured 2026-12-22T01:33-01:46Z on the box above.

DRAFT-END
