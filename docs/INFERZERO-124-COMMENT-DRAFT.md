# INFERZERO-124-COMMENT-DRAFT - short cross-comment for issue #124 (the B50 thread)

STATUS: DRAFT for parent/user sign-off - NOT posted by the lane. Post AFTER the
[Results] issue is filed so {ISSUE_URL} can be replaced with its permanent link
(the posting parent fills it and re-asserts the DRAFT-block extraction before POST).
Context: rizagp asked on 2026-12-20T03:38Z for ARC_GDN_SPEC_FUSE timings with
--mtp on more cards; this answers from 1x Arc Pro B50 (KVM guest, Gen3 x2 link).

DRAFT-BEGIN

Arc Pro B50 16 GB, single card, Linux (KVM guest, Ubuntu 26.04.1, kernel
7.0.0-48-generic, xe driver, compute-runtime 26.40.40196.15) - inferzero
2026.12.20.02 (822d6d6d), model Qwen4-35B-A3B-UD-IQ2_XXS (Unsloth 2-shard),
--mtp --text-file tests/draft_prompt_code.txt (53 tokens) --n 128, warm, fresh
process per run.

ARC_GDN_SPEC_FUSE, off/on/on (clean re-run; a first 4-run attempt hit a
lane-side log-label collision, disclosed in our records):

| run | fuse | generation t/s | TTFT | MTP |
|---|---|---|---|---|
| r1 | 0 | 47.64 | 256.5 ms | 122/72 (59.0 %), 2.29 tok/pass |
| r2 | 1 | 46.93 | 252.0 ms | 122/72 (59.0 %), 2.29 |
| r3 | 1 | 48.81 | 247.3 ms | 122/72 (59.0 %), 2.29 |

Pooled with the first attempt's surviving warm pair (on 47.37 / off 46.40):
off mean 47.02 (n=2) vs on mean 47.70 (n=3) = +1.5 %, ranges overlap - no
demonstrated generation gain on this card/model at this n, and correctness-
neutral as claimed (acceptance identical in all six warm runs; the fused-path
line present on the on-runs, absent on the off-run). Full numbers, the record,
and a [Results] report for this setup: {ISSUE_URL}

_Written with Hermes_
DRAFT-END

---
## Parent notes (NOT part of the postable body)

- Post order: issue first (get its number/URL), then this comment with
  {ISSUE_URL} replaced by the issue's permanent URL; re-extract the DRAFT block
  verbatim (assert markers), ASCII-check, footer last-line check, then POST.
- One comment per thread rule applies (this IS the one comment for our part of #124).
- If the issue post is deferred or edited, this comment's numbers must still match
  the issue's E-arm section (same raw sources: raw/run-20261220/w3/).
