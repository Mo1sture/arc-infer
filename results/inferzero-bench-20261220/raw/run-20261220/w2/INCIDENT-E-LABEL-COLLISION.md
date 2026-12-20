W2 INCIDENT ADDENDUM — E-arm label collision (lane-side recording fault; recorded pre-data for W3)

WHAT HAPPENED
w2.sh's E arm looped `for v in 0 1 1 0` with labels keyed ONLY on the env value
(E-gdn-v0 / E-gdn-v1). The requested order off,on,on,off therefore ran four cells
but wrote only two log/stamp filenames: run 1 (off) and run 2 (on) were OVERWRITTEN
by run 3 (on) and run 4 (off) via the truncating `>` redirect. Lane-side recording
fault — the engine behaved identically across all four runs (all rc=0, identical
MTP acceptance lines, all-QUIET window).

RECONSTRUCTED RUN TABLE (from progress.log + window_class.txt + stamps, all committed)
- run 1 (off): 18:45:54 -> 18:50:58, wall 299 s (first --mtp use: MTP kernel JIT,
  same class as A-cold's first-step JIT), PRE 5.53/QUIET POST 4.89/QUIET.
  Generation line RECOVERED (see below): 40.45 t/s — JIT-affected even though recorded.
- run 2 (on):  18:51:18 -> 18:52:04, wall 41 s, PRE 5.06/QUIET POST 5.21/QUIET.
  Generation line LOST (log overwritten by run 3 before any poll captured it).
  Facts that survive: rc=0, wall 41 s, window class QUIET pre+post.
- run 3 (on):  18:52:25 -> 18:53:07, wall 37 s, PRE 5.22/QUIET POST 5.11/QUIET.
  FULL LOG SURVIVES (E-gdn-v1.log; stamp start 18:52:25 matches this run):
  "inferzero: ARC_GDN_SPEC_FUSE=1: verification GDN gates fused, conv history saved in update"
  "generation: 128 tokens in 2702.0 ms (47.37 t/s)"
  "MTP: 122 drafts, 72 accepted (59.0 %), 2.29 tokens per main-model pass (56 passes)"
- run 4 (off): 18:53:27 -> 18:54:09, wall 37 s, PRE 5.01/QUIET POST 4.75/QUIET.
  FULL LOG SURVIVES (E-gdn-v0.log; stamp start 18:53:27 matches this run; NO fused line):
  "generation: 128 tokens in 2758.3 ms (46.40 t/s)"
  "MTP: 122 drafts, 72 accepted (59.0 %), 2.29 tokens per main-model pass (56 passes)"

RECOVERY PROVENANCE for run 1's generation line
Captured in the lane transcript's polling output at 2026-12-20T18:51:46Z (a grep of
E-gdn-v0.log BEFORE the overwrite), verbatim:
  "generation: 128 tokens in 3164.6 ms (40.45 t/s)"
  "MTP: 122 drafts, 72 accepted (59.0 %), 2.29 tokens per main-model pass (56 passes)"
Recorded here as transcript-recovered (host log overwritten afterwards); class-stamped
JIT-affected (first --mtp use in the environment; 299 s wall vs 37-41 s warm).

REMEDY (per PRE-REGISTRATION section 4-F spirit: keep, never launder)
W3 re-runs the pre-registered off,on,on,off protocol with UNIQUE per-run labels
(E2-gdn-r1..r4) and per-cell env provenance. W3 becomes the primary reporting set
for the E arm; the W2 set is reported beside it as the incident record above.
Expected: all W3 runs warm (kernel cache persists across processes — proven in W1
by B-warm1 being clean after A-cold's JIT).