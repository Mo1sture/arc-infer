# W4-EXT lane journal (small entries; annotate-never-rewrite)

## D0 — 2026-12-12T08:1xZ — lane start, ground-truth read, skeleton commit

- Read ground truth on master: #82 impl record (WI-0..WI-4, C1-C4 verdicts,
  FA_KV shares 4.00/6.50/12.19% np2@8k/np4@8k/np2@32k, batch-capacity +8.6%),
  #90 master-flip record (zero-config default-on; extension-lane interaction:
  treat=zero-config, ctrl=explicit-0), #84/#89 adopt records, W1 ladder
  (kernel fires at 140k; 140k dense KV read ~2.7 GiB/token-step),
  scripts/w4_adopt_verify.sh + w4_w2_campaign.sh + sparse_fa_batch_client.py
  (the proven mechanism), docs/MODEL.md (KV architecture facts), PLAN.md
  decision-log tail (this lane's dispatch recorded at EOF).
- Host verified at start (08:12Z): build-sycl server ee3cc12620d96091 /
  bench 52d955d26c0418 / lib f38354fdd13ecff1 (the #90 flipped build —
  verified, NOT rebuilt); xe driver bound, renderD128 present, dmesg wedge
  count 1 (historical, host idle load 0.23), 0 sibling lane processes;
  disk 62G free; power rails present (energy1=card, energy2=pkg on card1).
- Window state at dispatch: sha256-1GB probes 5.31/5.37/5.62 — QUIET band
  (3 consecutive <= 6.2). Acquisition is still probe-gated per arm (windows
  decay; per-arm stamps are the campaign truth).
- Skeleton commit: record dir + IMPL-LOG + frontier script + pre-registration
  docs to follow in small commits (work-style mandate).
