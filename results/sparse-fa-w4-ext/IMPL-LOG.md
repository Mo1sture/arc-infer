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

## D1 — 2026-12-12T08:2xZ — frontier sweep launched; campaign driver + parser built & dry-run-validated

- Frontier sweep LAUNCHED detached 08:19:53Z (OUT host ~/arc-infer-w4-ext/OUT-frontier-1):
  15 cells (P0 preflight + 14 grid cells, ascending total-KV order), zero-config
  server env, load+health+mini-gen feasibility test per cell (the wedge-class
  lesson: alive != executing). Stack stamped: tree b2f3b8b0d dirty=3 (the W4
  working stack — undisturbed), server ee3cc12620d96091 / bench 52d955d26c0418 /
  lib f38354fdd13ecff1 (the #90 flipped build — verified, NOT rebuilt).
- First results: P0 FEASIBLE (rc 0/0, probes 5.36/5.44 QUIET, mini-gen 9.178
  t/s agg — device executes kernels), F32_2 FEASIBLE (rc 0/0, probes 5.38/5.33).
  Window QUIET throughout the sweep start (acquisition stamps != campaign
  truth — per-arm stamps continue).
- Campaign driver + verdict parser BUILT and dry-run-validated BEFORE launch:
  the parser reproduces #82's C3 arithmetic EXACTLY (+13.44% from their raw
  committed numbers) and handles the violator/replacement + TIME-DROP marker
  classes correctly on synthetic rows. Position-based parsing (the #89/#90
  schema quirk); leading-numeric tps extraction.
- Cell selector written (w4ext_select.py — PIT-CHECK 1: selection recomputed
  from frontier_index.csv by script, PREREG §3 priority P0-P4).
- Commit discipline: skeleton (7a3ab28) -> campaign+parser -> this entry;
  record grows in small commits from here.

## D2 — 2026-12-12T08:3xZ — frontier map COMPLETE (14/15 class-correct); campaign LAUNCHED

- Sweep-1 COMPLETE 08:29:53Z rc=0 (all 15 cells stamped, zero UNTESTED).
  Map of record: results/sparse-fa-w4-ext/FRONTIER-MAP.md + raw/frontier/.
  Boundary measured between 196,608 (F96_2 FEASIBLE — the ONE prediction
  uncertainty, resolved upward consistent with the LZ 17.1GB view) and
  262,144 tokens (F32_8/F64_4 INFEASIBLE). 140k x 2 INFEASIBLE (the
  headline batch cell closes honestly as not-servable at np2; 140k x 1
  FEASIBLE — single-stream 140k remains servable, W1 continuity re-stamped
  on the flipped build). All np8/np16 grid cells INFEASIBLE. Failure mode:
  memory-fit class (failed to create context at load; tails stamped).
  Window: 29/30 probes QUIET (one MARGINAL blip 6.49s on F140_2 pre —
  stamped not laundered); sibling=[] every cell; zero-config env proof in
  every envknobs column (GGML_SYCL_FEP2=0 only).
- Sweep-2 addendum (stamped lane decision — the np8+ stacking question is
  only answerable at the 8k class where the +8.6% finding lives): F08_8
  (np8@8k) + F08_4 (np4@8k) BOTH FEASIBLE 08:33Z (mini-gen executed 99.88
  / 81.033 t/s agg). Evidence raw/frontier-2/.
- PIT-CHECK 1 (script-driven selection): w4ext_select.py over both frontier
  dirs -> CELLS="C_cont:2:32768 C_ext1:2:65536 C_stack8:8:8192
  C_stack4:4:8192 C_int:2:98304" (5 cells; addendum stamped in output).
- CAMPAIGN LAUNCHED detached 08:33:44Z (OUT host ~/arc-infer-w4-ext/OUT-campaign-1,
  log campaign-1.log): probe-gated hunt (2 consec <= 6.2s @120s cadence,
  deadline 120min -> stable-fallback/DEFER rc=3; HARD_STOP 13:00Z), W0-class
  tg128 control anchor first (healthy >= 34.9), then per-cell cen_treat/
  cen_ctrl census arms + A-B-A rate arms (n_predict=128) + on_b2 piggyback
  on C_cont + 1Hz power watcher (tok/J report-only) + violator re-run
  protocol + AGGREGATE abort floor 5 + per-cell TIME-DROP rule.
  Estimated ~1.6-1.8h of arms; expected completion ~10:2xZ.
- Commits: frontier map + selector addendum rule (this entry follows).
