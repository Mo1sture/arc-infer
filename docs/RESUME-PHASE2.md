# Phase 2 resume prompt (paste into a fresh session)

> **SUPERSEDED 2026-12-09** by docs/RESUME-20261209.md — keep for
> history only (host-degraded framing + 32G-free constraint are obsolete).

> Committed as part of the Phase 1 exit package (2026-12-08). The master
> commit containing this file IS the handoff state; everything below is
> re-derivable from the repo. Start a NEW session and paste everything
> between the markers.

--- BEGIN RESUME PROMPT ---

resume arc-infer — Phase 2 kickoff (engine vertical slice)

Read first, in order: the arc-infer skill (skill_view name='arc-infer'),
docs/PLAN.md (decision log 2026-12-08 = Phase 1 exit), docs/QUANT-CO-DESIGN.md
(final memo — §5 production kernel-rate matrix, §6 strategy, §7 headroom),
results/2026-12-08-tier-envelope/pathology-investigation/VAL-DECODE-PATHOLOGY.md
(closed investigation; Rounds 5-6 = verdict + confirmation), and the repo's
recent git context (git log -5).

State at handoff:
- Phase 1 EXITED. Runtime = Level Zero (55-config bake-off,
  results/2026-12-07-gemv-roofline.md). Engine base = **Option A-lean**
  (user-ratified 2026-12-08): patched llama.cpp base; stock stopgap now
  (recast + dispatch-coverage allowlist); upstream the bf16-GEMV gate fix;
  engine kernel work scoped to measured top gaps. Weight format =
  **GGUF-compatible** (UD-style split topology, PLE-isolated part-2 + exact
  split.* KV types — tooling proven: scripts/val_split_ple.py).
- Target model: Qwen4-35B-A3B UD-IQ2_XXS (host ~/models/, both split parts).
  Phase 2 text in PLAN retargeted from the stale Qwen3.8-27B.
- Upstream bug report drafted (docs/UPSTREAM-BF16-GEMV-GATE.md), user-approved
  to file — BLOCKED on github creds (stored ghp_ PAT → 401 expired; gh not
  installed). Get a fresh PAT or file manually, then record the link in the
  memo provenance.
- Host gpu-host (B50, KVM guest): governance = unilateral reboots OK
  when all in-flight jobs are committed/pushed; GPU exclusive windows stand
  for benchmark campaigns. Baseline absolutes on record 2026-12-07 (UD tg
  30.4-35.8 t/s, 0.96-1.18 tok/J). Host-recovery re-measure DONE
  2026-12-08T07:28Z: host STILL degraded — idle UD tg128 5.70±0.31, zero
  majflt during run, cpuinfo 806.4 MHz pre/post, sha256sum 1GB = 16.1 s
  (64 MB/s, ~54% CPU util) → CPU-side host problem (governor/power cap,
  contention, or VM cpu.max quota — real>user gap fits throttling); stamped
  diagnostic in the investigation doc's Round 6 addendum. Until the KVM
  host is fixed, absolutes are depressed 2-6x — only same-window ratios are
  valid; re-establish baselines after host recovery (ask the user about the
  KVM host side).
- Host disk 87% (32G free). Val-split artifacts deleted post-confirmation
  (reproduce in ~10 min: scripts/val_split_ple.py + scripts/recast_ple_conv1d.py).
- Open items: quality axis (per-tier perplexity — needs an eval harness on
  host), vision scope (decision #3), multi-card (decision #4), upstream
  filing (needs a fresh github PAT), post-host-recovery baseline
  re-establishment, user-owned disk cleanup candidates
  (GSQ-RCO-IQ2_S orphan part-1 13.4 GB unloadable; ngram-BF16 40.9 GB).

Phase 2 scope (PLAN.md): converter (HF → GGUF-compatible split artifact with
dispatch-coverage vetting), single-stream decode + chunked prefill for
Qwen4-35B-A3B (correctness-verified, MTP drafting enabled), OpenAI-compatible
serving layer, structured-output parity. Kernel workstream backlog (transferred
from Phase 1, priority order from measured rates): router/small-op fusion
first (30-45 ms/tok in BOTH models, ~5-11 GB/s effective), then expert-path
maintenance, MTP fused draft-verify (4.3-4.7x/token amortization measured;
stock MTP is net-negative), sparse FA (dense-FA KV wall 2.7 GiB/tok @140k),
then XeTLA/oneDNN eval, graph capture, GDN/SSM+GQA kernels, Qwen4-specific
paths, prefill GEMM shapes.

Conventions: feature branch per task → PR → merge via Gitea API (token at
~/.config/gitea/token; push every commit); every number stamped with config +
driver/runtime versions (scripts/run_baseline.sh stamps automatically);
verification by real execution, not assertion; detached host jobs
(setsid nohup + ssh -n + watcher); long investigations get BOTH a stamped
repo record AND a plain-English breakdown for the user.

--- END RESUME PROMPT ---