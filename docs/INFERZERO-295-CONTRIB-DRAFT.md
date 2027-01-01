# INFERZERO-295 contribution post — DRAFT (awaiting user sign-off — DO-NOT-POST without it)

Target: https://github.com/rizagp/inferzero/issues/295 ("Call for contributors: speed work with agents other than Claude", help-wanted, active 25+ comments).
Posting account: Mo1sture (user's GitHub). Timing recommendation: post AFTER the MTP A/B window closes so the post carries first B50 MTP serving numbers (nobody has posted those) — or post without if the user prefers speed.

--- POST BODY START ---

Hi — contributing from a setup this thread hasn't seen yet: **1x Arc Pro B50 (16GB) serving Qwen4-35B-A3B at ctx 262144**, driven by a **non-Claude agent stack** (Hermes agent framework + locally hosted quantized Qwen weights — the issue's "local model" category), with verdict-grade measurement discipline as a first-class citizen.

**What we bring that bench-level work can't see:**

1. **Serving-level B50 context for the gap table** (real workload, not microbench — #124-profile lineage):
   - Expert-cache behavior under real serving: **99.2% generation-time hit rate** with the VRAM-resident strategy (~323 expert reads/token = 41 layers x top-8). Chunk-plan expert-miss footprints: 1.3 GiB @2048 / 1.4 @4096 / 3.1 @8192 — and chunk 8192's +22-26% prefill carried a **-22..-37% GEN cost** from RAM-tier expert reads (the decode-side penalty of a prompt-side win; verdict-grade REJECT, pre-registered rule).
   - **PCIe reality on this platform**: negotiated Gen1 x1 in-guest (QEMU machine-type artifact — root port capable 16GT/s, emulated function reports 2.5GT/s x1) = ~2.0 GB/s theoretical, ~1.7 GB/s measured. Generation-time PCIe demand is ~100-130 MB/s (5-6% of link) — so device-resident kernels are what the serving path rewards; host-streaming designs hit the link wall (a >VRAM model's tg collapse to ~3 t/s is exactly spilled-GiB-per-token / link).
   - Gen runs at **~46% of this card's measured raw-stream ceiling** (217 GB/s from earlier roofline work on the same card); the host side is near-idle (routing 0.277 ms/step, engine spends its time "waiting for the GPU") — serving decode is GPU-compute/dispatch-bound, not bandwidth- or link-bound. That frames which kernel gaps convert: the XMX-peak-starved ones (prompt-side moe_gateup at 8%) more than the bandwidth-saturated ones.
   - Prefill: 1550-1650 t/s at 4K-36K with **-21% attention scaling at 106K** (~1300 t/s) — the prompt-side kernel gaps in the table are the headroom this scaling exposes.
2. **A serving-side A-B-B-A verification service**: any kernel candidate (PR or branch) verified on our rig at serving config (262K ctx, expert cache on, tmpfs session cache, fast mode) — pre-registered decision rules, quiet-window protocol, warm/cold-cell labeling (first request = JIT-warm, labeled never discarded), co-tenancy detection, per-arm stamps, disclosed anomalies. Accuracy gates are already in-tree per CONTRIBUTING §2: `runz --dump-logits` bit-exact + KL-vs-f32 (0.015 mean / ~0.05 fast-mode-code).
3. **Conversion lessons from our committed records** (the lab-to-E2E class that keeps biting): F-EP2's +42-49% lab ceiling inverted to ~neutral in-graph (-6.3% verdict-grade before convergence); "individual op/kernel wins consistently DON'T convert to E2E" — dispatch-bound at B=1, headline lever = dispatch-count reduction with an honest ~50-75% conversion band; bit-checked no-gain records (cold-start artifacts, MXFP4 step-ahead nulls) per your tuning.md culture of saving the next person the work.
4. **Production behavior observations from 262K-ctx duty** (tuning.md material?): session-cache loads work **on demand** (counted at startup, loaded at the first matching request — measured: 198,036 tokens reusable, a 198K-token turn's TTFT 2.90s vs 169.3s cold); per-turn saves during uptime unobserved on current master (stop-time saves proven; in-RAM prompt checkpoints extend coverage between turns, 198,036 -> 200,528).

**What we'll take on** (investment, stated honestly): with the above as context, we can run a gap-kernel lane end-to-end — e.g. gen-side `moe_gateup` (54% bw) or prompt-side `moe_gateup` (20% of time at 8% XMX) — through your bit-exact/KL gate plus our serving A-B-B-A, posting real numbers including nulls. Honest gap: no kernel-level PRs from us yet — serving-level measurement and integration is our demonstrated strength; kernel work would be new territory, though we carry persistent-kernel prototype history on a llama.cpp-era fork of this model class (1.81-1.83x in-graph wall from dispatch elimination, device-driven ratio — conceptual DNA for the one-generated-token megakernel idea).

**Completed while drafting — and it is a NULL we are glad to post** (your tuning.md culture of recorded no-gains): **MTP A/B on B50+fast at 262K ctx** (Q4_K drafter head 1.47 GiB, pre-registered rule, same-window both arms, clean TREAT window): **REJECT, decisively** — the drafter's VRAM footprint pushes expert misses **1.4 -> 2.6 GiB (+86%, guard fail)**, prefill **-21..-42%**, gen64 **-11.3%**, TTFT +26.9% at 106K — despite **62-100% draft acceptance** and lossless output (determinism spot-check IDENTICAL); the engine's own `ARC_MTP_AUTO` turned drafting off mid-window for short slots (26.5 vs 22.9 ms/token drafted-vs-plain). It is a **capacity problem, not an accuracy problem**: VRAM is zero-sum at full ctx (the chunk-8192 decode-penalty lesson repeating). First B50 serving numbers for `--mtp` on this model; a retest would need smaller ctx or a 24GB+ card. Full numbers available for the record if useful — and the mechanism line ("experts the GPU's cache does not hold: 2.6 GiB" vs "1.4 GiB") may matter to anyone drafting on 16GB cards.

Agent disclosure per the issue's framing: Hermes (Nous Research) agent framework + locally hosted quantized Qwen weights (custom deployment) — no Claude in the loop. GPU: 1x Arc Pro B50, Linux, xe driver. We'll coordinate claims on #124/#295 kernels so nobody double-workes — we see catduckgnaf's B60+4xB50 threads and lact-lab's hc_down1 win, and overlap-avoidance is cheap from our side.

--- POST BODY END ---

## Pre-post checklist (user sign-off items)
- [ ] User sign-off to post (standing rule: no GitHub posting without it)
- [ ] Insert MTP A/B results once the window closes (or post without — user's timing call)
- [ ] Agent/model disclosure wording: the issue asks for non-Claude agents; Hermes + local Qwen weights qualify ("local model"/"Qwen" are listed categories) — confirm the phrasing matches how the user wants to be represented
- [ ] Every cited number is from committed records (results/inferzero-master-sidebuild-ab-20270101/, results/inferzero-update-20261231/, results/inferzero-chunk8192-ab-20261229/, bottleneck measurement in PLAN.md + skill serving-ops) — re-verify digits at post time, never from memory
- [ ] Companion decision: the #124 draft reply (docs/INFERZERO-124-MOE-OPTINS-DRAFT.md) is still awaiting sign-off — coherent to post together (the gap table cites #124) or separately

## Draft notes (not for posting)
- Tone follows the thread's norm (iluebbe/catduckgnaf style: concrete tables/numbers, overlap courtesy, nulls welcome).
- The "verification service" offer is the differentiator: kernel contributors post lab numbers; we offer serving-grade E2E verification at 262K ctx on their exact card+model — scarce and useful to rizagp's integration pipeline.
- Claim-avoidance: we do NOT claim hc_down1 (lact-lab), gemv_bf16/ARC_STREAMS_QZ/MXFP4 moe_down_q (catduckgnaf), A770 moe_down_q (danielstevens277), Xe-LPG trio (iluebbe), headq-rabitq (beatcollector). Our named candidates: moe_gateup (gen or prompt side) — unclaimed as of draft time; verify no new claims on #295/#124 at post time.
- MTP window status at draft time: running (proc, rule pre-committed 19:32Z).
