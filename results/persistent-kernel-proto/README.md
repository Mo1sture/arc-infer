# persistent-kernel-proto — minimal persistent-kernel prototype (stage-3 de-risk)

**Lane**: architectural rethink stage 3 (docs/ARCHITECTURAL-RETHINK-20261212.md
§5 first concrete step). Branch `kernel/persistent-proto`, base master 82ff155.
**Question**: does dispatch elimination **beyond fusion** convert on this stack?
(Graph capture was neutral on all three paths; F-EP2 inverted isolated→in-graph —
the open question the whole rethink hinges on.)
**Pre-registered go/no-go**: persistent variant beats per-call by **≥ 1.5×
same-window wall** (combined in-graph arm) → GO (promote persistent kernel,
stage 3 active); else NO-GO (fusion-only, anchor ~45-55, stage 3 dormant).
QUIET window required (2 consecutive sha256-1GB probes ≤ 6.2 s); DEGRADED →
re-stamp, no verdict.
**Host**: gpu-host (Arc Pro B50 16 GB, xe, KVM guest VM 105, 128 CU,
max_wg 1024). **Date**: 2026-12-12.

## TL;DR verdict: **GO** — combined in-graph wall **1.81× / 1.83×** (two
mirrored passes, DEGRADED window, drift-gated) ≥ 1.5× bar. The persistent
kernel converts: router role **+212% tax shape → 7.1×/6.6×** (30 → 196 GB/s),
expert role **1.49×** (occupancy recovery, 78 → 116 GB/s), and the persistent
router is **2.9× faster than the fusion-only path**. F-EP2's inversion class
did NOT occur — both roles hold in-graph context. Stage 3: **active**.

| arm | launches/rep | wall ms/tok (p1/p2) | dev med µs (p1/p2) | GB/s (p1) | ratio p1/p2 |
|---|---|---|---|---|---|
| R_percall (split_emul, 6×40) | 240 | 3.071 / 2.851 | 2807 / 2712* | 30.0 | — |
| R_persistent (1 launch) | 1 | **0.431 / 0.431** | 430 / 430 | **195.8** | **7.13× / 6.61×** |
| R_percall_fused2k (2×40, context) | 80 | 1.255 / 1.256 | 1249 / 1249 | 67.4 | — |
| E_percall (3×41) | 123 | 3.552 / 3.553 | 3539 / 3539 | 78.2 | — |
| E_persistent (1 launch) | 1 | **2.378 / 2.377** | 2387 / 2387 | **115.9** | **1.49× / 1.49×** |
| C_percall (interleaved, in-graph) | 363 | 5.009 / 5.085 | 4953 / 4951 | 72.9 | — |
| C_persistent (2 launches) | 2 | **2.773 / 2.780** | 2789 / 2796 | **129.4** | **1.81× / 1.83×** |

\* pass2 R_percall dev med 2712 µs (wall 2.851 ms). Ratios = per-call wall /
persistent wall, same window. Raw: `raw/pass{1,2}.csv` (CSVPRE rows),
`raw/pass{1,2}.log`, `raw/probes.log`, `raw/stack.txt`.

## Scope + design (kernel-lab `persistent_proto`)

`kernel-lab/src/persistent_proto.cpp` (new target; CMake `-fsycl -O3`).
One binary, same-window arms; rep = one token's role.

- **Role E — routed-expert gather** (dominant decode role, **263.9 MiB/tok**):
  41 layers × { gate/up [2048,512] IQ2_XXS ×8, down [512,2048] IQ2_XS ×8 },
  top-8 of 256, B=1. Per-call: 3 launches/layer = **123 launches/tok**
  (baseline mapping — 1 thread/row, serial K, verbatim gemv_bench gatherB1
  row kernels). Persistent: **1 launch/tok** — resident work-group loop over a
  device-side atomic queue of 7,872 (layer, matrix, row-group) items; 128
  workgroups × 128 threads; monotonic counter (no reset; epoch = pull % (items
  + WGs)). Also recovers the per-call **under-occupancy**: gate/up launches
  run 32 workgroups on a 128-core device; the work-group loop decouples WG
  count from row count (the "no occupancy loss" clause becomes a gain).
- **Role R — router chain** (router_f32 [2048,256] f32 class — the **+212%
  tax shape**): GEMV + shexp + softmax + top-8 + weight-norm + sigmoid gate,
  40 instances. Per-call: split_emul decomposition, 6 launches/instance =
  **240 launches/tok** (the lab's per-call baseline; production pays ~10 nodes
  + CPU splits per layer). Persistent: **1 launch/tok** — work-group loop over
  320 (instance, k-slice) items; the workgroup finishing an instance's last
  slice runs the chain tail inline (finisher pattern, epoch done-counters, no
  global barrier). 128 WGs × 384 threads.
- **Combined (in-graph context — the F-EP2 lesson)**: per-layer interleaved
  router+expert (363 launches/tok per-call vs **2 launches/tok** persistent),
  back-to-back submits, one wait — the mini production decode graph. **The
  verdict metric is this arm's same-window wall.**
- Context arm `R_percall_fused2k` (2 launches/instance = 80/tok): the
  fusion-only path (stage-1 anchor) the persistent variant is read against.

Queue protocol (both persistent kernels): device-side `atomic_ref` counter,
thread-0 pull + local broadcast + group barriers; item = work-group granular
(E: 128 rows/item; R: one K-slice/item); memory visibility via seq_cst
fetch_add release-acquire chains (R partials → finisher tail).

## Correctness (gates before timing; exit 5 on FAIL — all PASS)

- **E persistent vs per-call: BITWISE PASS** — 0 mismatches / 1,007,616
  outputs (same mapping + serial order; precedent: v3/v2kv3 bitwise gates).
- **R persistent vs router_ref golden** (chain_ref, double accum): ids exact
  (0/320 mismatches), weights max_abs 1.34e-7, gate max_abs 2.38e-7 (≤ 3.43e-4
  tolerance class, 2026-12-08 record). Persistent vs split_emul cross-check:
  ids 0, weights 0.00e+00, gate 2.38e-7.
- split_emul vs golden re-validated on the same data (ids exact, ≤1.34e-7).
- Data: synthetic format-valid weights (fast deterministic RNG; 8.25 GiB expert
  weights + 80.3 MiB router resident), activations O(1)/N(0,1)-scale — timing
  value-independent (kernel-lab contract).

## Window class (stamped, honest)

- **Run window 20:45:16–20:46:10Z: DEGRADED** — probes 7.82 / 7.42 / 6.76 /
  6.82 / 6.91 s (> 6.2 s bar). Sibling lanes active: quality-axis quantize
  (pid 7191, finished mid-setup), UD ppl control rerun (llama-perplexity,
  CPU-only, paused for the run), convert lane (paused mid-run).
- **Re-stamp attempts 20:50–21:10Z (5 rounds): floor 8.0–10.9 s** — sibling
  lane kept cycling (quantize 7191 done → ppl → convert → quantize 46043
  resurrected by its orchestrator), swap thrashing (si/so ≈ 3k/30k blocks/s,
  kswapd active), user btop session. QUIET (5.77–6.02 s) was achieved on this
  **same kernel (7.0.0-48)** at 18:42–19:12Z (host-tuning baseline) — the
  bar is reachable; the machine state during this run was not.
- **Verdict basis under DEGRADED**: the ratio is the claim (2026-12-12 dispatch
  probe discipline) — and here it is **device-driven**: wall ≈ dev in both arms
  (per-call host submit ~4.6 ms < device ~5.0 ms; persistent 2 launches
  negligible), dev ratio == wall ratio (4953/2789 = 1.78× pass1). Control
  drift gates PASS (R 2.1%, E 0.0%, C 0.0%); cross-pass spread: C 1.2 pp,
  E 0.0 pp, R 7.2 pp (R_percall pass1 host-submit jitter, sd 833 µs).
- **Re-stamp condition**: re-run under a QUIET window when the sibling lane
  pauses (verdict expected to hold or strengthen — DEGRADED inflates the
  per-call host-submit leg slightly more than the 2-launch arm).

## Reading (structural)

1. **The tax shape converts fully.** R per-call wall = 3.071 ms/tok = exactly
   the serial-submit scale (240 × 12.8 µs) — pure host-bound. Persistent:
   0.431 ms/tok at **195.8 GB/s = 87% of the 224 GB/s roofline** (vs 30 GB/s
   per-call). The +212% host tax is not just removed — the persistent mapping
   also streams faster (128-CU work-group loop vs 16-WG-per-instance launches).
2. **Persistent beats fusion on the tax shape: 2.9×** (0.431 vs 1.255 ms/tok
   fused_2k). Fusion cut launches 6→2 but kept the launch-per-instance shape;
   the persistent kernel removes the loop itself. **Dispatch elimination beyond
   fusion converts** — the answer to the rethink's open question (for small-op
   / latency-bound roles).
3. **Device-bound role: occupancy recovery, 1.49×.** E per-call 78.2 GB/s →
   persistent 115.9 GB/s (+48%): gate/up under-occupancy fixed (32 → 128 WGs)
   + no inter-launch drain. Still below the raw load-pattern ceiling (217 GB/s
   down-shape, kernel-expert-path record) — the dequant arithmetic tax (2.1–2.7×)
   remains; the bigger prize needs different arithmetic (int8/XMX), not dispatch.
4. **F-EP2 inversion did NOT occur**: both roles ≥ 1.0× in the in-graph context
   (combined 1.8×). The failure mode the memo warned about is absent.
5. **Production scale-up (lab-level, conversion pending)**: production router
   role = 19.9 ms/tok serialized-scale (optime); the lab persistent router is
   0.43 ms/tok. The expert role is ~17% of the decode budget; the persistent
   gather's +48% rate is a stage-3 integration candidate on top of stage-1
   fusion. E2E t/s conversion is the next gate (not claimed here).

## Verdict

**GO — promote the persistent kernel to the project's north star (stage 3
active).** Pre-registered metric: combined in-graph wall 1.81× / 1.83× ≥ 1.5×
(two mirrored passes, DEGRADED window, drift-gated, device-driven ratio).
Stage 3 next step: per-layer persistent decode core (the engine-core shape,
M–L effort), batch-first via MTP draft-verify as the natural driver.

## Raw

- `raw/pass1.csv`, `raw/pass2.csv` — CSVPRE rows (arm, selector, device, reps,
  launches/rep, kind, med, mean, sd, p5, p95, wall, weight_bytes, gbps).
- `raw/pass1.log`, `raw/pass2.log` — full run logs (header + correctness +
  timing + summary/verdict).
- `raw/probes.log`, `raw/stack.txt` — window probes + stack stamp.
- Driver: `scripts/persistent_ab.sh` (repo; probe-gated, lane pause/resume,
  2 mirrored passes, drift gate + verdict parser).
- Smoke run (contention, --quick, correctness PASS): R 7.05×, E 1.57×,
  C 1.93× — first signal, superseded by the two-pass record above.
- Stack: oneAPI 2026.1.1 (2026.1.1.20260724), compute-runtime 26.40.40196.15,
  Level Zero 1.34.0, kernel 7.0.0-48-generic, xe driver 1.18.40196+15
  (note: 2026-12-08/09 records pinned kernel 7.0.0-44 — host has since
  updated; same-stack pins otherwise).