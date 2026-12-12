# 2026-12-12 architectural-rethink — dispatch-overhead probe

**Lane**: architectural rethink (steering option 5, user selection 2026-12-12
"lets start on 3"; docs/PLAN.md decision log). Optional premise-validation
probe for docs/ARCHITECTURAL-RETHINK-20261212.md.
**Host**: gpu-host (Arc Pro B50 16 GB, xe driver, KVM guest VM 105).
**Instrument**: kernel-lab `gemv_bench` (~/kernel-lab, LZ selector
`level_zero:gpu:0`), `--quick`, `stream` + `gatherB1` variants. `dev` =
event device time (first-event start → last-event end); `wall` = host
submit+wait per rep (includes dispatch overhead). The wall−dev gap IS the
per-call host tax.

## Window class (stamped, honest)

- **DEGRADED** — sha256-1GB probes 10.17 s / 10.34 s (2026-12-12T19:59Z):
  above the 8.7 s MARGINAL ceiling, inside the 13.0 s DEGRADED band. NOT
  QUIET (bar = 2 consecutive ≤6.2 s).
- **sibling_active = yes**: the quality-axis iq3s quantize lane
  (`llama-quantize`, pid 7191, ~1.26 cores, CPU-only) was running throughout.
  GPU free; host CPU contended.
- Consequence: `wall` (host submit+wait) is inflated by host contention —
  the tax readings below are **upper bounds**; `dev` values are robust
  (they track the 2026-12-07 record within noise); the tax ORDERING
  (small-N/small-K ≫ device-bound) is structural and window-independent.
  Same-window ratios are the claim; absolutes carry the known ~1.2–2×
  serialization inflation (optime bias note).

## Probe time: 2026-12-12T20:00Z

| shape | class | dev med µs | wall µs | host tax | GB/s (dev) |
|---|---|---|---|---|---|
| router_f32 [2048,256] | latency-bound small-N | 13.02 | 40.59 | **+212%** | 161.1 |
| expert_gate_iq2xxs stream [2048,512] | small isolated | 9.79 | 23.86 | **+144%** | 27.6 |
| attn_kv_q6k [2048,512] | latency-bound small-N | 16.56 | 26.30–39.26 | **+59–137%** | 51.9 |
| hc_up_q4k [256,8192] | small-K | 11.04 | 11.44 | +4% | 106.8 |
| ssm_out_q6k [4096,2048] | device-bound large | 167.08 | 173.65 | +4% | 41.2 |
| expert_gate_iq2xxs gatherB1 | production gather | 41.15 | 41.34 | +0% | 52.6 |

Probes (this window):
- launch overhead: **12.83–12.97 µs/empty-kernel** (submit+wait, 200 reps)
  — reproduces the 2026-12-07 record (12.31 µs LZ) within window noise.
- memcpy d2d: 254.3–291.9 GB/s (vs 310.2 in the 2026-12-07 record —
  contended-window reading; both exceed the 224 GB/s spec).

(attn_kv wall varied 26.3 vs 39.3 µs across the two runs — host-dispatch
noise under the contended window; the dev values were stable at 16.56 µs.
The variance is itself evidence: the host submit path is the noisy,
contention-sensitive leg.)

## Reading

1. **The host tax concentrates exactly where fusion targets**: the
   latency-bound small-N / small-isolated classes pay +59–212% on top of
   device time; the device-bound large shapes and the production gather pay
   +0–4%. Dispatch elimination is a small-op lever, not a large-op lever.
2. **Serial-submit scale ≈ the whole token budget**: ~1,900 dispatches/tok
   (HOST.md; optime logged 2421 nodes/tok UD) × 12.8 µs ≈ **24.4 ms/tok** —
   equal to the token period at today's 40.85 t/s (24.5 ms). Ops overlap
   device work, so this is the serial-submit scale (ratio is the claim, not
   a wall prediction), but it says the host dispatch loop is the binding
   constraint class on this dispatch-bound machine — consistent with the
   contention signature (decode collapses to 18% of healthy under host
   contention while prefill holds 60%) and with the 2026-12-11/12 host
   tuning lifting decode +11–21% (the demonstrated lever).
3. **Production leaves role-level headroom on the table**: hc_up_q4k runs
   isolated at 105.8–106.8 GB/s (lab, both records) but production median is
   45 µs/call = 26.2 GB/s (optime pass-3, floor-inclusive) — the 2–4× role
   headroom of QUANT-CO-DESIGN §5/§6, part serialized-drain floor
   (~20–80 µs common-mode), part in-graph occupancy/scheduling (the F-EP2
   inversion class: isolated rates do not convert in-graph).

## Caveats

- DEGRADED window: tax percentages are upper bounds; re-stamp under a QUIET
  window before quoting absolutes as product numbers.
- `--quick` single-window medians; the 2026-12-07 campaign (55 configs × 2
  selectors, adaptive reps) remains the rate record of reference.
- No t/s product claims from this probe — discovery-grade, window-stamped.

## Raw

Host scratch: /tmp/probe_*.csv (this session; scp not pulled — the table
above is the record). Launch-overhead + d2d probes from the same runs.
Stack: oneAPI 2026.1, compute-runtime 26.40.40196.15, LZ 1.34.0, kernel
7.0.0-44-generic, xe driver (matches the 2026-12-12 baseline pin).