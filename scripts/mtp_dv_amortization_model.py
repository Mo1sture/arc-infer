#!/usr/bin/env python3
"""mtp_dv_amortization_model.py — MTP fused draft-verify amortization schedule model.

Off-host planning tool for the MTP fused draft-verify design (Phase 2 kernel
backlog item 3; design record: results/mtp-draft-verify-design/README.md §3.3).
Pure stdlib; runs on RPi and host; no GPU.

WHAT IT MODELS
--------------
1. Exact packed-byte accounting for the production expert shapes (docs/MODEL.md
   tensor inventory; block sizes re-verified at pin 0570c9701).
2. The realized byte-amortization identity of the fused batched expert-read
   kernel:

       realized = (B * top_k) / |distinct experts across the batch|   in [1, B]

   = B under full expert-set sharing (the lab's fusedBn probe condition),
     1 under fully disjoint ids (the gatherB8 condition — batching alone
     amortizes nothing: gatherB8 35.8-37.1 µs/tok ≈ gatherB1 33.2-39.3).
   Production verify batches have per-token distinct top-8 ids with partial,
   UNMEASURED overlap → the overlap is an INSTRUMENTED quantity (WI-4
   distinct-vs-total counter), not an assumption. Feed measured id sets in
   (--ids) and the model reports the realized amortization exactly.
3. Time-expectation mapping anchored on the MEASURED lab curve
   (results/2026-12-07-gemv-roofline.md:244-267, committed CSVs) — values
   BETWEEN/BEYOND measured points are ESTIMATES (log-linear interpolation on
   the amortization axis; flagged as such in every output).
4. The B=8 IQ2_XXS gate/up local-memory wall (MEASURED: 172.6-173.4 µs total
   = 12.5 GB/s = 5.6% roof vs 60.9 µs at B=4 — the accs[8]+xptr[8]+w[32]
   per-thread structure spills; root cause: gemv_bench.cpp:1086-1112/:429-457)
   and the design's B-threshold structure switch (B≤4 direct accs[B]; B≥5
   wall-fixed structure — the conservative default over the UNMEASURED B=5-7
   band; fix direction F-EP4: row-tiling/smem staging + v3/v3b MODE blocks).
5. The expert-role slice of the 29.97 ms/tok decode budget model
   (results/2026-12-07-gemv-roofline.md:277-287) → the expected-effect class
   arithmetic (DERIVED; the lab→production conversion risk is stated, not hidden).

HONESTY: every constant carries its status (MEASURED / RECORDED / DERIVED /
ESTIMATE). This model plans; it does not measure. The product numbers come
from WI-1/WI-5 on the GPU.

Usage:
  python3 mtp_dv_amortization_model.py --selftest
  python3 mtp_dv_amortization_model.py --shape expert_down_iq2xs --B 3 --overlap 0.6
  python3 mtp_dv_amortization_model.py --ids '{"0":[3,17,42,88,91,120,200,255], "1":[...], ...}'
"""

from __future__ import annotations

import argparse
import json
import math
import sys

# --------------------------------------------------------------------------
# Production shapes (docs/MODEL.md tensor inventory; RECORDED + re-verified
# at pin 0570c9701: ffn_gate_exps/ffn_up_exps [2048,512]x256 IQ2_XXS,
# ffn_down_exps [512,2048]x256 IQ2_XS, x41 trunk layers + blk.40 MTP Q4_K).
# --------------------------------------------------------------------------

# Block layouts (ggml-common.h @ 0570c9701; RECORDED in
# docs/QWEN4-SEMANTICS.md §8 table, block bytes re-verified):
#   IQ2_XXS: d + 32*u16 = 66 B / 256 weights (QK_K=256)
#   IQ2_XS : d + 32*u16 + scales[8] = 74 B / 256 weights
BLOCK_BYTES = {"IQ2_XXS": 66, "IQ2_XS": 74}
QK_K = 256
N_EXPERTS = 256
TOP_K = 8  # router top-8 active (docs/MODEL.md)

SHAPES = {
    # name: (K, N, fmt, role-note)
    "expert_gate_iq2xxs": (2048, 512, "IQ2_XXS", "ffn_gate_exps [2048,512]x256 x41L"),
    "expert_up_iq2xxs":   (2048, 512, "IQ2_XXS", "ffn_up_exps [2048,512]x256 x41L"),
    "expert_down_iq2xs":  (512, 2048, "IQ2_XS",  "ffn_down_exps [512,2048]x256 x41L"),
}

# --------------------------------------------------------------------------
# MEASURED lab anchors (results/2026-12-07-gemv-roofline.md:244-267; raw CSVs
# committed under results/kernel-expert-path/raw/). µs PER TOKEN.
#   gatherB1 = realistic single-token top-8 decode (per-token distinct ids)
#   fusedBn  = n tokens SHARE one expert set (weights read once) — the ceiling
# --------------------------------------------------------------------------

MEASURED_US_PER_TOK = {
    "expert_gate_iq2xxs": {"gatherB1": 39.2, "gatherB8": 37.1,
                            "fusedB2": 20.9, "fusedB4": 15.2, "fusedB8": 21.6},
    "expert_up_iq2xxs":   {"gatherB1": 39.3, "gatherB8": 35.7,
                            "fusedB2": 20.8, "fusedB4": 15.2, "fusedB8": 21.6},
    "expert_down_iq2xs":  {"gatherB1": 33.2, "gatherB8": 35.8,
                            "fusedB2": 15.0, "fusedB4": 7.7,  "fusedB8": 7.0},
}

# MEASURED wall points (fusedB8 totals, results/kernel-expert-path/raw/smoke*.csv
# + verdict-window logs): gate/up wall at B=8; down clean at B=8.
WALL_MEASURED = {
    "expert_gate_iq2xxs": {"B": 8, "total_us": 172.92, "gbps": 12.5, "roof_pct": 5.6},
    "expert_up_iq2xxs":   {"B": 8, "total_us": 172.60, "gbps": 12.5, "roof_pct": 5.6},
    # down B=8: 56.25 µs total = 43.1 GB/s = 19.2% roof — NOT walled (clean 4.73x amort)
}
WALL_FREE_MAX_B = {"IQ2_XXS": 4, "IQ2_XS": 8}  # MEASURED free band per fmt
# The B=5-7 band is UNMEASURED (the lab probed 2/4/8 only) -> the design's
# conservative default treats B>=5 as wall-fixed-structure territory for the
# walled formats (design record §3.4-4); WI-1's lab A/B at B in {2,3,4,5,8}
# confirms-or-moves this threshold.

# Budget model (RECORDED, results/2026-12-07-gemv-roofline.md:277-287):
BUDGET = {
    "decode_ms_per_tok": 29.97,          # total modeled decode time
    "expert_role_ms_per_tok": 5.02,      # routed experts gate+up+down (top-8)
    "expert_role_mib_per_tok": 264.0,    # registry byte accounting
    "token_budget_mib": 1915.8,          # measured-roles total (98.9% of 1936.1)
    "trunk_layers": 40,
}


def expert_slice_bytes(fmt: str, K: int, N: int) -> int:
    """Exact packed bytes of one expert's [K,N] weight slice (DERIVED from the
    block layout; cross-checked against the §8 worked example: one IQ2_XXS
    [2048,512] slice = 4096 blocks x 66 B = 270,336 B; one IQ2_XS [512,2048]
    slice = 4096 x 74 = 303,104 B — docs/QWEN4-SEMANTICS.md:523-525)."""
    weights = K * N
    blocks = weights // QK_K
    return blocks * BLOCK_BYTES[fmt]


def per_token_expert_bytes_per_layer(shape: str) -> int:
    """Top-8 expert reads per token for one shape (DERIVED)."""
    K, N, fmt, _ = SHAPES[shape]
    return TOP_K * expert_slice_bytes(fmt, K, N)


def _normalize_id_sets(id_sets):
    """Accept a list of per-token id lists, or a JSON object keyed by token
    label ({"t0": [...], ...}) — the WI-4 counter dump format may be either."""
    if isinstance(id_sets, dict):
        return [id_sets[k] for k in sorted(id_sets)]
    return [list(s) for s in id_sets]


def distinct_experts(id_sets, top_k: int = TOP_K) -> int:
    """|union of selected experts| across the batch (exact, from id sets)."""
    union = set()
    for ids in _normalize_id_sets(id_sets):
        union.update(ids)
    return len(union)


def byte_amortization(id_sets, top_k: int = TOP_K) -> float:
    """The realized byte-amortization identity (design record §3.3):
    (B * top_k) / |distinct experts| in [1, B]. = B under full sharing, 1 under
    fully disjoint ids. EXACT given the id sets (no estimate)."""
    id_sets = _normalize_id_sets(id_sets)
    B = len(id_sets)
    if B == 0:
        raise ValueError("empty batch")
    d = distinct_experts(id_sets, top_k)
    if d == 0:
        raise ValueError("no experts selected")
    return max(1.0, (B * top_k) / d)


def overlap_fraction(id_sets, top_k: int = TOP_K) -> float:
    """ρ = (amortization - 1) / (B - 1) — the share of the ceiling actually
    captured, consistent with the design's scaling identity
    `realized = 1 + ρ·(ceiling - 1)` (record §3.3): ρ=1 at full sharing
    (amort=B), ρ=0 at fully disjoint ids (amort=1). This is the WI-4
    counter's semantic (distinct-vs-total); the model computes it exactly
    from measured id sets. Degenerate B=1 -> 0.0 (no sharing dimension)."""
    B = len(id_sets)
    if B <= 1:
        return 0.0
    return (byte_amortization(id_sets, top_k) - 1.0) / (B - 1.0)


def _log_interp(x, xs, ys):
    """Log-linear interpolation with clamping (ESTIMATE between/outside the
    MEASURED anchor points — flagged by the caller)."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            t = (math.log(x) - math.log(xs[i])) / (math.log(xs[i + 1]) - math.log(xs[i]))
            return math.exp(math.log(ys[i]) + t * (math.log(ys[i + 1]) - math.log(ys[i])))
    return ys[-1]


def _ceiling_us_per_tok(shape: str, B: float) -> float:
    """Full-sharing ceiling per-token time at batch size B: log-linear
    interpolation over the MEASURED fusedB{2,4,8} anchors (clamped outside
    [2,8] — ESTIMATE between/beyond measured points)."""
    a = MEASURED_US_PER_TOK[shape]
    xs = [2.0, 4.0, 8.0]
    ys = [a["fusedB2"], a["fusedB4"], a["fusedB8"]]
    return _log_interp(B, xs, ys)


def _floor_us_per_tok(shape: str, B: float) -> float:
    """Amortization-1 (no sharing) per-token time at batch size B: the
    MEASURED fact that batching alone amortizes nothing — gatherB1 ≈ gatherB8
    (33.2-39.3 µs/tok). Log-linear interpolation between the gatherB1 and
    gatherB8 anchors over B (clamped; ESTIMATE between)."""
    a = MEASURED_US_PER_TOK[shape]
    return _log_interp(B, [1.0, 8.0], [a["gatherB1"], a["gatherB8"]])


def predicted_us_per_tok(shape: str, realized_amort: float, B: int | None = None) -> tuple[float, str, bool]:
    """Map a realized byte-amortization at batch size B to a per-token time
    expectation. Two-anchor scheme (planning model, NOT a measurement):
      ceiling anchor  (B, amort=B)  -> _ceiling_us_per_tok  (MEASURED at B∈{2,4,8})
      floor   anchor  (B, amort=1)  -> _floor_us_per_tok    (MEASURED at B∈{1,8})
    and log-linear interpolation on the amortization axis between them
    (clamped). Returns (us_per_tok, status, wall_affected) where:
      status = "MEASURED" only when (B, amort) hits a lab anchor exactly
               (B∈{1,8} floor / B∈{2,4,8} ceiling); else "ESTIMATE".
      wall_affected = True when the ceiling anchor at this B sits in the
               IQ2_XXS gate/up wall band (B≥5, conservative over the
               UNMEASURED 5-7 band; the B=8 point is MEASURED-walled) — i.e.
               the prediction assumes the wall-fixed structure whose rate is
               UNMEASURED until WI-1, so the number is a bracket, not a promise.
    The fused kernel's realized time also carries accumulator overhead and the
    wall structure's smem-staging cost — both UNMEASURED until WI-1."""
    if B is None:
        B = int(round(realized_amort))  # default: full-sharing-at-B reading
    B = max(1, min(8, B))
    a = MEASURED_US_PER_TOK[shape]
    floor_t = _floor_us_per_tok(shape, B)
    ceil_t = _ceiling_us_per_tok(shape, B)
    amort = max(1.0, min(float(B), realized_amort))
    # log-linear on the amort axis between (1, floor) and (B, ceiling)
    if B <= 1.0 + 1e-9 or abs(amort - 1.0) < 1e-9:
        t = floor_t
    elif abs(amort - B) < 1e-9:
        t = ceil_t
    else:
        t = math.exp(math.log(floor_t) + (math.log(amort) - math.log(1.0)) /
                     (math.log(B) - math.log(1.0)) * (math.log(ceil_t) - math.log(floor_t)))
    fmt = SHAPES[shape][2]
    wall_affected = (fmt == "IQ2_XXS" and B >= 5)  # conservative wall band (§3.4-4)
    # MEASURED status only at exact anchor points
    measured_B = B in (1, 8) or abs(B - 4) < 1e-9 or abs(B - 2) < 1e-9
    at_ceiling = abs(amort - B) < 1e-9 and B in (2.0, 4.0, 8.0)
    at_floor = abs(amort - 1.0) < 1e-9 and B in (1.0, 8.0)
    status = "MEASURED" if (measured_B and (at_ceiling or at_floor)) else "ESTIMATE"
    return t, status, wall_affected


def wall_fixed_required(shape: str, B: int) -> bool:
    """Whether the B-threshold structure switch (design record §3.4-4) selects
    the wall-fixed structure (smem staging + row-tiling + MODE blocks) for this
    (shape, B). MEASURED free band per format; B in the UNMEASURED band above
    the free max and below a measured wall point => conservative True."""
    fmt = SHAPES[shape][2]
    free_max = WALL_FREE_MAX_B.get(fmt, 4)
    if B <= free_max:
        return False
    # B above the measured-free band: wall-fixed structure required
    # (conservative over the UNMEASURED B=5-7 band; WI-1 confirms-or-moves).
    return True


def structure_selection(shape: str, B: int) -> str:
    return "wall-fixed (smem+tiling+MODE)" if wall_fixed_required(shape, B) else "direct accs[B]"


def expected_effect_class(shape: str, B: int, rho: float) -> dict:
    """The expert-role expected-effect arithmetic (DERIVED — basis: the
    29.97 ms/tok budget model, results/2026-12-07-gemv-roofline.md:277-287;
    the lab→production 1:1 conversion is the stated open risk, NOT assumed).
    rho = overlap fraction [0,1]; realized amortization = 1 + rho*(B-1) for
    the byte model at full per-token distinctness... (the exact identity is
    byte_amortization(); this uses rho as the bracket input)."""
    realized = 1.0 + rho * (B - 1.0)
    us, status, wall = predicted_us_per_tok(shape, realized, B=B)
    g1 = MEASURED_US_PER_TOK[shape]["gatherB1"]
    per_shape_gain = g1 / us if us > 0 else float("inf")
    # Role-level: the three shapes sum to the expert role; apply each shape's
    # gain to its share of the role budget (equal-bytes assumption STATED —
    # gate+up are 2x the down bytes, so this is a coarse bracket, not exact).
    return {
        "shape": shape, "B": B, "rho": rho,
        "realized_amortization": round(realized, 3),
        "predicted_us_per_tok": round(us, 2), "prediction_status": status,
        "wall_affected": wall,
        "per_shape_speedup_vs_gatherB1": round(per_shape_gain, 2),
        "structure": structure_selection(shape, B),
        "note": ("DERIVED planning bracket; role-level E2E needs the WI-4 "
                 "overlap counter + the per-phase split. Conversion risk "
                 "(lab rate -> production MMVQ path) is the open question "
                 "(results/kernel-expert-path §3.2)."
                 + (" PREDICTION ASSUMES THE WALL-FIXED STRUCTURE (rate "
                    "UNMEASURED until WI-1) — bracket, not promise." if wall else "")),
    }


def role_budget_expert_ms(shape: str, B: int, rho: float) -> float:
    """Expert-role ms/tok after applying this shape's predicted per-token gain
    to its share of the 5.02 ms/tok role budget (DERIVED, coarse — see
    expected_effect_class note). Returns the projected role ms/tok."""
    # Equal-byte-share approximation across the 3 shapes (stated coarse).
    share = BUDGET["expert_role_ms_per_tok"] / 3.0
    g1 = MEASURED_US_PER_TOK[shape]["gatherB1"]
    realized = 1.0 + rho * (B - 1.0)
    us, _, _ = predicted_us_per_tok(shape, realized, B=B)
    gain = g1 / us if us > 0 else 1.0
    # This shape's contribution scales by 1/gain; the other two shapes unchanged.
    other = BUDGET["expert_role_ms_per_tok"] - share
    return round(other + share / gain, 3)


# --------------------------------------------------------------------------
# Self-test: validate the model against the RECORDED anchors.
# --------------------------------------------------------------------------

def selftest() -> int:
    fails = []

    def check(name, got, want, tol=1e-6):
        ok = (abs(got - want) <= tol) if isinstance(want, (int, float)) else (got == want)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: got={got} want={want}")
        if not ok:
            fails.append(name)

    print("== byte accounting (cross-check vs QWEN4-SEMANTICS §8 worked example) ==")
    check("IQ2_XXS [2048,512] slice bytes", expert_slice_bytes("IQ2_XXS", 2048, 512), 270336)
    check("IQ2_XS  [512,2048] slice bytes", expert_slice_bytes("IQ2_XS", 512, 2048), 303104)
    # per-token top-8 expert bytes/layer for the IQ2_XXS combo = 6.4375 MiB
    per_layer = (2 * per_token_expert_bytes_per_layer("expert_gate_iq2xxs")
                 + per_token_expert_bytes_per_layer("expert_down_iq2xs"))
    check("top-8 expert bytes/layer (MiB)", round(per_layer / (1024 * 1024), 4), 6.4375, tol=1e-3)

    print("== amortization identity ==")
    shared = [[1, 2, 3, 4, 5, 6, 7, 8]] * 8  # full sharing, B=8
    check("full-sharing amort (B=8) == B", byte_amortization(shared), 8.0)
    disjoint = [[8 * i + j for j in range(8)] for i in range(8)]  # all distinct
    check("disjoint amort (B=8) == 1", byte_amortization(disjoint), 1.0)
    half = [[1, 2, 3, 4, 5, 6, 7, 8]] * 4 + [[9, 10, 11, 12, 13, 14, 15, 16]] * 4
    check("2-set amort (B=8) == 4", byte_amortization(half), 4.0)
    check("overlap_fraction(full) == 1", overlap_fraction(shared), 1.0)
    check("overlap_fraction(disjoint) == 0", overlap_fraction(disjoint), 0.0)

    print("== measured-anchor reproduction (the design's cited numbers) ==")
    # Tolerance 0.02: the record's table rounds µs to 0.1 (33.2/7.0/15.2/...),
    # so reproduced ratios carry ~±0.01 rounding vs the record's 2-decimal
    # amortization column (4.73/4.30/2.57) — the check validates reproduction
    # within the anchor table's own rounding, not beyond it.
    ATOL = 0.02
    # down B=8 full sharing: 33.2 -> 7.0 µs/tok = 4.73x (MEASURED anchor)
    d8 = MEASURED_US_PER_TOK["expert_down_iq2xs"]
    check("down amort B8 (MEASURED anchor)", round(d8["gatherB1"] / d8["fusedB8"], 2), 4.73, tol=ATOL)
    check("down amort B4 (MEASURED anchor)", round(d8["gatherB1"] / d8["fusedB4"], 2), 4.30, tol=ATOL)
    g4 = MEASURED_US_PER_TOK["expert_gate_iq2xxs"]
    check("gate amort B4 (MEASURED anchor)", round(g4["gatherB1"] / g4["fusedB4"], 2), 2.57, tol=ATOL)
    # The wall: gate B=8 fused is WORSE per-token than B=4 (the spill)
    check("gate B8 wall: fusedB8/tok > fusedB4/tok",
          MEASURED_US_PER_TOK["expert_gate_iq2xxs"]["fusedB8"] >
          MEASURED_US_PER_TOK["expert_gate_iq2xxs"]["fusedB4"], True)
    # predicted_us_per_tok at exact anchors returns MEASURED + the anchor value
    t, st, wl = predicted_us_per_tok("expert_down_iq2xs", 8.0, B=8)
    check("down B8 ceiling prediction == anchor", round(t, 1), 7.0, tol=0.05)
    check("down B8 ceiling prediction status", st, "MEASURED")
    check("down B8 not wall-affected", wl, False)
    t2, st2, wl2 = predicted_us_per_tok("expert_down_iq2xs", 3.0, B=3)  # between B2(15.0) and B4(7.7)
    check("down B3 prediction is ESTIMATE", st2, "ESTIMATE")
    check("down B3 prediction in (7.7, 15.0)", 7.7 < t2 < 15.0, True)
    # gate B8 IS wall-affected (conservative band B>=5 for IQ2_XXS)
    t3, st3, wl3 = predicted_us_per_tok("expert_gate_iq2xxs", 8.0, B=8)
    check("gate B8 wall-affected flag", wl3, True)
    check("gate B8 ceiling == measured-walled anchor", round(t3, 1), 21.6, tol=0.05)
    # floor anchor: amort=1 at B=8 == gatherB8 (batching alone amortizes nothing)
    t4, st4, _ = predicted_us_per_tok("expert_down_iq2xs", 1.0, B=8)
    check("down B8 floor == gatherB8 anchor", round(t4, 1), 35.8, tol=0.05)
    check("down B8 floor status MEASURED", st4, "MEASURED")

    print("== wall threshold / structure selection ==")
    check("gate B4 -> direct", wall_fixed_required("expert_gate_iq2xxs", 4), False)
    check("gate B5 -> wall-fixed (conservative, UNMEASURED band)",
          wall_fixed_required("expert_gate_iq2xxs", 5), True)
    check("gate B8 -> wall-fixed (MEASURED wall)", wall_fixed_required("expert_gate_iq2xxs", 8), True)
    check("down B8 -> direct (IQ2_XS not walled)", wall_fixed_required("expert_down_iq2xs", 8), False)
    check("structure_selection(gate,8)", structure_selection("expert_gate_iq2xxs", 8),
          "wall-fixed (smem+tiling+MODE)")

    print("== expected-effect bracket (DERIVED) ==")
    eff = expected_effect_class("expert_down_iq2xs", 3, 1.0)
    check("down B3 rho=1 realized", eff["realized_amortization"], 3.0)
    check("down B3 rho=1 structure direct", eff["structure"], "direct accs[B]")
    eff0 = expected_effect_class("expert_down_iq2xs", 3, 0.0)
    check("down B3 rho=0 realized == 1", eff0["realized_amortization"], 1.0)
    check("down B3 rho=0 speedup == 1", eff0["per_shape_speedup_vs_gatherB1"], 1.0, tol=0.05)

    print()
    if fails:
        print(f"SELFTEST FAIL: {len(fails)} check(s): {fails}")
        return 1
    print("SELFTEST PASS: model reproduces all recorded anchors + identities.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=(__doc__ or "MTP amortization schedule model").splitlines()[0])
    ap.add_argument("--selftest", action="store_true", help="validate vs recorded anchors")
    ap.add_argument("--shape", choices=list(SHAPES), help="production expert shape")
    ap.add_argument("--B", type=int, default=3, help="verify batch size (k+1; slice n_max=2 -> B=3)")
    ap.add_argument("--overlap", type=float, default=None,
                    help="rho in [0,1] — the overlap fraction (WI-4 counter semantic); "
                         "if omitted with --shape, uses the full-sharing ceiling")
    ap.add_argument("--ids", type=str, default=None,
                    help="JSON: list of per-token expert-id lists (the WI-4 measured "
                         "id sets) — computes the realized amortization EXACTLY")
    ap.add_argument("--all-shapes", action="store_true", help="report all three shapes")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()

    if args.ids:
        id_sets = json.loads(args.ids)
        amort = byte_amortization(id_sets)
        rho = overlap_fraction(id_sets)
        B = len(id_sets)
        print(json.dumps({
            "mode": "measured-id-sets",
            "B": B, "distinct_experts": distinct_experts(id_sets),
            "realized_byte_amortization": round(amort, 4), "overlap_fraction_rho": round(rho, 4),
            "status": "EXACT (from id sets); time mapping below is ESTIMATE",
            "per_shape": {s: expected_effect_class(s, B, rho) for s in SHAPES},
        }, indent=2))
        return 0

    shapes = list(SHAPES) if args.all_shapes else ([args.shape] if args.shape else ["expert_down_iq2xs"])
    rho = args.overlap if args.overlap is not None else 1.0
    out = {"mode": "bracket", "B": args.B, "rho": args.overlap,
           "rho_note": ("full-sharing ceiling assumed (rho omitted)" if args.overlap is None
                        else "user-supplied overlap (WI-4 counter semantic)"),
           "per_shape": {s: expected_effect_class(s, args.B, rho) for s in shapes}}
    if args.B >= 1:
        out["role_budget_ms_per_tok"] = {
            s: role_budget_expert_ms(s, args.B, rho) for s in shapes}
        out["role_budget_note"] = ("DERIVED, coarse (equal-byte-share across shapes); "
                                   "baseline expert role = 5.02 ms/tok "
                                   "(results/2026-12-07-gemv-roofline.md:277-287)")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())