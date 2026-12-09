#!/usr/bin/env python3
"""test_mtp_dv_amortization_model.py — off-host suite for the MTP fused
draft-verify amortization schedule model (scripts/mtp_dv_amortization_model.py).

RPi-native, stdlib + unittest only (no GPU, no SYCL, no network) — the house
pattern (scripts/test_serving_config.py). Run:

    python3 scripts/test_mtp_dv_amortization_model.py -v

The suite validates the model's CONTRACTS (what the design record promises),
not its predictions:
  T1  byte accounting reproduces the §8 worked example exactly
  T2  the amortization identity holds at the bracket edges (full sharing = B,
      disjoint = 1) and at partial overlap (exact from id sets)
  T3  ρ semantics match the design's scaling identity realized = 1+ρ(B-1)
  T4  MEASURED lab anchors reproduce the record's cited ratios (within the
      anchor table's own rounding)
  T5  prediction status flags (MEASURED only at exact anchor points)
  T6  the B-threshold wall switch (B≤4 direct / B≥5 wall-fixed conservative;
      IQ2_XS down not walled at B=8)
  T7  expected-effect bracket monotonicity in ρ + the rho=0 no-worse-than-gather
      guarantee (the R6 risk mitigation: at zero overlap the fused structure
      degenerates to the batched gather rate)
  T8  input normalization (list vs JSON-object id sets) + degenerate cases
  T9  the model's --selftest entry point exits 0
"""

import json
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import mtp_dv_amortization_model as m  # noqa: E402


def id_sets_full(B, base=0):
    """B tokens all selecting the SAME top-8 set (the lab fusedBn condition)."""
    return [list(range(base + 1, base + 9)) for _ in range(B)]


def id_sets_disjoint(B, base=0):
    """B tokens with fully disjoint top-8 sets (the gatherB8 condition)."""
    return [[base + 8 * i + j for j in range(8)] for i in range(B)]


def id_sets_partial(B, n_sets, base=0):
    """B tokens spread over n_sets distinct shared sets (partial overlap)."""
    sets = [list(range(base + 8 * s + 1, base + 8 * s + 9)) for s in range(n_sets)]
    return [sets[i % n_sets] for i in range(B)]


class TestByteAccounting(unittest.TestCase):
    def test_t1_slice_bytes(self):
        # docs/QWEN4-SEMANTICS.md §8:523-525 worked example (RECORDED)
        self.assertEqual(m.expert_slice_bytes("IQ2_XXS", 2048, 512), 270336)
        self.assertEqual(m.expert_slice_bytes("IQ2_XS", 512, 2048), 303104)

    def test_t1_per_layer_top8(self):
        per_layer = (2 * m.per_token_expert_bytes_per_layer("expert_gate_iq2xxs")
                     + m.per_token_expert_bytes_per_layer("expert_down_iq2xs"))
        self.assertAlmostEqual(per_layer / (1024 * 1024), 6.4375, places=3)


class TestAmortizationIdentity(unittest.TestCase):
    def test_t2_edges(self):
        self.assertAlmostEqual(m.byte_amortization(id_sets_full(8)), 8.0)
        self.assertAlmostEqual(m.byte_amortization(id_sets_disjoint(8)), 1.0)

    def test_t2_partial_exact(self):
        # B=8 over 2 distinct sets -> distinct=16 -> amort = 64/16 = 4
        self.assertAlmostEqual(m.byte_amortization(id_sets_partial(8, 2)), 4.0)
        # B=3, trunk set + 1 disjoint -> distinct=16 -> amort = 24/16 = 1.5
        sets = id_sets_partial(2, 1) + [id_sets_disjoint(1, base=100)[0]]
        self.assertAlmostEqual(m.byte_amortization(sets), 1.5)

    def test_t3_rho_semantics(self):
        self.assertAlmostEqual(m.overlap_fraction(id_sets_full(8)), 1.0)
        self.assertAlmostEqual(m.overlap_fraction(id_sets_disjoint(8)), 0.0)
        # the design's scaling identity: realized = 1 + rho*(B-1)
        for B in (2, 3, 4, 8):
            for n_sets in range(1, B + 1):
                ids = id_sets_partial(B, n_sets)
                rho = m.overlap_fraction(ids)
                realized = m.byte_amortization(ids)
                self.assertAlmostEqual(realized, 1.0 + rho * (B - 1.0), places=9)
                self.assertGreaterEqual(rho, 0.0)
                self.assertLessEqual(rho, 1.0 + 1e-9)

    def test_t8_input_normalization(self):
        as_dict = {f"t{i}": s for i, s in enumerate(id_sets_partial(8, 2))}
        self.assertAlmostEqual(m.byte_amortization(as_dict), 4.0)
        self.assertAlmostEqual(m.overlap_fraction(as_dict), m.overlap_fraction(id_sets_partial(8, 2)))
        with self.assertRaises(ValueError):
            m.byte_amortization([])


class TestMeasuredAnchors(unittest.TestCase):
    def test_t4_anchor_reproduction(self):
        # record's cited ratios within the anchor table's 0.1µs rounding
        d = m.MEASURED_US_PER_TOK["expert_down_iq2xs"]
        g = m.MEASURED_US_PER_TOK["expert_gate_iq2xxs"]
        self.assertAlmostEqual(d["gatherB1"] / d["fusedB8"], 4.73, delta=0.02)
        self.assertAlmostEqual(d["gatherB1"] / d["fusedB4"], 4.30, delta=0.02)
        self.assertAlmostEqual(g["gatherB1"] / g["fusedB4"], 2.57, delta=0.02)
        # the wall: gate B=8 fused is WORSE per-token than B=4 (the spill)
        self.assertGreater(g["fusedB8"], g["fusedB4"])
        # batching alone amortizes nothing (gatherB8 ≈ gatherB1)
        for s in m.MEASURED_US_PER_TOK.values():
            self.assertGreater(s["gatherB8"], 0.85 * s["gatherB1"])

    def test_t5_prediction_status(self):
        # exact anchors -> MEASURED
        t, st, wl = m.predicted_us_per_tok("expert_down_iq2xs", 8.0, B=8)
        self.assertEqual(st, "MEASURED")
        self.assertAlmostEqual(t, 7.0, delta=0.05)
        self.assertFalse(wl)
        t, st, _ = m.predicted_us_per_tok("expert_down_iq2xs", 1.0, B=8)
        self.assertEqual(st, "MEASURED")
        self.assertAlmostEqual(t, 35.8, delta=0.05)  # gatherB8 floor
        # between anchors -> ESTIMATE, value bracketed by the neighbours
        t, st, _ = m.predicted_us_per_tok("expert_down_iq2xs", 3.0, B=3)
        self.assertEqual(st, "ESTIMATE")
        self.assertGreater(t, 7.7)
        self.assertLess(t, 15.0)
        # gate B=8 is wall-affected (conservative band)
        _, _, wl = m.predicted_us_per_tok("expert_gate_iq2xxs", 8.0, B=8)
        self.assertTrue(wl)


class TestWallThreshold(unittest.TestCase):
    def test_t6_structure_switch(self):
        self.assertFalse(m.wall_fixed_required("expert_gate_iq2xxs", 4))
        self.assertTrue(m.wall_fixed_required("expert_gate_iq2xxs", 5))   # UNMEASURED band -> conservative
        self.assertTrue(m.wall_fixed_required("expert_gate_iq2xxs", 8))   # MEASURED wall
        self.assertFalse(m.wall_fixed_required("expert_down_iq2xs", 8))   # IQ2_XS not walled
        self.assertEqual(m.structure_selection("expert_gate_iq2xxs", 8),
                         "wall-fixed (smem+tiling+MODE)")
        self.assertEqual(m.structure_selection("expert_down_iq2xs", 3), "direct accs[B]")


class TestExpectedEffect(unittest.TestCase):
    def test_t7_monotonic_and_no_worse_than_gather(self):
        prev = -1.0
        for rho in (0.0, 0.25, 0.5, 0.75, 1.0):
            eff = m.expected_effect_class("expert_down_iq2xs", 3, rho)
            self.assertGreaterEqual(eff["per_shape_speedup_vs_gatherB1"], prev - 1e-9)
            prev = eff["per_shape_speedup_vs_gatherB1"]
        # R6 mitigation: at rho=0 the fused structure is no-worse-than-gather
        eff0 = m.expected_effect_class("expert_down_iq2xs", 3, 0.0)
        self.assertAlmostEqual(eff0["realized_amortization"], 1.0)
        self.assertLess(eff0["per_shape_speedup_vs_gatherB1"], 1.1)  # ~1, not a loss
        # rho=1 at B=3 reproduces the ceiling-class bracket (ESTIMATE flagged)
        eff1 = m.expected_effect_class("expert_down_iq2xs", 3, 1.0)
        self.assertAlmostEqual(eff1["realized_amortization"], 3.0)
        self.assertEqual(eff1["prediction_status"], "ESTIMATE")  # B=3 is between lab points
        self.assertGreater(eff1["per_shape_speedup_vs_gatherB1"], 2.0)

    def test_t7_role_budget(self):
        base = m.role_budget_expert_ms("expert_down_iq2xs", 3, 0.0)
        best = m.role_budget_expert_ms("expert_down_iq2xs", 3, 1.0)
        self.assertLess(best, base)  # amortization can only help the role budget
        self.assertAlmostEqual(base, m.BUDGET["expert_role_ms_per_tok"], delta=0.5)


class TestSelftestEntryPoint(unittest.TestCase):
    def test_t9_selftest_exits_zero(self):
        r = subprocess.run([sys.executable, str(HERE / "mtp_dv_amortization_model.py"), "--selftest"],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-500:])
        self.assertIn("SELFTEST PASS", r.stdout)

    def test_t9_cli_modes(self):
        r = subprocess.run([sys.executable, str(HERE / "mtp_dv_amortization_model.py"),
                            "--shape", "expert_down_iq2xs", "--B", "3", "--overlap", "0.6"],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        out = json.loads(r.stdout)
        self.assertEqual(out["per_shape"]["expert_down_iq2xs"]["B"], 3)
        ids = json.dumps(id_sets_partial(3, 2))
        r2 = subprocess.run([sys.executable, str(HERE / "mtp_dv_amortization_model.py"), "--ids", ids],
                            capture_output=True, text=True, timeout=60)
        self.assertEqual(r2.returncode, 0, r2.stderr[-500:])
        out2 = json.loads(r2.stdout)
        self.assertAlmostEqual(out2["realized_byte_amortization"], 3 * 8 / 16)


if __name__ == "__main__":
    unittest.main(verbosity=2)