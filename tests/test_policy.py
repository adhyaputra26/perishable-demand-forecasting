"""Hand-checkable tests for the inventory simulation."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "codes"))
from policy import Assumptions, at_fill_rate, simulate  # noqa: E402

import pandas as pd  # noqa: E402


def col(*vals):
    return np.array(vals, dtype=float).reshape(-1, 1)


class SimulateTests(unittest.TestCase):
    def test_perfect_forecast_no_waste_no_loss(self):
        r = simulate(col(10, 10, 10), col(10, 10, 10), shelf_life=1)
        self.assertEqual((r["sold"][0], r["spoiled"][0], r["lost"][0]), (30, 0, 0))

    def test_overorder_spoils_with_one_day_life(self):
        r = simulate(col(10, 10, 10), col(15, 15, 15), shelf_life=1)
        self.assertEqual((r["ordered"][0], r["sold"][0], r["spoiled"][0]), (45, 30, 15))

    def test_underorder_loses_sales(self):
        r = simulate(col(10, 10, 10), col(6, 6, 6), shelf_life=1)
        self.assertEqual((r["sold"][0], r["lost"][0], r["spoiled"][0]), (18, 12, 0))

    def test_fifo_and_aging_two_day_life(self):
        # day 1: order 20, sell 5 -> 15 left (1 day of life). day 2: order 5, sell 5 from the OLD stock,
        # 10 old units expire at the end of day 2.
        r = simulate(col(5, 5), col(20, 20), shelf_life=2)
        self.assertEqual(r["ordered"][0], 25)
        self.assertEqual(r["sold"][0], 10)
        self.assertEqual(r["spoiled"][0], 10)
        self.assertEqual(r["end_stock"][0], 5)
        self.assertEqual(r["carried_unit_days"][0], 20)  # 15 held after day 1, 5 after day 2

    def test_one_day_life_holds_nothing_overnight(self):
        r = simulate(col(10, 10, 10), col(15, 15, 15), shelf_life=1)
        self.assertEqual(r["carried_unit_days"][0], 0)

    def test_conservation_ordered_equals_sold_spoiled_end_stock(self):
        rng = np.random.default_rng(1)
        demand = rng.integers(0, 50, size=(28, 10)).astype(float)
        target = rng.integers(0, 70, size=(28, 10)).astype(float)
        for life in (1, 3, 7):
            r = simulate(demand, target, life, integer=True)
            np.testing.assert_allclose(r["ordered"], r["sold"] + r["spoiled"] + r["end_stock"])
            np.testing.assert_allclose(r["sold"] + r["lost"], demand.sum(axis=0))

    def test_higher_target_never_reduces_sales(self):
        rng = np.random.default_rng(2)
        demand = rng.integers(0, 50, size=(28, 5)).astype(float)
        lo = simulate(demand, demand * 0.8, 3)["sold"].sum()
        hi = simulate(demand, demand * 1.2, 3)["sold"].sum()
        self.assertGreaterEqual(hi, lo)


class MoneyAndInterpolationTests(unittest.TestCase):
    def test_unit_economics(self):
        a = Assumptions(shelf_life_days=3, unit_price_idr=10000, margin_pct=0.3, spoilage_share=1.0)
        self.assertAlmostEqual(a.unit_cost, 7000)
        self.assertAlmostEqual(a.unit_margin, 3000)

    def test_interpolation(self):
        fr = pd.DataFrame({"fill_rate": [0.8, 0.9, 1.0], "spoiled": [0.0, 10.0, 30.0]})
        self.assertAlmostEqual(at_fill_rate(fr, 0.95, "spoiled"), 20.0)
        self.assertTrue(np.isnan(at_fill_rate(fr, 0.5, "spoiled")))


if __name__ == "__main__":
    unittest.main()
