"""Leakage test: changing sales on day D must not change any feature on day D or earlier."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "codes"))
from features import FEATURES, add_baselines, build_features  # noqa: E402


def make_panel(n_days=120, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2016-01-01", periods=n_days)
    rows = []
    for fam in ["PRODUCE", "DAIRY"]:
        for store in [1, 2, 3]:
            for d in dates:
                rows.append({"date": d, "store_nbr": store, "family": fam,
                             "sales": float(rng.integers(5, 100)), "onpromotion": int(rng.integers(0, 3)),
                             "store_closed": False})
    panel = pd.DataFrame(rows)
    panel.loc[(panel.store_nbr == 2) & (panel.date == dates[50]), "store_closed"] = True
    panel = panel[~((panel.date == pd.Timestamp("2016-02-10")))]  # a calendar day missing from the raw data
    return panel


STORES = pd.DataFrame({"store_nbr": [1, 2, 3], "city": ["A", "B", "A"], "state": ["X", "X", "Y"],
                       "type": ["D", "C", "D"], "cluster": [1, 2, 3]})
HOLIDAYS = pd.DataFrame({
    "date": pd.to_datetime(["2016-02-15", "2016-03-01"]), "type": ["Holiday", "Holiday"],
    "locale": ["National", "Local"], "locale_name": ["Ecuador", "A"], "description": ["h", "l"],
    "transferred": [False, False]})


class LeakageTests(unittest.TestCase):
    def test_no_future_information_in_features(self):
        panel = make_panel()
        base = add_baselines(build_features(panel, HOLIDAYS, STORES))
        cutoff = pd.Timestamp("2016-03-10")
        changed = panel.copy()
        changed.loc[changed.date == cutoff, "sales"] = 1e6
        alt = add_baselines(build_features(changed, HOLIDAYS, STORES))
        key = ["date", "family", "store_nbr"]
        a = base.sort_values(key).reset_index(drop=True)
        b = alt.sort_values(key).reset_index(drop=True)
        cols = FEATURES + ["seasonal_naive", "ma7", "dow4_mean"]
        upto = a["date"] <= cutoff
        pd.testing.assert_frame_equal(a.loc[upto, cols].astype(float), b.loc[upto, cols].astype(float))
        # sanity: later days DO change, so the test can actually detect leakage
        later = (a["date"] > cutoff) & (a["date"] <= cutoff + pd.Timedelta(days=7))
        self.assertFalse(a.loc[later, cols].astype(float).equals(b.loc[later, cols].astype(float)))

    def test_target_not_a_feature(self):
        self.assertNotIn("sales", FEATURES)

    def test_closed_days_are_missing_not_zero(self):
        panel = make_panel()
        df = build_features(panel, HOLIDAYS, STORES)
        day = pd.Timestamp("2016-01-01") + pd.Timedelta(days=51)
        row = df[(df.date == day) & (df.store_nbr == 2) & (df.family == "PRODUCE")].iloc[0]
        # lag_1 refers to the closed day: must be NaN, not 0
        self.assertTrue(np.isnan(row["lag_1"]))

    def test_lag_uses_calendar_days_across_missing_date(self):
        panel = make_panel()
        df = build_features(panel, HOLIDAYS, STORES)
        day = pd.Timestamp("2016-02-17")  # lag_7 -> 2016-02-10 which is missing in raw -> NaN, not Feb 9
        row = df[(df.date == day) & (df.store_nbr == 1) & (df.family == "DAIRY")].iloc[0]
        self.assertTrue(np.isnan(row["lag_7"]))


if __name__ == "__main__":
    unittest.main()
