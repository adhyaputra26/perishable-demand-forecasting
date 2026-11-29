"""Shared paths, config and data loading for the forecasting pipeline."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

FAMILIES = ["PRODUCE", "BEVERAGES", "DAIRY"]

# src/codes/common.py -> repo root is two levels up from this folder
ROOT = Path(__file__).resolve().parent.parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"


def load_config() -> dict:
    with open(ROOT / "config" / "assumptions.yaml", "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(RAW / "train.csv", parse_dates=["date"])
    stores = pd.read_csv(RAW / "stores.csv")
    holidays = pd.read_csv(RAW / "holidays_events.csv", parse_dates=["date"])
    return train, stores, holidays


def find_model_start(panel: pd.DataFrame) -> pd.Timestamp:
    """First month from which PRODUCE store coverage stays >= 95% of DAIRY coverage.

    Same rule as notebooks/01_eda.ipynb. Before this date PRODUCE is recorded by only about half
    the stores (or switches on and off), so the three families are not comparable.
    """
    sold = panel[panel["sales"] > 0]
    by_month = sold.groupby([sold["date"].dt.to_period("M"), "family"])["store_nbr"].nunique().unstack("family")
    ok = by_month["PRODUCE"] >= 0.95 * by_month["DAIRY"]
    bad = ok[~ok].index
    if len(bad) == 0:
        return by_month.index.min().to_timestamp()
    return (bad.max() + 1).to_timestamp()


def load_panel() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Return (panel, stores, holidays, model_start).

    panel: one row per date x store x family (3 families) from MODEL_START, with
    `store_closed` = True when the store sold nothing in ANY family that day.
    """
    train, stores, holidays = load_raw()
    store_day = train.groupby(["store_nbr", "date"], as_index=False)["sales"].sum().rename(columns={"sales": "store_total"})
    panel = train[train["family"].isin(FAMILIES)].merge(store_day, on=["store_nbr", "date"], how="left")
    panel["store_closed"] = panel["store_total"] == 0
    start = find_model_start(panel)
    panel = panel[panel["date"] >= start].drop(columns=["store_total", "id"]).reset_index(drop=True)
    return panel, stores, holidays, start
