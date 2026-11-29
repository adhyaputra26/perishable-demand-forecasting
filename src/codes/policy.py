"""Ordering-policy simulation on the hold-out forecasts.

Model of the store (one store x family at a time, all stores in parallel):
- Every morning stock is topped up to an order-up-to level (the policy). The order uses a forecast that
  was available the day before and arrives fresh, with `shelf_life` days of life.
- Customers buy first-in-first-out. Demand = recorded sales (a proxy: stockouts would hide demand).
- Unmet demand is a lost sale (no backorders, no substitution).
- Stock that reaches the end of its last day unsold is written off (spoiled).
- Each hold-out fold is simulated from empty stock; stock left at the end of a fold is reported, not
  counted as waste.

All rupiah figures are SIMULATED from the assumptions in config/assumptions.yaml.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

INTEGER_FAMILIES = {"BEVERAGES", "DAIRY"}  # whole units; PRODUCE is fractional (kg-like)


@dataclass(frozen=True)
class Assumptions:
    shelf_life_days: int
    unit_price_idr: float
    margin_pct: float
    spoilage_share: float = 1.0  # share of unit cost lost when a unit spoils

    @property
    def unit_cost(self) -> float:
        return self.unit_price_idr * (1.0 - self.margin_pct)

    @property
    def unit_margin(self) -> float:
        return self.unit_price_idr * self.margin_pct


def assumptions_from_config(cfg: dict, family: str, **overrides) -> Assumptions:
    f = cfg["families"][family]
    vals = dict(
        shelf_life_days=int(f["shelf_life_days"]),
        unit_price_idr=float(f["unit_price_idr"]),
        margin_pct=float(f["margin_pct"]),
        spoilage_share=float(cfg["costs"]["spoilage_cost_share_of_unit_cost"]),
    )
    vals.update(overrides)
    return Assumptions(**vals)


def simulate(demand: np.ndarray, target: np.ndarray, shelf_life: int, integer: bool = False) -> dict[str, np.ndarray]:
    """demand, target: arrays (days, series). Returns per-series totals in units."""
    if shelf_life < 1:
        raise ValueError("shelf_life must be >= 1")
    days, n = demand.shape
    stock = np.zeros((shelf_life, n))  # stock[j] can still be sold on j+1 more days (today included)
    ordered = np.zeros(n); sold = np.zeros(n); lost = np.zeros(n); spoiled = np.zeros(n); carried = np.zeros(n)
    for t in range(days):
        order = np.maximum(target[t] - stock.sum(axis=0), 0.0)
        if integer:
            order = np.ceil(order - 1e-9)
        stock[-1] += order
        remaining = demand[t].astype(float).copy()
        for j in range(shelf_life):  # oldest first
            take = np.minimum(stock[j], remaining)
            stock[j] -= take
            remaining -= take
            sold += take
        lost += remaining
        spoiled += stock[0]  # last day of life ends unsold
        stock[:-1] = stock[1:].copy()
        stock[-1] = 0.0
        carried += stock.sum(axis=0)  # units held overnight
        ordered += order
    return {"ordered": ordered, "sold": sold, "lost": lost, "spoiled": spoiled, "end_stock": stock.sum(axis=0),
            "carried_unit_days": carried}


class FamilyData:
    """Hold-out demand and forecasts for one family, as (days x stores) arrays per fold."""

    def __init__(self, pred: pd.DataFrame, family: str):
        self.family = family
        self.integer = family in INTEGER_FAMILIES
        sub = pred[pred["family"] == family]
        self.folds = sorted(sub["fold"].unique())
        self._by_fold = {f: g for f, g in sub.groupby("fold")}
        self.demand = {f: self._matrix(g, "sales") for f, g in self._by_fold.items()}
        self._cache: dict[tuple[int, str], np.ndarray] = {}

    @staticmethod
    def _matrix(g: pd.DataFrame, col: str) -> np.ndarray:
        m = g.pivot(index="date", columns="store_nbr", values=col).sort_index()
        if m.isna().any().any():
            raise ValueError(f"incomplete date x store grid for column {col}")
        return m.to_numpy(dtype=float)

    def forecast(self, fold: int, col: str) -> np.ndarray:
        key = (fold, col)
        if key not in self._cache:
            self._cache[key] = self._matrix(self._by_fold[fold], col)
        return self._cache[key]


def run_policy(fd: FamilyData, col: str, a: Assumptions, multiplier: float = 1.0) -> dict[str, float]:
    """Order up to multiplier x forecast column `col`; totals summed over folds and stores."""
    tot = {k: 0.0 for k in ("ordered", "sold", "lost", "spoiled", "end_stock", "carried_unit_days")}
    n_days = 0
    for f in fd.folds:
        n_days += fd.demand[f].shape[0]
        res = simulate(fd.demand[f], multiplier * fd.forecast(f, col), a.shelf_life_days, fd.integer)
        for k in tot:
            tot[k] += float(res[k].sum())
    demand = tot["sold"] + tot["lost"]
    spoil_idr = tot["spoiled"] * a.unit_cost * a.spoilage_share
    lost_idr = tot["lost"] * a.unit_margin
    margin_idr = tot["sold"] * a.unit_margin
    return {
        **tot,
        "demand": demand,
        "fill_rate": tot["sold"] / demand,
        "waste_pct_of_ordered": tot["spoiled"] / tot["ordered"] if tot["ordered"] else 0.0,
        "spoilage_idr": spoil_idr,
        "lost_margin_idr": lost_idr,
        "total_cost_idr": spoil_idr + lost_idr,
        "net_margin_idr": margin_idr - spoil_idr,  # margin earned on sold units minus write-offs
        # average value of stock held overnight, all stores together (working capital tied up)
        "avg_inventory_idr": tot["carried_unit_days"] / n_days * a.unit_cost,
    }


def frontier(fd: FamilyData, col: str, a: Assumptions, grid: np.ndarray) -> pd.DataFrame:
    rows = [{"multiplier": float(m), **run_policy(fd, col, a, float(m))} for m in grid]
    return pd.DataFrame(rows)


def at_fill_rate(fr: pd.DataFrame, target: float, metric: str) -> float:
    """Interpolate `metric` along a frontier at a given fill rate (NaN if outside the frontier)."""
    fr = fr.sort_values("fill_rate")
    x = np.maximum.accumulate(fr["fill_rate"].to_numpy())
    if not (x[0] <= target <= x[-1]):
        return float("nan")
    return float(np.interp(target, x, fr[metric].to_numpy()))
