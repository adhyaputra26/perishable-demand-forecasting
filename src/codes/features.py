"""Feature building for 1-day-ahead forecasts.

Leakage rule: every feature for day t uses sales up to day t-1 only. Things that are known in advance
for day t (calendar, holidays, planned promotion) may use day t. Closed store-days are treated as
missing (NaN), not as zero demand. `transactions.csv` is not used: it is only known after the day ends.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HOLIDAY_TYPES = ["Holiday", "Transfer", "Additional", "Bridge"]

LAG_FEATURES = ["lag_1", "lag_7", "lag_14", "lag_21", "lag_28"]
ROLL_FEATURES = ["ma_7", "ma_14", "ma_28", "dow4", "std_28", "ma7_over_ma28"]
KNOWN_FEATURES = [
    "onpromotion", "promo_ma7", "dow", "dom", "is_month_end",
    "xmas_eve", "new_year_eve", "new_year_day",
    "hol_national", "hol_regional", "hol_local", "hol_nat_tomorrow", "hol_nat_yesterday",
    "store_nbr", "cluster", "store_type",
]
FEATURES = LAG_FEATURES + ROLL_FEATURES + KNOWN_FEATURES


def _long(wide: pd.DataFrame, name: str) -> pd.Series:
    w = wide.copy()
    w.columns.names = ["family", "store_nbr"]
    out = w.melt(ignore_index=False, value_name=name).reset_index()
    return out.set_index(["date", "family", "store_nbr"])[name]


def build_features(panel: pd.DataFrame, holidays: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    """Return one row per date x family x store with FEATURES plus sales, closed flag and baselines inputs."""
    full_dates = pd.date_range(panel["date"].min(), panel["date"].max(), freq="D")  # includes Dec 25 (absent in raw)

    y_open = panel["sales"].where(~panel["store_closed"])
    wide = (
        panel.assign(y=y_open)
        .pivot(index="date", columns=["family", "store_nbr"], values="y")
        .reindex(full_dates)
        .rename_axis("date")
    )
    promo = (
        panel.pivot(index="date", columns=["family", "store_nbr"], values="onpromotion")
        .reindex(full_dates)
        .rename_axis("date")
    )

    past = wide.shift(1)  # information available when forecasting day t
    lags = {k: wide.shift(k) for k in (1, 7, 14, 21, 28)}
    parts = {f"lag_{k}": v for k, v in lags.items()}
    parts["ma_7"] = past.rolling(7, min_periods=3).mean()
    parts["ma_14"] = past.rolling(14, min_periods=5).mean()
    parts["ma_28"] = past.rolling(28, min_periods=7).mean()
    parts["std_28"] = past.rolling(28, min_periods=7).std()
    same_dow = [lags[k] for k in (7, 14, 21, 28)]
    total = sum(x.fillna(0.0) for x in same_dow)
    count = sum(x.notna().astype(float) for x in same_dow)
    parts["dow4"] = total / count.where(count > 0)
    parts["ma7_over_ma28"] = parts["ma_7"] / parts["ma_28"].where(parts["ma_28"] > 0)
    parts["promo_ma7"] = promo.shift(1).rolling(7, min_periods=1).mean()

    wide_feats = pd.concat([_long(v, k) for k, v in parts.items()], axis=1)
    base = panel.set_index(["date", "family", "store_nbr"])[["sales", "onpromotion", "store_closed"]]
    df = base.join(wide_feats, how="left").reset_index()

    # ---- known-in-advance features ----
    d = df["date"]
    df["dow"] = d.dt.dayofweek
    df["dom"] = d.dt.day
    df["is_month_end"] = d.dt.is_month_end.astype(int)
    df["xmas_eve"] = ((d.dt.month == 12) & (d.dt.day == 24)).astype(int)
    df["new_year_eve"] = ((d.dt.month == 12) & (d.dt.day == 31)).astype(int)
    df["new_year_day"] = ((d.dt.month == 1) & (d.dt.day == 1)).astype(int)

    st = stores[["store_nbr", "city", "state", "type", "cluster"]].rename(columns={"type": "store_type"})
    df = df.merge(st, on="store_nbr", how="left")
    df["store_type"] = df["store_type"].astype("category").cat.codes

    h = holidays[(~holidays["transferred"].astype(bool)) & holidays["type"].isin(HOLIDAY_TYPES)]
    nat = pd.DatetimeIndex(h.loc[h["locale"] == "National", "date"].unique())
    df["hol_national"] = d.isin(nat).astype(int)
    df["hol_nat_tomorrow"] = (d + pd.Timedelta(days=1)).isin(nat).astype(int)
    df["hol_nat_yesterday"] = (d - pd.Timedelta(days=1)).isin(nat).astype(int)
    for locale, key, col in (("Regional", "state", "hol_regional"), ("Local", "city", "hol_local")):
        flag = (
            h.loc[h["locale"] == locale, ["date", "locale_name"]]
            .drop_duplicates()
            .rename(columns={"locale_name": key})
            .assign(**{col: 1})
        )
        df = df.merge(flag, on=["date", key], how="left")
        df[col] = df[col].fillna(0).astype(int)

    all_stores = sorted(stores["store_nbr"].unique())
    df["store_nbr"] = pd.Categorical(df["store_nbr"], categories=all_stores)
    return df.drop(columns=["city", "state"])


def add_baselines(df: pd.DataFrame) -> pd.DataFrame:
    """Simple 1-day-ahead baselines built only from past values (columns already lag-safe)."""
    out = df.copy()
    out["seasonal_naive"] = out["lag_7"].fillna(out["dow4"]).fillna(out["ma_28"])  # same weekday last week
    out["ma7"] = out["ma_7"].fillna(out["ma_28"])                                   # mean of last 7 open days
    out["dow4_mean"] = out["dow4"].fillna(out["ma_7"])                              # mean of last 4 same weekdays
    return out


BASELINES = ["seasonal_naive", "ma7", "dow4_mean"]


def training_mask(df: pd.DataFrame, train_end: pd.Timestamp, warmup_days: int = 28) -> pd.Series:
    """Rows usable for fitting: past warm-up, up to train_end, store open, target known."""
    first = df["date"].min() + pd.Timedelta(days=warmup_days)
    return (df["date"] >= first) & (df["date"] <= train_end) & (~df["store_closed"]) & df["sales"].notna()
