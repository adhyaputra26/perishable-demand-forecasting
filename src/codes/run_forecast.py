#!/usr/bin/env python
"""Baselines vs LightGBM (P50 / P90), validated on time-based hold-outs.

    python src/codes/run_forecast.py            # 3 folds of 28 days (fold 0 = the last 28 days)
    python src/codes/run_forecast.py --folds 1  # last 28 days only

Setup: a 1-day-ahead forecast for every open store x family x day. The model is fitted once per fold
on data up to the day before the hold-out and is NOT refitted inside it; lag and rolling features for a
hold-out day use actual sales up to the previous day (what a daily ordering process would know).
Outputs: data/processed/predictions.csv, reports/forecast_metrics.csv, reports/quantile_metrics.csv,
reports/figures/forecast_*.png
"""
from __future__ import annotations

import argparse
import time

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common
from features import BASELINES, FEATURES, add_baselines, build_features, training_mask

LGB_PARAMS = dict(
    n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=2, verbose=-1,
)  # fixed, not tuned


def fit_quantile_models(train: pd.DataFrame, quantiles: list[float], seed: int) -> dict[float, lgb.LGBMRegressor]:
    """One model per quantile on log1p(sales). Quantiles are invariant to monotone transforms,
    so the prediction is expm1 of the model output."""
    models = {}
    y = np.log1p(train["sales"].to_numpy())
    for q in quantiles:
        m = lgb.LGBMRegressor(objective="quantile", alpha=q, random_state=seed, **LGB_PARAMS)
        m.fit(train[FEATURES], y, categorical_feature=["store_nbr"])
        models[q] = m
    return models


def wape(y, p):
    return float(np.abs(y - p).sum() / y.sum())


def point_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "n": int(len(y)),
        "WAPE": wape(y, p),
        "MAE": float(np.abs(y - p).mean()),
        "RMSLE": float(np.sqrt(np.mean((np.log1p(np.clip(p, 0, None)) - np.log1p(y)) ** 2))),
        "bias": float(p.sum() / y.sum() - 1),  # >0 = over-forecast
    }


def quantile_metrics(y: np.ndarray, p: np.ndarray, q: float) -> dict:
    diff = y - p
    pinball = np.maximum(q * diff, (q - 1) * diff)
    return {"coverage": float((y <= p).mean()), "pinball_over_sales": float(pinball.sum() / y.sum())}


def run_fold(df: pd.DataFrame, fold: int, holdout_days: int, quantiles: list[float], seed: int):
    last = df["date"].max()
    h_end = last - pd.Timedelta(days=holdout_days * fold)
    h_start = h_end - pd.Timedelta(days=holdout_days - 1)
    train_end = h_start - pd.Timedelta(days=1)

    tr_mask = training_mask(df, train_end)
    train = df[tr_mask]
    test = df[(df["date"] >= h_start) & (df["date"] <= h_end) & (~df["store_closed"]) & df["sales"].notna()].copy()
    # common evaluation set: every baseline has a value
    test = test[test[BASELINES].notna().all(axis=1)].copy()
    assert train["date"].max() < test["date"].min(), "training data overlaps the hold-out"

    point_rows, q_rows, pred_parts = [], [], []
    for fam, test_f in test.groupby("family"):
        train_f = train[train["family"] == fam]
        models = fit_quantile_models(train_f, quantiles, seed)
        out = test_f[["date", "store_nbr", "family", "sales", "onpromotion"] + BASELINES].copy()
        for q, m in models.items():
            out[f"lgbm_p{int(q * 100)}"] = np.clip(np.expm1(m.predict(test_f[FEATURES])), 0, None)
        if len(quantiles) > 1:  # keep quantiles ordered
            cols = [f"lgbm_p{int(q * 100)}" for q in sorted(quantiles)]
            out[cols] = np.sort(out[cols].to_numpy(), axis=1)

        # baseline quantile forecast: baseline x empirical quantile of (sales / baseline) on the TRAINING period
        for b in BASELINES:
            ok = train_f[b] > 0
            ratio = (train_f.loc[ok, "sales"] / train_f.loc[ok, b])
            for q in quantiles:
                if q != 0.5:
                    out[f"{b}_p{int(q * 100)}"] = out[b] * float(ratio.quantile(q))

        y = out["sales"].to_numpy()
        for name in BASELINES + ["lgbm_p50"]:
            point_rows.append({"fold": fold, "family": fam, "model": name, **point_metrics(y, out[name].to_numpy())})
        for q in quantiles:
            if q == 0.5:
                continue
            for name in [f"{b}_p{int(q * 100)}" for b in BASELINES] + [f"lgbm_p{int(q * 100)}"]:
                q_rows.append({"fold": fold, "family": fam, "model": name, "q": q,
                               **quantile_metrics(y, out[name].to_numpy(), q)})
        out["fold"] = fold
        pred_parts.append(out)

    info = {"fold": fold, "train": f"{train['date'].min().date()} -> {train_end.date()}",
            "holdout": f"{h_start.date()} -> {h_end.date()}", "train_rows": len(train), "test_rows": len(test)}
    return pd.concat(pred_parts), pd.DataFrame(point_rows), pd.DataFrame(q_rows), info


def make_figures(pred: pd.DataFrame, point: pd.DataFrame) -> None:
    common.FIGURES.mkdir(parents=True, exist_ok=True)
    fam_colors = {"PRODUCE": "#2a9d8f", "BEVERAGES": "#e76f51", "DAIRY": "#457b9d"}
    p0 = pred[pred["fold"] == 0]
    daily = p0.groupby(["family", "date"])[["sales", "lgbm_p50", "ma7"]].sum()
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    for ax, fam in zip(axes, common.FAMILIES):
        x = daily.loc[fam]
        ax.plot(x.index, x["sales"], color="black", lw=1.6, label="actual")
        ax.plot(x.index, x["lgbm_p50"], color=fam_colors[fam], lw=1.4, label="LightGBM P50")
        ax.plot(x.index, x["ma7"], color="grey", lw=1.0, ls="--", label="7-day mean baseline")
        ax.set_ylabel(fam)
    axes[0].legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.25))
    axes[0].set_title("Last 28 days: total across stores, 1-day-ahead forecasts", pad=28)
    fig.tight_layout()
    fig.savefig(common.FIGURES / "forecast_holdout_totals.png", dpi=110)
    plt.close(fig)

    m = point[point["fold"] == 0].pivot(index="model", columns="family", values="WAPE")
    m = m.loc[BASELINES + ["lgbm_p50"], common.FAMILIES]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.25
    for i, fam in enumerate(common.FAMILIES):
        ax.bar(np.arange(len(m)) + (i - 1) * w, m[fam], w, label=fam, color=fam_colors[fam])
    ax.set_xticks(range(len(m)), m.index)
    ax.set_ylabel("WAPE (lower is better)")
    ax.set_title("Last 28 days: error by model")
    ax.legend(frameon=False, ncol=3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(common.FIGURES / "forecast_wape_by_model.png", dpi=110)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--folds", type=int, default=3, help="number of consecutive 28-day hold-outs (default 3)")
    args = ap.parse_args(argv)

    t0 = time.time()
    cfg = common.load_config()
    holdout_days = int(cfg["validation"]["holdout_days"])
    seed = int(cfg["validation"]["random_seed"])
    quantiles = [float(q) for q in cfg["policy"]["quantiles"]]

    panel, stores, holidays, start = common.load_panel()
    print(f"MODEL_START {start.date()} | data to {panel['date'].max().date()} | rows {len(panel):,}")
    df = add_baselines(build_features(panel, holidays, stores))

    preds, points, quants = [], [], []
    for fold in range(args.folds):
        p, pt, qm, info = run_fold(df, fold, holdout_days, quantiles, seed)
        print(f"fold {fold}: train {info['train']} ({info['train_rows']:,} rows) | hold-out {info['holdout']} ({info['test_rows']:,} rows)")
        preds.append(p); points.append(pt); quants.append(qm)
    pred, point, quant = pd.concat(preds), pd.concat(points), pd.concat(quants)

    common.PROCESSED.mkdir(parents=True, exist_ok=True)
    common.REPORTS.mkdir(parents=True, exist_ok=True)
    pred.to_csv(common.PROCESSED / "predictions.csv", index=False)
    point.to_csv(common.REPORTS / "forecast_metrics.csv", index=False)
    quant.to_csv(common.REPORTS / "quantile_metrics.csv", index=False)
    make_figures(pred, point)

    pd.set_option("display.width", 140)
    print("\nPoint forecast, fold 0 (last 28 days). WAPE: lower is better; bias > 0 = over-forecast")
    print(point[point.fold == 0].pivot(index="model", columns="family", values="WAPE")
          .loc[BASELINES + ["lgbm_p50"], common.FAMILIES].round(4).to_string())
    if args.folds > 1:
        print(f"\nWAPE averaged over {args.folds} folds")
        print(point.groupby(["model", "family"])["WAPE"].mean().unstack("family")
              .loc[BASELINES + ["lgbm_p50"], common.FAMILIES].round(4).to_string())
    print("\nP90 forecasts, all folds: coverage should be near 0.90")
    print(quant.groupby(["model", "family"])[["coverage", "pinball_over_sales"]].mean().round(4).to_string())
    print(f"\nDone in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
