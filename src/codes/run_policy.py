#!/usr/bin/env python
"""Compare ordering policies in simulated rupiah, using data/processed/predictions.csv.

    python src/codes/run_forecast.py   # once, writes the predictions
    python src/codes/run_policy.py

Policies are "order up to <forecast>" each morning (see policy.py). To compare a model with a baseline
fairly, the main result is the outcome at the SAME fill rate (share of demand met): each forecast is
scaled by a multiplier to trace a frontier, and the frontiers are compared at fixed fill rates. The
multiplier is chosen on the hold-out for every forecast alike, so this is an optimistic "well-tuned"
view for both sides. The calibrated P90 policies use no hold-out tuning.

Two scenarios, because perishability decides what the forecast is worth:
- daily_fresh: sellable life of 1 day, anything unsold at close is written off.
- config: the shelf lives in config/assumptions.yaml.

Rupiah figures are SIMULATED from config/assumptions.yaml, not Great Giant Foods numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import common
import policy

MODEL = "lgbm_p50"
BASELINE = "dow4_mean"                       # chosen in advance: the strongest baseline on forecast error
OTHER_BASELINES = ["seasonal_naive", "ma7"]
POINT_SOURCES = [MODEL, BASELINE] + OTHER_BASELINES
POLICY_POINTS = ["lgbm_p50", "lgbm_p90", "dow4_mean", "dow4_mean_p90", "seasonal_naive", "seasonal_naive_p90", "ma7", "ma7_p90"]
GRID = np.round(np.arange(0.60, 1.8001, 0.05), 2)
FILL_TARGETS = [0.90, 0.95, 0.98]
SHELF_LIVES = [1, 2, 3, 5, 7]
SCENARIOS = {"daily_fresh": 1, "config": None}
MONEY = ["spoilage_idr", "lost_margin_idr", "net_margin_idr", "avg_inventory_idr"]
METRICS = ["spoiled", "waste_pct_of_ordered"] + MONEY


def policy_points(data, cfg, shelf_life=None) -> pd.DataFrame:
    rows = []
    for fam, fd in data.items():
        a = policy.assumptions_from_config(cfg, fam, **({"shelf_life_days": shelf_life} if shelf_life else {}))
        for col in POLICY_POINTS:
            rows.append({"family": fam, "policy": col, "shelf_life_days": a.shelf_life_days,
                         **policy.run_policy(fd, col, a)})
    return pd.DataFrame(rows)


def build_frontiers(data, cfg, shelf_life=None) -> dict:
    out = {}
    for fam, fd in data.items():
        a = policy.assumptions_from_config(cfg, fam, **({"shelf_life_days": shelf_life} if shelf_life else {}))
        for src in POINT_SOURCES:
            out[(fam, src)] = policy.frontier(fd, src, a, GRID)
    return out


def matched_table(frontiers) -> pd.DataFrame:
    rows = []
    for (fam, src), fr in frontiers.items():
        for f in FILL_TARGETS:
            rows.append({"family": fam, "source": src, "fill_rate": f,
                         **{k: policy.at_fill_rate(fr, f, k) for k in METRICS}})
    return pd.DataFrame(rows)


def cost_optimal_table(frontiers, scenario: str) -> pd.DataFrame:
    """Each forecast at the multiplier that maximises net margin (= minimises spoilage + lost margin).

    Tuned on the hold-out for every forecast alike, so it is a well-tuned best case. `at_grid_edge` flags
    results where the optimum sits at the end of the tested range: the number is then not meaningful.
    """
    rows = []
    for (fam, src), fr in frontiers.items():
        r = fr.loc[fr["net_margin_idr"].idxmax()]
        rows.append({"scenario": scenario, "family": fam, "source": src, "best_multiplier": r["multiplier"],
                     "at_grid_edge": bool(r["multiplier"] in (GRID[0], GRID[-1])), "fill_rate": r["fill_rate"],
                     "waste_pct_of_ordered": r["waste_pct_of_ordered"], "spoilage_idr": r["spoilage_idr"],
                     "lost_margin_idr": r["lost_margin_idr"], "net_margin_idr": r["net_margin_idr"],
                     "avg_inventory_idr": r["avg_inventory_idr"]})
    return pd.DataFrame(rows)


def pct_change(new: float, old: float) -> float:
    return float("nan") if not old else (new / old - 1.0) * 100.0


def summarise(matched: pd.DataFrame, label: str) -> None:
    print(f"\n   [{label}] model ({MODEL}) vs baseline ({BASELINE}) at the same fill rate, all families together")
    for f in FILL_TARGETS:
        m = matched[matched["fill_rate"] == f].groupby("source")[["spoiled"] + MONEY].sum(min_count=3)
        mod, base = m.loc[MODEL], m.loc[BASELINE]
        if mod.isna().any() or base.isna().any():
            print(f"     fill {f:.0%}: not reachable by every family on the grid")
            continue
        inv = (f"avg inventory IDR {mod.avg_inventory_idr / 1e6:>7,.1f}m vs {base.avg_inventory_idr / 1e6:>7,.1f}m "
               f"({pct_change(mod.avg_inventory_idr, base.avg_inventory_idr):+.1f}%)"
               if base.avg_inventory_idr > 0 else "no stock held overnight")
        print(f"     fill {f:.0%}: spoiled units {mod.spoiled:>9,.0f} vs {base.spoiled:>9,.0f} "
              f"({pct_change(mod.spoiled, base.spoiled):+.1f}%) | "
              f"spoilage IDR {mod.spoilage_idr / 1e6:>7,.1f}m vs {base.spoilage_idr / 1e6:>7,.1f}m | {inv}")


def plot_frontiers(fr_fresh, fr_cfg, points_fresh, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {MODEL: ("#1b7f72", "-", "LightGBM P50 x multiplier"), BASELINE: ("black", "-", "4-week weekday mean x multiplier"),
             "seasonal_naive": ("#999999", "--", "last-week same day x multiplier"), "ma7": ("#bbbbbb", ":", "7-day mean x multiplier")}
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for j, fam in enumerate(common.FAMILIES):
        ax = axes[0, j]
        for src, (c, ls, lab) in style.items():
            fr = fr_fresh[(fam, src)].sort_values("fill_rate")
            ax.plot(fr["fill_rate"] * 100, fr["waste_pct_of_ordered"] * 100, color=c, ls=ls, lw=1.6, label=lab)
        p = points_fresh[points_fresh["family"] == fam].set_index("policy")
        for name, marker, c in (("lgbm_p90", "o", "#1b7f72"), ("dow4_mean_p90", "s", "black")):
            ax.scatter(p.loc[name, "fill_rate"] * 100, p.loc[name, "waste_pct_of_ordered"] * 100, marker=marker,
                       color=c, s=45, zorder=5, label=f"{name} (calibrated)")
        ax.set_xlim(85, 100)
        ax.set_title(f"{fam}: daily-fresh (1-day life)")
        ax.set_xlabel("fill rate, % of demand met")
        ax2 = axes[1, j]
        for src, (c, ls, lab) in style.items():
            fr = fr_cfg[(fam, src)].sort_values("fill_rate")
            ax2.plot(fr["fill_rate"] * 100, fr["avg_inventory_idr"] / 1e6, color=c, ls=ls, lw=1.6)
        ax2.set_xlim(85, 100)
        ax2.set_title(f"{fam}: configured shelf life")
        ax2.set_xlabel("fill rate, % of demand met")
        for a_ in (ax, ax2):
            for s_ in ("top", "right"):
                a_.spines[s_].set_visible(False)
    axes[0, 0].set_ylabel("spoiled, % of units ordered")
    axes[1, 0].set_ylabel("avg stock held overnight, IDR m (simulated)")
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle("Simulated policies: lower is better at any given fill rate")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> int:
    cfg = common.load_config()
    pred = pd.read_csv(common.PROCESSED / "predictions.csv", parse_dates=["date"])
    data = {fam: policy.FamilyData(pred, fam) for fam in common.FAMILIES}
    n_days = pred.groupby("fold")["date"].nunique().sum()
    print(f"hold-out: {pred['fold'].nunique()} folds, {n_days} days, {pred['store_nbr'].nunique()} stores")
    print("shelf life in config:", {f: cfg['families'][f]['shelf_life_days'] for f in common.FAMILIES})

    points, matched, fronts = [], [], {}
    for name, life in SCENARIOS.items():
        fr = build_frontiers(data, cfg, life)
        fronts[name] = fr
        points.append(policy_points(data, cfg, life).assign(scenario=name))
        matched.append(matched_table(fr).assign(scenario=name))
    points, matched = pd.concat(points), pd.concat(matched)
    cost_opt = pd.concat([cost_optimal_table(fronts[n], n) for n in SCENARIOS])

    sens = []
    for s in SHELF_LIVES:
        m = matched_table(build_frontiers(data, cfg, s))
        m = m[m["fill_rate"] == 0.95]
        for fam in common.FAMILIES:
            for src in (MODEL, BASELINE):
                r = m[(m["family"] == fam) & (m["source"] == src)].iloc[0]
                sens.append({"shelf_life_days": s, "family": fam, "source": src, "fill_rate": 0.95,
                             **{k: r[k] for k in METRICS}})
    sens = pd.DataFrame(sens)

    common.REPORTS.mkdir(parents=True, exist_ok=True)
    points.to_csv(common.REPORTS / "policy_points.csv", index=False)
    matched.to_csv(common.REPORTS / "policy_matched.csv", index=False)
    sens.to_csv(common.REPORTS / "policy_sensitivity.csv", index=False)
    cost_opt.to_csv(common.REPORTS / "policy_cost_optimal.csv", index=False)
    plot_frontiers(fronts["daily_fresh"], fronts["config"], points[points.scenario == "daily_fresh"],
                   common.FIGURES / "policy_frontier.png")

    pd.set_option("display.width", 160)
    pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
    print("\n1) Calibrated policies as run (no tuning on the hold-out)")
    for name in SCENARIOS:
        p = points[points.scenario == name]
        print(f"   [{name}]")
        print((p.pivot(index="policy", columns="family", values="fill_rate") * 100).round(1).to_string(), "<- fill rate %")
        print((p.pivot(index="policy", columns="family", values="waste_pct_of_ordered") * 100).round(1).to_string(),
              "<- spoiled % of units ordered")

    print("\n2) Same fill rate: model vs baseline (simulated IDR)")
    for name in SCENARIOS:
        summarise(matched[matched.scenario == name], name)

    print("\n3) Per family at 95% fill, daily_fresh: spoiled % of ordered")
    m = matched[(matched.scenario == "daily_fresh") & (matched.fill_rate == 0.95)]
    print((m.pivot(index="source", columns="family", values="waste_pct_of_ordered") * 100).round(1).to_string())
    print("   same, config shelf life: avg stock held overnight, IDR m")
    m = matched[(matched.scenario == "config") & (matched.fill_rate == 0.95)]
    print((m.pivot(index="source", columns="family", values="avg_inventory_idr") / 1e6).round(1).to_string())

    print("\n4) Sensitivity to shelf life at 95% fill (spoiled % of ordered | avg stock IDR m), model vs baseline")
    t = sens.pivot_table(index="shelf_life_days", columns=["family", "source"], values=["waste_pct_of_ordered", "avg_inventory_idr"])
    for fam in common.FAMILIES:
        out = pd.DataFrame({
            "spoiled% model": t[("waste_pct_of_ordered", fam, MODEL)] * 100,
            "spoiled% base": t[("waste_pct_of_ordered", fam, BASELINE)] * 100,
            "stock model": t[("avg_inventory_idr", fam, MODEL)] / 1e6,
            "stock base": t[("avg_inventory_idr", fam, BASELINE)] / 1e6})
        print(f"   {fam}\n" + out.round(2).to_string())

    print("\n5) Each forecast at its net-margin-maximising multiplier (tuned on the hold-out; daily_fresh only)")
    co = cost_optimal_table(fronts["daily_fresh"], "daily_fresh")
    if co["at_grid_edge"].any():
        print("   WARNING: some optima sit at the edge of the tested range; ignore those rows.")
    pv = co.pivot(index="source", columns="family", values="net_margin_idr") / 1e9
    print(pv.round(2).to_string(), "<- net margin IDR bn (simulated)")
    print((co.pivot(index="source", columns="family", values="best_multiplier")).round(2).to_string(), "<- best multiplier")
    print((co.pivot(index="source", columns="family", values="fill_rate") * 100).round(1).to_string(), "<- fill rate %")
    tot = co.groupby("source")[["net_margin_idr", "spoilage_idr", "lost_margin_idr"]].sum() / 1e9
    g = tot.loc[MODEL, "net_margin_idr"] - tot.loc[BASELINE, "net_margin_idr"]
    print(f"   all families: net margin {tot.loc[MODEL, 'net_margin_idr']:.2f} vs {tot.loc[BASELINE, 'net_margin_idr']:.2f} IDR bn "
          f"({g:+.2f} bn, {pct_change(tot.loc[MODEL, 'net_margin_idr'], tot.loc[BASELINE, 'net_margin_idr']):+.2f}%)")

    gap = (points.ordered - points.sold - points.spoiled - points.end_stock).abs().max()
    print(f"\ncheck: max |ordered - sold - spoiled - end stock| = {gap:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
