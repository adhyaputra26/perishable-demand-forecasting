"""Perishable ordering policy simulator.

    streamlit run app/streamlit_app.py

Needs data/processed/predictions.csv (python src/codes/run_forecast.py). Every rupiah figure is simulated
from the assumptions in the sidebar (defaults: config/assumptions.yaml), not Great Giant Foods data.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "codes"))
import common  # noqa: E402
import policy  # noqa: E402
import run_policy as rp  # noqa: E402

st.set_page_config(page_title="Perishable ordering simulator", layout="wide")

BASELINES = {
    "4-week same-weekday mean": "dow4_mean",
    "Same day last week": "seasonal_naive",
    "7-day mean": "ma7",
}
COLORS = {"model": "#1b7f72", "baseline": "#222222"}


@st.cache_data
def load_predictions() -> pd.DataFrame:
    return pd.read_csv(common.PROCESSED / "predictions.csv", parse_dates=["date"])


@st.cache_resource
def get_data():
    pred = load_predictions()
    return {fam: policy.FamilyData(pred, fam) for fam in common.FAMILIES}


@st.cache_data(show_spinner="Simulating ordering policies ...")
def frontiers_for(params: tuple, baseline_col: str) -> dict:
    data = get_data()
    out = {}
    for fam, life, price, margin, spoil in params:
        a = policy.Assumptions(int(life), float(price), float(margin), float(spoil))
        for src in (rp.MODEL, baseline_col):
            out[(fam, src)] = policy.frontier(data[fam], src, a, rp.GRID)
    return out


def m(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{x / 1e6:,.1f} m"


if not (common.PROCESSED / "predictions.csv").exists():
    st.error("data/processed/predictions.csv not found. Run `python src/codes/run_forecast.py` first.")
    st.stop()

cfg = common.load_config()

# ---------------------------------------------------------------- sidebar
st.sidebar.header("Assumptions (adjustable)")
st.sidebar.caption("Placeholders, not Great Giant Foods figures. The dataset has no prices or costs.")
baseline_name = st.sidebar.selectbox("Baseline forecast", list(BASELINES), index=0)
baseline_col = BASELINES[baseline_name]
fill_pct = st.sidebar.slider("Target fill rate (% of demand met)", 85, 99, 95)
spoil_share = st.sidebar.slider("Cost of a spoiled unit (share of unit cost)", 0.0, 1.0,
                                float(cfg["costs"]["spoilage_cost_share_of_unit_cost"]), 0.05)
params = []
for fam in common.FAMILIES:
    f = cfg["families"][fam]
    with st.sidebar.expander(f"{fam} ({f['proxy_for']})", expanded=False):
        life = st.slider("Sellable life (days)", 1, 7, int(f["shelf_life_days"]), key=f"life_{fam}")
        price = st.number_input("Unit price (IDR)", 1000, 500000, int(f["unit_price_idr"]), 1000, key=f"price_{fam}")
        margin = st.slider("Margin (% of price)", 5, 60, int(round(f["margin_pct"] * 100)), key=f"margin_{fam}") / 100
    params.append((fam, life, float(price), float(margin), float(spoil_share)))
params = tuple(params)

fronts = frontiers_for(params, baseline_col)
target = fill_pct / 100

# ---------------------------------------------------------------- header
st.title("Perishable ordering: forecast model vs baseline")
st.warning("SIMULATED results. Rupiah figures come from the adjustable assumptions in the sidebar; sales data is "
           "Corporacion Favorita (Ecuador), used as a stand-in for fresh fruit, juice and dairy.", icon="⚠️")

tab1, tab2, tab3, tab4 = st.tabs(["Result at a given fill rate", "Waste / stock vs service level",
                                  "Forecast accuracy", "Assumptions and limits"])

# ---------------------------------------------------------------- tab 1
with tab1:
    metrics = ["spoiled", "spoilage_idr", "avg_inventory_idr", "lost_margin_idr", "net_margin_idr"]
    rows = []
    for fam in common.FAMILIES:
        row = {"family": fam}
        for key, src in (("model", rp.MODEL), ("base", baseline_col)):
            fr = fronts[(fam, src)]
            for k in metrics:
                row[f"{k}_{key}"] = policy.at_fill_rate(fr, target, k)
        rows.append(row)
    res = pd.DataFrame(rows).set_index("family")
    tot = res.sum(min_count=len(res))

    st.subheader(f"At a {fill_pct}% fill rate, same service level for both")
    if tot.isna().any():
        st.info("This fill rate cannot be reached by every family on the tested range. Try a lower one.")
    else:
        c1, c2, c3 = st.columns(3)
        def delta(new, old, scale=1.0, unit="", dec=1):
            if not old:
                return None
            return f"{(new / old - 1) * 100:+.1f}% (baseline {old * scale:,.{dec}f}{unit})"
        c1.metric("Spoiled units (84 days, 54 stores)", f"{tot.spoiled_model:,.0f}", delta(tot.spoiled_model, tot.spoiled_base, 1.0, "", 0),
                  delta_color="inverse")
        c2.metric("Spoilage cost (IDR, simulated)", m(tot.spoilage_idr_model), delta(tot.spoilage_idr_model, tot.spoilage_idr_base, 1e-6, " m"),
                  delta_color="inverse")
        c3.metric("Avg stock held overnight (IDR, simulated)", m(tot.avg_inventory_idr_model),
                  delta(tot.avg_inventory_idr_model, tot.avg_inventory_idr_base, 1e-6, " m"), delta_color="inverse")
        st.caption("Model = LightGBM median forecast. Baseline = " + baseline_name + ". Each forecast is scaled by a "
                   "multiplier so both hit the same fill rate; the multiplier is tuned on the hold-out for both. "
                   "With a sellable life of 2+ days almost nothing spoils, and the benefit shows up as less stock. "
                   "With a 1-day life the benefit shows up as less waste.")

        show = pd.DataFrame({
            "spoiled units: model": res.spoiled_model, "spoiled units: baseline": res.spoiled_base,
            "spoilage IDR m: model": res.spoilage_idr_model / 1e6, "spoilage IDR m: baseline": res.spoilage_idr_base / 1e6,
            "avg stock IDR m: model": res.avg_inventory_idr_model / 1e6, "avg stock IDR m: baseline": res.avg_inventory_idr_base / 1e6,
            "net margin IDR m: model": res.net_margin_idr_model / 1e6, "net margin IDR m: baseline": res.net_margin_idr_base / 1e6,
        }).round(1)
        st.dataframe(show, use_container_width=True)

# ---------------------------------------------------------------- tab 2
with tab2:
    c1, c2 = st.columns([1, 2])
    fam = c1.selectbox("Family", common.FAMILIES, key="fam_frontier")
    metric_label = c1.radio("Show", ["Spoiled, % of units ordered", "Avg stock held overnight (IDR m)",
                                     "Spoilage cost (IDR m)"])
    key = {"Spoiled, % of units ordered": ("waste_pct_of_ordered", 100),
           "Avg stock held overnight (IDR m)": ("avg_inventory_idr", 1e-6),
           "Spoilage cost (IDR m)": ("spoilage_idr", 1e-6)}[metric_label]
    fig = go.Figure()
    for src, label, color in ((rp.MODEL, "LightGBM P50 x multiplier", COLORS["model"]),
                              (baseline_col, f"{baseline_name} x multiplier", COLORS["baseline"])):
        fr = fronts[(fam, src)].sort_values("fill_rate")
        fig.add_trace(go.Scatter(x=fr["fill_rate"] * 100, y=fr[key[0]] * key[1], mode="lines", name=label,
                                 line=dict(color=color, width=2.5)))
    fig.add_vline(x=fill_pct, line_dash="dot", line_color="grey")
    fig.update_layout(xaxis_title="fill rate, % of demand met", yaxis_title=metric_label, height=430,
                      xaxis_range=[85, 100], legend=dict(orientation="h", y=1.1), margin=dict(t=30))
    c2.plotly_chart(fig, use_container_width=True)
    life = [p for p in params if p[0] == fam][0][1]
    c2.caption(f"{fam}: sellable life {life} day(s). Lower is better at any fill rate. Simulated.")

# ---------------------------------------------------------------- tab 3
with tab3:
    pred = load_predictions()
    mt = pd.read_csv(common.REPORTS / "forecast_metrics.csv") if (common.REPORTS / "forecast_metrics.csv").exists() else None
    if mt is not None:
        st.subheader("Forecast error on three consecutive 28-day hold-outs (WAPE, lower is better)")
        names = {"lgbm_p50": "LightGBM P50", "dow4_mean": "4-week weekday mean", "seasonal_naive": "same day last week",
                 "ma7": "7-day mean"}
        tbl = (mt.groupby(["model", "family"])["WAPE"].mean().unstack("family")
               .loc[list(names), common.FAMILIES].rename(index=names) * 100).round(1)
        st.dataframe(tbl.style.format("{:.1f}%"), use_container_width=True)
    c1, c2 = st.columns(2)
    fam = c1.selectbox("Family", common.FAMILIES, key="fam_fc")
    sub = pred[pred["family"] == fam]
    store = c2.selectbox("Store", ["All stores"] + sorted(sub["store_nbr"].unique().tolist()))
    if store != "All stores":
        sub = sub[sub["store_nbr"] == store]
    daily = sub.groupby("date")[["sales", "lgbm_p50", baseline_col]].sum().reset_index()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily["date"], y=daily["sales"], name="actual", line=dict(color="black")))
    fig.add_trace(go.Scatter(x=daily["date"], y=daily["lgbm_p50"], name="LightGBM P50", line=dict(color=COLORS["model"])))
    fig.add_trace(go.Scatter(x=daily["date"], y=daily[baseline_col], name=baseline_name,
                             line=dict(color="grey", dash="dash")))
    fig.update_layout(height=380, margin=dict(t=30), legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("The three 28-day hold-outs are consecutive, May to August 2017, 1-day-ahead forecasts. "
               "No December is covered.")

    err = sub.assign(e_model=(sub["sales"] - sub["lgbm_p50"]).abs(), e_base=(sub["sales"] - sub[baseline_col]).abs())
    by_store = err.groupby("store_nbr").agg(sales=("sales", "sum"), e_model=("e_model", "sum"), e_base=("e_base", "sum"))
    by_store = pd.DataFrame({"WAPE model %": by_store.e_model / by_store.sales * 100,
                             "WAPE baseline %": by_store.e_base / by_store.sales * 100}).round(1)
    if store == "All stores":
        st.subheader("Error by store")
        st.dataframe(by_store.sort_values("WAPE model %", ascending=False), use_container_width=True, height=300)

# ---------------------------------------------------------------- tab 4
with tab4:
    st.subheader("How the simulation works")
    st.markdown(
        "- Every morning stock is topped up to the forecast level (times a multiplier). The order is placed the day "
        "before, from a forecast that only uses sales up to that day.\n"
        "- Customers buy oldest stock first. Demand is recorded sales, a proxy: stockouts would hide real demand.\n"
        "- Unmet demand is a lost sale (no backorders, no substitution). Stock past its sellable life is written off.\n"
        "- The model is fitted once per fold and not refitted inside the 28-day hold-out. Closed store-days are excluded.\n"
        "- Fill rate = share of demand met. Spoilage cost = spoiled units x unit cost x the share set in the sidebar.")
    st.subheader("Current assumptions")
    st.dataframe(pd.DataFrame(params, columns=["family", "sellable life (days)", "unit price (IDR)", "margin",
                                               "spoilage cost share"]).set_index("family"), use_container_width=True)
    st.subheader("Limitations")
    st.markdown(
        "- Proxy data: Ecuadorian supermarket sales, not Great Giant Foods sales. No prices or costs in the data.\n"
        "- No lead time beyond one day, pack sizes, holding cost, substitution or shelf-space limits.\n"
        "- Hold-out covers May to August 2017 only, no December. History after cleaning is about 2.2 years.\n"
        "- The multiplier that sets the fill rate is tuned on the hold-out for model and baseline alike.")
