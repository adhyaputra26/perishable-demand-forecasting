# Perishable demand forecasting and ordering policy (rupiah-priced)

> Fresh and chilled products lose money through spoilage and stockouts. I built a 1-day-ahead demand forecast for produce, beverages and dairy and simulated daily ordering on three consecutive 28-day hold-outs (84 days, 54 stores). At the same 95% fill rate, ordering from the LightGBM forecast instead of a 4-week same-weekday average **cuts spoiled units by 40%** when stock must be sold the day it arrives, and **needs 38% less stock** when products last 3 to 7 days (where almost nothing spoils under any policy). With each approach tuned to its best order level, (with a 1-day sellable life) the model lowers simulated waste plus lost-sale cost by **17.9%** and raises simulated net margin by **3.4%**. Swap in real sales data and shelf-life/cost parameters to get company-specific numbers.

*Monetary figures in this repo are **simulated** from the assumptions in [`config/assumptions.yaml`](config/assumptions.yaml). The dataset has no prices or costs, so prices, margins and shelf lives are placeholders, and absolute rupiah totals are large because they multiply Favorita's unit volumes by those placeholder prices. Read the percentages, and re-run with your own parameters.*

![Waste and stock versus service level](reports/figures/policy_frontier.png)

## Problem
For fresh fruit, juice and dairy, ordering too much means spoilage and ordering too little means lost sales. How much does a better demand forecast change that trade-off, and which ordering rule costs the least?

## Data
Kaggle [Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) (Corporacion Favorita, Ecuador): 54 stores, 33 product families, daily sales. Three families are used as stand-ins for this use case:

| Favorita family | Stand-in for |
|---|---|
| PRODUCE | Fresh Fruit |
| BEVERAGES | Cold-pressed Juice |
| DAIRY | Dairy |

Raw data is not in this repo (competition terms). To run, download the data from Kaggle (accept the competition rules first, then download using Kaggle API or manual download) and put the files, or the downloaded zip, into `data/raw/`.

What the EDA ([`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)) found and how it shaped the work:
- **Usable history starts 2015-06-01** (807 days to 2017-08-15). Before that, PRODUCE is recorded by only about half the stores or switches on and off, and BEVERAGES shifts with it. Earlier data is not used.
- **Closed store-days are not demand.** After that date every zero-sales day is a store closure, so those days are excluded from training, evaluation and the simulation.
- **Strong calendar effects:** weekday pattern, month-start and month-end pattern, national holidays, Dec 24 and Dec 31 peaks.
- **`onpromotion` is almost always on at the end of the data** (99.5% or more of rows in the last 28 days), so the hold-out says little about promotion effects. No uplift is claimed.
- Recorded sales are a proxy for demand: a stockout would hide demand, and this data cannot show it.

## Approach
1. **Forecast.** 1-day-ahead forecast for every open store and family. Features use sales up to the previous day only (lags 1, 7, 14, 21, 28, rolling means & spread, and same-weekday mean of the last 4 weeks), plus calendar, holidays, planned promotion and store attributes. A unit test confirms that changing one day's sales cannot change any feature on that day or earlier.
2. **Validation.** Three consecutive 28-day hold-outs (2017-05-24 to 2017-08-15). The model is fitted once per fold on data before the hold-out and is not refitted inside it. Hyperparameters are fixed, not tuned. Baselines: same day last week, 7-day mean, 4-week same-weekday mean. LightGBM gives P50 and P90 forecasts.
3. **Ordering simulation.** Each morning stock is topped up to a forecast-based level.  Customers buy oldest stock first, unmet demand is a lost sale, and stock past its sellable life is written off. To compare fairly, forecasts are scaled so that model and baseline reach the **same fill rate** (share of demand met), then waste, stock and margin are compared.
4. **Dashboard** with adjustable shelf life, price, margin and spoilage cost.
5. **Decision memo:** [`reports/decision_memo.md`](reports/decision_memo.md).

## Results

### Forecast accuracy (WAPE, lower is better, average of 3 hold-outs)

| Model | PRODUCE | BEVERAGES | DAIRY |
|---|---|---|---|
| **LightGBM (P50)** | **7.5%** | **11.8%** | **8.7%** |
| 4-week same-weekday mean | 9.0% | 15.4% | 11.1% |
| Same day last week | 11.3% | 18.3% | 13.4% |
| 7-day mean | 21.7% | 23.0% | 19.5% |

LightGBM beat the best baseline (the 4-week same-weekday mean, chosen in advance as the baseline to beat) in all 9 family-and-hold-out combinations, by 15% to 25%.

![WAPE by model](reports/figures/forecast_wape_by_model.png)

P90 forecasts: the share of days where actual sales were at or below the forecast was 90.5% (PRODUCE), 86.5% (BEVERAGES) and 92.6% (DAIRY) against a 90% target. The baseline's P90 is slightly better calibrated (89.3% to 95.0%), but the model's P90 has lower pinball loss (1.9% to 3.5% of sales versus 2.6% to 4.7%).

### Ordering simulation, same fill rate for both (84 days, 54 stores, 3 families)

**Scenario A: sellable life of 1 day** (anything unsold at close is written off)

| Fill rate | Spoiled units: LightGBM | Spoiled units: baseline | Change |
|---|---|---|---|
| 90% | 592,203 | 1,071,750 | -44.7% |
| **95%** | **1,687,906** | **2,797,696** | **-39.7%** |
| 98% | 4,380,662 | 6,325,652 | -30.7% |

At 95% fill, spoiled share of units ordered: PRODUCE 3.0% vs 4.1%, BEVERAGES 7.3% vs 12.0%, DAIRY 3.7% vs 5.8%. Simulated spoilage cost: IDR 21.6bn vs 34.8bn.

**Scenario B: shelf lives in `config/assumptions.yaml`** (PRODUCE 3, BEVERAGES 5, DAIRY 7 days). With daily top-ups, stock turns over before it expires, meaning almost nothing spoils under any policy (the 4-week baseline wastes 687 units at 95% fill and the model none, while at 98% it is 3,060 against 39). The forecast pays off as less stock needed for the same service:

| Fill rate | Avg stock held overnight: LightGBM | Baseline | Change |
|---|---|---|---|
| 90% | IDR 89m | IDR 155m | -42.8% |
| **95%** | **IDR 257m** | **IDR 417m** | **-38.3%** |
| 98% | IDR 655m | IDR 947m | -30.8% |

**Each forecast at its best order level** (scenario A, level tuned on the hold-out for both): LightGBM at 0.95 times its forecast gives waste plus lost-sale cost of IDR 25.5bn against 31.1bn for the baseline (**-17.9%**), and net margin of IDR 169.6bn against 164.1bn (**+3.4%**). The best fill rates were 87% to 94% (across both approaches), not 99%: with a 30% margin and a full write-off of a spoiled unit, ordering everything that might sell is not worth it.

**Calibrated P90 policy** (no tuning on the hold-out, scenario A): both approaches reach roughly 98% to 99.5% fill, but the model-based P90 wastes 11.9% to 14.9% of units ordered against 18.0% to 22.6% for the baseline's P90.

**Sensitivity to shelf life:** spoilage only matters at a 1-day sellable life. At 2 days, waste is under 0.2% for every policy and the benefit is stock, as in scenario B. The dashboard recomputes all of this for any shelf life, price and margin.

![Forecast vs actual, last 28 days](reports/figures/forecast_holdout_totals.png)

### Dashboard
`python end_to_end_app.py` opens it (see below). It shows the model-versus-baseline result at a chosen fill rate, the waste or stock versus service-level curve, forecast accuracy by store, and the assumptions.

For ease of access, the dashboard is deployed on streamlit:
![Dashboard: stock held versus fill rate](reports/figures/dashboard.png)
**[Live dashboard](https://k75ist9nwbd3aepqjvnxaq.streamlit.app/)**: change the shelf life, margin and fill rate and see the model versus baseline result recompute.


## How to run
```bash
# 1. Environment (Anaconda)
conda env create -f environment.yml
conda activate pd-forecast

# 2. Data: accept the competition rules on Kaggle, download, and put the CSVs
#    (or the downloaded zip) into data/raw/

# 3. Everything in one command: tests, forecast, policy simulation, dashboard
python end_to_end_app.py
```
Useful options: `--no-dashboard` (analysis only), `--skip-tests`, `--port 8502`. Individual steps: `python src/codes/run_forecast.py`, `python src/codes/run_policy.py`, `streamlit run app/streamlit_app.py`. Results are written to `reports/` (CSV tables and figures). Tests: `python -m unittest discover -s tests`.

## Limitations
- **Proxy data:** Ecuadorian supermarket sales, not the real company's sales.
- **No prices or costs in the data:** margin, spoilage cost, price and shelf life are adjustable assumptions (see `config/assumptions.yaml`). All rupiah results are simulated.
- **Recorded sales stand in for demand.** Stockouts would hide demand.
- **Simulation is simple:** There is a 1-day ordering lead time and no pack sizes, holding cost, substitution, backorders or shelf-space limits. Expired stock is fully written off, and each fold starts from empty stock.
- **Fair, but optimistic, comparison:** the multiplier that sets each fill rate was tuned on the hold-out for model and baseline alike. The calibrated P90 results involve no such tuning.
- **Short, narrow validation:** about 2.2 years of usable history and hold-outs in May to August 2017 only. December and other holidays are untested.
- **Evaluation uses open store-days only,** whereas a real forecast would not know closures in advance.
- Hyperparameters are fixed and not tuned and promotion effects cannot be assessed (see Data).

## Repo layout
```
end_to_end_app.py        one command: tests, forecast, policy, dashboard
config/assumptions.yaml   business assumptions (single source)
data/raw, data/processed  git-ignored
notebooks/                EDA
src/codes/                pipeline code (features, forecast, policy simulation)
app/                      Streamlit dashboard
reports/                  decision memo, result tables and figures
tests/                    leakage and simulation tests
```
