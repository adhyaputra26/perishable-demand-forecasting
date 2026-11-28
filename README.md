# Perishable demand forecasting and ordering policy (rupiah-priced)

> **RESULT: to be filled from real runs. Do not publish this README with the placeholder below.**
>
> Fresh and chilled products lose money through spoilage and stockouts. I built a demand forecast for produce, beverages and dairy and an ordering policy that **[reduces simulated waste by X% at the same service level / improves simulated margin by Y%]** under the stated assumptions. Swap in real sales data and shelf-life/cost parameters to get company-specific numbers.

*Rupiah figures in this repo are simulated from the assumptions in [`config/assumptions.yaml`](config/assumptions.yaml). The dataset has no prices or costs, and the assumptions are not Great Giant Foods figures.*

## Problem
For fresh fruit, juice and dairy, ordering too much means spoilage and ordering too little means lost sales. Which ordering rule, driven by which forecast, costs the least in rupiah?

## Data
Kaggle [Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) (Corporacion Favorita, Ecuador): 54 stores, 33 product families, daily sales. Three families are used as stand-ins for Great Giant Foods lines:

| Favorita family | Stand-in for |
|---|---|
| PRODUCE | Sunpride fresh fruit |
| BEVERAGES | Re.juve cold-pressed juice |
| DAIRY | Dairy |

Raw data is not in this repo (competition terms). See "How to run".

## Approach
1. EDA on the three families
2. Baselines (seasonal naive, moving average) vs LightGBM, validated on a time-based hold-out with no future leakage; WAPE / MAE / RMSLE, plus P50 and P90 quantile forecasts
3. Ordering simulation: order-up-to level from a forecast quantile, compared with the baseline policy on waste and lost sales
4. Streamlit dashboard with adjustable assumptions
5. One-page decision memo

## Results
_To be filled from real runs._

## How to run
```bash
# 1. Environment (Anaconda)
conda env create -f environment.yml
conda activate ggf-forecast

# 2. Data: accept the competition rules on Kaggle first, then
python scripts/download_data.py        # writes data/raw/ (git-ignored)

# 3. Pipeline, dashboard: coming as each step is built
```

## Limitations
- Proxy data: Ecuadorian supermarket sales, not Great Giant Foods sales
- No prices or costs in the data; margin, spoilage cost and shelf life are adjustable assumptions
- Simulation assumes no substitution, no backorders and full write-off of expired stock

## Repo layout
```
config/assumptions.yaml   business assumptions (single source)
scripts/download_data.py  Kaggle download + verification
data/raw, data/processed  git-ignored
notebooks/                EDA
src/ggf/                  pipeline code
app/                      Streamlit dashboard
reports/                  memo and figures
tests/                    tests
```
