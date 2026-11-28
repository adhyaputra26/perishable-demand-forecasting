# Perishable demand forecasting and ordering policy (rupiah-priced)

> **RESULT: to be filled from real runs. Do not publish this README with the placeholder below.**
>
> Fresh and chilled products lose money through spoilage and stockouts. I built a demand forecast for produce, beverages and dairy and an ordering policy that **[reduces simulated waste by X% at the same service level / improves simulated margin by Y%]** under the stated assumptions. Swap in real sales data and shelf-life/cost parameters to get company-specific numbers.

*Monetary figures in this repo are simulated from the assumptions in [`config/assumptions.yaml`](config/assumptions.yaml). The dataset has no prices or costs.*

## Problem
For fresh fruit, juice and dairy, ordering too much means spoilage and ordering too little means lost sales. Which ordering rule would costs the least?

## Data
Kaggle [Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) (Corporacion Favorita, Ecuador): 54 stores, 33 product families, daily sales. Three families are used as stand-ins for this use case:

| Favorita family | Stand-in for |
|---|---|
| PRODUCE | Fresh Fruit |
| BEVERAGES | Cold-pressed Juice |
| DAIRY | Dairy |

Raw data is not in this repo (competition terms). To run, download the data from kaggle (could be done using KaggleAPI or manual download) and put the data into the raw folder.

## Approach
1. EDA on the three families
2. Baselines (seasonal naive, moving average) vs LightGBM, validated on a time-based hold-out with no future leakage; WAPE / MAE / RMSLE, plus P50 and P90 quantile forecasts
3. Ordering simulation: order-up-to level from a forecast quantile, compared with the baseline policy on waste and lost sales
4. Streamlit dashboard with adjustable assumptions
5. One-page decision memo

## Results
_To be filled from real runs._

## Limitations
- Proxy data: Ecuadorian supermarket sales
- No prices or costs in the data; margin, spoilage cost and shelf life are adjustable assumptions (see `assumptions.yaml`)
- Simulation assumes no substitution, no backorders and full write-off of expired stock

## Repo layout
```
config/assumptions.yaml   business assumptions (single source)
data/raw, data/processed  git-ignored
notebooks/                EDA
src/code/                  pipeline code
app/                      Streamlit dashboard
reports/                  memo and figures
tests/                    tests
```
