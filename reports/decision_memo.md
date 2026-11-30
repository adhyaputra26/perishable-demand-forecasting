# Decision memo: ordering policy for fresh and chilled lines

**Decision:** replace ordering from a weekday average with ordering up to a LightGBM demand forecast, set to a service level chosen from the cost of a stockout versus the cost of spoilage.
**Basis:** simulation on Favorita supermarket data (84 hold-out days, 54 stores, produce / beverages / dairy as stand-ins). All rupiah figures are simulated from placeholder prices, margins and shelf lives. Treat the percentages as the finding and re-run with real parameters before acting.

## Recommendation
1. **Order up to the model's forecast for tomorrow, scaled to a target service level.** Do not simply order the highest plausible demand.
2. **Pick the service level from the cost ratio.** The standard rule is to order up to the demand quantile equal to lost margin divided by (lost margin plus spoilage cost). With the placeholder numbers (30% margin, a spoiled unit costs its full unit cost) that is about 0.30, and the simulation agrees: the model's best order level was about 0.95 times its median forecast, giving 90% to 94% fill, not 99%. Lines with a higher margin or cheaper write-offs justify a higher service level.
3. **Use the P90 policy only where a stockout is much costlier than spoilage.** It reaches roughly 98% to 99.5% fill, but with a 1-day sellable life it wastes 11.8% to 14.8% of units ordered.

## Evidence
- Forecast error (WAPE) is 7.7% for produce, 11.8% for beverages and 8.6% for dairy, 14% to 25% lower than the best simple baseline (4-week same-weekday mean) in every one of nine tests.
- At the same 95% fill rate with a 1-day sellable life, the model-based policy spoils 39% fewer units (1.69M vs 2.80M).
- With 3 to 7 day shelf lives almost nothing spoils under any policy, but the model needs 38% less stock for the same 95% fill rate.
- With each approach at its best order level, simulated waste plus lost-sale cost falls 17.5% and net margin rises 3.3%.

## When to trust the forecast and when to override
| Situation | Action |
|---|---|
| Ordinary weeks, open stores with at least 4 weeks of history | Trust the model |
| Holidays and December | Not validated (hold-outs cover May to August only). Review orders manually, compare with last year's same days |
| Store closures, re-openings, stores with under 4 weeks of history | Override. The model assumes normal trading |
| Large promotions or supply disruptions | Override. Promotion was almost always on in the data, so its effect could not be tested |
| Weekly check: model error worse than the 4-week same-weekday mean | Fall back to that baseline and investigate |

## Before relying on it
1. Replace placeholder price, margin, shelf life and spoilage cost with real values (all adjustable in `config/assumptions.yaml` and the dashboard).
2. Calibrate the order-level multiplier on past data, not on the test period, and re-check it quarterly.
3. Validate on a December and on real stockout records: recorded sales understate demand when stock runs out.
4. Add what the simulation leaves out: delivery lead time, pack sizes, shelf-space limits and holding cost.
5. Track weekly: fill rate, spoiled share of units ordered, and forecast error against the baseline.
