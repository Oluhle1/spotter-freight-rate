# EDA findings (numbers from `python -m src.eda`, saved in outputs/eda_output.txt)

Data
- Labelled: 48,000 loads, 2025-01-01 to 2025-10-31. To predict: 12,000 loads, 2025-11-01 to 2025-12-31. The labelled data ends before the predicted period, so the split must be by time.
- Target `posted_rate`: median about $2,031, max $25,533. Rate is driven mostly by distance (correlation 0.91). Median rate per mile: Dry Van 2.05, Flatbed 2.22, Reefer 2.31.

Data-quality issues and handling
1. Negative weight: 292 train rows and 145 validation rows. Impossible. Set to missing plus a flag. Missing weight: 300 train, 165 validation (kept missing, flagged).
2. Missing market_index: 374 train, 249 validation. Left missing (LightGBM handles it) plus a flag.
3. Weight pinned at 47,500: 1,191 train rows, so weight looks capped.
4. Distance above 1.5x the straight-line distance from lat/lon: 214 train, 55 validation. Kept, with distance_ratio as a feature.
5. Rate outliers: 317 rows above 5 per mile (median 7.7) and 329 rows below 1 per mile (median 0.61), about 1.4% of rows, spread evenly over months, distances and equipment. They look like label errors. Training drops rows far from a simple log-linear fit (670 rows). Validation rows are never dropped. These outliers are why RMSE stays high (about 625 to 640) whatever the model does.
6. New cities: 8 cities appear only in validation (Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego), touching 1,447 rows. So no city-name features. Geography enters as lat/lon, straight-line miles and bearing.
7. Drift: a model trained Jan to Aug under-predicts Sep to Oct by about 3% across all equipment and distances, so there is a shared time-level effect. Same-day averages of market_index and quote_signal (no labels used) recover part of it.
8. quote_signal has a U-shaped relation with rate per mile (both low and high values go with higher rates).
9. December: the chart file has no market_index or quote_signal, so we predict the fixed load once per real validation load of that date, borrowing only that day's two signals, then average.
