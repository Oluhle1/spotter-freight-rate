# Freight rate prediction (Spotter Labs ML Engineer assessment)

Predicts `posted_rate` for 12,000 loads (Nov to Dec 2025) from 48,000 labelled loads (Jan to Oct 2025).

Deliverables in this repo: `validation_predictions.csv` (12,000 rows), `december_predictions.csv`
(the fixed-load chart inputs with `predicted_rate` filled), `reports/assessment_report.pdf`, and the code
that produces them.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # exact versions used: requirements.lock.txt

# put Spotter's four input files in data/ (names in data/README.md)
python -m src.eda                        # EDA printout + plots in outputs/eda
python -m src.validate                   # rolling-origin folds, writes outputs/validation_results.csv
python -m src.predict                    # final fit -> validation_predictions.csv, december_predictions.csv
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
python -m src.report                     # builds reports/assessment_report.pdf
python -m tests.test_pipeline            # pipeline tests
```

Seed is fixed (`src/config.py`, SEED = 42); two runs give byte-identical output files.

## Layout

- `data/` put Spotter's input files here (not published, see `data/README.md`)
- `src/data.py` loading and cleaning, `src/features.py` features, `src/models.py` baselines and the final model,
  `src/validate.py` validation experiments, `src/predict.py` final fit and deliverables,
  `src/report.py` submission report
- `reports/` EDA findings, Loom script, generated report
- `outputs/` validation results and plots
- `tests/` pipeline tests

## Approach (short)

- **Split by time, never randomly.** The predicted period (Nov-Dec) is entirely after the labelled period
  (Jan-Oct), so a random split would leak the future. Three rolling-origin folds (A, B, C) plus a
  held-out-cities check (D) for the eight cities that appear only in the validation file.
- **Target transform.** The rate law is multiplicative (`rate ~ distance^0.87 * weight^0.09` with equipment
  multipliers), so the model fits `log(rate)`. Features are log-scale too (`log_distance`, `log_weight`).
- **Final model:** LightGBM with L1 loss on the log target, label-error trimming, and a **Duan smearing
  factor estimated out-of-fold and shrunk by 0.5**. The smearing step matters: without it every prediction
  is ~3% low, and adding it cuts the mean absolute error on the headline fold from $108.90 to $92.37.
- **Out-of-fold calibration.** The smearing factor is estimated from residuals of models that never saw the
  row (expanding-window blocks inside the training window). The in-sample factor is 1.001 because the tree
  overfits its own training rows; the out-of-fold factor is ~1.03.
- **Label errors.** About 1.4% of labelled rows are rate outliers (5x too high or 3x too low), spread evenly
  over time, distance and equipment. They are dropped from training only; validation rows are never dropped
  or edited.
- **No city names.** Eight validation cities never appear in the labelled data, so geography enters as
  latitude/longitude, geodesic miles and bearing.

The local metrics are my own holdout numbers. `score.py` only validates file format and draws the December
chart; Spotter computes the real metric after submission.

Results table: `outputs/validation_results.csv`. Report: `reports/assessment_report.pdf`.
