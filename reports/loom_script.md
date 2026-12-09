# Loom script - 2-3 minutes, camera on

Target length 2:30. Timestamps are a guide, not a script to read word for word.
Screen share: VS Code with `src/` open on the left, `outputs/validation_results.csv` on the right.

---

### 0:00 - 0:15 - What the task is

"Hi, I'm Oluhle, this is my submission for the Spotter Machine Learning Engineer assessment.

The task is to predict `posted_rate` - the dollar rate a carrier quotes for a load - for 12,000 loads.
I get 48,000 labelled loads from January to October 2025, and the loads I have to predict are November to
December - so the prediction window sits entirely *after* the labelled data. There is a second deliverable:
a December forecast for one fixed load, Lexington to Fort Wayne, where only the date changes.

My repo is github.com/Oluhle1/spotter-freight-rate."

### 0:15 - 0:50 - What I found in the data

"Three findings shaped everything else.

First, **the target is multiplicative**. Rates run from 57 dollars to 25,533 dollars with a median around 2,031.
On the log scale it is almost linear in log distance - roughly `rate = 2.06 * distance^0.87 * weight^0.09`,
with equipment multipliers of about 12% for Reefer and 8% for Flatbed. Residual spread is about 16% on the
log scale. So I model the log of the rate, not the rate.

Second, **the two market columns are weak individually**. `market_index` and `quote_signal` correlate with the
target at 0.03 and -0.04, and `quote_signal` is U-shaped. Their value is as a *daily* level: the per-load
readings are noisy, but averaging the ~160 loads on a day recovers a genuine shared time effect. I use those
same-day means as label-free features - no target is involved.

Third, **geography is second-order**. Correlation of rate with distance is 0.91. Removing pickup and delivery
effects from the residuals only shrinks the residual spread from 0.159 to 0.157. Distance dominates."

### 0:50 - 1:20 - Data quality problems and how I handled them

"There's real cleaning to do, and all of it is in `src/data.py`, applied identically to train and validation.

- **Negative weights**: 292 train rows and 145 validation rows have a negative weight. Physically impossible -
  the true value is the same digits with a flipped sign. I set them to missing and add a flag.
- **Missing values**: 300 train and 165 validation weights are missing, 374 and 249 `market_index` values.
  I keep them missing - LightGBM handles NaN natively - and flag them.
- **Capped weights**: `weight` is pinned at 47,500 in 1,191 rows, so it looks capped.
- **Rate outliers**: about 1.4% of labelled rows are 5x too high or 3x too low relative to their rate per mile,
  and they're spread evenly across months, distances and equipment. That pattern says label error, not signal.
  I drop those rows from *training* only - validation rows are never dropped or edited.
- **Eight cities appear only in the validation file** - Allentown, Charlotte, Chicago, Jackson, Knoxville,
  Laredo, Norfolk, San Diego, touching 1,447 rows. So I use no city-name features. Geography enters as
  lat/lon, geodesic miles and bearing."

### 1:20 - 1:45 - Model choice

"The final model is **LightGBM on the log target with L1 loss**, back-transformed to dollars with a
**Duan smearing factor estimated out-of-fold and shrunk by 0.5**.

Why: the law is multiplicative, so a log target turns a power law into something nearly linear, and it keeps the
skewed dollar distribution from dominating the loss. L1 targets the conditional median, which is what a
dollar-denominated MAE rewards, and it's robust to the label errors. Trees then pick up what the formula misses:
equipment-by-distance interactions, geography, day-of-week, and the non-linear part of `quote_signal`.

But the biggest single win was the **smearing step**, and it's worth explaining. `exp(mean(log rate))` is a
geometric mean, not an arithmetic one, so a log-scale fit predicts dollars that are systematically about 3% low.
The correction factor is estimated from the residuals of models that *never saw the row* - expanding-window
blocks inside the training window. That detail matters: the tree fits its own training rows far better than it
generalises, so the in-sample factor is 1.001 while the out-of-fold one is 1.03. On the headline fold this step
alone moves MAE from $108.90 to $92.37 and the mean signed error from -$80.90 to -$46.96.

I also tested a linear calibration layer on the out-of-fold residuals using the market level and a linear time
trend. It was no better than the smearing alone and worse on the held-out-cities split, so I left it out and kept
the model simple.

Two things worth noting about the trimming: it helps a lot - removing the outlier rows cuts MAE by about 40% -
and the validation set is never touched."

### 1:45 - 2:15 - Validation approach and results

"Because the prediction window is after the labelled period, a random split would leak the future. Every number
comes from time-based rolling-origin folds in `src/validate.py`.

Fold A: train Jan-Apr, test May-Jun. Fold B: train Jan-Jun, test Jul-Aug. Fold C - the headline fold -
train Jan-Aug, test Sep-Oct, because that test window sits right before the real prediction window.
And fold D holds out eight cities entirely, to check generalisation to the eight unseen validation cities.

On the headline fold: **MAE $92.37, MAPE 4.15%, median APE 1.34%, R-squared 0.830** for the final model.
For comparison on the same fold: $132.85 for a plain log-linear baseline and $229.10 for a naive rate-per-mile
baseline. The same ordering holds on all three time-based folds.

One honest caveat: on fold D, the held-out-cities split, the calibration is slightly *worse* than the uncalibrated
model - $90.56 against $76.23. That's expected and worth explaining: fold D is a random split, not a forecast into
the future, so there is no systematic low bias for the smearing to correct, and it over-corrects. The real task is
a forecast into November and December, which is what folds A to C measure.

Two more caveats: RMSE stays near $630 for every model because a handful of genuine outliers - a 25,000 dollar
rate on a 2,800-mile load - dominate it, so MAE and median APE describe typical performance better. And the
November-December window is outside the labelled period, so the model extrapolates in time."

### 2:15 - 2:30 - The code and the December chart

"Finally, the code walkthrough. `src/data.py` does the cleaning, `src/features.py` the feature engineering,
`src/models.py` the model and the trimming wrapper, `src/validate.py` the rolling folds, `src/predict.py` the
final fit and the two deliverables, and `src/report.py` builds this report.

For December, the chart file has no market columns, so for each day I predict the fixed load once per real
validation load of that date - borrowing only that day's two market signals - and average. No labels involved.

That's the weekly pattern in the chart, generated by the provided `score.py`.

Thanks for watching - my repo is linked on screen."

---

## Backup answers if asked

**Q: Why not just use a neural network?**
The residual spread on the log scale is around 16-24% and the structure is close to a smooth power law. A GBM
gets that in a few minutes with no tuning burden; a neural net would mainly add optimisation risk for the
accuracy I'd trade away. If the residual had non-obvious high-order interactions I'd revisit it.

**Q: How do you know the out-of-fold smearing factor is right?**
It comes from the residuals of models that never saw the row, and the exponent 0.5 was chosen on the
rolling-origin folds - not on the submission data. A full-strength factor over-corrects, because the
out-of-fold residual spread contains the model's own error as well as the irreducible noise. It's still the
part of the pipeline I'd be most careful about, and the report says so.

**Q: Why 12,000 rows dropped for December?**
The December chart file has no `market_index` or `quote_signal` columns, so the fixed load can't be scored the
same way as a validation load. I borrow the market readings from the validation loads of the same date and
average the resulting predictions, which uses only label-free inputs.

**Q: Why did the calibration hurt on the held-out-cities split?**
Because that split is random, not a forecast into the future. There's no systematic low bias for the smearing to
fix, so it over-corrects. The task I'm actually being scored on is a forecast into November and December, which
is exactly what the time-based folds measure.

**Q: Reproducibility?**
Seed 42 everywhere, `deterministic=True` and `force_row_wise=True` for LightGBM. Two runs produce
byte-identical deliverables.
