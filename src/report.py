"""Build the submission report. Run: python -m src.report

Writes:
  reports/report.md                 readable markdown version of the report
  reports/assessment_report.pdf     the PDF that is submitted (HTML -> headless Chromium print)

The PDF embeds:
  - the December chart produced by the provided score.py (scorer_results/candidate_december.png)
  - the validation table from outputs/validation_results.csv
"""
import base64
import html
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from .config import OUT, REPORTS, ROOT

CHART = ROOT / "scorer_results" / "candidate_december.png"
CHROME_CANDIDATES = [
    "/home/oluhle/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome",
    shutil.which("chromium") or "",
    shutil.which("google-chrome") or "",
]

FIGURES = {
    "eda_overview": "outputs/eda/eda_overview.png",
    "validation_by_split": "outputs/eda/validation_by_split.png",
}


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def figure(path: Path, alt: str) -> str:
    if not path.is_file():
        return f"<p><em>(missing figure: {path.name})</em></p>"
    return f'<img src="data:image/png;base64,{b64(path)}" alt="{html.escape(alt)}">'


def validation_table() -> str:
    path = OUT / "validation_results.csv"
    if not path.is_file():
        return "<p><em>(run <code>python -m src.validate</code> first)</em></p>"
    res = pd.read_csv(path)
    cols = ["split", "model", "n_train", "n_test", "MAE", "RMSE", "MAPE_%", "MedAPE_%", "R2", "bias"]
    res = res[cols].copy()
    for c in ["MAE", "RMSE", "bias"]:
        res[c] = res[c].round(2)
    for c in ["MAPE_%", "MedAPE_%"]:
        res[c] = res[c].round(3)
    res["R2"] = res["R2"].round(4)
    head = "".join(f"<th>{c}</th>" for c in cols)
    rows = []
    for _, r in res.iterrows():
        cells = "".join(f"<td>{r[c]}</td>" for c in cols)
        rows.append(f"<tr>{cells}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def build_html() -> str:
    chart = figure(CHART, "December 2025 predicted load rate")
    eda = figure(ROOT / FIGURES["eda_overview"], "EDA overview")
    vfig = figure(ROOT / FIGURES["validation_by_split"], "Validation metrics by split")
    rows = pd.read_csv(OUT / "validation_results.csv") if (OUT / "validation_results.csv").is_file() else pd.DataFrame()
    fold_c = rows[rows.split.str.startswith("C_")] if len(rows) else rows
    final = fold_c[fold_c.model.str.contains("FINAL")] if len(fold_c) else rows
    headline = ""
    if len(final):
        r = final.iloc[0]
        headline = (
            f"MAE <strong>${r['MAE']:.2f}</strong>, RMSE <strong>${r['RMSE']:.2f}</strong>, "
            f"MAPE <strong>{r['MAPE_%']:.2f}%</strong>, median APE <strong>{r['MedAPE_%']:.2f}%</strong>, "
            f"R&sup2; <strong>{r['R2']:.4f}</strong>"
        )
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Freight rate prediction - ML Engineer assessment</title>
<style>
  @page {{ size: A4; margin: 16mm 14mm; }}
  body {{ font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; color:#1b2b2f;
          font-size: 10.5pt; line-height: 1.5; max-width: 100%; }}
  h1 {{ font-size: 19pt; margin:0 0 2mm 0; color:#064A56; }}
  h2 {{ font-size: 13pt; color:#064A56; border-bottom:1px solid #D9E2E4; padding-bottom:1.5mm; margin:7mm 0 3mm 0; }}
  h3 {{ font-size: 11pt; color:#17505c; margin:5mm 0 1.5mm 0; }}
  p, li {{ font-size: 10pt; }}
  code {{ background:#f2f6f7; padding:0.6mm 1.2mm; border-radius:2px; font-size:9pt; }}
  pre {{ background:#f2f6f7; padding:2.5mm; border-radius:3px; font-size:8.6pt; overflow:hidden; }}
  table {{ border-collapse: collapse; width:100%; font-size:8.2pt; margin:2mm 0 4mm 0; }}
  th, td {{ border:1px solid #D9E2E4; padding:1.1mm 1.4mm; text-align:right; }}
  th {{ background:#eef4f5; text-align:center; color:#064A56; }}
  td:nth-child(1), td:nth-child(2) {{ text-align:left; }}
  img {{ max-width:100%; border:1px solid #D9E2E4; margin:2mm 0; }}
  .sub {{ color:#455A60; font-size:9.5pt; margin-bottom:4mm; }}
  .kpi {{ background:#f4f9fa; border-left:3px solid #064A56; padding:3mm 4mm; margin:3mm 0; font-size:10pt; }}
  .pagebreak {{ page-break-before: always; }}
</style></head><body>

<h1>Freight rate prediction - Spotter Labs ML Engineer assessment</h1>
<p class="sub">Oluhle &middot; GitHub: Oluhle1/spotter-freight-rate &middot; generated {date.today().isoformat()}</p>

<div class="kpi"><strong>Headline holdout result</strong> (train Jan-Aug 2025, test Sep-Oct 2025, the split that
mimics forecasting the Nov-Dec submission period): {headline}<br>
<em>These are my own out-of-time numbers. Spotter computes the official metric after submission.</em></div>

<h2>1. Task</h2>
<p>Predict <code>posted_rate</code> (the dollar rate a carrier quotes for a load) for 12,000 loads.
48,000 labelled loads cover 2025-01-01 to 2025-10-31; the 12,000 loads to predict are
2025-11-01 to 2025-12-31, i.e. strictly <em>after</em> the labelled period. A second deliverable is a
one-load-per-day December forecast (Lexington &rarr; Fort Wayne, 360 miles, Dry Van, 32,000 lb) with only
the date changing.</p>

<h2>2. Data exploration</h2>
{eda}
<p>Key findings (full list in <code>reports/eda_findings.md</code>, numbers in <code>outputs/eda_output.txt</code>):</p>
<ul>
  <li><strong>The target is multiplicative, not additive.</strong> <code>posted_rate</code> ranges from
      $57 to $25,533 with a median of $2,031. On the log scale it is close to linear in log distance:
      <code>rate &asymp; 2.06 &middot; distance<sup>0.87</sup> &middot; weight<sup>0.09</sup></code>
      with equipment multipliers (Reefer +12%, Flatbed +8% vs Dry Van) and residual spread of about
      &plusmn;16% on the log scale. Everything downstream (target transform, loss, back-transform) follows
      from this shape.</li>
  <li><strong>Distance dominates; geography adds a little.</strong> Pearson correlation of rate with distance
      is 0.91, and removing pickup/delivery main effects from the residuals only shrinks residual spread from
      0.159 to 0.157 log units; removing full route effects takes it to 0.150. Geography is real but second-order.</li>
  <li><strong>The two market columns are weak and partly misleading.</strong> <code>market_index</code> and
      <code>quote_signal</code> correlate with the raw target at only 0.03 and -0.04, and
      <code>quote_signal</code> has a U-shaped relation with rate per mile. Their real value is as a
      <em>daily market level</em>: the per-load readings are noisy, but the same-day mean over ~160 loads
      recovers a genuine shared time effect (see &sect;4).</li>
  <li><strong>Data-quality problems</strong> (all handled in <code>src/data.py</code>, identical for train and
      validation): 292 train and 145 validation rows have a <strong>negative weight</strong> (physically
      impossible - the true value was a digit-signed corruption), 300/165 rows have a missing weight,
      374/249 rows a missing <code>market_index</code>, and <code>weight</code> is capped at 47,500 lb in
      1,191 rows. About 1.4% of labelled rows are rate outliers (rate per mile above 5 or below 1),
      spread evenly over months, distances and equipment - they look like label errors rather than signal.</li>
  <li><strong>Eight cities never appear in the labelled data</strong> (Allentown, Charlotte, Chicago, Jackson,
      Knoxville, Laredo, Norfolk, San Diego; 1,447 validation rows touch them). City <em>names</em> therefore
      cannot be features - geography enters as latitude/longitude, geodesic miles and bearing instead.</li>
</ul>

<h2>3. Validation strategy</h2>
<p>Because the prediction period is entirely <em>after</em> the labelled period, a random split would leak
the future and flatter the model. Every number in this report comes from <strong>time-based rolling-origin
folds</strong> (<code>src/validate.py</code>):</p>
<table><thead><tr><th>Fold</th><th>Train</th><th>Test</th><th>Why</th></tr></thead><tbody>
<tr><td>A</td><td>Jan-Apr</td><td>May-Jun</td><td>early season, 4 months of history</td></tr>
<tr><td>B</td><td>Jan-Jun</td><td>Jul-Aug</td><td>mid season</td></tr>
<tr><td>C</td><td>Jan-Aug</td><td>Sep-Oct</td><td><strong>headline fold</strong> - mirrors forecasting Nov-Dec</td></tr>
<tr><td>D</td><td colspan="2">8 held-out cities</td><td>generalisation check for the 8 unseen validation cities</td></tr>
</tbody></table>
<p>Fold C is the headline because its test window (Sep-Oct) sits immediately before the real prediction
window (Nov-Dec) and is trained on the same eight months of history. Fold D holds out every load touching
eight randomly chosen cities, so those cities are unknown to the model, exactly like the eight validation-only
cities. No scaler, encoder or feature is fitted on test rows; the trimming rule and the model are fitted on
training rows only.</p>

<h2>4. Model</h2>
<p>Final model: <strong>LightGBM on the log target</strong> with L1 loss, fitted on log-space features and
back-transformed to dollars with a <strong>Duan smearing factor estimated out-of-fold and shrunk by
0.5</strong>.</p>
<pre>log(posted_rate) = f(distance, weight, equipment, geography, market signals)
predicted_rate   = exp(f(x)) * smear^0.5</pre>
<ul>
  <li><strong>Why a log target and log features.</strong> The relationship is multiplicative, so modelling
      <code>log(rate)</code> turns a power law into something close to linear. The target is right-skewed
      (max $25.5k vs median $2.0k), so a log target is the right way to predict dollars.</li>
  <li><strong>Why L1 on the log scale.</strong> L1 targets the conditional median, which is what a
      dollar-denominated MAE rewards, and it keeps the fit stable in the presence of the ~1.4% label
      errors. On all three time-based folds L1 scored better than Huber and L2 - on the headline fold
      $109.75 (L1, trimmed) against $138.75 (Huber, trimmed) and $135.91 (L2, untrimmed), all before
      the smearing step.</li>
  <li><strong>Why trees for a smooth law.</strong> Trees capture the interactions the formula misses
      (equipment x distance, geography x distance, day-of-week, the non-linear parts of
      <code>quote_signal</code>) while leaving the extrapolation behaviour explicit.</li>
  <li><strong>Why the smearing factor is the biggest single win.</strong> <code>exp(mean(log rate))</code>
      is a geometric mean, not an arithmetic one, so a log-scale fit predicts dollars that are systematically
      too low - about 3% here. The correction factor is estimated from the residuals of models that
      <em>never saw the row</em> (expanding-window blocks inside the training window), because the tree
      fits its own training rows far better than it generalises: the in-sample factor is 1.001, the
      out-of-fold one is 1.03. The exponent 0.5 was chosen on the rolling-origin folds - a full factor
      over-corrects, since the out-of-fold residual spread contains the model's own error as well as the
      irreducible noise. On the headline fold this step alone moves MAE from $108.90 to $92.37 and the mean
      signed error from -$80.90 to -$47.00.</li>
  <li><strong>Features</strong> (<code>src/features.py</code>): log distance, geodesic distance from
      lat/lon, their ratio (catches inflated distances), log weight and a "weight was bad" flag, equipment,
      pickup/delivery lat/lon, bearing, east-west and north-south span, day-of-week, weekend flag, day of
      month, the two market signals with missingness flags, and the label-free same-day means of the market
      signals.</li>
  <li><strong>Time is explicit, not a calendar column.</strong> Month and day-of-year are deliberately
      excluded: the labelled data stops on 31 October, so a tree could never have seen November or December
      and would saturate. Drift is captured instead through the same-day market level, which is known for
      the prediction period because it is supplied in validation.csv.</li>
  <li><strong>Label-error trimming.</strong> Training rows whose log-rate is more than 0.9 log units away
      from a simple log-linear fit are dropped (about 1.4% of rows). They are spread evenly across time,
      distance and equipment, which is what label noise looks like; keeping them costs about 40% more MAE.
      Validation rows are never dropped or edited.</li>
  <li><strong>Rejected alternatives, tested on the same folds:</strong> a linear calibration layer on the
      out-of-fold residuals using the market level and a linear time trend (average MAE $97.73 over the three
      time-based folds against $97.08 for the smearing alone, and clearly worse on the held-out-cities split),
      a full-strength smearing factor (over-corrects: average MAE $103.61), Huber loss and L2 loss, and raw
      instead of log weight.</li>
</ul>

<h3>Validation results (own holdout numbers)</h3>
{vfig}
{validation_table()}
<p><code>MAE</code> is the mean absolute error in dollars, <code>MAPE</code> the mean absolute percentage
error, <code>MedAPE</code> the median absolute percentage error (robust to the rate outliers),
<code>bias</code> the mean signed error in dollars.</p>

<h2>5. December chart</h2>
<p>The chart file fixes every input except the date and carries no <code>market_index</code> or
<code>quote_signal</code> columns, so for each day the fixed load is predicted once per real validation load
of that date - borrowing only that day's two market signals - and the predictions are averaged. The weekly
pattern is the day-of-week effect recovered from the market level; no labels are involved.</p>
{chart}
<p class="sub">Chart produced by the provided <code>score.py</code> from <code>december_predictions.csv</code>.</p>

<h2>6. How to reproduce</h2>
<pre>python3 -m venv .venv &amp;&amp; source .venv/bin/activate
pip install -r requirements.txt
cp the four assessment CSVs into data/ (names in data/README.md)
python -m src.eda
python -m src.validate
python -m src.predict
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
python -m src.report
python -m tests.test_pipeline</pre>
<p>Seed is fixed at 42; two runs produce byte-identical deliverables.</p>

<h2>7. Honest limitations</h2>
<ul>
  <li>RMSE stays around $630 on every model because a small number of labelled rows carry genuine rate
      outliers (a $25k rate on a 2,800-mile Dry Van). MAE and median APE are the metrics that describe
      typical performance; RMSE is dominated by that tail and is reported for completeness.</li>
  <li>The November-December window is outside the labelled period, so the model extrapolates in time. It does
      not extrapolate a fitted time trend - month and day-of-year columns are excluded on purpose, because a
      tree could never have seen them. What carries the drift instead is the same-day market level, which is
      supplied for the prediction period in validation.csv, plus the calibration factor, which was validated
      on folds whose test window sits two months after the training window. This is still the least certain
      part of the pipeline.</li>
  <li>On the held-out-cities split (fold D) the calibration is slightly <em>worse</em> than the uncalibrated
      model: $90.56 against $76.23. That is expected and is why it is reported: fold D is a random split, not a
      forecast into the future, so there is no systematic low bias for the smearing to correct and it
      over-corrects. The submitted task is a forecast into November and December, which is what folds A to C
      measure.</li>
  <li>Trimming assumes the extreme rows are label errors rather than a real premium segment. That assumption
      is supported by how evenly those rows are spread, but if they were genuine, the trimmed model would
      under-predict that tail.</li>
</ul>
</body></html>"""


def to_pdf(html_path: Path, pdf_path: Path) -> bool:
    for cand in CHROME_CANDIDATES:
        if cand and Path(cand).is_file():
            subprocess.run(
                [cand, "--headless", "--disable-gpu", "--no-sandbox", "--print-to-pdf-no-header",
                 f"--print-to-pdf={pdf_path}", html_path.as_uri()],
                check=False, capture_output=True, timeout=120,
            )
            if pdf_path.is_file():
                return True
    return False


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    html_path = REPORTS / "report.html"
    html_path.write_text(build_html(), encoding="utf-8")
    ok = to_pdf(html_path, REPORTS / "assessment_report.pdf")
    print(f"wrote {html_path}")
    print(f"wrote {REPORTS / 'assessment_report.pdf'}" if ok else "PDF rendering skipped (no Chromium found)")


if __name__ == "__main__":
    main()
