"""Fit the final model on ALL labelled data and write the deliverables. Run: python -m src.predict

Outputs (project root):
  validation_predictions.csv          load_id,predicted_rate (12,000 rows, template order)
  december_predictions.csv            december_chart_inputs.csv with predicted_rate filled
"""
import numpy as np
import pandas as pd

from .config import ROOT, TEMPLATE_CSV
from .data import load_train, load_valid, load_december, clean
from .features import add_features, FINAL
from .models import StackedLGBM


def final_model():
    """Final model: LightGBM on the log rate with the out-of-fold calibration from src/models.py.

    Configuration chosen on the rolling-origin folds in src/validate.py:
    L1 loss on the log target, label-error trimming at 0.9 log units, and the Duan smearing factor
    estimated out-of-fold and shrunk by 0.5.
    """
    return StackedLGBM(features=FINAL, objective="regression_l1", layer_cols=None,
                       smear_power=0.5, trim_threshold=0.9, name="FINAL")


def december_predictions(model, train_raw, valid_feat, dec):
    """The chart has one fixed load per day and no market_index / quote_signal columns.
    For each date we predict that fixed load once per real validation-file load of that date (borrowing only that
    day's market_index and quote_signal readings) and average. No labels involved."""
    loc = train_raw.drop_duplicates("pickup").set_index("pickup")[["pickup_lat", "pickup_lon"]]
    loc_d = train_raw.drop_duplicates("delivery").set_index("delivery")[["delivery_lat", "delivery_lon"]]
    out = []
    for _, r in dec.iterrows():
        day = valid_feat[valid_feat.date == r["date"]]
        fixed = pd.DataFrame({
            "pickup": r.pickup, "delivery": r.delivery, "distance": float(r.distance), "equipment": r.equipment,
            "weight": float(r.weight), "date": r["date"],
            "pickup_lat": loc.loc[r.pickup, "pickup_lat"], "pickup_lon": loc.loc[r.pickup, "pickup_lon"],
            "delivery_lat": loc_d.loc[r.delivery, "delivery_lat"], "delivery_lon": loc_d.loc[r.delivery, "delivery_lon"],
            "market_index": day["market_index"].values, "quote_signal": day["quote_signal"].values,
        })
        fixed = add_features(clean(fixed))
        # day_* columns of the borrowed rows equal the real day's averages (taken from validation.csv)
        fixed["day_market_index"] = day["day_market_index"].iloc[0]
        fixed["day_quote_signal"] = day["day_quote_signal"].iloc[0]
        out.append(float(np.exp(np.log(model.predict(fixed)).mean())))
    return out


def main():
    train_raw = load_train()
    train = add_features(clean(train_raw))
    valid = add_features(clean(load_valid()))
    model = final_model().fit(train)
    print(f"trained on {len(train) - model.n_dropped} of {len(train)} labelled rows "
          f"({model.n_dropped} outlier rows dropped); out-of-fold smearing factor {model.smear:.4f}")

    template = pd.read_csv(TEMPLATE_CSV)
    pred = pd.Series(model.predict(valid), index=valid["load_id"])
    template["predicted_rate"] = template["load_id"].map(pred).round(2)
    assert template["predicted_rate"].notna().all() and len(template) == 12_000
    template.to_csv(ROOT / "validation_predictions.csv", index=False)

    dec = load_december()
    dec["predicted_rate"] = np.round(december_predictions(model, train_raw, valid, dec), 2)
    dec["date"] = dec["date"].dt.strftime("%Y-%m-%d")
    dec.to_csv(ROOT / "december_predictions.csv", index=False)
    print(dec[["date", "predicted_rate"]].describe())


if __name__ == "__main__":
    main()
