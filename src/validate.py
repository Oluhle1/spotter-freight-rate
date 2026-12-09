"""Validation experiments. Run: python -m src.validate

Split design (matches the brief: validation.csv is the FUTURE, Nov-Dec 2025, labelled data ends 31 Oct):
  time-based rolling-origin folds, never random splits.
    fold A: train Jan-Apr -> test May-Jun
    fold B: train Jan-Jun -> test Jul-Aug
    fold C: train Jan-Aug -> test Sep-Oct   (closest to the real task, headline fold)
  plus a 'new cities' check: hold out 8 cities (any load touching them) to mimic the 8 unseen cities in validation.csv.
"""
import json
import numpy as np
import pandas as pd

from .config import OUT, TARGET
from .data import load_train, clean
from .features import add_features, BASE, CALENDAR, FINAL, LAYER
from .metrics import report
from .models import LGBM, LogLinear, MedianRatePerMile, StackedLGBM, TrimmedFit

FOLDS = {
    "A_train_JanApr_test_MayJun": (("2025-01-01", "2025-04-30"), ("2025-05-01", "2025-06-30")),
    "B_train_JanJun_test_JulAug": (("2025-01-01", "2025-06-30"), ("2025-07-01", "2025-08-31")),
    "C_train_JanAug_test_SepOct": (("2025-01-01", "2025-08-31"), ("2025-09-01", "2025-10-31")),
}


def candidates():
    return [
        MedianRatePerMile(),
        LogLinear(),
        LGBM(objective="regression", name="lgbm_l2_log"),
        LGBM(objective="huber", name="lgbm_huber_log"),
        TrimmedFit(LGBM(objective="huber", name="lgbm_huber_log"), name="lgbm_huber_log+trim"),
        TrimmedFit(LGBM(objective="regression_l1", features=FINAL, name="lgbm_l1_log"),
                   name="lgbm_l1_log+trim+day_signals"),
        # Final model: tree + out-of-fold calibration.
        StackedLGBM(features=FINAL, objective="regression_l1", layer_cols=None, smear_power=0.5,
                    trim_threshold=0.9, name="stacked_lgbm_l1+oof_smear (FINAL)"),
        StackedLGBM(features=FINAL, objective="regression_l1", layer_cols=LAYER, smear_power=0.5,
                    trim_threshold=0.9, name="stacked_lgbm_l1+oof_smear+market_layer"),
    ]


def span(df, a, b):
    return df[(df.date >= a) & (df.date <= b)]


def main():
    df = add_features(clean(load_train()))
    rows = []
    for fold, (tr, te) in FOLDS.items():
        a, b = span(df, *tr), span(df, *te)
        for m in candidates():
            r = report(b[TARGET], m.fit(a).predict(b))
            rows.append({"split": fold, "model": m.name, "n_train": len(a), "n_test": len(b), **r})

    # new-city generalisation: hold out 8 cities (fixed, seeded choice), train only on loads touching none of them
    rng = np.random.default_rng(42)
    cities = sorted(set(df.pickup) | set(df.delivery))
    held = set(rng.choice(cities, 8, replace=False))
    touch = df.pickup.isin(held) | df.delivery.isin(held)
    a, b = df[~touch], df[touch]
    for m in candidates():
        r = report(b[TARGET], m.fit(a).predict(b))
        rows.append({"split": f"D_unseen_cities({','.join(sorted(held))})", "model": m.name,
                     "n_train": len(a), "n_test": len(b), **r})
    res = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    res.to_csv(OUT / "validation_results.csv", index=False)
    pd.set_option("display.width", 220)
    print(res.round(3).to_string(index=False))
    (OUT / "validation_results.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
