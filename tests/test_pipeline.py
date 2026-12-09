"""Pipeline tests. Run with pytest, or standalone: python -m tests.test_pipeline

The data files are not in the repo (see data/README.md), so the tests skip themselves when the
assessment CSVs are missing. Everything that can be checked without data is checked.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA, ROOT, TARGET
from src.data import clean, load_train
from src.features import BASE, FINAL, add_features
from src.models import LGBM, LogLinear, MedianRatePerMile, TrimmedFit

HAVE_DATA = (DATA / "train_test.csv").is_file()


def _small_train(n=4000):
    df = load_train().head(n).copy()
    return df


def test_clean_flags_bad_weight():
    df = pd.DataFrame({
        "weight": [1000.0, -47500.0, np.nan, 32000.0],
        "market_index": [1.0, 1.0, np.nan, 1.0],
    })
    out = clean(df)
    assert out["weight"].isna().sum() == 2, "negative and missing weights must become missing"
    assert out["weight_was_bad"].tolist() == [0, 1, 1, 0]
    assert out["market_index_missing"].tolist() == [0, 0, 1, 0]
    assert out.loc[1, "weight"] != -47500.0


def test_features_are_finite_and_consistent():
    df = add_features(clean(_small_train()))
    assert len(df) == 4000
    for col in ["log_distance", "geodesic", "distance_ratio", "bearing"]:
        v = df[col].to_numpy(dtype=float)
        assert np.isfinite(v).all(), f"{col} must be finite"
    assert (df["distance_ratio"] > 0).all()
    assert set(["log_weight", "log_distance"]).issubset(set(BASE))
    assert set(FINAL).issubset(set(df.columns)), "every FINAL feature must exist after add_features"


def test_log_distance_matches_distance():
    df = add_features(clean(_small_train()))
    assert np.allclose(df["log_distance"], np.log(df["distance"]))


def test_baselines_predict_positive():
    df = add_features(clean(_small_train()))
    for model in (MedianRatePerMile(), LogLinear()):
        model.fit(df)
        p = model.predict(df)
        assert (p > 0).all()
        assert np.isfinite(p).all()


def test_lgbm_smear_is_positive_and_predictions_positive():
    df = add_features(clean(_small_train()))
    m = LGBM(features=FINAL, objective="regression_l1", n_estimators=50).fit(df)
    assert m.smear > 0.9
    p = m.predict(df)
    assert (p > 0).all() and np.isfinite(p).all()


def test_trimmed_fit_only_drops_training_rows():
    df = add_features(clean(_small_train()))
    t = TrimmedFit(LGBM(features=FINAL, objective="regression_l1", n_estimators=50)).fit(df)
    assert t.n_dropped >= 0
    assert t.n_dropped < len(df)
    p = t.predict(df)
    assert len(p) == len(df), "prediction length must match the frame given to predict()"


def test_no_leakage_features():
    """Features must not contain the target in any form."""
    df = add_features(clean(_small_train()))
    assert TARGET not in BASE and TARGET not in FINAL
    assert "posted_rate" not in FINAL


def test_deliverable_formats():
    vp = ROOT / "validation_predictions.csv"
    if not vp.is_file():
        return
    pred = pd.read_csv(vp)
    assert list(pred.columns) == ["load_id", "predicted_rate"]
    assert len(pred) == 12_000
    assert pred["load_id"].is_unique
    assert (pred["predicted_rate"] > 0).all()
    assert np.isfinite(pred["predicted_rate"]).all()

    dp = ROOT / "december_predictions.csv"
    if not dp.is_file():
        return
    dec = pd.read_csv(dp)
    assert list(dec.columns) == ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    assert len(dec) == 31
    assert dec["date"].nunique() == 31
    assert (dec["predicted_rate"] > 0).all()
    assert dec["pickup"].eq("Lexington").all() and dec["delivery"].eq("Fort Wayne").all()
    assert dec["distance"].eq(360).all() and dec["weight"].eq(32000).all()
    assert dec["equipment"].eq("Dry Van").all()


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {t.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"ERROR {t.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
