"""Loading and cleaning. Every cleaning rule here is applied identically to train and validation."""
import numpy as np
import pandas as pd

from .config import TRAIN_CSV, VALID_CSV, DECEMBER_CSV

EARTH_MILES = 3958.8


def haversine_miles(lat1, lon1, lat2, lon2):
    a, b, c, d = map(np.radians, (lat1, lon1, lat2, lon2))
    x = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return EARTH_MILES * 2 * np.arcsin(np.sqrt(x))


def load_train() -> pd.DataFrame:
    return pd.read_csv(TRAIN_CSV, parse_dates=["date"])


def load_valid() -> pd.DataFrame:
    return pd.read_csv(VALID_CSV, parse_dates=["date"])


def load_december() -> pd.DataFrame:
    return pd.read_csv(DECEMBER_CSV, parse_dates=["date"])


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Data-quality handling (see reports/eda_findings.md).

    - negative weight is physically impossible: set to NaN and flag it
    - missing weight / market_index stay NaN (LightGBM handles NaN natively); flags added
    - no rows are dropped from validation. Training outliers are handled by the loss, not by deleting rows.
    """
    df = df.copy()
    df["weight_was_bad"] = ((df["weight"] < 0) | df["weight"].isna()).astype(int)
    df.loc[df["weight"] < 0, "weight"] = np.nan
    df["market_index_missing"] = df["market_index"].isna().astype(int)
    return df
