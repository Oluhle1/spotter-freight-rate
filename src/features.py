"""Feature engineering. Uses geography as numbers (lat/lon, geodesic miles, bearing), never city names,
because 8 cities in the validation file never appear in the labelled data."""
import numpy as np
import pandas as pd

from .data import haversine_miles

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]

BASE = [
    "distance", "log_distance", "geodesic", "distance_ratio", "weight", "log_weight", "weight_was_bad",
    "market_index", "market_index_missing", "quote_signal", "equip_code",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "bearing", "ew_span", "ns_span",
]
DAY = ["day_market_index", "day_quote_signal"]
FINAL = BASE + DAY
CALENDAR = ["dow", "is_weekend", "day_of_month"]
# month / day-of-year are deliberately excluded by default: the labelled data stops at 31 Oct but the
# predictions are for Nov and Dec, so trees cannot learn those months from a calendar column.

# Columns for the linear calibration layer that sits on top of the tree model (see src/models.py).
# day_index is a plain day counter, so it can be extrapolated linearly into Nov-Dec where a
# month-of-year column cannot be extrapolated at all.
EPOCH = pd.Timestamp("2025-01-01")
LAYER = ["log_market_index", "log_quote_signal", "day_index"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["equip_code"] = df["equipment"].map({e: i for i, e in enumerate(EQUIPMENT)}).astype(int)
    df["log_distance"] = np.log(df["distance"])
    # The rate law is multiplicative: rate ~ distance^a * weight^b. On the log scale that is linear in
    # log(weight), so a tree needs log_weight to split on it (raw weight is a step function of a power law).
    df["log_weight"] = np.log(df["weight"].where(df["weight"] > 0))
    df["geodesic"] = haversine_miles(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)
    df["distance_ratio"] = df["distance"] / df["geodesic"].clip(lower=1)
    dlon = np.radians(df.delivery_lon - df.pickup_lon)
    la1, la2 = np.radians(df.pickup_lat), np.radians(df.delivery_lat)
    df["bearing"] = np.degrees(np.arctan2(np.sin(dlon) * np.cos(la2),
                                          np.cos(la1) * np.sin(la2) - np.sin(la1) * np.cos(la2) * np.cos(dlon)))
    df["ew_span"] = df.delivery_lon - df.pickup_lon
    df["ns_span"] = df.delivery_lat - df.pickup_lat
    df["dow"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["day_of_month"] = df["date"].dt.day
    # Columns for the calibration layer (see src/models.py). day_index is a plain day counter, so the
    # layer can extrapolate a trend into Nov-Dec where a month-of-year column could not.
    df["log_market_index"] = np.log(df["market_index"].where(df["market_index"] > 0))
    df["log_quote_signal"] = np.log(df["quote_signal"].where(df["quote_signal"] > 0))
    df["day_index"] = (df["date"] - EPOCH).dt.days
    # Label-free same-day averages of the two market signals. The per-load signals are noisy readings of a
    # shared daily market level; averaging ~160 loads per day recovers that level (no target is used).
    for c in ("market_index", "quote_signal"):
        df["day_" + c] = df.groupby("date")[c].transform("mean")
    return df
