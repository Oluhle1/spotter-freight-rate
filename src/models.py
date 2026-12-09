"""Baselines and the gradient-boosted model, all behind a fit/predict interface."""
import numpy as np
import lightgbm as lgb
from sklearn.linear_model import LinearRegression

from .config import SEED, TARGET
from .features import BASE


class MedianRatePerMile:
    """Baseline 1: distance x median (rate per mile) for the equipment type."""
    name = "baseline_median_rate_per_mile"

    def fit(self, df):
        rpm = df[TARGET] / df["distance"]
        self.m = rpm.groupby(df["equipment"]).median().to_dict()
        return self

    def predict(self, df):
        return df["distance"].values * df["equipment"].map(self.m).values


class LogLinear:
    """Baseline 2: log(rate) ~ log(distance) + equipment, ordinary least squares."""
    name = "baseline_loglinear"

    def _x(self, df):
        return np.column_stack([df["log_distance"], df["equip_code"] == 1, df["equip_code"] == 2]).astype(float)

    def fit(self, df):
        self.lr = LinearRegression().fit(self._x(df), np.log(df[TARGET]))
        resid = np.log(df[TARGET]) - self.lr.predict(self._x(df))
        self.smear = float(np.mean(np.exp(resid)))  # Duan smearing so the back-transform is not biased low
        return self

    def predict(self, df):
        return np.exp(self.lr.predict(self._x(df))) * self.smear


class LGBM:
    """Gradient boosting on log(rate). 'objective' lets us compare L2 vs Huber on the log scale."""

    def __init__(self, features=None, objective="huber", n_estimators=1200, learning_rate=0.03,
                 num_leaves=31, min_child_samples=40, name=None, **kw):
        self.features = features or BASE
        self.params = dict(objective=objective, n_estimators=n_estimators, learning_rate=learning_rate,
                           num_leaves=num_leaves, min_child_samples=min_child_samples, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED,
                           n_jobs=4, verbose=-1, deterministic=True, force_row_wise=True, **kw)
        self.name = name or f"lgbm_{objective}"

    def fit(self, df):
        self.m = lgb.LGBMRegressor(**self.params).fit(df[self.features], np.log(df[TARGET]))
        return self

    def predict(self, df):
        return np.exp(self.m.predict(df[self.features]))


class TrimmedFit:
    """Wraps a model: drops training rows whose log-rate is far from a simple log-linear fit, then fits.

    About 1.4% of labelled loads have a rate per mile above 5 or below 1 (about 3.7x too high / 3.4x too low),
    spread evenly over time, distance and equipment, so they look like label errors, not signal.
    Validation rows are never dropped.
    """

    def __init__(self, model, thr=0.8, name=None):
        self.model, self.thr = model, thr
        self.name = name or model.name + "_trimmed"
        self.n_dropped = 0

    def fit(self, df):
        ll = LogLinear().fit(df)
        resid = np.abs(np.log(df[TARGET]) - np.log(ll.predict(df)))
        keep = resid < self.thr
        self.n_dropped = int((~keep).sum())
        self.model.fit(df[keep])
        return self

    def predict(self, df):
        return self.model.predict(df)
