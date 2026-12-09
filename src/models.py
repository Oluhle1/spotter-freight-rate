"""Baselines and the gradient-boosted model, all behind a fit/predict interface."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LinearRegression

from .config import SEED, TARGET
from .features import BASE, FINAL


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
    """Gradient boosting on log(rate). 'objective' lets us compare L2 vs Huber vs L1 on the log scale.

    The back-transform uses the Duan smearing factor: exp(mean(log rate)) is the geometric mean, which sits
    below the arithmetic mean by about exp(sigma^2 / 2) (~1.3% here). Without it every prediction is biased
    low; with it the dollar-scale expectation is unbiased.
    """

    def __init__(self, features=None, objective="huber", n_estimators=1200, learning_rate=0.03,
                 num_leaves=31, min_child_samples=40, name=None, smear=True, **kw):
        self.features = features or BASE
        self.params = dict(objective=objective, n_estimators=n_estimators, learning_rate=learning_rate,
                           num_leaves=num_leaves, min_child_samples=min_child_samples, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED,
                           n_jobs=4, verbose=-1, deterministic=True, force_row_wise=True, **kw)
        self.name = name or f"lgbm_{objective}"
        self.smear_enabled = smear
        self.smear = 1.0

    def fit(self, df):
        self.m = lgb.LGBMRegressor(**self.params).fit(df[self.features], np.log(df[TARGET]))
        if self.smear_enabled:
            resid = np.log(df[TARGET]) - self.m.predict(df[self.features])
            self.smear = float(np.mean(np.exp(resid)))
        return self

    def predict(self, df):
        p = np.exp(self.m.predict(df[self.features]))
        return p * self.smear if self.smear_enabled else p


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


class StackedLGBM:
    """Final model: LightGBM on the log rate, plus an out-of-fold calibration layer.

    The tree model alone systematically under-predicts dollars, because exp(mean log rate) is a geometric
    mean, not an arithmetic one. Two corrections sit on top of it, and both are estimated from
    out-of-fold residuals only - expanding-window blocks inside the training window, so every residual
    comes from a model that never saw that row:

    1. a linear layer on the log-residuals. It recovers the shared daily market level
       (log_market_index, log_quote_signal) and the time trend (day_index), neither of which a tree can
       extrapolate past the end of the labelled period;
    2. the Duan smearing factor exp(mean(residual)), which converts the log-scale fit back into a
       dollar-scale expectation.

    Why out-of-fold and not in-sample: the tree fits its own training rows far better than it generalises
    (in-sample residual spread 0.03 vs 0.24 log units), so a correction derived from in-sample residuals
    is badly optimistic - the in-sample smearing factor is 1.001, the out-of-fold one is about 1.03.
    """

    def __init__(self, features=None, objective="regression_l1", layer_cols=None, n_blocks=5,
                 trim_threshold=0.9, smear_power=0.5, name=None, **lgb_kw):
        self.features = features or FINAL
        self.objective = objective
        self.layer_cols = list(layer_cols) if layer_cols else []
        self.n_blocks = n_blocks
        self.trim_threshold = trim_threshold
        self.smear_power = smear_power
        self.lgb_kw = lgb_kw
        self.name = name or f"stacked_lgbm_{objective}"
        self.layer_coef = None
        self.smear = 1.0
        self.n_dropped = 0

    # --- internals -------------------------------------------------------------------
    def _trim_mask(self, df):
        """Training rows whose log-rate is far from a simple log-linear fit look like label errors."""
        ll = LogLinear().fit(df)
        resid = np.abs(np.log(df[TARGET]) - np.log(ll.predict(df)))
        return resid < self.trim_threshold

    def _fit_base(self, df, trim=True):
        keep = self._trim_mask(df) if trim else np.ones(len(df), dtype=bool)
        base = LGBM(features=self.features, objective=self.objective, smear=False, **self.lgb_kw)
        base.fit(df.loc[keep])
        return base, keep

    def _design(self, df):
        if not self.layer_cols:
            return None
        x = df[self.layer_cols].to_numpy(dtype=float)
        x = np.c_[np.ones(len(df)), x]
        bad = ~np.isfinite(x).all(axis=1)
        if bad.any():
            x[bad] = np.nanmedian(x, axis=0)
        return x

    def _oof_residuals(self, df):
        """Log-residuals of models that never saw the row: expanding-window blocks over time.

        The residual is kept as a Series indexed like df so that frames with non-contiguous indices
        (for example the held-out-cities split) are aligned by label, not by position.
        """
        dates = np.sort(df["date"].unique())
        blocks = np.array_split(dates, self.n_blocks)
        resid = pd.Series(np.nan, index=df.index)
        for i in range(1, self.n_blocks):
            cut = blocks[i][0]
            sub, hold = df[df["date"] < cut], df[df["date"] >= cut]
            if len(hold) == 0 or len(sub) == 0:
                continue
            base, _ = self._fit_base(sub)
            resid.loc[hold.index] = np.log(hold[TARGET]) - base.m.predict(hold[self.features])
        return resid

    # --- api -------------------------------------------------------------------------
    def fit(self, df):
        self.base, keep = self._fit_base(df)
        self.n_dropped = int((~keep).sum())
        oof = self._oof_residuals(df)
        mask = oof.notna().to_numpy()
        if self.layer_cols:
            x = self._design(df.loc[mask])
            coef, *_ = np.linalg.lstsq(x, oof[mask].to_numpy(), rcond=None)
            self.layer_coef = coef
        # Duan smearing factor, shrunk: the out-of-fold residual spread contains both the irreducible
        # noise and the model's own error, and a full factor over-corrects. The exponent is picked on
        # the rolling-origin folds (src/validate.py), not on the test data.
        self.smear = float(np.mean(np.exp(oof[mask].to_numpy()))) ** self.smear_power
        return self

    def predict(self, df):
        log_pred = self.base.m.predict(df[self.features])
        if self.layer_coef is not None:
            log_pred = log_pred + self._design(df) @ self.layer_coef
        return np.exp(log_pred) * self.smear
