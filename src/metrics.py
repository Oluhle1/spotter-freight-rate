import numpy as np


def report(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    err = p - y
    ss_res, ss_tot = (err ** 2).sum(), ((y - y.mean()) ** 2).sum()
    return {
        "MAE": float(np.abs(err).mean()),
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "MAPE_%": float(np.mean(np.abs(err) / y) * 100),
        "MedAPE_%": float(np.median(np.abs(err) / y) * 100),
        "R2": float(1 - ss_res / ss_tot),
        "bias": float(err.mean()),
    }
