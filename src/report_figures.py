"""Figures for the report from outputs/validation_results.csv. Run: python -m src.report_figures"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .config import OUT

res = pd.read_csv(OUT / "validation_results.csv")
res["fold"] = res.split.str[:1]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, metric in zip(axes, ["MAE", "MedAPE_%"]):
    res.pivot(index="model", columns="fold", values=metric).loc[res.model.unique()].plot.barh(ax=ax, title=metric + " by split (lower is better)")
    ax.invert_yaxis()
axes[1].legend_.remove(); axes[1].set_yticklabels([])
fig.tight_layout()
(OUT / "eda").mkdir(exist_ok=True)
fig.savefig(OUT / "eda" / "validation_by_split.png", dpi=130)
