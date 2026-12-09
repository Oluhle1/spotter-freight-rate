"""Quick EDA. Prints findings and writes plots to outputs/eda/. Run: python -m src.eda"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import OUT
from .data import load_train, load_valid, haversine_miles


def main():
    eda = OUT / "eda"
    eda.mkdir(parents=True, exist_ok=True)
    t, v = load_train(), load_valid()
    t["rpm"] = t.posted_rate / t.distance
    t["hv"] = haversine_miles(t.pickup_lat, t.pickup_lon, t.delivery_lat, t.delivery_lon)
    t["ratio"] = t.distance / t.hv
    v["hv"] = haversine_miles(v.pickup_lat, v.pickup_lon, v.delivery_lat, v.delivery_lon)
    v["ratio"] = v.distance / v.hv

    print("train rows", len(t), "date range", t.date.min().date(), t.date.max().date())
    print("validation rows", len(v), "date range", v.date.min().date(), v.date.max().date())
    print("missing train:", t.isna().sum()[lambda s: s > 0].to_dict())
    print("missing valid:", v.isna().sum()[lambda s: s > 0].to_dict())
    print("negative weight train/valid:", int((t.weight < 0).sum()), int((v.weight < 0).sum()))
    print("weight pinned at 47500 train:", int((t.weight == 47500).sum()))
    print("distance/geodesic ratio > 1.5 train/valid:", int((t.ratio > 1.5).sum()), int((v.ratio > 1.5).sum()))
    print("rate per mile > 5 (suspect spikes):", int((t.rpm > 5).sum()))
    print("rate per mile quantiles:", t.rpm.quantile([.001, .01, .5, .99, .999]).round(3).to_dict())

    bad = t[t.ratio > 1.5]
    print("ratio>1.5 rows: median rate/reported-mile", round((bad.posted_rate / bad.distance).median(), 3),
          "vs rate/geodesic-mile", round((bad.posted_rate / bad.hv).median(), 3),
          "| all rows rate/reported-mile", round(t.rpm.median(), 3))

    unseen = (set(v.pickup) | set(v.delivery)) - (set(t.pickup) | set(t.delivery))
    mask = v.pickup.isin(unseen) | v.delivery.isin(unseen)
    print("cities only in validation:", sorted(unseen), "| rows touching them:", int(mask.sum()))
    print("Dec chart route Lexington->Fort Wayne rows in train:",
          int(((t.pickup == "Lexington") & (t.delivery == "Fort Wayne")).sum()))
    print("monthly median rate/mile:", t.groupby(t.date.dt.month).rpm.median().round(3).to_dict())
    print("monthly mean market_index train:", t.groupby(t.date.dt.month).market_index.mean().round(3).to_dict())
    print("monthly mean market_index valid:", v.groupby(v.date.dt.month).market_index.mean().round(3).to_dict())
    print("median rate/mile by equipment:", t.groupby("equipment").rpm.median().round(3).to_dict())
    print("spearman with rate/mile:", t[["rpm", "market_index", "quote_signal", "weight"]].corr(method="spearman")["rpm"].round(3).to_dict())

    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    ax[0, 0].scatter(t.distance, t.posted_rate, s=2, alpha=.2); ax[0, 0].set_title("rate vs distance")
    ax[0, 1].hist(t.rpm.clip(upper=6), bins=100); ax[0, 1].set_title("rate per mile (clipped at 6)")
    t.groupby(t.date.dt.to_period("W").dt.start_time).rpm.median().plot(ax=ax[1, 0], title="weekly median rate per mile")
    t.groupby(t.date.dt.to_period("W").dt.start_time).market_index.mean().plot(ax=ax[1, 1], title="weekly mean market_index")
    fig.tight_layout(); fig.savefig(eda / "eda_overview.png", dpi=120)


if __name__ == "__main__":
    main()
